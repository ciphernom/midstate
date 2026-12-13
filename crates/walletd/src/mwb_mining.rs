//! Mining MDW from the desktop wallet, the two ways midwimble's mining guide
//! (`mining-guide-simple.md`) sets out.
//!
//! # On a pool that merge-mines midwimble
//!
//! The hasher names this wallet's MDW address (`midstate miner
//! --midwimble-address`). Every share then earns midwimble score too, and the
//! pool's midwimble blocks pay it straight from their coinbase. No bond, and
//! nothing for this module to do beyond handing the hasher the address.
//!
//! # Solo, with this wallet's own bond
//!
//! The local pool commits every job to a midwimble block as well (`midstate
//! pool --midwimble-rpc`), so one search mines both chains. What to commit to
//! comes from a midwimble node holding a registered bond, through
//! `/merge/job` and `/merge/found` (midwimble `docs/POOL_MERGED_MINING.md`).
//! Here walletd answers those in that node's place ([`MergeServer`]): it
//! builds the template from the embedded node's chain and mempool, signs it
//! with the wallet's bond, and hands a found block back to the node. So the
//! bond's secret never leaves the unlocked wallet, and the embedded node
//! needs no restart to take it. Like the node's own templates, a job builds
//! past a run of other producers' over-cap blocks at the tip, on the block
//! before it, whenever the bond's block there counts in full: one such
//! block outweighs the whole run and replaces it (`midwimble::core::orphan`).
//!
//! # What a job asks the hasher for
//!
//! `target` is the template's `pow_target`, not `batch.target`: from
//! `midwimble::core::bond::ESCALATE_FROM` a bond that signs faster than its
//! interval owes proof of work, and the escalated target is what a share has to
//! beat, while `batch.target` stays the base ASERT target the block claims.
//! `reward` is `pq_reward.unwrap_or(subsidy) + fees`, so past `H_PQ` the pool
//! reads what the PQ coinbase mints rather than the legacy figure. Past that
//! height the job also carries `payout_pq`, the `mwpq1…` address the PQ
//! coinbase pays, and the block is handed back with its payload attached.
//!
//! # The mining key
//!
//! One per wallet, derived from the recovery phrase ([`mining_secret`]), so a
//! restored wallet signs with its bonds again. Every bond locked on that key
//! mines: the first ready one is the node's bond and the rest its co-bonds,
//! and each block is signed by whichever has the most fork-choice quota left.
//! Sharing a key links those bonds on chain; keeping bonds apart takes
//! another wallet.
//!
//! # Registration
//!
//! `midwimble bond register`, from the wallet ([`register_once`]): a proof
//! that the bond coin is unspent at midstate's tip, then midstate's headers
//! above it until a day of midwimble's work is buried there. The wallet runs
//! it again until the bond is ready, takes a fresh proof whenever the old one
//! is about to leave the relay's two-day window, and stops once midwimble
//! holds the bond. Midstate's side is read through its node's RPC, exactly as
//! the CLI reads it.

use crate::bond::{BondRecord, RegStatus};
use anyhow::{anyhow, bail, ensure, Context, Result};
use axum::extract::State as AxState;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use curve25519_dalek::ristretto::RistrettoPoint;
use curve25519_dalek::scalar::Scalar;
use midwimble::core::auxpow::{bytes32, merge_commitment, ParentTemplate};
use midwimble::core::bond::{
    bond_proof_from_json, burial_headers, est_midstate_height, header_link_from_json,
    min_mining_bond, min_remaining_bond_lock, registration_cap, registration_min_bond,
    registration_work, BondCoin, BondFile, BondRegistration, BondScript, CoBond, HeldProof,
    MinerBond,
};
use midwimble::core::lact::stealth::PqAddress;
use midwimble::core::lact::tx::LactKind;
use midwimble::core::mw::stealth::StealthAddress;
use midwimble::core::relay::{window_left, MidstateHeaders, MAX_RELAY_HEADERS_PER_BLOCK, RELAY_WINDOW};
use midwimble::core::state::calculate_work;
use midwimble::core::template::BlockTemplate;
use midwimble::core::turnstile::{Turnstile, H_PQ};
use midwimble::core::types::LactBatch;
use midwimble::node::NodeHandle;
use midwimble::rpc::RpcClient;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, RwLock};

/// A pool known to merge-mine midwimble, as midwimble's mining guide names
/// it. Offered, never chosen for anyone.
pub const MERGE_POOL: &str = "stratum+tcp://rpc.cypherpunk.gold:3333";

// ── The mining key ─────────────────────────────────────────────────────────

/// This wallet's midwimble mining secret: BLAKE3's key derivation over the
/// recovery phrase's master seed, reduced to a scalar.
pub fn mining_secret(master_seed: &[u8; 32]) -> Scalar {
    let mut h = blake3::Hasher::new_derive_key("midstate.mwb-mining-key.v1");
    h.update(master_seed);
    let mut wide = [0u8; 64];
    h.finalize_xof().fill(&mut wide);
    Scalar::from_bytes_mod_order_wide(&wide)
}

/// The mining key (public) for `secret`, as a bond script names it.
pub fn mining_key_of(secret: &Scalar) -> [u8; 32] {
    RistrettoPoint::mul_base(secret).compress().to_bytes()
}

/// A bond record as midwimble knows the coin.
pub fn bond_coin(b: &BondRecord) -> BondCoin {
    BondCoin {
        script: BondScript { mining_key: b.mining_key, bonded_until: b.bonded_until, owner_pk: b.owner_pk },
        value: b.value,
        salt: b.salt,
    }
}

/// Whether a bond of `value` locked until `until` can sign a block made at
/// `now` (midwimble's `BondRules::eligible`).
pub fn eligible(value: u64, until: u64, now: u64) -> bool {
    value >= min_mining_bond(now) && until >= est_midstate_height(now).saturating_add(min_remaining_bond_lock(now))
}

/// The bond the wallet mines with: its bonds on `key` that are ready or on
/// chain and can still sign, the first as the node's bond and the rest as
/// its co-bonds. `None` without one.
pub fn miner_bond(secret: &Scalar, key: &[u8; 32], records: &[BondRecord], now: u64) -> Option<MinerBond> {
    let mut usable = records
        .iter()
        .filter(|b| &b.mining_key == key && matches!(b.reg.phase.as_str(), "ready" | "on_chain"))
        .filter(|b| eligible(b.value, b.bonded_until, now))
        .filter_map(|b| {
            let f = b.bond_file.as_ref()?;
            Some((f.registration.clone()?, f.midstate_headers.clone()))
        });
    let (registration, midstate) = usable.next()?;
    Some(MinerBond {
        secret: *secret,
        bond_id: registration.bond_id(),
        registration: Some(registration),
        midstate,
        co_bonds: usable
            .map(|(r, h)| CoBond { bond_id: r.bond_id(), registration: Some(r), midstate: h })
            .collect(),
    })
}

// ── Registration ───────────────────────────────────────────────────────────

/// Midwimble's chain, as a registration needs it: its target, and how far its
/// midstate relay has got.
#[derive(Clone, Copy, Debug)]
pub struct ChainNow {
    pub target: [u8; 32],
    pub relay_tip: u64,
    /// Unix seconds.
    pub now: u64,
}

impl ChainNow {
    pub fn of(state: &midwimble::core::types::State, now: u64) -> Self {
        Self { target: state.target, relay_tip: state.relay.tip().height, now }
    }
}

/// Midstate's header at `height`, or `None` if its node is not that far yet.
fn midstate_header(midstate: &RpcClient, height: u64) -> Result<Option<midwimble::core::anchor::HeaderLink>> {
    let v = midstate.get(&format!("/headers/{height}/1"))?;
    v["headers"]
        .as_array()
        .and_then(|headers| headers.first())
        .map(|h| header_link_from_json(h).map(|(link, _)| link))
        .transpose()
}

/// One run of `midwimble bond register` for `coin`, carrying on from `held`
/// (the bond file as the last run left it). Blocking: it reads midstate's
/// node at `midstate_rpc` (`host:port`).
///
/// # Formal Specification
///
/// ```text
/// Pre:  coin is a bond this wallet locked, confirmed on midstate
/// Post: Ok((file, status)) ⇒ file.proof is a proof of coin no older than
///                              the relay's window allows
///                            ∧ file.registration, file.midstate_headers
///                              carry it and the headers above it that
///                              midstate has
///                            ∧ status.phase = "ready"   ⇔ a day of
///                              midwimble's work is buried above the proof
///                            ∧ status.phase = "burying" otherwise
///       Err(e)           ⇒ nothing usable was learned; e says why
/// ```
pub fn register_once(
    coin: BondCoin,
    held: Option<BondFile>,
    midstate_rpc: &str,
    chain: &ChainNow,
) -> Result<(BondFile, RegStatus)> {
    let now = chain.now;
    let (value, until) = (coin.value, coin.script.bonded_until);
    ensure!(
        value >= min_mining_bond(now),
        "this bond holds {}; midwimble counts bonds of {} or more",
        crate::bond::gmds(value),
        crate::bond::gmds(min_mining_bond(now))
    );
    let shortest = est_midstate_height(now) + min_remaining_bond_lock(now);
    ensure!(
        until >= shortest,
        "its lock is too short: midwimble counts a bond only while more than {} days of its lock \
         remain, which takes a lock until block {shortest} or later",
        min_remaining_bond_lock(now) / 1440
    );
    let asked = registration_min_bond(&chain.target, now);
    ensure!(
        value >= asked,
        "at midwimble's difficulty a new bond needs {}; this one holds {}",
        crate::bond::gmds(asked),
        crate::bond::gmds(value)
    );

    let mut f = held.unwrap_or_else(|| BondFile::co_bond(coin.script.mining_key));
    let midstate = RpcClient::new(midstate_rpc);
    let anchor = midwimble::core::types::MIDSTATE_BLOCK_HEIGHT;
    // Midstate's `/state` height counts blocks, so its tip is one below.
    let midstate_tip = midstate.height().context("reading midstate's height")?.saturating_sub(1);
    let tip = midstate_tip.max(chain.relay_tip);

    // 1. The proof, against midstate's tip; one already taken is kept while
    //    it can still register.
    let keep = f.proof.clone().filter(|p| p.coin == coin).filter(|p| {
        p.midstate_height > anchor
            && !HeldProof::at(p.midstate_height, tip).needs_refresh()
            && (p.midstate_height > midstate_tip
                || matches!(
                    midstate_header(&midstate, p.midstate_height),
                    Ok(Some(h)) if p.verify(&h.state_root).is_ok()
                ))
    });
    let proof = match keep {
        Some(p) => p,
        None => {
            let v = midstate
                .get(&format!("/utxo_proof/{}", hex::encode(coin.coin_id())))
                .context("asking midstate for a proof of the bond coin")?;
            let p = bond_proof_from_json(coin, &v)?;
            p.verify(&bytes32(&v["state_root"])?)?;
            f.coin = Some(coin);
            f.proof = Some(p.clone());
            f.registration = None;
            f.midstate_headers = None;
            p
        }
    };
    ensure!(
        proof.midstate_height > anchor,
        "midstate's node is behind midwimble's anchor (block {anchor}): let it sync"
    );

    // 2. Midstate's headers from the relay's tip (or the proof's header, if
    //    the relay is past it) up through a day of work above the proof.
    let start = (chain.relay_tip + 1).min(proof.midstate_height);
    let required = registration_work(&chain.target);
    let goal = required + required / 4;
    let cap = registration_cap(&chain.target);
    let mut run: Option<MidstateHeaders> = None;
    let mut credited = 0u128;
    'fetch: loop {
        let next = run.as_ref().map_or(start, |r| r.start + r.headers.len() as u64);
        // Midstate's node answers up to 2,000 at a time, and none past its tip.
        let v = midstate.get(&format!("/headers/{next}/2000"))?;
        let headers = v["headers"].as_array().cloned().unwrap_or_default();
        if headers.is_empty() {
            break;
        }
        for h in &headers {
            let (link, prev) = header_link_from_json(h)?;
            let r = run.get_or_insert_with(|| MidstateHeaders { start, prev, headers: Vec::new() });
            ensure!(
                r.headers.last().map_or(prev == r.prev, |l| l.final_hash == prev),
                "midstate's headers do not link at height {}",
                r.start + r.headers.len() as u64
            );
            let height = r.start + r.headers.len() as u64;
            if height > proof.midstate_height {
                credited = credited.saturating_add(calculate_work(&link.target).min(cap));
            }
            r.headers.push(link);
            if credited >= goal || r.headers.len() >= MAX_RELAY_HEADERS_PER_BLOCK {
                break 'fetch;
            }
        }
    }
    let run = run.ok_or_else(|| anyhow!("midstate returned no headers from block {start}"))?;
    let registration = BondRegistration { proof };
    registration.check_carried(&run, &chain.target)?;
    let height = registration.proof.midstate_height;
    let burial = burial_headers(&chain.target, calculate_work(&run.headers[(height - run.start) as usize].target));
    f.registration = Some(registration);
    f.midstate_headers = Some(run);

    let hours = window_left(height, tip).unwrap_or(0) / 60;
    let status = if credited >= required {
        RegStatus {
            phase: "ready".into(),
            progress: 100,
            note: format!(
                "Ready: the first midwimble block mined with it registers it, if one is found within \
                 about {hours} hours (before the relay passes midstate block {}). After that the wallet \
                 takes a fresh proof and keeps going.",
                height + RELAY_WINDOW
            ),
            checked: now,
        }
    } else {
        let progress = (credited * 100 / required.max(1)).min(99) as u32;
        let note = if burial >= RELAY_WINDOW {
            format!(
                "At midwimble's difficulty a proof needs about {burial} midstate blocks above it and the \
                 relay keeps only {RELAY_WINDOW}: no bond can register until midwimble's difficulty falls."
            )
        } else {
            format!(
                "Waiting for a day of midwimble's work above the proof (midstate block {height}): \
                 {progress}% there, about {burial} midstate blocks in all. The wallet checks again by itself."
            )
        };
        RegStatus { phase: "burying".into(), progress, note, checked: now }
    };
    Ok((f, status))
}

// ── Merged mining, answered in a bonded node's place ───────────────────────

/// Serves what a midstate pool asks a bonded midwimble node when it
/// merge-mines (`docs/POOL_MERGED_MINING.md`): `GET /state` for the tip it
/// refreshes jobs on (and the block jobs build on in its place, past a run
/// of over-cap blocks), `POST /merge/job` for what to commit to, and `POST
/// /merge/found` for a share that made a block. Loopback only, and only to
/// requests naming a loopback host, so no web page can reach it through a
/// name of its own.
pub struct MergeServer {
    pub addr: std::net::SocketAddr,
    bond: Arc<RwLock<Option<MinerBond>>>,
    node: NodeHandle,
    task: tokio::task::JoinHandle<()>,
}

#[derive(Clone)]
struct MergeCtx {
    node: NodeHandle,
    bond: Arc<RwLock<Option<MinerBond>>>,
    /// Templates handed out, by mining hash, newest last (as the node keeps
    /// them: a pool refreshes on either tip, so a handful is plenty).
    jobs: Arc<Mutex<VecDeque<([u8; 32], BlockTemplate)>>>,
    /// The tip, and the bond, for which a block on the orphan base would not
    /// have counted in full or outweighed the run there
    /// (`midwimble::core::orphan`): jobs on that tip go straight to the tip.
    declined: Arc<Mutex<Option<([u8; 32], [u8; 32])>>>,
}

type ApiResult = std::result::Result<Json<Value>, (StatusCode, Json<Value>)>;

fn bad(e: impl std::fmt::Display) -> (StatusCode, Json<Value>) {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": e.to_string() })))
}

impl MergeServer {
    /// Binds a free loopback port and serves there until dropped.
    pub async fn start(node: NodeHandle, bond: Option<MinerBond>) -> Result<Self> {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.context("binding the merge endpoint")?;
        let addr = listener.local_addr()?;
        if let Some(b) = &bond {
            feed_relay(&node, b);
        }
        let bond = Arc::new(RwLock::new(bond));
        let ctx = MergeCtx { node: node.clone(), bond: bond.clone(), jobs: Arc::default(), declined: Arc::default() };
        let app = Router::new()
            .route("/state", get(merge_state))
            .route("/merge/job", post(merge_job))
            .route("/merge/found", post(merge_found))
            .layer(axum::middleware::from_fn(loopback_only))
            .with_state(ctx);
        let task = tokio::spawn(async move {
            if let Err(e) = axum::serve(listener, app).await {
                tracing::warn!("merge endpoint stopped: {e:#}");
            }
        });
        tracing::info!("merged-mining endpoint for the local pool on {addr}");
        Ok(Self { addr, bond, node, task })
    }

    /// `host:port`, as `midstate pool --midwimble-rpc` takes it.
    pub fn rpc(&self) -> String {
        self.addr.to_string()
    }

    /// Signs jobs with `bond` from now on (`None`: refuses them, and the
    /// pool mines midstate alone).
    pub fn set_bond(&self, bond: Option<MinerBond>) {
        if let Some(b) = &bond {
            feed_relay(&self.node, b);
        }
        if let Ok(mut held) = self.bond.write() {
            *held = bond;
        }
    }

    pub fn bond_id(&self) -> Option<[u8; 32]> {
        self.bond.read().ok()?.as_ref().map(|b| b.bond_id)
    }
}

impl Drop for MergeServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// The midstate headers a bond's registration carries, into the node's relay
/// feed, so its templates relay what the chain lacks of them (as a node
/// started with the bond file does).
fn feed_relay(node: &NodeHandle, bond: &MinerBond) {
    let feed = node.relay_feed();
    let Ok(mut feed) = feed.write() else { return };
    let carried = std::iter::once(&bond.midstate).chain(bond.co_bonds.iter().map(|c| &c.midstate)).flatten();
    for run in carried {
        feed.add(run, false);
    }
}

/// Refuses a request whose `Host` is not a loopback name or address.
async fn loopback_only(request: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    use axum::response::IntoResponse;
    let host = request
        .headers()
        .get(axum::http::header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let name = match host.rsplit_once(':') {
        Some((n, port)) if port.bytes().all(|b| b.is_ascii_digit()) => n.to_string(),
        _ => host,
    };
    if matches!(name.as_str(), "127.0.0.1" | "localhost" | "[::1]") {
        next.run(request).await
    } else {
        (StatusCode::FORBIDDEN, Json(json!({ "error": "loopback only" }))).into_response()
    }
}

async fn merge_state(AxState(c): AxState<MergeCtx>) -> Json<Value> {
    let info = c.node.info();
    let s = &info.state;
    Json(json!({
        "height": s.height,
        "tip": hex::encode(s.header_hash),
        "target": hex::encode(s.target),
        // While the tip ends a run of other producers' over-cap blocks: the
        // block jobs build on instead, and how many blocks a block there
        // replaces, as midwimble's node says it. The node can work it out a
        // moment after the tip arrives, so the pool refreshes on it too.
        "orphaning": info.orphan_base.as_ref().filter(|b| b.tip == s.header_hash).map(|b| json!({
            "height": b.height(),
            "prev_hash": hex::encode(b.parent()),
            "replaces": b.replaces(),
        })),
    }))
}

#[derive(Deserialize)]
struct PayoutWeight {
    address: String,
    weight: u64,
}

#[derive(Deserialize)]
struct JobBody {
    payouts: Vec<PayoutWeight>,
    #[serde(default)]
    extra: Option<String>,
    /// The `mwpq1…` address the PQ coinbase pays, required at or after `H_PQ`
    /// and ignored before it, as midwimble's own `/merge/job` takes it.
    #[serde(default)]
    payout_pq: Option<String>,
}

#[derive(Deserialize)]
struct FoundBody {
    mining_hash: String,
    batch_template: Value,
    commit_index: usize,
    nonce: u64,
    final_hash: String,
}

fn hex32(s: &str) -> std::result::Result<[u8; 32], (StatusCode, Json<Value>)> {
    hex::decode(s).map_err(bad)?.try_into().map_err(|_| bad("expected 32 bytes of hex"))
}

/// A template paying `body`'s payouts, signed with the wallet's bond, built
/// as midwimble's node builds one for a merged-mining pool: while the tip is
/// a run of other producers' over-cap blocks, on the last block before the
/// run, where the bond's block counts in full and outweighs the whole run
/// (`midwimble::core::orphan`); otherwise on the tip. With it, how many
/// blocks its block would replace (0 on the tip).
///
/// From `H_PQ` the block's whole reward is one PQ coinbase paying
/// `body.payout_pq`, and the legacy half carries only the burns of the
/// migrations that coinbase mints. A job without that address is refused
/// exactly as midwimble's own `/merge/job` refuses it, rather than handed out
/// as a block that pays nobody.
async fn build_template(
    c: &MergeCtx,
    body: JobBody,
) -> std::result::Result<(BlockTemplate, u64), (StatusCode, Json<Value>)> {
    let bond = c
        .bond
        .read()
        .map_err(bad)?
        .clone()
        .ok_or_else(|| bad("this wallet has no bond ready to mine with"))?;
    let payouts: Vec<(StealthAddress, u64)> = body
        .payouts
        .iter()
        .map(|p| StealthAddress::decode(&p.address).map(|a| (a, p.weight)))
        .collect::<Result<_>>()
        .map_err(bad)?;
    let extra = match body.extra {
        Some(h) => bytes32(&Value::String(h)).map_err(bad)?,
        None => [0u8; 32],
    };
    let payout_pq = match body.payout_pq.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => Some(PqAddress::decode(s).map_err(|e| bad(format!("payout_pq: {e}")))?),
        None => None,
    };
    let info = c.node.info();
    if info.syncing {
        return Err(bad("node is syncing"));
    }
    let state = info.state;
    let exits_only = Turnstile::default().exits_only(state.height);
    // From activation the reward is a single PQ coinbase and the legacy pool is
    // exit-only, so the job is only buildable with the caller's `mwpq1…`
    // address: refuse before building anything, as midwimble's node does.
    if exits_only && payout_pq.is_none() {
        return Err(bad(format!(
            "block {} is at or past activation ({H_PQ}): rewards are paid by a PQ coinbase, so the \
             job needs \"payout_pq\" (an mwpq1… address)",
            state.height
        )));
    }
    // Past a run of over-cap blocks, unless this bond was already found not
    // to count in full there: the same for every job on this tip. A template at
    // or past activation is PQ-only, so it cannot be the pre-activation block
    // an orphan replacement below `H_PQ` needs.
    let declined = *c.declined.lock().map_err(bad)?;
    let base = info
        .orphan_base
        .filter(|b| b.tip == state.header_hash && declined != Some((b.tip, bond.bond_id)))
        .filter(|b| !exits_only || Turnstile::default().exits_only(b.height()));
    // The PQ coinbase and the mints of the burns this body carries, drawn in
    // one call: a body holding a burn is only valid in a block whose payload
    // mints it, so the two halves cannot be chosen separately.
    let (migrations, payload) = match payout_pq.filter(|_| exits_only) {
        Some(payout) => {
            let (migrations, payload) = c.node.pq_payload_with_migrations(payout).await.map_err(bad)?;
            (migrations, Some(payload))
        }
        None => (Vec::new(), None),
    };
    let drew_migrations = !migrations.is_empty();
    let timestamps = c
        .node
        .storage()
        .load_timestamps(state.height, midwimble::core::types::DIFFICULTY_LOOKBACK)
        .map_err(bad)?;
    // From activation the legacy pool is exit-only and nothing is selected from
    // it, so it is not copied out of the node at all.
    let pool = if exits_only { Vec::new() } else { c.node.mempool().await.map_err(bad)? };
    let feed = c.node.relay_feed();
    let decline = c.declined.clone();
    let built = tokio::task::spawn_blocking(move || {
        let feed = feed.read().map_err(|e| anyhow!("relay feed: {e}"))?;
        if let Some(base) = &base {
            let orphaning = midwimble::core::orphan::orphan_template(
                base,
                &pool,
                &payouts,
                extra,
                Some(&bond),
                Some(&feed),
            );
            match orphaning {
                // The orphan body is the mempool's: it holds none of the drawn
                // migrations' burns, so the caller must not attach their mints.
                Some((template, _)) => return Ok((template, base.replaces(), false)),
                None => {
                    if let Ok(mut d) = decline.lock() {
                        *d = Some((base.tip, bond.bond_id));
                    }
                }
            }
        }
        let budget = midwimble::core::template::transaction_budget(&state, payouts.len(), Some(&bond), Some(&feed));
        // At or past activation the body is the migrations' burns and nothing
        // else: any other legacy transaction is invalid there.
        let txs: Vec<midwimble::core::mw::Transaction> = if exits_only {
            migrations.iter().map(|m| m.burn.clone()).collect()
        } else {
            midwimble::core::template::select_transactions(&pool, state.height, budget)
        };
        let build = |txs: &[midwimble::core::mw::Transaction]| {
            midwimble::core::template::build_template_relayed(
                &state,
                &timestamps,
                txs,
                &payouts,
                extra,
                None,
                Some(&bond),
                Some(&feed),
            )
        };
        // Below activation a body that will not build falls back to an empty
        // one, as it always has. At or past it the body is the migrations, and
        // an empty fallback would leave the payload's mints naming burns the
        // block does not carry, so the failure is reported instead.
        if exits_only {
            build(&txs).map(|(template, _)| (template, 0, drew_migrations))
        } else {
            build(&txs).or_else(|_| build(&[])).map(|(template, _)| (template, 0, false))
        }
    })
    .await
    .map_err(bad)?
    .map_err(bad)?;
    let (template, orphans, carried_migrations) = built;
    if let Some(payload) = payload {
        // An orphan replacement's body holds none of the burns the draw named,
        // so its mints are dropped: every `Mint` in a payload comes from that
        // draw, and attaching them would name burns the block does not carry.
        let payload = if drew_migrations && !carried_migrations {
            payload.into_iter().filter(|tx| tx.kind != LactKind::Mint).collect()
        } else {
            payload
        };
        let template = template.with_lact(payload).map_err(bad)?;
        return Ok((template, orphans));
    }
    // A legacy block may not carry a burn: the apply path refuses it, so a
    // producer must not hand one out.
    if let Some(burn) = midwimble::core::lact::burn::first_in_batch(&template.batch) {
        return Err(bad(format!(
            "a legacy template cannot carry turnstile burn {}: a burn is only valid in a \
             block whose PQ payload mints it",
            hex::encode(burn)
        )));
    }
    Ok((template, orphans))
}

/// The `/merge/job` answer for `template`: what a share has to beat, and what
/// the block pays.
///
/// `target` is [`BlockTemplate::pow_target`], never `batch.target`. From
/// `midwimble::core::bond::ESCALATE_FROM` a bond that signs faster than its
/// interval must beat a harder target, and a pool that ground the base one
/// would hand back blocks the chain refuses; `batch.target` stays the base
/// ASERT target the header claims (fork choice, `depth` and charts read it).
/// Below the height the two are equal, so this costs nothing before the fork.
///
/// `reward` is `pq_reward.unwrap_or(subsidy) + fees`, the figure midwimble's
/// own `/merge/job` reports: past `H_PQ` the schedule's reward is minted by
/// the PQ coinbase, and `subsidy` alone no longer describes the block.
fn job_json(template: &BlockTemplate, commitment: [u8; 32], orphans: u64) -> Value {
    json!({
        "commitment": hex::encode(commitment),
        "target": hex::encode(template.pow_target),
        "mining_hash": hex::encode(template.mining_hash),
        "height": template.height,
        // The block it builds on, and how many over-cap blocks after that
        // one it replaces: 0 for a block on the tip.
        "prev_hash": hex::encode(template.batch.prev_header_hash),
        "orphans": orphans,
        "reward": template
            .pq_reward
            .unwrap_or(template.subsidy)
            .saturating_add(template.fees),
        "pow": midwimble::core::types::pow_algo_at(template.height).name(),
    })
}

async fn merge_job(AxState(c): AxState<MergeCtx>, Json(body): Json<JobBody>) -> ApiResult {
    let (template, orphans) = build_template(&c, body).await?;
    let commitment = merge_commitment(&template.mining_hash);
    let answer = job_json(&template, commitment, orphans);
    if orphans > 0 {
        tracing::debug!(
            "merged-mining job builds on midwimble block {} past {orphans} over-cap block(s)",
            template.height - 1
        );
    }
    let mut jobs = c.jobs.lock().map_err(bad)?;
    jobs.push_back((template.mining_hash, template));
    while jobs.len() > 16 {
        jobs.pop_front();
    }
    Ok(Json(answer))
}

async fn merge_found(AxState(c): AxState<MergeCtx>, Json(body): Json<FoundBody>) -> ApiResult {
    let mining_hash = hex32(&body.mining_hash)?;
    let final_hash = hex32(&body.final_hash)?;
    let template = c
        .jobs
        .lock()
        .map_err(bad)?
        .iter()
        .find(|(hash, _)| *hash == mining_hash)
        .map(|(_, t)| t.clone())
        .ok_or_else(|| bad("no merged-mining job with that mining hash; ask for a fresh one"))?;
    let parent = ParentTemplate::from_midstate_json(&body.batch_template, body.commit_index).map_err(bad)?;
    let sealed = template.seal_aux(parent.proof(body.nonce, final_hash));
    let merged = sealed.aux_pow.is_some();
    let height = template.height;
    // A job that committed to a PQ payload is only valid with it attached, so
    // the block is submitted as the pair it was mined as (midwimble's own
    // `/merge/found` submits the same way).
    if template.lact_txs.is_empty() {
        c.node.submit_block(sealed).await.map_err(bad)?;
    } else {
        let block = LactBatch { batch: sealed, txs: template.lact_txs.clone() };
        c.node.submit_lact_block(block).await.map_err(bad)?;
    }
    tracing::info!("merged-mined midwimble block {height} for this wallet's bond");
    Ok(Json(json!({ "accepted": true, "height": height, "merged_mined": merged })))
}

/// Why solo mining MDW cannot start, if it cannot: what the Mining panel
/// says beside the local pool.
pub fn solo_blocker(has_account: bool, has_node: bool, bond: Option<&MinerBond>) -> Option<&'static str> {
    if !has_account {
        Some("the wallet has no MDW account")
    } else if !has_node {
        Some("the midwimble node is not running")
    } else if bond.is_none() {
        Some("no bond of this wallet's is ready to mine with")
    } else {
        None
    }
}

/// Fails unless `s` reads as a bond id this wallet's records hold.
pub fn parse_bond_id(s: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(s.trim()).context("a bond id is hex")?;
    raw.try_into().map_err(|_| anyhow!("a bond id is 32 bytes"))
}

/// A bond file for `b` that holds no secret: what a pool operator adds with
/// `--co-bond`, or what `midwimble node --mining-bond` needs once its
/// secret is filled in.
pub fn co_bond_file(b: &BondRecord) -> Result<String> {
    let mut f = b.bond_file.clone().unwrap_or_else(|| BondFile::co_bond(b.mining_key));
    f.secret.clear();
    f.mining_pubkey = Some(hex::encode(b.mining_key));
    if f.coin.is_none() {
        f.coin = Some(bond_coin(b));
    }
    if f.registration.is_none() {
        bail!("this bond is not registered yet: register it first");
    }
    Ok(serde_json::to_string_pretty(&f)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mining_key_is_the_phrases_and_only_its() {
        let a = mining_secret(&[1; 32]);
        assert_eq!(a, mining_secret(&[1; 32]), "a restored wallet gets it back");
        assert_ne!(a, mining_secret(&[2; 32]));
        assert_ne!(a, Scalar::ZERO);
        let key = mining_key_of(&a);
        let file = BondFile { secret: hex::encode(a.to_bytes()), ..BondFile::default() };
        assert_eq!(file.mining_key().unwrap(), key, "midwimble reads the same key from it");
    }

    #[test]
    fn eligibility_follows_midwimbles_rules() {
        let now = 1_793_500_000;
        let edge = est_midstate_height(now) + min_remaining_bond_lock(now);
        let min = min_mining_bond(now);
        assert!(eligible(min, edge, now));
        assert!(!eligible(min, edge - 1, now), "a lock that ends too soon");
        assert!(!eligible(min / 2, edge, now), "a bond below the minimum");
    }

    #[test]
    fn a_job_serves_the_escalated_target_and_the_pq_reward() {
        let mut batch = midwimble::core::types::Batch::genesis().clone();
        batch.target = [0x7f; 32];
        let template = BlockTemplate {
            batch,
            mining_hash: [0x11; 32],
            height: midwimble::core::bond::ESCALATE_FROM,
            fees: 5,
            subsidy: 100,
            lact_txs: Vec::new(),
            pow_target: [0x3f; 32],
            pq_reward: Some(40),
        };
        let job = job_json(&template, [0x22; 32], 2);
        assert_eq!(job["target"], hex::encode([0x3fu8; 32]), "what a share has to beat");
        assert_ne!(job["target"], hex::encode(template.batch.target), "never the base target");
        assert_eq!(job["reward"], 45, "pq_reward plus fees, not the legacy subsidy");
        assert_eq!(job["commitment"], hex::encode([0x22u8; 32]));
        assert_eq!(job["orphans"], 2);

        // Before the PQ coinbase mints the reward, the legacy figure is it.
        let legacy = BlockTemplate { pow_target: [0x7f; 32], pq_reward: None, ..template };
        let job = job_json(&legacy, [0x22; 32], 0);
        assert_eq!(job["reward"], 105, "subsidy plus fees");
        assert_eq!(job["target"], hex::encode([0x7fu8; 32]), "the base target below the fork");
    }

    #[test]
    fn only_ready_bonds_on_this_key_mine() {
        let secret = mining_secret(&[7; 32]);
        let key = mining_key_of(&secret);
        let rec = |phase: &str, mining_key| BondRecord {
            mining_key,
            bonded_until: u64::MAX / 2,
            owner_pk: [3; 32],
            owner: Default::default(),
            value: 1 << 40,
            salt: [4; 32],
            label: String::new(),
            created_at: 0,
            fund_commitment: None,
            unbond_commitment: None,
            unbond_sig: None,
            owner_next_leaf: 0,
            seen_live: true,
            bond_file: None,
            pool: None,
            reg: RegStatus { phase: phase.into(), ..RegStatus::default() },
        };
        // Without a registration on file, nothing is usable, whatever the
        // phase says.
        let records = [rec("ready", key), rec("burying", key), rec("ready", [9; 32])];
        assert!(miner_bond(&secret, &key, &records, 1_793_500_000).is_none());
        assert_eq!(solo_blocker(true, true, None), Some("no bond of this wallet's is ready to mine with"));
        assert_eq!(solo_blocker(false, true, None), Some("the wallet has no MDW account"));
        assert!(co_bond_file(&records[0]).is_err(), "unregistered: nothing a pool can use");
    }
}
