//! # Provably Fair Stratum Pool
//!
//! This module implements a decentralized-auditable mining pool. Unlike traditional 
//! Stratum pools where miners must blindly trust the operator to report shares and 
//! distribute rewards fairly, this pool embeds an SPV-style **Merkle Precommitment** 
//! into every block template.
//!
//! Miners can query the HTTP Audit API (`/api/proof`) to receive a cryptographic 
//! proof that their exact accumulated score was included in the block's coinbase 
//! transaction *before* they begin hashing. If the pool operator lies or omits them, 
//! the miner's local client instantly detects the mismatch and disconnects.
//!
//! ## Security Mitigations Implemented
//! 1. **Replay Protection (`valid_shares`)**: Prevents "Infinite Money" glitches where 
//!    a miner resubmits the same valid nonce millions of times per second.
//! 2. **CPU Exhaustion Defense (`spawn_blocking`)**: Offloads the 1,000,000-iteration 
//!    BLAKE3 VDF from the async reactor, preventing remote DoS attacks.
//! 3. **Conditional Score Deduction**: Prevents "Orphan Theft" by waiting for the 
//!    network to explicitly `HTTP 200 OK` the block before wiping the miners' shares.
//! 4. **Tandem Port Binding**: Binds the Stratum TCP port and Audit HTTP port simultaneously
//!    to guarantee they never desync due to ghost processes holding TCP sockets open.
//! 5. **Checksum-Agnostic Ingestion**: Strips 4-byte UI checksums from user-supplied 
//!    addresses before hashing to prevent silent HTTP 400 rejection loops from the core node.

use redb::{Database, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{broadcast, RwLock, Semaphore};
use axum::{extract::{State, Query}, http::Method, routing::{get, post}, Json, Router};
use tower_http::cors::{Any, CorsLayer};

use crate::core::types::{hash, hash_concat, Batch, Extension};
use crate::core::extension::create_extension_at;

/// The database table storing the cumulative scores of all miners.
/// Key: 32-byte cryptographic address hash. Value: u64 share count.
const SHARES_TABLE: TableDefinition<&[u8; 32], u64> = TableDefinition::new("shares");
/// The database table storing historical blocks found and their exact payouts.
/// Key: Block timestamp (u64). Value: JSON string of payouts.
const BLOCKS_TABLE: TableDefinition<u64, &str> = TableDefinition::new("blocks");
/// The committed per-miner score snapshot for each found block, keyed by the same
/// block timestamp as BLOCKS_TABLE. Stored separately so the frequently-polled
/// /pool/stats payload stays lean; served on demand via /api/block_scores for
/// historical split-verification (proving each payout was proportional to score).
const BLOCK_SCORES_TABLE: TableDefinition<u64, &str> = TableDefinition::new("block_scores");

/// Tracks blocks waiting for maturity (e.g. 10 blocks) to detect network orphans.
/// Key: Block height (u64). Value: JSON string of `{ hash, block_ts, deductions: [[address_hex, deducted_score]] }`
const PENDING_BLOCKS_TABLE: TableDefinition<u64, &str> = TableDefinition::new("pending_blocks");

// ── Payout names (MSN-1) ────────────────────────────────────────────────────
//
// A miner may give `nick.mds` instead of an address. Its shares are credited
// to [`name_key`], which no script hashes to, and each job resolves the name
// afresh by the wallet's own rule (`core::names::pays`: the first record that
// takes a payment, an MSS key only while it has `SIGNATURES_KEPT` signatures
// left), refusing a name that has lapsed or lapses within a day. So a name
// whose wallet swapped its payment key is paid at the new one. A name that
// resolves to nothing is left out of that job, its score kept for the next.
// Every payout's name and the address it went to are logged and recorded with
// the block.

/// Payout names by the key their shares are credited to.
const PAYOUT_NAMES_TABLE: TableDefinition<&[u8; 32], &str> = TableDefinition::new("payout_names");

/// The key a payout name's shares are credited to.
pub fn name_key(name: &str) -> [u8; 32] {
    hash(&[b"midstate.pool.payout-name.v1:".as_slice(), name.as_bytes()].concat())
}

/// Senders refuse a name that lapses this soon (a day), as wallets do.
const NAME_LAPSING: u64 = 1_440;

/// Where a name pays, from the node's `GET /name/:name`: its `pays`, unless
/// it has lapsed or lapses within a day.
pub fn payout_of_name(v: &serde_json::Value) -> Result<[u8; 32], String> {
    let name = v["name"].as_str().unwrap_or("the name");
    if v["lapsed"].as_bool() != Some(false) {
        return Err(format!("{name} has lapsed"));
    }
    let (expires, height) = (v["expires"].as_u64().unwrap_or(0), v["height"].as_u64().unwrap_or(u64::MAX));
    if expires < height.saturating_add(NAME_LAPSING) {
        return Err(format!("{name} lapses within a day"));
    }
    let pays = v["pays"].as_str().ok_or_else(|| format!("{name} has no MDS address that can take a payment"))?;
    crate::core::types::parse_address_flexible(pays).map_err(|e| format!("{name} pays an unreadable address: {e}"))
}

/// Resolves a payout name through the node at `rpc`.
async fn resolve_payout_name(client: &reqwest::Client, rpc: &str, name: &str) -> Result<[u8; 32], String> {
    let res = client.get(format!("{rpc}/name/{name}")).send().await.map_err(|e| format!("the node did not answer: {e}"))?;
    let v: serde_json::Value = res.json().await.map_err(|e| format!("the node's answer was unreadable: {e}"))?;
    if let Some(e) = v["error"].as_str() {
        return Err(format!("{name}.mds: {e}"));
    }
    payout_of_name(&v)
}

/// Remembers which name a score key belongs to, before any score is credited
/// to it: a key the job builder does not know as a name would be paid as an
/// address, which nothing could spend.
fn remember_payout_name(db: &Database, key: &[u8; 32], name: &str) -> Result<(), String> {
    let known = db
        .begin_read()
        .ok()
        .and_then(|t| t.open_table(PAYOUT_NAMES_TABLE).ok())
        .and_then(|t| t.get(key).ok().flatten().map(|v| v.value().to_string()));
    if known.as_deref() == Some(name) {
        return Ok(());
    }
    let txn = db.begin_write().map_err(|e| format!("pool database: {e}"))?;
    {
        let mut t = txn.open_table(PAYOUT_NAMES_TABLE).map_err(|e| format!("pool database: {e}"))?;
        t.insert(key, name).map_err(|e| format!("pool database: {e}"))?;
    }
    txn.commit().map_err(|e| format!("pool database: {e}"))
}

fn payout_names(db: &Database) -> HashMap<[u8; 32], String> {
    let mut out = HashMap::new();
    if let Some(t) = db.begin_read().ok().and_then(|t| t.open_table(PAYOUT_NAMES_TABLE).ok()) {
        if let Ok(iter) = t.iter() {
            for (k, v) in iter.flatten() {
                out.insert(*k.value(), v.value().to_string());
            }
        }
    }
    out
}

// ── Stratum Protocol Types ──────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
struct StratumRequest {
    id: Option<u64>,
    method: String,
    params: Vec<serde_json::Value>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct StratumResponse {
    id: Option<u64>,
    result: Option<serde_json::Value>,
    error: Option<String>,
}

/// What a job commits to on midwimble, when this pool merge-mines. The
/// commitment rides in a coinbase output's salt, beside the pool's own score
/// root in another output; neither knows about the other. See
/// `docs/POOL_MERGED_MINING.md` in midwimble.
#[derive(Clone, Debug)]
struct MergeCommit {
    /// The midwimble template this job's coinbase commits to.
    mining_hash: String,
    /// A share below this target is also a midwimble block.
    target: [u8; 32],
    /// Which coinbase output carries the commitment in its salt.
    commit_index: usize,
    /// The midwimble scores this job's block pays, taken out of
    /// `MW_SHARES_TABLE` when one of its shares becomes that block. Empty when
    /// the block pays only the pool's own address as a fallback.
    paid: Arc<Vec<(String, u64)>>,
    /// Set by the first share that wins this job's midwimble block. A second
    /// would only be a rival block at the same height, and would take the same
    /// scores twice.
    claimed: Arc<std::sync::atomic::AtomicBool>,
    /// The midwimble height of the block this job makes, as the node said.
    height: Option<u64>,
    /// How many over-cap blocks at midwimble's tip that block would replace:
    /// while the tip is a run of them, the node builds on the block before
    /// the run (midwimble `core/orphan.rs`). 0 on the tip, and from a node
    /// that does not say.
    orphans: u64,
    /// What that block mints, subsidy plus fees, as the node said (a node
    /// from before it said doesn't). Browser wallets estimate earnings with it.
    reward: Option<u64>,
    /// What this job's midwimble block pays, as (address, weight): each
    /// address's share is its weight out of their sum.
    payouts: Arc<Vec<(String, u64)>>,
    /// Why the block pays only the pool's own address, when it does.
    note: Option<String>,
}

/// What the pool is doing about midwimble, for the dashboard. Set each time a
/// job is built.
#[derive(Clone, Debug, Default, PartialEq)]
struct MergeStatus {
    /// Whether the current job commits to a midwimble block.
    active: bool,
    /// Why not; or, while active, why its block pays only the pool.
    note: Option<String>,
    /// The midwimble height of the block the current job makes.
    height: Option<u64>,
    /// How many over-cap blocks at midwimble's tip that block would replace.
    orphans: u64,
    /// When this was set (unix seconds); 0 before the first job.
    updated: u64,
}

impl MergeStatus {
    /// The status of a job just built with `merge` (its midwimble commitment,
    /// if it has one) after planning failed with `error`, if it did.
    fn of_job(merge: Option<&MergeCommit>, error: Option<&str>, now: u64) -> Self {
        match merge {
            Some(m) => MergeStatus {
                active: true,
                note: m.note.clone(),
                height: m.height,
                orphans: m.orphans,
                updated: now,
            },
            None => MergeStatus {
                active: false,
                note: Some(error.unwrap_or("this job's coinbase had no room for the commitment").to_string()),
                height: None,
                orphans: 0,
                updated: now,
            },
        }
    }
}

/// The template a miner audits: the job's own, with each bonded-PoW
/// transaction shown as the `Commit` its fold item already makes it in JSON
/// (`{"Commit": {"commitment": <fold item>, "spam_nonce": 0}}`). Its fold,
/// and so its header hash, is the template's, so a miner checks the job
/// exactly as before, and miners released before bonded PoW (which cannot
/// read the `Bond` kind) keep working. The pool builds the block from its own
/// copy, never from this one.
fn miner_view(batch: &serde_json::Value) -> serde_json::Value {
    let mut v = batch.clone();
    if let Some(txs) = v.get_mut("transactions").and_then(|t| t.as_array_mut()) {
        for tx in txs.iter_mut() {
            if tx.get("Bond").is_some() {
                let item = tx["Commit"]["commitment"].clone();
                *tx = serde_json::json!({ "Commit": { "commitment": item, "spam_nonce": 0 } });
            }
        }
    }
    v
}

/// Represents an active mining job broadcast to all connected Stratum clients.
#[derive(Clone, Debug)]
struct Job {
    job_id: u64,
    /// The 32-byte target that the miner must grind nonces against.
    mining_hash: [u8; 32],
    /// The difficulty threshold to submit a pool share.
    share_target: [u8; 32],
    /// The difficulty threshold to find a full network block.
    network_target: [u8; 32],
    /// The full block template, used to reconstruct the block if a full hash is found.
    batch_template: serde_json::Value,
    /// The chain height this job is mining (the block found from it will have this height).
    height: u64,
    /// The committed (address, score) leaves backing this job's Merkle root. These are
    /// the exact scores the coinbase payout was computed from, captured per job so a
    /// found block can be split-verified against the precommitment it actually used.
    /// Arc so cloning the Job onto the broadcast channel stays cheap.
    committed_scores: Arc<Vec<([u8; 32], u64)>>,
    /// Set when this pool is merge-mining midwimble.
    midwimble: Option<MergeCommit>,
    /// Payout names this job pays: coinbase address → (score key, name).
    paid_names: Arc<HashMap<[u8; 32], ([u8; 32], String)>>,
}

// ── Merkle Tree Logic for Share Proofs ──────────────────────────────────────

/// A Merkle tree representing the current state of all miner shares in the pool.
/// 
/// # Reasoning
/// By constructing a Merkle tree of `H(Miner_Address || Score)`, we can compress 
/// the entire state of the pool into a single 32-byte root. This root is embedded 
/// into the salt of the pool's fee coin in the block template. This allows $O(\log N)$ 
/// inclusion proofs for miners to audit their shares.
#[derive(Clone)]
pub struct ShareMerkleTree {
    pub root: [u8; 32],
    pub leaves: Vec<([u8; 32], u64)>, 
    pub layers: Vec<Vec<[u8; 32]>>,
    /// Payout names in this tree: the address each one's key is paid at in
    /// this job's coinbase, and the name. Empty when no miner gave a name.
    pub paid_at: HashMap<[u8; 32], ([u8; 32], String)>,
}

impl ShareMerkleTree {
    /// Builds a deterministic Merkle tree from a set of miner shares.
    ///
    /// # Formal Specification
    /// ```text
    /// Pre:  shares is a valid sequence of (Address, Score) tuples.
    /// Post: The tree is deterministically sorted by Address to prevent malleability.
    ///       root! = The final 32-byte Merkle root.
    /// ```
    ///
    /// ```zed
    ///     BuildTree
    ///     ---------
    ///     shares? : seq (𝔹³² × ℕ₆₄)
    ///     root! : 𝔹³²
    ///
    ///     let sorted_shares = sort_by_address(shares?)
    ///     let L₀ = ⟨ ℋ(addr ⌢ le8(score)) | (addr, score) ∈ sorted_shares ⟩
    ///     let L_{i+1} = ⟨ ℋ(L_i[2k] ⌢ L_i[2k+1]) | k ∈ 0..|L_i|/2 ⟩
    ///     post root! = L_{max}[0]
    /// ```
    fn build(mut shares: Vec<([u8; 32], u64)>) -> Self {
        if shares.is_empty() {
            return Self { root: [0; 32], leaves: vec![], layers: vec![], paid_at: HashMap::new() };
        }
        
        shares.sort_by_key(|&(addr, _)| addr);
        
        let mut current_layer: Vec<[u8; 32]> = shares.iter().map(|(addr, score)| {
            let mut data = [0u8; 40];
            data[0..32].copy_from_slice(addr);
            data[32..40].copy_from_slice(&score.to_le_bytes());
            hash(&data)
        }).collect();

        let mut layers = vec![current_layer.clone()];

        while current_layer.len() > 1 {
            let mut next_layer = Vec::with_capacity((current_layer.len() + 1) / 2);
            for chunk in current_layer.chunks(2) {
                if chunk.len() == 2 {
                    next_layer.push(hash_concat(&chunk[0], &chunk[1]));
                } else {
                    next_layer.push(hash_concat(&chunk[0], &chunk[0]));
                }
            }
            layers.push(next_layer.clone());
            current_layer = next_layer;
        }

        Self { root: current_layer[0], leaves: shares, layers, paid_at: HashMap::new() }
    }

    /// Generates an $O(\log N)$ Merkle inclusion proof for a specific miner address.
    /// Returns the leaf index (needed for left/right hashing reconstruction) and the proof array.
    fn generate_proof(&self, address: &[u8; 32]) -> Option<(usize, Vec<[u8; 32]>)> {
        let idx = self.leaves.iter().position(|&(a, _)| a == *address)?;
        let mut proof = Vec::new();
        let mut current_idx = idx;

        for layer in &self.layers[..self.layers.len() - 1] {
            let is_right = current_idx % 2 == 1;
            let sibling_idx = if is_right { current_idx - 1 } else { (current_idx + 1).min(layer.len() - 1) };
            proof.push(layer[sibling_idx]);
            current_idx /= 2;
        }
        Some((idx, proof))
    }
}

// ── Midwimble Payouts (merged mining) ───────────────────────────────────────
//
// When this pool merge-mines midwimble, every accepted share also earns one
// point of midwimble score for the midwimble address its miner gave: the
// third `mining.authorize` parameter, or `midwimble_address` over HTTP and
// WebRTC. A share from a miner who gave none counts toward the pool's own
// `--midwimble-address`, which is where every midwimble reward went before.
//
// Each job asks the midwimble node for a block paying the score table, and
// when one of the job's shares becomes that block, the scores it paid come
// out of the table: proportional payment, one midwimble block at a time.
//
// They come out when the block is found, and go back in if midwimble later
// replaces it (`reconcile_midwimble_blocks`). Midwimble's nodes replace runs
// of over-cap blocks on sight (midwimble `core/orphan.rs`), so a pool short
// of bonds loses blocks routinely, and its miners must not lose the score
// those blocks were to pay.
//
// Score is kept per midwimble address and credited by the connection that did
// the work. Naming somebody else's midstate address therefore gains nothing of
// theirs: the shares you submit pay your midwimble address, theirs pay theirs.

/// Midwimble score per midwimble address (canonical, lowercase).
const MW_SHARES_TABLE: TableDefinition<&str, u64> = TableDefinition::new("midwimble_shares");

/// Midwimble's PQ activation height: from this block on a midwimble block's
/// reward is a single PQ coinbase paying one address, so `/merge/job` takes
/// one `payout_pq` instead of a `payouts` list (midwimble
/// `core/turnstile.rs`, `Turnstile::exits_only`).
pub const MW_PQ_FROM: u64 = 87_000;

/// The `mwpq1…` address each score key wants midwimble paid to from
/// [`MW_PQ_FROM`] on, canonical. A miner who gave only a PQ address is keyed
/// by it, and the row is then its own address; one who gave both is keyed by
/// the legacy address it earns midwimble score under below activation.
const MW_PQ_TABLE: TableDefinition<&str, &str> = TableDefinition::new("midwimble_pq");

/// Midwimble blocks this pool found, for the dashboard, keyed by when (unix
/// milliseconds): JSON `{ height, timestamp, payouts: [{ address, weight }],
/// midstate_block, status }`. `status` is `pending` until the block settles
/// (`confirmed`) or is replaced (`orphaned`), or `unverified` if the node
/// could not tell it from another; a block recorded before tracking began
/// has none.
const MW_BLOCKS_TABLE: TableDefinition<u64, &str> = TableDefinition::new("midwimble_blocks");

/// Midwimble blocks this pool found that have not settled yet, keyed by the
/// midstate block whose proof of work they carry (hex), which midwimble's
/// explorer reports for every merge-mined block: JSON `{ height, row, paid:
/// [[address, score]] }`, `row` being the block's `MW_BLOCKS_TABLE` key and
/// `paid` the scores it took out of the table.
const MW_PENDING_TABLE: TableDefinition<&str, &str> = TableDefinition::new("midwimble_pending");

/// A midwimble block is settled once this many of the blocks from it to the
/// tip counted in full in fork choice: replacing it would take a heavier
/// branch than all of them.
const MW_SETTLED_FULL_WEIGHT: u64 = 10;

/// A midwimble block is settled, too, once more blocks than this bury it:
/// deeper than any midwimble node builds past (`core::orphan::
/// MAX_ORPHAN_DEPTH`), what settles it on a node that does not count
/// full-weight confirmations.
const MW_SETTLED_DEPTH: u64 = 100;

/// How many found midwimble blocks `/pool/stats` lists.
const MW_RECENT_BLOCKS: usize = 10;

/// A midwimble coinbase pays at most this many outputs (its `MAX_GROUP_OUTPUTS`).
const MW_MAX_OUTPUTS: usize = 32;

/// Payout weights sent to midwimble are fractions of this.
const MW_PAYOUT_SCALE: u128 = 1 << 50;

/// Co-bonds handed in through this pool, keyed by bond id (hex): JSON
/// `{ address, value, bonded_until, added }`. `address` is the midwimble
/// address the hand-in named for the bond's rewards, or empty. The first
/// hand-in sets it, and the pool takes one only for a bond its midwimble node
/// had never seen: until then only the bond's owner knows its script, so
/// nobody else can claim it.
const CO_BOND_CLAIMS_TABLE: TableDefinition<&str, &str> = TableDefinition::new("co_bond_claims");

/// How often the pool asks its midwimble node for its co-bonds (seconds).
const CO_BOND_POLL_SECS: u64 = 60;

/// What a pool gives the people who co-bond with it, in midwimble only
/// (`midstate pool --co-bond-reward --co-bond-fee-cut`). A co-bond is a
/// mining bond someone else locks on the pool's mining key: midwimble lets
/// each bond sign an even share of full-weight blocks, so the pool's blocks
/// count in full only while enough bonds stand behind its hashrate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoBondTerms {
    /// Percent of the pool's midwimble fee shared among the co-bonds signing
    /// for it, an even cut per bond, paid to the address each was handed in
    /// with.
    pub reward_percent: f64,
    /// Percentage points off a miner's midwimble fee for each co-bond signing
    /// for the pool that was handed in with its midwimble address. The fee
    /// never goes below zero.
    pub fee_cut: f64,
}

/// What a midwimble block's payouts take into account of the co-bonds: how
/// many sign for the pool, by the address each was handed in with.
#[derive(Clone, Debug, Default, PartialEq)]
struct CoBondPay {
    terms: CoBondTerms,
    bonds: Vec<(String, u64)>,
}

impl CoBondPay {
    /// Whether co-bonds change what a block pays.
    fn active(&self) -> bool {
        !self.bonds.is_empty() && (self.terms.reward_percent > 0.0 || self.terms.fee_cut > 0.0)
    }

    fn bonds_of(&self, address: &str) -> u64 {
        self.bonds.iter().find(|(a, _)| a == address).map_or(0, |(_, n)| *n)
    }
}

/// A percentage as parts per million, within `0..=cap`.
fn ppm(percent: f64, cap: u128) -> u128 {
    if percent.is_finite() {
        ((percent.clamp(0.0, 100.0) * 10_000.0).round() as u128).min(cap)
    } else {
        0
    }
}

/// A miner's midwimble fee, in parts per million: the pool's, less the cut
/// for each of its co-bonds that signs for the pool.
fn own_fee_ppm(fee_percent: f64, co: &CoBondPay, address: &str) -> u128 {
    let cut = ppm(co.terms.fee_cut, 1_000_000).saturating_mul(co.bonds_of(address) as u128);
    ppm(fee_percent, 999_999).saturating_sub(cut)
}

/// Each address's part of a midwimble block before the draw, out of
/// [`MW_PAYOUT_SCALE`], and what is left for the pool. A miner gets its share
/// of the score less its own fee ([`own_fee_ppm`]). Of the fees, the share the
/// pool gives co-bonders is cut evenly between the co-bonds signing for it,
/// and paid to the address each was handed in with.
fn payout_weights(fee_percent: f64, scores: &[(String, u64)], co: &CoBondPay) -> (Vec<(String, u64)>, u128) {
    let total_score: u128 = scores.iter().map(|(_, s)| *s as u128).sum();
    let mut weights: Vec<(String, u128)> = Vec::new();
    let mut paid = 0u128;
    if total_score > 0 {
        for (address, score) in scores.iter().filter(|(_, s)| *s > 0) {
            let share = MW_PAYOUT_SCALE * *score as u128 / total_score;
            let w = share * (1_000_000 - own_fee_ppm(fee_percent, co, address)) / 1_000_000;
            paid += w;
            weights.push((address.clone(), w));
        }
    }
    let fees = MW_PAYOUT_SCALE - paid;
    let signing: u128 = co.bonds.iter().map(|(_, n)| *n as u128).sum();
    if signing > 0 {
        let per_bond = fees * ppm(co.terms.reward_percent, 1_000_000) / 1_000_000 / signing;
        for (address, n) in &co.bonds {
            let w = per_bond * *n as u128;
            paid += w;
            match weights.iter_mut().find(|(a, _)| a == address) {
                Some((_, v)) => *v += w,
                None => weights.push((address.clone(), w)),
            }
        }
    }
    let weights = weights.into_iter().filter(|(_, w)| *w > 0).map(|(a, w)| (a, w as u64)).collect();
    (weights, MW_PAYOUT_SCALE - paid)
}

/// Checks a midwimble address the way midwimble decodes one (bech32m, `mw`,
/// version 1, scan and spend keys that are valid, non-identity Ristretto
/// points) and returns it in canonical lowercase.
///
/// Checking here matters: the midwimble node refuses a whole job if it can't
/// decode one payout, so a single bad address would stop the pool paying
/// anybody in midwimble.
pub fn parse_midwimble_address(s: &str) -> Result<String, String> {
    use curve25519_dalek::ristretto::CompressedRistretto;
    use curve25519_dalek::traits::IsIdentity;

    let s = s.trim();
    let lower = s.to_ascii_lowercase();
    if s != lower && s != s.to_ascii_uppercase() {
        return Err("mixed case".into());
    }
    let (hrp, data) = bech32m_decode(&lower)?;
    if hrp != "mw" {
        return Err("a midwimble address starts with mw1".into());
    }
    if data.len() != 97 || data[0] != 1 {
        return Err("not a version 1 midwimble address".into());
    }
    for key in [&data[1..33], &data[33..65]] {
        let point = CompressedRistretto::from_slice(key)
            .ok()
            .and_then(|c| c.decompress())
            .ok_or_else(|| "invalid key".to_string())?;
        if point.is_identity() {
            return Err("invalid key".into());
        }
    }
    Ok(lower)
}

/// Characters in a midwimble PQ address: `mwpq1`, then hex of
/// `version ‖ encapsulation key ‖ verifying key ‖ checksum`
/// (midwimble `core/lact/stealth.rs`, `PQ_ADDRESS_TEXT_LEN`).
const MW_PQ_ADDRESS_LEN: usize = 5 + 2 * (1 + 1_184 + 1_952 + 4);

/// Checks a midwimble PQ address the way midwimble decodes one (`mwpq1` plus
/// lowercase hex of version 1, a 1,184-byte encapsulation key, a 1,952-byte
/// verifying key, and a 4-byte SHAKE256 checksum) and returns it canonical.
///
/// Checking here matters for the same reason as
/// [`parse_midwimble_address`]: the midwimble node refuses a whole job if it
/// cannot decode one payout, and from activation the single payout is this
/// address. A miner also finds out at login rather than never being paid.
pub fn parse_midwimble_pq_address(s: &str) -> Result<String, String> {
    const PREFIX: &str = "mwpq1";
    const BODY: usize = 1 + 1_184 + 1_952;

    let s = s.trim();
    let body = s
        .strip_prefix(PREFIX)
        .ok_or_else(|| "a midwimble PQ address starts with mwpq1".to_string())?;
    if s.len() != MW_PQ_ADDRESS_LEN {
        return Err(format!(
            "a midwimble PQ address is {MW_PQ_ADDRESS_LEN} characters, not {}",
            s.len()
        ));
    }
    if !body.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
        return Err("a midwimble PQ address is lowercase hexadecimal after mwpq1".into());
    }
    let bytes = hex::decode(body).map_err(|_| "not hexadecimal".to_string())?;
    if bytes[0] != 1 {
        return Err("not a version 1 midwimble PQ address".into());
    }
    if bytes[BODY..] != pq_address_checksum(&bytes[..BODY]) {
        return Err("the checksum does not match; one character is mistyped".into());
    }
    Ok(format!("{PREFIX}{body}"))
}

/// Midwimble's PQ address checksum: the first four bytes of
/// `SHAKE256("midwimble.lact.address.v1" ‖ body)`.
fn pq_address_checksum(body: &[u8]) -> [u8; 4] {
    use sha3::digest::{ExtendableOutput, Update, XofReader};
    let mut hasher = sha3::Shake256::default();
    hasher.update(b"midwimble.lact.address.v1");
    hasher.update(body);
    let mut out = [0u8; 4];
    hasher.finalize_xof().read(&mut out);
    out
}

/// Decodes a lowercase bech32m string (BIP 350) into its prefix and bytes.
fn bech32m_decode(s: &str) -> Result<(String, Vec<u8>), String> {
    const CHARSET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";
    const BECH32M: u32 = 0x2bc8_30a3;

    let sep = s.rfind('1').ok_or_else(|| "not bech32".to_string())?;
    let (hrp, rest) = (&s[..sep], &s[sep + 1..]);
    if hrp.is_empty() || rest.len() < 6 || s.len() > 1023 || !hrp.bytes().all(|c| (33..=126).contains(&c)) {
        return Err("not bech32".into());
    }
    let mut values = Vec::with_capacity(rest.len());
    for c in rest.bytes() {
        let v = CHARSET.iter().position(|&x| x == c).ok_or_else(|| "invalid character".to_string())?;
        values.push(v as u8);
    }
    let mut checked: Vec<u8> = hrp.bytes().map(|c| c >> 5).collect();
    checked.push(0);
    checked.extend(hrp.bytes().map(|c| c & 31));
    checked.extend_from_slice(&values);
    if bech32_polymod(&checked) != BECH32M {
        return Err("bad checksum".into());
    }
    // Five-bit groups back to bytes; leftover bits must be zero padding.
    let (mut acc, mut bits, mut out) = (0u32, 0u32, Vec::new());
    for &v in &values[..values.len() - 6] {
        acc = ((acc << 5) | v as u32) & 0xfff;
        bits += 5;
        while bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    if bits >= 5 || (acc << (8 - bits)) & 0xff != 0 {
        return Err("bad padding".into());
    }
    Ok((hrp.to_string(), out))
}

fn bech32_polymod(values: &[u8]) -> u32 {
    const GEN: [u32; 5] = [0x3b6a_57b2, 0x2650_8e6d, 0x1ea1_19fa, 0x3d42_33dd, 0x2a14_62b3];
    let mut chk = 1u32;
    for &v in values {
        let top = chk >> 25;
        chk = ((chk & 0x01ff_ffff) << 5) ^ v as u32;
        for (i, g) in GEN.iter().enumerate() {
            if (top >> i) & 1 == 1 {
                chk ^= g;
            }
        }
    }
    chk
}

/// Coins smaller than 1/2^this of the block are not split any further by
/// [`split_with_floor`]: that is as close to proportional as a block gets.
const SPLIT_GRANULARITY_SHIFT: u32 = 8;
/// The most coinbase outputs [`split_with_floor`] makes by splitting coins.
const MAX_SPLIT_OUTPUTS: usize = 1_000;

/// Splits `distributable` among `shares` (address, score) in power-of-2 coins,
/// paying every miner with a positive score at least one coin.
///
/// # Reasoning
/// The greedy split handed out only `popcount(distributable)` coins (about 17
/// for a block reward), largest score first, so a miner with a few shares next
/// to larger miners often got no coin at all. Its own audit then reports
/// "omitted from payout array despite score" and disconnects, and while
/// disconnected it can never earn the score that would get it paid: it stays
/// locked out until the pool's next block. Paying everyone in the committed
/// tree something also keeps the audit's promise: score means a payout.
///
/// 1. Each miner's entitlement is `distributable * score / total`, rounded
///    down, the units left over going to the largest fractional parts (exact
///    largest-remainder apportionment). A miner whose share rounds to nothing
///    is lent one unit by the miner owed the most.
/// 2. Each miner first gets the largest power-of-2 coin within its
///    entitlement, so every miner is in the coinbase with at least half of what
///    it is owed.
/// 3. The rest goes out largest coin first, each to the miner still owed the
///    most. A coin worth more than that miner is owed is split in two (one more
///    output) until it fits, or until it is under 1/2^[`SPLIT_GRANULARITY_SHIFT`]
///    of the block. Every payout ends within that of its exact share (give or
///    take a few units of rounding). The coinbase holds one output per miner,
///    up to 64 more for the rest, and one per split; splitting stops at
///    [`MAX_SPLIT_OUTPUTS`].
///
/// Score deductions after a found block follow the coins actually paid, so
/// what rounding remains still evens out over later blocks.
///
/// Returns `None` (the caller keeps the greedy split) only when there is
/// nothing to split, or more miners than units to pay, which no real block
/// reward reaches.
fn split_with_floor(distributable: u64, shares: &[([u8; 32], u64)]) -> Option<Vec<([u8; 32], u64)>> {
    let miners: Vec<([u8; 32], u64)> = shares.iter().copied().filter(|(_, s)| *s > 0).collect();
    if miners.is_empty() || distributable == 0 || miners.len() as u64 > distributable {
        return None;
    }
    let d = distributable as u128;
    let total: u128 = miners.iter().map(|(_, s)| *s as u128).sum();

    // 1. Entitlements: the floor of each exact share, remainder by largest fraction.
    let mut owed: Vec<u128> = miners.iter().map(|(_, s)| d * *s as u128 / total).collect();
    let mut spare = d - owed.iter().sum::<u128>();
    let mut by_fraction: Vec<usize> = (0..miners.len()).collect();
    by_fraction.sort_by(|&a, &b| {
        let fa = d * miners[a].1 as u128 % total;
        let fb = d * miners[b].1 as u128 % total;
        fb.cmp(&fa).then(miners[a].0.cmp(&miners[b].0))
    });
    for &i in &by_fraction {
        if spare == 0 {
            break;
        }
        owed[i] += 1;
        spare -= 1;
    }
    // Ties go to the lower address, so the split is the same on every run.
    let most_owed = |owed: &[u128]| {
        (0..miners.len())
            .max_by(|&a, &b| owed[a].cmp(&owed[b]).then(miners[b].0.cmp(&miners[a].0)))
            .expect("miners is not empty")
    };
    // There are no more miners than units, so while anyone is owed nothing,
    // someone else is owed at least two.
    for i in 0..miners.len() {
        if owed[i] == 0 {
            let j = most_owed(&owed);
            owed[j] -= 1;
            owed[i] = 1;
        }
    }

    // 2. A floor coin each: the largest power of two within the entitlement.
    let mut coins = Vec::with_capacity(2 * miners.len() + 64);
    let mut left = d;
    for (i, (addr, _)) in miners.iter().enumerate() {
        let coin = 1u128 << (127 - owed[i].leading_zeros());
        coins.push((*addr, coin as u64));
        left -= coin;
        owed[i] -= coin;
    }

    // 3. The rest, largest coin first, to whoever is still owed the most.
    let small = (d >> SPLIT_GRANULARITY_SHIFT).max(1);
    let mut pending: std::collections::BinaryHeap<u128> = crate::core::types::decompose_value(left as u64)
        .into_iter()
        .map(u128::from)
        .collect();
    while let Some(coin) = pending.pop() {
        let i = most_owed(&owed);
        if coin > owed[i] && coin > small && coins.len() + pending.len() + 2 <= MAX_SPLIT_OUTPUTS {
            pending.push(coin / 2);
            pending.push(coin / 2);
            continue;
        }
        coins.push((miners[i].0, coin as u64));
        owed[i] = owed[i].saturating_sub(coin);
    }
    Some(coins)
}

/// Splits `total` among `owners` (sorted by address) in proportion to score,
/// paying at most `slots_total` of them. An owner with at least
/// 1/`slots_total` of the score is paid its share exactly. The rest share the
/// remaining outputs by systematic sampling: laid end to end, each spanning
/// its score, with the outputs at evenly spaced points from `offset`, so each
/// one's *expected* payment is exactly its share. Returns the payments and
/// what rounding left over. (Midwimble's own pool pays the same way.)
fn allocate<'a>(
    total: u128,
    owners: &[(&'a str, u64)],
    offset: u128,
    slots_total: usize,
) -> (Vec<(&'a str, u128)>, u128) {
    let weight: u128 = owners.iter().map(|(_, w)| *w as u128).sum();
    if weight == 0 {
        return (Vec::new(), total);
    }
    let slots_total = slots_total as u128;
    let (mut paid, mut small, mut exact) = (Vec::new(), Vec::new(), 0u128);
    for (key, w) in owners {
        let w = *w as u128;
        if w * slots_total >= weight {
            let amount = total * w / weight;
            exact += amount;
            paid.push((*key, amount));
        } else if w > 0 {
            small.push((*key, w));
        }
    }
    let rest = total - exact;
    if small.is_empty() {
        return (paid, rest);
    }
    // At least one output is left: owners of 1/slots_total or more can fill
    // every output only by holding all the score, and then `small` is empty.
    let slots = slots_total - paid.len() as u128;
    let small_weight: u128 = small.iter().map(|(_, w)| *w).sum();
    let offset = offset % small_weight;
    let first_slot_at = |x: u128| -> u128 {
        if x <= offset {
            0
        } else {
            (x - offset).div_ceil(small_weight).min(slots)
        }
    };
    let slot_value = rest / slots;
    let mut before = 0u128;
    for (key, w) in small {
        let from = first_slot_at(slots * before);
        before += w;
        let to = first_slot_at(slots * before);
        if to > from {
            paid.push((key, (to - from) * slot_value));
        }
    }
    paid.sort_by(|a, b| a.0.cmp(b.0));
    (paid, rest - slots * slot_value)
}

/// Records the `mwpq1…` address a score key wants midwimble paid to from
/// [`MW_PQ_FROM`] on.
fn set_midwimble_pq(db: &Database, key: &str, pq: &str) -> anyhow::Result<()> {
    let txn = db.begin_write()?;
    {
        let mut table = txn.open_table(MW_PQ_TABLE)?;
        table.insert(key, pq)?;
    }
    txn.commit()?;
    Ok(())
}

/// Every score key's PQ address, as (score key, `mwpq1…`).
fn midwimble_pq_entries(db: &Database) -> Vec<(String, String)> {
    let Ok(txn) = db.begin_read() else { return Vec::new() };
    let Ok(table) = txn.open_table(MW_PQ_TABLE) else { return Vec::new() };
    let Ok(rows) = table.iter() else { return Vec::new() };
    rows.flatten()
        .map(|(k, v)| (k.value().to_string(), v.value().to_string()))
        .collect()
}

/// The one owner a midwimble block pays from [`MW_PQ_FROM`] on.
#[derive(Clone, Debug, PartialEq)]
struct PqDraw {
    /// The score key whose score this block spends; `None` when the winner is
    /// the pool, paid out of its fee.
    key: Option<String>,
    /// The `mwpq1…` address the block pays.
    address: String,
    /// The winner's weight out of the eligible total.
    weight: u64,
    /// How many owners were in the draw, the pool among them.
    eligible: usize,
}

/// Draws the single owner a midwimble block pays from [`MW_PQ_FROM`] on:
/// weighted by score, over the owners that gave a PQ address, the pool's fee
/// weight among them, by a seed the pool cannot re-roll (derived from the
/// midstate and midwimble tips and the score root; see `plan_merge`).
///
/// `None` when nobody is eligible: no miner gave a PQ address and the pool
/// has none or keeps no fee.
fn pq_draw(
    fee_percent: f64,
    pool_pq: Option<&str>,
    scores: &[(String, u64)],
    pq: &[(String, String)],
    seed: &[u8; 32],
) -> Option<PqDraw> {
    let mut owners: Vec<(Option<String>, String, u64)> = scores
        .iter()
        .filter(|(_, s)| *s > 0)
        .filter_map(|(key, score)| {
            let address = match pq.iter().find(|(k, _)| k == key) {
                Some((_, a)) => a.clone(),
                // A miner that gave only a PQ address is keyed by it.
                None if key.starts_with("mwpq1") => key.clone(),
                None => return None,
            };
            Some((Some(key.clone()), address, *score))
        })
        .collect();
    if let Some(address) = pool_pq {
        let fee = (MW_PAYOUT_SCALE * u128::from(ppm(fee_percent, 999_999)) / 1_000_000) as u64;
        if fee > 0 {
            owners.push((None, address.to_string(), fee));
        }
        // A pool that keeps no fee still needs a payee. At `--midwimble-fee 0`
        // its weight was zero, the entry was dropped, and with no miner holding
        // a PQ address the draw came out empty: the pool then refused the job it
        // was configured to serve and mined midstate alone. Weight 1 makes it
        // eligible only when nobody else is (any miner's score dwarfs it), so
        // the fee stays truly 0% once miners supply PQ addresses.
        if owners.is_empty() {
            owners.push((None, address.to_string(), 1));
        }
    }
    if owners.is_empty() {
        return None;
    }
    // Sorted so the draw depends only on the weights and the seed; the pool's
    // own entry has no key and sorts first within its address.
    owners.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
    let total: u128 = owners.iter().map(|(_, _, w)| u128::from(*w)).sum();
    if total == 0 {
        return None;
    }
    let eligible = owners.len();
    let mut pick = u128::from_be_bytes(seed[..16].try_into().expect("32 bytes")) % total;
    for (key, address, weight) in owners {
        if pick < u128::from(weight) {
            return Some(PqDraw { key, address, weight, eligible });
        }
        pick -= u128::from(weight);
    }
    None
}

/// What a job's midwimble block pays, as `(address, weight)` out of
/// [`MW_PAYOUT_SCALE`]: the pool's fee and any rounding to the pool's own
/// address, and the rest by midwimble score (see [`allocate`]), at most
/// [`MW_MAX_OUTPUTS`] in all. With no score yet, everything goes to the pool.
/// Co-bonds signing for the pool cut their owners' fee and share in it
/// ([`payout_weights`]), when the pool offers either.
fn merge_payouts(
    fee_percent: f64,
    pool: &str,
    scores: &[(String, u64)],
    seed: &[u8; 32],
    co: &CoBondPay,
) -> Vec<(String, u64)> {
    // Scores are keyed by whichever address the miner gave. Below activation a
    // block can only pay legacy addresses — a PQ one anywhere in the list makes
    // midwimble refuse the whole job — so those owners wait for activation,
    // where the draw pays their PQ address instead.
    let scores: Vec<(String, u64)> = scores
        .iter()
        .filter(|(address, _)| address.starts_with("mw1"))
        .cloned()
        .collect();
    let scores = scores.as_slice();
    let (weights, kept) = if co.active() {
        payout_weights(fee_percent, scores, co)
    } else {
        let fee = MW_PAYOUT_SCALE * ppm(fee_percent, 999_999) / 1_000_000;
        (scores.to_vec(), fee)
    };
    let mut owners: Vec<(&str, u64)> = weights
        .iter()
        .filter(|(_, s)| *s > 0)
        .map(|(a, s)| (a.as_str(), *s))
        .collect();
    owners.sort();
    let mut offset = [0u8; 16];
    offset.copy_from_slice(&seed[..16]);
    let (miners, dust) = allocate(MW_PAYOUT_SCALE - kept, &owners, u128::from_be_bytes(offset), MW_MAX_OUTPUTS - 1);
    let mut payouts: Vec<(String, u64)> = miners.into_iter().map(|(a, w)| (a.to_string(), w as u64)).collect();
    let to_pool = (kept + dust) as u64;
    if to_pool > 0 {
        match payouts.iter_mut().find(|(a, _)| a == pool) {
            Some((_, w)) => *w += to_pool,
            None => payouts.push((pool.to_string(), to_pool)),
        }
    }
    payouts
}

/// The midwimble score table's positive entries.
fn midwimble_scores(db: &Database) -> Vec<(String, u64)> {
    let Ok(txn) = db.begin_read() else { return Vec::new() };
    let Ok(table) = txn.open_table(MW_SHARES_TABLE) else { return Vec::new() };
    let Ok(rows) = table.iter() else { return Vec::new() };
    rows.flatten()
        .map(|(a, s)| (a.value().to_string(), s.value()))
        .filter(|(_, s)| *s > 0)
        .collect()
}

/// One midwimble address's score: what the pool's next midwimble block pays
/// it in proportion to.
fn midwimble_score(db: &Database, address: &str) -> u64 {
    db.begin_read()
        .ok()
        .and_then(|txn| txn.open_table(MW_SHARES_TABLE).ok())
        .and_then(|t| t.get(address).ok().flatten().map(|v| v.value()))
        .unwrap_or(0)
}

/// Takes the scores a midwimble block paid out of the table, or, with
/// `restore`, puts them back when that block wasn't accepted after all.
fn settle_midwimble_scores(db: &Database, paid: &[(String, u64)], restore: bool) -> anyhow::Result<()> {
    let txn = db.begin_write()?;
    {
        let mut table = txn.open_table(MW_SHARES_TABLE)?;
        for (address, score) in paid {
            let current = table.get(address.as_str())?.map(|v| v.value()).unwrap_or(0);
            let next = if restore { current.saturating_add(*score) } else { current.saturating_sub(*score) };
            if next == 0 {
                table.remove(address.as_str())?;
            } else {
                table.insert(address.as_str(), next)?;
            }
        }
    }
    txn.commit()?;
    Ok(())
}

/// Midwimble's next block height, from the node's `/state` (its tip's height
/// plus one). The error is a reason, not a refusal: a caller falls back to the
/// legacy payment shape, which a node on the other side of activation refuses.
async fn midwimble_next_height(client: &reqwest::Client, rpc: &str) -> Result<u64, String> {
    let res = client
        .get(format!("{rpc}/state"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("midwimble node unreachable: {e}"))?;
    let body: serde_json::Value = res
        .json()
        .await
        .map_err(|e| format!("unreadable answer: {e}"))?;
    body["height"]
        .as_u64()
        .map(|height| height + 1)
        .ok_or_else(|| "the node does not say its height".to_string())
}

/// The midwimble node's answer to `POST /merge/job`.
struct MergeJobReply {
    commitment: String,
    mining_hash: String,
    target: [u8; 32],
    height: Option<u64>,
    /// Over-cap blocks that block would replace, if the node says.
    orphans: u64,
    /// What that block mints, if the node says.
    reward: Option<u64>,
    /// The proof of work midwimble requires of that block. A node that
    /// predates Midstate Walk does not say, and wants the BLAKE3 chain.
    pow: crate::core::types::PowAlgo,
}

/// Reads the `pow` field of a midwimble job.
fn parse_merge_pow(job: &serde_json::Value) -> Result<crate::core::types::PowAlgo, String> {
    use crate::core::types::PowAlgo;
    match job.get("pow").and_then(|v| v.as_str()) {
        None | Some("blake3-chain") => Ok(PowAlgo::Blake3Chain),
        Some("walk") => Ok(PowAlgo::Walk),
        Some(other) => Err(format!("midwimble wants an unknown proof of work: {other}")),
    }
}

/// Asks the midwimble node for a block paying `payouts`, or, from activation,
/// the single PQ address `payout_pq` (midwimble then pays one drawn winner).
async fn request_merge_job(
    client: &reqwest::Client,
    rpc: &str,
    payouts: &[(String, u64)],
    payout_pq: Option<&str>,
) -> Result<MergeJobReply, String> {
    let payouts: Vec<serde_json::Value> = payouts
        .iter()
        .map(|(address, weight)| serde_json::json!({ "address": address, "weight": weight }))
        .collect();
    let mut body = serde_json::json!({ "payouts": payouts });
    if let Some(address) = payout_pq {
        body["payout_pq"] = serde_json::json!(address);
    }
    let res = client
        .post(format!("{rpc}/merge/job"))
        .timeout(Duration::from_secs(5))
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("midwimble node unreachable: {e}"))?;
    let status = res.status();
    let job: serde_json::Value = res.json().await.map_err(|e| format!("unreadable answer: {e}"))?;
    if !status.is_success() {
        return Err(job["error"].as_str().map(str::to_string).unwrap_or_else(|| format!("HTTP {status}")));
    }
    let field = |k: &str| job[k].as_str().unwrap_or_default().to_string();
    let (commitment, mining_hash) = (field("commitment"), field("mining_hash"));
    let mut target = [0u8; 32];
    if commitment.len() != 64 || mining_hash.len() != 64 || hex::decode_to_slice(field("target"), &mut target).is_err() {
        return Err(format!("unusable job: {job}"));
    }
    let pow = parse_merge_pow(&job)?;
    Ok(MergeJobReply {
        commitment,
        mining_hash,
        target,
        height: job["height"].as_u64(),
        orphans: job["orphans"].as_u64().unwrap_or(0),
        reward: job["reward"].as_u64(),
        pow,
    })
}

/// Gets this job's midwimble block from the midwimble node, paying the score
/// table, and returns the commitment to plant in a coinbase salt with the
/// job's merge details (`commit_index` is set where it is planted).
///
/// Every failure is soft. If the node refuses the miners' payouts, the job
/// pays the pool's own address, as before per-miner payouts, and says why in
/// its `note`; if it refuses that too, or can't be reached, the reason: the
/// pool mines midstate alone.
///
/// One nonce's work counts for both chains only if both ask for the same
/// proof of work. Around Midstate Walk's activation one chain may have
/// switched before the other; until both have, the job mines midstate alone.
async fn plan_merge(
    db: &Database,
    client: &reqwest::Client,
    rpc: &str,
    pool: &str,
    pool_pq: Option<&str>,
    fee_percent: f64,
    seed: &[u8; 32],
    pow: crate::core::types::PowAlgo,
    co: &CoBondPay,
) -> Result<(String, MergeCommit), String> {
    let scores = midwimble_scores(db);
    // Which side of midwimble's activation this block is on decides its
    // shape: from `MW_PQ_FROM` on, the reward is one PQ coinbase paying one
    // address, and a payout list is not valid there. The node's tip is the
    // only place to learn it before asking for the job.
    let next = midwimble_next_height(client, rpc).await;
    let pq_blocks = matches!(&next, Ok(height) if *height >= MW_PQ_FROM);
    let (reply, paid, payouts, note) = if pq_blocks {
        let pq = midwimble_pq_entries(db);
        let Some(draw) = pq_draw(fee_percent, pool_pq, &scores, &pq, seed) else {
            let e = format!(
                "midwimble block {} pays one PQ address, and neither a miner nor this pool \
                 gave one (--midwimble-pq-address)",
                next.as_ref().copied().unwrap_or(MW_PQ_FROM)
            );
            tracing::warn!("{e}; mining midstate alone");
            return Err(e);
        };
        let reply = match request_merge_job(client, rpc, &[], Some(&draw.address)).await {
            Ok(reply) => reply,
            Err(e) => {
                tracing::warn!("midwimble job refused ({e}); mining midstate alone");
                return Err(e);
            }
        };
        // The block pays one owner, so it spends that owner's score; the pool
        // is paid out of its fee and spends none.
        let paid = match &draw.key {
            Some(key) => vec![(key.clone(), draw.weight)],
            None => Vec::new(),
        };
        let note = draw.key.is_none().then(|| {
            "no miner gave a midwimble PQ address, so this block pays the pool's own".to_string()
        });
        (reply, paid, vec![(draw.address, draw.weight)], note)
    } else {
        let payouts = merge_payouts(fee_percent, pool, &scores, seed, co);
        let pool_only = payouts.len() == 1 && payouts[0].0 == pool;
        match request_merge_job(client, rpc, &payouts, None).await {
            Ok(reply) => (reply, scores, payouts, None),
            Err(e) if pool_only => {
                tracing::warn!("midwimble job refused ({e}); mining midstate alone");
                return Err(e);
            }
            Err(e) => {
                tracing::warn!("midwimble refused this job's payouts ({e}); paying the pool's own address instead");
                let fallback = vec![(pool.to_string(), 1)];
                match request_merge_job(client, rpc, &fallback, None).await {
                    Ok(reply) => {
                        let note = format!("the node refused the miners' payouts ({e}), so this block pays the pool's own address");
                        (reply, Vec::new(), fallback, Some(note))
                    }
                    Err(e) => {
                        tracing::warn!("midwimble job refused ({e}); mining midstate alone");
                        return Err(e);
                    }
                }
            }
        }
    };
    if reply.pow != pow {
        let e = format!(
            "midwimble's next block takes the {} proof of work and this job's takes {}; \
             merged mining resumes once both chains use the same one",
            reply.pow.name(),
            pow.name()
        );
        tracing::warn!("{e}; mining midstate alone");
        return Err(e);
    }
    Ok((
        reply.commitment,
        MergeCommit {
            mining_hash: reply.mining_hash,
            target: reply.target,
            commit_index: 0,
            paid: Arc::new(paid),
            claimed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            height: reply.height,
            orphans: reply.orphans,
            reward: reply.reward,
            payouts: Arc::new(payouts),
            note,
        },
    ))
}

/// Records a midwimble block this pool found, at `height`, carrying the proof
/// of work of the midstate block `midstate_block` (hex): a row for the
/// dashboard and, while its height is known, an entry that watches it until
/// it settles or is replaced (`reconcile_midwimble_blocks`), with `paid`, the
/// scores it took out of the table.
fn record_midwimble_block(
    db: &Database,
    height: Option<u64>,
    merge: &MergeCommit,
    midstate_block: &str,
    paid: &[(String, u64)],
) -> anyhow::Result<()> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let payouts: Vec<serde_json::Value> = merge
        .payouts
        .iter()
        .map(|(address, weight)| serde_json::json!({ "address": address, "weight": weight }))
        .collect();
    let row = serde_json::json!({
        "height": height,
        "timestamp": now.as_secs(),
        "payouts": payouts,
        "midstate_block": midstate_block,
        "status": height.map(|_| "pending"),
    })
    .to_string();
    let txn = db.begin_write()?;
    {
        let mut table = txn.open_table(MW_BLOCKS_TABLE)?;
        let mut key = now.as_millis() as u64;
        while table.get(key)?.is_some() {
            key += 1;
        }
        table.insert(key, row.as_str())?;
        if let Some(height) = height {
            let entry =
                serde_json::json!({ "height": height, "row": key, "paid": paid }).to_string();
            txn.open_table(MW_PENDING_TABLE)?
                .insert(midstate_block, entry.as_str())?;
        }
    }
    txn.commit()?;
    Ok(())
}

/// Whether a midwimble block, as midwimble's explorer describes it, has
/// settled: buried under [`MW_SETTLED_FULL_WEIGHT`] blocks that counted in
/// full, deeper than [`MW_SETTLED_DEPTH`], or below a finalized checkpoint.
fn midwimble_block_settled(block: &serde_json::Value) -> bool {
    block["finalized"].as_bool() == Some(true)
        || block["full_weight_confirmations"]
            .as_u64()
            .is_some_and(|n| n >= MW_SETTLED_FULL_WEIGHT)
        || block["confirmations"]
            .as_u64()
            .is_some_and(|n| n > MW_SETTLED_DEPTH)
}

/// What becomes of a pending midwimble block of this pool's, at `height` and
/// carrying the proof of work of the midstate block `ours` (hex), from what
/// the node's explorer shows at that height (`None`: no block to show) and
/// the node's `/state` height (its tip's height plus one, so `node_height -
/// height` blocks bury the one at `height`, itself included): `"confirmed"`,
/// `"orphaned"` (its scores go back), `"unverified"`, or `None` to keep
/// watching it.
///
/// Another block at its height counts as having replaced it only once that
/// block has settled in turn, so a fork still being decided never gives the
/// scores back while the pool's block may yet win.
fn midwimble_block_fate(
    ours: &str,
    height: u64,
    shown: Option<&serde_json::Value>,
    node_height: Option<u64>,
) -> Option<&'static str> {
    // More than MW_SETTLED_DEPTH blocks deep: whatever holds the height keeps it.
    let deep = node_height.is_some_and(|n| n > height.saturating_add(MW_SETTLED_DEPTH));
    // No block to show (an endpoint with no explorer, such as the desktop
    // wallet's, or a chain not back up to this height), or an explorer that
    // does not say which blocks are merge-mined: nothing tells the pool's
    // block from another, so it is let go unrefunded once nothing could
    // replace it any more.
    let Some((block, merged)) = shown.and_then(|b| Some((b, b.get("merged")?))) else {
        return deep.then_some("unverified");
    };
    let settled = deep || midwimble_block_settled(block);
    if merged["midstate_block"].as_str() == Some(ours) {
        settled.then_some("confirmed")
    } else if block["hash"].is_string() {
        settled.then_some("orphaned")
    } else {
        None
    }
}

/// One reconciliation at a time: they are spawned beside the job loop.
static MW_RECONCILING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Settles the midwimble blocks this pool found (`MW_PENDING_TABLE`) against
/// the midwimble node's chain ([`midwimble_block_fate`]). A block still there
/// that has settled ([`midwimble_block_settled`]) is confirmed, and no longer
/// watched. One whose height now holds another block, settled in turn, was
/// replaced: the scores it took go back into the table, for the pool's next
/// block to pay. Anything unclear (the node unreachable, the chain not back
/// up to the block's height, a fork not yet decided) leaves the block pending
/// for the next try, so a block is never refunded on a guess. A block the
/// node cannot tell from others (an endpoint without midwimble's explorer,
/// such as the desktop wallet's) is given up on, unrefunded, once the chain
/// is past any node's orphaning depth above it.
///
/// The pool knows its block by the midstate block that carries its proof of
/// work, which midwimble's explorer reports for a merge-mined block
/// (`merged.midstate_block`).
async fn reconcile_midwimble_blocks(
    state: &Arc<PoolState>,
    client: &reqwest::Client,
) -> Result<(), String> {
    let Some(rpc) = state.midwimble_rpc.as_deref() else {
        return Ok(());
    };
    let node_height = match client
        .get(format!("{rpc}/state"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
    {
        Ok(r) => r
            .json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|s| s["height"].as_u64()),
        Err(_) => None,
    };
    let pending: Vec<(String, serde_json::Value)> = {
        let txn = state.db.begin_read().map_err(|e| e.to_string())?;
        let table = txn
            .open_table(MW_PENDING_TABLE)
            .map_err(|e| e.to_string())?;
        let rows = table.iter().map_err(|e| e.to_string())?;
        rows.flatten()
            .map(|(k, v)| {
                (
                    k.value().to_string(),
                    serde_json::from_str(v.value()).unwrap_or_default(),
                )
            })
            .collect()
    };
    let mut resolved: Vec<(String, serde_json::Value, &str)> = Vec::new();
    for (midstate_block, entry) in pending {
        let Some(height) = entry["height"].as_u64() else {
            continue;
        };
        let Ok(resp) = client
            .get(format!("{rpc}/explorer/block/{height}"))
            .timeout(Duration::from_secs(5))
            .send()
            .await
        else {
            continue;
        };
        // Not found: no block at that height, or no explorer at all. Any
        // other failure says nothing, so the block waits for the next try.
        let shown = match resp.status() {
            s if s.is_success() => match resp.json::<serde_json::Value>().await {
                Ok(block) => Some(block),
                Err(_) => continue,
            },
            reqwest::StatusCode::NOT_FOUND => None,
            _ => continue,
        };
        if let Some(status) =
            midwimble_block_fate(&midstate_block, height, shown.as_ref(), node_height)
        {
            resolved.push((midstate_block, entry, status));
        }
    }
    if resolved.is_empty() {
        return Ok(());
    }
    let txn = state.db.begin_write().map_err(|e| e.to_string())?;
    {
        let mut pending = txn
            .open_table(MW_PENDING_TABLE)
            .map_err(|e| e.to_string())?;
        let mut rows = txn.open_table(MW_BLOCKS_TABLE).map_err(|e| e.to_string())?;
        let mut scores = txn.open_table(MW_SHARES_TABLE).map_err(|e| e.to_string())?;
        for (key, entry, status) in &resolved {
            // Once only, whichever reconciliation gets there first.
            if pending
                .remove(key.as_str())
                .map_err(|e| e.to_string())?
                .is_none()
            {
                continue;
            }
            if let Some(row_key) = entry["row"].as_u64() {
                let row = rows
                    .get(row_key)
                    .map_err(|e| e.to_string())?
                    .and_then(|v| serde_json::from_str::<serde_json::Value>(v.value()).ok());
                if let Some(mut row) = row {
                    row["status"] = serde_json::json!(status);
                    rows.insert(row_key, row.to_string().as_str())
                        .map_err(|e| e.to_string())?;
                }
            }
            let height = entry["height"].as_u64().unwrap_or(0);
            match *status {
                "confirmed" => {
                    tracing::info!("midwimble block {height} has settled");
                    continue;
                }
                "unverified" => {
                    tracing::info!(
                        "midwimble block {height} is past the orphaning depth, but the node cannot tell it from another; no longer watched"
                    );
                    continue;
                }
                _ => {}
            }
            let paid = entry["paid"].as_array().cloned().unwrap_or_default();
            for p in &paid {
                let (Some(address), Some(score)) = (p[0].as_str(), p[1].as_u64()) else {
                    continue;
                };
                let current = scores
                    .get(address)
                    .map_err(|e| e.to_string())?
                    .map(|v| v.value())
                    .unwrap_or(0);
                scores
                    .insert(address, current.saturating_add(score))
                    .map_err(|e| e.to_string())?;
            }
            tracing::warn!(
                "midwimble block {height} was replaced; the scores it took from {} address(es) are back, for the next block to pay",
                paid.len()
            );
        }
    }
    txn.commit().map_err(|e| e.to_string())?;
    Ok(())
}

/// The dashboard's midwimble section: `null` unless this pool merge-mines.
async fn midwimble_stats(state: &PoolState) -> serde_json::Value {
    let (Some(_), Some(pool_mw)) = (&state.midwimble_rpc, &state.midwimble_address) else {
        return serde_json::Value::Null;
    };
    let status = state.merge_status.read().await.clone();
    // The current job's midwimble block: what it mints and its target, for
    // the dashboard's estimates (what the next block pays each address, and
    // how often the pool finds one). Nothing new to compute or store.
    let (reward, target) = {
        let job = state.current_job.read().await;
        let merge = job.as_ref().and_then(|j| j.midwimble.as_ref());
        (
            merge.and_then(|m| m.reward),
            merge.map(|m| hex::encode(m.target)),
        )
    };
    let mut scores = midwimble_scores(&state.db);
    scores.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let total_score: u64 = scores.iter().map(|(_, s)| *s).sum();
    // With co-bonds cutting fees or sharing them, what each address's part
    // of the next block is before the draw, for the dashboard's estimate.
    let co = {
        let cache = state.co_bonds.read().await;
        co_bond_pay(&state.db, state.co_bond_terms, cache.node.as_ref())
    };
    let next_weights = co.active().then(|| {
        payout_weights(state.midwimble_fee_percent, &scores, &co)
            .0
            .into_iter()
            .map(|(address, weight)| serde_json::json!({ "address": address, "weight": weight }))
            .collect::<Vec<_>>()
    });
    let (mut blocks_found, mut blocks_orphaned, mut recent) = (0usize, 0usize, Vec::new());
    if let Ok(txn) = state.db.begin_read() {
        if let Ok(table) = txn.open_table(MW_BLOCKS_TABLE) {
            if let Ok(rows) = table.iter() {
                for row in rows.rev().flatten() {
                    blocks_found += 1;
                    let block = serde_json::from_str::<serde_json::Value>(row.1.value()).ok();
                    if block.as_ref().is_some_and(|b| b["status"] == "orphaned") {
                        blocks_orphaned += 1;
                    }
                    if recent.len() < MW_RECENT_BLOCKS {
                        recent.extend(block);
                    }
                }
            }
        }
    }
    serde_json::json!({
        "pool_address": pool_mw,
        "active": status.active,
        "note": status.note,
        "height": status.height,
        // Over-cap blocks at midwimble's tip the current job's block would
        // replace: it builds on the block before them.
        "orphans": status.orphans,
        "updated": status.updated,
        "reward": reward,
        "target": target,
        "fee_percent": state.midwimble_fee_percent,
        "co_bond_fee_cut": state.co_bond_terms.fee_cut,
        "co_bond_reward_percent": state.co_bond_terms.reward_percent,
        "co_bonds_paid": co.bonds.iter().map(|(_, n)| n).sum::<u64>(),
        "next_weights": next_weights,
        "scores": scores
            .iter()
            .map(|(address, score)| serde_json::json!({ "address": address, "score": score }))
            .collect::<Vec<_>>(),
        "total_score": total_score,
        "blocks_found": blocks_found,
        // Of those, the ones midwimble replaced: their scores went back.
        "blocks_orphaned": blocks_orphaned,
        "recent_blocks": recent,
    })
}

// ── Co-bonds ────────────────────────────────────────────────────────────────

/// The midwimble node's co-bonds and mining key, as the pool last read them.
#[derive(Clone, Debug, Default)]
struct CoBondCache {
    /// The node's answer to `GET /co-bonds`, once it gave one.
    node: Option<serde_json::Value>,
    /// Why it gave none, when it did not.
    error: Option<String>,
}

/// Asks the midwimble node for its mining key and co-bonds.
async fn refresh_co_bonds(state: &PoolState, client: &reqwest::Client) {
    let Some(rpc) = &state.midwimble_rpc else { return };
    let cache = match client.get(format!("{rpc}/co-bonds")).send().await {
        Ok(r) if r.status().is_success() => match r.json::<serde_json::Value>().await {
            Ok(v) => CoBondCache { node: Some(v), error: None },
            Err(e) => CoBondCache { node: None, error: Some(format!("the midwimble node's answer was unreadable: {e}")) },
        },
        Ok(r) if r.status() == reqwest::StatusCode::NOT_FOUND => CoBondCache {
            node: None,
            error: Some("this pool's midwimble node predates co-bonds handed in while it runs".into()),
        },
        Ok(r) => {
            let status = r.status();
            let v: serde_json::Value = r.json().await.unwrap_or_default();
            let why = v["error"].as_str().map(str::to_string).unwrap_or_else(|| format!("the midwimble node answered {status}"));
            CoBondCache { node: None, error: Some(why) }
        }
        Err(e) => CoBondCache { node: None, error: Some(format!("the midwimble node did not answer: {e}")) },
    };
    *state.co_bonds.write().await = cache;
}

/// Every claim, by bond id (hex).
fn co_bond_claims(db: &Database) -> HashMap<String, serde_json::Value> {
    let Ok(txn) = db.begin_read() else { return HashMap::new() };
    let Ok(table) = txn.open_table(CO_BOND_CLAIMS_TABLE) else { return HashMap::new() };
    let Ok(rows) = table.iter() else { return HashMap::new() };
    rows.flatten()
        .filter_map(|(k, v)| Some((k.value().to_string(), serde_json::from_str(v.value()).ok()?)))
        .collect()
}

/// What the co-bonds signing for the pool do to a block's payouts: those the
/// node holds as registered, by the address each was handed in with.
fn co_bond_pay(db: &Database, terms: CoBondTerms, node: Option<&serde_json::Value>) -> CoBondPay {
    let Some(node) = node else { return CoBondPay { terms, bonds: Vec::new() } };
    let claims = co_bond_claims(db);
    let mut by: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    for b in node["co_bonds"].as_array().into_iter().flatten() {
        if b["phase"] != "registered" {
            continue;
        }
        let address = b["bond_id"]
            .as_str()
            .and_then(|id| claims.get(id))
            .and_then(|c| c["address"].as_str())
            .filter(|a| !a.is_empty());
        if let Some(address) = address {
            *by.entry(address.to_string()).or_default() += 1;
        }
    }
    CoBondPay { terms, bonds: by.into_iter().collect() }
}

#[derive(Deserialize)]
struct CoBondQuery {
    address: Option<String>,
}

/// `GET /pool/api/co-bonds`: what co-bonding with this pool takes (its
/// mining key) and gives (the fee cut and the share of fees), and the
/// co-bonds standing behind it. With `?address=`, that midwimble address's
/// co-bonds and the midwimble fee it pays.
async fn get_co_bonds(State(state): State<Arc<PoolState>>, Query(q): Query<CoBondQuery>) -> Json<serde_json::Value> {
    Json(co_bonds_view(&state, q.address.as_deref()).await)
}

async fn co_bonds_view(state: &PoolState, address: Option<&str>) -> serde_json::Value {
    let merging = state.midwimble_rpc.is_some() && state.midwimble_address.is_some();
    let cache = state.co_bonds.read().await.clone();
    let claims = co_bond_claims(&state.db);
    let node = cache.node.as_ref();
    let bonds: Vec<serde_json::Value> = node
        .and_then(|n| n["co_bonds"].as_array())
        .into_iter()
        .flatten()
        .map(|b| {
            let claim = b["bond_id"].as_str().and_then(|id| claims.get(id));
            serde_json::json!({
                "bond_id": b["bond_id"],
                "value": b["value"],
                "bonded_until": b["bonded_until"],
                "phase": b["phase"],
                "progress": b["progress"],
                "note": b["note"],
                "added": b["added"],
                "address": claim.and_then(|c| c["address"].as_str()).filter(|a| !a.is_empty()),
            })
        })
        .collect();
    let pay = co_bond_pay(&state.db, state.co_bond_terms, node);
    let you = address.and_then(|a| parse_midwimble_address(a).ok()).map(|a| {
        serde_json::json!({
            "address": a,
            "bonds": pay.bonds_of(&a),
            "fee_percent": own_fee_ppm(state.midwimble_fee_percent, &pay, &a) as f64 / 10_000.0,
        })
    });
    let note = if !merging {
        Some("this pool does not merge-mine midwimble".to_string())
    } else {
        cache.error.clone()
    };
    serde_json::json!({
        "merge_mining": merging,
        "accepting": merging && node.is_some(),
        "note": note,
        "mining_key": node.and_then(|n| n["mining_key"].as_str()),
        "fee_percent": state.midwimble_fee_percent,
        "fee_cut": state.co_bond_terms.fee_cut,
        "reward_percent": state.co_bond_terms.reward_percent,
        "registered": bonds.iter().filter(|b| b["phase"] == "registered").count(),
        "co_bonds": bonds,
        "you": you,
    })
}

#[derive(Deserialize)]
struct CoBondHandIn {
    /// The bond's script (hex), value and salt (hex): the coin, as the
    /// wallet that locked it knows it.
    script: String,
    value: u64,
    salt: String,
    /// The midwimble address its rewards go to, if any.
    #[serde(default)]
    address: Option<String>,
}

/// `POST /pool/api/co-bonds`: hands in a co-bond, a bond its owner locked on
/// this pool's mining key, so the pool's midwimble node registers it and
/// signs with it. The address, if given, is where its rewards go, and whose
/// midwimble fee it cuts. Only the first hand-in of a bond the node had never
/// seen sets it.
async fn post_co_bond(
    State(state): State<Arc<PoolState>>,
    Json(body): Json<CoBondHandIn>,
) -> (axum::http::StatusCode, Json<serde_json::Value>) {
    use axum::http::StatusCode;
    let refuse = |why: String| (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": why })));
    let (Some(rpc), Some(_)) = (state.midwimble_rpc.clone(), state.midwimble_address.as_ref()) else {
        return refuse("this pool does not merge-mine midwimble, so it takes no co-bonds".into());
    };
    if body.script.len() > 1024 || body.salt.len() > 128 {
        return refuse("that is not a bond".into());
    }
    let address = match body.address.as_deref().map(str::trim).filter(|a| !a.is_empty()) {
        Some(a) => match parse_midwimble_address(a) {
            Ok(a) => a,
            Err(e) => return refuse(format!("not a midwimble address: {e}")),
        },
        None => String::new(),
    };

    let _one_at_a_time = state.co_bond_gate.lock().await;
    let client = match reqwest::Client::builder().timeout(Duration::from_secs(90)).build() {
        Ok(c) => c,
        Err(e) => return refuse(e.to_string()),
    };
    let sent = client
        .post(format!("{rpc}/co-bonds"))
        .json(&serde_json::json!({ "script": body.script, "value": body.value, "salt": body.salt }))
        .send()
        .await;
    let reply: serde_json::Value = match sent {
        Ok(r) if r.status().is_success() => r.json().await.unwrap_or_default(),
        Ok(r) if r.status() == reqwest::StatusCode::NOT_FOUND => {
            return refuse("this pool's midwimble node predates co-bonds handed in while it runs".into())
        }
        Ok(r) => {
            let v: serde_json::Value = r.json().await.unwrap_or_default();
            return refuse(v["error"].as_str().unwrap_or("the pool's midwimble node refused it").to_string());
        }
        Err(e) => return refuse(format!("the pool's midwimble node did not answer: {e}")),
    };
    let Some(id) = reply["co_bond"]["bond_id"].as_str().map(str::to_string) else {
        return refuse("the pool's midwimble node gave no bond id".into());
    };
    let new = reply["new"].as_bool() == Some(true);
    let held = co_bond_claims(&state.db).remove(&id);
    let (recorded, note) = match held {
        Some(c) => {
            let first = c["address"].as_str().unwrap_or("").to_string();
            let note = if first != address {
                "Its rewards go to the address it was first handed in with."
            } else {
                ""
            };
            (first, note)
        }
        None if new => {
            let row = serde_json::json!({
                "address": address,
                "value": reply["co_bond"]["value"],
                "bonded_until": reply["co_bond"]["bonded_until"],
                "added": std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
            })
            .to_string();
            let saved = (|| -> Result<(), String> {
                let txn = state.db.begin_write().map_err(|e| e.to_string())?;
                {
                    let mut table = txn.open_table(CO_BOND_CLAIMS_TABLE).map_err(|e| e.to_string())?;
                    table.insert(id.as_str(), row.as_str()).map_err(|e| e.to_string())?;
                }
                txn.commit().map_err(|e| e.to_string())
            })();
            match saved {
                Ok(()) => (address.clone(), ""),
                Err(e) => {
                    tracing::warn!("recording co-bond {id}: {e}");
                    (String::new(), "The pool could not record its reward address.")
                }
            }
        }
        None if address.is_empty() => (String::new(), ""),
        None => (
            String::new(),
            "The pool's node knew this bond before it was handed in here, so it takes no reward address for it.",
        ),
    };
    drop(_one_at_a_time);
    let refresh = reqwest::Client::builder().timeout(Duration::from_secs(15)).build().unwrap_or_default();
    refresh_co_bonds(&state, &refresh).await;
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "co_bond": reply["co_bond"],
            "new": new,
            "address": (!recorded.is_empty()).then_some(recorded),
            "note": note,
        })),
    )
}

// ── App State ───────────────────────────────────────────────────────────────

/// Global state shared across the HTTP Audit API, the Core Polling Task, 
/// and the TCP Stratum Socket Handlers.
struct PoolState {
    db: Arc<Database>,
    current_job: RwLock<Option<Job>>,
    job_notifier: broadcast::Sender<Job>,
    /// The pool's raw 32-byte MSS public key hash.
    pool_address: String,
    share_target: [u8; 32],
    current_tree: RwLock<ShareMerkleTree>,
    /// The trees behind the last [`RECENT_TREES`] jobs, newest last, so a miner
    /// auditing a job gets that job's own proof (`/api/proof?root=`) even when
    /// a newer job has come out since.
    recent_trees: RwLock<VecDeque<ShareMerkleTree>>,
    /// The Share Replay Cache. Tracks successfully submitted nonces for the *current* job.
    /// Wiped clean every time a new block is detected to prevent OOM.
    valid_shares: RwLock<HashSet<u64>>, 
    /// Dynamic RPC URL of the core node, provided at startup.
    node_rpc_url: String,
    /// A midwimble node with a mining bond, to merge-mine against.
    midwimble_rpc: Option<String>,
    /// Where midwimble pays this pool's blocks.
    midwimble_address: Option<String>,
    /// The pool's own PQ address, which pays its midwimble fee from
    /// [`MW_PQ_FROM`] on, when it gave one.
    midwimble_pq_address: Option<String>,
    /// Whether the current job merge-mines midwimble, and why not if it
    /// doesn't, for the dashboard.
    merge_status: RwLock<MergeStatus>,
    /// The percentage fee the pool takes from block rewards (e.g., 1.0 for 1%).
    pool_fee_percent: f64,
    /// The percentage of midwimble rewards the pool keeps.
    midwimble_fee_percent: f64,
    /// What co-bonders get, in midwimble.
    co_bond_terms: CoBondTerms,
    /// The midwimble node's co-bonds and mining key, as last read.
    co_bonds: RwLock<CoBondCache>,
    /// Hand-ins are taken one at a time: each asks the midwimble node, which
    /// asks midstate's.
    co_bond_gate: tokio::sync::Mutex<()>,
    /// The most recent network block reward seen from the node, relayed to the
    /// dashboard so it can estimate expected payouts / coins-per-day before the
    /// pool has found its first block. Lock-free; updated each polling cycle.
    current_block_reward: std::sync::atomic::AtomicU64,
    /// The most recent confirmed chain height seen from the node, relayed so the
    /// dashboard can show the live height and label blocks. Updated each poll.
    current_height: std::sync::atomic::AtomicU64,
    /// Cumulative per-miner share outcomes: address -> (accepted, rejected). Lifetime
    /// totals (never deducted on block-find, unlike score) so the dashboard can show a
    /// stable accept/reject efficiency per miner.
    share_stats: RwLock<HashMap<[u8; 32], (u64, u64)>>,
    /// Cumulative accepted shares per (address, worker-name). A pure stats layer for
    /// per-rig breakdown; payout accounting stays strictly per-address and is untouched.
    worker_stats: RwLock<HashMap<([u8; 32], String), u64>>,
    /// Set by the block-submission task when a submitted block is REJECTED by the
    /// node or the submission itself FAILS (connection refused / timeout / dropped).
    /// The network tip does not change in either case, so without this flag the
    /// template loop would never rebuild and miners would re-grind the same doomed
    /// template forever. Consumed (cleared) by the polling loop when it rebuilds.
    force_new_job: std::sync::atomic::AtomicBool,
    /// Bounds how many share verifications may run concurrently.
    ///
    /// One verification is a full `EXTENSION_ITERATIONS` (1,000,000) sequential
    /// BLAKE3 chain — roughly 100–200ms of a pinned core. `/api/submit` is a
    /// public, unauthenticated endpoint, so without a ceiling a trickle of
    /// requests can saturate every core on the box (a ~150ms-of-CPU-per-packet
    /// amplification factor). Permits are sized to the core count and held
    /// across the `spawn_blocking` call by BOTH protocols, so Stratum and HTTP
    /// draw from the same budget and neither can starve the other.
    verify_permits: Arc<Semaphore>,
    /// Per-address submit throttle for the public HTTP path: the instant of that
    /// address's last accepted verification. A browser miner produces a share
    /// every few minutes, so `HTTP_MIN_SUBMIT_INTERVAL` costs honest clients
    /// nothing while capping how fast one address can spend pool CPU. Stratum is
    /// exempt: it is rate-limited implicitly by holding an open TCP session.
    http_throttle: RwLock<HashMap<[u8; 32], std::time::Instant>>,
    /// The pool's MSB-1 backing as its node last said (`GET /burns/pool/…`),
    /// and when: shown on the dashboard and to miners' own dashboards.
    backing: RwLock<(Option<std::time::Instant>, serde_json::Value)>,
}

/// Minimum spacing between two verified share submissions from one address.
///
/// Lowered from 250ms: a browser rig runs one miner per core (10 here), and
/// although each finds a share only every ~95s, independent workers do collide.
/// At 250ms a real share was being discarded as "Submitting too fast" — throwing
/// away work a miner actually did. The CPU that this guard exists to protect is
/// already bounded by `verify_permits`, so this only needs to stop a pathological
/// flood, not police normal bursts.
const HTTP_MIN_SUBMIT_INTERVAL: Duration = Duration::from_millis(50);

/// Default share difficulty, in leading zero bits: one share per 2^12 nonces.
/// Matches the previous hardcoded `[0x00, 0x0f, 0xff, …]` target exactly, so
/// existing deployments see no change unless they pass `--share-bits`.
const DEFAULT_SHARE_BITS: u32 = 12;

/// Builds a 256-bit target with `bits` leading zero bits.
///
/// The share target is the pool's only difficulty knob, and it was previously a
/// pair of magic byte writes that silently encoded "12 leading zero bits".
/// Expressing it as bits makes the knob legible and lets an operator match it to
/// the hardware actually pointed at the pool without a recompile.
///
/// ```text
/// bits = 12  →  00 0f ff ff … ff   (1 share per 2^12 nonces)
/// bits = 16  →  00 00 ff ff … ff   (1 share per 2^16 nonces)
/// ```
fn target_from_leading_zero_bits(bits: u32) -> [u8; 32] {
    let bits = bits.min(255);
    let mut t = [0xffu8; 32];
    let full = (bits / 8) as usize;
    let rem = bits % 8;
    for b in t.iter_mut().take(full) {
        *b = 0x00;
    }
    if full < 32 && rem > 0 {
        t[full] = 0xffu8 >> rem;
    }
    t
}

#[derive(Deserialize)]
struct ProofQuery {
    address: String,
    /// The root of the job being audited (the salt of its first fee output).
    /// Without it, the current job's tree answers.
    root: Option<String>,
}

// ── HTTP API for Miner Audits ───────────────────────────────────────────────

/// Serves the SPV-style Merkle inclusion proof to miners via HTTP.
///
/// # Reasoning
/// Stratum clients independently poll this endpoint upon receiving a `mining.notify`
/// event. They use the returned index, score, and sibling hashes to reconstruct the 
/// Merkle root locally. If it doesn't match the `salt` of the fee coin in the template, 
/// the miner knows the pool is lying and disconnects.
///
/// # Security
/// Uses `parse_address_flexible` to allow miners to query using either raw 64-char hex
/// or the 72-char checksummed UI address.
async fn get_proof(
    State(state): State<Arc<PoolState>>,
    Query(query): Query<ProofQuery>,
) -> Json<serde_json::Value> {
    let addr = match payout_key(&query.address) {
        Ok((a, _)) => a,
        Err(_) => return Json(serde_json::json!({ "error": "Invalid address" })),
    };
    
    match proof_for(&state, &addr, query.root.as_deref()).await {
        Ok(proof) => Json(proof),
        Err(e) => Json(serde_json::json!({ "error": e })),
    }
}

/// How many jobs back a miner can ask for the proof behind (`root`).
const RECENT_TREES: usize = 8;

/// The inclusion proof for `addr` in the tree behind `root`, which must be the
/// root of one of the last [`RECENT_TREES`] jobs; without a root (miners from
/// before it existed), in the current job's tree.
async fn proof_for(state: &PoolState, addr: &[u8; 32], root: Option<&str>) -> Result<serde_json::Value, String> {
    let root = root.map(|r| r.trim().to_ascii_lowercase()).filter(|r| !r.is_empty());
    // Cloned out, so that no lock is held while the other is taken.
    let current = state.current_tree.read().await.clone();
    let tree = match root {
        Some(r) if r != hex::encode(current.root) => state
            .recent_trees
            .read()
            .await
            .iter()
            .rev()
            .find(|t| hex::encode(t.root) == r)
            .cloned()
            .ok_or_else(|| format!("Unknown precommitment root {r}: not one of the pool's last {RECENT_TREES} jobs"))?,
        _ => current,
    };
    let score = tree.leaves.iter().find(|(a, _)| a == addr).map(|(_, s)| *s).unwrap_or(0);
    match tree.generate_proof(addr) {
        Some((idx, proof)) => {
            let mut v = serde_json::json!({
                "root": hex::encode(tree.root),
                "score": score,
                "index": idx,
                "proof": proof.iter().map(hex::encode).collect::<Vec<_>>()
            });
            // A payout name: the address this job's coinbase pays it at.
            if let Some((paid, name)) = tree.paid_at.get(addr) {
                v["pays"] = hex::encode(paid).into();
                v["name"] = format!("{name}{}", crate::core::names::SUFFIX).into();
            }
            Ok(v)
        }
        None => Err("Miner not found in current block precommitment".into()),
    }
}

#[derive(Deserialize)]
struct BlockScoresQuery {
    /// Block timestamp (the key the dashboard already has from recent_blocks[].timestamp).
    ts: u64,
}

/// Serves the committed per-miner score snapshot for one found block, so the dashboard
/// can prove every payout in that block was proportional to committed score (the
/// "prove the split" check). Held out of /pool/stats to keep that payload lean, and
/// fetched on demand only when a miner clicks to verify a specific block.
///
/// Returns `{ total_score, scores: [{address, score}] }` where `total_score` is the
/// committed total the coinbase payouts were actually proportioned against.
async fn get_block_scores(
    State(state): State<Arc<PoolState>>,
    Query(query): Query<BlockScoresQuery>,
) -> Json<serde_json::Value> {
    if let Ok(read_txn) = state.db.begin_read() {
        if let Ok(table) = read_txn.open_table(BLOCK_SCORES_TABLE) {
            if let Ok(Some(v)) = table.get(query.ts) {
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(v.value()) {
                    return Json(json);
                }
            }
        }
    }
    Json(serde_json::json!({ "error": "No committed score snapshot stored for that block" }))
}

/// The pool's MSB-1 backing: what has been burned for its fee address
/// (purpose `pool`), from its node's burn index, asked at most every five
/// minutes. `null` when nothing has, or the node cannot say.
async fn pool_backing(state: &PoolState) -> serde_json::Value {
    const EVERY: Duration = Duration::from_secs(300);
    {
        let c = state.backing.read().await;
        if c.0.is_some_and(|at| at.elapsed() < EVERY) {
            return c.1.clone();
        }
    }
    let url = format!("{}/burns/pool/{}", state.node_rpc_url, state.pool_address);
    let fresh = async {
        let client = reqwest::Client::builder().timeout(Duration::from_secs(2)).build().ok()?;
        let v: serde_json::Value = client.get(&url).send().await.ok()?.json().await.ok()?;
        Some(v["backing"].clone())
    }
    .await;
    let mut cache = state.backing.write().await;
    *cache = (Some(std::time::Instant::now()), fresh.unwrap_or(serde_json::Value::Null));
    cache.1.clone()
}

/// Serves the Provably Fair Pool HTML dashboard.
///
/// # Reasoning
/// Providing a built-in dashboard allows pool operators to transparently display
/// current hash weights and historical payouts without needing external infrastructure.
/// By serving this alongside the stratum port offset, it does not conflict with the core node.
///
/// # Formal Specification
/// ```text
/// Pre:  true
/// Post: result is an HTML response containing the dashboard UI
/// ```
async fn pool_ui() -> axum::response::Html<&'static str> {
    axum::response::Html(include_str!("pool.html"))
}

/// Serves the shared Midstate stylesheet.
///
/// # Reasoning
/// The dashboard links to `/midstate.css` rather than embedding its own palette so it
/// stays visually identical to the Explorer and Chat and inherits the global light/dark
/// theme automatically. The sheet is baked into the binary with `include_str!`, so there
/// is no runtime "file not found" failure mode — if it compiles, it serves.
///
/// Path note: `pool.rs` lives in `src/` while the shared web assets live in `src/rpc/`,
/// so this resolves to the single canonical `src/rpc/midstate.css` (the temporary copy
/// in `src/` can be deleted). `include_str!` is relative to THIS source file.
async fn pool_css() -> impl axum::response::IntoResponse {
    (
        [(axum::http::header::CONTENT_TYPE, "text/css; charset=utf-8")],
        include_str!("rpc/midstate.css"),
    )
}

/// Aggregates and returns current pool statistics as JSON.
///
/// # Reasoning
/// Iterates over the `shares` table to calculate current miner weights, and reads
/// the last 100 entries from the `blocks` table to show recent payouts and to give
/// the dashboard enough history to draw the rolling effort/earnings charts. This
/// provides total transparency to the miners so they can verify their payout equity
/// matches their hash contribution.
///
/// Note: the raw `network_target` and `share_target` are returned verbatim so the
/// browser can do all hashrate/effort math locally with native `BigInt`. The node's
/// own `/state` endpoint is intentionally NOT exposed to the public (it sits behind a
/// firewall/VPN), so the pool relays the only two values the UI needs to stay honest.
///
/// # Formal Specification
/// ```text
/// Pre:  true
/// Post: result contains (pool_fee_percent, total_score, active_miners, miners[], recent_blocks[])
/// ```
async fn get_pool_stats(State(state): State<Arc<PoolState>>) -> Json<serde_json::Value> {
    let mut miners = Vec::new();
    let mut total_score = 0u64;

    // Lifetime accept/reject tallies, snapshotted so we don't hold the lock across the
    // redb scan. Attached per-miner below for an efficiency readout.
    let share_snapshot = state.share_stats.read().await.clone();

    if let Ok(read_txn) = state.db.begin_read() {
        if let Ok(table) = read_txn.open_table(SHARES_TABLE) {
            for iter in table.iter().unwrap() {
                let (addr, score) = iter.unwrap();
                let mut a = [0u8; 32];
                a.copy_from_slice(addr.value());
                let s = score.value();
                if s > 0 {
                    let (accepted, rejected) = share_snapshot.get(&a).copied().unwrap_or((0, 0));
                    miners.push(serde_json::json!({
                        "address": crate::core::types::encode_address_with_checksum(&a),
                        "score": s,
                        "accepted": accepted,
                        "rejected": rejected
                    }));
                    total_score += s;
                }
            }
        }
    }

    miners.sort_by_key(|m| std::cmp::Reverse(m["score"].as_u64().unwrap_or(0)));

    // Per-(address, worker) accepted-share tallies for the rig breakdown.
    let mut workers = Vec::new();
    {
        let ws = state.worker_stats.read().await;
        for ((addr, name), count) in ws.iter() {
            workers.push(serde_json::json!({
                "address": crate::core::types::encode_address_with_checksum(addr),
                "worker": name,
                "score": count
            }));
        }
    }

    let mut blocks = Vec::new();
    if let Ok(read_txn) = state.db.begin_read() {
        if let Ok(table) = read_txn.open_table(BLOCKS_TABLE) {
            for iter in table.iter().unwrap().rev().take(100) {
                let (_, data) = iter.unwrap();
                if let Ok(json) = serde_json::from_str::<serde_json::Value>(data.value()) {
                    blocks.push(json);
                }
            }
        }
    }

    // --- RAW TARGETS + PRECOMMITMENT FOR CLIENT-SIDE BIGINT MATH ---
    // The browser does ALL hashrate/effort math locally with native BigInt against
    // these raw 32-byte targets, so the server never touches floating point for it.
    let current_job = state.current_job.read().await.clone();
    let share_target_hex = hex::encode(state.share_target);
    let network_target_hex = current_job
        .as_ref()
        .map(|job| hex::encode(job.network_target))
        .unwrap_or_default();
    // The current Merkle precommitment root (what miners audit against this block).
    let merkle_root_hex = hex::encode(state.current_tree.read().await.root);
    const BLOCK_TIME_SECS: u64 = 60;

    // --- OPTIONAL FLOAT FALLBACK (legacy clients / non-BigInt environments) ---
    let mut network_hashrate = 0.0;
    let mut hashes_per_share = 0.0;
    if let Some(job) = current_job {
        // Helper to convert U256 target to a float for math
        fn u256_to_f64(u: primitive_types::U256) -> f64 {
            u.0[0] as f64 +
            (u.0[1] as f64) * 2.0f64.powi(64) +
            (u.0[2] as f64) * 2.0f64.powi(128) +
            (u.0[3] as f64) * 2.0f64.powi(192)
        }

        let net_target = primitive_types::U256::from_big_endian(&job.network_target);
        let share_target = primitive_types::U256::from_big_endian(&state.share_target);
        
        let max_u256 = 2.0f64.powi(256);
        let net_diff_hashes = max_u256 / u256_to_f64(net_target).max(1.0);
        network_hashrate = net_diff_hashes / BLOCK_TIME_SECS as f64;
        
        hashes_per_share = max_u256 / u256_to_f64(share_target).max(1.0);
    }

    Json(serde_json::json!({
        "pool_fee_percent": state.pool_fee_percent,
        "midwimble_fee_percent": state.midwimble_fee_percent,
        "total_score": total_score,
        "active_miners": miners.len(),
        "miners": miners,
        "recent_blocks": blocks,
        // Merge-mining: status, the midwimble score table and found blocks;
        // null when this pool doesn't merge-mine.
        "midwimble": midwimble_stats(&state).await,
        // Provably-fair anchor + raw targets for local BigInt math:
        "merkle_root": merkle_root_hex,
        "network_target": network_target_hex,
        "share_target": share_target_hex,
        "block_time_secs": BLOCK_TIME_SECS,
        // Pool fee address (so the UI can label + verify the fee coin in every block)
        // and the live network reward (for payout / coins-per-day estimates):
        "pool_address": state.pool_address,
        // What the pool has burned to back itself (MSB-1), as its node counts it.
        "backing": pool_backing(&state).await,
        "block_reward": state.current_block_reward.load(std::sync::atomic::Ordering::Relaxed),
        // Live confirmed chain height (blocks the pool finds are stamped with their own
        // height), and the per-rig worker breakdown (stats only; payouts are per-address):
        "network_height": state.current_height.load(std::sync::atomic::Ordering::Relaxed),
        "workers": workers,
        // Float fallbacks (kept for backwards compatibility):
        "network_hashrate": network_hashrate,
        "hashes_per_share": hashes_per_share
    }))
}

// ── Main Server Boot ────────────────────────────────────────────────────────

/// Boots the Provably Fair Stratum Server and its companion HTTP Audit API.
///
/// # Architecture
/// This server is designed to run independently from the core Midstate node. 
/// In professional mining setups, the core node is heavily firewalled or hidden 
/// behind a VPN (e.g., Tailscale), while the Stratum server is exposed to the 
/// public internet.
///
/// # Arguments
/// * `pool_address` - The Midstate address where the pool fee will be sent.
/// * `bind_addr` - The `IP:PORT` to bind the Stratum TCP server to (e.g., `0.0.0.0:3333`).
///                 The HTTP Audit API will automatically bind to an offset port (e.g., `8081`).
/// * `node_rpc_url` - The HTTP URL of the backend Midstate node (e.g., `http://10.0.0.5:8545`).
/// * `pool_fee_percent` - The percentage of the block reward taken by the pool (e.g., 1.0).
/// * `share_bits` - Share difficulty in leading zero bits. `None` uses
///   [`DEFAULT_SHARE_BITS`]. Every share is worth exactly one point of score
///   regardless of this value, so changing it mid-round rescales what a point
///   costs: raise it and existing score becomes relatively more valuable, lower
///   it and new shares are cheaper than the ones already banked. Change it
///   between blocks, not during one, or set it once and leave it.
/// * `webrtc_port` - UDP port for the browser-facing webrtc-direct listener.
///   `None` disables it, leaving Stratum + HTTP only.
pub async fn run_stratum_pool(
    pool_address: String,
    bind_addr: String,
    node_rpc_url: String,
    pool_fee_percent: f64,
    midwimble_fee_percent: f64,
    share_bits: Option<u32>,
    webrtc_port: Option<u16>,
    midwimble_rpc: Option<String>,
    midwimble_address: Option<String>,
    midwimble_pq_address: Option<String>,
    co_bond_terms: CoBondTerms,
) {
    tracing::info!("starting stratum pool server");
    
    std::fs::create_dir_all("data").unwrap();
    let db = Arc::new(Database::create("data/pool_stratum.redb").unwrap());
    
    let write_txn = db.begin_write().unwrap();
    {
        let mut shares = write_txn.open_table(SHARES_TABLE).unwrap();
        let _ = write_txn.open_table(BLOCKS_TABLE).unwrap();
        let _ = write_txn.open_table(PENDING_BLOCKS_TABLE).unwrap();
        let _ = write_txn.open_table(MW_SHARES_TABLE).unwrap();
        let _ = write_txn.open_table(MW_PQ_TABLE).unwrap();
        let _ = write_txn.open_table(MW_BLOCKS_TABLE).unwrap();
        let _ = write_txn.open_table(MW_PENDING_TABLE).unwrap();
        let _ = write_txn.open_table(CO_BOND_CLAIMS_TABLE).unwrap();
        // ── One-off migration: purge stale zero-score rows ──
        // Databases written by affected versions accumulated permanent `score == 0`
        // rows (the deduction path used to write them back instead of removing them).
        // The template builder now filters them on load, but purging heals existing
        // DBs in place so the shares table matches what /pool/stats already shows
        // (`s > 0`), and keeps redb from carrying dead keys forever. Collect first,
        // then remove, to avoid mutating the table while its iterator is live.
        let stale: Vec<[u8; 32]> = shares
            .iter()
            .unwrap()
            .filter_map(|iter| {
                let (addr, score) = iter.unwrap();
                if score.value() == 0 {
                    let mut a = [0u8; 32];
                    a.copy_from_slice(addr.value());
                    Some(a)
                } else {
                    None
                }
            })
            .collect();
        let purged = stale.len();
        for a in stale {
            shares.remove(&a).unwrap();
        }
        if purged > 0 {
            tracing::info!("purged {} stale zero-score address(es) from the shares table", purged);
        }
    }
    write_txn.commit().unwrap();

    let (job_notifier, _) = broadcast::channel(32);
    
    let share_bits = share_bits.unwrap_or(DEFAULT_SHARE_BITS).clamp(1, 240);
    let share_target = target_from_leading_zero_bits(share_bits);
    tracing::info!(
        "share difficulty: {} leading zero bits (~1 share per {} nonces); target {}",
        share_bits,
        1u128.checked_shl(share_bits).map(|v| v.to_string()).unwrap_or_else(|| "2^…".into()),
        hex::encode(&share_target[..8])
    );

    // Strip the UI checksum from the pool address so the backend node accepts it
    // during block template generation.
    let clean_pool_address_bytes = crate::core::types::parse_address_flexible(&pool_address)
        .expect("CRITICAL: Invalid Pool Address provided");
    let clean_pool_address = hex::encode(clean_pool_address_bytes);

    // The pool's own midwimble address takes the fee and the shares of miners
    // who gave no midwimble address. Checked now, since the midwimble node
    // refuses a job with any payout it can't decode.
    let midwimble_address = midwimble_address.map(|a| {
        parse_midwimble_address(&a)
            .unwrap_or_else(|e| panic!("CRITICAL: invalid --midwimble-address ({e})"))
    });
    // The pool's PQ address takes its midwimble fee from activation on
    // (`MW_PQ_FROM`); a mistyped one would make every block from there pay
    // the wrong key, so it is checked at startup like the legacy one.
    let midwimble_pq_address = midwimble_pq_address.filter(|a| !a.trim().is_empty()).map(|a| {
        parse_midwimble_pq_address(&a)
            .unwrap_or_else(|e| panic!("CRITICAL: invalid --midwimble-pq-address ({e})"))
    });
    match (&midwimble_rpc, &midwimble_address) {
        (Some(rpc), Some(_)) => tracing::info!(
            "merge-mining midwimble against {rpc}; miners are paid in midwimble when they give a midwimble address"
        ),
        (Some(_), None) | (None, Some(_)) => tracing::warn!(
            "merge-mining needs both --midwimble-rpc and --midwimble-address; mining midstate alone"
        ),
        (None, None) => {}
    }

    let state = Arc::new(PoolState {
        db,
        current_job: RwLock::new(None),
        job_notifier,
        pool_address: clean_pool_address,
        share_target,
        current_tree: RwLock::new(ShareMerkleTree::build(vec![])),
        recent_trees: RwLock::new(VecDeque::new()),
        valid_shares: RwLock::new(HashSet::new()),
        node_rpc_url,
        midwimble_rpc: midwimble_rpc.map(|u| {
            let u = u.trim_end_matches('/').to_string();
            if u.starts_with("http") { u } else { format!("http://{u}") }
        }),
        midwimble_address,
        midwimble_pq_address,
        pool_fee_percent,
        midwimble_fee_percent,
        co_bond_terms,
        co_bonds: RwLock::new(CoBondCache::default()),
        co_bond_gate: tokio::sync::Mutex::new(()),
        current_block_reward: std::sync::atomic::AtomicU64::new(0),
        current_height: std::sync::atomic::AtomicU64::new(0),
        share_stats: RwLock::new(HashMap::new()),
        worker_stats: RwLock::new(HashMap::new()),
        force_new_job: std::sync::atomic::AtomicBool::new(false),
        // Leave one core for the async reactor, the redb writer and the template
        // poller, so a burst of share verifications can never freeze job delivery.
        verify_permits: Arc::new(Semaphore::new(
            std::thread::available_parallelism().map(|n| n.get().saturating_sub(1).max(1)).unwrap_or(1),
        )),
        http_throttle: RwLock::new(HashMap::new()),
        backing: RwLock::new((None, serde_json::Value::Null)),
        merge_status: RwLock::new(MergeStatus::default()),
    });

    // The midwimble node's co-bonds, for the dashboard and the payouts.
    if state.midwimble_rpc.is_some() {
        let co_state = state.clone();
        tokio::spawn(async move {
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(15))
                .build()
                .unwrap_or_default();
            loop {
                refresh_co_bonds(&co_state, &client).await;
                tokio::time::sleep(Duration::from_secs(CO_BOND_POLL_SECS)).await;
            }
        });
    }

    let api_state = state.clone();
    let parts: Vec<&str> = bind_addr.split(':').collect();
    let host = if parts.is_empty() { "0.0.0.0" } else { parts[0] };
    let base_stratum_port: u16 = if parts.len() > 1 { parts[1].parse().unwrap_or(3333) } else { 3333 };

    // ── Tandem Port Binding ──
    // Bind both the Stratum Port and the Audit API port simultaneously.
    // If either fails (e.g., stuck in TIME_WAIT), bump the offset and try the next pair. 
    // This guarantees the miner's offset math always aligns perfectly with the server.
    let mut offset = 0;
    let (api_listener, stratum_listener) = loop {
        let current_stratum = base_stratum_port + offset;
        let current_api = 8081 + offset;

        let a_res = tokio::net::TcpListener::bind(format!("0.0.0.0:{}", current_api)).await;
        let s_res = tokio::net::TcpListener::bind(format!("{}:{}", host, current_stratum)).await;

        match (a_res, s_res) {
            (Ok(a), Ok(s)) => {
                tracing::info!("audit api bound to 0.0.0.0:{}", current_api);
                tracing::info!("stratum pool bound to {}:{}", host, current_stratum);
                break (a, s);
            }
            _ => {
                tracing::warn!("port pair {}/{} in use. trying next pair...", current_stratum, current_api);
                offset += 1;
                if offset > 10 {
                    panic!("fatal: could not find available stratum/api port pairs");
                }
            }
        }
    };

    tokio::spawn(async move {
        // ── CORS ──
        // The web wallet is a static page served from a different origin than
        // this pool, so every /api/* call it makes is cross-origin. Without
        // these headers the browser blocks the response before the wallet's
        // JS ever sees it — the fetch fails with an opaque "TypeError: Failed
        // to fetch" that looks like the pool being down. `Any` origin is the
        // right call here specifically because these endpoints are public,
        // read-only-or-idempotent, and carry no cookies or ambient authority:
        // a share submission is authenticated by proof-of-work, not by the
        // caller's identity, so there is no cross-site request forgery surface
        // to protect. (Contrast the node's own RPC in `rpc/server.rs`, which
        // pins an explicit origin allow-list because it exposes wallet routes.)
        let cors = CorsLayer::new()
            .allow_origin(Any)
            .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
            .allow_headers(Any);

        let app = Router::new()
            .route("/pool", get(pool_ui))            
            .route("/midstate.css", get(pool_css))   
            .route("/pool/stats", get(get_pool_stats)) 
            .route("/api/proof", get(get_proof))     
            .route("/api/block_scores", get(get_block_scores))
            // HTTP mining protocol (browser miners / web wallet):
            .route("/api/template", get(get_http_template))
            .route("/api/submit", post(post_http_submit))
            // The same API under /pool, the dashboard's path, so a reverse
            // proxy that forwards /pool also serves browser miners. The web
            // wallet's default pool is https://rpc.cypherpunk.gold/pool.
            .route("/pool/api/proof", get(get_proof))
            .route("/pool/api/block_scores", get(get_block_scores))
            .route("/pool/api/template", get(get_http_template))
            .route("/pool/api/submit", post(post_http_submit))
            // Co-bonds: what co-bonding with this pool takes and gives, and
            // handing one in.
            .route("/api/co-bonds", get(get_co_bonds).post(post_co_bond))
            .route("/pool/api/co-bonds", get(get_co_bonds).post(post_co_bond))
            .layer(cors)
            .with_state(api_state);
        axum::serve(api_listener, app).await.unwrap();
    });
    
    // ── WebRTC listener (browser miners) ──
    // Started alongside the HTTP audit API rather than replacing it: HTTP stays
    // curl-able for monitoring and native tooling, while browsers get a path
    // that needs no CA certificate and receives pushed jobs instead of polling.
    // Failure here is non-fatal — Stratum and HTTP keep working.
    #[cfg(feature = "webrtc")]
    if let Some(udp_port) = webrtc_port {
        let webrtc_state = state.clone();
        tokio::spawn(async move {
            run_pool_webrtc(webrtc_state, udp_port, std::path::PathBuf::from("data")).await;
        });
    } else {
        tracing::info!("pool WebRTC listener disabled (pass --webrtc-port to enable)");
    }
    #[cfg(not(feature = "webrtc"))]
    if let Some(udp_port) = webrtc_port {
        tracing::warn!("--webrtc-port {udp_port} ignored: this build has no WebRTC (the `webrtc` feature is off)");
    }

    // ── Core Polling & Template Builder Task ──
    let state_clone = state.clone();
    tokio::spawn(async move {
        let client = reqwest::Client::new();
        let mut last_network_tip = String::new();
        // Midwimble's tip when the current job was built. A commitment names
        // one midwimble block, so once that tip moves no share can win
        // midwimble until the job is rebuilt.
        let mut last_mw_tip = String::new();
        // The block midwimble's node builds on in place of that tip, when it
        // builds past a run of over-cap blocks at it (`orphaning` in its
        // `/state`): a node may work it out only after the tip arrives.
        let mut last_mw_base = String::new();
        // Seed job IDs with the Unix timestamp so IDs issued before a pool restart
        // can never collide with IDs issued after it. (A zero-seeded counter resets
        // on restart; a still-connected miner's stale share can then carry a job_id
        // that matches the NEW counter and gets validated against the new midstate,
        // producing an endless "Low difficulty" reject stream for that miner.)
        // The loop below issues at most one job per second, so the counter can never
        // catch up to and overlap a future restart's seed.
        let mut job_counter: u64 = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        // One-shot latch for the "share difficulty >= network difficulty" warning.
        let mut warned_share_too_hard = false;
        // Latches so a persistently-down or syncing node logs once, not every 2s.
        let mut node_unreachable_logged = false;
        let mut syncing_logged = false;

        loop {
            let rpc_url = state_clone.node_rpc_url.clone();
            
            let net_state: serde_json::Value = match client.get(&format!("{}/state", rpc_url)).send().await {
                Ok(res) => {
                    if node_unreachable_logged {
                        tracing::info!("backend node reachable again at {}", rpc_url);
                        node_unreachable_logged = false;
                    }
                    match res.json().await {
                        Ok(v) => v,
                        Err(e) => {
                            // The node answered but not with JSON (wrong port, a
                            // proxy, an HTML error page). Previously this became
                            // Value::Null via unwrap_or_default() and the loop
                            // carried on with an empty tip, producing no job and
                            // no explanation.
                            tracing::error!("backend node at {}/state returned unparseable JSON: {}", rpc_url, e);
                            tokio::time::sleep(Duration::from_secs(2)).await;
                            continue;
                        }
                    }
                }
                Err(e) => {
                    // Latched so a down node logs once rather than every 2s.
                    if !node_unreachable_logged {
                        node_unreachable_logged = true;
                        tracing::error!(
                            "cannot reach backend node at {} ({}). No jobs will be served until it responds. \
                             Check the node is running and that --rpc-port/--rpc-host match it.",
                            rpc_url, e
                        );
                    }
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    continue;
                }
            };

            // ── Sync Guard ──
            // While the backend node is bulk-downloading historical blocks, every tip
            // it reports is an already-superseded height: any template built from it
            // burns 100% of the pool's hashpower on obsolete blocks. Drop the current
            // job so miner submissions are ignored, and clear the tip tracker so a
            // fresh template is built on the first poll after the sync completes.
            // (`unwrap_or(false)` keeps this backward compatible with older nodes
            // whose /state payload doesn't include the field.)
            if net_state["is_syncing"].as_bool().unwrap_or(false) {
                let had_job = state_clone.current_job.write().await.take().is_some();
                // Latch on the flag, not on had_job: at a cold start there is no
                // job to drop, so keying the message off `had_job` meant a pool
                // pointed at a syncing node logged absolutely nothing and simply
                // served "no active job" forever with no clue why.
                if had_job || !syncing_logged {
                    syncing_logged = true;
                    tracing::warn!(
                        "backend node is syncing historical blocks (height {}); pausing job generation until it catches up",
                        net_state["height"].as_u64().unwrap_or(0)
                    );
                }
                last_network_tip.clear();
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }

            let current_tip = net_state["header_hash"].as_str().unwrap_or("").to_string();
            let mut n_target = [0u8; 32];
            if let Some(t_hex) = net_state["target"].as_str() {
                let _ = hex::decode_to_slice(t_hex, &mut n_target);
            }

            // A share target at or below the network target is a misconfiguration:
            // every share would also be a block, so the pool degrades to solo
            // mining with extra steps and miners accumulate no score between finds.
            // Warned once rather than every poll so it doesn't drown the log.
            if !warned_share_too_hard && n_target != [0u8; 32] && state_clone.share_target <= n_target {
                warned_share_too_hard = true;
                tracing::warn!(
                    "share difficulty is at or above network difficulty (share target {} <= network target {}). \
                     Miners will earn score only when they find actual blocks — lower --share-bits.",
                    hex::encode(&state_clone.share_target[..8]),
                    hex::encode(&n_target[..8])
                );
            }

            // `/state.height` is already the height the NEXT mined block will have:
            // the node increments state.height after applying a block and stores that
            // block at height-1. So a job we find IS this height, not height+1 (audit
            // M2). Refreshed every poll so the dashboard can show the live chain height.
            let tip_height = net_state["height"].as_u64().unwrap_or(0);
            state_clone.current_height.store(tip_height, std::sync::atomic::Ordering::Relaxed);

            // A rejected or failed block submission sets `force_new_job`: the network
            // tip won't change in that case, so a tip-only condition would re-serve
            // the doomed template forever. Consume the flag only when we have a
            // usable tip, so a request that races an empty /state response isn't
            // silently lost. (If template building fails below, `last_network_tip`
            // is cleared, which guarantees a retry on the next poll regardless.)
            let force_new_job = !current_tip.is_empty()
                && state_clone.force_new_job.swap(false, std::sync::atomic::Ordering::SeqCst);

            // When merge-mining, a new midwimble tip needs a new job too, and
            // so does a new block for the node to build on in its place. The
            // short timeout keeps a hung midwimble node from slowing midstate.
            let (mw_tip, mw_base) = match (
                state_clone.midwimble_rpc.as_deref(),
                state_clone.midwimble_address.as_deref(),
            ) {
                (Some(rpc), Some(_)) => match client
                    .get(format!("{rpc}/state"))
                    .timeout(Duration::from_secs(1))
                    .send()
                    .await
                {
                    Ok(r) => r
                        .json::<serde_json::Value>()
                        .await
                        .ok()
                        .and_then(|s| {
                            let base = s["orphaning"]["prev_hash"].as_str().unwrap_or("");
                            Some((s["tip"].as_str()?.to_string(), base.to_string()))
                        })
                        .unwrap_or_default(),
                    Err(_) => Default::default(),
                },
                _ => Default::default(),
            };
            let mw_moved = !mw_tip.is_empty() && (mw_tip != last_mw_tip || mw_base != last_mw_base);
            // A new midwimble tip may settle the midwimble blocks this pool
            // found, or have replaced one. Checked beside the job loop, so a
            // slow midwimble node never holds up midstate's jobs.
            if mw_moved && !MW_RECONCILING.swap(true, std::sync::atomic::Ordering::SeqCst) {
                let (state, client) = (state_clone.clone(), client.clone());
                tokio::spawn(async move {
                    if let Err(e) = reconcile_midwimble_blocks(&state, &client).await {
                        tracing::warn!("could not reconcile midwimble blocks: {e}");
                    }
                    MW_RECONCILING.store(false, std::sync::atomic::Ordering::SeqCst);
                });
            }

            if (current_tip != last_network_tip || force_new_job || mw_moved) && !current_tip.is_empty() {
                if !mw_tip.is_empty() {
                    last_mw_tip = mw_tip.clone();
                    last_mw_base = mw_base.clone();
                }

                 // Only reconcile if the network tip actually advanced
                if current_tip != last_network_tip {
                    if let Err(e) = reconcile_pending_blocks(&state_clone, &client, tip_height).await {
                        tracing::warn!("Failed to reconcile pending blocks: {}", e);
                    }
                }
                
                job_counter += 1;
                last_network_tip = current_tip.clone();

                // Clear the replay cache for the new block
                state_clone.valid_shares.write().await.clear();

                // Drop throttle entries that are already expired. The map is keyed
                // by address, so an attacker rotating through fresh random addresses
                // would otherwise grow it without bound; pruning on every job keeps
                // it proportional to the miners actually submitting right now.
                {
                    let now = std::time::Instant::now();
                    state_clone
                        .http_throttle
                        .write()
                        .await
                        .retain(|_, last| now.duration_since(*last) < HTTP_MIN_SUBMIT_INTERVAL);
                }

                // Only positive-score rows are eligible for reward. A stale `score == 0`
                // row (e.g. the pool fee address, or a miner whose score was fully
                // consumed and never removed) contributes no work and MUST NOT enter the
                // allocator: the greedy loop below drives active miners' simulated scores
                // negative over a long coin decomposition, at which point a leaf sitting at
                // exactly 0 becomes the highest remaining score and captures the tail of the
                // distribution. Filtering here also keeps zero-score leaves out of the
                // Merkle tree and the committed-score snapshot, so the precommitment only
                // ever commits to addresses that actually worked the round.
                let mut shares_vec = Vec::new();
                let mut total_score = 0u128;
                if let Ok(read_txn) = state_clone.db.begin_read() {
                    if let Ok(table) = read_txn.open_table(SHARES_TABLE) {
                        for iter in table.iter().unwrap() {
                            let (addr, score) = iter.unwrap();
                            let s = score.value();
                            if s == 0 { continue; }
                            let mut a = [0u8; 32];
                            a.copy_from_slice(addr.value());
                            shares_vec.push((a, s));
                            total_score += s as u128;
                        }
                    }
                }

                // Payout names: resolved for this job, paid at what they
                // resolve to; one that resolves to nothing, or to an address
                // another miner is credited at, waits for a later job.
                let mut paid_names: HashMap<[u8; 32], ([u8; 32], String)> = HashMap::new();
                let named = payout_names(&state_clone.db);
                if shares_vec.iter().any(|(k, _)| named.contains_key(k)) {
                    let keys: HashSet<[u8; 32]> = shares_vec.iter().map(|(k, _)| *k).collect();
                    let mut paid_to: HashSet<[u8; 32]> = HashSet::new();
                    let mut held = Vec::new();
                    for (key, score) in shares_vec.iter().copied() {
                        let Some(name) = named.get(&key) else { continue };
                        match resolve_payout_name(&client, &rpc_url, name).await {
                            Ok(at) if !keys.contains(&at) && paid_to.insert(at) => {
                                paid_names.insert(at, (key, name.clone()));
                            }
                            Ok(at) => {
                                tracing::warn!("payout name {name}.mds resolves to {}, which another miner is paid at; its score waits", hex::encode(at));
                                held.push(key);
                            }
                            Err(e) => {
                                tracing::warn!("payout name {name}.mds is not paid this job ({e}); its score of {score} waits");
                                held.push(key);
                            }
                        }
                    }
                    if !held.is_empty() {
                        shares_vec.retain(|(k, _)| !held.contains(k));
                        total_score = shares_vec.iter().map(|(_, s)| *s as u128).sum();
                    }
                }
                let by_key: HashMap<[u8; 32], [u8; 32]> = paid_names.iter().map(|(at, (k, _))| (*k, *at)).collect();
                let pay_at = |k: &[u8; 32]| by_key.get(k).copied().unwrap_or(*k);

                // Published with the job below, not here: see there.
                let mut tree = ShareMerkleTree::build(shares_vec.clone());
                tree.paid_at = paid_names.iter().map(|(at, (k, n))| (*k, (*at, n.clone()))).collect();

                let mut expected_total = net_state["block_reward"].as_u64().unwrap_or(0);
                state_clone.current_block_reward.store(expected_total, std::sync::atomic::Ordering::Relaxed);
                
                // ── Proportional Reward Distribution Algorithm ──
                // Calculates the pool fee, then distributes the remaining reward
                // across all miners proportional to their accumulated scores.
                // Output values MUST be powers of 2. `split_with_floor` gives every
                // miner with score at least one coin and splits coins until each
                // payout is within 1/256 of the block of its exact share.
                // Merged mining: one midwimble job per template, paying the
                // midwimble score table, its commitment planted in the salt of
                // the last coinbase output (the score root keeps the first fee
                // coin's). Every failure here is soft — the pool simply mines
                // midstate alone. The draw that picks which small miners a
                // midwimble block pays is seeded by both tips and the score
                // root, none of which the pool can re-roll.
                let merging = state_clone.midwimble_rpc.is_some() && state_clone.midwimble_address.is_some();
                let mut merge_error: Option<String> = None;
                let co_pay = {
                    let cache = state_clone.co_bonds.read().await;
                    co_bond_pay(&state_clone.db, state_clone.co_bond_terms, cache.node.as_ref())
                };
                let merge_plan = match (state_clone.midwimble_rpc.as_deref(), state_clone.midwimble_address.as_deref()) {
                    (Some(mw_rpc), Some(mw_pool)) => {
                        let mut seed_data = b"midstate.pool.midwimble-draw.v1".to_vec();
                        seed_data.extend_from_slice(current_tip.as_bytes());
                        seed_data.extend_from_slice(last_mw_tip.as_bytes());
                        seed_data.extend_from_slice(&tree.root);
                        plan_merge(
                            &state_clone.db,
                            &client,
                            mw_rpc,
                            mw_pool,
                            state_clone.midwimble_pq_address.as_deref(),
                            state_clone.midwimble_fee_percent,
                            &hash(&seed_data),
                            crate::core::types::pow_algo_at(tip_height),
                            &co_pay,
                        )
                        .await
                        .map_err(|e| merge_error = Some(e))
                        .ok()
                    }
                    _ => None,
                };
                let mut merge_commit: Option<MergeCommit> = None;
                let template_data = loop {
                    let mut coinbase_json = Vec::new();
                    
                    let pool_fee = (expected_total as f64 * (state_clone.pool_fee_percent / 100.0)) as u64;
                    let safe_pool_fee = pool_fee.max(1); 
                    let actual_distributable = expected_total.saturating_sub(safe_pool_fee);
                    
                    let fee_coins = crate::core::types::decompose_value(safe_pool_fee);
                    for (i, coin) in fee_coins.into_iter().enumerate() {
                        // Embed the Merkle Precommitment in the FIRST fee coin's salt.
                        let salt = if i == 0 { 
                            hex::encode(tree.root) 
                        } else { 
                            hex::encode(rand::random::<[u8; 32]>()) 
                        };
                        
                        coinbase_json.push(serde_json::json!({
                            "address": state_clone.pool_address,
                            "value": coin,
                            "salt": salt 
                        }));
                    }

                    if actual_distributable > 0 {
                        // Every miner in the committed tree gets at least one
                        // coin: a miner's audit disconnects it when it has score
                        // but no payout, which locked small miners out.
                        let floor_split = if total_score > 0 {
                            split_with_floor(actual_distributable, &shares_vec)
                        } else {
                            None
                        };
                        if let Some(coins) = floor_split {
                            for (addr, coin) in coins {
                                coinbase_json.push(serde_json::json!({
                                    "address": hex::encode(pay_at(&addr)),
                                    "value": coin,
                                    "salt": hex::encode(rand::random::<[u8; 32]>())
                                }));
                            }
                        } else if total_score > 0 {
                            let mut scores: HashMap<_, i64> = shares_vec.clone().into_iter().map(|(k,v)| (k, v as i64)).collect();
                            for coin in crate::core::types::decompose_value(actual_distributable).into_iter().rev() {
                                let mut best_miner = [0u8; 32];
                                let mut max_score = i64::MIN;
                                for (addr, &score) in &scores {
                                    if score > max_score { max_score = score; best_miner = *addr; }
                                }
                                coinbase_json.push(serde_json::json!({
                                    "address": hex::encode(pay_at(&best_miner)),
                                    "value": coin,
                                    "salt": hex::encode(rand::random::<[u8; 32]>())
                                }));
                                let simulated_drop = ((coin as u128 * total_score) / (actual_distributable as u128)) as i64;
                                *scores.get_mut(&best_miner).unwrap() -= simulated_drop.max(1);
                            }
                        } else {
                            for coin in crate::core::types::decompose_value(actual_distributable) {
                                coinbase_json.push(serde_json::json!({
                                    "address": state_clone.pool_address,
                                    "value": coin,
                                    "salt": hex::encode(rand::random::<[u8; 32]>())
                                }));
                            }
                        }
                    }

                    // A retry rebuilds the coinbase, so last attempt's commitment
                    // must not survive into a job whose salt no longer carries it.
                    merge_commit.take();
                    if let Some((commitment, plan)) = &merge_plan {
                        // The first output's salt is the score root that miners
                        // audit; with one output there is nowhere else to put it.
                        if coinbase_json.len() > 1 {
                            let last = coinbase_json.len() - 1;
                            coinbase_json[last]["salt"] = serde_json::json!(commitment);
                            merge_commit = Some(MergeCommit { commit_index: last, ..plan.clone() });
                        }
                    }

                    let req = serde_json::json!({ "coinbase": coinbase_json });
                    let post_res = client.post(&format!("{}/block_template", rpc_url)).json(&req).send().await;
                    if let Err(ref e) = post_res {
                        tracing::error!("block_template request to {} failed: {}", rpc_url, e);
                    }
                    if let Ok(res) = post_res {
                        let parsed = res.json::<serde_json::Value>().await;
                        if let Err(ref e) = parsed {
                            tracing::error!("block_template response was not valid JSON: {}", e);
                        }
                        if let Ok(json) = parsed {
                            if let Some(err) = json.get("error") {
                                let err_str = err.as_str().unwrap_or("");
                                // Re-sync mempool fees dynamically if the node rejects our block value
                                if err_str.contains("Expected: ") {
                                    if let Some(num_str) = err_str.split("Expected: ").nth(1) {
                                        if let Ok(new_expected) = num_str.parse::<u64>() {
                                            tracing::info!("Mempool fees detected. Adjusting block value to {}", new_expected);
                                            expected_total = new_expected;
                                            continue; 
                                        }
                                    }
                                }
                                tracing::error!("Node rejected block template request: {}", err_str);
                                break None;
                            }
                            break Some(json);
                        }
                    }
                    break None;
                };

                if let Some(template) = template_data {
                    // Bonded PoW: the node may add royalty outputs to the
                    // coinbase (after the first output, before the last), so
                    // find the commitment in the template it returned.
                    if let (Some(m), Some((commitment, _))) = (merge_commit.as_mut(), &merge_plan) {
                        let salts = template["batch_template"]["coinbase"].as_array().map(|cb| {
                            cb.iter().map(|o| o["salt"].clone()).collect::<Vec<_>>()
                        });
                        let want = serde_json::json!(commitment);
                        let found = salts.as_ref().and_then(|salts| {
                            salts.iter().position(|salt| {
                                *salt == want
                                    || salt.as_array().is_some_and(|bytes| {
                                        let b: Vec<u8> = bytes.iter().filter_map(|x| x.as_u64().map(|v| v as u8)).collect();
                                        Some(hex::encode(b)) == want.as_str().map(str::to_string)
                                    })
                            })
                        });
                        match found {
                            Some(i) => m.commit_index = i,
                            None => {
                                tracing::warn!("the template lost the midwimble commitment; mining midstate alone this job");
                                merge_commit = None;
                            }
                        }
                    }
                    if let Some(m_hex) = template["mining_midstate"].as_str() {
                        let mut m_hash = [0u8; 32];
                        hex::decode_to_slice(m_hex, &mut m_hash).unwrap();

                        let job = Job {
                            job_id: job_counter,
                            mining_hash: m_hash,
                            share_target: state_clone.share_target,
                            network_target: n_target,
                            midwimble: merge_commit.clone(),
                            batch_template: template["batch_template"].clone(),
                            height: tip_height,
                            committed_scores: std::sync::Arc::new(shares_vec.clone()),
                            paid_names: std::sync::Arc::new(paid_names.clone()),
                        };

                        if merging {
                            let now = std::time::SystemTime::now()
                                .duration_since(std::time::UNIX_EPOCH)
                                .map_or(0, |d| d.as_secs());
                            *state_clone.merge_status.write().await =
                                MergeStatus::of_job(merge_commit.as_ref(), merge_error.as_deref(), now);
                        }
                        // The job and the tree behind its root go out together.
                        // The tree used to be swapped in before the template was
                        // even requested, so /api/proof served it while miners
                        // were still on the previous job (and, when the request
                        // failed, until the next job): their audit computed a
                        // root the job did not claim, and they disconnected.
                        {
                            let mut recent = state_clone.recent_trees.write().await;
                            recent.push_back(tree.clone());
                            while recent.len() > RECENT_TREES {
                                recent.pop_front();
                            }
                        }
                        *state_clone.current_tree.write().await = tree.clone();
                        *state_clone.current_job.write().await = Some(job.clone());
                        let _ = state_clone.job_notifier.send(job);
                        tracing::info!("new job {}: root {}", job_counter, hex::encode(&tree.root[..8]));
                    }
                } else {
                    last_network_tip.clear();
                }
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    });

    loop {
        let (socket, _) = stratum_listener.accept().await.unwrap();
        let state = state.clone();
        tokio::spawn(async move {
            let _ = handle_miner(socket, state).await;
        });
    }
}

// ── HTTP Mining Protocol (browser / web-wallet miners) ──────────────────────
//
// Browsers cannot open raw TCP sockets, so the web wallet can never speak
// Stratum. These two endpoints expose the *same* job and the *same* share
// pipeline over plain request/response HTTP on the audit port:
//
//   GET  /api/template?address=<addr>   → the current job
//   POST /api/submit  {job_id, nonce, address, worker} → share result
//
// The protocol is deliberately poll-based rather than push-based. A browser
// miner runs at single-digit hashes per second (one nonce is a 1,000,000-round
// sequential BLAKE3 chain), so it produces a share every few minutes and a
// one-second template poll is already far finer-grained than it needs.
//
// # Why submissions carry only (job_id, nonce)
// The obvious shape — have the client POST the finished `batch` it just mined —
// is unsafe: the batch contains the coinbase, so a miner could rewrite the
// payout addresses to send the entire block reward to themselves and the pool
// would faithfully relay it to the node. A `job_id` plus a `nonce` is the
// complete proof-of-work claim; the pool rebuilds the block from the template
// it generated and still holds. There is nothing miner-supplied in the block.

/// Query for `GET /api/template`.
#[derive(Deserialize)]
struct HttpTemplateQuery {
    /// Raw 64-char hex or the 72-char checksummed UI address. Used only to
    /// report that miner's current score back to them; it is not registered or
    /// trusted at this point (score is credited on submit, never on request).
    /// May be empty for a miner paid only in midwimble (see [`MinerId`]).
    #[serde(default)]
    address: String,
    /// The miner's midwimble address, to report its midwimble score.
    #[serde(default)]
    midwimble_address: Option<String>,
    /// Its PQ address, to pair with the one above from activation on.
    #[serde(default)]
    midwimble_pq_address: Option<String>,
}

/// Who a template request or a share is for.
///
/// A miner names a midstate address, a midwimble address, or both. One that
/// names only a midwimble address is paid only in midwimble: the midstate
/// part of its shares goes to the pool's own address, the way the pool keeps
/// the midwimble part of a miner who names no midwimble address. That takes
/// a pool that merge-mines, or the work would pay its miner nothing.
#[derive(Clone, Debug, PartialEq)]
struct MinerId {
    /// The midstate address its shares are credited to: its own, the pool's,
    /// or a payout name's key ([`name_key`]).
    midstate: [u8; 32],
    /// Whether `midstate` is the miner's own address.
    own_midstate: bool,
    /// Its midwimble address in canonical form, if it named one.
    midwimble: Option<String>,
}

impl MinerId {
    /// Keys the submit throttle. Every miner paid only in midwimble credits
    /// the pool's midstate address, so keying those by it would make the
    /// throttle one interval for all of them together; they are keyed by
    /// their midwimble address instead.
    fn throttle_key(&self) -> [u8; 32] {
        match (&self.midwimble, self.own_midstate) {
            (Some(mw), false) => hash(&[b"midstate.pool.throttle.midwimble:".as_slice(), mw.as_bytes()].concat()),
            _ => self.midstate,
        }
    }

    /// The worker name a share is filed under. Miners paid only in midwimble
    /// all share the pool's midstate address, so each is filed under its own
    /// midwimble address to keep them apart in the dashboard's rig list.
    fn worker_label(&self, worker: Option<&str>) -> String {
        match (&self.midwimble, self.own_midstate) {
            (Some(mw), false) if mw.len() > 24 => format!("{}…{}", &mw[..12], &mw[mw.len() - 6..]),
            _ => worker.filter(|w| !w.is_empty()).unwrap_or("browser").to_string(),
        }
    }
}

/// What a miner's `address` credits: an address, or a payout name's key
/// (with the name, canonical).
fn payout_key(address: &str) -> Result<([u8; 32], Option<String>), String> {
    if crate::core::names::is_name(address) {
        let name = crate::core::names::normalize(address).map_err(|e| e.to_string())?;
        return Ok((name_key(&name), Some(name)));
    }
    crate::core::types::parse_address_flexible(address).map(|a| (a, None)).map_err(|e| e.to_string())
}

/// Reads who a request is for from its `address`, `midwimble_address` and
/// `midwimble_pq_address`. An error is the text to answer with.
///
/// `midwimble_address` may itself be an `mwpq1…` address (a miner that only
/// wants midwimble, paid from activation on); then it is also the key its
/// score is kept under. `midwimble_pq_address` pairs a PQ address with a
/// legacy one, and is remembered against the score key.
fn resolve_miner(
    state: &PoolState,
    address: &str,
    midwimble: Option<&str>,
    midwimble_pq: Option<&str>,
) -> Result<MinerId, String> {
    let mut midwimble = match midwimble.map(str::trim).filter(|a| !a.is_empty()) {
        None => None,
        Some(a) if a.starts_with("mwpq1") => {
            Some(parse_midwimble_pq_address(a).map_err(|e| format!("Invalid midwimble PQ address: {e}"))?)
        }
        Some(a) => Some(parse_midwimble_address(a).map_err(|e| format!("Invalid midwimble address: {e}"))?),
    };
    let midwimble_pq = match midwimble_pq.map(str::trim).filter(|a| !a.is_empty()) {
        None => None,
        Some(a) => Some(parse_midwimble_pq_address(a).map_err(|e| format!("Invalid midwimble PQ address: {e}"))?),
    };
    if let Some(pq) = &midwimble_pq {
        // A miner that gave only a PQ address is keyed by it.
        let key = midwimble.get_or_insert_with(|| pq.clone());
        if let Err(e) = set_midwimble_pq(&state.db, key, pq) {
            tracing::warn!("could not record a miner's PQ address: {e}");
        }
    }
    let address = address.trim();
    if !address.is_empty() {
        let (midstate, name) = payout_key(address).map_err(|e| format!("Invalid address: {e}"))?;
        if let Some(name) = name {
            remember_payout_name(&state.db, &midstate, &name)?;
        }
        return Ok(MinerId { midstate, own_midstate: true, midwimble });
    }
    let Some(midwimble) = midwimble else {
        return Err("Invalid address: give a midstate address, a midwimble address, or both".into());
    };
    if state.midwimble_rpc.is_none() || state.midwimble_address.is_none() {
        return Err("This pool doesn't merge-mine midwimble, so it needs a midstate address to pay".into());
    }
    let mut midstate = [0u8; 32];
    hex::decode_to_slice(&state.pool_address, &mut midstate)
        .map_err(|_| "Internal error: the pool's own address is unreadable".to_string())?;
    Ok(MinerId { midstate, own_midstate: false, midwimble: Some(midwimble) })
}

/// Serves the current job to an HTTP miner.
///
/// `target` is the pool's **share** target, not the network target: browser
/// miners grind toward the (much easier) share threshold and the pool decides
/// server-side whether a given share also happens to clear the network. Both
/// are returned so the client can display real odds.
async fn get_http_template(
    State(state): State<Arc<PoolState>>,
    Query(query): Query<HttpTemplateQuery>,
) -> (axum::http::StatusCode, Json<serde_json::Value>) {
    let miner = match resolve_miner(
        &state,
        &query.address,
        query.midwimble_address.as_deref(),
        query.midwimble_pq_address.as_deref(),
    ) {
        Ok(m) => m,
        Err(e) => return (axum::http::StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": e }))),
    };

    match build_template_payload(&state, &miner).await {
        Ok(v) => (axum::http::StatusCode::OK, Json(v)),
        // No job means the backend node is syncing or unreachable. 503 (not
        // 500) so the client treats it as "retry shortly" rather than fatal.
        Err(e) => (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "error": e })),
        ),
    }
}

/// Reads a miner's current accumulated score.
async fn miner_score(state: &Arc<PoolState>, addr: &[u8; 32]) -> u64 {
    state
        .db
        .begin_read()
        .ok()
        .and_then(|txn| txn.open_table(SHARES_TABLE).ok())
        .and_then(|t| t.get(addr).ok().flatten().map(|v| v.value()))
        .unwrap_or(0)
}

/// Builds the job payload served to a miner, independent of transport.
///
/// Shared verbatim by `/api/template` and the WebRTC `get_template` method, so
/// a browser dialing the pool over libp2p and one polling over HTTP audit the
/// same precommitment against the same fields. Divergence here would mean the
/// two transports could disagree about which root was committed.
async fn build_template_payload(
    state: &Arc<PoolState>,
    miner: &MinerId,
) -> Result<serde_json::Value, String> {
    let job = match state.current_job.read().await.clone() {
        Some(j) => j,
        None => {
            return Err(
                "Pool has no active job (backend node syncing or unreachable). Retry shortly."
                    .to_string(),
            )
        }
    };

    // A miner paid only in midwimble has no midstate score of its own.
    let shares_recorded = if miner.own_midstate {
        serde_json::json!(miner_score(state, &miner.midstate).await)
    } else {
        serde_json::Value::Null
    };
    let midwimble = midwimble_template(state, &job, miner.midwimble.as_deref()).await;

    Ok(serde_json::json!({
            // Identifies which template a later submission belongs to. The client
            // must echo this back on submit; it is how a share mined against a
            // superseded template is detected and rejected as stale.
            "job_id":           job.job_id,
            "mining_midstate":  hex::encode(job.mining_hash),
            // The threshold the browser grinds against.
            "target":           hex::encode(job.share_target),
            // Informational: lets the UI show the real block odds behind a share.
            "network_target":   hex::encode(job.network_target),
            // Informational only — the pool rebuilds the block from its own copy.
            // Sent so the wallet can display the tx count for this template.
            "batch_template":   miner_view(&job.batch_template),
            "height":           job.height,
            // Which proof of work to grind ("blake3-chain" or "walk"); it
            // follows from the height, spelt out for clients.
            "pow":              crate::core::types::pow_algo_at(job.height).name(),
            "shares_recorded":  shares_recorded,
            // Precommitment anchor, so the client can cross-check /api/proof.
            "merkle_root":      hex::encode(state.current_tree.read().await.root),
            // The raw 32-byte pool fee address. The precommitment root is planted
            // in the salt of a coinbase output paying THIS address, so the client
            // needs it to locate the fee coin and confirm the root was actually
            // committed to the block rather than merely reported over the wire.
            "pool_address":     state.pool_address,
            "pool_fee_percent": state.pool_fee_percent,
            "midwimble_fee_percent": state.midwimble_fee_percent,
            "block_reward":     state.current_block_reward.load(std::sync::atomic::Ordering::Relaxed),
            // Merged mining, for wallets paid in midwimble: `null` unless
            // this pool merge-mines.
            "midwimble":        midwimble,
    }))
}

/// A template's midwimble section, `null` unless this pool merge-mines.
///
/// Whether the job also makes a midwimble block, which one and against what
/// target, and the score `address` holds against the pool's next midwimble
/// block, so a wallet paid in midwimble can show its odds and progress. When
/// the job doesn't merge, `note` says why. Shares earn midwimble score all
/// the same, paid by the next midwimble block the pool finds.
async fn midwimble_template(state: &PoolState, job: &Job, address: Option<&str>) -> serde_json::Value {
    let (Some(_), Some(pool_mw)) = (&state.midwimble_rpc, &state.midwimble_address) else {
        return serde_json::Value::Null;
    };
    let scores = midwimble_scores(&state.db);
    let total_score = scores.iter().fold(0u64, |sum, (_, s)| sum.saturating_add(*s));
    let score = address.map(|a| scores.iter().find(|(x, _)| x == a).map_or(0, |(_, s)| *s));
    let merge = job.midwimble.as_ref();
    let note = match merge {
        Some(m) => m.note.clone(),
        None => state.merge_status.read().await.note.clone(),
    };
    serde_json::json!({
        "active": merge.is_some(),
        "note": note,
        "height": merge.and_then(|m| m.height),
        "target": merge.map(|m| hex::encode(m.target)),
        "reward": merge.and_then(|m| m.reward),
        // What the pool keeps of each midwimble block, in percent.
        "fee_percent": state.midwimble_fee_percent,
        "score": score,
        "total_score": total_score,
        "pool_address": pool_mw,
    })
}

/// Body for `POST /api/submit`.
#[derive(Deserialize)]
struct HttpSubmitBody {
    job_id: u64,
    /// Accepted as a JSON string or number. JavaScript's `Number` cannot hold a
    /// u64 without silent precision loss above 2^53, so the web wallet sends the
    /// nonce as a decimal string; `parse_nonce` handles both encodings.
    nonce: serde_json::Value,
    /// May be empty for a miner paid only in midwimble (see [`MinerId`]).
    #[serde(default)]
    address: String,
    #[serde(default)]
    worker: Option<String>,
    /// Where this share earns midwimble when the pool merge-mines (optional).
    #[serde(default)]
    midwimble_address: Option<String>,
    /// The PQ address to pair with it, from activation on (optional).
    #[serde(default)]
    midwimble_pq_address: Option<String>,
}

/// Validates a share and renders the transport-neutral result body.
///
/// Both `/api/submit` and the WebRTC `submit_share` method call this, so the two
/// transports cannot drift into crediting shares differently or reporting
/// different scores for the same work. HTTP additionally maps the outcome onto a
/// status code; WebRTC just returns the body.
async fn submit_share_payload(
    state: &Arc<PoolState>,
    address: &str,
    worker: Option<&str>,
    midwimble_address: Option<&str>,
    midwimble_pq_address: Option<&str>,
    job_id: u64,
    nonce_raw: &serde_json::Value,
) -> (Option<ShareOutcome>, serde_json::Value) {
    let miner = match resolve_miner(state, address, midwimble_address, midwimble_pq_address) {
        Ok(m) => m,
        Err(e) => return (None, serde_json::json!({ "accepted": false, "error": e })),
    };
    let addr = miner.midstate;

    let nonce = match parse_nonce(nonce_raw) {
        Some(n) => n,
        None => {
            return (
                None,
                serde_json::json!({ "accepted": false, "error": "Nonce must be a u64 (decimal string or number)" }),
            )
        }
    };

    // Per-address throttle, checked before the VDF. This is the only thing
    // standing between a publicly reachable endpoint and an unbounded CPU sink,
    // and it applies to WebRTC too: a libp2p stream is no harder to open in bulk
    // than an HTTP request.
    {
        let now = std::time::Instant::now();
        let key = miner.throttle_key();
        let mut throttle = state.http_throttle.write().await;
        if let Some(last) = throttle.get(&key) {
            if now.duration_since(*last) < HTTP_MIN_SUBMIT_INTERVAL {
                return (
                    None,
                    serde_json::json!({ "accepted": false, "reason": "throttled", "error": "Submitting too fast" }),
                );
            }
        }
        throttle.insert(key, now);
    }

    let worker = miner.worker_label(worker);

    let outcome = match process_share(state, addr, &worker, miner.midwimble.as_deref(), job_id, nonce).await {
        Ok(o) => o,
        Err(e) => {
            tracing::error!("share processing failed: {}", e);
            return (
                None,
                serde_json::json!({ "accepted": false, "error": "Internal error validating share" }),
            );
        }
    };

    // Report the miner's post-credit scores so the client can show progress
    // without a second round trip: its midstate score (`null` for a miner
    // paid only in midwimble, which has none of its own) and, when it named
    // a midwimble address to a pool that merge-mines, its midwimble score.
    let score = if miner.own_midstate {
        serde_json::json!(miner_score(state, &addr).await)
    } else {
        serde_json::Value::Null
    };
    let midwimble_score = match (&miner.midwimble, &state.midwimble_rpc, &state.midwimble_address) {
        (Some(mw), Some(_), Some(_)) => serde_json::json!(midwimble_score(&state.db, mw)),
        _ => serde_json::Value::Null,
    };

    let mut body = match outcome {
        ShareOutcome::Accepted { is_block } => serde_json::json!({
            "accepted": true,
            "is_block": is_block,
            "score": score,
            "message": if is_block {
                "Share accepted — and it solved the block! Submitting to the network."
            } else {
                "Share accepted."
            }
        }),
        // Stale and duplicate are normal, expected races, not client errors, so
        // the client logs them quietly and keeps mining rather than alarming.
        ShareOutcome::StaleJob => serde_json::json!({
            "accepted": false, "is_block": false, "score": score,
            "reason": "stale", "message": "Stale share — the pool has moved to a new job."
        }),
        ShareOutcome::Duplicate => serde_json::json!({
            "accepted": false, "is_block": false, "score": score,
            "reason": "duplicate", "message": "Duplicate share."
        }),
        ShareOutcome::LowDifficulty => serde_json::json!({
            "accepted": false, "is_block": false, "score": score,
            "reason": "low_difficulty", "message": "Share did not meet the pool target."
        }),
        ShareOutcome::Busy => serde_json::json!({
            "accepted": false, "is_block": false, "score": score,
            "reason": "busy", "message": "Pool verifier saturated — retry this nonce shortly."
        }),
    };
    body["midwimble_score"] = midwimble_score;

    (Some(outcome), body)
}

/// Accepts a share from an HTTP miner and routes it through the shared pipeline.
async fn post_http_submit(
    State(state): State<Arc<PoolState>>,
    Json(body): Json<HttpSubmitBody>,
) -> (axum::http::StatusCode, Json<serde_json::Value>) {
    use axum::http::StatusCode;

    let (outcome, payload) = submit_share_payload(
        &state,
        &body.address,
        body.worker.as_deref(),
        body.midwimble_address.as_deref(),
        body.midwimble_pq_address.as_deref(),
        body.job_id,
        &body.nonce,
    )
    .await;

    let status = match outcome {
        Some(ShareOutcome::Busy) => StatusCode::SERVICE_UNAVAILABLE,
        Some(_) => StatusCode::OK,
        // No outcome means the request never reached the verifier: bad address,
        // bad nonce, or throttled. Distinguish throttling so a client can back
        // off rather than treating it as a permanent malformed-request error.
        None => {
            if payload.get("reason").and_then(|r| r.as_str()) == Some("throttled") {
                StatusCode::TOO_MANY_REQUESTS
            } else if payload.get("error").is_some()
                && payload["error"].as_str().map(|e| e.starts_with("Internal")).unwrap_or(false)
            {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::BAD_REQUEST
            }
        }
    };

    (status, Json(payload))
}

// ── WebRTC Transport (browser miners, no TLS / no CORS / push-based) ─────────
//
// A second front door onto exactly the same job and share pipeline as Stratum
// and HTTP. Browsers cannot open raw TCP, and reaching the HTTP port from an
// HTTPS-served wallet requires a CA-signed certificate on the pool. libp2p's
// webrtc-direct sidesteps both: the connection is authenticated by a certificate
// hash embedded in the multiaddr, so there is no domain, no CA, and no
// mixed-content block — the same trick `light_client.js` already uses to reach
// full nodes.
//
// The decisive advantage over HTTP is not the transport, it is that streams are
// bidirectional and long-lived. The HTTP path has browsers polling once a second
// and receiving the entire `batch_template` — every transaction in the block —
// even when nothing has changed. Here the pool subscribes each connected miner
// to the *same* `job_notifier` broadcast the Stratum handler uses and pushes
// `notify` the instant a job rotates, which also closes the stale-work window
// (with 60s blocks and 1s polling, miners burn up to ~1.6% of their work on
// templates that are already dead).
//
// Framing and protocol shape deliberately mirror `light_protocol.rs`: 4-byte
// little-endian length prefix followed by JSON, one request/response per stream,
// pushes as one-shot server-initiated streams. The wallet's existing
// `/midstate/light-push/2.0.0` reader works the same way, so the client side is
// a near-copy of code that already works.

#[cfg(feature = "webrtc")]
/// Request/response protocol: miner opens a stream, sends one request, reads one
/// response, stream closes.
pub const POOL_PROTOCOL: libp2p::StreamProtocol =
    libp2p::StreamProtocol::new("/midstate/pool/1.0.0");
#[cfg(feature = "webrtc")]
/// Push protocol: the pool opens a stream to a miner and sends one notification.
pub const POOL_PUSH_PROTOCOL: libp2p::StreamProtocol =
    libp2p::StreamProtocol::new("/midstate/pool-push/1.0.0");

#[cfg(feature = "webrtc")]
/// Cap on a single inbound pool request. Requests are tiny (an address, a job id
/// and a nonce); anything larger is malformed or hostile.
const MAX_POOL_MSG_SIZE: u32 = 64 * 1024;

#[cfg(feature = "webrtc")]
/// Reads one 4-byte-LE-length-prefixed JSON payload from a libp2p stream.
async fn read_framed<T: futures::AsyncRead + Unpin>(io: &mut T) -> anyhow::Result<Vec<u8>> {
    use futures::AsyncReadExt;
    let mut len_bytes = [0u8; 4];
    io.read_exact(&mut len_bytes).await?;
    let len = u32::from_le_bytes(len_bytes);
    if len > MAX_POOL_MSG_SIZE {
        anyhow::bail!("pool message too large: {} bytes", len);
    }
    let mut buf = vec![0u8; len as usize];
    io.read_exact(&mut buf).await?;
    Ok(buf)
}

#[cfg(feature = "webrtc")]
/// Writes one 4-byte-LE-length-prefixed JSON payload to a libp2p stream.
async fn write_framed<T: futures::AsyncWrite + Unpin>(
    io: &mut T,
    value: &serde_json::Value,
) -> anyhow::Result<()> {
    use futures::AsyncWriteExt;
    let bytes = serde_json::to_vec(value)?;
    io.write_all(&(bytes.len() as u32).to_le_bytes()).await?;
    io.write_all(&bytes).await?;
    io.flush().await?;
    Ok(())
}

#[cfg(feature = "webrtc")]
/// Loads the pool's libp2p identity from disk, generating it on first run.
///
/// # Why this must persist
/// The PeerId derived from this key is the `/p2p/<id>` component of the
/// multiaddr miners save in their wallet. Generating a fresh key each boot would
/// silently invalidate every saved pool address on every restart.
fn load_or_create_identity(path: &std::path::Path) -> anyhow::Result<libp2p::identity::Keypair> {
    if path.exists() {
        let bytes = std::fs::read(path)?;
        if let Ok(kp) = libp2p::identity::Keypair::from_protobuf_encoding(&bytes) {
            return Ok(kp);
        }
        tracing::warn!("pool identity at {:?} is unreadable; regenerating", path);
    }
    let kp = libp2p::identity::Keypair::generate_ed25519();
    write_secret(path, &kp.to_protobuf_encoding()?)?;
    tracing::info!("generated new pool libp2p identity at {:?}", path);
    Ok(kp)
}

#[cfg(feature = "webrtc")]
/// Writes private key material with owner-only permissions.
///
/// Both files this guards hold secrets: the libp2p identity is the pool's
/// signing key, and the WebRTC certificate embeds its private key. A plain
/// `fs::write` creates them under the process umask — commonly world-readable
/// 0644 — which on a shared or containerised host leaks the pool's identity to
/// any local user. Permissions are set before the bytes land, so there is no
/// window during which the file exists with looser modes.
fn write_secret(path: &std::path::Path, bytes: &[u8]) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        return Ok(());
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

#[cfg(feature = "webrtc")]
/// Loads the pool's WebRTC certificate from disk, generating it on first run.
///
/// # Why this must persist
/// webrtc-direct authenticates the server by a hash of this certificate, carried
/// in the multiaddr as `/certhash/<...>`. `network/mod.rs` calls
/// `Certificate::generate` on every node startup, which is fine for a node
/// (Kademlia and bootstrap discovery re-find it) but would be a serious bug for
/// a pool: miners persist the pool multiaddr in `localStorage`, so a rotating
/// certhash means every restart silently breaks every saved address with a
/// connection failure that looks like the pool being offline.
fn load_or_create_certificate(
    path: &std::path::Path,
) -> anyhow::Result<libp2p_webrtc::tokio::Certificate> {
    if path.exists() {
        let pem = std::fs::read_to_string(path)?;
        match libp2p_webrtc::tokio::Certificate::from_pem(&pem) {
            Ok(cert) => return Ok(cert),
            Err(e) => tracing::warn!("pool WebRTC certificate at {:?} is invalid ({}); regenerating — SAVED MINER ADDRESSES WILL BREAK", path, e),
        }
    }
    // NOTE: `Certificate::generate` takes its RNG parameter as `_rng` and never
    // reads it — the key comes from the crate's own entropy. So seeding it to
    // derive a reproducible certificate from a stored seed is not possible; the
    // certificate itself must be saved and reloaded, which is why the `pem`
    // feature on libp2p-webrtc is required rather than optional here.
    let cert = libp2p_webrtc::tokio::Certificate::generate(&mut rand::rngs::OsRng)
        .map_err(|e| anyhow::anyhow!("WebRTC certificate generation failed: {}", e))?;
    write_secret(path, cert.serialize_pem().as_bytes())?;
    tracing::info!("generated new pool WebRTC certificate at {:?}", path);
    Ok(cert)
}

#[cfg(feature = "webrtc")]
/// Closes the write side, then waits for the peer to close theirs before the
/// stream is dropped.
///
/// # Why this is not just `close()`
/// `close()` only *half*-closes: it signals EOF on our write side while our read
/// side stays open. Dropping the stream immediately afterwards — which is what
/// happens when the handler task returns — sends a RESET to the remote. The
/// browser surfaces that as "The stream has been reset" and discards the
/// response, even though the bytes were already on the wire. Draining to EOF
/// first lets the remote observe our FIN and close cleanly.
///
/// Bounded: a client that never closes its side must not pin a task forever.
async fn graceful_close(mut stream: libp2p::Stream) {
    use futures::{AsyncReadExt, AsyncWriteExt};
    if stream.close().await.is_err() {
        return;
    }
    let _ = tokio::time::timeout(Duration::from_secs(5), async move {
        let mut sink = [0u8; 64];
        loop {
            match stream.read(&mut sink).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
    })
    .await;
}

#[cfg(feature = "webrtc")]
/// Handles one inbound pool stream: read a request, answer it, close.
async fn handle_pool_stream(
    state: Arc<PoolState>,
    mut stream: libp2p::Stream,
) -> anyhow::Result<()> {
    let raw = read_framed(&mut stream).await?;
    let req: serde_json::Value = serde_json::from_slice(&raw)?;
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or(serde_json::Value::Null);

    let response = match method {
        "get_template" => {
            let address = params.get("address").and_then(|a| a.as_str()).unwrap_or("");
            let midwimble = params.get("midwimble_address").and_then(|a| a.as_str());
            let midwimble_pq = params.get("midwimble_pq_address").and_then(|a| a.as_str());
            match resolve_miner(&state, address, midwimble, midwimble_pq) {
                Ok(miner) => match build_template_payload(&state, &miner).await {
                    Ok(v) => serde_json::json!({ "ok": true, "data": v }),
                    Err(e) => serde_json::json!({ "ok": false, "error": e }),
                },
                Err(e) => serde_json::json!({ "ok": false, "error": e }),
            }
        }
        "submit_share" => {
            let address = params.get("address").and_then(|a| a.as_str()).unwrap_or("");
            let worker = params.get("worker").and_then(|w| w.as_str());
            let midwimble = params.get("midwimble_address").and_then(|a| a.as_str());
            let midwimble_pq = params.get("midwimble_pq_address").and_then(|a| a.as_str());
            let job_id = params.get("job_id").and_then(|j| j.as_u64()).unwrap_or(0);
            let nonce = params.get("nonce").cloned().unwrap_or(serde_json::Value::Null);
            let (_, body) =
                submit_share_payload(&state, address, worker, midwimble, midwimble_pq, job_id, &nonce).await;
            serde_json::json!({ "ok": true, "data": body })
        }
        "get_proof" => {
            // Mirrors GET /api/proof. Serving the audit over the same transport
            // matters: a miner that fetches its job over WebRTC but its proof
            // over HTTPS gains nothing, because the HTTPS hop is exactly the one
            // that needs a certificate the pool may not have.
            let address = params.get("address").and_then(|a| a.as_str()).unwrap_or("");
            match payout_key(address) {
                Ok((addr, _)) => {
                    let root = params.get("root").and_then(|r| r.as_str());
                    match proof_for(&state, &addr, root).await {
                        Ok(proof) => serde_json::json!({ "ok": true, "data": proof }),
                        Err(e) => serde_json::json!({ "ok": false, "error": e }),
                    }
                }
                Err(e) => serde_json::json!({ "ok": false, "error": format!("Invalid address: {}", e) }),
            }
        }
        other => serde_json::json!({ "ok": false, "error": format!("Unknown method: {}", other) }),
    };

    write_framed(&mut stream, &response).await?;
    graceful_close(stream).await;
    Ok(())
}

#[cfg(feature = "webrtc")]
/// Builds the pool's minimal libp2p swarm: webrtc-direct transport plus the
/// stream behaviour, and nothing else — no Kademlia, identify or relay, since
/// miners dial the pool by an address they already hold.
///
/// # Why this is a separate function
/// The `SwarmBuilder` phases return *different* error types:
/// `with_other_transport` yields `Result<_, TransportBuilderError>` while
/// `with_behaviour` yields `Result<_, Infallible>`. `and_then` requires both
/// arms to share one error type, so chaining them that way cannot typecheck no
/// matter how the closures are written. Giving the sequence its own function
/// lets `?` convert each error into one boxed type in turn.
fn build_pool_swarm(
    keypair: libp2p::identity::Keypair,
    certificate: libp2p_webrtc::tokio::Certificate,
) -> Result<libp2p::Swarm<libp2p_stream::Behaviour>, Box<dyn std::error::Error + Send + Sync>> {
    use libp2p_core::{muxing::StreamMuxerBox, Transport};

    Ok(libp2p::SwarmBuilder::with_existing_identity(keypair)
        .with_tokio()
        .with_other_transport(move |kp| {
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(
                libp2p_webrtc::tokio::Transport::new(kp.clone(), certificate)
                    .map(|(peer_id, conn), _| (peer_id, StreamMuxerBox::new(conn))),
            )
        })?
        .with_behaviour(|_| libp2p_stream::Behaviour::new())?
        .with_swarm_config(|c| {
            // Miners hold a connection open for the whole session and may sit
            // idle between shares for minutes at browser hashrates, so the idle
            // timeout has to be generous or the pool disconnects the very miners
            // it is trying to serve.
            c.with_idle_connection_timeout(Duration::from_secs(600))
        })
        .build())
}

#[cfg(feature = "webrtc")]
/// Boots the pool's WebRTC listener and its job-push loop.
///
/// Returns immediately; the swarm runs on a spawned task. The dialable multiaddr
/// is logged once the listener binds — that string is what miners paste into the
/// wallet, and it is only fully known after libp2p reports the listen address
/// (it carries the certhash).
async fn run_pool_webrtc(state: Arc<PoolState>, udp_port: u16, data_dir: std::path::PathBuf) {
    use futures::StreamExt;

    let keypair = match load_or_create_identity(&data_dir.join("pool_identity.key")) {
        Ok(k) => k,
        Err(e) => {
            tracing::error!("pool WebRTC disabled: could not load identity: {}", e);
            return;
        }
    };
    let certificate = match load_or_create_certificate(&data_dir.join("pool_webrtc_cert.pem")) {
        Ok(c) => c,
        Err(e) => {
            tracing::error!("pool WebRTC disabled: could not load certificate: {}", e);
            return;
        }
    };

    let local_peer = keypair.public().to_peer_id();

    let mut swarm = match build_pool_swarm(keypair, certificate) {
        Ok(s) => s,
        Err(e) => {
            tracing::error!("pool WebRTC disabled: swarm construction failed: {}", e);
            return;
        }
    };

    let mut control = swarm.behaviour_mut().new_control();
    let mut incoming = match control.accept(POOL_PROTOCOL) {
        Ok(i) => i,
        Err(e) => {
            tracing::error!("pool WebRTC disabled: could not register protocol: {}", e);
            return;
        }
    };

    let listen: libp2p::Multiaddr = match format!("/ip4/0.0.0.0/udp/{}/webrtc-direct", udp_port).parse() {
        Ok(a) => a,
        Err(e) => {
            tracing::error!("pool WebRTC disabled: bad listen address: {}", e);
            return;
        }
    };
    if let Err(e) = swarm.listen_on(listen) {
        tracing::error!("pool WebRTC disabled: listen failed on udp/{}: {}", udp_port, e);
        return;
    }

    // Miners currently connected, so job pushes go only to live sessions.
    let peers: Arc<RwLock<HashSet<libp2p::PeerId>>> = Arc::new(RwLock::new(HashSet::new()));

    // ── Job push loop ──
    // Subscribes to the SAME broadcast the Stratum handler uses, so a WebRTC
    // miner and a Stratum miner are notified of a new job by the same event and
    // can never be served different templates for the same height.
    {
        let peers = peers.clone();
        let mut job_rx = state.job_notifier.subscribe();
        let push_control = control.clone();
        tokio::spawn(async move {
            loop {
                let job = match job_rx.recv().await {
                    Ok(j) => j,
                    // Lagged means this task fell behind the broadcast ring. The
                    // next job supersedes any it missed, so resubscribing and
                    // waiting is correct — a miner briefly holds a stale template
                    // and the job_id check rejects its shares as stale, which is
                    // exactly the designed behaviour.
                    Err(broadcast::error::RecvError::Lagged(n)) => {
                        tracing::warn!("pool webrtc push lagged {} job(s)", n);
                        continue;
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                };

                let notification = serde_json::json!({
                    "method": "notify",
                    "params": {
                        "job_id":          job.job_id,
                        "mining_midstate": hex::encode(job.mining_hash),
                        "target":          hex::encode(job.share_target),
                        "network_target":  hex::encode(job.network_target),
                        "height":          job.height,
                        "pow":             crate::core::types::pow_algo_at(job.height).name(),
                    }
                });

                let targets: Vec<_> = peers.read().await.iter().copied().collect();
                for peer in targets {
                    let mut ctrl = push_control.clone();
                    let payload = notification.clone();
                    let peers = peers.clone();
                    tokio::spawn(async move {
                        // Bounded, like the node's light-push: a browser that
                        // stops reading must not pin a task forever.
                        let ok = tokio::time::timeout(Duration::from_secs(5), async move {
                            let mut stream = ctrl.open_stream(peer, POOL_PUSH_PROTOCOL).await.ok()?;
                            write_framed(&mut stream, &payload).await.ok()?;
                            // Same reset hazard as the request path: the browser
                            // reads until it has the whole framed payload, so
                            // dropping early loses the notification outright.
                            graceful_close(stream).await;
                            Some(())
                        })
                        .await;
                        if !matches!(ok, Ok(Some(()))) {
                            // A failed push means the miner is gone or wedged.
                            // Drop it so the peer set tracks reality.
                            peers.write().await.remove(&peer);
                        }
                    });
                }
            }
        });
    }

    // ── Inbound stream loop ──
    {
        let state = state.clone();
        tokio::spawn(async move {
            while let Some((peer, stream)) = incoming.next().await {
                let state = state.clone();
                tokio::spawn(async move {
                    if let Err(e) = handle_pool_stream(state, stream).await {
                        tracing::debug!("pool webrtc stream from {} ended: {}", peer, e);
                    }
                });
            }
        });
    }

    // ── Swarm event loop ──
    tokio::spawn(async move {
        loop {
            match swarm.select_next_some().await {
                libp2p::swarm::SwarmEvent::NewListenAddr { address, .. } => {
                    // This is the string miners paste into the wallet. It only
                    // becomes known here because libp2p appends the certhash.
                    let dialable = address
                        .clone()
                        .with(libp2p::multiaddr::Protocol::P2p(local_peer));
                    tracing::info!("pool WebRTC listening — miners connect to: {}", dialable);
                }
                libp2p::swarm::SwarmEvent::ConnectionEstablished { peer_id, .. } => {
                    peers.write().await.insert(peer_id);
                    tracing::debug!("pool webrtc miner connected: {}", peer_id);
                }
                libp2p::swarm::SwarmEvent::ConnectionClosed { peer_id, num_established, .. } => {
                    if num_established == 0 {
                        peers.write().await.remove(&peer_id);
                        tracing::debug!("pool webrtc miner disconnected: {}", peer_id);
                    }
                }
                _ => {}
            }
        }
    });
}

/// Parses a nonce supplied as either a JSON number or a decimal string.
fn parse_nonce(v: &serde_json::Value) -> Option<u64> {
    match v {
        serde_json::Value::Number(n) => n.as_u64(),
        serde_json::Value::String(s) => s.trim().parse::<u64>().ok(),
        _ => None,
    }
}

// ── Shared Share Pipeline (Stratum + HTTP) ──────────────────────────────────

/// The result of validating one submitted share.
#[derive(Debug, Clone, Copy)]
enum ShareOutcome {
    /// Met the pool's share target and was credited. `is_block` is true when the
    /// same hash also cleared the full network target, in which case the block
    /// has been handed to the background submission task.
    Accepted { is_block: bool },
    /// This nonce was already credited for this job.
    Duplicate,
    /// Genuine work, but above the share target.
    LowDifficulty,
    /// The `job_id` doesn't match the job currently being served.
    StaleJob,
    /// The verifier is saturated; the miner should retry the same nonce.
    Busy,
}

/// Validates and credits one share. This is the single entry point for **both**
/// the Stratum socket handler and the HTTP `/api/submit` endpoint.
///
/// # Reasoning
/// Replay protection, scoring, the network-target check and the block-submission
/// handoff are all consensus- and payout-critical. Implementing them twice — once
/// per transport — is how the two paths silently drift apart (one gets a bug fix,
/// the other doesn't, and the pool starts paying two different rates depending on
/// which port a miner connected to). Everything transport-specific stays in the
/// callers; everything that touches score lives here.
///
/// # Ordering note (replay cache vs. proof-of-work)
/// The nonce is inserted into `valid_shares` only **after** the work is proven.
/// Claiming it up front — as the original inline Stratum path did — lets anyone
/// with a socket burn the nonce space: submitting garbage nonces poisons the
/// cache so that an honest miner who later finds a real share on one of those
/// nonces is rejected as a "duplicate", and the set grows without bound on
/// unvalidated input until the next block clears it. Probing for membership
/// first (cheap) and inserting after (proven) keeps the fast path fast while
/// making the cache hold only real work.
///
/// # Formal Specification
///
/// ```text
/// Let  H(m, n)   = create_extension(m, n).final_hash        (the 1e6-round VDF)
///      score     : Address ⇸ ℕ                              (SHARES_TABLE)
///      seen      : ℙ ℕ                                      (valid_shares)
///      job       = current_job
///
/// Pre:
///   - true  (total: every rejection path is a normal return, never an error)
///
/// Post — exactly one outcome, and score changes on Accepted alone:
///
///   outcome! = Accepted{is_block} ⇔
///        job ≠ ⊥ ∧ job.job_id = job_id?
///      ∧ nonce? ∉ seen
///      ∧ H(job.mining_hash, nonce?) < job.share_target
///      ∧ seen'   = seen ∪ {nonce?}
///      ∧ score'  = score ⊕ {addr? ↦ score(addr?) + 1}
///      ∧ is_block = H(job.mining_hash, nonce?) < job.network_target
///
///   outcome! ∈ {StaleJob, Duplicate, LowDifficulty, Busy} ⇒
///        score' = score                       (no credit, ever)
///      ∧ seen'  = seen                        (no nonce burned)
///      ∧ rejected'(addr?) = rejected(addr?) + 1
///
/// Credit is exactly one point per accepted share, independent of how far
/// H fell below share_target. See `HTTP_MIN_SUBMIT_INTERVAL` and `--share-bits`:
/// changing the share target rescales what a point costs.
/// ```
///
/// ```zed
///     ProcessShare
///     ----------------
///     ΔShares
///     ΔValidShares
///     ΞCurrentJob
///     addr?    : Address
///     job_id?  : ℕ
///     nonce?   : ℕ
///     outcome! : ShareOutcome
///
///     pre  true
///
///     post outcome! = Accepted ⇒
///            job ≠ ⊥ ∧ job.job_id = job_id?
///            ∧ nonce? ∉ seen
///            ∧ H(job.mining_hash, nonce?) < job.share_target
///            ∧ seen' = seen ∪ {nonce?}
///            ∧ score' = score ⊕ {addr? ↦ score addr? + 1}
///
///     post outcome! ≠ Accepted ⇒ score' = score ∧ seen' = seen
///
///     post job' = job          (this operation never rotates the template)
/// ```
///
/// # Safety / Invariants
///
/// - **`seen` only ever holds proven nonces.** Insertion happens strictly after
///   the target comparison. This is what stops an unauthenticated caller from
///   burning nonce space or growing the set on garbage input.
/// - **A rejected share must leave `seen` untouched.** The late-stale path
///   therefore *rolls back* its insertion: `seen` is keyed by nonce alone and
///   cleared per **block**, while jobs rotate more often than blocks (any
///   template rebuild on the same tip). A burned entry would reject that nonce
///   for the remainder of the block even though the new job's midstate makes it
///   legitimately re-mineable.
/// - **Score is credited at most once per (job, nonce).** Enforced by `seen`,
///   which is why its correctness is a payout property and not just a
///   performance one.
/// - **`is_block` is decided from the same hash that cleared `share_target`,**
///   never recomputed, so a share and the block it may also solve can never
///   disagree.
/// - **This is the single entry point for both transports.** Any invariant above
///   holds for Stratum, HTTP and WebRTC identically, because none of them may
///   credit score by another route.
async fn process_share(
    state: &Arc<PoolState>,
    miner_addr: [u8; 32],
    worker_name: &str,
    midwimble_addr: Option<&str>,
    job_id: u64,
    nonce: u64,
) -> anyhow::Result<ShareOutcome> {
    // Snapshot the job. Everything below validates against THIS job, and the
    // job_id is re-checked after the VDF so a template rotation mid-verify can't
    // credit work against a template that is no longer being paid out.
    let job = match state.current_job.read().await.clone() {
        Some(j) if j.job_id == job_id => j,
        _ => return Ok(ShareOutcome::StaleJob),
    };

    // Cheap probe before spending ~150ms of CPU on a nonce we already hold.
    // The guard is scoped and dropped before the `.await` below: holding a read
    // lock across an await point is how a write-preferring RwLock deadlocks.
    let seen = { state.valid_shares.read().await.contains(&nonce) };
    if seen {
        bump_rejected(state, miner_addr).await;
        return Ok(ShareOutcome::Duplicate);
    }

    // Hold a permit across the blocking VDF so the two transports share one
    // CPU budget. `try_acquire` rather than `acquire`: a queued HTTP request
    // just holds a connection open and lets the backlog grow, whereas telling
    // the miner "busy, retry" keeps the work on their side.
    let _permit = match state.verify_permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => return Ok(ShareOutcome::Busy),
    };

    let (m_hash, height) = (job.mining_hash, job.height);
    let ext = tokio::task::spawn_blocking(move || create_extension_at(height, m_hash, nonce)).await?;
    drop(_permit);

    if ext.final_hash >= job.share_target {
        bump_rejected(state, miner_addr).await;
        return Ok(ShareOutcome::LowDifficulty);
    }

    // Claim the nonce now that the work behind it is proven. Losing this race
    // means another connection submitted the same proven nonce first.
    {
        let mut cache = state.valid_shares.write().await;
        if !cache.insert(nonce) {
            drop(cache);
            bump_rejected(state, miner_addr).await;
            return Ok(ShareOutcome::Duplicate);
        }
    }

    // The VDF above is slow enough that a new block can land mid-verify. If the
    // job rotated, the share is against a dead template: don't credit it, and
    // don't try to submit it as a block.
    let still_current = {
        matches!(state.current_job.read().await.as_ref(), Some(j) if j.job_id == job_id)
    };
    if !still_current {
        // Release the nonce we just claimed. `valid_shares` is keyed by nonce
        // alone and is cleared per BLOCK, not per job — several jobs share one
        // cache whenever the template is rebuilt on the same tip. Leaving a
        // burned entry behind would therefore reject that nonce for the rest of
        // the block, even though the rotated job has a different midstate and the
        // nonce is legitimately re-mineable against it. Rolling back keeps the
        // postcondition "outcome ≠ Accepted ⇒ valid_shares' = valid_shares" true.
        state.valid_shares.write().await.remove(&nonce);
        bump_rejected(state, miner_addr).await;
        return Ok(ShareOutcome::StaleJob);
    }

    {
        let write_txn = state.db.begin_write()?;
        {
            let mut table = write_txn.open_table(SHARES_TABLE)?;
            let current = table.get(&miner_addr)?.map(|v| v.value()).unwrap_or(0);
            table.insert(&miner_addr, current + 1)?;
        }
        // Merge-mining: the same share earns a point of midwimble score for
        // the midwimble address this miner gave, or the pool's own if none.
        if let (Some(_), Some(pool_mw)) = (&state.midwimble_rpc, &state.midwimble_address) {
            let key = midwimble_addr.unwrap_or(pool_mw.as_str());
            let mut table = write_txn.open_table(MW_SHARES_TABLE)?;
            let current = table.get(key)?.map(|v| v.value()).unwrap_or(0);
            table.insert(key, current + 1)?;
        }
        write_txn.commit()?;
    }

    state.share_stats.write().await.entry(miner_addr).or_insert((0, 0)).0 += 1;
    *state
        .worker_stats
        .write()
        .await
        .entry((miner_addr, worker_name.to_string()))
        .or_insert(0) += 1;

    let is_block = ext.final_hash < job.network_target;
    if is_block {
        tracing::info!(
            "block found by miner {}. submitting to network.",
            hex::encode(&miner_addr[..8])
        );
        spawn_block_submission(state, job.clone(), ext.clone());
    }
    if let Some(merge) = job.midwimble.clone() {
        if ext.final_hash < merge.target && !merge.claimed.swap(true, std::sync::atomic::Ordering::SeqCst) {
            tracing::info!("that share is also a midwimble block; submitting it");
            // Taken now, before the block can move midwimble's tip, so the
            // next job is never built on scores this block already pays.
            let taken = match settle_midwimble_scores(&state.db, &merge.paid, false) {
                Ok(()) => true,
                Err(e) => {
                    tracing::error!("could not take the scores this midwimble block pays: {e}");
                    false
                }
            };
            spawn_midwimble_submission(state, &job, merge, &ext, taken);
        }
    }

    Ok(ShareOutcome::Accepted { is_block })
}

/// Records a rejected share against a miner's lifetime efficiency tally.
async fn bump_rejected(state: &Arc<PoolState>, miner_addr: [u8; 32]) {
    state.share_stats.write().await.entry(miner_addr).or_insert((0, 0)).1 += 1;
}

/// A share that also cleared midwimble's target is a midwimble block. The
/// midwimble node rebuilds the parent proof from this template, seals the
/// block and applies it; the pool never touches midwimble's block format.
///
/// The scores the block pays were taken out of the table before this was
/// called (`scores_taken`). If the node doesn't accept the block they are put
/// back, and the job may submit another winning share.
fn spawn_midwimble_submission(
    state: &Arc<PoolState>,
    job: &Job,
    merge: MergeCommit,
    ext: &Extension,
    scores_taken: bool,
) {
    let Some(rpc) = state.midwimble_rpc.clone() else {
        return;
    };
    // The midstate block whose proof of work the midwimble block carries:
    // midwimble's explorer names it for the block, which is how the pool
    // finds its block again (`reconcile_midwimble_blocks`).
    let midstate_block = hex::encode(ext.final_hash);
    let body = serde_json::json!({
        "mining_hash": merge.mining_hash,
        "batch_template": job.batch_template,
        "commit_index": merge.commit_index,
        "nonce": ext.nonce,
        "final_hash": midstate_block,
    });
    let state = state.clone();
    tokio::spawn(async move {
        let answer = match reqwest::Client::new()
            .post(format!("{rpc}/merge/found"))
            .json(&body)
            .send()
            .await
        {
            Ok(r) => {
                let ok = r.status().is_success();
                let reply: serde_json::Value = r.json().await.unwrap_or_default();
                if ok && reply["accepted"].as_bool() == Some(true) {
                    Ok(reply)
                } else {
                    Err(reply.to_string())
                }
            }
            Err(e) => Err(e.to_string()),
        };
        match answer {
            Ok(reply) => {
                tracing::info!("midwimble block accepted at height {}", reply["height"]);
                // Watched until it settles: if midwimble replaces it, these
                // scores go back (`reconcile_midwimble_blocks`).
                let paid: &[(String, u64)] = if scores_taken { &merge.paid } else { &[] };
                let height = reply["height"].as_u64().or(merge.height);
                if let Err(e) =
                    record_midwimble_block(&state.db, height, &merge, &midstate_block, paid)
                {
                    tracing::warn!("could not record the midwimble block: {e}");
                }
                // Midwimble's tip has moved, so this job's commitment is spent.
                state.force_new_job.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            Err(e) => {
                tracing::warn!("midwimble block not accepted: {e}");
                if scores_taken {
                    if let Err(e) = settle_midwimble_scores(&state.db, &merge.paid, true) {
                        tracing::error!("could not restore the scores of a refused midwimble block: {e}");
                    }
                }
                merge.claimed.store(false, std::sync::atomic::Ordering::SeqCst);
            }
        }
    });
}

/// Reconstructs the full block from the pool's own stored template, submits it
/// to the core node, and — only on a confirmed `HTTP 200` — applies the score
/// deductions and writes the payout/committed-score history.
///
/// # Security
/// The batch is rebuilt from `job.batch_template`, the template the pool itself
/// generated and broadcast. Nothing block-shaped supplied by a miner is ever
/// used: a share submission carries only a `job_id` and a `nonce`, so a miner
/// cannot rewrite the coinbase to redirect the reward to themselves.
fn spawn_block_submission(state: &Arc<PoolState>, job: Job, ext: Extension) {
    // Capture block identity for the dashboard BEFORE `job` is consumed: the PoW
    // hash (for the Explorer hyperlink) and the network target in force for this
    // block, so historical "luck" is computed exactly rather than approximated
    // against the *current* difficulty.
    let block_hash_hex = hex::encode(ext.final_hash);
    let block_net_target_hex = hex::encode(job.network_target);
    let block_height = job.height;
    let committed_scores = job.committed_scores.clone();
    let job_names = job.paid_names.clone();

    let mut batch: Batch = match serde_json::from_value(job.batch_template) {
        Ok(b) => b,
        Err(e) => {
            // Previously an `.unwrap()`. A malformed template is the node's or
            // the pool's fault, not the miner's, and panicking here would kill
            // the connection task holding a perfectly good block.
            tracing::error!("could not rebuild block from stored template: {}. dropping block.", e);
            state.force_new_job.store(true, std::sync::atomic::Ordering::SeqCst);
            return;
        }
    };
    batch.extension = ext;

    let total_reward: u64 = batch.coinbase.iter().map(|cb| cb.value).sum();
    let batch_for_node = batch.clone();
    let db_clone = state.db.clone();
    let rpc_url = state.node_rpc_url.clone();
    let submit_state = state.clone();

    tokio::spawn(async move {
        let res = reqwest::Client::new()
            .post(&format!("{}/submit_batch", rpc_url))
            .json(&batch_for_node)
            .send()
            .await;

        match res {
            Ok(resp) if resp.status().is_success() => {
                tracing::info!("block accepted by network. applying score deductions.");
                let write_txn = db_clone.begin_write().unwrap();
                {
                    let mut table = write_txn.open_table(SHARES_TABLE).unwrap();
                    let mut total_score = 0u128;
                    for iter in table.iter().unwrap() { total_score += iter.unwrap().1.value() as u128; }

                    let mut payouts = Vec::new();

                    // Track exact deductions to allow refunds on orphan ---
                    let mut actual_deductions = Vec::new();

                    for cb in &batch.coinbase {
                        let mut a = [0u8; 32]; a.copy_from_slice(&cb.address);
                        // A payout name's coin went to what it resolved to; its
                        // score is under the name's key.
                        let named = job_names.get(&a).cloned();
                        if let Some((key, name)) = &named {
                            tracing::info!("payout of {} to {name}.mds went to {}", cb.value, crate::core::types::encode_address_with_checksum(&a));
                            a = *key;
                        }
                        let deduction = ((cb.value as u128 * total_score) / (total_reward as u128)) as u64;
                        // Deduct ONLY from rows that already exist, and delete a row once its
                        // remaining score hits 0. Writing back `0.saturating_sub(d) = 0` for an
                        // absent address (the pool fee address, or any coinbase output not in
                        // SHARES_TABLE) is what previously seeded permanent zero-score rows; those
                        // rows then leaked into the allocator and captured block rewards. redb has
                        // no delete-if-absent, so guard the remove on the row existing.
                        if let Some(current) = table.get(&a).unwrap().map(|v| v.value()) {
                            // Audit M1: record what was ACTUALLY removed (min(current,
                            // deduction)) in BOTH branches, so an orphan refund restores
                            // exactly the pre-block score instead of over-crediting an
                            // emptied row by the larger coin-sized deduction.
                            let removed = current.min(deduction);
                            let remaining = current - removed;
                            if remaining > 0 {
                                table.insert(&a, remaining).unwrap();
                            } else {
                                table.remove(&a).unwrap();
                            }
                            actual_deductions.push((hex::encode(a), removed));
                        }

                        let mut row = serde_json::json!({
                            "address": crate::core::types::encode_address_with_checksum(&cb.address),
                            "value": cb.value
                        });
                        if let Some((_, name)) = named {
                            row["name"] = format!("{name}{}", crate::core::names::SUFFIX).into();
                        }
                        payouts.push(row);
                    }

                    let mut b_table = write_txn.open_table(BLOCKS_TABLE).unwrap();
                    let block_data = serde_json::json!({
                        "timestamp": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs(),
                        "block_ts": batch.timestamp,
                        "hash": block_hash_hex,
                        "height": block_height,
                        "total_score": total_score as u64,
                        "net_target": block_net_target_hex,
                        "payouts": payouts,
                        "status": "pending" 
                    }).to_string();
                    b_table.insert(batch.timestamp, block_data.as_str()).unwrap();

                    // Save to Pending Blocks for Maturity Pipeline ---
                    let pending_data = serde_json::json!({
                        "hash": block_hash_hex,
                        "block_ts": batch.timestamp,
                        "deductions": actual_deductions
                    }).to_string();
                    let mut p_table = write_txn.open_table(PENDING_BLOCKS_TABLE).unwrap();
                    p_table.insert(block_height, pending_data.as_str()).unwrap();
                    // ---------------------------------------------------------

                    // Persist the committed score snapshot (split-verification).
                    // `committed_total` is the sum of the snapshot — the basis the coinbase
                    // payouts were proportioned against, not the accept-time table total
                    // used for the deductions above.
                    let committed_total: u128 = committed_scores.iter().map(|(_, s)| *s as u128).sum();
                    let scores_json: Vec<serde_json::Value> = committed_scores.iter().map(|(a, s)| serde_json::json!({
                        "address": crate::core::types::encode_address_with_checksum(a),
                        "score": s
                    })).collect();
                    let scores_data = serde_json::json!({
                        "total_score": committed_total as u64,
                        "scores": scores_json
                    }).to_string();
                    let mut s_table = write_txn.open_table(BLOCK_SCORES_TABLE).unwrap();
                    s_table.insert(batch.timestamp, scores_data.as_str()).unwrap();
                }
                write_txn.commit().unwrap();
            }
            Ok(resp) => {
                // The node answered but refused the block (stale, invalid, etc).
                // The tip won't change on a rejection, so force the template loop
                // to rebuild instead of letting miners re-grind the doomed template.
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                tracing::warn!(
                    "block rejected by network ({}): {}. retaining miner scores; requesting fresh job.",
                    status, body.trim()
                );
                submit_state.force_new_job.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            Err(e) => {
                // The submission never reached the node (connection refused,
                // timeout, dropped mid-flight). Scores are retained (deductions
                // only happen on confirmed acceptance) and a fresh job is forced.
                tracing::error!(
                    "block submission to node failed: {}. retaining miner scores; requesting fresh job.",
                    e
                );
                submit_state.force_new_job.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
    });
}

/// Reconciles pending blocks against the canonical chain to detect orphans and refund shares.
///
/// # Reasoning
/// When the pool submits a block and the node accepts it (HTTP 200 OK), the pool deducts 
/// shares from miners to prevent double-paying if they continue mining. However, due to 
/// standard network latency and Nakamoto Consensus tie-breakers (e.g., midstate comparison), 
/// the local node might reorganize and abandon the pool's block seconds later.
/// 
/// Previously, the pool never checked the chain again. If a block was orphaned, miners 
/// permanently lost their shares for a block that yielded no actual rewards, destroying 
/// trust in the pool. This function introduces a maturity pipeline: it verifies block 
/// hashes at `MATURITY_DEPTH` and refunds all deducted shares if the block was orphaned.
///
/// # Formal Specification
///
/// ```text
/// Pre:
///   - MATURITY_DEPTH = 10
///   - For every pending block b in PENDING_BLOCKS_TABLE where b.height <= current_network_height - MATURITY_DEPTH
///   - The core node is reachable via RPC
///
/// Post:
///   result = Ok(()) ⇒
///     ∀ b ∈ evaluated_blocks:
///       if network_hash(b.height) == b.hash then
///         PENDING_BLOCKS_TABLE' = PENDING_BLOCKS_TABLE \ {b}
///         BLOCKS_TABLE'[b.ts].status = "confirmed"
///       else (Orphaned)
///         PENDING_BLOCKS_TABLE' = PENDING_BLOCKS_TABLE \ {b}
///         BLOCKS_TABLE'[b.ts].status = "orphaned"
///         ∀ (addr, amt) ∈ b.deductions:
///           SHARES_TABLE'[addr] = SHARES_TABLE[addr] + amt
/// ```
///
/// ```zed
///     ReconcilePendingBlocks
///     ----------------------
///     ΔShares
///     ΔPendingBlocks
///     ΔBlocks
///     current_height? : ℕ
///     network : RPC
///
///     let mature = { b ∈ PendingBlocks | b.height ≤ current_height? - 10 }
///
///     pre  true
///     post ∀ b ∈ mature •
///            (network.hash_at(b.height) = b.hash ⇒ 
///               PendingBlocks' = PendingBlocks \ {b} ∧
///               Blocks'[b.ts].status = "confirmed")
///          ∧ (network.hash_at(b.height) ≠ b.hash ⇒
///               PendingBlocks' = PendingBlocks \ {b} ∧
///               Blocks'[b.ts].status = "orphaned" ∧
///               Shares' = Shares ⊕ { d.addr ↦ Shares(d.addr) + d.amount | d ∈ b.deductions })
/// ```
///
/// # Safety / Invariants
/// - **No Double Refunds**: Blocks are removed from `PENDING_BLOCKS_TABLE` in the same
///   atomic database transaction that restores the shares.
/// - **Idempotent network reads**: Network failures skip reconciliation for that tick;
///   the block remains pending until a clean read confirms its status.
async fn reconcile_pending_blocks(state: &Arc<PoolState>, client: &reqwest::Client, current_height: u64) -> Result<(), String> {
    const MATURITY_DEPTH: u64 = 10;
    let maturity_threshold = current_height.saturating_sub(MATURITY_DEPTH);

    // 1. Gather mature pending blocks
    let mut mature_blocks = Vec::new();
    if let Ok(read_txn) = state.db.begin_read() {
        if let Ok(table) = read_txn.open_table(PENDING_BLOCKS_TABLE) {
            let range = 0..=maturity_threshold;
            if let Ok(iter) = table.range(range) {
                for entry in iter {
                    if let Ok((k, v)) = entry {
                        mature_blocks.push((k.value(), v.value().to_string()));
                    }
                }
            }
        }
    }

    if mature_blocks.is_empty() {
        return Ok(());
    }

    let mut confirmed = Vec::new();
    let mut orphaned = Vec::new();

    // 2. Query the node for the canonical block at each mature height
    for (height, json_str) in mature_blocks {
        let pending_data: serde_json::Value = serde_json::from_str(&json_str).unwrap_or_default();
        let expected_hash = pending_data["hash"].as_str().unwrap_or("");
        
        let url = format!("{}/block/{}", state.node_rpc_url, height);
        match client.get(&url).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    if let Ok(batch) = resp.json::<serde_json::Value>().await {
                        // `final_hash` is `[u8; 32]` with a plain serde derive, so it
                        // serialises as a JSON array of numbers, not a hex string:
                        // `as_str()` was always None and every block was judged orphaned
                        // (audit M2). Decode the array and hex-encode to match the stored
                        // hash, which was written as `hex::encode(final_hash)`.
                        let canonical_hash = batch["extension"]["final_hash"]
                            .as_array()
                            .map(|a| a.iter()
                                .filter_map(|v| v.as_u64())
                                .map(|b| format!("{:02x}", b as u8))
                                .collect::<String>())
                            .unwrap_or_default();
                        if canonical_hash.is_empty() {
                            // Unparseable body: keep the block pending and retry later.
                        } else if canonical_hash == expected_hash {
                            confirmed.push((height, pending_data));
                        } else {
                            orphaned.push((height, pending_data));
                        }
                    }
                } else {
                    // Any non-success status is ambiguous (the node answers 400 for
                    // not-found and for storage errors alike), so keep the block pending
                    // and retry on a later tick rather than orphaning and refunding on a
                    // transient error (audit M2).
                }
            }
            Err(e) => {
                tracing::warn!("Failed to query node for block {}: {}. Will retry reconciliation later.", height, e);
                // Network error, skip reconciliation for this block until next tick
            }
        }
    }

    if confirmed.is_empty() && orphaned.is_empty() {
        return Ok(());
    }

    // 3. Atomically apply resolutions
    let write_txn = state.db.begin_write().map_err(|e| e.to_string())?;
    {
        let mut p_table = write_txn.open_table(PENDING_BLOCKS_TABLE).map_err(|e| e.to_string())?;
        let mut b_table = write_txn.open_table(BLOCKS_TABLE).map_err(|e| e.to_string())?;
        let mut s_table = write_txn.open_table(SHARES_TABLE).map_err(|e| e.to_string())?;

        // Process Confirmed
        for (height, data) in confirmed {
            p_table.remove(height).map_err(|e| e.to_string())?;
            
            let block_ts = data["block_ts"].as_u64().unwrap_or(0);
            
            // Isolate the read to drop the AccessGuard before writing
            let mut b_json = None;
            if let Ok(Some(b_val)) = b_table.get(block_ts) {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(b_val.value()) {
                    b_json = Some(parsed);
                }
            }

            if let Some(mut json) = b_json {
                json["status"] = serde_json::json!("confirmed");
                b_table.insert(block_ts, json.to_string().as_str()).map_err(|e| e.to_string())?;
            }
            
            tracing::info!("Block at height {} reached maturity (Confirmed).", height);
        }

        // Process Orphans and Refund Shares
        for (height, data) in orphaned {
            p_table.remove(height).map_err(|e| e.to_string())?;
            
            let block_ts = data["block_ts"].as_u64().unwrap_or(0);
            
            // Isolate the read to drop the AccessGuard before writing
            let mut b_json = None;
            if let Ok(Some(b_val)) = b_table.get(block_ts) {
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(b_val.value()) {
                    b_json = Some(parsed);
                }
            }

            if let Some(mut json) = b_json {
                json["status"] = serde_json::json!("orphaned");
                b_table.insert(block_ts, json.to_string().as_str()).map_err(|e| e.to_string())?;
            }

            // Refund the shares
            if let Some(deductions) = data["deductions"].as_array() {
                for d in deductions {
                    let addr_hex = d[0].as_str().unwrap_or("");
                    let amount = d[1].as_u64().unwrap_or(0);
                    
                    if let Ok(addr_bytes) = hex::decode(addr_hex) {
                        if let Ok(addr_array) = <[u8; 32]>::try_from(addr_bytes.as_slice()) {
                            let current = s_table.get(&addr_array).map_err(|e| e.to_string())?.map(|v| v.value()).unwrap_or(0);
                            s_table.insert(&addr_array, current + amount).map_err(|e| e.to_string())?;
                        }
                    }
                }
            }
            tracing::warn!("🚨 ORPHAN DETECTED at height {}. Shares have been fully refunded to miners.", height);
        }
    }
    write_txn.commit().map_err(|e| e.to_string())?;

    Ok(())
}

// ── Stratum Connection Handler ──────────────────────────────────────────────

/// Handles an active TCP Stratum session with a miner.
///
/// # Security Mechanisms
/// 1. **Replay Protection**: Identical nonces for the same block are rejected instantly.
/// 2. **CPU Offloading**: PoW hashing runs in `spawn_blocking` to protect the reactor.
/// 3. **Orphan Theft Defense**: Miner scores are only wiped if the core node accepts the block.
async fn handle_miner(mut socket: TcpStream, state: Arc<PoolState>) -> anyhow::Result<()> {
    let (read_half, mut write_half) = socket.split();
    // A line at a time, through `Lines`: its `next_line` keeps a half-read line
    // between calls, so it can wait in the select! below beside the job
    // broadcast. `read_line` could not (tokio: "not cancel safe"): a job going
    // out while a submit was half-received threw the first half away, and the
    // share was lost without an answer.
    let mut lines = BufReader::new(read_half).lines();
    let mut job_rx = state.job_notifier.subscribe();
    let mut authorized_address = None;
    // Worker name from mining.authorize params[1] (stratum convention). Scopes this
    // connection's accepted shares to a rig for the per-worker breakdown; defaults
    // when a miner omits it (today's reference miner sends "worker1").
    let mut authorized_worker: String = "default".to_string();
    // Optional midwimble address from mining.authorize params[2]: where this
    // connection's shares earn midwimble when the pool merge-mines.
    let mut authorized_midwimble: Option<String> = None;

    loop {
        tokio::select! {
            res = lines.next_line() => {
                let Some(line) = res? else { break };
                let req: StratumRequest = match serde_json::from_str(&line) {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::debug!("unreadable stratum request ({} bytes): {}", line.len(), e);
                        continue;
                    }
                };

                match req.method.as_str() {
                    "mining.subscribe" => {
                        let res = StratumResponse { id: req.id, result: Some(serde_json::json!(true)), error: None };
                        write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                    }
                    "mining.authorize" => {
                        let address = req.params.get(0).and_then(|v| v.as_str()).unwrap_or("").to_string();
                        // params[1] is the worker name by stratum convention (the reference
                        // miner sends "worker1"); record it for this connection's breakdown.
                        if let Some(w) = req.params.get(1).and_then(|v| v.as_str()) {
                            if !w.is_empty() { authorized_worker = w.to_string(); }
                        }
                        // params[2], optional: where this connection earns
                        // midwimble. A legacy `mw1…` address, or from
                        // activation an `mwpq1…` one, which is then also the
                        // address its score is kept under. params[3], also
                        // optional: the `mwpq1…` to pair with a legacy
                        // params[2], so a miner can be paid before and after
                        // activation without restarting. A bad one refuses the
                        // login, so the miner finds out now rather than never
                        // being paid.
                        let mut midwimble: Option<String> = None;
                        let mut midwimble_pq: Option<String> = None;
                        let mut midwimble_error: Option<String> = None;
                        match req.params.get(2).and_then(|v| v.as_str()).map(str::trim) {
                            None | Some("") => {}
                            Some(a) if a.starts_with("mwpq1") => match parse_midwimble_pq_address(a) {
                                Ok(pq) => {
                                    midwimble = Some(pq.clone());
                                    midwimble_pq = Some(pq);
                                }
                                Err(e) => midwimble_error = Some(format!("Invalid midwimble PQ address: {e}")),
                            },
                            Some(a) => match parse_midwimble_address(a) {
                                Ok(a) => midwimble = Some(a),
                                Err(e) => midwimble_error = Some(format!("Invalid midwimble address: {e}")),
                            },
                        }
                        match req.params.get(3).and_then(|v| v.as_str()).map(str::trim) {
                            None | Some("") => {}
                            Some(a) => match parse_midwimble_pq_address(a) {
                                Ok(pq) => {
                                    // A miner that gave only this one is keyed
                                    // by it, so it earns midwimble score even
                                    // before activation can pay it.
                                    midwimble.get_or_insert_with(|| pq.clone());
                                    midwimble_pq = Some(pq);
                                }
                                Err(e) => midwimble_error = Some(format!("Invalid midwimble PQ address: {e}")),
                            },
                        }
                        if let Some(e) = midwimble_error {
                            let res = StratumResponse { id: req.id, result: Some(serde_json::json!(false)), error: Some(e) };
                            write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                            continue;
                        }
                        // A payout name must resolve now, so the miner finds out
                        // before it mines for nothing; it is resolved again at
                        // every job.
                        if crate::core::names::is_name(&address) {
                            let checked = match payout_key(&address) {
                                Ok((key, Some(name))) => match resolve_payout_name(&reqwest::Client::new(), &state.node_rpc_url, &name).await {
                                    Ok(at) => remember_payout_name(&state.db, &key, &name).map(|_| (name, at)),
                                    Err(e) => Err(e),
                                },
                                Ok(_) => Err("not a name".into()),
                                Err(e) => Err(e),
                            };
                            match checked {
                                Ok((name, at)) => tracing::info!("miner logged in as {name}.mds, paid at {} for now", hex::encode(at)),
                                Err(e) => {
                                    let res = StratumResponse { id: req.id, result: Some(serde_json::json!(false)), error: Some(format!("Payout name refused: {e}")) };
                                    write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                                    continue;
                                }
                            }
                        }
                        // Strip the UI checksum from the miner's address
                        if let Ok((addr_bytes, _)) = payout_key(&address) {
                            authorized_address = Some(addr_bytes);
                            authorized_midwimble = midwimble;
                            // Keep the PQ address against the key its score is
                            // kept under, so a draw from activation can pay it
                            // without the miner being connected then.
                            if let (Some(key), Some(pq)) = (&authorized_midwimble, &midwimble_pq) {
                                if let Err(e) = set_midwimble_pq(&state.db, key, pq) {
                                    tracing::warn!("could not record a miner's PQ address: {e}");
                                }
                            }
                            let res = StratumResponse { id: req.id, result: Some(serde_json::json!(true)), error: None };
                            write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;

                            if let Some(job) = state.current_job.read().await.clone() {
                                let notif = StratumRequest {
                                    id: None,
                                    method: "mining.notify".into(),
                                    params: vec![
                                        serde_json::json!(job.job_id),
                                        serde_json::json!(hex::encode(job.mining_hash)),
                                        miner_view(&job.batch_template),
                                        serde_json::json!(hex::encode(job.share_target)),
                                        // The block's height: it picks the proof of work.
                                        serde_json::json!(job.height),
                                    ]
                                };
                                write_half.write_all(format!("{}\n", serde_json::to_string(&notif)?).as_bytes()).await?;
                            }
                        } else {
                            let res = StratumResponse { id: req.id, result: Some(serde_json::json!(false)), error: Some("Invalid Address".into()) };
                            write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                        }
                    }
                    "mining.submit" => {
                        // params: [worker_name, job_id, nonce]. Missing/!numeric
                        // params previously hit `.unwrap()` and killed the task,
                        // dropping the whole connection on one malformed frame.
                        let job_id = req.params.get(1).and_then(|v| v.as_u64());
                        let nonce = req.params.get(2).and_then(parse_nonce);

                        match (authorized_address, job_id, nonce) {
                            (Some(miner_addr), Some(job_id), Some(nonce)) => {
                                let outcome = process_share(
                                    &state, miner_addr, &authorized_worker,
                                    authorized_midwimble.as_deref(), job_id, nonce,
                                ).await?;

                                let (ok, err) = match outcome {
                                    ShareOutcome::Accepted { .. } => (true, None),
                                    ShareOutcome::Duplicate      => (false, Some("Duplicate share")),
                                    ShareOutcome::LowDifficulty  => (false, Some("Low difficulty")),
                                    ShareOutcome::StaleJob       => (false, Some("Stale job")),
                                    ShareOutcome::Busy           => (false, Some("Verifier busy, retry")),
                                };
                                let res = StratumResponse {
                                    id: req.id,
                                    result: Some(serde_json::json!(ok)),
                                    error: err.map(|e| e.to_string()),
                                };
                                write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                            }
                            (None, _, _) => {
                                let res = StratumResponse { id: req.id, result: Some(serde_json::json!(false)), error: Some("Not authorized".into()) };
                                write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                            }
                            _ => {
                                let res = StratumResponse { id: req.id, result: Some(serde_json::json!(false)), error: Some("Malformed submit params".into()) };
                                write_half.write_all(format!("{}\n", serde_json::to_string(&res)?).as_bytes()).await?;
                            }
                        }
                    }
                    _ => {}
                }
            }
            Ok(job) = job_rx.recv() => {
                let notif = StratumRequest {
                    id: None,
                    method: "mining.notify".into(),
                    params: vec![
                        serde_json::json!(job.job_id),
                        serde_json::json!(hex::encode(job.mining_hash)),
                        miner_view(&job.batch_template),
                        serde_json::json!(hex::encode(job.share_target)),
                        // The block's height: it picks the proof of work.
                        serde_json::json!(job.height),
                    ]
                };
                write_half.write_all(format!("{}\n", serde_json::to_string(&notif)?).as_bytes()).await?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    /// Two real addresses, printed by `midwimble wallet address` for throwaway
    /// wallets, so the checks below are held to midwimble's own encoder.
    const ALICE: &str = "mw1q960ls6efz2kjcfp6t62djd408kjp2ff48ljdmtjumsgpdnk0xez4axmugrxsgp7tr6pdc7jg4fdgmung293gcyqql4pud3c0qat8usvfx0mmkexn3vqntw2rsmcxjpzkgysqv7q7jgnqzzg0qxwf60ncqkqvj9ses";
    const BOB: &str = "mw1q9sgyyn4zutnff5g89cz8pjeqwmc38xk367qqq86apatz4h6xcl3nqxzqf8l9r4etm25sgnvxu89v7zp9tt73t7lztegvjx5mtmt472j78njfuazanww53hmjpxlc607nhw7zzfyj9c868htve3svkn5fltse6kg2z";

    fn bech32m_encode(hrp: &str, data: &[u8]) -> String {
        const CHARSET: &[u8; 32] = b"qpzry9x8gf2tvdw0s3jn54khce6mua7l";
        let (mut values, mut acc, mut bits) = (Vec::new(), 0u32, 0u32);
        for &b in data {
            acc = (acc << 8) | b as u32;
            bits += 8;
            while bits >= 5 {
                bits -= 5;
                values.push(((acc >> bits) & 31) as u8);
            }
            acc &= (1 << bits) - 1;
        }
        if bits > 0 {
            values.push(((acc << (5 - bits)) & 31) as u8);
        }
        let mut checked: Vec<u8> = hrp.bytes().map(|c| c >> 5).collect();
        checked.push(0);
        checked.extend(hrp.bytes().map(|c| c & 31));
        checked.extend_from_slice(&values);
        checked.extend_from_slice(&[0; 6]);
        let pm = bech32_polymod(&checked) ^ 0x2bc8_30a3;
        for i in 0..6 {
            values.push(((pm >> (5 * (5 - i))) & 31) as u8);
        }
        let body: String = values.iter().map(|&v| CHARSET[v as usize] as char).collect();
        format!("{hrp}1{body}")
    }

    /// ALICE's payload, edited by `edit` and encoded again.
    fn alice_with(edit: impl FnOnce(&mut Vec<u8>)) -> String {
        let (_, mut data) = bech32m_decode(ALICE).unwrap();
        edit(&mut data);
        bech32m_encode("mw", &data)
    }

    /// A third valid address: ALICE with her scan and spend keys swapped.
    fn pool_mw() -> String {
        alice_with(|d| {
            let scan: Vec<u8> = d[1..33].to_vec();
            d.copy_within(33..65, 1);
            d[33..65].copy_from_slice(&scan);
        })
    }

    #[test]
    fn midwimble_addresses_are_checked_as_midwimble_decodes_them() {
        // Midwimble's own output round-trips, so decoding matches its format.
        assert_eq!(alice_with(|_| {}), ALICE);
        assert_eq!(parse_midwimble_address(ALICE).unwrap(), ALICE);
        assert_eq!(parse_midwimble_address(BOB).unwrap(), BOB);
        assert_eq!(parse_midwimble_address(&pool_mw()).unwrap(), pool_mw());
        // Canonical lowercase out, whatever case (and spacing) came in.
        assert_eq!(parse_midwimble_address(&format!(" {} ", ALICE.to_uppercase())).unwrap(), ALICE);

        let mut mixed = ALICE.to_string();
        mixed.replace_range(10..11, &ALICE[10..11].to_uppercase());
        assert!(parse_midwimble_address(&mixed).is_err(), "mixed case");
        let typo = format!("{}{}", &ALICE[..40], if &ALICE[40..41] == "q" { "p" } else { "q" }) + &ALICE[41..];
        assert!(parse_midwimble_address(&typo).is_err(), "one changed character fails the checksum");
        assert!(parse_midwimble_address(&ALICE[..ALICE.len() - 1]).is_err(), "truncated");
        let (_, data) = bech32m_decode(ALICE).unwrap();
        assert!(parse_midwimble_address(&bech32m_encode("mx", &data)).is_err(), "another prefix");
        assert!(parse_midwimble_address(&alice_with(|d| d[0] = 2)).is_err(), "another version");
        assert!(parse_midwimble_address(&alice_with(|d| { d.pop(); })).is_err(), "short payload");
        assert!(parse_midwimble_address(&alice_with(|d| d[1..33].fill(0))).is_err(), "identity scan key");
        assert!(parse_midwimble_address(&alice_with(|d| d[33..65].fill(0xff))).is_err(), "spend key off the curve");
        assert!(parse_midwimble_address("").is_err());
        assert!(parse_midwimble_address("deadbeef").is_err(), "a midstate-style address");
    }

    fn total(payouts: &[(String, u64)]) -> u128 {
        payouts.iter().map(|(_, w)| *w as u128).sum()
    }

    #[test]
    fn with_no_midwimble_score_the_pool_is_paid_everything() {
        let payouts = merge_payouts(1.0, &pool_mw(), &[], &[0; 32], &CoBondPay::default());
        assert_eq!(payouts, vec![(pool_mw(), MW_PAYOUT_SCALE as u64)]);
    }

    #[test]
    fn larger_miners_are_paid_exactly_and_the_fee_goes_to_the_pool() {
        let scores = vec![(ALICE.to_string(), 60), (BOB.to_string(), 40)];
        let payouts = merge_payouts(1.0, &pool_mw(), &scores, &[9; 32], &CoBondPay::default());
        assert_eq!(total(&payouts), MW_PAYOUT_SCALE, "every unit is paid to someone");
        let fee = MW_PAYOUT_SCALE / 100;
        let weight = |a: &str| payouts.iter().find(|(x, _)| x == a).map(|(_, w)| *w as u128).unwrap();
        assert_eq!(weight(ALICE), (MW_PAYOUT_SCALE - fee) * 60 / 100);
        assert_eq!(weight(BOB), (MW_PAYOUT_SCALE - fee) * 40 / 100);
        assert!(weight(&pool_mw()) >= fee && weight(&pool_mw()) < fee + 2);
    }

    #[test]
    fn the_pools_own_score_and_fee_share_one_output() {
        // Shares from miners who gave no midwimble address count for the pool.
        let scores = vec![(ALICE.to_string(), 50), (pool_mw(), 50)];
        let payouts = merge_payouts(2.0, &pool_mw(), &scores, &[1; 32], &CoBondPay::default());
        assert_eq!(payouts.len(), 2);
        assert_eq!(total(&payouts), MW_PAYOUT_SCALE);
    }

    #[test]
    fn many_small_miners_fit_one_coinbase_and_are_paid_fairly_on_average() {
        // 40 miners, all under 1/31 of the score: they share 31 outputs.
        let scores: Vec<(String, u64)> = (0..40u64).map(|i| (format!("mw1miner{i:02}"), 1 + i % 5)).collect();
        let sum: u128 = scores.iter().map(|(_, s)| *s as u128).sum();
        let mut earned: HashMap<String, u128> = HashMap::new();
        let draws = 4000u32;
        for i in 0..draws {
            let seed = hash(&i.to_le_bytes());
            let payouts = merge_payouts(0.0, "mw1pool", &scores, &seed, &CoBondPay::default());
            assert!(payouts.len() <= MW_MAX_OUTPUTS);
            assert_eq!(payouts.len(), MW_MAX_OUTPUTS, "31 miners and the pool's rounding");
            assert_eq!(total(&payouts), MW_PAYOUT_SCALE);
            for (a, w) in payouts {
                *earned.entry(a).or_default() += w as u128;
            }
        }
        for (address, score) in &scores {
            let expected = MW_PAYOUT_SCALE * *score as u128 / sum;
            let average = earned.get(address).copied().unwrap_or(0) / draws as u128;
            let off = expected.abs_diff(average) as f64 / expected as f64;
            assert!(off < 0.08, "{address}: average {average}, expected {expected}");
        }
    }

    fn co(reward_percent: f64, fee_cut: f64, bonds: &[(&str, u64)]) -> CoBondPay {
        CoBondPay {
            terms: CoBondTerms { reward_percent, fee_cut },
            bonds: bonds.iter().map(|(a, n)| (a.to_string(), *n)).collect(),
        }
    }

    #[test]
    fn without_co_bond_terms_payouts_are_as_before() {
        let scores = vec![(ALICE.to_string(), 60), (BOB.to_string(), 40)];
        let before = merge_payouts(1.0, &pool_mw(), &scores, &[9; 32], &CoBondPay::default());
        // Terms with no bond signing, or bonds with no terms, change nothing.
        assert_eq!(merge_payouts(1.0, &pool_mw(), &scores, &[9; 32], &co(50.0, 0.5, &[])), before);
        assert_eq!(merge_payouts(1.0, &pool_mw(), &scores, &[9; 32], &co(0.0, 0.0, &[(ALICE, 2)])), before);
    }

    #[test]
    fn each_co_bond_cuts_its_owners_midwimble_fee() {
        let scores = vec![(ALICE.to_string(), 50), (BOB.to_string(), 50)];
        let terms = co(0.0, 0.5, &[(ALICE, 1)]);
        assert_eq!(own_fee_ppm(2.0, &terms, ALICE), 15_000, "2% less half a point");
        assert_eq!(own_fee_ppm(2.0, &terms, BOB), 20_000);
        assert_eq!(own_fee_ppm(2.0, &co(0.0, 0.5, &[(ALICE, 9)]), ALICE), 0, "never below zero");

        let payouts = merge_payouts(2.0, &pool_mw(), &scores, &[3; 32], &terms);
        assert_eq!(total(&payouts), MW_PAYOUT_SCALE, "every unit is paid to someone");
        let weight = |a: &str| payouts.iter().find(|(x, _)| x == a).map(|(_, w)| *w as u128).unwrap();
        let half = MW_PAYOUT_SCALE / 2;
        assert_eq!(weight(ALICE), half * 985 / 1000);
        assert_eq!(weight(BOB), half * 98 / 100);
        let fees = MW_PAYOUT_SCALE - weight(ALICE) - weight(BOB);
        assert_eq!(weight(&pool_mw()), fees);
    }

    #[test]
    fn co_bonds_share_the_pools_fee_evenly_per_bond() {
        let scores = vec![(ALICE.to_string(), 100)];
        // Half the fee goes to co-bonders: Bob has two bonds, Carol one.
        let carol = "mw1carol";
        let terms = co(50.0, 0.0, &[(BOB, 2), (carol, 1)]);
        let (weights, kept) = payout_weights(3.0, &scores, &terms);
        let w = |a: &str| weights.iter().find(|(x, _)| x == a).map(|(_, w)| *w as u128).unwrap_or(0);
        let fees = MW_PAYOUT_SCALE - w(ALICE);
        assert_eq!(w(ALICE), MW_PAYOUT_SCALE * 97 / 100);
        let per_bond = fees / 2 / 3;
        assert_eq!(w(BOB), 2 * per_bond);
        assert_eq!(w(carol), per_bond);
        assert_eq!(kept, MW_PAYOUT_SCALE - w(ALICE) - w(BOB) - w(carol), "the pool keeps the rest");
        assert!(kept >= fees / 2);

        // With no score yet the fee is the whole block, and co-bonders share in it.
        let (weights, kept) = payout_weights(3.0, &[], &terms);
        let all: u128 = weights.iter().map(|(_, w)| *w as u128).sum();
        assert_eq!(all + kept, MW_PAYOUT_SCALE);
        assert!(all > 0 && all <= MW_PAYOUT_SCALE / 2);
    }

    #[test]
    fn a_co_bonder_who_also_mines_is_paid_in_one_output() {
        let scores = vec![(ALICE.to_string(), 70), (BOB.to_string(), 30)];
        let payouts = merge_payouts(1.0, &pool_mw(), &scores, &[5; 32], &co(100.0, 1.0, &[(BOB, 1)]));
        assert_eq!(payouts.iter().filter(|(a, _)| a == BOB).count(), 1);
        assert_eq!(total(&payouts), MW_PAYOUT_SCALE);
        // Bob's fee is cut to nothing, and all of Alice's fee goes to his bond.
        let weight = |a: &str| payouts.iter().find(|(x, _)| x == a).map_or(0, |(_, w)| *w as u128);
        assert_eq!(weight(ALICE), MW_PAYOUT_SCALE * 70 / 100 * 99 / 100);
        assert!(weight(&pool_mw()) <= 1, "the pool keeps no more than rounding");
        assert!(weight(BOB) > MW_PAYOUT_SCALE * 30 / 100);
        assert_eq!(weight(ALICE) + weight(BOB) + weight(&pool_mw()), MW_PAYOUT_SCALE);
    }

    fn test_db() -> (tempfile::TempDir, Arc<Database>) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path().join("pool.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        {
            txn.open_table(SHARES_TABLE).unwrap();
            txn.open_table(MW_SHARES_TABLE).unwrap();
        }
        txn.commit().unwrap();
        (dir, Arc::new(db))
    }

    fn sorted(mut v: Vec<(String, u64)>) -> Vec<(String, u64)> {
        v.sort();
        v
    }

    #[test]
    fn a_found_block_takes_its_scores_and_a_refused_one_puts_them_back() {
        let (_dir, db) = test_db();
        settle_midwimble_scores(&db, &[(ALICE.into(), 5), (BOB.into(), 2)], true).unwrap();
        let paid = vec![(ALICE.to_string(), 3), (BOB.to_string(), 2)];
        settle_midwimble_scores(&db, &paid, false).unwrap();
        assert_eq!(midwimble_scores(&db), vec![(ALICE.to_string(), 2)], "BOB's row is gone, not zero");
        settle_midwimble_scores(&db, &paid, true).unwrap();
        assert_eq!(sorted(midwimble_scores(&db)), sorted(vec![(ALICE.into(), 5), (BOB.into(), 2)]));
    }

    /// What a stand-in midwimble node has been asked, and how it answers.
    #[derive(Default)]
    struct Mock {
        jobs: Vec<Vec<(String, u64)>>,
        found: Vec<serde_json::Value>,
        refuse_miners: bool,
        refuse_blocks: bool,
        /// What the explorer says of each height (`/explorer/block/{h}`);
        /// a height it has no block at is not found.
        explorer: HashMap<u64, serde_json::Value>,
        /// The height `/state` reports; `None` serves no `/state`.
        tip: Option<u64>,
        /// The `payout_pq` of each `/merge/job` body, in order (`None` for the
        /// legacy payout list).
        pq: Vec<Option<String>>,
    }
    type Shared = Arc<std::sync::Mutex<Mock>>;

    /// A stand-in midwimble node serving `/merge/job` and `/merge/found`.
    async fn stand_in_midwimble(pool: String, mock: Shared) -> String {
        use axum::http::StatusCode;
        async fn job(
            State((pool, mock)): State<(String, Shared)>,
            Json(body): Json<serde_json::Value>,
        ) -> (StatusCode, Json<serde_json::Value>) {
            let payouts: Vec<(String, u64)> = body["payouts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p["address"].as_str().unwrap().to_string(), p["weight"].as_u64().unwrap()))
                .collect();
            let mut m = mock.lock().unwrap();
            let refuse = m.refuse_miners && payouts.iter().any(|(a, _)| *a != pool);
            m.jobs.push(payouts);
            m.pq.push(body["payout_pq"].as_str().map(str::to_string));
            if refuse {
                return (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": "invalid scan key" })));
            }
            (StatusCode::OK, Json(serde_json::json!({
                "commitment": "11".repeat(32), "target": "ff".repeat(32),
                "mining_hash": "22".repeat(32), "height": 7, "reward": 23_932_616u64,
            })))
        }
        async fn found(
            State((_, mock)): State<(String, Shared)>,
            Json(body): Json<serde_json::Value>,
        ) -> (StatusCode, Json<serde_json::Value>) {
            let mut m = mock.lock().unwrap();
            m.found.push(body);
            if m.refuse_blocks {
                return (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": "stale tip" })));
            }
            (StatusCode::OK, Json(serde_json::json!({ "accepted": true, "height": 7, "merged_mined": true })))
        }
        async fn explorer_block(
            State((_, mock)): State<(String, Shared)>,
            axum::extract::Path(height): axum::extract::Path<u64>,
        ) -> (StatusCode, Json<serde_json::Value>) {
            match mock.lock().unwrap().explorer.get(&height) {
                Some(block) => (StatusCode::OK, Json(block.clone())),
                None => (
                    StatusCode::NOT_FOUND,
                    Json(serde_json::json!({ "error": "block not found" })),
                ),
            }
        }
        async fn chain_state(
            State((_, mock)): State<(String, Shared)>,
        ) -> (StatusCode, Json<serde_json::Value>) {
            match mock.lock().unwrap().tip {
                Some(height) => (
                    StatusCode::OK,
                    Json(serde_json::json!({ "height": height })),
                ),
                None => (StatusCode::NOT_FOUND, Json(serde_json::json!({}))),
            }
        }
        let app = Router::new()
            .route("/merge/job", post(job))
            .route("/merge/found", post(found))
            .route("/explorer/block/:height", get(explorer_block))
            .route("/state", get(chain_state))
            .with_state((pool, mock));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_job_pays_the_miners_or_falls_back_to_the_pool() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let mock: Shared = Default::default();
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let client = reqwest::Client::new();
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();

        let chain = crate::core::types::PowAlgo::Blake3Chain;
        let (commitment, plan) = plan_merge(&db, &client, &rpc, &pool, None, 1.0, &[0; 32], chain, &CoBondPay::default()).await.unwrap();
        assert_eq!(commitment, "11".repeat(32));
        assert_eq!(sorted(plan.paid.to_vec()), sorted(vec![(ALICE.into(), 3), (BOB.into(), 1)]));
        let asked: Vec<String> = mock.lock().unwrap().jobs[0].iter().map(|(a, _)| a.clone()).collect();
        assert!(asked.contains(&ALICE.to_string()) && asked.contains(&BOB.to_string()) && asked.contains(&pool));
        // The job remembers what its block pays, for the dashboard.
        assert_eq!(plan.payouts.to_vec(), mock.lock().unwrap().jobs[0]);
        assert_eq!((plan.height, plan.note.clone()), (Some(7), None));
        assert_eq!(plan.reward, Some(23_932_616), "what the block mints, for wallets' estimates");

        // The node refuses the miners' payouts: the job pays the pool alone,
        // as before per-miner payouts, and takes nobody's score.
        mock.lock().unwrap().refuse_miners = true;
        let (_, plan) = plan_merge(&db, &client, &rpc, &pool, None, 1.0, &[0; 32], chain, &CoBondPay::default()).await.unwrap();
        assert!(plan.paid.is_empty());
        assert_eq!(mock.lock().unwrap().jobs.last().unwrap(), &vec![(pool.clone(), 1)]);
        assert_eq!(plan.payouts.to_vec(), vec![(pool.clone(), 1)]);
        assert!(plan.note.as_deref().is_some_and(|n| n.contains("invalid scan key")), "{:?}", plan.note);

        // No node at all: no merge-mining this job, and nothing breaks.
        let refused = plan_merge(&db, &client, "http://127.0.0.1:9", &pool, None, 1.0, &[0; 32], chain, &CoBondPay::default()).await;
        assert!(refused.as_ref().is_err_and(|e| e.contains("unreachable")), "{:?}", refused.map(|r| r.0));

        // A midwimble node that predates Midstate Walk wants the BLAKE3 chain:
        // a Walk job cannot carry its block, so the pool mines midstate alone.
        mock.lock().unwrap().refuse_miners = false;
        let walk = crate::core::types::PowAlgo::Walk;
        let mismatched = plan_merge(&db, &client, &rpc, &pool, None, 1.0, &[0; 32], walk, &CoBondPay::default()).await;
        assert!(mismatched.as_ref().is_err_and(|e| e.contains("same one")), "{:?}", mismatched.map(|r| r.0));
    }

    /// A syntactically valid `mwpq1…` address: version 1, filler keys, and the
    /// checksum midwimble computes over them.
    fn pq_address(fill: u8) -> String {
        let mut body = vec![1u8];
        body.extend(std::iter::repeat(fill).take(1_184 + 1_952));
        let checksum = pq_address_checksum(&body);
        body.extend_from_slice(&checksum);
        format!("mwpq1{}", hex::encode(body))
    }

    #[test]
    fn midwimble_pq_addresses_are_checked_like_the_node_checks_them() {
        let good = pq_address(7);
        assert_eq!(good.len(), MW_PQ_ADDRESS_LEN);
        assert_eq!(parse_midwimble_pq_address(&format!(" {good}\n")), Ok(good.clone()));

        // One mistyped character is caught by the checksum, not decoded into
        // somebody else's key.
        let mut bad = good.clone().into_bytes();
        let last = bad.len() - 1;
        bad[last] = if bad[last] == b'0' { b'1' } else { b'0' };
        let bad = String::from_utf8(bad).unwrap();
        assert!(parse_midwimble_pq_address(&bad).unwrap_err().contains("checksum"), "{bad}");

        // Truncation, a legacy address, and a wrong prefix are all refused.
        assert!(parse_midwimble_pq_address(&good[..good.len() - 2]).unwrap_err().contains("characters"));
        assert!(parse_midwimble_pq_address("mwpq1ab").unwrap_err().contains("characters"));
        assert!(parse_midwimble_pq_address(ALICE).unwrap_err().contains("starts with mwpq1"));
        assert!(parse_midwimble_pq_address(&good.to_uppercase()).is_err());
    }

    /// `--midwimble-fee 0` must still build a PQ block when no miner has a PQ
    /// address, and must still pay the miner 100% when one does.
    ///
    /// The pool's own entry was pushed only when its fee weight was above zero,
    /// so a zero-fee pool was invisible to the draw: with no miner holding an
    /// `mwpq1…` address `owners` was empty, `pq_draw` returned `None`, and the
    /// pool mined midstate alone although `--midwimble-pq-address` was set.
    #[test]
    fn a_zero_fee_pool_is_eligible_only_when_no_miner_is() {
        let pool = pq_address(3);
        let alice = ALICE.to_string();
        let alice_pq = pq_address(1);
        let scores = vec![(alice.clone(), 3u64)];
        let pq = vec![(alice.clone(), alice_pq.clone())];
        let seed = [7u8; 32];

        // Fee 0, no miner with a PQ address: the pool is the whole draw, at
        // weight 1, and the block is buildable.
        let solo = pq_draw(0.0, Some(&pool), &scores, &[], &seed).expect("a payee exists");
        assert_eq!(solo.address, pool);
        assert_eq!(solo.key, None);
        assert_eq!((solo.weight, solo.eligible), (1, 1));

        // Fee 0, a miner with one: the miner takes every draw and the pool's
        // entry is not in it, so the fee really is 0%.
        for i in 0..50u32 {
            let mut s = [0u8; 32];
            s[12..16].copy_from_slice(&i.to_be_bytes());
            let d = pq_draw(0.0, Some(&pool), &scores, &pq, &s).expect("a draw");
            assert_eq!(d.address, alice_pq, "seed {i}");
            assert_eq!(d.key.as_deref(), Some(alice.as_str()));
            assert_eq!(d.eligible, 1, "the pool is not in the draw");
        }

        // A fee above zero keeps the old shape: the pool joins the draw with
        // its fee weight.
        let paid = pq_draw(5.0, Some(&pool), &scores, &[], &seed).expect("a draw");
        assert_eq!(paid.address, pool);
        assert_eq!(paid.weight, (MW_PAYOUT_SCALE * 50_000 / 1_000_000) as u64);
        assert_eq!(paid.eligible, 1);

        // No pool address and no miner: still nothing to pay.
        assert_eq!(pq_draw(0.0, None, &scores, &[], &seed), None);
    }

    #[test]
    fn the_pq_draw_picks_one_owner_by_weight_and_seed() {
        let (alice, bob) = (ALICE.to_string(), BOB.to_string());
        let (alice_pq, bob_pq) = (pq_address(1), pq_address(2));
        let scores = vec![(alice.clone(), 3u64), (bob.clone(), 1u64)];
        let pq = vec![(alice.clone(), alice_pq.clone()), (bob.clone(), bob_pq.clone())];

        // Deterministic: the same seed and weights pick the same owner.
        let seed = [7u8; 32];
        let first = pq_draw(1.0, None, &scores, &pq, &seed).unwrap();
        assert_eq!(first, pq_draw(1.0, None, &scores, &pq, &seed).unwrap());
        assert!(first.address == alice_pq || first.address == bob_pq);

        // Weighted: Alice's three points to Bob's one win about three draws in
        // four.
        let mut alice_wins = 0;
        for i in 0..400u32 {
            let mut seed = [0u8; 32];
            // In the low bits of the 16 the draw reads, so successive seeds
            // move the pick through the whole range of weights.
            seed[12..16].copy_from_slice(&i.to_be_bytes());
            if pq_draw(0.0, None, &scores, &pq, &seed).unwrap().address == alice_pq {
                alice_wins += 1;
            }
        }
        assert!((250..=350).contains(&alice_wins), "{alice_wins} of 400");

        // One eligible owner takes every draw, and its score is what it spends.
        let solo = pq_draw(0.0, None, &scores[..1], &pq, &[9u8; 32]).unwrap();
        assert_eq!(solo.address, alice_pq);
        assert_eq!(solo.key.as_deref(), Some(alice.as_str()));
        assert_eq!((solo.weight, solo.eligible), (3, 1));

        // Nobody gave a PQ address: there is no block to ask for.
        assert_eq!(pq_draw(0.0, None, &scores, &[], &seed), None);
        // The pool alone, keeping a fee, is a draw of one that spends no score.
        let pool_only = pq_draw(1.0, Some(&bob_pq), &[], &[], &seed).unwrap();
        assert_eq!((pool_only.key, pool_only.address.as_str()), (None, bob_pq.as_str()));
        assert_eq!(pool_only.eligible, 1);
    }

    #[tokio::test]
    async fn a_job_from_activation_pays_one_drawn_pq_winner() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let (pool_pq, alice_pq) = (pq_address(9), pq_address(1));
        let mock: Shared = Default::default();
        // The next midwimble block is the first with a PQ reward.
        mock.lock().unwrap().tip = Some(MW_PQ_FROM - 1);
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let client = reqwest::Client::new();
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();
        set_midwimble_pq(&db, ALICE, &alice_pq).unwrap();

        let chain = crate::core::types::PowAlgo::Blake3Chain;
        // No fee, so the draw is Alice's: the only owner with a PQ address.
        let (commitment, plan) = plan_merge(
            &db, &client, &rpc, &pool, Some(&pool_pq), 0.0, &[3u8; 32], chain, &CoBondPay::default(),
        )
        .await
        .unwrap();
        assert_eq!(commitment, "11".repeat(32));
        {
            let m = mock.lock().unwrap();
            assert!(
                m.jobs.last().unwrap().is_empty(),
                "a job from activation asks for no payout list: {:?}",
                m.jobs.last()
            );
            assert_eq!(m.pq.last().unwrap().as_deref(), Some(alice_pq.as_str()));
        }
        // The block pays Alice alone and spends her score; Bob's stays.
        assert_eq!(plan.payouts.to_vec(), vec![(alice_pq.clone(), 3)]);
        assert_eq!(plan.paid.to_vec(), vec![(ALICE.to_string(), 3)]);
        assert_eq!(plan.note, None);
        assert_eq!(plan.height, Some(7));

        // No miner gave a PQ address: the pool's own is the only eligible one,
        // it spends no score, and the job says why.
        let (_dir2, db2) = test_db();
        let (_, plan) = plan_merge(
            &db2, &client, &rpc, &pool, Some(&pool_pq), 1.0, &[3u8; 32], chain, &CoBondPay::default(),
        )
        .await
        .unwrap();
        assert_eq!(plan.payouts.len(), 1);
        assert_eq!(plan.payouts[0].0, pool_pq);
        assert!(plan.paid.is_empty(), "the pool's fee is not score");
        assert!(plan.note.as_deref().is_some_and(|n| n.contains("pays the pool")));

        // Neither the pool nor a miner: there is no block this job can ask for.
        let (_dir3, db3) = test_db();
        let none = plan_merge(
            &db3, &client, &rpc, &pool, None, 0.0, &[3u8; 32], chain, &CoBondPay::default(),
        )
        .await;
        let why = none.as_ref().err().cloned();
        assert!(why.as_deref().is_some_and(|e| e.contains("pays one PQ address")), "{why:?}");

        // Below activation the shape is unchanged: a payout list, no payout_pq.
        mock.lock().unwrap().tip = Some(7);
        let (_, plan) = plan_merge(
            &db, &client, &rpc, &pool, Some(&pool_pq), 1.0, &[3u8; 32], chain, &CoBondPay::default(),
        )
        .await
        .unwrap();
        let m = mock.lock().unwrap();
        assert!(!m.jobs.last().unwrap().is_empty(), "a legacy job pays a list");
        assert_eq!(m.pq.last().unwrap(), &None);
        assert!(plan.payouts.iter().any(|(a, _)| a == ALICE), "{:?}", plan.payouts);
    }

    #[test]
    fn merge_jobs_say_which_proof_of_work_they_need() {
        use crate::core::types::PowAlgo;
        assert_eq!(parse_merge_pow(&serde_json::json!({})), Ok(PowAlgo::Blake3Chain));
        assert_eq!(parse_merge_pow(&serde_json::json!({ "pow": "blake3-chain" })), Ok(PowAlgo::Blake3Chain));
        assert_eq!(parse_merge_pow(&serde_json::json!({ "pow": "walk" })), Ok(PowAlgo::Walk));
        assert!(parse_merge_pow(&serde_json::json!({ "pow": "sha256d" })).is_err());
    }

    fn test_state(db: Arc<Database>, rpc: String, pool: String) -> Arc<PoolState> {
        test_state_with(db, Some(rpc), Some(pool))
    }

    fn test_state_with(db: Arc<Database>, rpc: Option<String>, pool: Option<String>) -> Arc<PoolState> {
        let (job_notifier, _) = broadcast::channel(4);
        Arc::new(PoolState {
            db,
            current_job: RwLock::new(None),
            job_notifier,
            pool_address: hex::encode([7u8; 32]),
            midwimble_pq_address: None,
            share_target: [0xff; 32],
            current_tree: RwLock::new(ShareMerkleTree::build(vec![])),
            recent_trees: RwLock::new(VecDeque::new()),
            valid_shares: RwLock::new(HashSet::new()),
            node_rpc_url: "http://127.0.0.1:9".into(),
            midwimble_rpc: rpc,
            midwimble_address: pool,
            merge_status: RwLock::new(MergeStatus::default()),
            pool_fee_percent: 1.0,
            midwimble_fee_percent: 1.0,
            co_bond_terms: CoBondTerms::default(),
            co_bonds: RwLock::new(CoBondCache::default()),
            co_bond_gate: tokio::sync::Mutex::new(()),
            current_block_reward: AtomicU64::new(0),
            current_height: AtomicU64::new(0),
            share_stats: RwLock::new(HashMap::new()),
            worker_stats: RwLock::new(HashMap::new()),
            force_new_job: AtomicBool::new(false),
            verify_permits: Arc::new(Semaphore::new(2)),
            http_throttle: RwLock::new(HashMap::new()),
            backing: RwLock::new((None, serde_json::Value::Null)),
        })
    }

    /// Serves a job whose every share is a midwimble block and none a
    /// midstate one, paying `paid`.
    async fn serve_winning_job(state: &Arc<PoolState>, job_id: u64, paid: Vec<(String, u64)>) -> MergeCommit {
        let merge = MergeCommit {
            mining_hash: "22".repeat(32),
            target: [0xff; 32],
            commit_index: 1,
            payouts: Arc::new(paid.clone()),
            paid: Arc::new(paid),
            claimed: Arc::new(AtomicBool::new(false)),
            height: Some(7),
            orphans: 0,
            reward: Some(23_932_616),
            note: None,
        };
        *state.current_job.write().await = Some(Job {
            job_id,
            mining_hash: [3; 32],
            share_target: [0xff; 32],
            network_target: [0; 32],
            batch_template: serde_json::json!({ "stand_in": true }),
            height: 8,
            committed_scores: Arc::new(Vec::new()),
            paid_names: Arc::new(HashMap::new()),
            midwimble: Some(merge.clone()),
        });
        merge
    }

    async fn settled(mock: &Shared, submissions: usize) {
        for _ in 0..200 {
            if mock.lock().unwrap().found.len() >= submissions {
                tokio::time::sleep(Duration::from_millis(100)).await;
                return;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("the midwimble block was never submitted");
    }

    #[tokio::test]
    async fn a_share_that_wins_midwimble_pays_by_score_once() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let mock: Shared = Default::default();
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let state = test_state(db.clone(), rpc, pool.clone());
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();
        let merge = serve_winning_job(&state, 1, midwimble_scores(&db)).await;

        // ALICE's share wins: it earns its point, then the block takes the
        // scores it pays. BOB's row empties and goes.
        let outcome = process_share(&state, [1; 32], "rig", Some(ALICE), 1, 11).await.unwrap();
        assert!(matches!(outcome, ShareOutcome::Accepted { is_block: false }));
        assert_eq!(midwimble_scores(&db), vec![(ALICE.to_string(), 1)]);
        settled(&mock, 1).await;
        assert!(state.force_new_job.load(Ordering::SeqCst), "a spent commitment asks for a new job");
        assert_eq!(mock.lock().unwrap().found[0]["mining_hash"], "22".repeat(32));
        assert_eq!(mock.lock().unwrap().found[0]["commit_index"], 1);

        // Another winning share on the same job is credited but not submitted:
        // it would be a rival block taking the same scores again.
        let outcome = process_share(&state, [2; 32], "rig", None, 1, 12).await.unwrap();
        assert!(matches!(outcome, ShareOutcome::Accepted { .. }));
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(mock.lock().unwrap().found.len(), 1);
        assert!(merge.claimed.load(Ordering::SeqCst));
        assert_eq!(
            sorted(midwimble_scores(&db)),
            sorted(vec![(ALICE.into(), 1), (pool.clone(), 1)]),
            "a share with no midwimble address counts for the pool"
        );
    }

    /// The midwimble blocks this pool found, oldest first.
    fn mw_blocks(db: &Database) -> Vec<serde_json::Value> {
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(MW_BLOCKS_TABLE).unwrap();
        let rows = table.iter().unwrap();
        rows.flatten()
            .map(|(_, v)| serde_json::from_str(v.value()).unwrap())
            .collect()
    }

    /// What midwimble's explorer says of a block at height 7: merge-mined
    /// with the proof of work of `midstate_block`, under `full_weight` blocks
    /// that counted in full.
    fn explorer_says(midstate_block: &str, full_weight: u64) -> serde_json::Value {
        serde_json::json!({
            "height": 7,
            "hash": "33".repeat(32),
            "confirmations": full_weight + 1,
            "full_weight_confirmations": full_weight,
            "finalized": false,
            "merged": { "midstate_block": midstate_block },
        })
    }

    /// Midwimble replaces runs of over-cap blocks on sight (its
    /// `core/orphan.rs`), so a block it took from the pool can vanish later.
    /// The pool watches each block it found until it settles. Nothing
    /// changes while the node cannot say (down, or not back up to the
    /// block's height), the block is still there unsettled, or another block
    /// holds its height unsettled. Once that other block has settled, the
    /// scores the pool's block took go back, once. A block buried under
    /// enough full-weight blocks keeps them and is no longer watched.
    #[tokio::test]
    async fn a_midwimble_block_that_is_replaced_gives_its_scores_back() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let mock: Shared = Default::default();
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let state = test_state(db.clone(), rpc, pool.clone());
        let client = reqwest::Client::new();
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();
        serve_winning_job(&state, 1, midwimble_scores(&db)).await;

        // ALICE's share wins block 7, which takes the scores it pays.
        process_share(&state, [1; 32], "rig", Some(ALICE), 1, 11)
            .await
            .unwrap();
        settled(&mock, 1).await;
        let ours = mock.lock().unwrap().found[0]["final_hash"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(midwimble_scores(&db), vec![(ALICE.to_string(), 1)]);
        assert_eq!(mw_blocks(&db)[0]["status"], "pending");
        assert_eq!(mw_blocks(&db)[0]["midstate_block"], ours.as_str());

        // The node has no block 7 to show; then it shows ours, unsettled.
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        mock.lock()
            .unwrap()
            .explorer
            .insert(7, explorer_says(&ours, 3));
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(mw_blocks(&db)[0]["status"], "pending");
        assert_eq!(midwimble_scores(&db), vec![(ALICE.to_string(), 1)]);

        // Another block holds height 7, but that fork is not decided yet:
        // ours could still win it, so nothing comes back.
        let other = "44".repeat(32);
        mock.lock()
            .unwrap()
            .explorer
            .insert(7, explorer_says(&other, 1));
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(mw_blocks(&db)[0]["status"], "pending");
        assert_eq!(midwimble_scores(&db), vec![(ALICE.to_string(), 1)]);

        // That block has settled: ours was replaced. Its scores come back,
        // and only once.
        mock.lock()
            .unwrap()
            .explorer
            .insert(7, explorer_says(&other, MW_SETTLED_FULL_WEIGHT));
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(mw_blocks(&db)[0]["status"], "orphaned");
        assert_eq!(
            sorted(midwimble_scores(&db)),
            sorted(vec![(ALICE.into(), 4), (BOB.into(), 1)])
        );

        // The next block the pool finds settles: it keeps what it took.
        serve_winning_job(&state, 2, midwimble_scores(&db)).await;
        process_share(&state, [1; 32], "rig", Some(ALICE), 2, 12)
            .await
            .unwrap();
        settled(&mock, 2).await;
        let ours = mock.lock().unwrap().found[1]["final_hash"]
            .as_str()
            .unwrap()
            .to_string();
        let taken = midwimble_scores(&db);
        assert_eq!(taken, vec![(ALICE.to_string(), 1)]);
        mock.lock()
            .unwrap()
            .explorer
            .insert(7, explorer_says(&ours, MW_SETTLED_FULL_WEIGHT));
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(mw_blocks(&db)[1]["status"], "confirmed");
        assert_eq!(midwimble_scores(&db), taken);
        mock.lock()
            .unwrap()
            .explorer
            .insert(7, explorer_says(&"55".repeat(32), 0));
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(
            midwimble_scores(&db),
            taken,
            "a settled block is no longer watched"
        );

        // A node that never describes the block (an endpoint with no
        // explorer) leaves it pending until the chain is past any node's
        // orphaning depth above it; then it is let go, refunding nothing.
        serve_winning_job(&state, 3, midwimble_scores(&db)).await;
        process_share(&state, [1; 32], "rig", Some(ALICE), 3, 13)
            .await
            .unwrap();
        settled(&mock, 3).await;
        let taken = midwimble_scores(&db);
        // (The node's height counts blocks: at 108, 101 blocks bury block 7.)
        mock.lock().unwrap().explorer.remove(&7);
        mock.lock().unwrap().tip = Some(7 + MW_SETTLED_DEPTH);
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(mw_blocks(&db)[2]["status"], "pending");
        mock.lock().unwrap().tip = Some(8 + MW_SETTLED_DEPTH);
        reconcile_midwimble_blocks(&state, &client).await.unwrap();
        assert_eq!(mw_blocks(&db)[2]["status"], "unverified");
        assert_eq!(midwimble_scores(&db), taken);

        let stats = midwimble_stats(&state).await;
        assert_eq!(
            (
                stats["blocks_found"].clone(),
                stats["blocks_orphaned"].clone()
            ),
            (3.into(), 1.into())
        );
    }

    #[test]
    fn a_block_settles_under_full_weight_blocks_or_past_the_orphaning_depth() {
        let block = |full: Option<u64>, confirmations: u64, finalized: bool| {
            serde_json::json!({
                "full_weight_confirmations": full,
                "confirmations": confirmations,
                "finalized": finalized,
            })
        };
        assert!(!midwimble_block_settled(&block(Some(9), 50, false)));
        assert!(midwimble_block_settled(&block(Some(10), 10, false)));
        // Over-cap blocks above it, however many, settle nothing...
        assert!(!midwimble_block_settled(&block(Some(0), 100, false)));
        // ...until it is past any node's orphaning depth.
        assert!(midwimble_block_settled(&block(Some(0), 101, false)));
        // A node that does not count full-weight confirmations.
        assert!(!midwimble_block_settled(
            &serde_json::json!({ "confirmations": 30 })
        ));
        assert!(midwimble_block_settled(&block(None, 2, true)));
    }

    #[test]
    fn a_pending_block_is_judged_by_what_holds_its_height() {
        let (ours, other) = ("aa".repeat(32), "bb".repeat(32));
        let fate = |shown: Option<serde_json::Value>, node_height: u64| {
            midwimble_block_fate(&ours, 7, shown.as_ref(), Some(node_height))
        };
        let full = MW_SETTLED_FULL_WEIGHT;
        // Ours, unsettled and then settled.
        assert_eq!(fate(Some(explorer_says(&ours, 3)), 10), None);
        assert_eq!(
            fate(Some(explorer_says(&ours, full)), 20),
            Some("confirmed")
        );
        // Another block replaced ours only once it has settled in turn,
        // merge-mined or not.
        assert_eq!(fate(Some(explorer_says(&other, 3)), 10), None);
        assert_eq!(
            fate(Some(explorer_says(&other, full)), 20),
            Some("orphaned")
        );
        let native = serde_json::json!({
            "hash": "33".repeat(32),
            "merged": null,
            "full_weight_confirmations": full,
        });
        assert_eq!(fate(Some(native), 20), Some("orphaned"));

        // A node that counts no full-weight confirmations: past the
        // orphaning depth, whatever holds the height keeps it.
        let bare = |midstate_block: &str| {
            serde_json::json!({
                "hash": "33".repeat(32),
                "merged": { "midstate_block": midstate_block },
            })
        };
        // The node's height counts blocks: at 108, 101 blocks bury block 7.
        let deep = 8 + MW_SETTLED_DEPTH;
        assert_eq!(fate(Some(bare(&ours)), deep - 1), None);
        assert_eq!(fate(Some(bare(&ours)), deep), Some("confirmed"));
        assert_eq!(fate(Some(bare(&other)), deep - 1), None);
        assert_eq!(fate(Some(bare(&other)), deep), Some("orphaned"));

        // Nothing tells ours from another: no block to show, or an explorer
        // that does not say which blocks are merge-mined. It is let go past
        // that depth, refunding nothing, never taken for replaced.
        let unknown =
            serde_json::json!({ "hash": "33".repeat(32), "full_weight_confirmations": full });
        assert_eq!(fate(Some(unknown.clone()), deep - 1), None);
        assert_eq!(fate(Some(unknown), deep), Some("unverified"));
        assert_eq!(fate(None, deep - 1), None);
        assert_eq!(fate(None, deep), Some("unverified"));
        // Nor is it with the node's height unknown.
        assert_eq!(midwimble_block_fate(&ours, 7, None, None), None);
    }

    #[tokio::test]
    async fn a_refused_midwimble_block_gives_the_scores_back() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let mock: Shared = Default::default();
        mock.lock().unwrap().refuse_blocks = true;
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let state = test_state(db.clone(), rpc, pool.clone());
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();
        let merge = serve_winning_job(&state, 1, midwimble_scores(&db)).await;

        process_share(&state, [1; 32], "rig", Some(BOB), 1, 21).await.unwrap();
        settled(&mock, 1).await;
        assert_eq!(sorted(midwimble_scores(&db)), sorted(vec![(ALICE.into(), 3), (BOB.into(), 2)]));
        assert!(!merge.claimed.load(Ordering::SeqCst), "the job may still win with another share");
        assert!(!state.force_new_job.load(Ordering::SeqCst));
    }

    // ── The dashboard's midwimble section ───────────────────────────────

    #[tokio::test]
    async fn the_dashboard_lists_found_midwimble_blocks_and_the_score_table() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let mock: Shared = Default::default();
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let state = test_state(db.clone(), rpc, pool.clone());
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();

        let before = midwimble_stats(&state).await;
        assert_eq!(before["pool_address"], pool.as_str());
        assert_eq!(before["active"], false, "no job built yet");
        assert_eq!(before["blocks_found"], 0);
        assert_eq!(before["total_score"], 4);
        assert_eq!(before["scores"][0]["address"], ALICE, "highest score first");
        assert!(
            before["reward"].is_null() && before["target"].is_null(),
            "no job, no block to describe"
        );

        serve_winning_job(&state, 1, midwimble_scores(&db)).await;
        // What the job's block mints, and its target: the page estimates
        // payouts and how often the pool finds a block from them.
        let serving = midwimble_stats(&state).await;
        assert_eq!(serving["reward"], 23_932_616);
        assert_eq!(serving["target"], "ff".repeat(32));
        assert_eq!(serving["fee_percent"], state.midwimble_fee_percent);
        process_share(&state, [1; 32], "rig", Some(ALICE), 1, 11).await.unwrap();
        settled(&mock, 1).await;

        let after = midwimble_stats(&state).await;
        assert_eq!(after["blocks_found"], 1);
        let block = &after["recent_blocks"][0];
        assert_eq!(block["height"], 7);
        assert!(block["timestamp"].as_u64().unwrap() > 0);
        let paid: Vec<(String, u64)> = block["payouts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p["address"].as_str().unwrap().to_string(), p["weight"].as_u64().unwrap()))
            .collect();
        assert_eq!(sorted(paid), sorted(vec![(ALICE.into(), 3), (BOB.into(), 1)]));
        // The block took the scores it paid; ALICE's winning share is still hers.
        assert_eq!(after["total_score"], 1);
        assert_eq!(after["scores"][0]["address"], ALICE);
    }

    #[tokio::test]
    async fn a_refused_midwimble_block_is_not_listed() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let mock: Shared = Default::default();
        mock.lock().unwrap().refuse_blocks = true;
        let rpc = stand_in_midwimble(pool.clone(), mock.clone()).await;
        let state = test_state(db.clone(), rpc, pool.clone());
        settle_midwimble_scores(&db, &[(ALICE.into(), 3)], true).unwrap();
        serve_winning_job(&state, 1, midwimble_scores(&db)).await;
        process_share(&state, [1; 32], "rig", Some(ALICE), 1, 11).await.unwrap();
        settled(&mock, 1).await;
        let stats = midwimble_stats(&state).await;
        assert_eq!(stats["blocks_found"], 0);
        assert_eq!(stats["recent_blocks"], serde_json::json!([]));
    }

    #[tokio::test]
    async fn a_pool_that_does_not_merge_mine_has_no_midwimble_section() {
        let (_dir, db) = test_db();
        let state = test_state_with(db, None, None);
        assert_eq!(midwimble_stats(&state).await, serde_json::Value::Null);
    }

    // ── Miners paid only in midwimble ───────────────────────────────────

    /// Serves a job that merges with a midwimble block no share wins.
    async fn serve_merged_job(state: &Arc<PoolState>, job_id: u64) {
        let merge = MergeCommit {
            mining_hash: "22".repeat(32),
            target: [0; 32],
            commit_index: 1,
            payouts: Arc::new(Vec::new()),
            paid: Arc::new(Vec::new()),
            claimed: Arc::new(AtomicBool::new(false)),
            height: Some(7),
            orphans: 0,
            reward: Some(23_932_616),
            note: None,
        };
        *state.current_job.write().await = Some(Job {
            job_id,
            mining_hash: [3; 32],
            share_target: [0xff; 32],
            network_target: [0; 32],
            batch_template: serde_json::json!({ "stand_in": true }),
            height: 8,
            committed_scores: Arc::new(Vec::new()),
            paid_names: Arc::new(HashMap::new()),
            midwimble: Some(merge),
        });
    }

    #[test]
    fn a_miner_names_a_midstate_address_a_midwimble_one_or_both() {
        let (_dir, db) = test_db();
        let state = test_state(db.clone(), "http://127.0.0.1:9".into(), pool_mw());
        let own = hex::encode([5u8; 32]);

        let both = resolve_miner(&state, &own, Some(ALICE), None).unwrap();
        assert_eq!(both, MinerId { midstate: [5; 32], own_midstate: true, midwimble: Some(ALICE.into()) });
        assert_eq!(both.throttle_key(), [5; 32]);
        assert_eq!(both.worker_label(Some("rig")), "rig");
        assert_eq!(both.worker_label(Some("")), "browser");
        assert_eq!(resolve_miner(&state, &own, Some("  "), None).unwrap().midwimble, None);

        // Midwimble only: the pool's own midstate address takes the midstate
        // part, and each such miner is throttled and listed on its own.
        let alice = resolve_miner(&state, "", Some(&ALICE.to_uppercase()), None).unwrap();
        assert_eq!(alice, MinerId { midstate: [7; 32], own_midstate: false, midwimble: Some(ALICE.into()) });
        let bob = resolve_miner(&state, " ", Some(BOB), None).unwrap();
        assert_ne!(alice.throttle_key(), bob.throttle_key());
        assert_ne!(alice.throttle_key(), [7; 32]);
        assert_eq!(alice.worker_label(Some("rig")), format!("{}…{}", &ALICE[..12], &ALICE[ALICE.len() - 6..]));

        assert!(resolve_miner(&state, "", None, None).unwrap_err().contains("a midstate address, a midwimble address, or both"));
        assert!(resolve_miner(&state, "", Some("mw1nonsense"), None).unwrap_err().starts_with("Invalid midwimble address"));
        assert!(resolve_miner(&state, "zz", Some(ALICE), None).unwrap_err().starts_with("Invalid address"));

        // A pool that doesn't merge-mine would pay such a miner nothing.
        let solo = test_state_with(db, None, None);
        assert!(resolve_miner(&solo, "", Some(ALICE), None).unwrap_err().contains("doesn't merge-mine"));
        assert!(resolve_miner(&solo, &own, None, None).is_ok());
    }

    #[test]
    fn a_payout_name_is_credited_under_its_key_and_paid_where_it_resolves() {
        let (_dir, db) = test_db();
        let state = test_state(db.clone(), "http://127.0.0.1:9".into(), pool_mw());
        let m = resolve_miner(&state, " Nick.MDS ", None, None).unwrap();
        assert_eq!(m.midstate, name_key("nick"));
        assert!(m.own_midstate);
        assert_eq!(payout_names(&db).get(&name_key("nick")).map(String::as_str), Some("nick"), "known as a name before any score");
        assert_ne!(name_key("nick"), name_key("nicky"));
        assert!(resolve_miner(&state, "-x-.mds", None, None).unwrap_err().starts_with("Invalid address"));

        // The wallet's rules, read off the node's GET /name.
        let at = crate::core::types::encode_address_with_checksum(&[3; 32]);
        let good = serde_json::json!({ "name": "nick.mds", "lapsed": false, "expires": 10_000, "height": 5_000, "pays": at });
        assert_eq!(payout_of_name(&good).unwrap(), [3; 32]);
        let lapsed = serde_json::json!({ "name": "nick.mds", "lapsed": true, "expires": 10_000, "height": 5_000, "pays": at });
        assert!(payout_of_name(&lapsed).unwrap_err().contains("lapsed"));
        let soon = serde_json::json!({ "name": "nick.mds", "lapsed": false, "expires": 5_100, "height": 5_000, "pays": at });
        assert!(payout_of_name(&soon).unwrap_err().contains("within a day"));
        let none = serde_json::json!({ "name": "nick.mds", "lapsed": false, "expires": 10_000, "height": 5_000, "pays": null });
        assert!(payout_of_name(&none).unwrap_err().contains("no MDS address"), "e.g. every MSS key under SIGNATURES_KEPT");
        let old_node = serde_json::json!({ "name": "nick.mds", "lapsed": false, "expires": 10_000, "pays": at });
        assert!(payout_of_name(&old_node).is_err(), "a node that does not say its height cannot be checked for lapsing");
    }

    #[tokio::test]
    async fn the_audit_proof_says_where_a_payout_name_is_paid() {
        let (_dir, db) = test_db();
        let state = test_state(db, "http://127.0.0.1:9".into(), pool_mw());
        let key = name_key("nick");
        let mut tree = ShareMerkleTree::build(vec![(key, 50), ([9; 32], 70)]);
        tree.paid_at.insert(key, ([3; 32], "nick".into()));
        *state.current_tree.write().await = tree;
        let p = proof_for(&state, &key, None).await.unwrap();
        assert_eq!(p["pays"], hex::encode([3; 32]));
        assert_eq!(p["name"], "nick.mds");
        assert_eq!(p["score"], 50);
        let plain = proof_for(&state, &[9; 32], None).await.unwrap();
        assert!(plain.get("pays").is_none(), "an address is paid at itself");
    }

    #[tokio::test]
    async fn a_share_paid_only_in_midwimble_gives_the_pool_its_midstate_part() {
        let (_dir, db) = test_db();
        let state = test_state(db.clone(), "http://127.0.0.1:9".into(), pool_mw());
        serve_merged_job(&state, 1).await;

        let (outcome, body) = submit_share_payload(&state, "", Some("rig"), Some(ALICE), None, 1, &serde_json::json!("11")).await;
        assert!(matches!(outcome, Some(ShareOutcome::Accepted { is_block: false })), "{body}");
        assert_eq!(body["score"], serde_json::Value::Null, "it has no midstate score of its own");
        assert_eq!(body["midwimble_score"], 1);
        assert_eq!(miner_score(&state, &[7; 32]).await, 1, "the pool's midstate address took the midstate part");
        assert_eq!(midwimble_scores(&db), vec![(ALICE.to_string(), 1)]);

        // Each such miner is throttled by its midwimble address, not by the
        // pool's midstate address that all of them share: ALICE submitting
        // too fast doesn't hold BOB up.
        let alice = resolve_miner(&state, "", Some(ALICE), None).unwrap().throttle_key();
        assert!(state.http_throttle.read().await.contains_key(&alice));
        assert!(!state.http_throttle.read().await.contains_key(&[7; 32]));
        state.http_throttle.write().await.insert(alice, std::time::Instant::now());
        let (outcome, body) = submit_share_payload(&state, "", None, Some(ALICE), None, 1, &serde_json::json!("13")).await;
        assert!(outcome.is_none() && body["reason"] == "throttled", "{body}");
        let (outcome, body) = submit_share_payload(&state, "", None, Some(BOB), None, 1, &serde_json::json!("12")).await;
        assert!(matches!(outcome, Some(ShareOutcome::Accepted { .. })), "{body}");

        // A miner naming both addresses earns in both and is told both scores.
        let own = hex::encode([5u8; 32]);
        let (_, body) = submit_share_payload(&state, &own, None, Some(BOB), None, 1, &serde_json::json!("14")).await;
        assert_eq!((body["score"].as_u64(), body["midwimble_score"].as_u64()), (Some(1), Some(2)), "{body}");
        tokio::time::sleep(HTTP_MIN_SUBMIT_INTERVAL + Duration::from_millis(20)).await;
        let (_, body) = submit_share_payload(&state, &own, None, None, None, 1, &serde_json::json!("15")).await;
        assert_eq!((body["score"].as_u64(), &body["midwimble_score"]), (Some(2), &serde_json::Value::Null), "{body}");
        assert_eq!(miner_score(&state, &[7; 32]).await, 2, "and BOB's midwimble-only share went to the pool too");

        // Over HTTP, a body without a midstate address reads as one.
        let body: HttpSubmitBody =
            serde_json::from_value(serde_json::json!({ "job_id": 1, "nonce": "16", "midwimble_address": BOB })).unwrap();
        assert_eq!(body.address, "");
    }

    #[tokio::test]
    async fn a_pool_that_does_not_merge_mine_turns_away_midwimble_only_miners() {
        let (_dir, db) = test_db();
        let state = test_state_with(db, None, None);
        serve_merged_job(&state, 1).await;
        let (outcome, body) = submit_share_payload(&state, "", None, Some(ALICE), None, 1, &serde_json::json!("11")).await;
        assert!(outcome.is_none() && body["error"].as_str().unwrap().contains("doesn't merge-mine"), "{body}");
        let (status, _) = get_http_template(
            State(state.clone()),
            Query(HttpTemplateQuery { address: String::new(), midwimble_address: Some(ALICE.into()), midwimble_pq_address: None }),
        )
        .await;
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn templates_tell_a_midwimble_miner_its_odds_and_score() {
        let (_dir, db) = test_db();
        let pool = pool_mw();
        let state = test_state(db.clone(), "http://127.0.0.1:9".into(), pool.clone());
        serve_merged_job(&state, 1).await;
        settle_midwimble_scores(&db, &[(ALICE.into(), 3), (BOB.into(), 1)], true).unwrap();

        let (status, Json(t)) = get_http_template(
            State(state.clone()),
            Query(HttpTemplateQuery { address: String::new(), midwimble_address: Some(ALICE.into()), midwimble_pq_address: None }),
        )
        .await;
        assert_eq!(status, axum::http::StatusCode::OK, "{t}");
        assert_eq!(t["shares_recorded"], serde_json::Value::Null);
        let mw = &t["midwimble"];
        assert_eq!((mw["active"].as_bool(), mw["height"].as_u64()), (Some(true), Some(7)));
        assert_eq!(mw["target"], "00".repeat(32));
        assert_eq!(mw["reward"], 23_932_616);
        assert_eq!(mw["fee_percent"], 1.0);
        assert_eq!((mw["score"].as_u64(), mw["total_score"].as_u64()), (Some(3), Some(4)));
        assert_eq!(mw["pool_address"], pool.as_str());

        // Paused: the job makes no midwimble block, and the note says why.
        let why = "midwimble's next block takes the walk proof of work and this job's takes blake3-chain";
        *state.merge_status.write().await = MergeStatus::of_job(None, Some(why), 9);
        state.current_job.write().await.as_mut().unwrap().midwimble = None;
        let own = resolve_miner(&state, &hex::encode([5u8; 32]), None, None).unwrap();
        let t = build_template_payload(&state, &own).await.unwrap();
        assert_eq!(t["shares_recorded"], 0);
        assert_eq!(t["midwimble"]["active"], false);
        assert_eq!(t["midwimble"]["note"], why);
        assert_eq!(t["midwimble"]["target"], serde_json::Value::Null);
        assert_eq!(t["midwimble"]["score"], serde_json::Value::Null, "it named no midwimble address");
        assert_eq!(t["midwimble"]["total_score"], 4);

        // A pool that doesn't merge-mine says nothing of midwimble.
        let solo = test_state_with(db, None, None);
        *solo.current_job.write().await = state.current_job.read().await.clone();
        assert_eq!(build_template_payload(&solo, &own).await.unwrap()["midwimble"], serde_json::Value::Null);
    }

    #[test]
    fn merge_status_says_why_a_job_does_not_merge_mine() {
        let refused = MergeStatus::of_job(None, Some("bonded mining is required from height 1"), 5);
        assert_eq!(
            refused,
            MergeStatus {
                active: false,
                note: Some("bonded mining is required from height 1".into()),
                height: None,
                orphans: 0,
                updated: 5
            }
        );
        let no_room = MergeStatus::of_job(None, None, 6);
        assert!(!no_room.active && no_room.note.is_some());

        let merge = MergeCommit {
            mining_hash: "22".repeat(32),
            target: [0xff; 32],
            commit_index: 1,
            paid: Arc::new(Vec::new()),
            claimed: Arc::new(AtomicBool::new(false)),
            height: Some(9),
            orphans: 3,
            reward: None,
            payouts: Arc::new(vec![(pool_mw(), 1)]),
            note: Some("the node refused the miners' payouts".into()),
        };
        let live = MergeStatus::of_job(Some(&merge), None, 7);
        assert_eq!(
            live,
            MergeStatus {
                active: true,
                note: merge.note.clone(),
                height: Some(9),
                orphans: 3,
                updated: 7
            }
        );
    }

    // ── split_with_floor ────────────────────────────────────────────────

    fn miner(i: u64) -> [u8; 32] {
        let mut a = [0u8; 32];
        a[..8].copy_from_slice(&i.to_be_bytes());
        a[31] = 0xa5;
        a
    }

    /// Checks the split's guarantees and returns the worst miner's distance
    /// from its exact share, as a fraction of the block.
    fn check_split(d: u64, shares: &[([u8; 32], u64)]) -> f64 {
        let coins = split_with_floor(d, shares).expect("a split");
        assert_eq!(coins.iter().map(|(_, c)| *c as u128).sum::<u128>(), d as u128, "pays the block exactly");
        assert!(coins.iter().all(|(_, c)| c.is_power_of_two()), "power-of-2 coins only");
        assert_eq!(split_with_floor(d, shares), Some(coins.clone()), "the same split every time");
        let total: f64 = shares.iter().map(|(_, s)| *s as f64).sum();
        let mut worst = 0f64;
        for (a, s) in shares {
            let paid: u64 = coins.iter().filter(|(x, _)| x == a).map(|(_, c)| *c).sum();
            if *s == 0 {
                assert_eq!(paid, 0, "no score, no coin");
                continue;
            }
            assert!(paid > 0, "a miner with score {s} got no coin");
            worst = worst.max((paid as f64 - d as f64 * *s as f64 / total).abs() / d as f64);
        }
        assert!(coins.iter().all(|(a, _)| shares.iter().any(|(x, s)| x == a && *s > 0)), "only miners are paid");
        worst
    }

    #[test]
    fn a_small_miner_next_to_large_ones_is_still_paid() {
        // The greedy split paid these 17 coins to the two large miners, and the
        // third miner's audit disconnected it for being left out.
        let d = 1_063_009_584;
        let shares = [(miner(1), 5_000), (miner(2), 300), (miner(3), 2)];
        assert!(check_split(d, &shares) < 1.0 / 256.0);
    }

    #[test]
    fn split_holds_its_guarantees_on_random_pools() {
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for round in 0..2_000u64 {
            let n = 1 + (next() % 60) as usize;
            let d = 1_063_009_584 + next() % 50_000;
            let shares: Vec<_> = (0..n as u64)
                .map(|i| {
                    let score = match next() % 5 {
                        0 => 0,
                        1 => 1 + next() % 3,
                        2 => 1 + next() % 100,
                        3 => 1 + next() % 10_000,
                        _ => 1 + next() % 5_000_000,
                    };
                    (miner(round * 100 + i), score)
                })
                .collect();
            if shares.iter().all(|(_, s)| *s == 0) {
                assert!(split_with_floor(d, &shares).is_none());
                continue;
            }
            // Within 1/256 of the block of each exact share, give or take a
            // unit per miner of rounding.
            let worst = check_split(d, &shares) * d as f64;
            let bound = (d >> SPLIT_GRANULARITY_SHIFT) as f64 + n as f64 + 1.0;
            assert!(worst <= bound, "round {round}: {worst} units off, bound {bound}");
            let outputs = split_with_floor(d, &shares).unwrap().len();
            assert!(outputs <= 3 * n + 64, "round {round}: {outputs} outputs for {n} miners");
        }
    }

    #[test]
    fn shares_that_round_to_nothing_still_get_a_coin() {
        let mut shares = vec![(miner(0), 10_000_000)];
        shares.extend((1..=10).map(|i| (miner(i), 1)));
        check_split(1_000, &shares);
        check_split(11, &shares);
    }

    #[test]
    fn split_declines_only_without_units_to_pay() {
        let shares: Vec<_> = (0..10).map(|i| (miner(i), 1)).collect();
        assert!(split_with_floor(9, &shares).is_none());
        assert!(split_with_floor(0, &shares).is_none());
        assert!(split_with_floor(1_000, &[]).is_none());
        assert!(split_with_floor(1_000, &[(miner(1), 0)]).is_none());
        let coins = split_with_floor(1_063_009_584, &[(miner(1), 7)]).unwrap();
        assert!(coins.iter().all(|(a, _)| *a == miner(1)));
    }

    /// A miner's view of a bonded template folds to the same header, as the
    /// derived `Commit` decoding of a release before bonded PoW reads it.
    #[test]
    fn miners_see_bond_transactions_as_their_fold_items() {
        use crate::core::bonds::{BondTx, MineAuth};
        use crate::core::types::Transaction;
        let seal = Transaction::Bond(BondTx::Seal {
            mine: Some(MineAuth { bond_id: [1; 32], delegate_seq: 0 }),
            root: [2; 32],
            sig: vec![],
        });
        let batch = Batch {
            prev_midstate: [3; 32],
            prev_header_hash: [4; 32],
            transactions: vec![Transaction::Commit { commitment: [5; 32], spam_nonce: 9 }, seal],
            extension: crate::core::types::Extension { nonce: 0, final_hash: [0; 32] },
            coinbase: vec![],
            timestamp: 1,
            target: [0xff; 32],
            state_root: [6; 32],
        };
        let view = miner_view(&serde_json::to_value(&batch).unwrap());
        assert!(view["transactions"][1].get("Bond").is_none());
        let seen: Batch = serde_json::from_value(view).unwrap();
        assert!(matches!(seen.transactions[1], Transaction::Commit { .. }));
        assert_eq!(seen.header().post_tx_midstate, batch.header().post_tx_midstate);
    }

    fn stand_in_job(job_id: u64) -> Job {
        Job {
            job_id,
            mining_hash: [3; 32],
            share_target: [0xff; 32],
            network_target: [0; 32],
            batch_template: serde_json::json!({ "stand_in": true }),
            height: 8,
            committed_scores: Arc::new(Vec::new()),
            paid_names: Arc::new(HashMap::new()),
            midwimble: None,
        }
    }

    /// A submit that arrives in pieces, with a job going out in between, is
    /// still read whole and answered. With `read_line` the job's broadcast
    /// cancelled the half-done read, its first half was thrown away, and the
    /// share was lost without an answer.
    #[tokio::test]
    async fn a_submit_arriving_in_pieces_survives_a_job_going_out() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
        let (_dir, db) = test_db();
        let state = test_state_with(db, None, None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let at = listener.local_addr().unwrap();
        let serving = state.clone();
        tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let _ = handle_miner(socket, serving).await;
        });

        let (from_pool, mut to_pool) = tokio::net::TcpStream::connect(at).await.unwrap().into_split();
        let mut replies = BufReader::new(from_pool).lines();
        async fn next(
            replies: &mut tokio::io::Lines<BufReader<tokio::net::tcp::OwnedReadHalf>>,
        ) -> serde_json::Value {
            let line = tokio::time::timeout(Duration::from_secs(5), replies.next_line())
                .await
                .expect("an answer from the pool")
                .unwrap()
                .expect("the connection stays open");
            serde_json::from_str(&line).unwrap()
        }
        let miner = hex::encode([9u8; 32]);
        let authorize = serde_json::json!({ "id": 1, "method": "mining.authorize", "params": [miner, "rig"] });
        to_pool.write_all(format!("{authorize}\n").as_bytes()).await.unwrap();
        assert_eq!(next(&mut replies).await["result"], true);

        let submit = serde_json::json!({ "id": 2, "method": "mining.submit", "params": [miner, 41, 7] });
        let submit = format!("{submit}\n");
        let (first, rest) = submit.split_at(submit.len() / 2);
        to_pool.write_all(first.as_bytes()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        state.job_notifier.send(stand_in_job(42)).unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        to_pool.write_all(rest.as_bytes()).await.unwrap();

        let (a, b) = (next(&mut replies).await, next(&mut replies).await);
        assert!([&a, &b].iter().any(|m| m["method"] == "mining.notify" && m["params"][0] == 42));
        let answer = [&a, &b].into_iter().find(|m| m["id"] == 2).expect("the submit was answered");
        // Job 41 is not the pool's job: stale, and said so.
        assert_eq!(answer["error"], "Stale job");
    }

    /// A miner auditing a job gets the proof from that job's own tree, even
    /// after a newer job has gone out; without a root, the current job's.
    #[tokio::test]
    async fn proofs_come_from_the_tree_of_the_root_asked_for() {
        let (_dir, db) = test_db();
        let state = test_state_with(db, None, None);
        let (a, b) = ([1u8; 32], [2u8; 32]);
        let old = ShareMerkleTree::build(vec![(a, 5), (b, 3)]);
        let current = ShareMerkleTree::build(vec![(a, 9), (b, 3)]);
        assert_ne!(old.root, current.root);
        state.recent_trees.write().await.extend([old.clone(), current.clone()]);
        *state.current_tree.write().await = current.clone();

        let proof = proof_for(&state, &a, Some(&hex::encode(old.root))).await.unwrap();
        assert_eq!(proof["root"], hex::encode(old.root));
        assert_eq!(proof["score"], 5);
        let proof = proof_for(&state, &a, Some(&hex::encode(old.root).to_uppercase())).await.unwrap();
        assert_eq!(proof["root"], hex::encode(old.root));
        for root in [None, Some(""), Some("  ")] {
            let proof = proof_for(&state, &a, root).await.unwrap();
            assert_eq!((proof["root"].clone(), proof["score"].clone()), (serde_json::json!(hex::encode(current.root)), serde_json::json!(9)));
        }
        let proof = proof_for(&state, &a, Some(&hex::encode(current.root))).await.unwrap();
        assert_eq!(proof["score"], 9);

        let unknown = proof_for(&state, &a, Some(&hex::encode([0xee_u8; 32]))).await.unwrap_err();
        assert!(unknown.contains("Unknown precommitment root"), "{unknown}");
        let absent = proof_for(&state, &[3u8; 32], None).await.unwrap_err();
        assert!(absent.contains("not found"), "{absent}");
    }
}
