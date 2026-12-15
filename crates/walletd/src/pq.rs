//! Post-quantum wallet layer: keys, addresses, scanning, spending and the
//! one-way migration out of the legacy pool.
//!
//! # Where this sits
//!
//! Everything here talks to `midwimble::core::lact` — the PQ ledger the node
//! keeps beside the legacy one — and to nothing else. The node already owns the
//! set ([`midwimble::node::LactView`]) and the wire lane (`/lact/*`); this module
//! is the wallet side: derive from the seed we already have, recognise our own
//! outputs, and build the two transactions that move value.
//!
//! # Keys
//!
//! One seed, three keys, all derived in `midwimble`:
//!
//! - an ML-DSA-65 spend key, which is what an output carries and what signs a
//!   spend;
//! - an ML-KEM-768 scan key, which is what the sender encapsulates to, so only we
//!   can open the sealed amount and mask;
//! - the address text (`mwpq1…`) that commits to both.
//!
//! The seed is **derived from the wallet's existing master seed** under its own
//! domain string ([`PQ_DERIVATION_DOMAIN`]). That matters twice: the legacy
//! derivation is untouched (it never sees this hash), and the PQ identity is
//! recoverable from the same BIP39 phrase, so a restore brings both halves back.
//!
//! # Scanning
//!
//! A PQ output does not say who it pays: it carries an ML-DSA key and a sealed
//! opening. A wallet finds its own by trying to open each output with its scan
//! key, which authenticates the payload against both the encapsulated secret and
//! the key the output carries — so a payload moved onto another output fails to
//! decrypt rather than showing up as a coin the wallet cannot spend
//! (`ScanKey::open`). Only outputs that open are ours, and only they are counted.
//!
//! # Migration
//!
//! The legacy → PQ direction is a burn and a mint in one block: an ordinary
//! legacy transaction paying whole UTXOs into an output nobody can spend, plus a
//! [`LactKind::Mint`] that receives them at our own PQ address. [`migrate`]
//! builds both halves and returns them together, because either alone is invalid
//! by construction.

use anyhow::{anyhow, bail, Context as _, Result};
use midwimble::core::lact::burn::BurnNote;
use midwimble::core::lact::coin::{Coin, LactContext, Opening};
use midwimble::core::lact::ledger::{output_outpoint, LactUtxoSet};
use midwimble::core::lact::params::{MASK_ROW_BYTES, M, D, N, SEED_LEN};
use midwimble::core::lact::Poly;
use midwimble::core::lact::stealth::{MasterSeed, PqAddress, ScanKey, SpendKey, MASTER_SEED_BYTES};
use midwimble::core::lact::tx::{LactKind, LactTx, MintTicket, PayRef, SpendRef};
use midwimble::core::lact::RngCore;
use midwimble::core::mw::builder::Spendable;
use midwimble::core::mw::stealth::StealthAddress;
use midwimble::core::mw::transaction::Transaction;
use midwimble::core::types::LactBatch;
use midstate::wallet::{PqCoinRecord, WalletData};

/// Domain the PQ master seed is hashed from.
///
/// A separate domain from the legacy chain's, so the two derivations cannot
/// collide: the PQ seed is a function of the wallet's master seed, never the
/// master seed itself.
pub const PQ_DERIVATION_DOMAIN: &[u8] = b"midstate.pq.master.v1";

/// The parameter seed the PQ ledger runs with: a domain string, zero padded.
///
/// Lab parameters today. This must match the node's, because a coin built under
/// one parameter set does not verify under another; deriving it from one place
/// is what keeps a wallet from disagreeing with the chain between runs.
pub fn params_seed() -> [u8; SEED_LEN] {
    const DOMAIN: &[u8] = b"midstate.pq.params.v1";
    let mut seed = [0u8; SEED_LEN];
    seed[..DOMAIN.len()].copy_from_slice(DOMAIN);
    seed
}

/// The PQ parameters every coin in this wallet is built under.
pub fn context() -> LactContext {
    LactContext::init(&params_seed())
}

/// `rand`'s generator as the ledger's one-method interface.
///
/// `core::lact` stays dependency free, so it names its own `RngCore`; this is
/// the adapter, and it is the only place the two meet.
pub struct WalletRng<R>(pub R);

impl<R: rand::RngCore> RngCore for WalletRng<R> {
    fn fill_bytes(&mut self, dst: &mut [u8]) {
        self.0.fill_bytes(dst);
    }
}

/// The generator production spends use: the operating system's.
pub fn os_rng() -> WalletRng<rand::rngs::OsRng> {
    WalletRng(rand::rngs::OsRng)
}

/// A wallet's post-quantum identity: one seed, its keys, its address.
pub struct PqIdentity {
    master: MasterSeed,
}

impl PqIdentity {
    /// The identity for a raw PQ master seed.
    pub fn from_seed(seed: [u8; MASTER_SEED_BYTES]) -> Self {
        PqIdentity {
            master: MasterSeed::from_bytes(seed),
        }
    }

    /// The identity for a wallet's existing master seed.
    ///
    /// # Postconditions
    /// - Deterministic in `seed`: the same wallet always derives the same PQ
    ///   address, on this machine and after a restore.
    /// - Domain-separated: the PQ seed is `SHAKE256(domain ‖ seed)`, so it never
    ///   equals the legacy master seed and no legacy derivation is disturbed.
    pub fn from_wallet_seed(seed: &[u8]) -> Self {
        let mut input = Vec::with_capacity(PQ_DERIVATION_DOMAIN.len() + seed.len());
        input.extend_from_slice(PQ_DERIVATION_DOMAIN);
        input.extend_from_slice(seed);
        let digest = midwimble::core::lact::shake::shake256(&input, MASTER_SEED_BYTES);
        let mut out = [0u8; MASTER_SEED_BYTES];
        out.copy_from_slice(&digest);
        PqIdentity::from_seed(out)
    }

    /// The identity for a wallet that may not have one yet.
    ///
    /// # Postconditions
    /// - `Err` for a legacy wallet with no master seed: a PQ identity has to be
    ///   recoverable from the phrase, so it cannot be invented and stored.
    pub fn from_master_seed(master: Option<[u8; 32]>) -> Result<Self> {
        let seed = master.ok_or_else(|| {
            anyhow!("this wallet has no master seed: create or restore it from a phrase first")
        })?;
        Ok(PqIdentity::from_wallet_seed(&seed))
    }

    /// The address, which is what a payer needs.
    pub fn address(&self) -> PqAddress {
        self.master.address()
    }

    /// The address as text: `mwpq1…`.
    pub fn address_text(&self) -> String {
        self.address().encode()
    }

    /// The key that recognises our outputs.
    pub fn scan_key(&self) -> ScanKey {
        self.master.scan_key()
    }

    /// The key that signs our spends.
    pub fn spend_key(&self) -> SpendKey {
        self.master.spend_key()
    }

    /// The address's spend key, which an output we own carries.
    pub fn spend_pk(&self) -> Vec<u8> {
        self.address().spend_pk().to_vec()
    }
}

/// A coin this wallet owns: what it is worth, and the opening that proves it.
pub struct PqCoin {
    /// Where it sits in the PQ set.
    pub outpoint: [u8; 32],
    pub value: u64,
    /// The commitment rows the set holds, needed to spend it.
    pub commitment: Vec<Poly>,
    /// The value and mask, recovered by opening the output's sealed payload.
    pub opening: Opening,
    /// The height the output was created at, when the caller knows it.
    pub height: u64,
}

impl PqCoin {
    /// What the ledger record of this coin says the value is, when it says.
    pub fn is_public(&self, record_value: Option<u64>) -> bool {
        record_value.is_some()
    }
}

/// Every coin in `batch` that is ours, at `height`.
///
/// # Postconditions
/// - `Ok(coins)` with one entry per output of `batch` that opens under
///   `identity.scan_key()`, each carrying the outpoint the set stores it under.
/// - An output that does not open is someone else's, and is skipped silently —
///   that is the whole point of a sealed opening: it is not an oracle.
pub fn scan_batch(identity: &PqIdentity, batch: &LactBatch, height: u64) -> Result<Vec<PqCoin>> {
    let scan = identity.scan_key();
    let mut found = Vec::new();
    for tx in &batch.txs {
        let txid = tx.id().map_err(|e| anyhow!("transaction id: {e}"))?;
        for (index, output) in tx.outputs.iter().enumerate() {
            // A public coin (a coinbase's change) carries no delivery slots and
            // belongs to nobody in particular.
            if output.kem_ct.is_empty() || output.payload.is_empty() {
                continue;
            }
            let Ok((value, opening)) = scan.open(&output.kem_ct, &output.payload, &output.spend_pk)
            else {
                continue;
            };
            found.push(PqCoin {
                outpoint: output_outpoint(&txid, index),
                value,
                commitment: output.coin.u.clone(),
                opening,
                height,
            });
        }
    }
    Ok(found)
}

/// What the wallet can spend, in base units.
pub fn balance(coins: &[PqCoin]) -> u64 {
    coins.iter().fold(0u64, |acc, c| acc.saturating_add(c.value))
}

/// Keeps the coins a set still holds, dropping the ones already spent.
///
/// The set is the chain's answer to "what exists"; a wallet's own list is a
/// cache, so this is what stops a spent coin from being offered twice.
pub fn confirmed(coins: Vec<PqCoin>, set: &LactUtxoSet) -> Vec<PqCoin> {
    coins
        .into_iter()
        .filter(|c| set.iter().any(|(outpoint, _)| *outpoint == c.outpoint))
        .collect()
}

/// Builds a PQ transfer paying `to`.
///
/// # Postconditions
/// - `Ok(tx)` for a transaction that spends exactly `coins`, pays `amount` to
///   `to` and leaves `fee` to the miner: the two-output shape means the fee and
///   the payment must account for the input total exactly.
/// - `Err` if the coins do not cover `amount + fee`, or if the shape would need a
///   third output (a fee *and* change: return the coins to yourself in a second
///   transaction instead of losing one of them).
pub fn transfer(
    identity: &PqIdentity,
    coins: &[PqCoin],
    to: &PqAddress,
    amount: u64,
    fee: u64,
    rng: &mut impl RngCore,
) -> Result<LactTx> {
    let refs: Vec<&PqCoin> = coins.iter().collect();
    transfer_refs(identity, &refs, to, amount, fee, rng)
}

/// [`transfer`] over borrowed coins, for a caller whose coins live in a state it
/// does not want to move out of.
///
/// # Postconditions
/// - The same as [`transfer`].
pub fn transfer_refs(
    identity: &PqIdentity,
    coins: &[&PqCoin],
    to: &PqAddress,
    amount: u64,
    fee: u64,
    rng: &mut impl RngCore,
) -> Result<LactTx> {
    if coins.is_empty() {
        bail!("no PQ coins to spend");
    }
    let ctx = context();
    let total: u64 = coins
        .iter()
        .try_fold(0u64, |acc, c| acc.checked_add(c.value))
        .ok_or_else(|| anyhow!("input total overflows"))?;
    let needed = amount
        .checked_add(fee)
        .ok_or_else(|| anyhow!("amount plus fee overflows"))?;
    if total != needed {
        bail!(
            "coins total {total}, but the payment and fee come to {needed}: \
             a PQ transfer has two output slots, so it must balance exactly"
        );
    }
    let spend_pk = identity.spend_pk();
    let spends: Vec<SpendRef<'_>> = coins
        .iter()
        .map(|c| SpendRef {
            outpoint: c.outpoint,
            u: &c.commitment,
            value: c.value,
            mask: &c.opening.mask,
            spend_pk: &spend_pk,
        })
        .collect();
    let (coin, opening) = Coin::create(&ctx, amount, rng).map_err(|e| anyhow!("coin: {e}"))?;
    let pays = [PayRef {
        coin: &coin,
        opening: &opening,
        to,
    }];
    let mut tx =
        LactTx::transfer(&ctx, &spends, &pays, fee, rng).map_err(|e| anyhow!("transfer: {e}"))?;
    // Every input is signed by the key the coin's output committed to; an
    // unsigned input is refused by `verify`, which is what makes the signature a
    // second factor rather than decoration.
    tx.sign(&identity.spend_key())
        .map_err(|e| anyhow!("signing the transfer: {e}"))?;
    Ok(tx)
}

/// The two halves of a legacy → PQ migration, built to be submitted together.
pub struct Migration {
    /// The legacy transaction: it spends whole UTXOs into a burn output.
    pub burn_tx: Transaction,
    /// The note that output carries, whose commitment names the burn.
    pub note: BurnNote,
    /// The PQ mint that receives it, at this wallet's own address.
    pub mint: LactTx,
}

/// Builds a migration of `spend` into this wallet's PQ address.
///
/// # Postconditions
/// - The legacy transaction spends **every** input it is given and pays one
///   output: the burn, worth exactly their sum, with no change. That shape is
///   what works both before and after `H_PQ` — after activation a legacy change
///   output is refused, and a migration that needed one would only work in one
///   phase.
/// - The mint is a [`LactKind::Mint`] naming that burn and paying this wallet's
///   PQ address, which is the only thing that can spend what it creates.
/// - `Err` if `spend` is empty, if the amount cannot be represented, or if the
///   burn output cannot be built.
pub fn migrate(
    identity: &PqIdentity,
    spend: &[Spendable],
    rng: &mut impl RngCore,
) -> Result<Migration> {
    if spend.is_empty() {
        bail!("nothing to migrate: no legacy coins given");
    }
    let total = spend
        .iter()
        .try_fold(0u64, |acc, s| acc.checked_add(s.value))
        .ok_or_else(|| anyhow!("migration total overflows"))?;
    let ctx = context();
    let address = identity.address();
    // The note names the recipient by the hash of its spend key, so the mint that
    // pays it has to carry that same key — which `LactTx::mint` sets from the
    // address.
    let note = BurnNote {
        value: total,
        mask: random_mask(rng),
        recipient: BurnNote::recipient_of(&address),
    };
    let built = midwimble::core::mw::builder::build_transaction_with_burn(
        spend,
        &[],
        Some(&note),
        // No change output: the burn takes the whole input total.
        &spend_placeholder_address(),
        0,
        0,
    )
    .context("building the burn transaction")?;
    let burn_commitment = note.output().map_err(|e| anyhow!("burn output: {e}"))?.commitment;
    let (coin, opening) = Coin::create(&ctx, total, rng).map_err(|e| anyhow!("coin: {e}"))?;
    let mint = LactTx::mint(
        &ctx,
        MintTicket {
            burn: burn_commitment,
            recipient: note.recipient,
        },
        &address,
        &PayRef {
            coin: &coin,
            opening: &opening,
            to: &address,
        },
        rng,
    )
    .map_err(|e| anyhow!("mint: {e}"))?;
    if mint.kind != LactKind::Mint {
        bail!("the mint is not a mint");
    }
    Ok(Migration {
        burn_tx: built.tx,
        note,
        mint,
    })
}

/// The bundles [`migrate`] is called with: whole spendable coins packed into
/// groups of at most midwimble's per-block burn cap
/// ([`midwimble::core::turnstile::MAX_TURNSTILE_BURN_PER_BLOCK`], 100 MDW).
///
/// A burn keeps no change and each bundle needs its own block, so the packing
/// is the whole of the split. A single coin over the cap is refused before
/// anything is built, naming the one fix that exists: a legacy send-to-self
/// that divides it, which is only possible before `H_PQ`.
pub fn migration_bundles(spend: &[Spendable]) -> Result<Vec<Vec<Spendable>>> {
    midwimble::wallet::pq::migration_chunks(
        spend,
        midwimble::core::turnstile::MAX_TURNSTILE_BURN_PER_BLOCK,
    )
}

/// A spendable set split for one migration: what a block can burn, and what none
/// can.
///
/// Named fields rather than a tuple on purpose. `Iterator::partition` returns
/// `(matching, non-matching)`, and destructuring that positionally is how the
/// first cut of this shipped with the halves swapped: it skipped every coin that
/// could move and tried to move only the ones that cannot. A caller cannot now
/// pick the wrong field by position.
pub struct MigrationPartition {
    /// Coins a block may burn: at most [`crate::MIGRATION_CAP`] each, so
    /// [`migration_bundles`] accepts them.
    pub eligible: Vec<Spendable>,
    /// Coins no block can burn: over the cap. A legacy output is spent whole and
    /// keeps no change, so these are unmigratable by construction — and after
    /// `H_PQ` unsplittable, since every legacy output must be a burn.
    pub skipped: Vec<Spendable>,
}

/// Splits a spendable set into what one migration can move and what no block can
/// burn, so a single oversized coin cannot strand the rest.
///
/// # Postconditions
/// - Every coin in [`MigrationPartition::eligible`] is `<= MIGRATION_CAP`, so
///   [`migration_bundles`] accepts it; every coin in
///   [`MigrationPartition::skipped`] is over it.
/// - Both halves keep the order they came in.
pub fn split_migration(spend: Vec<Spendable>) -> MigrationPartition {
    let (eligible, skipped) = spend
        .into_iter()
        .partition(|c| c.value <= crate::MIGRATION_CAP);
    MigrationPartition { eligible, skipped }
}

/// A mask for a burn, from the wallet's generator.
///
/// Drawn rather than derived: a burn's mask is public, and two burns of the same
/// value must not share a commitment.
fn random_mask(rng: &mut impl RngCore) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    rng.fill_bytes(&mut bytes);
    // A commitment mask is a canonical scalar; `LactContext`'s own generator is
    // what the rest of the ledger uses, so reuse its rule rather than inventing
    // one.
    let scalar = curve25519_dalek::scalar::Scalar::from_bytes_mod_order(bytes);
    scalar.to_bytes()
}

/// A change address the burn transaction never uses.
///
/// `build_transaction_with_burn` requires one because it is the general builder,
/// and a full-UTXO migration leaves no change; this keeps that requirement from
/// being a decision the wallet has to make.
fn spend_placeholder_address() -> StealthAddress {
    use midwimble::core::mw::WalletKeys;
    WalletKeys::random().address()
}

/// What a wallet knows about the PQ ledger: the coins it found and how far it
/// has looked.
///
/// This is the piece that lives in the wallet file. Holding it apart from the
/// identity is deliberate: the identity is derived and never stored, the coins
/// are found and cannot be re-derived without a rescan.
pub struct PqState {
    pub coins: Vec<PqCoin>,
    /// Next height to scan. `0` for a wallet that has never synced.
    pub scanned_height: u64,
}

impl Default for PqState {
    fn default() -> Self {
        PqState {
            coins: Vec::new(),
            scanned_height: 0,
        }
    }
}

impl PqState {
    /// Reads the wallet's PQ state out of its data.
    ///
    /// # Postconditions
    /// - `Ok` for a wallet that has never scanned (an empty set at height 0),
    ///   and for one whose file predates these fields, which is the same thing.
    /// - `Err` if a stored record is malformed — a mask or commitment of the
    ///   wrong shape. Refusing is right: a coin restored with a broken opening
    ///   would be offered for spending and then fail.
    pub fn load(data: &WalletData) -> Result<PqState> {
        let mut coins = Vec::with_capacity(data.pq_coins.len());
        for record in &data.pq_coins {
            coins.push(coin_from_record(record)?);
        }
        Ok(PqState {
            coins,
            scanned_height: data.pq_scanned_height,
        })
    }

    /// Writes this state back into the wallet's data, replacing what was there.
    ///
    /// # Postconditions
    /// - `data.pq_coins` holds one record per coin and `pq_scanned_height` is
    ///   this state's. The caller saves the wallet; this only fills it in.
    pub fn save(&self, data: &mut WalletData) {
        data.pq_coins = self.coins.iter().map(record_of).collect();
        data.pq_scanned_height = self.scanned_height;
    }

    /// What can be spent, in base units.
    pub fn balance(&self) -> u64 {
        balance(&self.coins)
    }

    /// How many coins back that balance.
    pub fn coin_count(&self) -> usize {
        self.coins.len()
    }

    /// The coins a payment of `amount + fee` could be built from.
    pub fn covering(&self, amount: u64, fee: u64) -> Option<Vec<&PqCoin>> {
        let needed = amount.checked_add(fee)?;
        let total: u64 = self.coins.iter().map(|c| c.value).sum();
        if total < needed {
            return None;
        }
        Some(self.coins.iter().collect())
    }
}

/// Keeps the ids of our own PQ transactions that are still in the pool.
///
/// # Postconditions
/// - Returns the ids in `pending` that `mempool` still holds, in the order they
///   first appeared. An id the pool no longer has is gone: mined, or evicted,
///   and either way no longer pending.
pub fn retain_pending(pending: &[[u8; 32]], mempool: &[[u8; 32]]) -> Vec<[u8; 32]> {
    let live: std::collections::HashSet<[u8; 32]> = mempool.iter().copied().collect();
    let mut out: Vec<[u8; 32]> = Vec::with_capacity(pending.len());
    for id in pending {
        if live.contains(id) && !out.contains(id) {
            out.push(*id);
        }
    }
    out
}

/// What one sync pass did, for a log line or a status call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    pub from: u64,
    pub to: u64,
    /// Coins this pass found.
    pub found: usize,
    /// Coins it dropped because the chain no longer holds them.
    pub pruned: usize,
}

/// Scans the next stretch of PQ payloads and updates `state`.
///
/// `fetch` is the node: `lact_blocks` in production, a fixed list of blocks in a
/// test. Keeping it a parameter is what makes the loop testable without a swarm,
/// and it is the only thing here that needs a node.
///
/// # Postconditions
/// - Every payload returned is scanned for this wallet's outputs
///   ([`scan_batch`]); a coin already known by outpoint is not added twice.
/// - Coins the set no longer holds are dropped, so a spent coin stops being
///   offered.
/// - `state.scanned_height` advances to `from + count`, whether or not the
///   heights held anything, so the next pass starts after them.
/// - `Err` if the fetch fails or a scanned block cannot be read; nothing else is
///   rolled back, and a retry of the same range is harmless.
pub fn sync_into<F>(
    identity: &PqIdentity,
    state: &mut PqState,
    set: &LactUtxoSet,
    count: u32,
    fetch: F,
) -> Result<SyncReport>
where
    F: FnOnce(u64, u32) -> Result<Vec<Option<LactBatch>>>,
{
    if count == 0 {
        bail!("a sync pass needs at least one height");
    }
    let from = state.scanned_height;
    let blocks = fetch(from, count)?;
    if blocks.len() != count as usize {
        bail!(
            "asked for {count} PQ blocks from {from}, got {}",
            blocks.len()
        );
    }
    let mut report = SyncReport {
        from,
        to: from + count as u64,
        ..SyncReport::default()
    };
    for (offset, block) in blocks.into_iter().enumerate() {
        let Some(block) = block else { continue };
        let height = from + offset as u64;
        for coin in scan_batch(identity, &block, height)? {
            if !state.coins.iter().any(|c| c.outpoint == coin.outpoint) {
                state.coins.push(coin);
                report.found += 1;
            }
        }
    }
    let before = state.coins.len();
    let live: std::collections::HashSet<[u8; 32]> =
        set.iter().map(|(outpoint, _)| *outpoint).collect();
    state.coins.retain(|c| live.contains(&c.outpoint));
    report.pruned = before - state.coins.len();
    state.scanned_height = report.to;
    Ok(report)
}

/// A wallet record as a ledger coin.
fn coin_from_record(record: &PqCoinRecord) -> Result<PqCoin> {
    if record.mask.len() != M - D {
        bail!(
            "PQ coin {}: mask has {} rows, expected {}",
            hex::encode(record.outpoint),
            record.mask.len(),
            M - D
        );
    }
    let mut mask = [[0u8; MASK_ROW_BYTES]; M - D];
    for (row, bytes) in record.mask.iter().enumerate() {
        if bytes.len() != MASK_ROW_BYTES {
            bail!(
                "PQ coin {}: mask row {row} is {} bytes, expected {MASK_ROW_BYTES}",
                hex::encode(record.outpoint),
                bytes.len()
            );
        }
        mask[row].copy_from_slice(bytes);
    }
    let mut commitment: Vec<Poly> = Vec::with_capacity(record.commitment.len());
    for row in &record.commitment {
        if row.len() != N {
            bail!(
                "PQ coin {}: commitment row is {} coefficients, expected {N}",
                hex::encode(record.outpoint),
                row.len()
            );
        }
        let mut poly = [0i64; N];
        poly.copy_from_slice(row);
        commitment.push(poly);
    }
    Ok(PqCoin {
        outpoint: record.outpoint,
        value: record.value,
        commitment,
        opening: Opening {
            value: record.value,
            mask,
        },
        height: record.height,
    })
}

/// A ledger coin as a wallet record.
fn record_of(coin: &PqCoin) -> PqCoinRecord {
    PqCoinRecord {
        outpoint: coin.outpoint,
        value: coin.value,
        mask: coin.opening.mask.iter().map(|r| r.to_vec()).collect(),
        commitment: coin.commitment.iter().map(|p| p.to_vec()).collect(),
        height: coin.height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midwimble::core::lact::coin::Coin;
    use midwimble::core::lact::tx::PayRef;
    use midwimble::core::mw::crypto::{commit, compress, random_scalar};
    use midwimble::core::mw::stealth::PAYLOAD_LEN;
    use midwimble::core::types::{utxo_leaf, Batch, UtxoEntry};

    struct TestRng {
        state: u64,
    }

    impl RngCore for TestRng {
        fn fill_bytes(&mut self, dst: &mut [u8]) {
            for chunk in dst.chunks_mut(8) {
                self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                let b = z.to_le_bytes();
                chunk.copy_from_slice(&b[..chunk.len()]);
            }
        }
    }

    fn wallet_seed() -> [u8; 32] {
        [7u8; 32]
    }

    /// A spendable legacy coin, only as far as a migration looks at it.
    fn spendable(value: u64) -> Spendable {
        Spendable {
            commitment: compress(&commit(value, &random_scalar())),
            value,
            blinding: random_scalar(),
            owner_secret: random_scalar(),
        }
    }

    /// A balance over one block's burn cap goes out as bundles, and a single
    /// coin over the cap is refused before anything is built.
    #[test]
    fn a_migration_is_split_into_bundles_that_fit_one_block() {
        let cap = midwimble::core::turnstile::MAX_TURNSTILE_BURN_PER_BLOCK;
        // 60 + 50 + 40 of a 100 cap: the first coin takes a bundle of its own
        // (60 + 50 would be over), and the last two fit together.
        let coins = vec![
            spendable(cap * 6 / 10),
            spendable(cap / 2),
            spendable(cap * 4 / 10),
        ];
        let bundles = migration_bundles(&coins).expect("bundles");
        assert_eq!(bundles.len(), 2, "{} is more than one block", cap * 15 / 10);
        assert_eq!(bundles[0].len(), 1, "a coin over half the cap takes a bundle alone");
        assert_eq!(bundles[0][0].value, cap * 6 / 10);
        assert_eq!(bundles[1].len(), 2, "the two smaller coins share the next");
        assert_eq!(
            bundles[1].iter().map(|c| c.value).sum::<u64>(),
            cap / 2 + cap * 4 / 10
        );
        for bundle in &bundles {
            let sum: u64 = bundle.iter().map(|c| c.value).sum();
            assert!(sum <= cap, "a bundle is never over the cap: {sum}");
            assert!(!bundle.is_empty());
        }
        // Every coin is placed exactly once.
        assert_eq!(bundles.iter().map(|b| b.len()).sum::<usize>(), coins.len());

        // A single coin over the cap cannot be migrated, and the error says the
        // one thing that fixes it.
        let err = migration_bundles(&[spendable(cap + 1)])
            .err()
            .expect("over the cap")
            .to_string();
        assert!(err.contains("over the"), "{err}");
        assert!(err.contains("send-to-self"), "{err}");
        assert!(err.contains("87000"), "it names the deadline: {err}");
    }

    /// The legacy send closes at H_PQ, but the turnstile migration (the one
    /// legal exit from the legacy pool) is not gated by that rule.
    #[test]
    fn legacy_send_closes_at_h_pq_while_pq_migration_stays_open() {
        use crate::mwb_trade::{
            check_legacy_send_open, legacy_send_paused, LEGACY_SEND_CLOSED, MW_PQ_FROM,
        };
        assert_eq!(MW_PQ_FROM, 87_000, "midwimble's H_PQ");
        assert!(!legacy_send_paused(MW_PQ_FROM - 1));
        assert!(check_legacy_send_open(MW_PQ_FROM - 1).is_ok());
        let e = check_legacy_send_open(MW_PQ_FROM).unwrap_err().to_string();
        assert_eq!(e, LEGACY_SEND_CLOSED);
        assert_eq!(
            e,
            "Legacy MDW transfers closed at block 87,000 — migrate to PQ MDW or use PQ Send."
        );
        // Migration bundles still build at the cutover: pq_migrate never
        // consults the legacy-send gate.
        let cap = midwimble::core::turnstile::MAX_TURNSTILE_BURN_PER_BLOCK;
        let bundles = migration_bundles(&[spendable(cap / 2)]).expect("migration still builds at H_PQ");
        assert_eq!(bundles.len(), 1);
    }

    /// The identity is a function of the wallet seed, and says so in its address.
    #[test]
    fn the_pq_identity_is_deterministic_and_textual() {
        let a = PqIdentity::from_wallet_seed(&wallet_seed());
        let b = PqIdentity::from_wallet_seed(&wallet_seed());
        let other = PqIdentity::from_wallet_seed(&[8u8; 32]);
        assert_eq!(a.address_text(), b.address_text(), "same seed, same address");
        assert_ne!(a.address_text(), other.address_text(), "a different seed differs");
        assert!(
            a.address_text().starts_with("mwpq1"),
            "the text form is mwpq1…, got {}",
            &a.address_text()[..a.address_text().len().min(12)]
        );
        // And the PQ seed is not the legacy master seed: the derivation is
        // domain separated, so the two schemes never share key material.
        assert_ne!(a.address().spend_pk(), &wallet_seed()[..]);
    }

    /// A wallet with no master seed cannot have a PQ identity invented for it.
    #[test]
    fn a_legacy_wallet_without_a_seed_has_no_pq_identity() {
        assert!(PqIdentity::from_master_seed(None).is_err());
        assert!(PqIdentity::from_master_seed(Some(wallet_seed())).is_ok());
    }

    /// A mint paid to us is found by scanning, counted in the balance, and
    /// spendable — the whole receive → spend path without a node.
    #[test]
    fn a_coin_paid_to_us_is_scanned_counted_and_spent() {
        let mut rng = TestRng { state: 9_101 };
        let ctx = context();
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let address = me.address();

        // A payer mints to our address.
        let (coin, opening) = Coin::create(&ctx, 500_000, &mut rng).expect("coin");
        let mint = LactTx::coinbase(
            &ctx,
            500_000,
            &PayRef {
                coin: &coin,
                opening: &opening,
                to: &address,
            },
            &mut rng,
        )
        .expect("coinbase");
        let batch = LactBatch {
            batch: Batch::genesis().clone(),
            txs: vec![mint],
        };

        let coins = scan_batch(&me, &batch, 1).expect("scan");
        assert_eq!(coins.len(), 1, "the payment to us is found");
        assert_eq!(coins[0].value, 500_000);
        assert_eq!(balance(&coins), 500_000);

        // Someone else's wallet finds nothing, which is what a sealed opening is
        // for.
        let stranger = PqIdentity::from_wallet_seed(&[3u8; 32]);
        assert!(scan_batch(&stranger, &batch, 1).expect("scan").is_empty());

        // Spending needs the fee and payment to balance exactly, and the result
        // verifies.
        let (pay_coin, pay_opening) = Coin::create(&ctx, 499_000, &mut rng).expect("coin");
        let mut out = LactTx::transfer(
            &ctx,
            &[SpendRef {
                outpoint: coins[0].outpoint,
                u: &coins[0].commitment,
                value: coins[0].value,
                mask: &coins[0].opening.mask,
                spend_pk: &me.spend_pk(),
            }],
            &[PayRef {
                coin: &pay_coin,
                opening: &pay_opening,
                to: &stranger.address(),
            }],
            1_000,
            &mut rng,
        )
        .expect("transfer");
        out.sign(&me.spend_key()).expect("sign");
        out.verify(&ctx).expect("the transfer verifies");
        // And `transfer()` refuses a shape that would not balance.
        assert!(transfer(&me, &coins, &stranger.address(), 100, 0, &mut rng).is_err());
    }

    /// A migration is a burn and a mint that name each other, built from whole
    /// legacy coins with no change.
    #[test]
    fn a_migration_pairs_a_burn_with_a_mint() {
        let mut rng = TestRng { state: 9_102 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());

        // A legacy coin we own, built by hand: the migration only needs what
        // spends it.
        let blinding = random_scalar();
        let owner_secret = random_scalar();
        let value = 750_000u64;
        let commitment = compress(&commit(value, &blinding));
        let owner_key = compress(&curve25519_dalek::ristretto::RistrettoPoint::mul_base(
            &owner_secret,
        ));
        let output = midwimble::core::mw::transaction::Output {
            commitment,
            owner_key,
            ephemeral_key: owner_key,
            view_tag: 0,
            payload: vec![0u8; PAYLOAD_LEN],
            recovery_commitment: [0u8; 32],
        };
        let entry = UtxoEntry {
            output_hash: output.metadata_hash(),
            owner_key,
            recovery_commitment: [0u8; 32],
            height: 1,
            coinbase: false,
        };
        let _ = utxo_leaf(&commitment, &entry);
        let coin = Spendable {
            commitment,
            value,
            blinding,
            owner_secret,
        };

        let migration = migrate(&me, std::slice::from_ref(&coin), &mut rng).expect("migrate");
        // The legacy half: one output, the burn, worth the whole input.
        assert_eq!(
            migration.burn_tx.body.outputs.len(),
            1,
            "no change: a full-UTXO burn"
        );
        let burn_output = &migration.burn_tx.body.outputs[0].outputs[0];
        assert!(
            midwimble::core::lact::burn::is_burn_marked(burn_output),
            "the output is a burn"
        );
        assert_eq!(
            midwimble::core::lact::burn::BurnNote::parse(&burn_output.payload),
            Some(migration.note),
            "and it carries the note we built"
        );
        assert_eq!(migration.note.value, value);
        assert_eq!(
            migration.note.recipient,
            BurnNote::recipient_of(&me.address()),
            "the burn names our own address"
        );

        // The PQ half: a mint of the same value, naming that burn's commitment.
        assert_eq!(migration.mint.kind, LactKind::Mint);
        assert_eq!(migration.mint.header.v_in, value);
        assert_eq!(migration.mint.header.v_out, value);
        let ticket = migration.mint.mint_ticket().expect("a ticket");
        assert_eq!(ticket.burn, burn_output.commitment);
        assert_eq!(ticket.recipient, migration.note.recipient);
    }

    /// A wallet file written before the PQ fields existed loads cleanly, and PQ
    /// coins survive a save and a reload with their openings intact.
    #[test]
    fn a_legacy_wallet_file_loads_and_pq_coins_survive_a_reload() {
        // The shape of a file written before this pass: no `pq_coins`, no
        // `pq_scanned_height`. `serde(default)` is what makes it load.
        let legacy = serde_json::json!({ "coins": [], "pending": [] });
        let mut data: WalletData =
            serde_json::from_value(legacy).expect("a legacy wallet file loads");
        let state = PqState::load(&data).expect("a legacy file has no PQ state");
        assert!(state.coins.is_empty(), "no coins to find");
        assert_eq!(state.scanned_height, 0, "and it has never scanned");
        assert_eq!(state.balance(), 0);

        // Now find one, persist it, and reload.
        let mut rng = TestRng { state: 9_201 };
        let ctx = context();
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let (coin, opening) = Coin::create(&ctx, 123_000, &mut rng).expect("coin");
        let mint = LactTx::coinbase(
            &ctx,
            123_000,
            &PayRef {
                coin: &coin,
                opening: &opening,
                to: &me.address(),
            },
            &mut rng,
        )
        .expect("coinbase");
        let batch = LactBatch {
            batch: Batch::genesis().clone(),
            txs: vec![mint],
        };
        let state = PqState {
            coins: scan_batch(&me, &batch, 7).expect("scan"),
            scanned_height: 8,
        };
        assert_eq!(state.balance(), 123_000);
        state.save(&mut data);

        let json = serde_json::to_vec(&data).expect("serialize");
        let reloaded: WalletData = serde_json::from_slice(&json).expect("reload");
        let again = PqState::load(&reloaded).expect("PQ state loads");
        assert_eq!(again.scanned_height, 8, "the watermark survives");
        assert_eq!(again.coins.len(), 1);
        assert_eq!(again.coins[0].outpoint, state.coins[0].outpoint);
        assert_eq!(again.coins[0].value, state.coins[0].value);
        assert_eq!(
            again.coins[0].commitment, state.coins[0].commitment,
            "the commitment rows survive"
        );
        assert_eq!(
            again.coins[0].opening.mask, state.coins[0].opening.mask,
            "and so does the opening the spend needs"
        );
    }

    /// A sync pass walks a range of payloads, counts what it finds, advances the
    /// watermark, and prunes what the chain no longer holds.
    #[test]
    fn a_sync_pass_scans_a_range_and_prunes_what_was_spent() {
        let mut rng = TestRng { state: 9_202 };
        let ctx = context();
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let stranger = PqIdentity::from_wallet_seed(&[5u8; 32]);

        // Three heights: nothing, a coin for us, a coin for someone else.
        let (coin, opening) = Coin::create(&ctx, 640_000, &mut rng).expect("coin");
        let mine = LactTx::coinbase(
            &ctx,
            640_000,
            &PayRef {
                coin: &coin,
                opening: &opening,
                to: &me.address(),
            },
            &mut rng,
        )
        .expect("coinbase");
        let (their_coin, their_opening) = Coin::create(&ctx, 90_000, &mut rng).expect("coin");
        let theirs = LactTx::coinbase(
            &ctx,
            90_000,
            &PayRef {
                coin: &their_coin,
                opening: &their_opening,
                to: &stranger.address(),
            },
            &mut rng,
        )
        .expect("coinbase");
        let ours_block = LactBatch {
            batch: Batch::genesis().clone(),
            txs: vec![mine.clone()],
        };
        let theirs_block = LactBatch {
            batch: Batch::genesis().clone(),
            txs: vec![theirs],
        };

        let mut set = LactUtxoSet::new(ctx.clone());
        set.validate_and_apply(&mine).expect("the mint lands in the set");

        let mut state = PqState::default();
        let report = sync_into(&me, &mut state, &set, 3, |from, count| {
            assert_eq!(from, 0, "the pass starts at the watermark");
            assert_eq!(count, 3);
            Ok(vec![None, Some(ours_block.clone()), Some(theirs_block)])
        })
        .expect("sync");

        assert_eq!((report.from, report.to), (0, 3));
        assert_eq!(report.found, 1, "only our coin is ours");
        assert_eq!(state.balance(), 640_000);
        assert_eq!(state.coin_count(), 1);
        assert_eq!(state.scanned_height, 3, "the watermark advanced");

        // The next pass starts where the last one stopped.
        let report = sync_into(&me, &mut state, &set, 1, |from, count| {
            assert_eq!((from, count), (3, 1));
            Ok(vec![None])
        })
        .expect("sync");
        assert_eq!(report.found, 0);
        assert_eq!(state.scanned_height, 4);

        // Once the chain no longer holds the coin, the wallet stops offering it.
        let empty = LactUtxoSet::new(ctx.clone());
        let report = sync_into(&me, &mut state, &empty, 1, |_, _| Ok(vec![None]))
            .expect("sync");
        assert_eq!(report.pruned, 1, "the spent coin is dropped");
        assert_eq!(state.balance(), 0);
        assert_eq!(state.coin_count(), 0);
    }

    /// Only our own transactions that the pool still holds count as pending.
    #[test]
    fn own_pending_tracks_the_pool() {
        let a = [1u8; 32];
        let b = [2u8; 32];
        let c = [3u8; 32];
        // Two of ours in the pool, one already gone; and a stranger's id in the
        // pool that is not ours to report.
        assert_eq!(retain_pending(&[a, b], &[a, b, c]), vec![a, b]);
        assert_eq!(retain_pending(&[a, b], &[b]), vec![b], "mined or evicted drops out");
        assert_eq!(retain_pending(&[a, a, b], &[a, b]), vec![a, b], "no duplicates");
        assert!(retain_pending(&[], &[a]).is_empty(), "nothing of ours");
        assert!(retain_pending(&[a], &[]).is_empty(), "an empty pool settles everything");
    }

    /// A wallet coin migrates into a pair the node's own admission check accepts:
    /// the submission path, judged by the rule it will be judged by.
    #[test]
    fn a_wallet_coin_migrates_into_a_pair_the_node_accepts() {
        use midwimble::core::lact::migration::{check_bundle, MigrationBundle};
        use midwimble::core::turnstile::Turnstile;
        use midwimble::core::types::State;

        let mut rng = TestRng { state: 9_301 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());

        // A legacy coin in a chain that holds it, shaped the way a wallet's
        // account records one.
        let blinding = random_scalar();
        let owner_secret = random_scalar();
        let value = 750_000u64;
        let commitment = compress(&commit(value, &blinding));
        let owner_key = compress(&curve25519_dalek::ristretto::RistrettoPoint::mul_base(
            &owner_secret,
        ));
        let output = midwimble::core::mw::transaction::Output {
            commitment,
            owner_key,
            ephemeral_key: owner_key,
            view_tag: 0,
            payload: vec![0u8; PAYLOAD_LEN],
            recovery_commitment: [0u8; 32],
        };
        let entry = UtxoEntry {
            output_hash: output.metadata_hash(),
            owner_key,
            recovery_commitment: [0u8; 32],
            height: 1,
            coinbase: false,
        };
        let mut state = State::genesis();
        state.utxo_set.insert(utxo_leaf(&commitment, &entry), true);
        state.utxos.insert(commitment, entry);
        state.height = 1;

        let coin = Spendable {
            commitment,
            value,
            blinding,
            owner_secret,
        };
        let migration = migrate(&me, std::slice::from_ref(&coin), &mut rng).expect("migrate");

        // What the wallet would hand the node, judged by the node's rule.
        let bundle = MigrationBundle {
            burn: migration.burn_tx,
            mint: migration.mint,
        };
        check_bundle(&bundle, &state, &Turnstile::default())
            .expect("the node accepts the pair a wallet builds");
        // And the burn it names is the one the mint can be found by.
        let burn = bundle.burn_commitment().expect("burn commitment");
        assert_eq!(bundle.value().expect("value"), value);
        assert_ne!(burn, [0u8; 32]);
    }
}



#[cfg(test)]
mod split_migration_tests {
    use super::*;
    use curve25519_dalek::scalar::Scalar;

    fn coin(value: u64) -> Spendable {
        Spendable {
            commitment: [7; 32],
            value,
            blinding: Scalar::from(11u64),
            owner_secret: Scalar::from(13u64),
        }
    }

    fn values(coins: &[Spendable]) -> Vec<u64> {
        coins.iter().map(|c| c.value).collect()
    }

    /// The halves must land in the fields their names promise. `partition`
    /// returns `(matching, non-matching)`, and a positional destructuring of it
    /// is exactly how the reversed version shipped.
    #[test]
    fn one_coin_over_the_cap_is_skipped_and_the_rest_stays_eligible() {
        let cap = crate::MIGRATION_CAP;
        let part = split_migration(vec![coin(5), coin(cap), coin(cap + 1)]);
        assert_eq!(values(&part.eligible), vec![5, cap], "at the cap, a coin still moves");
        assert_eq!(values(&part.skipped), vec![cap + 1]);
        // What the service hands on is what a migration accepts.
        let bundles = migration_bundles(&part.eligible).expect("the eligible half migrates");
        assert_eq!(bundles.iter().flatten().count(), 2);
        assert!(bundles.iter().all(|b| b.iter().map(|c| c.value).sum::<u64>() <= cap));
    }

    /// A wallet with nothing oversized: everything is eligible and nothing is
    /// skipped, which is the ordinary case and must not be inverted either.
    #[test]
    fn an_all_eligible_wallet_skips_nothing() {
        let cap = crate::MIGRATION_CAP;
        let part = split_migration(vec![coin(1), coin(cap / 2), coin(cap)]);
        assert_eq!(values(&part.eligible), vec![1, cap / 2, cap]);
        assert!(part.skipped.is_empty());
        assert!(!part.eligible.is_empty());
        assert!(migration_bundles(&part.eligible).is_ok());
    }

    /// With every coin over the cap there is nothing to move: the service's
    /// error path, and the half it would have passed on is empty.
    #[test]
    fn every_coin_over_the_cap_leaves_nothing_eligible() {
        let cap = crate::MIGRATION_CAP;
        let part = split_migration(vec![coin(cap + 1), coin(cap + 99)]);
        assert!(part.eligible.is_empty());
        assert_eq!(values(&part.skipped), vec![cap + 1, cap + 99]);
        assert_eq!(part.skipped.iter().map(|c| c.value).sum::<u64>(), 2 * cap + 100);
    }
}
