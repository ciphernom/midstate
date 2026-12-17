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
use midstate::wallet::{PqCoinRecord, PqEventRecord, WalletData};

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

/// A coin the scan found, with the transaction that created it.
///
/// [`PqCoin`] alone cannot say what the transaction was (a coinbase, a mint, a
/// transfer), and the wallet's history needs that to label a reward apart from
/// a migration. Keeping the pair here rather than widening `PqCoin` leaves the
/// spending path — which only cares about value and opening — untouched.
pub struct ScannedCoin {
    pub coin: PqCoin,
    /// The PQ transaction id that created it.
    pub tx: [u8; 32],
    pub kind: LactKind,
}

/// Every output in `batch` that is ours, at `height`, with its transaction.
///
/// # Postconditions
/// - `Ok(coins)` with one entry per output of `batch` that opens under
///   `identity.scan_key()`, each carrying the outpoint the set stores it under.
/// - An output that does not open is someone else's, and is skipped silently —
///   that is the whole point of a sealed opening: it is not an oracle.
pub fn scan_batch_detailed(
    identity: &PqIdentity,
    batch: &LactBatch,
    height: u64,
) -> Result<Vec<ScannedCoin>> {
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
            found.push(ScannedCoin {
                coin: PqCoin {
                    outpoint: output_outpoint(&txid, index),
                    value,
                    commitment: output.coin.u.clone(),
                    opening,
                    height,
                },
                tx: txid,
                kind: tx.kind,
            });
        }
    }
    Ok(found)
}

/// [`scan_batch_detailed`] without the transaction, for callers that only want
/// the coins.
pub fn scan_batch(identity: &PqIdentity, batch: &LactBatch, height: u64) -> Result<Vec<PqCoin>> {
    Ok(scan_batch_detailed(identity, batch, height)?
        .into_iter()
        .map(|s| s.coin)
        .collect())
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

/// How many coins one LACT+ transaction may spend.
///
/// Mirrors midwimble's `core::lact::tx::MAX_TX_INPUTS`, which is
/// `header::MAX_ADDITIONS`: two slots per side. A wallet holding more has to
/// merge coins ([`consolidation_pairs`]) or send over several transactions —
/// there is no shape that carries three inputs.
pub const MAX_TX_COINS: usize = 2;

/// How many merge transactions one consolidation round submits.
///
/// Each 2-in/1-out merge is 95,321 bytes, so four are 381,284 — inside
/// midwimble's 400,000-byte block budget *and* its four-transaction limit
/// (`MAX_LACT_TXS_PER_BLOCK`). A round is therefore shaped to fit one block
/// without crowding it out of PQ capacity.
pub const CONSOLIDATE_TXS_PER_BATCH: usize = 4;

/// The most one transaction can move out of `coins`: its two largest.
///
/// This is the single-transaction ceiling a send has to respect, fee included.
/// It is below [`balance`] whenever the value is spread over more than two
/// coins, which is why the Desktop shows both figures and offers Consolidate.
pub fn max_single_send(coins: &[&PqCoin]) -> u64 {
    let mut values: Vec<u64> = coins.iter().map(|c| c.value).collect();
    values.sort_unstable_by(|a, b| b.cmp(a));
    values
        .iter()
        .take(MAX_TX_COINS)
        .fold(0u64, |acc, v| acc.saturating_add(*v))
}

/// The coins that can be spent right now: the chain still holds them, and no
/// pending transaction of ours has claimed them.
///
/// `pinned` is [`PqState::pinned`]. A coin a pending send or consolidation
/// already spends is not available: midwimble's pool refuses a second spend of
/// the same outpoint (`check_unspent_and_bound` reads the confirmed set), so
/// offering it again would build a transaction that cannot be admitted.
pub fn available<'a>(
    coins: &'a [PqCoin],
    set: &LactUtxoSet,
    pinned: &[[u8; 32]],
) -> Vec<&'a PqCoin> {
    coins
        .iter()
        .filter(|c| set.iter().any(|(outpoint, _)| *outpoint == c.outpoint))
        .filter(|c| !pinned.contains(&c.outpoint))
        .collect()
}

/// A chosen spend: which coins, what they are worth, and what comes back.
///
/// `Debug` is not derived: [`PqCoin`] holds an `Opening`, which zeroizes on
/// drop and deliberately cannot be cloned or printed.
#[derive(Clone)]
pub struct Plan<'a> {
    /// One or two coins, in the order the transaction will spend them.
    pub coins: Vec<&'a PqCoin>,
    /// What the recipient is paid.
    pub amount: u64,
    /// What the miner is paid.
    pub fee: u64,
    /// What returns to this wallet; `0` means no change output.
    pub change: u64,
}

impl Plan<'_> {
    /// What the inputs total.
    pub fn spent(&self) -> u64 {
        self.coins.iter().map(|c| c.value).sum()
    }

    /// How many outputs the transaction carries: payment, change, fee coin.
    pub fn outputs(&self) -> usize {
        1 + usize::from(self.change > 0) + usize::from(self.fee > 0)
    }
}

/// Chooses the coins for `need`, the way midwimble's `LactWallet::select` does.
///
/// # Postconditions
/// - With `fee == 0`: the smallest single coin worth at least `need`, else the
///   cheapest pair that covers it. Anything over `need` is change, which the
///   caller pays back to the wallet's own address.
/// - With a fee: only an **exact** match, because a fee is a public output and
///   a fee-paying transfer has one slot for the payment and one for the fee
///   coin — there is no third slot for change.
/// - `None` when no shape fits; [`plan`] turns that into the reason.
pub fn select<'a>(coins: &[&'a PqCoin], need: u64, fee: u64) -> Option<Vec<&'a PqCoin>> {
    let mut sorted: Vec<&PqCoin> = coins.to_vec();
    sorted.sort_by_key(|c| (c.value, c.outpoint));

    if fee == 0 {
        if let Some(one) = sorted.iter().find(|c| c.value >= need) {
            return Some(vec![*one]);
        }
    } else if let Some(one) = sorted.iter().find(|c| c.value == need) {
        return Some(vec![*one]);
    }

    // The cheapest pair that works. `sorted` is ascending, so the first pair
    // (walking the smaller coin outward) that covers `need` is the cheapest by
    // its larger member; a strict `<` keeps the first found.
    let mut best: Option<(u64, usize, usize)> = None;
    for i in 0..sorted.len() {
        for j in (i + 1)..sorted.len() {
            let Some(sum) = sorted[i].value.checked_add(sorted[j].value) else {
                continue;
            };
            let fits = if fee == 0 { sum >= need } else { sum == need };
            if fits && best.is_none_or(|(b, _, _)| sum < b) {
                best = Some((sum, i, j));
            }
        }
    }
    best.map(|(_, i, j)| vec![sorted[i], sorted[j]])
}

/// Plans a transfer: which coins, what the payment and fee are, and the change.
///
/// # Postconditions
/// - `Ok(plan)` whose `change` is `spent() - amount - fee`, and whose shape is
///   at most two inputs and two outputs.
/// - `Err` with the reason and the number that fixes it when no shape fits:
///   the payment is over one transaction's ceiling ([`max_single_send`]), or a
///   fee would need a third output for change.
pub fn plan<'a>(coins: &[&'a PqCoin], amount: u64, fee: u64) -> Result<Plan<'a>> {
    if amount == 0 {
        bail!("a PQ payment needs an amount above zero");
    }
    let need = amount
        .checked_add(fee)
        .ok_or_else(|| anyhow!("amount plus fee overflows"))?;
    if coins.is_empty() {
        bail!("no PQ coins to spend: migrate legacy MDW first, or wait for a block to confirm one");
    }
    let ceiling = max_single_send(coins);
    if need > ceiling {
        bail!(
            "{} plus a {} fee is {}, and one PQ transaction can spend at most {} — the two \
             largest of your {} coin(s). Your coins are spread over more than two, so consolidate \
             them first, then send.",
            midwimble::core::types::format_amount(amount),
            midwimble::core::types::format_amount(fee),
            midwimble::core::types::format_amount(need),
            midwimble::core::types::format_amount(ceiling),
            coins.len()
        );
    }
    let chosen = select(coins, need, fee).ok_or_else(|| {
        // `fee == 0` always finds a pair when `need <= ceiling`, so this is the
        // fee-and-change case: the slots are the payment and the fee coin.
        anyhow!(
            "a PQ transfer with a fee has two output slots — the payment and the fee coin — so it \
             cannot also return change. {} plus a {} fee is {}, and no coin or pair of yours \
             totals exactly that. Set the fee to 0: the change then comes back to you in the same \
             transaction.",
            midwimble::core::types::format_amount(amount),
            midwimble::core::types::format_amount(fee),
            midwimble::core::types::format_amount(need)
        )
    })?;
    let spent: u64 = chosen
        .iter()
        .try_fold(0u64, |acc, c| acc.checked_add(c.value))
        .ok_or_else(|| anyhow!("input total overflows"))?;
    let change = spent - need;
    let planned = Plan {
        coins: chosen,
        amount,
        fee,
        change,
    };
    if planned.outputs() > 2 {
        // Structurally impossible: a fee with change is refused by `select`.
        bail!("a PQ transfer would need {} output slots", planned.outputs());
    }
    Ok(planned)
}

/// Builds, signs and verifies the transaction a [`Plan`] describes.
///
/// # Postconditions
/// - One payment output of `plan.amount` to `to`, one change output of
///   `plan.change` to this wallet's own address when it is nonzero, and the
///   fee coin `LactTx::transfer` adds for a nonzero fee.
/// - Every input is signed by this wallet's spend key, and `verify` accepts the
///   result before it is handed to the node.
pub fn transfer_planned(
    identity: &PqIdentity,
    plan: &Plan<'_>,
    to: &PqAddress,
    rng: &mut impl RngCore,
) -> Result<LactTx> {
    let ctx = context();
    let spend_pk = identity.spend_pk();
    let spends: Vec<SpendRef<'_>> = plan
        .coins
        .iter()
        .map(|c| SpendRef {
            outpoint: c.outpoint,
            u: &c.commitment,
            value: c.value,
            mask: &c.opening.mask,
            spend_pk: &spend_pk,
        })
        .collect();
    let (pay_coin, pay_opening) =
        Coin::create(&ctx, plan.amount, rng).map_err(|e| anyhow!("coin: {e}"))?;
    // A fresh blinding and a fresh ML-KEM encapsulation per output: change paid
    // to our own address is a new coin, not a re-used one.
    let change = if plan.change > 0 {
        let (coin, opening) =
            Coin::create(&ctx, plan.change, rng).map_err(|e| anyhow!("change coin: {e}"))?;
        Some((coin, opening))
    } else {
        None
    };
    let own = identity.address();
    let mut pays: Vec<PayRef<'_>> = vec![PayRef {
        coin: &pay_coin,
        opening: &pay_opening,
        to,
    }];
    if let Some((coin, opening)) = &change {
        pays.push(PayRef {
            coin,
            opening,
            to: &own,
        });
    }
    let mut tx = LactTx::transfer(&ctx, &spends, &pays, plan.fee, rng)
        .map_err(|e| anyhow!("transfer: {e}"))?;
    tx.sign(&identity.spend_key())
        .map_err(|e| anyhow!("signing the transfer: {e}"))?;
    tx.verify(&ctx)
        .map_err(|e| anyhow!("the transfer does not verify: {e}"))?;
    Ok(tx)
}

/// Builds a transfer paying `to`, choosing the coins and paying change.
///
/// # Postconditions
/// - The same as [`transfer_planned`] over [`plan`]'s choice from `coins`.
/// - `Err` if no single-transaction shape fits; the message says which number
///   does not fit and what to do about it.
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
pub fn transfer_refs(
    identity: &PqIdentity,
    coins: &[&PqCoin],
    to: &PqAddress,
    amount: u64,
    fee: u64,
    rng: &mut impl RngCore,
) -> Result<LactTx> {
    let planned = plan(coins, amount, fee)?;
    transfer_planned(identity, &planned, to, rng)
}

/// Pairs coins for a consolidation round, smallest first.
///
/// # Postconditions
/// - At most [`CONSOLIDATE_TXS_PER_BATCH`] pairs of exactly two coins each; an
///   odd coin out is left for the next round.
/// - Deterministic in `(value, outpoint)`, so two clicks without a block in
///   between pick the same coins — and the second finds them pinned (see
///   [`available`]) rather than building a conflicting spend.
pub fn consolidation_pairs<'a>(coins: &[&'a PqCoin]) -> Vec<Vec<&'a PqCoin>> {
    let mut sorted: Vec<&PqCoin> = coins.to_vec();
    sorted.sort_by_key(|c| (c.value, c.outpoint));
    sorted
        .chunks(2)
        .filter(|pair| pair.len() == 2)
        .take(CONSOLIDATE_TXS_PER_BATCH)
        .map(|pair| pair.to_vec())
        .collect()
}

/// Merges `pair` into one coin of its total, paid to this wallet at `fee = 0`.
///
/// A 2-in/1-out transfer: 95,321 bytes, one output slot used, so no fee can be
/// paid in the same transaction. The merged coin arrives in the block that
/// takes it and is then spendable like any other.
///
/// # Postconditions
/// - `Ok(tx)` with exactly two inputs and one output to this wallet's address,
///   signed and verified.
/// - `Err` if `pair` is not two coins, or the transfer does not build.
pub fn merge(identity: &PqIdentity, pair: &[&PqCoin], rng: &mut impl RngCore) -> Result<LactTx> {
    if pair.len() != 2 {
        bail!("a merge joins exactly two coins, not {}", pair.len());
    }
    let total = pair
        .iter()
        .try_fold(0u64, |acc, c| acc.checked_add(c.value))
        .ok_or_else(|| anyhow!("merge total overflows"))?;
    let ctx = context();
    let spend_pk = identity.spend_pk();
    let spends: Vec<SpendRef<'_>> = pair
        .iter()
        .map(|c| SpendRef {
            outpoint: c.outpoint,
            u: &c.commitment,
            value: c.value,
            mask: &c.opening.mask,
            spend_pk: &spend_pk,
        })
        .collect();
    let (coin, opening) = Coin::create(&ctx, total, rng).map_err(|e| anyhow!("coin: {e}"))?;
    let own = identity.address();
    let pays = [PayRef {
        coin: &coin,
        opening: &opening,
        to: &own,
    }];
    let mut tx =
        LactTx::transfer(&ctx, &spends, &pays, 0, rng).map_err(|e| anyhow!("merge: {e}"))?;
    tx.sign(&identity.spend_key())
        .map_err(|e| anyhow!("signing the merge: {e}"))?;
    tx.verify(&ctx)
        .map_err(|e| anyhow!("the merge does not verify: {e}"))?;
    if tx.outputs.len() != 1 {
        bail!("a merge writes one output, not {}", tx.outputs.len());
    }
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
/// groups of at most the per-block burn cap in force at `height`
/// ([`crate::migration_cap`]: 100 MDW below block 105,000, 1,000 MDW from it).
///
/// A burn keeps no change and each bundle needs its own block, so the packing is
/// the whole of the split. `height` is the block that would carry the migration —
/// the node's next block — and it decides the cap as well as explaining a
/// refusal, so a coin can be over the cap today and inside it after the raise
/// without either answer being wrong.
pub fn migration_bundles(spend: &[Spendable], height: u64) -> Result<Vec<Vec<Spendable>>> {
    midwimble::wallet::pq::migration_chunks(spend, height)
}

/// A spendable set split for one migration: what a block can burn now, what a
/// later block will be able to burn, and what no block can ever burn.
///
/// Named fields rather than a tuple on purpose. `Iterator::partition` returns
/// `(matching, non-matching)`, and destructuring that positionally is how the
/// first cut of this shipped with the halves swapped: it skipped every coin that
/// could move and tried to move only the ones that cannot. A caller cannot now
/// pick the wrong field by position — and there are three fields, so a positional
/// reading would not compile either.
pub struct MigrationPartition {
    /// Coins a block may burn at this height: at most [`crate::migration_cap`]
    /// each, so [`migration_bundles`] accepts them.
    pub eligible: Vec<Spendable>,
    /// Coins over today's cap but inside the one the raise brings: a block at
    /// [`crate::H_BURN_CAP_RAISE`] can burn these, so they are not stranded —
    /// they are not yet movable. Empty at or after the raise.
    pub waiting: Vec<Spendable>,
    /// Coins over every cap the schedule reaches: a legacy output is spent whole
    /// and keeps no change, so these are unmigratable by construction — and
    /// after `H_PQ` unsplittable, since every legacy output must be a burn.
    pub skipped: Vec<Spendable>,
}

/// Splits a spendable set into what a block at `height` can burn, what the raise
/// at [`crate::H_BURN_CAP_RAISE`] will make burnable, and what no block can burn,
/// so a single oversized coin cannot strand the rest.
///
/// The middle class exists because the cap moves. Reporting a 105.999975 MDW coin
/// as stranded was true below block 105,000 and false from it: the coin the raise
/// was made for is exactly this one. "Waiting" names the block that changes the
/// answer, and is empty once it has passed.
///
/// # Postconditions
/// - Every coin in [`MigrationPartition::eligible`] is `<= migration_cap(height)`,
///   so [`migration_bundles`] accepts it; every coin in
///   [`MigrationPartition::waiting`] is over that and `<=` the cap at the raise;
///   every coin in [`MigrationPartition::skipped`] is over both.
/// - All three keep the order they came in.
pub fn split_migration(spend: Vec<Spendable>, height: u64) -> MigrationPartition {
    let cap = crate::migration_cap(height);
    // The cap the schedule reaches next, or this one if it has already: the
    // raise is the only step the schedule has left before the seal.
    let later = if height < crate::H_BURN_CAP_RAISE {
        crate::migration_cap(crate::H_BURN_CAP_RAISE)
    } else {
        cap
    };
    let mut part = MigrationPartition { eligible: Vec::new(), waiting: Vec::new(), skipped: Vec::new() };
    for coin in spend {
        if coin.value <= cap {
            part.eligible.push(coin);
        } else if coin.value <= later {
            part.waiting.push(coin);
        } else {
            part.skipped.push(coin);
        }
    }
    part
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

/// What one PQ ledger entry is.
///
/// The four ways value appears in or leaves this wallet's PQ half. `Mined` and
/// `Migrated` are both incoming, but they are not the same story: a mined coin
/// is new subsidy, a migrated one is legacy value that came through the
/// turnstile. The History tab labels them apart for that reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PqKind {
    /// A PQ coinbase reward.
    Mined,
    /// A turnstile mint: legacy value burned and re-minted at our address.
    Migrated,
    /// A PQ transfer that paid us.
    Received,
    /// A PQ transfer we sent.
    Sent,
    /// A transfer we made to ourselves: a consolidation, or the change half of
    /// a send. Internal — it moves no value in or out, so it is not shown as a
    /// payment in the history and does not count as income.
    Consolidated,
}

impl PqKind {
    pub fn as_str(self) -> &'static str {
        match self {
            PqKind::Mined => "mined",
            PqKind::Migrated => "migrated",
            PqKind::Received => "received",
            PqKind::Sent => "sent",
            PqKind::Consolidated => "consolidated",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "mined" => Some(PqKind::Mined),
            "migrated" => Some(PqKind::Migrated),
            "received" => Some(PqKind::Received),
            "sent" => Some(PqKind::Sent),
            "consolidated" => Some(PqKind::Consolidated),
            _ => None,
        }
    }

    /// Whether the entry brought new value in, as the history filters ask.
    ///
    /// A consolidation is neither: it re-arranges value the wallet already had.
    pub fn incoming(self) -> bool {
        matches!(self, PqKind::Mined | PqKind::Migrated | PqKind::Received)
    }

    /// The kind a ledger transaction is, when its output opened to us.
    fn of_tx(kind: LactKind) -> Self {
        match kind {
            LactKind::Coinbase => PqKind::Mined,
            LactKind::Mint => PqKind::Migrated,
            LactKind::Transfer => PqKind::Received,
        }
    }
}

/// Where a PQ ledger entry stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PqStatus {
    /// Submitted to the pool, not seen in a block yet.
    Pending,
    /// In a block.
    Confirmed,
    /// Left the pool without ever appearing in a block we scanned.
    Failed,
}

impl PqStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            PqStatus::Pending => "pending",
            PqStatus::Confirmed => "confirmed",
            PqStatus::Failed => "failed",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "pending" => Some(PqStatus::Pending),
            "confirmed" => Some(PqStatus::Confirmed),
            "failed" => Some(PqStatus::Failed),
            _ => None,
        }
    }
}

/// One entry of the wallet's PQ ledger history.
///
/// Persisted with the wallet (`PqEventRecord`) because a spent coin is pruned
/// from [`PqState::coins`] and the payment it made would otherwise vanish from
/// the wallet's record. The transaction id is the key that settles a pending
/// entry: the scan sees that id in a block and fills in the height and time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PqEvent {
    pub id: [u8; 32],
    pub kind: PqKind,
    pub amount: u64,
    pub fee: u64,
    /// The block that holds it; 0 while pending.
    pub height: u64,
    /// That block's timestamp; 0 while pending.
    pub time: u64,
    /// Who a send paid, empty otherwise.
    pub to: String,
    /// Our output's outpoint, for an entry that created one.
    pub outpoint: [u8; 32],
    /// The coins a pending entry spends. Empty for an entry the scan found.
    pub spends: Vec<[u8; 32]>,
    pub status: PqStatus,
}

impl PqEvent {
    /// A send this wallet submitted: pending until a block holds it.
    ///
    /// `spends` is the outpoint of every input, so a second send cannot offer a
    /// coin the pool has already claimed.
    pub fn pending_send(
        id: [u8; 32],
        amount: u64,
        fee: u64,
        to: String,
        spends: Vec<[u8; 32]>,
        time: u64,
    ) -> Self {
        PqEvent {
            id,
            kind: PqKind::Sent,
            amount,
            fee,
            height: 0,
            time,
            to,
            outpoint: [0u8; 32],
            spends,
            status: PqStatus::Pending,
        }
    }

    /// A consolidation this wallet submitted: a self-transfer that merges two
    /// coins into one. Internal, so it is tracked for its inputs and settlement
    /// but not shown as a payment.
    pub fn pending_consolidation(
        id: [u8; 32],
        amount: u64,
        spends: Vec<[u8; 32]>,
        time: u64,
    ) -> Self {
        PqEvent {
            id,
            kind: PqKind::Consolidated,
            amount,
            fee: 0,
            height: 0,
            time,
            to: String::new(),
            outpoint: [0u8; 32],
            spends,
            status: PqStatus::Pending,
        }
    }

    /// A migration this wallet queued: the mint id is the transaction id.
    pub fn pending_migration(id: [u8; 32], amount: u64, time: u64) -> Self {
        PqEvent {
            id,
            kind: PqKind::Migrated,
            amount,
            fee: 0,
            height: 0,
            time,
            to: String::new(),
            outpoint: [0u8; 32],
            spends: Vec::new(),
            status: PqStatus::Pending,
        }
    }

    /// A coin the scan found, already in a block.
    fn found(id: [u8; 32], kind: PqKind, coin: &PqCoin, time: u64) -> Self {
        PqEvent {
            id,
            kind,
            amount: coin.value,
            fee: 0,
            height: coin.height,
            time,
            to: String::new(),
            outpoint: coin.outpoint,
            spends: Vec::new(),
            status: PqStatus::Confirmed,
        }
    }

    /// Marks the entry mined in `height` at `time`.
    fn confirm(&mut self, height: u64, time: u64) {
        if self.status == PqStatus::Pending {
            self.status = PqStatus::Confirmed;
            self.height = height;
            self.time = time;
        }
    }

    fn from_record(r: &PqEventRecord) -> Result<Self> {
        let kind = PqKind::from_str(&r.kind)
            .ok_or_else(|| anyhow!("PQ history entry {}: unknown kind {:?}", hex::encode(r.id), r.kind))?;
        let status = PqStatus::from_str(&r.status)
            .ok_or_else(|| anyhow!("PQ history entry {}: unknown status {:?}", hex::encode(r.id), r.status))?;
        Ok(PqEvent {
            id: r.id,
            kind,
            amount: r.amount,
            fee: r.fee,
            height: r.height,
            time: r.time,
            to: r.to.clone(),
            outpoint: r.outpoint,
            spends: r.spends.clone(),
            status,
        })
    }

    fn record(&self) -> PqEventRecord {
        PqEventRecord {
            id: self.id,
            kind: self.kind.as_str().into(),
            amount: self.amount,
            fee: self.fee,
            height: self.height,
            time: self.time,
            to: self.to.clone(),
            outpoint: self.outpoint,
            spends: self.spends.clone(),
            status: self.status.as_str().into(),
        }
    }
}

/// The most history entries a wallet keeps. Old confirmed entries fall off the
/// front; pending ones are never dropped, because a pending send is what the
/// balance and the UI still answer for.
pub const MAX_PQ_EVENTS: usize = 1_000;

/// The first height a fresh wallet scans.
///
/// PQ value cannot exist below `H_PQ` for any path this wallet offers: the PQ
/// coinbase is refused before activation, and a legacy burn is only legal as
/// part of a migration (a whole-UTXO spend into an unspendable output). A
/// wallet that has never scanned (`0`) therefore starts at the fork rather than
/// walking 87,000 empty payloads first — the crawl that left the panel reading
/// `Scanned 0 / 87,679` forever. A rescan the user starts explicitly may ask
/// for anything, `0` included: it stores `1`, which is below the fork and is
/// scanned like any other height.
pub fn scan_start(scanned_height: u64) -> u64 {
    if scanned_height == 0 {
        midstate::pool::MW_PQ_FROM
    } else {
        scanned_height
    }
}

/// What a wallet knows about the PQ ledger: the coins it found, what it did,
/// and how far it has looked.
///
/// This is the piece that lives in the wallet file. Holding it apart from the
/// identity is deliberate: the identity is derived and never stored, the coins
/// are found and cannot be re-derived without a rescan.
pub struct PqState {
    pub coins: Vec<PqCoin>,
    /// The wallet's own record of what moved. Persisted beside the coins.
    pub events: Vec<PqEvent>,
    /// Next height to scan. `0` for a wallet that has never synced; a rescan
    /// from the start sets `1`, so "never scanned" and "scan everything" are
    /// not the same number.
    pub scanned_height: u64,
}

impl Default for PqState {
    fn default() -> Self {
        PqState {
            coins: Vec::new(),
            events: Vec::new(),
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
    ///   wrong shape, or a history entry whose kind or status is unknown.
    ///   Refusing is right: a coin restored with a broken opening would be
    ///   offered for spending and then fail.
    pub fn load(data: &WalletData) -> Result<PqState> {
        let mut coins = Vec::with_capacity(data.pq_coins.len());
        for record in &data.pq_coins {
            coins.push(coin_from_record(record)?);
        }
        let mut events = Vec::with_capacity(data.pq_events.len());
        for record in &data.pq_events {
            events.push(PqEvent::from_record(record)?);
        }
        Ok(PqState {
            coins,
            events,
            scanned_height: data.pq_scanned_height,
        })
    }

    /// Writes this state back into the wallet's data, replacing what was there.
    ///
    /// # Postconditions
    /// - `data.pq_coins` holds one record per coin, `data.pq_events` one per
    ///   history entry, and `pq_scanned_height` is this state's. The caller
    ///   saves the wallet; this only fills it in.
    pub fn save(&self, data: &mut WalletData) {
        data.pq_coins = self.coins.iter().map(record_of).collect();
        data.pq_events = self.events.iter().map(PqEvent::record).collect();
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

    /// Value sent to the pool that no block has taken yet.
    pub fn pending_out(&self) -> u64 {
        self.events
            .iter()
            .filter(|e| e.kind == PqKind::Sent && e.status == PqStatus::Pending)
            .map(|e| e.amount)
            .sum()
    }

    /// Value queued for migration that has not been minted yet.
    pub fn migrating(&self) -> u64 {
        self.events
            .iter()
            .filter(|e| e.kind == PqKind::Migrated && e.status == PqStatus::Pending)
            .map(|e| e.amount)
            .sum()
    }

    /// The outpoints a pending transaction of ours has already claimed.
    ///
    /// A send or a consolidation that is still in the pool has spent its inputs
    /// as far as the wallet is concerned: offering them again would build a
    /// transaction the node refuses (`check_unspent_and_bound` reads the
    /// confirmed set). [`available`] subtracts these from the spendable coins.
    pub fn pinned(&self) -> Vec<[u8; 32]> {
        let mut out: Vec<[u8; 32]> = Vec::new();
        for event in self.events.iter().filter(|e| {
            e.status == PqStatus::Pending
                && matches!(e.kind, PqKind::Sent | PqKind::Consolidated)
        }) {
            for outpoint in &event.spends {
                if !out.contains(outpoint) {
                    out.push(*outpoint);
                }
            }
        }
        out
    }

    /// Adds a history entry and keeps the list bounded.
    ///
    /// Pending entries are always kept: a send waiting for a block is what the
    /// balance still answers for. Old confirmed entries fall off the front.
    pub fn record(&mut self, event: PqEvent) {
        self.events.push(event);
        while self.events.len() > MAX_PQ_EVENTS {
            let first_confirmed = self
                .events
                .iter()
                .position(|e| e.status != PqStatus::Pending);
            match first_confirmed {
                Some(i) => {
                    self.events.remove(i);
                }
                None => break,
            }
        }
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

/// Marks pending history entries failed when their transaction left the pool
/// without a block taking it.
///
/// # Postconditions
/// - Only runs when `caught_up` (the scan has reached the chain's tip): before
///   that, an entry missing from the pool may simply be mined in a block the
///   scan has not read yet, and calling it failed would be wrong.
/// - A pending entry whose id is not in `mempool` becomes [`PqStatus::Failed`].
/// - Returns whether anything changed, so the caller knows to save.
pub fn fail_absent(state: &mut PqState, mempool: &[[u8; 32]], caught_up: bool) -> bool {
    if !caught_up {
        return false;
    }
    let live: std::collections::HashSet<[u8; 32]> = mempool.iter().copied().collect();
    let mut changed = false;
    for event in state.events.iter_mut().filter(|e| e.status == PqStatus::Pending) {
        if !live.contains(&event.id) {
            event.status = PqStatus::Failed;
            changed = true;
        }
    }
    changed
}

/// What one pass of the PQ scanner did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TickReport {
    /// Whether the wallet must be saved: the watermark moved, a coin was found
    /// or pruned, or an entry changed state. **A pass that found nothing still
    /// has to drive a save when it advanced the watermark** — that was the
    /// `Scanned 0 / 87,679` bug.
    pub changed: bool,
    pub found: usize,
    pub pruned: usize,
    /// The watermark after the pass.
    pub scanned_to: u64,
    /// Whether the scan has reached `tip`.
    pub caught_up: bool,
}

/// One bounded scan pass over the payloads from the wallet's watermark.
///
/// `tip` is the height of the *next* block (midwimble's `/state.height`), so
/// the payloads to read are `from .. tip`. `fetch` must return exactly the
/// count it is asked for, `None` for a height that carried no payload.
///
/// # Postconditions
/// - `state.scanned_height` starts at [`scan_start`] of the stored watermark
///   and advances by the pass's range, whether or not the range held a coin.
/// - `*pending` keeps the ids `mempool` still holds (this wallet's own).
/// - Pending entries whose id left the pool are marked [`PqStatus::Failed`]
///   only when the scan has caught up; before that they may simply be mined in
///   a block the scan has not read.
/// - `changed` is true whenever anything above moved, which is exactly when
///   the caller must persist the wallet.
pub fn tick_once<F>(
    identity: &PqIdentity,
    state: &mut PqState,
    tip: u64,
    set: &LactUtxoSet,
    mempool: &[[u8; 32]],
    pending: &mut Vec<[u8; 32]>,
    fetch: F,
) -> Result<TickReport>
where
    F: FnOnce(u64, u32) -> Result<Vec<Option<LactBatch>>>,
{
    let from = scan_start(state.scanned_height);
    state.scanned_height = from;
    let mut out = TickReport {
        scanned_to: from,
        ..TickReport::default()
    };
    if from >= tip {
        out.changed = fail_absent(state, mempool, true);
        out.caught_up = true;
        *pending = retain_pending(pending, mempool);
        return Ok(out);
    }
    let count = (tip - from).min(midwimble::node::MAX_LACT_BLOCKS_PER_QUERY as u64) as u32;
    let report = sync_into(identity, state, set, count, fetch)?;
    let caught_up = state.scanned_height >= tip;
    let failed = fail_absent(state, mempool, caught_up);
    out.found = report.found;
    out.pruned = report.pruned;
    out.scanned_to = state.scanned_height;
    out.caught_up = caught_up;
    out.changed =
        report.found > 0 || report.pruned > 0 || failed || state.scanned_height != from;
    *pending = retain_pending(pending, mempool);
    Ok(out)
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
        let time = block.batch.timestamp;
        // Which of this block's transfers spend coins we already own. Such a
        // transaction paying one of our outputs is a self-transfer — a
        // consolidation, or the change half of a send whose pending entry was
        // lost — and calling it "received" would invent a payment that never
        // happened.
        let ours: std::collections::HashSet<[u8; 32]> =
            state.coins.iter().map(|c| c.outpoint).collect();
        let self_transfer: std::collections::HashSet<[u8; 32]> = block
            .txs
            .iter()
            .filter(|tx| {
                tx.kind == LactKind::Transfer
                    && tx.inputs.iter().any(|i| ours.contains(&i.outpoint))
            })
            .filter_map(|tx| tx.id().ok())
            .collect();
        for scanned in scan_batch_detailed(identity, &block, height)? {
            let coin = scanned.coin;
            // A pending entry of ours that this transaction settles takes the
            // block's height and time, and the outpoint when it created one:
            // a migration's mint is the same entry that was queued, not a
            // second row beside it.
            let mut settled_pending = false;
            {
                let settled = state
                    .events
                    .iter_mut()
                    .find(|e| e.id == scanned.tx && e.status == PqStatus::Pending);
                if let Some(event) = settled {
                    event.confirm(height, time);
                    event.outpoint = coin.outpoint;
                    settled_pending = true;
                }
            }
            let known = state.coins.iter().any(|c| c.outpoint == coin.outpoint);
            // One entry per output of ours. A transaction can only be repeated
            // across a reorg, and the outpoint is what makes the entry unique.
            let recorded = state.events.iter().any(|e| e.outpoint == coin.outpoint);
            if !recorded && !settled_pending {
                let kind = if self_transfer.contains(&scanned.tx) {
                    PqKind::Consolidated
                } else {
                    PqKind::of_tx(scanned.kind)
                };
                let event = PqEvent::found(scanned.tx, kind, &coin, time);
                state.record(event);
            }
            if !known {
                state.coins.push(coin);
                report.found += 1;
            }
        }
        // A send creates no output of ours, so it is settled by id alone.
        for tx in &block.txs {
            if let Ok(id) = tx.id() {
                for event in state
                    .events
                    .iter_mut()
                    .filter(|e| e.id == id && e.status == PqStatus::Pending)
                {
                    event.confirm(height, time);
                }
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

    /// A wallet file with nothing in it: the shape `serde` writes and an older
    /// file loads as.
    fn empty_wallet() -> WalletData {
        serde_json::from_value(serde_json::json!({ "coins": [], "pending": [] }))
            .expect("an empty wallet file")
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
        // Before `H_PQ` the cap is 100 MDW and a split is still possible, which
        // is the branch the refusal below has to name.
        let h = midwimble::core::turnstile::H_PQ - 1;
        let bundles = migration_bundles(&coins, h).expect("bundles");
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
        let err = migration_bundles(&[spendable(cap + 1)], h)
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
        let bundles = migration_bundles(&[spendable(cap / 2)], midwimble::core::turnstile::H_PQ)
            .expect("migration still builds at H_PQ");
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
        // And a payment below the coin's value is no longer refused: the rest
        // comes back as change, in the same transaction.
        let partial = transfer(&me, &coins, &stranger.address(), 100, 0, &mut rng)
            .expect("a partial send with change");
        partial.verify(&context()).expect("the partial send verifies");
        assert_eq!(partial.outputs.len(), 2, "payment and change");
    }

    /// `n` coins paid to this wallet, one coinbase each, so their outpoints
    /// differ and the scan finds them the way it finds mined rewards.
    fn owned(me: &PqIdentity, values: &[u64], rng: &mut TestRng) -> Vec<PqCoin> {
        let ctx = context();
        let address = me.address();
        let mut out = Vec::with_capacity(values.len());
        for value in values {
            let (coin, opening) = Coin::create(&ctx, *value, rng).expect("coin");
            let tx = LactTx::coinbase(
                &ctx,
                *value,
                &PayRef {
                    coin: &coin,
                    opening: &opening,
                    to: &address,
                },
                rng,
            )
            .expect("coinbase");
            let batch = LactBatch {
                batch: Batch::genesis().clone(),
                txs: vec![tx],
            };
            let mut found = scan_batch(me, &batch, 1).expect("scan");
            assert_eq!(found.len(), 1, "the reward is ours");
            out.push(found.remove(0));
        }
        out
    }

    /// The UTXO set a scan would leave: one entry per coin, keyed by outpoint.
    fn holding(me: &PqIdentity, coins: &[PqCoin]) -> LactUtxoSet {
        use midwimble::core::lact::ledger::LactUtxo;
        let mut set = LactUtxoSet::new(context());
        for c in coins {
            set.insert(
                c.outpoint,
                LactUtxo::new(c.commitment.clone(), me.spend_pk()).expect("utxo"),
            );
        }
        set
    }

    /// A payment smaller than the balance takes at most two coins and pays the
    /// difference back to this wallet — the shape the wallet used to refuse.
    #[test]
    fn a_partial_send_takes_two_coins_and_pays_change() {
        let mut rng = TestRng { state: 9_110 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let stranger = PqIdentity::from_wallet_seed(&[3u8; 32]);
        let coins = owned(&me, &[400_000, 300_000, 200_000, 100_000], &mut rng);
        let refs: Vec<&PqCoin> = coins.iter().collect();

        // The smallest single coin that covers the payment: 200,000, with the
        // remaining 80,000 as change.
        let one = plan(&refs, 120_000, 0).expect("a plan from one coin");
        assert_eq!(one.coins.len(), 1);
        assert_eq!(one.spent(), 200_000);
        assert_eq!(one.change, 80_000);
        assert_eq!(one.outputs(), 2, "payment and change");

        // Above every single coin, the cheapest covering pair: 300,000 + 400,000.
        let two = plan(&refs, 650_000, 0).expect("a plan from two coins");
        assert_eq!(two.coins.len(), 2);
        assert_eq!(two.spent(), 700_000);
        assert_eq!(two.change, 50_000);

        let tx = transfer_planned(&me, &two, &stranger.address(), &mut rng).expect("build");
        tx.verify(&context()).expect("verifies");
        assert_eq!(tx.inputs.len(), 2);
        assert_eq!(tx.outputs.len(), 2);
        assert!(tx.wire_len() <= 150_611, "{} bytes", tx.wire_len());

        // The change output is ours and the payment is the stranger's: one
        // output each, from the same transaction.
        let batch = LactBatch {
            batch: Batch::genesis().clone(),
            txs: vec![tx],
        };
        let mine = scan_batch(&me, &batch, 2).expect("our scan");
        assert_eq!(mine.len(), 1, "only the change is ours");
        assert_eq!(mine[0].value, 50_000);
        let theirs = scan_batch(&stranger, &batch, 2).expect("their scan");
        assert_eq!(theirs.len(), 1, "the payment is theirs");
        assert_eq!(theirs[0].value, 650_000);
    }

    /// A payment over the two largest coins is refused with the exact
    /// single-transaction ceiling, before anything is built with more inputs
    /// than the shape allows.
    #[test]
    fn a_payment_over_the_two_largest_coins_names_the_ceiling() {
        let mut rng = TestRng { state: 9_111 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let values = [900u64, 800, 700, 600, 500, 400, 300, 200, 100, 50];
        let coins = owned(&me, &values, &mut rng);
        let refs: Vec<&PqCoin> = coins.iter().collect();

        let ceiling = max_single_send(&refs);
        let balance: u64 = values.iter().sum();
        assert_eq!(ceiling, 1_700, "the two largest");
        assert!(ceiling < balance, "the balance is {balance}, larger than one send");

        let err = plan(&refs, 1_701, 0)
            .err()
            .expect("over the ceiling")
            .to_string();
        assert!(
            err.contains(&midwimble::core::types::format_amount(ceiling)),
            "it names the ceiling: {err}"
        );
        assert!(
            err.contains(&midwimble::core::types::format_amount(1_701)),
            "it names the payment: {err}"
        );
        assert!(err.contains("10 coin(s)"), "it names the count: {err}");
        assert!(err.contains("consolidate"), "it names the way out: {err}");
        assert!(
            !err.contains("too many inputs"),
            "the shape is refused before the builder sees it: {err}"
        );
    }

    /// A fee is a public output, so a fee-paying transfer cannot also pay
    /// change: an exact match is required, and the refusal says why.
    #[test]
    fn a_fee_with_change_is_refused_with_the_reason() {
        let mut rng = TestRng { state: 9_113 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let coins = owned(&me, &[400_000, 300_000], &mut rng);
        let refs: Vec<&PqCoin> = coins.iter().collect();

        // 100,000 + 1,000 is not a coin or a pair: change would be needed.
        let err = plan(&refs, 100_000, 1_000)
            .err()
            .expect("a fee and change together")
            .to_string();
        assert!(err.contains("cannot also return change"), "{err}");
        assert!(err.contains("fee to 0"), "it names the fix: {err}");

        // An exact coin with a fee is one transaction: payment + fee coin.
        let exact = plan(&refs, 299_000, 1_000).expect("an exact spend");
        assert_eq!(exact.coins.len(), 1);
        assert_eq!(exact.change, 0);
        assert_eq!(exact.outputs(), 2, "payment and fee");
    }

    /// Consolidation pairs live coins into 2-in/1-out merges, four to a round,
    /// and leaves the rest for the next one.
    #[test]
    fn consolidation_merges_two_coins_at_a_time_and_caps_the_round() {
        let mut rng = TestRng { state: 9_112 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let coins = owned(&me, &[100, 200, 300, 400, 500, 600, 700, 800, 900, 1_000], &mut rng);
        let refs: Vec<&PqCoin> = coins.iter().collect();

        let pairs = consolidation_pairs(&refs);
        assert_eq!(pairs.len(), CONSOLIDATE_TXS_PER_BATCH);
        assert_eq!(pairs.len(), 4, "a round is four transactions");
        assert_eq!(pairs[0][0].value, 100, "smallest first");
        assert_eq!(pairs[0][1].value, 200);
        assert_eq!(pairs[3][0].value, 700);
        assert_eq!(pairs[3][1].value, 800);
        // Every coin is paired once, and the two left over wait.
        let paired: usize = pairs.iter().map(|p| p.len()).sum();
        assert_eq!(paired, 8);
        assert_eq!(paired % 2, 0);

        for pair in &pairs {
            let tx = merge(&me, pair, &mut rng).expect("merge");
            tx.verify(&context()).expect("verifies");
            assert_eq!(tx.inputs.len(), 2);
            assert_eq!(tx.outputs.len(), 1, "one merged coin, no fee coin");
            assert_eq!(tx.fee, 0);
            assert_eq!(tx.wire_len(), 95_321, "the 2-in/1-out size");
            let batch = LactBatch {
                batch: Batch::genesis().clone(),
                txs: vec![tx],
            };
            let found = scan_batch(&me, &batch, 3).expect("scan");
            assert_eq!(found.len(), 1, "the merged coin is ours");
            assert_eq!(found[0].value, pair[0].value + pair[1].value);
        }
    }

    /// A pending transaction's inputs are not offered again, and the single-
    /// transaction ceiling counts only the coins that are left.
    #[test]
    fn pending_spends_pin_their_coins_and_lower_the_ceiling() {
        let mut rng = TestRng { state: 9_114 };
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let mut state = PqState {
            coins: owned(&me, &[500_000, 400_000, 300_000], &mut rng),
            ..PqState::default()
        };
        let set = holding(&me, &state.coins);
        assert_eq!(available(&state.coins, &set, &state.pinned()).len(), 3);

        // A pending send spends the two largest: 900,000 is now claimed.
        let spends: Vec<[u8; 32]> = vec![state.coins[0].outpoint, state.coins[1].outpoint];
        state.record(PqEvent::pending_send(
            [7u8; 32],
            890_000,
            10_000,
            "mwpq1stranger".into(),
            spends,
            0,
        ));
        let pinned = state.pinned();
        assert_eq!(pinned.len(), 2);
        let free = available(&state.coins, &set, &pinned);
        assert_eq!(free.len(), 1, "only the unclaimed coin is available");
        assert_eq!(free[0].value, 300_000);
        assert_eq!(max_single_send(&free), 300_000);

        // Once it is mined the entry stops pinning, and the coin is gone from
        // the set anyway; a confirmed entry pins nothing.
        for event in state.events.iter_mut() {
            event.status = PqStatus::Confirmed;
        }
        assert!(state.pinned().is_empty());
    }

    /// The `Max` arithmetic is integer, at all eight decimals: 437.93844743
    /// less a 0.1 fee is 437.83844743, never a rounded 7-decimal string.
    #[test]
    fn max_at_eight_decimals_is_exact() {
        let confirmed = 43_793_844_743u64; // 437.93844743 MDW
        let fee = 10_000_000u64; // 0.1 MDW
        let max = confirmed - fee;
        assert_eq!(
            midwimble::core::types::format_amount(max),
            "437.83844743",
            "eight decimals, exact"
        );
        // The string the old round-trip produced was three units short; that is
        // the mismatch that left `Send PQ` disabled.
        let short = 43_783_844_740u64;
        assert_eq!(midwimble::core::types::format_amount(short), "437.83844740");
        assert_eq!(max - short, 3);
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
            events: Vec::new(),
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

    /// A wallet that has never scanned starts at the fork, not at genesis. A
    /// rescan the user asked for keeps the height it asked from.
    #[test]
    fn a_fresh_scan_starts_at_the_fork() {
        let fork = midstate::pool::MW_PQ_FROM;
        assert_eq!(scan_start(0), fork, "never scanned: begin at activation");
        assert_eq!(scan_start(1), 1, "a rescan from the start scans from 1");
        assert_eq!(scan_start(86_000), 86_000, "an explicit height is honoured");
        assert_eq!(scan_start(fork + 10), fork + 10);
        assert!(fork > 0);
    }

    /// The `Scanned 0 / 87,679` regression: an empty range advances the
    /// watermark, and the pass reports that the wallet must be saved.
    ///
    /// Before the fix the pass advanced `state` in memory but the service saved
    /// only on `found || pruned`, so the next tick reloaded the wallet at 0 and
    /// rescanned the same empty range forever.
    #[test]
    fn an_empty_pass_advances_the_watermark_and_asks_to_be_saved() {
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let ctx = context();
        let set = LactUtxoSet::new(ctx);
        let mut state = PqState::default();
        let mut pending = Vec::new();
        let fork = midstate::pool::MW_PQ_FROM;

        // 32 empty payloads from the fork, with 32 more behind the tip.
        let report = tick_once(
            &me,
            &mut state,
            fork + 64,
            &set,
            &[],
            &mut pending,
            |from, count| {
                assert_eq!((from, count), (fork, 32), "streams from the fork, one query");
                Ok(vec![None; 32])
            },
        )
        .expect("an empty pass is not an error");
        assert!(report.changed, "an advanced watermark must be persisted");
        assert_eq!(report.found, 0);
        assert_eq!(state.scanned_height, fork + 32);
        assert!(!report.caught_up);

        // The round trip the service performs: save, reload, resume.
        let mut data = empty_wallet();
        state.save(&mut data);
        let mut again = PqState::load(&data).expect("reload");
        assert_eq!(again.scanned_height, fork + 32, "the watermark survived");

        let report = tick_once(
            &me,
            &mut again,
            fork + 64,
            &set,
            &[],
            &mut pending,
            |from, count| {
                assert_eq!((from, count), (fork + 32, 32), "the next range follows it");
                Ok(vec![None; 32])
            },
        )
        .expect("second pass");
        assert_eq!(again.scanned_height, fork + 64);
        assert!(report.caught_up, "reached the tip");
    }

    /// A scan across the fork finds a PQ coinbase and a turnstile mint, labels
    /// them apart, settles the pending migration by its mint id, and lands both
    /// coins in the balance.
    #[test]
    fn a_scan_across_the_fork_finds_a_reward_and_a_migration() {
        let mut rng = TestRng { state: 9_401 };
        let ctx = context();
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let fork = midstate::pool::MW_PQ_FROM;

        // Height fork: a coinbase paying us 1,000.
        let (coin, opening) = Coin::create(&ctx, 1_000, &mut rng).expect("coin");
        let reward = LactTx::coinbase(
            &ctx,
            1_000,
            &PayRef { coin: &coin, opening: &opening, to: &me.address() },
            &mut rng,
        )
        .expect("coinbase");

        // Height fork+1: a turnstile mint paying us 500.
        let note = BurnNote {
            value: 500,
            mask: [3u8; 32],
            recipient: BurnNote::recipient_of(&me.address()),
        };
        let burn = note.output().expect("burn output").commitment;
        let (mint_coin, mint_opening) = Coin::create(&ctx, 500, &mut rng).expect("coin");
        let mint = LactTx::mint(
            &ctx,
            MintTicket { burn, recipient: note.recipient },
            &me.address(),
            &PayRef { coin: &mint_coin, opening: &mint_opening, to: &me.address() },
            &mut rng,
        )
        .expect("mint");

        let blocks = vec![
            Some(LactBatch { batch: Batch::genesis().clone(), txs: vec![reward] }),
            Some(LactBatch { batch: Batch::genesis().clone(), txs: vec![mint.clone()] }),
        ];
        // The chain's set holds both outputs.
        let mut set = LactUtxoSet::new(ctx.clone());
        for (height, block) in (fork..).zip(&blocks) {
            for s in scan_batch_detailed(&me, block.as_ref().unwrap(), height).expect("scan") {
                set.insert(
                    s.coin.outpoint,
                    midwimble::core::lact::ledger::LactUtxo {
                        commitment: s.coin.commitment.clone(),
                        spend_pk: me.spend_pk(),
                        value: Some(s.coin.value),
                        height: Some(height as u32),
                    },
                );
            }
        }

        let mut state = PqState::default();
        // The wallet queued this migration before the block took it.
        state.record(PqEvent::pending_migration(mint.id().expect("id"), 500, 0));
        let mut pending = vec![mint.id().expect("id")];
        let mempool = vec![mint.id().expect("id")];
        let report = tick_once(&me, &mut state, fork + 2, &set, &mempool, &mut pending, |_, _| {
            Ok(blocks.clone())
        })
        .expect("scan");

        assert_eq!(report.found, 2, "the reward and the mint");
        assert_eq!(state.balance(), 1_500);
        assert_eq!(state.scanned_height, fork + 2);
        assert_eq!(state.events.len(), 2, "the queued migration is the same entry, not a second");
        assert_eq!(state.events[0].kind, PqKind::Migrated);
        assert_eq!(state.events[0].status, PqStatus::Confirmed, "settled by its mint id");
        assert_eq!(state.events[0].height, fork + 1);
        assert_ne!(state.events[0].outpoint, [0u8; 32], "and it took the mint's outpoint");
        assert_eq!(state.events[1].kind, PqKind::Mined);
        assert_eq!(state.events[1].amount, 1_000);
        assert_eq!(pending, mempool, "the mint is still in the pool");
        assert_eq!(state.migrating(), 0, "nothing is migrating once it is mined");
    }

    /// A send is settled by its transaction id even though it creates no
    /// output of ours, and its coins are pruned from the balance.
    #[test]
    fn a_sent_transfer_is_settled_by_its_id_and_its_coin_is_pruned() {
        let mut rng = TestRng { state: 9_402 };
        let ctx = context();
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let stranger = PqIdentity::from_wallet_seed(&[9u8; 32]);
        let fork = midstate::pool::MW_PQ_FROM;

        let (coin, opening) = Coin::create(&ctx, 1_000, &mut rng).expect("coin");
        let reward = LactTx::coinbase(
            &ctx,
            1_000,
            &PayRef { coin: &coin, opening: &opening, to: &me.address() },
            &mut rng,
        )
        .expect("coinbase");
        let reward_block = LactBatch { batch: Batch::genesis().clone(), txs: vec![reward] };

        let mut set = LactUtxoSet::new(ctx.clone());
        // The chain's set holds the reward before the wallet scans it.
        for s in scan_batch_detailed(&me, &reward_block, fork).expect("scan") {
            set.insert(
                s.coin.outpoint,
                midwimble::core::lact::ledger::LactUtxo {
                    commitment: s.coin.commitment.clone(),
                    spend_pk: me.spend_pk(),
                    value: Some(s.coin.value),
                    height: Some(fork as u32),
                },
            );
        }
        let mut state = PqState::default();
        let mut pending = Vec::new();
        tick_once(&me, &mut state, fork + 1, &set, &[], &mut pending, |_, _| {
            Ok(vec![Some(reward_block.clone())])
        })
        .expect("find the coin");
        assert_eq!(state.balance(), 1_000);

        // Spend it: 900 to a stranger, 100 fee.
        let tx = transfer_refs(&me, &[&state.coins[0]], &stranger.address(), 900, 100, &mut rng)
            .expect("transfer");
        let id = tx.id().expect("id");
        state.record(PqEvent::pending_send(
            id,
            900,
            100,
            "mwpq1stranger".into(),
            vec![state.coins[0].outpoint],
            0,
        ));
        assert_eq!(state.pending_out(), 900);

        // The block that takes it spends our coin and pays nobody we can open.
        let send_block = LactBatch { batch: Batch::genesis().clone(), txs: vec![tx] };
        // The chain's set no longer holds the coin the transfer spent.
        let spent_set = LactUtxoSet::new(ctx.clone());
        let mut pending = vec![id];
        let report = tick_once(&me, &mut state, fork + 2, &spent_set, &[], &mut pending, |_, _| {
            Ok(vec![Some(send_block.clone())])
        })
        .expect("scan the send");
        assert_eq!(report.pruned, 1, "the spent coin left the balance");
        assert_eq!(state.balance(), 0);
        let sent = state.events.iter().find(|e| e.kind == PqKind::Sent).expect("the send");
        assert_eq!(sent.status, PqStatus::Confirmed);
        assert_eq!(sent.height, fork + 1);
        assert_eq!(state.pending_out(), 0);
    }

    /// A pending entry whose id left the pool without a block is failed, but
    /// only once the scan has caught up: before that it may simply be mined in
    /// a block the scanner has not read.
    #[test]
    fn a_missing_pending_entry_fails_only_once_caught_up() {
        let me = PqIdentity::from_wallet_seed(&wallet_seed());
        let set = LactUtxoSet::new(context());
        let fork = midstate::pool::MW_PQ_FROM;
        let id = [4u8; 32];

        let mut state = PqState::default();
        state.record(PqEvent::pending_send(id, 10, 1, "mwpq1x".into(), Vec::new(), 0));
        let mut pending = vec![id];

        // Behind the tip and short of the fork: the pool is empty, but the
        // scan has not caught up, so the entry stays pending.
        let report = tick_once(&me, &mut state, fork + 64, &set, &[], &mut pending, |_, _| {
            Ok(vec![None; 32])
        })
        .expect("behind");
        assert!(!report.caught_up);
        assert_eq!(state.events[0].status, PqStatus::Pending, "not failed while behind");

        // Two more passes reach the tip; now the missing id is a failure.
        let report = tick_once(&me, &mut state, fork + 64, &set, &[], &mut pending, |_, _| {
            Ok(vec![None; 32])
        })
        .expect("caught up");
        assert!(report.caught_up);
        assert!(report.changed, "the status change must be persisted");
        assert_eq!(state.events[0].status, PqStatus::Failed);
    }

    /// The wallet's PQ history survives a save and reload, kind and status
    /// included.
    #[test]
    fn pq_history_survives_a_reload() {
        let mut data = empty_wallet();
        let mut state = PqState { scanned_height: 87_010, ..PqState::default() };
        state.record(PqEvent::pending_send(
            [1u8; 32],
            250,
            7,
            "mwpq1abc".into(),
            vec![[9u8; 32]],
            1_700,
        ));
        state.record(PqEvent::pending_migration([2u8; 32], 100, 1_701));
        state.save(&mut data);

        let json = serde_json::to_vec(&data).expect("serialize");
        let reloaded: WalletData = serde_json::from_slice(&json).expect("reload");
        let again = PqState::load(&reloaded).expect("load");
        assert_eq!(again.scanned_height, 87_010);
        assert_eq!(again.events.len(), 2);
        assert_eq!(again.events[0].kind, PqKind::Sent);
        assert_eq!(again.events[0].status, PqStatus::Pending);
        assert_eq!(again.events[0].amount, 250);
        assert_eq!(again.events[0].to, "mwpq1abc");
        assert_eq!(again.events[1].kind, PqKind::Migrated);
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

    /// The classes must land in the fields their names promise. `partition`
    /// returns `(matching, non-matching)`, and a positional destructuring of it is
    /// exactly how the reversed version shipped — which is why the split is by
    /// hand now and the fields are named.
    #[test]
    fn one_coin_over_the_cap_is_skipped_and_the_rest_stays_eligible() {
        let h = crate::H_BURN_CAP_RAISE;
        let cap = crate::migration_cap(h);
        let part = split_migration(vec![coin(5), coin(cap), coin(cap + 1)], h);
        assert_eq!(values(&part.eligible), vec![5, cap], "at the cap, a coin still moves");
        assert_eq!(values(&part.skipped), vec![cap + 1]);
        assert!(part.waiting.is_empty(), "past the raise nothing waits");
        // What the service hands on is what a migration accepts.
        let bundles = migration_bundles(&part.eligible, h).expect("the eligible half migrates");
        assert_eq!(bundles.iter().flatten().count(), 2);
        assert!(bundles.iter().all(|b| b.iter().map(|c| c.value).sum::<u64>() <= cap));
    }

    /// A wallet with nothing oversized: everything is eligible and nothing is
    /// skipped, which is the ordinary case and must not be inverted either.
    #[test]
    fn an_all_eligible_wallet_skips_nothing() {
        let h = crate::H_BURN_CAP_RAISE;
        let cap = crate::migration_cap(h);
        let part = split_migration(vec![coin(1), coin(cap / 2), coin(cap)], h);
        assert_eq!(values(&part.eligible), vec![1, cap / 2, cap]);
        assert!(part.skipped.is_empty());
        assert!(part.waiting.is_empty());
        assert!(!part.eligible.is_empty());
        assert!(migration_bundles(&part.eligible, h).is_ok());
    }

    /// With every coin over every cap there is nothing to move at any height: the
    /// service's error path, and both halves it would have passed on are empty.
    #[test]
    fn every_coin_over_the_cap_leaves_nothing_eligible() {
        let h = crate::H_BURN_CAP_RAISE;
        let cap = crate::migration_cap(h);
        let part = split_migration(vec![coin(cap + 1), coin(cap + 99)], h);
        assert!(part.eligible.is_empty());
        assert!(part.waiting.is_empty());
        assert_eq!(values(&part.skipped), vec![cap + 1, cap + 99]);
        assert_eq!(part.skipped.iter().map(|c| c.value).sum::<u64>(), 2 * cap + 100);
    }

    /// The coin the raise exists for. 105.999975 MDW is over 100 MDW by a hair, a
    /// burn keeps no change, and since `H_PQ` a legacy transaction may not create
    /// one — so below block 105,000 no block can burn it and nothing can split it.
    /// It is not stranded: it waits, one block before the raise, and moves at it.
    #[test]
    fn a_coin_between_the_caps_waits_for_the_raise_and_then_migrates() {
        const ODD: u64 = 10_599_997_500; // 105.999975 MDW
        let before = crate::H_BURN_CAP_RAISE - 1;

        let part = split_migration(vec![coin(ODD)], before);
        assert!(part.eligible.is_empty(), "100 MDW cannot burn it at block {before}");
        assert_eq!(values(&part.waiting), vec![ODD]);
        assert!(part.skipped.is_empty(), "it is not stranded: the raise moves it");

        // The node's own refusal names the block that changes the answer.
        let err = match migration_bundles(&part.waiting, before) {
            Ok(_) => panic!("over the cap at block {before}, the packer must refuse"),
            Err(e) => format!("{e}"),
        };
        assert!(err.contains("105000"), "the refusal names the raise: {err}");

        let at = split_migration(vec![coin(ODD)], crate::H_BURN_CAP_RAISE);
        assert_eq!(values(&at.eligible), vec![ODD]);
        assert!(at.waiting.is_empty(), "the raise is here: nothing waits");
        let bundles = migration_bundles(&at.eligible, crate::H_BURN_CAP_RAISE).expect("packs");
        assert_eq!(bundles.iter().flatten().count(), 1);
    }

    /// A whole 1,000 MDW is exactly the raised cap: waiting one block earlier,
    /// migratable at the raise. One unit more is stranded at both heights — no
    /// step of the schedule reaches it, and past `H_PQ` it cannot be split.
    #[test]
    fn a_thousand_mdw_migrates_at_the_raise_and_one_unit_more_never_does() {
        let whole = crate::MAX_TURNSTILE_BURN_PER_BLOCK_V2;
        let before = crate::H_BURN_CAP_RAISE - 1;

        let part = split_migration(vec![coin(whole), coin(whole + 1)], before);
        assert!(part.eligible.is_empty());
        assert_eq!(values(&part.waiting), vec![whole]);
        assert_eq!(values(&part.skipped), vec![whole + 1]);

        let at = split_migration(vec![coin(whole), coin(whole + 1)], crate::H_BURN_CAP_RAISE);
        assert_eq!(values(&at.eligible), vec![whole]);
        assert!(at.waiting.is_empty());
        assert_eq!(values(&at.skipped), vec![whole + 1], "one unit over is over");
        let bundles = migration_bundles(&at.eligible, crate::H_BURN_CAP_RAISE).expect("packs");
        assert_eq!(bundles.len(), 1);
    }

    /// Below the raise the split is against 100 MDW, not 1,000: a coin at exactly
    /// 100 MDW is eligible now and a 200 MDW coin waits, and what the service
    /// would hand the packer is bounded by the smaller cap.
    #[test]
    fn before_the_raise_the_split_uses_the_smaller_cap() {
        let before = crate::H_BURN_CAP_RAISE - 1;
        let small = crate::MAX_TURNSTILE_BURN_PER_BLOCK;
        let part = split_migration(vec![coin(small), coin(2 * small)], before);
        assert_eq!(values(&part.eligible), vec![small]);
        assert_eq!(values(&part.waiting), vec![2 * small]);
        assert!(part.skipped.is_empty());

        let bundles = migration_bundles(&part.eligible, before).expect("100 MDW packs");
        assert_eq!(bundles.len(), 1);
        assert_eq!(bundles[0][0].value, small);
        // And the packer refuses the waiting coin at this height, naming the raise.
        assert!(migration_bundles(&part.waiting, before).is_err());
        // The same coin packs once the cap is 1,000 MDW.
        assert!(migration_bundles(&part.waiting, crate::H_BURN_CAP_RAISE).is_ok());
    }
}
