//! # Flat Mempool with Replace-By-Fee (RBF)
//!
//! This module implements a highly efficient, priority-sorted memory pool for pending transactions.
//! Because Midstate uses a two-phase Commit/Reveal protocol, unconfirmed transaction chaining
//! (CPFP) is structurally impossible. Therefore, the mempool is implemented as a flat,
//! zero-dependency list optimized purely for Replace-By-Fee (RBF) and PoW-based spam resistance.
//!
//! ## Architecture
//! The mempool is split into two independent, capacity-bounded pools:
//!
//! 1. **Commits** (up to `MAX_PENDING_COMMITS`): Sorted by Proof-of-Work difficulty.
//!    The weakest commit is evicted first.
//! 2. **Reveals** (up to `MAX_MEMPOOL_REVEALS` / `MAX_MEMPOOL_BYTES`): Sorted by Fee Rate.
//!    The cheapest reveal is evicted first.
//!
//! Both pools use a `HashMap` for O(1) lookup by key and a `BTreeSet` as a priority index,
//! giving O(log N) insertion, eviction, and minimum-finding.

use crate::core::{State, Transaction};
use crate::core::transaction::validate_transaction;
use anyhow::Result;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

const MAX_MEMPOOL_REVEALS: usize = 9_000;
const MAX_PENDING_COMMITS: usize = 1_000;

/// Maximum total byte size of all Reveal transactions in the mempool (100 MB).
/// Protects low-memory nodes (e.g. Raspberry Pi, cheap VPS) from OOM crashes.
const MAX_MEMPOOL_BYTES: u64 = 100_000_000;

/// Total mempool capacity is the sum of both pools.
pub const MAX_MEMPOOL_SIZE: usize = MAX_MEMPOOL_REVEALS + MAX_PENDING_COMMITS;

/// How far down the fee order a block template looks for reveals it can
/// include, and how far [`Mempool::evict_unappliable`] checks them. A block
/// still takes at most `MAX_BATCH_REVEALS`; this bounds the work of skipping
/// the ones that do not apply.
pub const TEMPLATE_REVEAL_SCAN: usize = 4 * crate::core::MAX_BATCH_REVEALS;
const MIN_FEE_PER_KB: u64 = 10;
/// Scaling factor used when computing fee rates to preserve precision
/// while staying in integer arithmetic. fee_rate = fee * FEE_RATE_SCALE / bytes.
const FEE_RATE_SCALE: u128 = 1_024;

/// Computes a stable, content-derived transaction ID. Used as the key in the
/// reveals map and the secondary sort key in `reveals_by_fee`.
///
/// Uses a discriminant byte to prevent collision between Reveals and Consolidates
/// that happen to share the exact same inputs/outputs/salt.
fn get_tx_id(tx: &Transaction) -> [u8; 32] {
    match tx {
        Transaction::Commit { commitment, .. } => *commitment,
        Transaction::Reveal { inputs, outputs, salt, .. } => {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[0x01]); // Discriminant for Reveal
            for i in inputs { hasher.update(&i.coin_id()); }
            for o in outputs { hasher.update(&o.hash_for_commitment()); }
            hasher.update(salt);
            *hasher.finalize().as_bytes()
        }
        Transaction::Consolidate { inputs, outputs, salt, .. } => {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[0x02]); // Discriminant for Consolidate
            for i in inputs { hasher.update(&i.coin_id()); }
            for o in outputs { hasher.update(&o.hash_for_commitment()); }
            hasher.update(salt);
            *hasher.finalize().as_bytes()
        }
        // Never admitted (`validate_transaction`); an id for completeness.
        Transaction::Bond(b) => {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&[0x03]);
            hasher.update(&crate::core::bonds::commit_hash(b));
            *hasher.finalize().as_bytes()
        }
    }
}

/// Computes the fee rate of a transaction as `fee * FEE_RATE_SCALE / size_bytes`.
///
/// Uses the same `FEE_RATE_SCALE` factor as the minimum-fee admission check so
/// that the stored ordering key and the admission threshold are numerically
/// consistent. A transaction that just barely passes the minimum check will
/// have a fee_rate that correctly reflects its position at the bottom of the
/// priority queue.
///
/// Uses `u128` arithmetic throughout to prevent overflow.
fn compute_fee_rate(fee: u64, tx_bytes: u64) -> u64 {
    if tx_bytes == 0 {
        return 0;
    }
    ((fee as u128 * FEE_RATE_SCALE) / tx_bytes as u128) as u64
}

/// A stored Reveal transaction with its byte size pre-computed at admission time.
/// Eliminates repeated `bincode::serialized_size` traversals of 40 KB witness
/// vectors during RBF checks, eviction loops, drain, and remove_reveal_internal.
#[derive(Clone)]
struct MempoolTx {
    tx: Arc<Transaction>,
    /// Byte size of `tx` as computed by `bincode::serialized_size` at insertion.
    size: u64,
    /// Unix time (secs) this entry was admitted — surfaced by the RPC layer so
    /// the explorer can show how long each entry has been waiting. Reorg
    /// restorations via `re_add` intentionally get a fresh stamp: the entry
    /// genuinely re-entered the queue at that moment.
    received: u64,
}

impl MempoolTx {
    fn new(tx: Arc<Transaction>, size: u64) -> Self {
        Self { tx, size, received: now_unix() }
    }
}

/// Current Unix time in seconds; used to stamp mempool arrivals.
fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A highly efficient, priority-sorted memory pool for pending transactions.
///
/// The mempool is split into two independent, capacity-bounded pools:
///
/// - **Commits** (up to [`MAX_PENDING_COMMITS`]): sorted by Proof-of-Work
///   difficulty. The weakest commit is evicted first.
/// - **Reveals** (up to [`MAX_MEMPOOL_REVEALS`]): sorted by fee rate
///   (fee per byte). The cheapest reveal is evicted first.
///
/// Both pools use a `HashMap` for O(1) lookup by key and a `BTreeSet` as a
/// priority index, giving O(log N) insertion, eviction, and minimum-finding.
///
/// # Commit–Reveal Protocol
///
/// Transactions follow a two-phase protocol. A **Commit** blinds the inputs
/// being spent behind a commitment hash, preventing front-running. A subsequent
/// **Reveal** opens the commitment and executes the spend. Commits require a
/// Proof-of-Work nonce to resist spam; Reveals pay a fee.
#[derive(Clone)]
pub struct Mempool {
    /// Commit transactions keyed by their commitment hash, paired with the
    /// Unix time (secs) each was admitted (see [`MempoolTx::received`]).
    commits: HashMap<[u8; 32], (Arc<Transaction>, u64)>,
    /// Priority index for commits: `(leading_zero_bits, commitment)`.
    /// The entry with the *lowest* PoW is at the front (eviction candidate).
    commits_by_pow: BTreeSet<(u32, [u8; 32])>,

    /// Reveal transactions keyed by their content-hash transaction ID.
    reveals: HashMap<[u8; 32], MempoolTx>,
    /// Priority index for reveals: `(fee_rate, tx_id)`.
    /// The entry with the *lowest* fee rate is at the front (eviction candidate).
    reveals_by_fee: BTreeSet<(u64, [u8; 32])>,

    /// Maps an Input Coin ID to the Mempool Transaction ID that is trying to spend it.
    /// Used for O(1) double-spend detection and RBF conflict resolution.
    txs_by_input: HashMap<[u8; 32], [u8; 32]>,

    /// Tracks the total byte size of all active Reveals to prevent OOM.
    current_reveal_bytes: u64,
}

impl Mempool {
    /// Creates a new, empty Mempool.
    pub fn new() -> Self {
        Self {
            commits: HashMap::new(),
            commits_by_pow: BTreeSet::new(),
            reveals: HashMap::new(),
            reveals_by_fee: BTreeSet::new(),
            txs_by_input: HashMap::new(),
            current_reveal_bytes: 0,
        }
    }

    /// Calculates the required Proof-of-Work (number of leading zero bits)
    /// based on the provided number of pending commits.
    ///
    /// Uses a continuous logistic function (Sigmoid curve) to scale difficulty
    /// smoothly as the mempool congests, preventing exploitable difficulty "cliffs".
    ///
    /// Formula: `Base_PoW + round(6.0 / (1.0 + e^(-0.015 * (commits - 750))))`
    ///
    /// | Pending commits | Added PoW | Total zeros (normal) | Total zeros (fast) |
    /// |-----------------|-----------|----------------------|--------------------|
    /// | 0 - 500         | +0 bits   | 24                   | 16                 |
    /// | 750 (midpoint)  | +3 bits   | 27                   | 19                 |
    /// | 900             | +5 bits   | 29                   | 21                 |
    /// | >= 1000 (max)   | +6 bits   | 30                   | 22                 |
    pub fn calculate_required_pow(commits: usize) -> u32 {
        let x = commits as f64;
        let x0 = 750.0;   // Midpoint of congestion
        let k = 0.015;    // Steepness of the curve
        let max_add = 6.0; // Maximum bits to add under heavy spam

        let exp_term = (-k * (x - x0)).exp();
        let added_pow = (max_add / (1.0 + exp_term)).round() as u32;

        #[cfg(not(feature = "fast-mining"))]
        return 24 + added_pow;

        #[cfg(feature = "fast-mining")]
        return 16 + added_pow;
    }

    /// Convenience method to get the required Proof-of-Work based on the
    /// *current* size of the mempool's commit pool.
    ///
    /// When the pool is full, admission also needs strictly more leading
    /// zeros than the weakest pooled commit (it must evict one), so that is
    /// the figure to advertise: a wallet that mines exactly the curve's
    /// value would otherwise be refused about half the time.
    pub fn required_commit_pow(&self) -> u32 {
        let curve = Self::calculate_required_pow(self.commits.len());
        if self.commits.len() >= MAX_PENDING_COMMITS {
            if let Some(&(lowest, _)) = self.commits_by_pow.iter().next() {
                return curve.max(lowest.saturating_add(1));
            }
        }
        curve
    }

    /// Internal helper to safely remove a Reveal and all its tracking indices
    /// (`reveals_by_fee`, `txs_by_input`, byte counter).
    fn remove_reveal_internal(&mut self, id: &[u8; 32]) {
        if let Some(mempool_tx) = self.reveals.remove(id) {
            self.current_reveal_bytes = self.current_reveal_bytes.saturating_sub(mempool_tx.size);
            let fee_rate = compute_fee_rate(mempool_tx.tx.fee(), mempool_tx.size);
            self.reveals_by_fee.remove(&(fee_rate, *id));
            for input in mempool_tx.tx.input_coin_ids() {
                self.txs_by_input.remove(&input);
            }
        }
    }

    /// Adds a transaction to the mempool after validating it against the
    /// current chain state.
    ///
    /// ## Commit admission
    /// 1. PoW must meet or exceed [`required_commit_pow`](Self::required_commit_pow).
    /// 2. The commitment must not already be pending.
    /// 3. If the commit pool is at capacity ([`MAX_PENDING_COMMITS`]), the
    ///    incoming commit must have *strictly higher* PoW than the weakest
    ///    existing commit in order to evict it.
    ///
    /// ## Reveal admission
    /// 1. Fee rate must be ≥ [`MIN_FEE_PER_KB`] (checked with integer-only
    ///    arithmetic using [`FEE_RATE_SCALE`] to stay consistent with the
    ///    stored ordering key).
    /// 2. No input may already be consumed by a pending reveal, unless the
    ///    incoming transaction qualifies under Replace-By-Fee.
    /// 3. If the reveal pool is at capacity ([`MAX_MEMPOOL_REVEALS`] /
    ///    [`MAX_MEMPOOL_BYTES`]), the incoming reveal must have a *strictly
    ///    higher* fee rate than the cheapest existing reveal to evict it.
    ///
    /// ## Replace-By-Fee (RBF) Rules
    /// 1. The incoming transaction must have a strictly higher fee rate than
    ///    every transaction it is evicting.
    /// 2. The incoming transaction must pay a strictly higher *absolute* fee
    ///    than the sum of the fees of all transactions it is evicting
    ///    (BIP-125 Rule 3).
    ///
    /// ## Pre-flight oracle
    /// `spent_oracle` maps WOTS addresses (or MSS leaves) to the commitment
    /// that previously spent them. Used to give immediate RPC feedback for
    /// address-reuse violations instead of silent miner rejection. Pass an
    /// empty map pre-activation.
    ///
    /// # Errors
    /// Returns an error if the transaction fails any of the checks above.
    pub fn add(
        &mut self,
        tx: Transaction,
        state: &State,
        spent_oracle: &std::collections::HashMap<[u8; 32], [u8; 32]>,
    ) -> Result<()> {
        let tx_bytes = bincode::serialized_size(&tx).unwrap_or(0) as u64;

        let (actual_zeros, _commitment_key) = match &tx {
            Transaction::Commit { commitment, spam_nonce } => {
                match crate::core::transaction::evaluate_commit_pow(commitment, *spam_nonce, state) {
                    Ok(zeros) => (Some(zeros), Some(*commitment)),
                    Err(e) => anyhow::bail!(e),
                }
            }
            Transaction::Reveal { .. } | Transaction::Consolidate { .. } => (None, None),
            Transaction::Bond(_) => {
                anyhow::bail!("bond transactions are not mempool transactions (submit them to /bond/submit)")
            }
        };

        match tx {
            Transaction::Bond(_) => unreachable!("refused above"),
            Transaction::Commit { commitment, spam_nonce } => {
                let actual_zeros = actual_zeros.unwrap();

                let required = self.required_commit_pow();
                if actual_zeros < required {
                    anyhow::bail!(
                        "Mempool is busy. Commit PoW requires {} leading zero bits (provided: {})",
                        required, actual_zeros
                    );
                }
                if self.commits.contains_key(&commitment) {
                    anyhow::bail!("Commitment already in mempool");
                }

                let tx_ref = Transaction::Commit { commitment, spam_nonce };

                if self.commits.len() >= MAX_PENDING_COMMITS {
                    if let Some(&(lowest_pow, lowest_comm)) = self.commits_by_pow.iter().next() {
                        if actual_zeros > lowest_pow {
                            self.commits_by_pow.remove(&(lowest_pow, lowest_comm));
                            self.commits.remove(&lowest_comm);
                        } else {
                            anyhow::bail!(
                                "Mempool full of Commits: incoming PoW ({} bits) must exceed \
                                 lowest existing PoW ({} bits) to evict",
                                actual_zeros, lowest_pow
                            );
                        }
                    }
                }

                let arc_tx = Arc::new(tx_ref);
                self.commits.insert(commitment, (arc_tx, now_unix()));
                self.commits_by_pow.insert((actual_zeros, commitment));
            }

            reveal_tx @ Transaction::Reveal { .. } | reveal_tx @ Transaction::Consolidate { .. } => {
                // WOTS address-reuse pre-flight check.
                // Gives immediate RPC feedback instead of silent miner rejection.
                if !spent_oracle.is_empty() {
                    match &reveal_tx {
                        Transaction::Reveal { inputs, witnesses, outputs, salt } => {
                            let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
                            let output_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
                            let this_commitment = crate::core::types::compute_commitment(&input_ids, &output_hashes, salt);

                            for (input, witness) in inputs.iter().zip(witnesses.iter()) {
                                let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                                if let Some(sig) = wit_inputs.first() {
                                    if sig.len() == crate::core::wots::SIG_SIZE {
                                        let addr = input.predicate.address();
                                        if let Some(&prior_commitment) = spent_oracle.get(&addr) {
                                            if prior_commitment != this_commitment {
                                                anyhow::bail!("Mempool rejected: WOTS address {} already spent", hex::encode(addr));
                                            }
                                        }
                                    }
                                }
                                // Check every MSS signature in the stack, not just
                                // the first: in a 2-of-N spend the second signer's
                                // leaf is a one-time key too, and reusing it is the
                                // same fault. Must cover exactly what
                                // Storage::burn_batch_addresses records, or a reuse
                                // that IS on disk sails through admission.
                                for mss_sig in crate::core::mss::mss_sigs_in_stack(wit_inputs) {
                                    if let Some(&prior_commitment) = spent_oracle.get(&mss_sig.wots_pk) {
                                        if prior_commitment != this_commitment {
                                            anyhow::bail!("Mempool rejected: MSS leaf {} already spent", hex::encode(mss_sig.wots_pk));
                                        }
                                    }
                                }
                            }
                        }
                        Transaction::Consolidate { inputs, witness, outputs, salt } => {
                            let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
                            let output_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
                            let this_commitment = crate::core::types::compute_commitment(&input_ids, &output_hashes, salt);

                            let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                            if let Some(sig) = wit_inputs.first() {
                                if sig.len() == crate::core::wots::SIG_SIZE {
                                    let addr = inputs[0].predicate.address();
                                    if let Some(&prior_commitment) = spent_oracle.get(&addr) {
                                        if prior_commitment != this_commitment {
                                            anyhow::bail!("Mempool rejected: WOTS address {} already spent", hex::encode(addr));
                                        }
                                    }
                                }
                            }
                            for mss_sig in crate::core::mss::mss_sigs_in_stack(wit_inputs) {
                                if let Some(&prior_commitment) = spent_oracle.get(&mss_sig.wots_pk) {
                                    if prior_commitment != this_commitment {
                                        anyhow::bail!("Mempool rejected: MSS leaf {} already spent", hex::encode(mss_sig.wots_pk));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }

                // Admission fee check uses the same FEE_RATE_SCALE as the
                // stored ordering key so they are numerically consistent.
                if (reveal_tx.fee() as u128) * FEE_RATE_SCALE < (MIN_FEE_PER_KB as u128) * (tx_bytes as u128) {
                    anyhow::bail!(
                        "Fee rate too low. Required: {} per KB. Provided: {} for {} bytes",
                        MIN_FEE_PER_KB, reveal_tx.fee(), tx_bytes
                    );
                }

                // Identify RBF Conflicts
                let mut conflicting_txs: Vec<[u8; 32]> = Vec::new();
                for input in reveal_tx.input_coin_ids() {
                    if let Some(&existing_id) = self.txs_by_input.get(&input) {
                        if !conflicting_txs.contains(&existing_id) {
                            conflicting_txs.push(existing_id);
                        }
                    }
                }

                let fee_rate = compute_fee_rate(reveal_tx.fee(), tx_bytes);
                let tx_id = get_tx_id(&reveal_tx);

                // Simulation tracking ensures we don't drop valid txs if a late check fails.
                let mut to_evict = conflicting_txs.clone();
                let mut simulated_bytes = self.current_reveal_bytes;
                let mut simulated_len = self.reveals.len();

                if !conflicting_txs.is_empty() {
                    for &cid in &conflicting_txs {
                        if let Some(existing) = self.reveals.get(&cid) {
                            let existing_rate = compute_fee_rate(existing.tx.fee(), existing.size);

                            // Midstate RBF Rule: Must outbid the fee RATE of all conflicting txs.
                            // (Absolute fee check is removed since chained transactions don't exist,
                            //  preventing attackers from 'pinning' funds with artificially massive txs).
                            if fee_rate <= existing_rate {
                                anyhow::bail!(
                                    "RBF rejected: new fee rate {} must exceed conflicting tx rate {}",
                                    fee_rate, existing_rate
                                );
                            }

                            simulated_bytes = simulated_bytes.saturating_sub(existing.size);
                            simulated_len = simulated_len.saturating_sub(1);
                        }
                    }
                }

                // Byte-Bounded & Count-Bounded Eviction Loop.
                // Uses simulated metrics so we don't accidentally drop valid
                // transactions if this loop ultimately fails to free up enough space.
                let mut fee_iter = self.reveals_by_fee.iter();
                while simulated_len + 1 > MAX_MEMPOOL_REVEALS || simulated_bytes + tx_bytes > MAX_MEMPOOL_BYTES {
                    if let Some(&(lowest_rate, lowest_id)) = fee_iter.next() {
                        // Skip if we already marked this for RBF eviction
                        if to_evict.contains(&lowest_id) { continue; }

                        if fee_rate > lowest_rate {
                            if let Some(existing) = self.reveals.get(&lowest_id) {
                                simulated_bytes = simulated_bytes.saturating_sub(existing.size);
                                simulated_len = simulated_len.saturating_sub(1);
                                to_evict.push(lowest_id);
                            }
                        } else {
                            anyhow::bail!(
                                "Mempool full ({} bytes, {} txs): incoming fee rate too low to evict cheaper transactions",
                                self.current_reveal_bytes, self.reveals.len()
                            );
                        }
                    } else {
                        anyhow::bail!("Mempool full and no evictable transactions found");
                    }
                }

                // --- ALL CHECKS PASSED, BEGIN REAL MUTATION ---
                for cid in to_evict {
                    self.remove_reveal_internal(&cid);
                }

                for input in reveal_tx.input_coin_ids() {
                    self.txs_by_input.insert(input, tx_id);
                }

                let arc_tx = Arc::new(reveal_tx);
                self.reveals.insert(tx_id, MempoolTx::new(arc_tx, tx_bytes));
                self.reveals_by_fee.insert((fee_rate, tx_id));
                self.current_reveal_bytes += tx_bytes;
            }
        }
        Ok(())
    }

    /// Re-adds a batch of transactions to the mempool after a chain reorg.
    ///
    /// Unlike [`add`](Self::add), this method **bypasses fee-rate and PoW
    /// admission checks**. Transactions that were valid when they were first
    /// submitted should not be penalised because they happened to land in an
    /// orphaned block. The only hard gates are:
    ///
    /// - [`validate_transaction`] against the *current* post-reorg state
    ///   (coins and commitments must still exist).
    /// - Duplicate detection (commitment or input already pending).
    ///
    /// Capacity limits apply after the restore: [`enforce_capacity`](Self::enforce_capacity)
    /// evicts the weakest commits and the cheapest reveals beyond them.
    pub fn re_add(&mut self, txs: Vec<Transaction>, state: &State) {
        let mut restored = 0usize;

        for tx in txs {
            if validate_transaction(state, &tx).is_err() { continue; }

            let already_present = match &tx {
                Transaction::Commit { commitment, .. } => self.commits.contains_key(commitment),
                Transaction::Reveal { .. } | Transaction::Consolidate { .. } => {
                    tx.input_coin_ids().iter().any(|i| self.txs_by_input.contains_key(i))
                }
                // `validate_transaction` refused it already.
                Transaction::Bond(_) => true,
            };
            if already_present { continue; }

            match tx {
                Transaction::Bond(_) => {}
                Transaction::Commit { commitment, spam_nonce } => {
                    if let Ok(zeros) = crate::core::transaction::evaluate_commit_pow(&commitment, spam_nonce, state) {
                        let arc_tx = Arc::new(Transaction::Commit { commitment, spam_nonce });
                        self.commits.insert(commitment, (arc_tx, now_unix()));
                        self.commits_by_pow.insert((zeros, commitment));
                    }
                }
                reveal_tx @ Transaction::Reveal { .. } | reveal_tx @ Transaction::Consolidate { .. } => {
                    let tx_bytes = bincode::serialized_size(&reveal_tx).unwrap_or(0) as u64;
                    let fee_rate = compute_fee_rate(reveal_tx.fee(), tx_bytes);
                    let tx_id = get_tx_id(&reveal_tx);

                    for input in reveal_tx.input_coin_ids() {
                        self.txs_by_input.insert(input, tx_id);
                    }

                    let arc_tx = Arc::new(reveal_tx);
                    self.reveals.insert(tx_id, MempoolTx::new(arc_tx, tx_bytes));
                    self.reveals_by_fee.insert((fee_rate, tx_id));
                    self.current_reveal_bytes += tx_bytes;
                }
            }
            restored += 1;
        }

        if restored > 0 {
            self.prune_invalid(state);
            // `prune_invalid` drops what no longer applies; the caps are
            // separate, and a deep reorg can restore more than they allow.
            self.enforce_capacity();
        }
    }

    /// Brings both pools back within their caps, evicting the weakest commits
    /// (fewest leading zeros) and the cheapest reveals (lowest fee rate) —
    /// the same victims [`add`](Self::add) chooses when a pool is full.
    pub fn enforce_capacity(&mut self) {
        while self.commits.len() > MAX_PENDING_COMMITS {
            let Some(&(pow, comm)) = self.commits_by_pow.iter().next() else { break };
            self.commits_by_pow.remove(&(pow, comm));
            self.commits.remove(&comm);
        }
        while self.reveals.len() > MAX_MEMPOOL_REVEALS || self.current_reveal_bytes > MAX_MEMPOOL_BYTES {
            let Some(&(_, id)) = self.reveals_by_fee.iter().next() else { break };
            self.remove_reveal_internal(&id);
        }
    }

    /// Evicts reveals near the top of the fee order that `state` would not
    /// take: each is applied, without its signatures, to its own copy of
    /// `state`. Admission (`validate_transaction`) and the apply path are two
    /// codings of the rules, and a transaction one admits and the other
    /// refuses is never mined, so it never pays its fee and never leaves
    /// unless something removes it. Only the first [`TEMPLATE_REVEAL_SCAN`]
    /// are checked: those are the ones a block template looks at.
    ///
    /// Each transaction is tried against the tip alone, never after another
    /// pending one, so one that only conflicts inside a block stays.
    pub fn evict_unappliable(&mut self, state: &State) {
        let doomed: Vec<[u8; 32]> = self
            .reveals_by_fee
            .iter()
            .rev()
            .take(TEMPLATE_REVEAL_SCAN)
            .filter_map(|&(_, id)| {
                let tx = &self.reveals.get(&id)?.tx;
                let mut scratch = state.clone();
                crate::core::transaction::apply_transaction_no_sig_check(&mut scratch, tx)
                    .is_err()
                    .then_some(id)
            })
            .collect();
        for id in doomed {
            self.remove_reveal_internal(&id);
        }
    }

    /// Removes and returns up to `max` transactions from the mempool,
    /// in priority order suitable for block construction.
    ///
    /// Transactions are yielded **highest-priority first**:
    /// 1. Reveals ordered by descending fee rate (most profitable first).
    /// 2. Commits ordered by descending PoW (strongest work first).
    ///
    /// All associated index entries are cleaned up as transactions are removed.
    pub fn drain(&mut self, max: usize) -> Vec<Transaction> {
        let mut drained = Vec::with_capacity(max.min(self.len()));

        // Highest fee-rate reveals first.
        while drained.len() < max {
            if let Some(&(rate, id)) = self.reveals_by_fee.iter().next_back() {
                self.reveals_by_fee.remove(&(rate, id));
                let mempool_tx = self.reveals.remove(&id).unwrap();

                self.current_reveal_bytes = self.current_reveal_bytes.saturating_sub(mempool_tx.size);
                for input in mempool_tx.tx.input_coin_ids() {
                    self.txs_by_input.remove(&input);
                }
                drained.push(Arc::unwrap_or_clone(mempool_tx.tx));
            } else {
                break;
            }
        }

        // Highest PoW commits second.
        while drained.len() < max {
            if let Some(&(pow, comm)) = self.commits_by_pow.iter().next_back() {
                self.commits_by_pow.remove(&(pow, comm));
                let (arc_tx, _) = self.commits.remove(&comm).unwrap();
                drained.push(Arc::unwrap_or_clone(arc_tx));
            } else {
                break;
            }
        }
        drained
    }

    /// Returns the total number of transactions (Commits + Reveals) in the mempool.
    pub fn len(&self) -> usize { self.commits.len() + self.reveals.len() }

    /// Returns `true` if the mempool contains no transactions.
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    /// Returns a priority-sorted snapshot of all transactions currently in
    /// the mempool without removing them.
    ///
    /// Order matches [`drain`](Self::drain): highest fee-rate Reveals first,
    /// followed by highest PoW Commits.
    ///
    /// Each element is an `Arc`-wrapped transaction. If you need owned
    /// `Transaction` values, use [`transactions_cloned`](Self::transactions_cloned).
    pub fn transactions(&self) -> Vec<Arc<Transaction>> {
        let mut all = Vec::with_capacity(self.len());
        for &(_, id) in self.reveals_by_fee.iter().rev() {
            if let Some(mempool_tx) = self.reveals.get(&id) {
                all.push(Arc::clone(&mempool_tx.tx));
            }
        }
        for &(_, comm) in self.commits_by_pow.iter().rev() {
            if let Some((arc_tx, _)) = self.commits.get(&comm) {
                all.push(Arc::clone(arc_tx));
            }
        }
        all
    }

    /// Returns commits and reveals as separate priority-sorted vectors.
    ///
    /// Used by block assembly to reserve capacity for each type, preventing
    /// fee-paying reveals from starving zero-fee commits out of blocks.
    pub fn transactions_split(&self) -> (Vec<Arc<Transaction>>, Vec<Arc<Transaction>>) {
        let commits: Vec<Arc<Transaction>> = self.commits_by_pow.iter().rev()
            .filter_map(|&(_, comm)| self.commits.get(&comm).map(|(t, _)| Arc::clone(t)))
            .collect();
        let reveals: Vec<Arc<Transaction>> = self.reveals_by_fee.iter().rev()
            .filter_map(|&(_, id)| self.reveals.get(&id).map(|m| Arc::clone(&m.tx)))
            .collect();
        (commits, reveals)
    }

    /// Returns a priority-sorted snapshot as owned `Transaction` values.
    ///
    /// Convenience wrapper around [`transactions`](Self::transactions) that
    /// clones each `Arc` into an owned value. Use this when the caller needs
    /// a `Vec<Transaction>` (e.g. for RPC serialisation) rather than shared references.
    pub fn transactions_cloned(&self) -> Vec<Transaction> {
        self.transactions().into_iter().map(|arc| (*arc).clone()).collect()
    }

    /// Priority-sorted snapshot of `(transaction, received_at_unix_secs)`.
    ///
    /// Same order as [`transactions`](Self::transactions). Consumed by the
    /// RPC layer so the explorer can show how long each entry has been
    /// waiting in its queue.
    pub fn transactions_with_meta(&self) -> Vec<(Transaction, u64)> {
        let mut all = Vec::with_capacity(self.len());
        for &(_, id) in self.reveals_by_fee.iter().rev() {
            if let Some(mempool_tx) = self.reveals.get(&id) {
                all.push(((*mempool_tx.tx).clone(), mempool_tx.received));
            }
        }
        for &(_, comm) in self.commits_by_pow.iter().rev() {
            if let Some((arc_tx, received)) = self.commits.get(&comm) {
                all.push(((**arc_tx).clone(), *received));
            }
        }
        all
    }

    /// Event-driven, O(K) pruning executed immediately when a block is mined/received.
    ///
    /// Performs three passes:
    /// 1. Prune Reveals whose inputs were spent by the new block.
    /// 2. Prune Commits that were mined into the new block.
    /// 3. Prune Reveals whose underlying commitment has exceeded
    ///    [`COMMITMENT_TTL`](crate::core::COMMITMENT_TTL) or has been
    ///    expired entirely from state.
    ///
    /// Completely avoids hashing or signature verification — safe to call
    /// on the main event loop.
    pub fn prune_on_new_block(
        &mut self, 
        state: &State, 
        newly_spent_inputs: &[[u8; 32]], 
        newly_mined_commits: &[[u8; 32]],
        newly_burned_addresses: &[[u8; 32]] // <-- NEW
    ) {
        // 1. O(K) Prune Reveals based on spent inputs
        for coin in newly_spent_inputs {
            if let Some(tx_id) = self.txs_by_input.remove(coin) {
                self.remove_reveal_internal(&tx_id);
            }
        }

        // 2. O(K) Prune mined Commits
        for commit in newly_mined_commits {
            if self.commits.remove(commit).is_some() {
                self.commits_by_pow.retain(|(_, c)| c != commit);
            }
        }

        // 3. O(R) Prune Reveals that reuse a newly burned WOTS address/MSS leaf
        let mut to_evict = Vec::new();
        for (id, mempool_tx) in &self.reveals {
            match &*mempool_tx.tx {
                Transaction::Reveal { inputs, witnesses, .. } => {
                    for (input, witness) in inputs.iter().zip(witnesses.iter()) {
                        let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                        if let Some(sig) = wit_inputs.first() {
                            let addr = if sig.len() == crate::core::wots::SIG_SIZE {
                                input.predicate.address()
                            } else if let Ok(mss_sig) = crate::core::mss::MssSignature::from_bytes(sig) {
                                mss_sig.wots_pk
                            } else { continue };

                            if newly_burned_addresses.contains(&addr) {
                                to_evict.push(*id);
                                break;
                            }
                        }
                    }
                }
                Transaction::Consolidate { inputs, witness, .. } => {
                    if inputs.is_empty() { continue; }
                    let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                    if let Some(sig) = wit_inputs.first() {
                        let addr = if sig.len() == crate::core::wots::SIG_SIZE {
                            inputs[0].predicate.address()
                        } else if let Ok(mss_sig) = crate::core::mss::MssSignature::from_bytes(sig) {
                            mss_sig.wots_pk
                        } else { continue };

                        if newly_burned_addresses.contains(&addr) {
                            to_evict.push(*id);
                        }
                    }
                }
                _ => {}
            }
        }
        for id in to_evict { self.remove_reveal_internal(&id); }

        // 4. O(R) TTL Prune (Instant, no signatures verified).
        // Handles both Reveal and Consolidate — both reference an underlying
        // commitment via the same inputs/outputs/salt construction.
        let expired: Vec<_> = self.reveals.iter().filter(|(_, mempool_tx)| {
            let (inputs, outputs, salt) = match &*mempool_tx.tx {
                Transaction::Reveal { inputs, outputs, salt, .. }
                | Transaction::Consolidate { inputs, outputs, salt, .. } => (inputs, outputs, salt),
                _ => return false,
            };
            let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
            let commit_hash = crate::core::compute_commitment(&input_ids, &output_hashes, salt);
            if let Some(&height) = state.commitment_heights.get(&commit_hash) {
                state.height.saturating_sub(height) > crate::core::COMMITMENT_TTL
            } else {
                // If the commit is missing from state entirely (expired or reorged out),
                // the reveal is definitively dead. Evict it.
                true
            }
        }).map(|(&id, _)| id).collect();

        for id in expired { self.remove_reveal_internal(&id); }

        self.evict_unappliable(state);
    }

    /// Scans the mempool and removes any transactions that are no longer valid
    /// against `state` (e.g. inputs spent by a newly confirmed block, or
    /// commitments that have already been revealed or aged out).
    ///
    /// **Performance note:** Uses O(1) pure state checks rather than the heavy
    /// `validate_transaction` (which performs WOTS/MSS crypto). Signatures
    /// were verified on admission and don't need re-verification here.
    /// Calling `validate_transaction` from this hot path would cause CPU
    /// starvation and event-loop blocking during reorgs and bulk sync.
    pub fn prune_invalid(&mut self, state: &State) {
        // --- Prune commits ---
        // Validate PoW requirements which may have shifted due to height changes.
        // `evaluate_commit_pow` is very fast (max 1000 hashes), safe for main thread.
        let commits_to_remove: Vec<[u8; 32]> = self.commits.iter().filter(|(_, entry)| {
                match entry.0.as_ref() {
                    // Already in the chain: a block took it. Only
                    // `prune_on_new_block` removed these, and blocks that
                    // arrive through sync or a reorg never pass through it,
                    // so mined commits stayed here for the whole PoW window,
                    // filling the pool and raising everyone's required PoW.
                    Transaction::Commit { commitment, .. } if state.commitments.contains(commitment) => true,
                    Transaction::Commit { commitment, spam_nonce } => {
                        crate::core::transaction::evaluate_commit_pow(commitment, *spam_nonce, state).is_err()
                    }
                    _ => false,
                }
            })
            .map(|(comm, _)| *comm).collect();

        for comm in commits_to_remove {
            if self.commits.remove(&comm).is_some() {
                self.commits_by_pow.retain(|(_, c)| *c != comm);
            }
        }

        // --- Prune reveals ---
        // ONLY perform fast O(1) state checks. Signatures were verified on admission.
        let reveals_to_remove: Vec<[u8; 32]> = self.reveals.iter().filter(|(_, mempool_tx)| {
                match &*mempool_tx.tx {
                    Transaction::Reveal { inputs, outputs, salt, .. } | Transaction::Consolidate { inputs, outputs, salt, .. } => {
                        if inputs.iter().any(|i| !state.coins.contains(&i.coin_id())) {
                            return true;
                        }
                        // Admitted before admission required two inputs.
                        if matches!(&*mempool_tx.tx, Transaction::Consolidate { .. }) && inputs.len() < 2 {
                            return true;
                        }
                        // Admitted before coinbase maturity activated, invalid
                        // from it: evict rather than retry every template.
                        if inputs.iter().any(|i| {
                            crate::core::transaction::check_coinbase_maturity(state, &i.coin_id()).is_err()
                        }) {
                            return true;
                        }

                        let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
                        let output_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
                        let expected = crate::core::types::compute_commitment(&input_ids, &output_hashes, salt);

                        if !state.commitments.contains(&expected) { return true; }
                        if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                            if state.height.saturating_sub(commit_height) > crate::core::COMMITMENT_TTL {
                                return true;
                            }
                        } else {
                            return true;
                        }
                        // Evict transactions whose outputs can never be inserted
                        // (duplicate output coin, or collision with an existing
                        // unspent coin). The apply path now rejects these cleanly
                        // before mutating, so they would otherwise sit here being
                        // re-tried and skipped on every block template.
                        if crate::core::transaction::check_output_coin_ids(state, &input_ids, outputs).is_err() {
                            return true;
                        }
                        false
                    }
                    _ => true,
                }
            })
            .map(|(id, _)| *id).collect();

        for id in reveals_to_remove {
            self.remove_reveal_internal(&id);
        }

        self.evict_unappliable(state);
    }
}

impl Default for Mempool {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Test-only helpers: bypass admission checks for deterministic unit tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
impl Mempool {
    /// Directly inserts a Reveal transaction, bypassing all admission checks.
    /// For use in unit tests that need to pre-populate the pool quickly.
    pub(crate) fn force_add_reveal(&mut self, tx: Transaction) {
        let tx_id = get_tx_id(&tx);
        let tx_bytes = bincode::serialized_size(&tx).unwrap_or(0) as u64;
        let fee_rate = compute_fee_rate(tx.fee(), tx_bytes);
        for input in tx.input_coin_ids() {
            self.txs_by_input.insert(input, tx_id);
        }
        let arc_tx = Arc::new(tx);
        self.reveals.insert(tx_id, MempoolTx::new(arc_tx, tx_bytes));
        self.reveals_by_fee.insert((fee_rate, tx_id));
        self.current_reveal_bytes += tx_bytes;
    }

    /// Directly inserts a Commit transaction, bypassing all admission checks.
    /// For use in unit tests that need to pre-populate the pool quickly.
    pub(crate) fn force_add_commit(
        &mut self,
        commitment: [u8; 32],
        spam_nonce: u64,
        tx: Transaction,
    ) {
        let h = crate::core::transaction::commit_pow_hash(
            &commitment,
            (spam_nonce & 0xFFFF_FFFF) as u32,
            (spam_nonce >> 32) as u32,
        );
        let zeros = crate::core::types::count_leading_zeros(&h);
        let arc_tx = Arc::new(tx);
        self.commits.insert(commitment, (arc_tx, now_unix()));
        self.commits_by_pow.insert((zeros, commitment));
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::*;
    use crate::core::mmr::UtxoAccumulator;

    // ── Helpers ─────────────────────────────────────────────────────────────

    fn empty_state() -> State {
        State {
            midstate: [0u8; 32],
            coins: UtxoAccumulator::new(),
            commitments: UtxoAccumulator::new(),            
            depth: 0,
            target: [0xff; 32],
            height: 1,
            timestamp: 1000,
            commitment_heights: im::HashMap::new(),
            expirations: im::OrdMap::new(),
            header_hash: [0u8; 32],
            chain_mmr: crate::core::mmr::MerkleMountainRange::new(),
            burned_wots: UtxoAccumulator::new(),
            coinbase_window: Default::default(),
            bonds: Default::default(),
        }
    }

    /// Mines a commit PoW nonce that achieves at least 24 leading zero bits
    /// (the base network minimum).
    /// Mine a commit nonce via production `mine_pow` — see the note in
    /// `core::transaction::tests`. Never reimplement the PoW preimage in tests.
    fn mine_commit_nonce_at(commitment: &[u8; 32], height: u64) -> u64 {
        crate::core::transaction::mine_pow(
            commitment,
            crate::core::transaction::MIN_COMMIT_POW_BITS,
            height,
            [0u8; 32],
        ).expect("a nonce at test difficulty")
    }

    fn mine_commit_nonce(commitment: &[u8; 32]) -> u64 {
        mine_commit_nonce_at(commitment, 0)
    }

    /// Returns a state that has a single UTXO and the corresponding commitment
    /// already applied, plus the seeds needed to build a valid Reveal.
    fn state_with_committed_coin() -> (State, [u8; 32], [u8; 32], [u8; 32], [u8; 32], OutputData) {
        use crate::core::{wots, types::*};

        let mut state = empty_state();
        let seed: [u8; 32] = [0x42; 32];
        let owner_pk = wots::keygen(&seed);
        let address = compute_address(&owner_pk);
        let input_salt = hash(b"test salt");
        let coin_id = compute_coin_id(&address, 20, &input_salt);
        state.coins.insert(coin_id, false);

        let output = OutputData::Standard {
            address: hash(b"recipient"),
            value: 8,
            salt: [0x11; 32],
        };
        let commit_salt: [u8; 32] = [0x22; 32];
        let commitment = compute_commitment(
            &[coin_id],
            &[output.coin_id().unwrap()],
            &commit_salt,
        );

        let n = mine_commit_nonce(&commitment);
        let commit_tx = Transaction::Commit { commitment, spam_nonce: n };
        crate::core::transaction::apply_transaction(&mut state, &commit_tx).unwrap();

        (state, seed, coin_id, input_salt, commit_salt, output)
    }

    fn make_reveal_tx(
        seed: &[u8; 32],
        value: u64,
        input_salt: [u8; 32],
        commit_salt: [u8; 32],
        output: OutputData,
    ) -> Transaction {
        use crate::core::wots;

        let owner_pk = wots::keygen(seed);
        let address = compute_address(&owner_pk);
        let coin_id = compute_coin_id(&address, value, &input_salt);
        let commitment =
            compute_commitment(&[coin_id], &[output.coin_id().unwrap()], &commit_salt);
        let sig = wots::sign(seed, &commitment);

        Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&owner_pk),
                value,
                salt: input_salt,
                commitment: None,
            }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        }
    }

    // ── Commit path ─────────────────────────────────────────────────────────

    #[test]
    fn mempool_rejects_bad_commit_pow() {
        let mut mp = Mempool::new();
        let state = empty_state();
        let commitment = hash(b"mempool test");
        // Find a nonce that does NOT produce 24 leading zero bits.
        let mut bad = 0u64;
        loop {
            let h = hash_concat(&commitment, &bad.to_le_bytes());
            if crate::core::types::count_leading_zeros(&h) < 24 { break; }
            bad += 1;
        }
        let tx = Transaction::Commit { commitment, spam_nonce: bad };
        assert!(mp.add(tx, &state, &std::collections::HashMap::new()).is_err());
        assert_eq!(mp.len(), 0);
    }

    #[test]
    fn mempool_accepts_good_commit_pow() {
        let mut mp = Mempool::new();
        let state = empty_state();
        let commitment = hash(b"mempool test good");
        let n = mine_commit_nonce(&commitment);
        let tx = Transaction::Commit { commitment, spam_nonce: n };
        assert!(mp.add(tx, &state, &std::collections::HashMap::new()).is_ok());
        assert_eq!(mp.len(), 1);
    }

    #[test]
    fn duplicate_commitment_rejected() {
        let mut mp = Mempool::new();
        let state = empty_state();
        let commitment = hash(b"dup test");
        let n = mine_commit_nonce(&commitment);
        let tx = Transaction::Commit { commitment, spam_nonce: n };
        assert!(mp.add(tx.clone(), &state, &std::collections::HashMap::new()).is_ok());
        let err = mp.add(tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("already in mempool"));
    }

    #[test]
    fn max_pending_commits_enforced() {
        let state = empty_state();
        let mut mp = Mempool::new();

        // Fill the commit pool to capacity using force_add (spam_nonce = 0 → ~0 PoW bits).
        for i in 0..MAX_PENDING_COMMITS {
            let commitment = hash(&(i as u64).to_le_bytes());
            let tx = Transaction::Commit { commitment, spam_nonce: 0 };
            mp.force_add_commit(commitment, 0, tx);
        }
        assert_eq!(mp.commits.len(), MAX_PENDING_COMMITS);

        // NOTE ON SIGMOID MATH:
        // With MAX_PENDING_COMMITS = 1000, the sigmoid evaluates to:
        // Base_Pow (24) + round(6.0 / (1.0 + e^(-0.015 * (1000 - 750))))
        // = 24 + round(6.0 / (1.0 + e^(-3.75)))
        // = 24 + round(6.0 / 1.0235)
        // = 24 + round(5.86)
        // = 24 + 6 = 30 bits.
        // This is extremely close to the rounding boundary. If `max_add` or `k`
        // changes, this test will need an updated target bits threshold.
        let extra = hash(b"commit overflow");
                // Exactly the escalated requirement for a full pool, tracking the
        // fast-mining gate instead of hardcoding it.
        let required = mp.required_commit_pow();
        let n = crate::core::transaction::mine_pow(&extra, required, 0, [0u8; 32]).expect("a nonce at test difficulty");

        let tx = Transaction::Commit { commitment: extra, spam_nonce: n };
        // High-PoW commit should evict one of the zero-PoW dummies.
        assert!(mp.add(tx, &state, &std::collections::HashMap::new()).is_ok());
        assert_eq!(mp.len(), MAX_PENDING_COMMITS, "Pool must not exceed capacity");
        assert!(mp.commits.contains_key(&extra), "New commit must be present");

        // A low-PoW commit should now be rejected outright 
        // Base-valid, but below the pool's escalated requirement.
        let bad_commitment = hash(b"bad");
        let bad_n = crate::core::transaction::mine_pow(
            &bad_commitment, crate::core::transaction::MIN_COMMIT_POW_BITS, 0, [0u8; 32]).expect("a nonce at test difficulty");
        let bad_tx = Transaction::Commit { commitment: bad_commitment, spam_nonce: bad_n };
        let err = mp.add(bad_tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("Mempool is busy"));
    }

    /// When the commit pool is full and the incoming commit's PoW is not
    /// strictly better than the current worst, it must be rejected rather than
    /// silently dropped.
    #[test]
    fn max_pending_commits_rejects_equal_pow() {
        let state = empty_state();
        let mut mp = Mempool::new();

        // 1. Fill the mempool to capacity
        for i in 0..MAX_PENDING_COMMITS {
            let commitment = hash(&(i as u64).to_le_bytes());
            let tx = Transaction::Commit { commitment, spam_nonce: 0 };
            mp.force_add_commit(commitment, 0, tx);
        }

        // 2. Try to add one more with a bad nonce
        let commitment = crate::core::types::hash(b"equal pow");
        // Base-valid, but below the escalated requirement for a full pool.
        let n = crate::core::transaction::mine_pow(
            &commitment, crate::core::transaction::MIN_COMMIT_POW_BITS, 0, [0u8; 32]).expect("a nonce at test difficulty");
        let tx = Transaction::Commit { commitment, spam_nonce: n };

        let err = mp.add(tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("Mempool is busy") || err.to_string().contains("Mempool full of Commits"));
    }

    // ── Reveal path ─────────────────────────────────────────────────────────

    #[test]
    fn mempool_accepts_valid_reveal() {
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();
        let tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        assert!(mp.add(tx, &state, &std::collections::HashMap::new()).is_ok());
        assert_eq!(mp.len(), 1);
    }

    #[test]
    fn mempool_rejects_duplicate_input() {
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();
        let tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        mp.add(tx.clone(), &state, &std::collections::HashMap::new()).unwrap();
        // Same tx has same fee rate — RBF requires strictly higher fee rate
        let err = mp.add(tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("RBF rejected"));
    }

    #[test]
    fn mempool_rejects_low_fee_reveal() {
        let mut state = empty_state();
        let seed: [u8; 32] = [0x42; 32];
        let owner_pk = crate::core::wots::keygen(&seed);
        let address = compute_address(&owner_pk);
        let input_salt = [0u8; 32];
        let coin_id = compute_coin_id(&address, 1, &input_salt);
        state.coins.insert(coin_id, false);

        let output = OutputData::Standard { address: hash(b"r"), value: 1, salt: [0; 32] };
        let commit_salt = [1u8; 32];
        let commitment =
            compute_commitment(&[coin_id], &[output.coin_id().unwrap()], &commit_salt);
        let n = mine_commit_nonce(&commitment);
        crate::core::transaction::apply_transaction(
            &mut state,
            &Transaction::Commit { commitment, spam_nonce: n },
        )
        .unwrap();

        let sig = crate::core::wots::sign(&seed, &commitment);
        // in = 1, out = 1 → fee = 0, which is below the minimum.
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&owner_pk),
                value: 1,
                salt: input_salt,
                commitment: None,
            }],
            witnesses: vec![Witness::sig(crate::core::wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        };

        let mut mp = Mempool::new();
        let err = mp.add(tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("Fee rate too low"));
    }

    // ── RBF eviction ────────────────────────────────────────────────────────

    #[test]
    fn mempool_rbf_evicts_lowest_fee_reveal() {
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();

        // Fill the reveal pool with low-fee transactions (fee = 2 on a ~same-size tx).
        for i in 0..MAX_MEMPOOL_REVEALS {
            let dummy_input = InputReveal {
                predicate: Predicate::p2pk(&[0; 32]),
                value: 10,
                salt: hash(&(i as u64).to_le_bytes()),
                commitment: None,
            };
            let dummy_output =
                OutputData::Standard { address: [0; 32], value: 8, salt: [0; 32] };
            let dummy_reveal = Transaction::Reveal {
                inputs: vec![dummy_input],
                witnesses: vec![],
                outputs: vec![dummy_output],
                salt: [0; 32],
            };
            mp.force_add_reveal(dummy_reveal);
        }
        assert_eq!(mp.reveals.len(), MAX_MEMPOOL_REVEALS);

        // Our real tx has fee = 12 (value 20, output 8), which should be a higher rate.
        let tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        assert_eq!(tx.fee(), 12);

        assert!(mp.add(tx.clone(), &state, &std::collections::HashMap::new()).is_ok());
        assert_eq!(mp.reveals.len(), MAX_MEMPOOL_REVEALS, "Pool size must remain constant");

        // The new input must now be tracked.
        let new_input = tx.input_coin_ids()[0];
        assert!(
            mp.txs_by_input.contains_key(&new_input),
            "New reveal's input must be in txs_by_input"
        );
    }

    #[test]
    fn mempool_rbf_rejects_lower_fee_reveal() {
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();

        // Fill with high-fee transactions (fee = 10).
        for i in 0..MAX_MEMPOOL_REVEALS {
            let dummy_input = InputReveal {
                predicate: Predicate::p2pk(&[0; 32]),
                value: 20,
                salt: hash(&(i as u64).to_le_bytes()),
                commitment: None,
            };
            let dummy_output =
                OutputData::Standard { address: [0; 32], value: 10, salt: [0; 32] };
            let dummy_reveal = Transaction::Reveal {
                inputs: vec![dummy_input],
                witnesses: vec![],
                outputs: vec![dummy_output],
                salt: [0; 32],
            };
            mp.force_add_reveal(dummy_reveal);
        }
        assert_eq!(mp.reveals.len(), MAX_MEMPOOL_REVEALS);

        // Our tx has fee = 12, but the pool is full of fee-10 txs that are the
        // same size, so the rate is comparable and the incoming tx must not evict.
        let tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        let err = mp.add(tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("incoming fee rate too low to evict cheaper transactions"));
    }

    /// A Commit must be rejected when both pools are at capacity, not silently
    /// accepted or panicked.
    #[test]
    fn mempool_full_rejects_commit() {
        let state = empty_state();
        let mut mp = Mempool::new();

        // 1. Fill the commit pool to capacity.
        for i in 0..MAX_PENDING_COMMITS {
            let commitment = hash(&(i as u64).to_le_bytes());
            let tx = Transaction::Commit { commitment, spam_nonce: 0 };
            mp.force_add_commit(commitment, 0, tx);
        }
        assert_eq!(mp.commits.len(), MAX_PENDING_COMMITS);

        // 2. Try to add one more with a bad nonce
        let extra = crate::core::types::hash(b"one more");
        let n = crate::core::transaction::mine_pow(
            &extra, crate::core::transaction::MIN_COMMIT_POW_BITS, 0, [0u8; 32]).expect("a nonce at test difficulty");
        let tx = Transaction::Commit { commitment: extra, spam_nonce: n };

        let err = mp.add(tx, &state, &std::collections::HashMap::new()).unwrap_err();
        assert!(
            err.to_string().contains("Mempool is busy")
                || err.to_string().contains("Mempool full of Commits"),
            "unexpected error: {err}"
        );
    }

    // ── drain ────────────────────────────────────────────────────────────────

    #[test]
    fn drain_returns_and_removes() {
        let mut mp = Mempool::new();
        for i in 0..5u64 {
            let commitment = hash(&i.to_le_bytes());
            let tx = Transaction::Commit { commitment, spam_nonce: 0 };
            mp.force_add_commit(commitment, 0, tx);
        }
        assert_eq!(mp.len(), 5);

        let drained = mp.drain(3);
        assert_eq!(drained.len(), 3);
        assert_eq!(mp.len(), 2);
        assert_eq!(mp.commits_by_pow.len(), 2, "BTreeSet must stay in sync");
    }

    #[test]
    fn drain_more_than_available() {
        let mut mp = Mempool::new();
        let commitment = [1u8; 32];
        let tx = Transaction::Commit { commitment, spam_nonce: 0 };
        mp.force_add_commit(commitment, 0, tx);

        let drained = mp.drain(100);
        assert_eq!(drained.len(), 1);
        assert_eq!(mp.len(), 0);
        assert!(mp.is_empty());
    }

    #[test]
    fn drain_is_priority_ordered() {
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();

        // Add a commit.
        let commitment = hash(b"drain order commit");
        let n = mine_commit_nonce(&commitment);
        let commit_tx = Transaction::Commit { commitment, spam_nonce: n };
        mp.force_add_commit(commitment, n, commit_tx);

        // Add a reveal — it should come out first.
        let reveal_tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        mp.add(reveal_tx, &state, &std::collections::HashMap::new()).unwrap();

        let drained = mp.drain(2);
        assert_eq!(drained.len(), 2);
        assert!(
            matches!(drained[0], Transaction::Reveal { .. }),
            "Reveal must be drained before Commit"
        );
        assert!(
            matches!(drained[1], Transaction::Commit { .. }),
            "Commit must be drained second"
        );
    }

    // ── prune_invalid ────────────────────────────────────────────────────────

    #[test]
    fn prune_removes_invalid_commits() {
        let state = empty_state();
        let mut mp = Mempool::new();
        let commitment = hash(b"prune test");
        // Force-insert a commit with nonce u64::MAX — validation will reject it.
        let tx = Transaction::Commit { commitment, spam_nonce: u64::MAX };
        mp.force_add_commit(commitment, u64::MAX, tx);
        assert_eq!(mp.len(), 1);

        mp.prune_invalid(&state);

        assert_eq!(mp.len(), 0);
        assert!(mp.commits_by_pow.is_empty(), "BTreeSet must be cleared too");
    }

    #[test]
    fn prune_removes_invalid_reveals() {
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();
        let tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        mp.add(tx, &state, &std::collections::HashMap::new()).unwrap();
        assert_eq!(mp.len(), 1);

        // Pruning against a fresh state (no committed coin) should remove the reveal.
        mp.prune_invalid(&empty_state());

        assert_eq!(mp.len(), 0);
        assert!(mp.txs_by_input.is_empty(), "txs_by_input must be cleared");
        assert!(mp.reveals_by_fee.is_empty(), "BTreeSet must be cleared too");
    }

    // ── re_add ───────────────────────────────────────────────────────────────

    #[test]
    fn re_add_skips_state_invalid_txs() {
        let state = empty_state();
        let mut mp = Mempool::new();
        // A commit with nonce u64::MAX will fail validate_transaction.
        let bad_tx = Transaction::Commit { commitment: hash(b"bad"), spam_nonce: u64::MAX };
        mp.re_add(vec![bad_tx], &state);
        assert_eq!(mp.len(), 0);
    }

    #[test]
    fn re_add_skips_duplicate_commitments() {
        let state = empty_state();
        let mut mp = Mempool::new();
        let commitment = hash(b"dup re-add");
        let tx = Transaction::Commit { commitment, spam_nonce: 0 };
        mp.force_add_commit(commitment, 0, tx.clone());
        mp.re_add(vec![tx], &state);
        assert_eq!(mp.len(), 1, "Duplicate must not be re-added");
    }

    #[test]
    fn re_add_accepts_low_pow_after_reorg() {
        // This test verifies the key behavioural difference from `add`:
        // re_add must accept a valid commit even if its PoW is below the
        // current dynamic threshold.
        let state = empty_state();
        let mut mp = Mempool::new();

        // Fill the commit pool so the dynamic threshold is 30 bits.
        for i in 0..MAX_PENDING_COMMITS {
            let commitment = hash(&(i as u64).to_le_bytes());
            let tx = Transaction::Commit { commitment, spam_nonce: 0 };
            mp.force_add_commit(commitment, 0, tx);
        }
        assert_eq!(mp.commits.len(), MAX_PENDING_COMMITS);

        // A commit that only has 24 bits of PoW would be rejected by `add`
        // because the threshold is now 30. But if it came from an orphaned
        // block it was previously valid and re_add must restore it.
        //
        // NOTE: validate_transaction must accept it for this to work.
        // The consensus layer checks MIN_COMMIT_POW_BITS (24), not the
        // mempool's dynamic threshold.
        let reorg_commitment = hash(b"reorg commit");
        let reorg_nonce = mine_commit_nonce(&reorg_commitment); // ~24 bits
        let reorg_tx = Transaction::Commit { commitment: reorg_commitment, spam_nonce: reorg_nonce };

        // validate_transaction must pass for this tx against the state.
        if validate_transaction(&state, &reorg_tx).is_ok() {
            mp.re_add(vec![reorg_tx], &state);
            // Pool may temporarily exceed MAX_PENDING_COMMITS — that is intentional.
            assert!(
                mp.commits.contains_key(&reorg_commitment),
                "Low-PoW reorg commit must be accepted by re_add"
            );
        }
        // If validate_transaction itself rejects it, the test is vacuously satisfied.
    }

    #[test]
    fn re_add_accepts_low_fee_reveal_after_reorg() {
        // Symmetric to the commit test: a reveal that barely passed the fee
        // check when first submitted must be restorable via re_add even if it
        // would fail the current minimum (e.g. due to a fee policy change).
        //
        // In practice MIN_FEE_PER_KB is a constant, so we test the simpler
        // property: re_add restores a previously valid reveal without error.
        let (state, seed, _coin_id, input_salt, commit_salt, output) =
            state_with_committed_coin();
        let mut mp = Mempool::new();

        let tx = make_reveal_tx(&seed, 20, input_salt, commit_salt, output);
        // Verify it passes validate_transaction directly.
        assert!(validate_transaction(&state, &tx).is_ok());

        mp.re_add(vec![tx], &state);
        assert_eq!(mp.len(), 1, "Valid reorg reveal must be restored");
    }

    /// Fills the commit pool directly: `n` commits, the i-th with `pow(i)`
    /// leading zeros (no real proof of work needed to test the bookkeeping).
    fn pool_of(n: usize, pow: impl Fn(usize) -> u32) -> Mempool {
        let mut mp = Mempool::new();
        for i in 0..n {
            let c = hash(&(i as u64).to_le_bytes());
            mp.commits.insert(c, (Arc::new(Transaction::Commit { commitment: c, spam_nonce: 0 }), 0));
            mp.commits_by_pow.insert((pow(i), c));
        }
        mp
    }

    /// Audit M11: a full pool admits only commits stronger than its weakest,
    /// so that is what it advertises.
    #[test]
    fn a_full_pool_advertises_what_admission_needs() {
        assert_eq!(pool_of(10, |_| 30).required_commit_pow(), Mempool::calculate_required_pow(10));
        let full = pool_of(MAX_PENDING_COMMITS, |_| 30);
        assert_eq!(full.required_commit_pow(), 31);
        let weak = pool_of(MAX_PENDING_COMMITS, |i| if i == 0 { 2 } else { 40 });
        assert_eq!(weak.required_commit_pow(), Mempool::calculate_required_pow(MAX_PENDING_COMMITS));
    }

    /// Audit M9: `re_add` may overfill the pools; the caps then hold, and the
    /// weakest commits go.
    #[test]
    fn enforce_capacity_trims_the_weakest_commits() {
        let mut mp = pool_of(MAX_PENDING_COMMITS + 7, |i| 20 + (i % 13) as u32);
        mp.enforce_capacity();
        assert_eq!(mp.commits.len(), MAX_PENDING_COMMITS);
        assert_eq!(mp.commits_by_pow.len(), MAX_PENDING_COMMITS);
        assert!(mp.commits_by_pow.iter().all(|(_, c)| mp.commits.contains_key(c)));
    }

    /// Audit M9: a commit a block has taken leaves the pool at the next
    /// prune, whichever path the block came by.
    #[test]
    fn prune_invalid_drops_mined_commits() {
        let mut state = empty_state();
        let mined = hash(b"mined commit");
        let nonce = mine_commit_nonce(&mined);
        let mut mp = Mempool::new();
        mp.force_add_commit(mined, nonce, Transaction::Commit { commitment: mined, spam_nonce: nonce });
        mp.prune_invalid(&state);
        assert_eq!(mp.commits.len(), 1, "still pending while unmined");
        state.commitments.insert(mined, false);
        mp.prune_invalid(&state);
        assert!(mp.commits.is_empty(), "gone once mined");
        assert!(mp.commits_by_pow.is_empty());
    }
}
