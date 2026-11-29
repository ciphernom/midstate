use super::types::*;
use super::script;
use anyhow::{bail, Result};
use super::mmr::UtxoAccumulator;

/// Minimum number of leading zero bits required for a Commit transaction's PoW.
/// 24 bits ≈ 16M BLAKE3 hashes ≈ 15ms on modern hardware. High enough to
/// deter spam (~65 commits/second per core) while remaining instant for
/// legitimate users who submit one commit at a time.
#[cfg(not(feature = "fast-mining"))]
pub const MIN_COMMIT_POW_BITS: u32 = 24;
#[cfg(feature = "fast-mining")]
pub const MIN_COMMIT_POW_BITS: u32 = 16;

/// Computes the V2 Proof-of-Work hash for a transaction commitment.
///
/// # Reasoning
/// Uses a fixed-size stack array `[0u8; 40]` to avoid dynamic heap allocation,
/// preventing WASM thread starvation and latency spikes during hot-loop mining.
///
/// # Formal Specification
/// ```text
/// Pre:  true
/// Post: result = BLAKE3(target_height_le4 ⌢ commitment ⌢ actual_nonce_le4)
/// ```
///
/// ```zed
///     CommitPowHash
///     -------------
///     commitment? : 𝔹³²
///     actual_nonce? : ℕ₃₂
///     target_height? : ℕ₃₂
///     hash! : 𝔹³²
///
///     pre  true
///     post hash! = ℋ(le4(target_height?) ⌢ commitment? ⌢ le4(actual_nonce?))
/// ```
pub fn commit_pow_hash(commitment: &[u8; 32], actual_nonce: u32, target_height: u32) -> [u8; 32] {
    let mut data = [0u8; 40];
    data[0..4].copy_from_slice(&target_height.to_le_bytes());
    data[4..36].copy_from_slice(commitment);
    data[36..40].copy_from_slice(&actual_nonce.to_le_bytes());
    crate::core::types::hash(&data)
}

pub fn pack_spam_nonce(actual_nonce: u32, target_height: u32) -> u64 {
    ((target_height as u64) << 32) | (actual_nonce as u64)
}

pub fn unpack_spam_nonce(spam_nonce: u64) -> (u32, u32) {
    let target_height = (spam_nonce >> 32) as u32;
    let actual_nonce = (spam_nonce & 0xFFFFFFFF) as u32;
    (target_height, actual_nonce)
}

/// Mines a valid Proof-of-Work nonce for a transaction commitment.
///
/// # Reasoning
/// Moving the buffer allocations outside the loop and utilizing a static `[0u8; 68]`
/// array eliminates millions of heap allocations per second. In a single-threaded 
/// WebAssembly environment, this reduces mining time from minutes to milliseconds.
///
/// # Formal Specification
/// ```text
/// Pre:  true
/// Post: result = Some(n) ⇒ count_leading_zeros(result_hash) >= required_pow?
///                          ∧ n = packed(actual_nonce, anchor_height)
///       result = None ⇒ no 32-bit nonce works under this anchor; a later
///                       block, or an older anchor (`mine_pow_at`), gives a
///                       fresh space
/// ```
///
/// ```zed
///     MinePow
///     -------
///     commitment? : 𝔹³²
///     required_pow? : ℕ₃₂
///     current_height? : ℕ₆₄
///     header_hash? : 𝔹³²
///     spam_nonce! : ℕ₆₄
///
///     pre  true
///     post ∃ n : ℕ₃₂ •
///            (current_height? ≥ V3_ACT ⇒ 𝒵(ℋ(header_hash? ⌢ commitment? ⌢ le4(n))) ≥ required_pow?) ∧
///            (current_height? < V3_ACT ⇒ 𝒵(ℋ(le4(current_height?) ⌢ commitment? ⌢ le4(n))) ≥ required_pow?) ∧
///            spam_nonce! = pack(n, anchor_height)
/// ```
pub fn mine_pow(commitment: &[u8; 32], required_pow: u32, current_height: u64, header_hash: [u8; 32]) -> Option<u64> {
    // One thread (no thread is spawned: the web wallet runs this in WASM),
    // nonces in order. The nonce is 32 bits, so one anchor holds 2^32 tries:
    // at 30 bits that has no solution about 1.8% of the time, at 31 bits
    // 13.5%. The old loop wrapped its u32 counter there and searched the same
    // space forever (or panicked in a debug build).
    if current_height >= crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
        let anchor_height = current_height.saturating_sub(1) as u32;
        let mut data = [0u8; 68];
        data[0..32].copy_from_slice(&header_hash);
        data[32..64].copy_from_slice(commitment);
        for n in 0..=u32::MAX {
            data[64..68].copy_from_slice(&n.to_le_bytes());
            if crate::core::types::count_leading_zeros(&crate::core::types::hash(&data)) >= required_pow {
                return Some(pack_spam_nonce(n, anchor_height));
            }
        }
    } else {
        let target_height = current_height as u32;
        let mut v2_data = [0u8; 40];
        v2_data[0..4].copy_from_slice(&target_height.to_le_bytes());
        v2_data[4..36].copy_from_slice(commitment);
        for n in 0..=u32::MAX {
            v2_data[36..40].copy_from_slice(&n.to_le_bytes());
            if crate::core::types::count_leading_zeros(&crate::core::types::hash(&v2_data)) >= required_pow {
                return Some(pack_spam_nonce(n, target_height));
            }
        }
    }
    None
}

/// How many anchors [`mine_pow_at`] tries before giving up.
const POW_ANCHORS_TRIED: u64 = 8;

/// [`mine_pow`] against `state`'s tip, moving the anchor back a block at a
/// time when an anchor's 2^32 nonces hold no solution. An older anchor is as
/// valid as the tip's while it is inside `COMMIT_POW_WINDOW`; it only expires
/// sooner. `None` only if every anchor tried is empty: at 31 bits each is
/// empty 13.5% of the time, all eight about once in ten million.
pub fn mine_pow_at(commitment: &[u8; 32], required_pow: u32, state: &crate::core::State) -> Option<u64> {
    mine_pow_from(commitment, required_pow, state, 0)
}

fn mine_pow_from(commitment: &[u8; 32], required_pow: u32, state: &crate::core::State, skip: u64) -> Option<u64> {
    let height = state.height;
    if height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
        return mine_pow(commitment, required_pow, height, state.header_hash);
    }
    for back in skip..skip + POW_ANCHORS_TRIED {
        // `mine_pow` anchors to the block before its `current_height`.
        let anchor = height.checked_sub(1 + back)?;
        if height - anchor > crate::core::types::COMMIT_POW_WINDOW {
            return None;
        }
        let anchor_hash = if back == 0 {
            state.header_hash
        } else {
            *state.chain_mmr.get(crate::core::mmr::mmr_size(anchor))?
        };
        if let Some(n) = mine_pow(commitment, required_pow, anchor + 1, anchor_hash) {
            return Some(n);
        }
    }
    None
}

/// [`mine_pow`] on `threads` threads, each searching its own stride of the
/// nonce space. `None` if no nonce at all solves it.
///
/// # Reasoning
/// A commit's proof of work is the long wait in every send: 2^24 hashes at
/// the floor and up to 2^30 under spam, while the wallet that sends waits on
/// it. Strides need no coordination beyond one flag, read every 4,096 hashes,
/// so T threads finish about T times sooner, in O(1) memory.
///
/// One thread searches nonces in order, exactly as `mine_pow` does, and
/// finds the same nonce. The whole space is 2^32 nonces under one anchor: at
/// 30 bits that holds about four solutions, and none at all about 1.8% of
/// the time. `mine_pow` would then search forever; this returns `None`, and
/// the next block's header gives a fresh space.
///
/// # Formal Specification
/// ```text
/// Pre:  threads ≥ 1
/// Post: result = Some(n) ⇒ n = pack(k, anchor) for a k whose preimage (as in
///         mine_pow) hashes to ≥ required_pow leading zero bits
///       result = None ⇒ no k < 2^32 does
///       threads = 1 ∧ result = Some(n) ⇒ n = mine_pow(..)
/// ```
pub fn mine_pow_parallel(
    commitment: &[u8; 32],
    required_pow: u32,
    current_height: u64,
    header_hash: [u8; 32],
    threads: usize,
) -> Option<u64> {
    search_pow(commitment, required_pow, current_height, header_hash, threads, 1 << 32)
}

/// [`mine_pow_parallel`] over the first `space` nonces.
fn search_pow(
    commitment: &[u8; 32],
    required_pow: u32,
    current_height: u64,
    header_hash: [u8; 32],
    threads: usize,
    space: u64,
) -> Option<u64> {
    // The preimage and the anchor exactly as mine_pow builds them.
    let mut data = [0u8; 68];
    let (len, anchor) = if current_height >= crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
        data[0..32].copy_from_slice(&header_hash);
        data[32..64].copy_from_slice(commitment);
        (68, current_height.saturating_sub(1) as u32)
    } else {
        data[0..4].copy_from_slice(&(current_height as u32).to_le_bytes());
        data[4..36].copy_from_slice(commitment);
        (40, current_height as u32)
    };
    let threads = threads.clamp(1, 256) as u64;
    let found = std::sync::OnceLock::new();
    std::thread::scope(|s| {
        for first in 0..threads {
            let found = &found;
            s.spawn(move || {
                let mut data = data;
                let mut n = first;
                let mut until_check = 4096u32;
                while n < space {
                    data[len - 4..len].copy_from_slice(&(n as u32).to_le_bytes());
                    let h = crate::core::types::hash(&data[..len]);
                    if crate::core::types::count_leading_zeros(&h) >= required_pow {
                        let _ = found.set(n as u32);
                        return;
                    }
                    n += threads;
                    until_check -= 1;
                    if until_check == 0 {
                        if found.get().is_some() {
                            return;
                        }
                        until_check = 4096;
                    }
                }
            });
        }
    });
    found.into_inner().map(|n| pack_spam_nonce(n, anchor))
}

/// Threads for a wallet's commit proof of work: every core but one, which
/// stays for the node and the interface.
pub fn commit_pow_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().saturating_sub(1).max(1))
}

/// Evaluate the Commit-PoW associated with a commitment.
///
/// # Reasoning
/// Pre-allocating stack arrays (`[0u8; 68]` and `[0u8; 48]`) ensures O(1) memory 
/// complexity during consensus evaluation. This protects full nodes from CPU/RAM 
/// exhaustion attacks where malicious peers send blocks packed with invalid PoW.
///
/// # Formal Specification
/// 
/// ```zed
///     EvaluateCommitPow
///     -----------------
///     commitment? : 𝔹³²
///     spam_nonce? : ℕ₆₄
///     state? : State
///     zeros! : ℕ₃₂
///
///     pre  true
///     post (result = Ok(zeros!)) ⇔ 
///            ( V3_ACT_REACHED ∧ zeros! = 𝒵(ℋ(anchor_hash ⌢ commitment? ⌢ le4(actual_nonce))) ∧ zeros! ≥ MIN_POW ) ∨
///            ( V2_ACT_REACHED ∧ zeros! = 𝒵(ℋ(le4(target_height) ⌢ commitment? ⌢ le4(actual_nonce))) ∧ zeros! ≥ MIN_POW ) ∨
///            ( ¬V2_ACT_REACHED ∧ ∃ h ∈ [h_cur - W, h_cur] • zeros! = 𝒵(ℋ(le8(h) ⌢ commitment? ⌢ le8(spam_nonce?))) ∧ zeros! ≥ MIN_POW )
/// ```
pub fn evaluate_commit_pow(commitment: &[u8; 32], spam_nonce: u64, state: &crate::core::State) -> Result<u32> {
    let (target_height, actual_nonce) = unpack_spam_nonce(spam_nonce);
    let current_height = state.height;

    // V3 HARD FORK: Fix Time-Travel Hashpower Exploit
    if current_height >= crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
        if target_height == 0 {
            bail!("Legacy V1/V2 Commits are deprecated. Upgrade your node/wallet.");
        }
        if current_height.saturating_sub(target_height as u64) > crate::core::types::COMMIT_POW_WINDOW {
            bail!("Commit PoW expired. Anchored to height {}, current is {}", target_height, current_height);
        }
        if (target_height as u64) >= current_height {
            bail!("Commit PoW anchor height must be a past block");
        }

        let mmr_pos = crate::core::mmr::mmr_size(target_height as u64);
        let anchor_hash = state.chain_mmr.get(mmr_pos).ok_or_else(|| {
            anyhow::anyhow!("Anchor height {} block hash not found in chain MMR", target_height)
        })?;

        // V3 Hash: anchor_hash || commitment || actual_nonce
        let mut data = [0u8; 68];
        data[0..32].copy_from_slice(anchor_hash);
        data[32..64].copy_from_slice(commitment);
        data[64..68].copy_from_slice(&actual_nonce.to_le_bytes());
        let hash = crate::core::types::hash(&data);

        let zeros = crate::core::types::count_leading_zeros(&hash);
        if zeros < MIN_COMMIT_POW_BITS {
            bail!("Insufficient Commit PoW");
        }
        return Ok(zeros);
    }

    // V2 Path
    if current_height >= crate::core::types::V2_ACTIVATION_HEIGHT {
        if target_height == 0 {
            bail!("Legacy V1 Commits are deprecated. Upgrade your node/wallet.");
        }
        if current_height.saturating_sub(target_height as u64) > crate::core::types::COMMIT_POW_WINDOW {
            bail!("Commit PoW expired. Mined for height {}, current is {}", target_height, current_height);
        }
        if (target_height as u64) > current_height + 1 {
            bail!("Commit PoW target height too far in the future");
        }

        let hash = commit_pow_hash(commitment, actual_nonce, target_height);
        let zeros = crate::core::types::count_leading_zeros(&hash);
        if zeros < MIN_COMMIT_POW_BITS {
            bail!("Insufficient Commit PoW");
        }
        return Ok(zeros);
    }

    // PRE-ACTIVATION: Accept both true V1 and V2 formats
    if current_height.saturating_sub(target_height as u64) <= crate::core::types::COMMIT_POW_WINDOW 
        && (target_height as u64) <= current_height + 1 
    {
        let hash_v2 = commit_pow_hash(commitment, actual_nonce, target_height);
        let zeros_v2 = crate::core::types::count_leading_zeros(&hash_v2);
        if zeros_v2 >= MIN_COMMIT_POW_BITS {
            return Ok(zeros_v2);
        }
    }

    let start = current_height.saturating_sub(crate::core::types::COMMIT_POW_WINDOW);
    let mut best_zeros = 0;
    
    // Stack-allocated V1 hash payload
    let mut data_v1 = [0u8; 48];
    data_v1[8..40].copy_from_slice(commitment);
    data_v1[40..48].copy_from_slice(&spam_nonce.to_le_bytes());
    
    for h in start..=current_height {
        data_v1[0..8].copy_from_slice(&h.to_le_bytes());
        let hash_v1 = crate::core::types::hash(&data_v1);

        let zeros_v1 = crate::core::types::count_leading_zeros(&hash_v1);
        if zeros_v1 > best_zeros {
            best_zeros = zeros_v1;
            if best_zeros >= MIN_COMMIT_POW_BITS { break; }
        }
    }

    if best_zeros < MIN_COMMIT_POW_BITS {
        bail!("Insufficient Commit PoW or expired");
    }
    Ok(best_zeros)
}

fn validate_commit_pow(commitment: &[u8; 32], nonce: u64, state: &crate::core::State) -> Result<()> {
    evaluate_commit_pow(commitment, nonce, state)?;
    Ok(())
}

/// Pure signature verification only — no state reads or mutations.
/// Called in parallel across all transactions in a batch before sequential apply.
/// Performs an O(1) read-only check against the commitment set to prevent
/// CPU exhaustion from stateless signature spam.
pub fn verify_transaction_sigs(
    tx: &Transaction,
    height: u64,
    commitments: &UtxoAccumulator,
    in_block_commits: &std::collections::HashSet<[u8; 32]>,
) -> Result<()> {
    match tx {
        Transaction::Commit { .. } => Ok(()),
        // Bond signatures depend on bond state; `core::bonds::prepare` checks them.
        Transaction::Bond(_) => Ok(()),
        Transaction::Reveal { inputs, witnesses, outputs, salt, .. } => {
            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter()
                .map(|o| o.hash_for_commitment())
                .collect();
            let commitment = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);

            if !commitments.contains(&commitment) && !in_block_commits.contains(&commitment) {
                bail!("Phase 1 validation failed: Reveal transaction references an unknown commitment");
            }

            let sums = covenant_input_sums(inputs);
            for (i, (input, witness)) in inputs.iter().zip(witnesses.iter()).enumerate() {
                if !verify_predicate(&input.predicate, witness, &commitment, height, outputs, input.value, input.commitment, &sums) {
                    bail!("Predicate execution failed for input {}", i);
                }
            }
            Ok(())
        }
        Transaction::Consolidate { inputs, witness, outputs, salt, .. } => {
            if inputs.is_empty() { bail!("Phase 1 validation failed: Empty inputs"); }
            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter()
                .map(|o| o.hash_for_commitment())
                .collect();
            let commitment = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);

            if !commitments.contains(&commitment) && !in_block_commits.contains(&commitment) {
                bail!("Phase 1 validation failed: Consolidate transaction references an unknown commitment");
            }

            let first_addr = inputs[0].predicate.address();
            for input in inputs.iter().skip(1) {
                if input.predicate.address() != first_addr {
                    bail!("Phase 1 validation failed: All inputs in a Consolidate transaction must share the same predicate address");
                }
            }

            let sums = covenant_input_sums(inputs);
            // From V5, a Consolidate whose shared predicate reads per-input
            // context (OP_INPUT_VALUE / OP_READ_INPUT_STATE) is rejected. All
            // inputs share one predicate (enforced above) and one witness, and
            // the predicate is evaluated ONCE; that is sound only when every
            // input yields the same verdict. A covenant reading per-input value
            // or state does not, so checking only inputs[0] let coins 2..N be
            // swept without their own condition being evaluated. Such predicates
            // must be spent via Reveal (which checks each input); context-free
            // predicates (P2PK, MSS, dust sweeps) keep the one-signature model.
            // Pre-V5: unchanged (inputs[0] only), so historical blocks stay valid.
            if height >= crate::core::types::V5_ACTIVATION_HEIGHT {
                let crate::core::types::Predicate::Script { bytecode } = &inputs[0].predicate;
                if crate::core::script::reads_per_input_context(bytecode) {
                    bail!("Consolidate predicate reads per-input context; spend via Reveal");
                }
            }
            if !verify_predicate(&inputs[0].predicate, witness, &commitment, height, outputs, inputs[0].value, inputs[0].commitment, &sums) {
                bail!("Predicate execution failed for Consolidate witness");
            }
            Ok(())
        }
    }
}

/// Read-only pre-check that the output coin IDs can be inserted without
/// collision: no duplicate within the outputs, and no output equal to a coin
/// that already exists and is not being spent by this same transaction.
///
/// # Reasoning
/// `apply_transaction` and `apply_transaction_no_sig_check` remove the spent
/// coins (and, before the replay-fix height, the commitment) and only THEN
/// insert the outputs, bailing with "Duplicate coin created" the moment an
/// insert collides — i.e. *after* state has already been mutated. Rust performs
/// no rollback, so a transaction that fails this late leaves the caller's state
/// partially modified. The block builders apply to a shared candidate with
/// `if apply_transaction(..).is_ok()`, so one such transaction corrupts the
/// candidate (its state root then mismatches every validator) even though it is
/// excluded from the block.
///
/// Running this check before any mutation makes both apply functions
/// all-or-nothing from the caller's perspective. It is a pure refactor of an
/// existing late failure to an early one: a transaction that would have bailed
/// still bails, a valid transaction is entirely unaffected, and the set of
/// valid blocks is unchanged — so this carries no consensus/fork implications.
pub fn check_output_coin_ids(
    state: &State,
    input_coin_ids: &[[u8; 32]],
    outputs: &[OutputData],
) -> Result<()> {
    let spent: std::collections::HashSet<[u8; 32]> = input_coin_ids.iter().copied().collect();
    let mut seen = std::collections::HashSet::new();
    for out in outputs {
        if let Some(cid) = out.coin_id() {
            if !seen.insert(cid) {
                bail!("Duplicate coin created");
            }
            if state.coins.contains(&cid) && !spent.contains(&cid) {
                bail!("Duplicate coin created");
            }
        }
    }
    Ok(())
}

/// Coinbase maturity: from [`COINBASE_MATURITY_ACTIVATION_HEIGHT`], refuse a
/// spend of a coinbase output fewer than [`COINBASE_MATURITY`] blocks old.
///
/// # Reasoning
/// Read-only, so it sits with the coin existence checks, before any
/// mutation. It reads `state.height`, the height of the block the spend is
/// in: the block being applied, or for the mempool the next one. A reward
/// the next block may spend stays spendable in every later one, so a spend
/// the mempool admits never matures out of validity.
///
/// # Formal Specification
/// ```text
/// Pre:  true
/// Post: result = Err(_) ⇔ state.height ≥ COINBASE_MATURITY_ACTIVATION_HEIGHT
///                         ∧ state.coinbase_matures_at(coin_id) ≠ None
/// ```
pub fn check_coinbase_maturity(state: &State, coin_id: &[u8; 32]) -> Result<()> {
    if state.height < COINBASE_MATURITY_ACTIVATION_HEIGHT {
        return Ok(());
    }
    if let Some(matures) = state.coinbase_matures_at(coin_id) {
        bail!(
            "Coinbase output {} is immature: spendable from block {} (this is block {})",
            hex::encode(coin_id),
            matures,
            state.height
        );
    }
    Ok(())
}

/// Apply a transaction that has already passed signature verification.
/// Skips the verify_predicate call — all other validation still runs.
///
/// All accumulator mutations use `is_v2 = is_v2_at(state.height)` (captured
/// once at function entry) so that within a single block every UTXO/SMT
/// update lives in the same hashing universe.
pub fn apply_transaction_no_sig_check(state: &mut State, tx: &Transaction) -> Result<()> {
    let v2 = crate::core::types::is_v2_at(state.height);

    match tx {
        Transaction::Commit { .. } | Transaction::Bond(_) => {
            // Commits are cheap — just delegate to the normal path
            apply_transaction(state, tx)
        }

        Transaction::Reveal { inputs, witnesses, outputs, salt, .. } => {
            if inputs.is_empty() { bail!("Transaction must spend at least one coin"); }
            if outputs.is_empty() { bail!("Transaction must create at least one new coin"); }
            if inputs.len() > MAX_TX_INPUTS { bail!("Too many inputs (max {})", MAX_TX_INPUTS); }
            if outputs.len() > MAX_TX_OUTPUTS { bail!("Too many outputs (max {})", MAX_TX_OUTPUTS); }
            if witnesses.len() != inputs.len() {
                bail!("Witness count must match input count");
            }

            let max_witness_size = MAX_SIGNATURE_SIZE * MAX_TX_INPUTS;
            if bincode::serialized_size(&witnesses).unwrap_or(u64::MAX) > max_witness_size as u64 {
                bail!("Witnesses payload exceeds maximum allowed size");
            }

            {
                let mut seen = std::collections::HashSet::new();
                for input in inputs {
                    if !seen.insert(input.coin_id()) {
                        bail!("Duplicate input coin");
                    }
                    if input.commitment.is_some() {
                        if input.value != 0 {
                            bail!("State Thread inputs must have a value of exactly 0");
                        }
                    }
                }
            }

            for (i, out) in outputs.iter().enumerate() {
                if out.value() == 0 {
                    if out.allows_zero_value() {
                        // Allowed: 0-value State Thread or DataBurn (for metadata backup, etc.)
                    } else {
                        bail!("Zero-value output {}", i);
                    }
                } else if !out.value().is_power_of_two() {
                    bail!("Invalid denomination: output {} value {} is not a power of 2", i, out.value());
                }
                if let OutputData::DataBurn { payload, .. } = out {
                    if payload.len() > crate::core::types::MAX_BURN_DATA_SIZE {
                        bail!("DataBurn payload exceeds max size of {} bytes", crate::core::types::MAX_BURN_DATA_SIZE);
                    }
                }
            }

            let in_sum = inputs.iter().try_fold(0u64, |acc, i| acc.checked_add(i.value))
                .ok_or_else(|| anyhow::anyhow!("Input value overflow"))?;
            let out_sum = outputs.iter().try_fold(0u64, |acc, o| acc.checked_add(o.value()))
                .ok_or_else(|| anyhow::anyhow!("Output value overflow"))?;
            if in_sum <= out_sum {
                bail!("Input value ({}) must exceed output value ({}) to pay fee", in_sum, out_sum);
            }

            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter()
                .map(|o| o.hash_for_commitment())
                .collect();
            let expected = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);

            if !state.commitments.contains(&expected) {
                bail!("No matching commitment found (expected {})", hex::encode(expected));
            }
            if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                if state.height.saturating_sub(commit_height) > COMMITMENT_TTL {
                    bail!(
                        "Commitment expired at consensus (committed at height {}, current {}, TTL {})",
                        commit_height, state.height, COMMITMENT_TTL
                    );
                }
            }
            // PREVENT COMMIT REPLAY ATTACK: Do not delete commitments after activation height.
            // Let the deterministic GC sweep them when their PoW naturally expires.
            if state.height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                state.commitments.remove(&expected, v2);
                state.commitment_heights.remove(&expected);
            }

            // Coin existence check still needed — sig verification doesn't touch state
            for input in inputs.iter() {
                let coin_id = input.coin_id();
                if !state.coins.contains(&coin_id) {
                    bail!("Coin {} not found or already spent", hex::encode(coin_id));
                }
                check_coinbase_maturity(state, &coin_id)?;
            }

            // NOTE: verify_predicate intentionally skipped here — already done in parallel

            // Final read-only gate before any mutation (see check_output_coin_ids).
            check_output_coin_ids(state, &input_coin_ids, outputs)?;

            for coin_id in &input_coin_ids {
                state.coins.remove(coin_id, v2);
            }

            for out in outputs {
                if let Some(coin_id) = out.coin_id() {
                    if !state.coins.insert(coin_id, v2) {
                        bail!("Duplicate coin created");
                    }
                }
            }

            {
                let mut hasher = blake3::Hasher::new();
                for coin_id in &input_coin_ids {
                    hasher.update(coin_id);
                }
                for hash in &output_commit_hashes {
                    hasher.update(hash);
                }
                hasher.update(salt);
                let tx_hash = *hasher.finalize().as_bytes();
                state.midstate = hash_concat(&state.midstate, &tx_hash);
            }

            Ok(())
        }
        Transaction::Consolidate { inputs, witness: _, outputs, salt, .. } => {
            if inputs.len() < 2 { bail!("Consolidate transactions must spend at least two coins"); }
            if outputs.is_empty() { bail!("Transaction must create at least one new coin"); }
            if inputs.len() > crate::core::types::MAX_CONSOLIDATE_INPUTS { bail!("Too many inputs (max {})", crate::core::types::MAX_CONSOLIDATE_INPUTS); }
            if outputs.len() > MAX_TX_OUTPUTS { bail!("Too many outputs (max {})", MAX_TX_OUTPUTS); }

            let first_addr = inputs[0].predicate.address();
            {
                let mut seen = std::collections::HashSet::new();
                for input in inputs {
                    if input.predicate.address() != first_addr {
                        bail!("Consolidate inputs must share the same address");
                    }
                    if !seen.insert(input.coin_id()) {
                        bail!("Duplicate input coin");
                    }
                    if input.commitment.is_some() {
                        if input.value != 0 {
                            bail!("State Thread inputs must have a value of exactly 0");
                        }
                    }
                }
            }

            for (i, out) in outputs.iter().enumerate() {
                if out.value() == 0 && !out.allows_zero_value() {
                    bail!("Zero-value output {}", i);
                } else if out.value() != 0 && !out.value().is_power_of_two() {
                    bail!("Invalid denomination: output {} value {} is not a power of 2", i, out.value());
                }
                if let OutputData::DataBurn { payload, .. } = out {
                    if payload.len() > crate::core::types::MAX_BURN_DATA_SIZE {
                        bail!("DataBurn payload exceeds max size");
                    }
                }
            }

            let in_sum = inputs.iter().try_fold(0u64, |acc, i| acc.checked_add(i.value)).ok_or_else(|| anyhow::anyhow!("Input value overflow"))?;
            let out_sum = outputs.iter().try_fold(0u64, |acc, o| acc.checked_add(o.value())).ok_or_else(|| anyhow::anyhow!("Output value overflow"))?;
            if in_sum <= out_sum {
                bail!("Input value ({}) must exceed output value ({}) to pay fee", in_sum, out_sum);
            }

            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
            let expected = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);

            if !state.commitments.contains(&expected) {
                bail!("No matching commitment found (expected {})", hex::encode(expected));
            }
            if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                if state.height.saturating_sub(commit_height) > crate::core::COMMITMENT_TTL {
                    bail!("Commitment expired at consensus");
                }
            }
            // PREVENT COMMIT REPLAY ATTACK: Do not delete commitments after activation height.
            // Let the deterministic GC sweep them when their PoW naturally expires.
            if state.height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                state.commitments.remove(&expected, v2);
                state.commitment_heights.remove(&expected);
            }
            for input in inputs.iter() {
                if !state.coins.contains(&input.coin_id()) {
                    bail!("Coin {} not found or already spent", hex::encode(input.coin_id()));
                }
                check_coinbase_maturity(state, &input.coin_id())?;
            }
            // Final read-only gate before any mutation (see check_output_coin_ids).
            check_output_coin_ids(state, &input_coin_ids, outputs)?;
            for coin_id in &input_coin_ids {
                state.coins.remove(coin_id, v2);
            }
            for out in outputs {
                if let Some(coin_id) = out.coin_id() {
                    if !state.coins.insert(coin_id, v2) {
                        bail!("Duplicate coin created");
                    }
                }
            }
            {
                let mut hasher = blake3::Hasher::new();
                for coin_id in &input_coin_ids { hasher.update(coin_id); }
                for hash in &output_commit_hashes { hasher.update(hash); }
                hasher.update(salt);
                state.midstate = hash_concat(&state.midstate, hasher.finalize().as_bytes());
            }

            Ok(())
        }
    }
}

/// Apply a transaction to the state, including signature verification.
///
/// This is the core state transition function for Reveal and Consolidate
/// transactions (Commit is handled separately above). It is also used
/// (via the no-sig-check variant) inside batch application after parallel
/// signature verification.
///
/// # Reasoning
///
/// Previous versions of this function performed accumulator mutations
/// (removing commitments, removing spent coins) *before* all input coin
/// existence checks and predicate executions had completed. If any of
/// those later checks failed with `bail!`, the `&mut State` was left in
/// a partially mutated state. Because `apply_batch_internal` aborts the
/// entire batch on error, this partial mutation could become durable,
/// violating the fundamental commit-reveal atomicity invariant and
/// corrupting the two UtxoAccumulators (coins + commitments).
///
/// This patch restructures the function so that **no observable mutation**
/// to the coin or commitment accumulators occurs until every check for
/// the transaction has succeeded. This makes the bad interleaving
/// statically impossible.
///
/// The same principle is applied to `apply_transaction_no_sig_check`.
///
/// # Formal Specification
///
/// ```text
/// Pre:
///   - tx is well-formed (value/power-of-2 checks, input/output counts, etc.)
///   - For Reveal/Consolidate:
///       * commitment (if present) exists in state.commitments and is not expired
///       * ∀ input ∈ tx.inputs : input.coin_id ∈ state.coins
///       * value conservation: sum(inputs) > sum(outputs)
///       * all predicates verify successfully against the provided witnesses
///
/// Post:
///   result = Ok(())  ⇒
///     (if tx is Reveal or Consolidate):
///       state.commitments'  = state.commitments \ {tx.commitment}          (pre-activation only)
///       state.coins'        = (state.coins \ tx.input_coin_ids) ∪ tx.new_coins
///       root(state.coins' ∪ state.commitments', v2) = declared midstate update
///
///   result = Err(_)  ⇒
///     state is completely unchanged (no accumulator mutations occurred)
/// ```
///
/// ```zed
///     ApplyTransaction
///     ----------------
///     ΔState
///     tx : Transaction
///     v2 : 𝔹
///
///     pre  tx_well_formed(tx)
///     pre  tx ∈ {Reveal, Consolidate} ⇒
///            tx.commitment ∈ commitments
///          ∧ ∀ cid ∈ tx.inputs • cid ∈ coins
///          ∧ value_sum(tx.inputs) > value_sum(tx.outputs)
///
///     post result = Ok(()) ⇒
///            (tx ∈ {Reveal, Consolidate} ⇒
///               commitments' = commitments \ {tx.commitment}
///             ∧ coins' = (coins \ tx.input_coin_ids) ∪ tx.new_coins
///             ∧ root(coins' ∪ commitments', v2) updated correctly)
///
///     post result = Err(_) ⇒ (coins' = coins ∧ commitments' = commitments)
/// ```
///
/// # Safety / Invariants
/// - The two UtxoAccumulators (coins and commitments) are only mutated
///   together or not at all for any single transaction.
/// - On error, the caller (apply_batch_internal or direct callers) sees
///   a completely unmodified State.
pub fn apply_transaction(state: &mut State, tx: &Transaction) -> Result<()> {
    let v2 = crate::core::types::is_v2_at(state.height);

    match tx {
        Transaction::Commit { commitment, spam_nonce } => {
            validate_commit_pow(commitment, *spam_nonce, state)?;
            if !state.commitments.insert(*commitment, v2) {
                bail!("Duplicate commitment");
            }
            state.commitment_heights.insert(*commitment, state.height);

            // O(log H) expiration tracking
            let mut list = state.expirations.get(&state.height).cloned().unwrap_or_default();
            list.push(*commitment);
            state.expirations.insert(state.height, list);

            state.midstate = hash_concat(&state.midstate, commitment);
            Ok(())
        }

        // Bond transactions only join the midstate here. Their rules run
        // against bond state after the block's other transactions
        // (`core::bonds::prepare`, from `apply_batch_internal`).
        Transaction::Bond(b) => {
            state.midstate = hash_concat(&state.midstate, &crate::core::bonds::commit_hash(b));
            Ok(())
        }

        Transaction::Reveal { inputs, witnesses, outputs, salt, .. } => {
            if inputs.is_empty() {
                bail!("Transaction must spend at least one coin");
            }
            if outputs.is_empty() {
                bail!("Transaction must create at least one new coin");
            }
            if inputs.len() > MAX_TX_INPUTS {
                bail!("Too many inputs (max {})", MAX_TX_INPUTS);
            }
            if outputs.len() > MAX_TX_OUTPUTS {
                bail!("Too many outputs (max {})", MAX_TX_OUTPUTS);
            }

            if witnesses.len() != inputs.len() {
                bail!("Witness count must match input count");
            }

            let max_witness_size = MAX_SIGNATURE_SIZE * MAX_TX_INPUTS;
            if bincode::serialized_size(&witnesses).unwrap_or(u64::MAX) > max_witness_size as u64 {
                bail!("Witnesses payload exceeds maximum allowed size");
            }

            {
                let mut seen = std::collections::HashSet::new();
                for input in inputs {
                    if !seen.insert(input.coin_id()) {
                        bail!("Duplicate input coin");
                    }
                    if input.commitment.is_some() {
                        if input.value != 0 {
                            bail!("State Thread inputs must have a value of exactly 0");
                        }
                    }
                }
            }
            // 1. Validate all output values are power of 2 and nonzero
            for (i, out) in outputs.iter().enumerate() {
                if out.value() == 0 {
                    if out.allows_zero_value() { 
                        // Allowed: 0-value State Thread
                    } else {
                        bail!("Zero-value output {}", i);
                    }
                } else if !out.value().is_power_of_two() {
                    bail!("Invalid denomination: output {} value {} is not a power of 2", i, out.value());
                }
                if let OutputData::DataBurn { payload, .. } = out {
                    if payload.len() > crate::core::types::MAX_BURN_DATA_SIZE {
                        bail!("DataBurn payload exceeds max size of {} bytes", crate::core::types::MAX_BURN_DATA_SIZE);
                    }
                }
            }

            // 2. Value conservation: sum(inputs) > sum(outputs)
            let in_sum = inputs.iter().try_fold(0u64, |acc, i| acc.checked_add(i.value)).ok_or_else(|| anyhow::anyhow!("Input value overflow"))?;
            let out_sum = outputs.iter().try_fold(0u64, |acc, o| acc.checked_add(o.value())).ok_or_else(|| anyhow::anyhow!("Output value overflow"))?;
            if in_sum <= out_sum {
                bail!(
                    "Input value ({}) must exceed output value ({}) to pay fee",
                    in_sum, out_sum
                );
            }

            // 3. Compute commitment hashes
            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();

            // 4. Verify commitment exists, is not expired, and matches
            let expected = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);
            if !state.commitments.contains(&expected) {
                bail!(
                    "No matching commitment found (expected {})",
                    hex::encode(expected)
                );
            }
            if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                if state.height.saturating_sub(commit_height) > COMMITMENT_TTL {
                    bail!(
                        "Commitment expired at consensus (committed at height {}, current {}, TTL {})",
                        commit_height, state.height, COMMITMENT_TTL
                    );
                }
            }

            // 5. Verify each input coin exists and executes cleanly against its Predicate
            //    (ALL checks must pass before any accumulator mutation)
            let sums = covenant_input_sums(inputs);
            for (i, (input, witness)) in inputs.iter().zip(witnesses.iter()).enumerate() {
                let coin_id = input.coin_id();
                if !state.coins.contains(&coin_id) {
                    bail!("Coin {} not found or already spent", hex::encode(coin_id));
                }
                check_coinbase_maturity(state, &coin_id)?;

                // Script Execution Engine
                if !verify_predicate(&input.predicate, witness, &expected, state.height, outputs, input.value, input.commitment, &sums) {
                    bail!("Predicate execution failed for input {}", i);
                }
            }

            // Final read-only gate: outputs must be insertable. Checked here,
            // before any mutation, so a collision cannot leave state partially
            // modified (see check_output_coin_ids).
            check_output_coin_ids(state, &input_coin_ids, outputs)?;

            // === ALL CHECKS PASSED — NOW PERFORM MUTATIONS (atomic from the caller's perspective) ===

            // PREVENT COMMIT REPLAY ATTACK: Do not delete commitments after activation height.
            // Let the deterministic GC sweep them when their PoW naturally expires.
            if state.height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                state.commitments.remove(&expected, v2);
                state.commitment_heights.remove(&expected);
            }

            // 6. Remove spent coins.
            //
            // NOTE: this must NOT write `state.burned_wots`. The validator path
            // (apply_batch_internal -> apply_transaction_no_sig_check) never
            // populates burned_wots, yet the V4 state root commits to it. The
            // block-template builder (finish_template) applies via this function,
            // so burning here made the template's state root include this block's
            // keys while every validator computed the root over an empty
            // burned_wots -> guaranteed "state root mismatch" for every
            // template-built block at height >= V4. Keeping this function's state
            // effect identical to apply_transaction_no_sig_check restores the
            // invariant the two are documented to share. burned_wots therefore
            // stays empty everywhere (its root is a constant in the state-root
            // formula), so this changes no accepted block and needs no fork.
            // One-time-key reuse is enforced separately (see apply_batch_internal).
            for input in inputs.iter() {
                state.coins.remove(&input.coin_id(), v2);
            }

            // 7. Add new coins (Ignore DataBurns, protecting the SMT!)
            for out in outputs {
                if let Some(coin_id) = out.coin_id() {
                    if !state.coins.insert(coin_id, v2) {
                        bail!("Duplicate coin created");
                    }
                }
            }

            // 8. Update midstate (SegWit: witnesses are explicitly excluded.
            //    The Commit phase already binds inputs, outputs, and salt via
            //    compute_commitment, so the transaction cannot be malleated.
            //    Excluding witnesses keeps apply_transaction in sync with
            //    apply_transaction_no_sig_check and Batch::header().)
            {
                let mut hasher = blake3::Hasher::new();
                for coin_id in &input_coin_ids { hasher.update(coin_id); }
                for hash in &output_commit_hashes { hasher.update(hash); }
                hasher.update(salt);
                let tx_hash = *hasher.finalize().as_bytes();
                state.midstate = hash_concat(&state.midstate, &tx_hash);
            }

            Ok(())
        }
        Transaction::Consolidate { inputs, witness, outputs, salt, .. } => {
            if inputs.len() < 2 { bail!("Consolidate transactions must spend at least two coins"); }

            if outputs.is_empty() { bail!("Transaction must create at least one new coin"); }
            if inputs.len() > crate::core::types::MAX_CONSOLIDATE_INPUTS { bail!("Too many inputs (max {})", crate::core::types::MAX_CONSOLIDATE_INPUTS); }
            if outputs.len() > MAX_TX_OUTPUTS { bail!("Too many outputs (max {})", MAX_TX_OUTPUTS); }

            let first_addr = inputs[0].predicate.address();
            {
                let mut seen = std::collections::HashSet::new();
                for input in inputs {
                    if input.predicate.address() != first_addr {
                        bail!("Consolidate inputs must share the same address");
                    }
                    if !seen.insert(input.coin_id()) {
                        bail!("Duplicate input coin");
                    }
                    if input.commitment.is_some() && input.value != 0 {
                        bail!("State Thread inputs must have a value of exactly 0");
                    }
                }
            }

            for (i, out) in outputs.iter().enumerate() {
                if out.value() == 0 && !out.allows_zero_value() {
                    bail!("Zero-value output {}", i);
                } else if out.value() != 0 && !out.value().is_power_of_two() {
                    bail!("Invalid denomination: output {} value {} is not a power of 2", i, out.value());
                }
                if let OutputData::DataBurn { payload, .. } = out {
                    if payload.len() > crate::core::types::MAX_BURN_DATA_SIZE {
                        bail!("DataBurn payload exceeds max size");
                    }
                }
            }

            let in_sum = inputs.iter().try_fold(0u64, |acc, i| acc.checked_add(i.value)).ok_or_else(|| anyhow::anyhow!("Input value overflow"))?;
            let out_sum = outputs.iter().try_fold(0u64, |acc, o| acc.checked_add(o.value())).ok_or_else(|| anyhow::anyhow!("Output value overflow"))?;
            if in_sum <= out_sum {
                bail!("Input value ({}) must exceed output value ({}) to pay fee", in_sum, out_sum);
            }

            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
            let expected = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);

            if !state.commitments.contains(&expected) {
                bail!("No matching commitment found (expected {})", hex::encode(expected));
            }
            if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                if state.height.saturating_sub(commit_height) > COMMITMENT_TTL {
                    bail!("Commitment expired at consensus");
                }
            }

            // All checks first
            for input in inputs.iter() {
                let coin_id = input.coin_id();
                if !state.coins.contains(&coin_id) {
                    bail!("Coin {} not found or already spent", hex::encode(coin_id));
                }
                check_coinbase_maturity(state, &coin_id)?;
            }

            let sums = covenant_input_sums(inputs);
            // From V5, reject a Consolidate whose shared predicate reads per-input
            // context (see verify_transaction_sigs for the rationale). Pre-V5:
            // unchanged.
            if state.height >= crate::core::types::V5_ACTIVATION_HEIGHT {
                let crate::core::types::Predicate::Script { bytecode } = &inputs[0].predicate;
                if crate::core::script::reads_per_input_context(bytecode) {
                    bail!("Consolidate predicate reads per-input context; spend via Reveal");
                }
            }
            if !verify_predicate(&inputs[0].predicate, witness, &expected, state.height, outputs, inputs[0].value, inputs[0].commitment, &sums) {
                bail!("Predicate execution failed for Consolidate witness");
            }

            // Final read-only gate before any mutation (see check_output_coin_ids).
            check_output_coin_ids(state, &input_coin_ids, outputs)?;

            // === ALL CHECKS PASSED — NOW PERFORM MUTATIONS ===
            if state.height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                state.commitments.remove(&expected, v2);
                state.commitment_heights.remove(&expected);
            }

            for coin_id in &input_coin_ids { state.coins.remove(coin_id, v2); }

            // Do NOT write state.burned_wots here — see the matching note in the
            // Reveal arm. Burning in this function (used by the block-template
            // builder) but not in apply_transaction_no_sig_check (used by the
            // validator) is exactly what diverged the template state root from
            // consensus at height >= V4.

            for out in outputs {
                if let Some(coin_id) = out.coin_id() {
                    if !state.coins.insert(coin_id, v2) { bail!("Duplicate coin created"); }
                }
            }
            {
                let mut hasher = blake3::Hasher::new();
                for coin_id in &input_coin_ids { hasher.update(coin_id); }
                for hash in &output_commit_hashes { hasher.update(hash); }
                hasher.update(salt);
                state.midstate = hash_concat(&state.midstate, hasher.finalize().as_bytes());
            }

            Ok(())
        }
    }
}

/// Per-predicate input totals for a transaction, keyed by predicate address.
///
/// # Reasoning
/// `OP_SUM_INPUT_VALUE` needs "how much value does this transaction spend from
/// coins guarded by *my* predicate". Computing that inside `verify_predicate`
/// would rescan every input for every input — O(n^2) address hashes, and with
/// `MAX_BATCH_INPUTS = 1024` that is a cheap denial-of-service. Building the
/// map once per transaction keeps verification linear.
///
/// Only `Predicate::Script` inputs are counted; nothing else can observe the
/// value, so hashing their addresses would be wasted work.
///
/// # Formal Specification
/// ```text
/// Pre:  true
/// Post: ∀ a ∈ dom(m) • m(a) = Σ { i.value | i ∈ inputs ∧ i.predicate.address() = a
///                                           ∧ i.predicate is Script }
///       overflow ⇒ m(a) = u64::MAX  (saturating; see below)
/// ```
///
/// # Safety / Invariants
/// - **Saturating, not wrapping.** A sum that overflows `u64` saturates to
///   `u64::MAX`, which makes remainder rules demand *more* value, never less.
///   Failure is always in the direction that protects the covenant's owner.
fn covenant_input_sums(inputs: &[InputReveal]) -> std::collections::HashMap<[u8; 32], u64> {
    let mut sums: std::collections::HashMap<[u8; 32], u64> = std::collections::HashMap::new();
    for input in inputs {
        if matches!(input.predicate, Predicate::Script { .. }) {
            let entry = sums.entry(input.predicate.address()).or_insert(0);
            *entry = entry.saturating_add(input.value);
        }
    }
    sums
}

/// Execute a Witness against a Predicate via the MidstateScript VM.
fn verify_predicate(
    predicate: &Predicate,
    witness: &Witness,
    commitment: &[u8; 32],
    current_height: u64,
    outputs: &[OutputData],
    input_value: u64,
    input_state: Option<[u8; 32]>,
    sums: &std::collections::HashMap<[u8; 32], u64>,
) -> bool {
    match (predicate, witness) {
        (Predicate::Script { bytecode }, Witness::ScriptInputs(inputs)) => {
            let this_address = predicate.address();
            // Falls back to this input's own value so a single-coin spend
            // behaves identically whether or not the map was populated.
            let sum_input_value = sums.get(&this_address).copied().unwrap_or(input_value);
            let ctx = script::ExecContext {
                commitment,
                height: current_height,
                outputs,
                input_value,
                input_state,
                this_address,
                sum_input_value,
            };
            script::execute_script(bytecode, inputs, &ctx).is_ok()
        }
    }
}

/// Validate a transaction without applying it (read-only consensus check).
pub fn validate_transaction(state: &State, tx: &Transaction) -> Result<()> {
    match tx {
        Transaction::Bond(_) => {
            bail!("bond transactions are not mempool transactions (submit them to /bond/submit)")
        }
        Transaction::Commit { commitment, spam_nonce } => {
            validate_commit_pow(commitment, *spam_nonce, state)?;
            if state.commitments.contains(commitment) {
                bail!("Duplicate commitment");
            }
            Ok(())
        }

        Transaction::Reveal { inputs, witnesses, outputs, salt, .. } => {
            if inputs.is_empty() {
                bail!("Must spend at least one coin");
            }
            if outputs.is_empty() {
                bail!("Must create at least one coin");
            }
            if inputs.len() > MAX_TX_INPUTS {
                bail!("Too many inputs (max {})", MAX_TX_INPUTS);
            }
            if outputs.len() > MAX_TX_OUTPUTS {
                bail!("Too many outputs (max {})", MAX_TX_OUTPUTS);
            }

            if witnesses.len() != inputs.len() {
                bail!("Witness count must match input count");
            }

            let max_witness_size = MAX_SIGNATURE_SIZE * MAX_TX_INPUTS;
            if bincode::serialized_size(&witnesses).unwrap_or(u64::MAX) > max_witness_size as u64 {
                bail!("Witnesses payload exceeds maximum allowed size");
            }

            {
                let mut seen = std::collections::HashSet::new();
                for input in inputs {
                    if !seen.insert(input.coin_id()) {
                        bail!("Duplicate input coin");
                    }
                    if input.commitment.is_some() {
                        if input.value != 0 {
                            bail!("State Thread inputs must have a value of exactly 0");
                        }
                    }
                }
            }
            for (i, out) in outputs.iter().enumerate() {
                if out.value() == 0 {
                    if out.allows_zero_value() {
                        // Allowed: 0-value State Thread or DataBurn (for metadata backup, etc.)
                    } else {
                        bail!("Zero-value output {}", i);
                    }
                } else if !out.value().is_power_of_two() {
                    bail!("Invalid denomination: output {} value {} is not a power of 2", i, out.value());
                }
                if let OutputData::DataBurn { payload, .. } = out {
                    if payload.len() > crate::core::types::MAX_BURN_DATA_SIZE {
                        bail!("DataBurn payload exceeds max size of {} bytes", crate::core::types::MAX_BURN_DATA_SIZE);
                    }
                }
            }

            let in_sum = inputs.iter().try_fold(0u64, |acc, i| acc.checked_add(i.value)).ok_or_else(|| anyhow::anyhow!("Input value overflow"))?;
            let out_sum = outputs.iter().try_fold(0u64, |acc, o| acc.checked_add(o.value())).ok_or_else(|| anyhow::anyhow!("Output value overflow"))?;
            if in_sum <= out_sum {
                bail!("Input value must exceed output value");
            }

            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();

            let expected = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);
            if !state.commitments.contains(&expected) {
                bail!("No matching commitment found");
            }

            // Check commitment hasn't expired
            if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                if state.height.saturating_sub(commit_height) > COMMITMENT_TTL {
                    bail!("Commitment expired (committed at height {}, current {})", commit_height, state.height);
                }
            }
            // 5. Verify each Witness executes cleanly against its Predicate
            let sums = covenant_input_sums(inputs);
            for (i, (input, witness)) in inputs.iter().zip(witnesses.iter()).enumerate() {
                let coin_id = input.coin_id();
                if !state.coins.contains(&coin_id) {
                    bail!("Coin {} not found", hex::encode(coin_id));
                }
                check_coinbase_maturity(state, &coin_id)?;
                if !verify_predicate(&input.predicate, witness, &expected, state.height, outputs, input.value, input.commitment, &sums) {
                    bail!("Predicate execution failed for input {}", i);
                }
            }

            // Reject structurally-unappliable output coin IDs at validation time
            // too, so relay/re-add/prune agree with apply (see check_output_coin_ids).
            check_output_coin_ids(state, &input_coin_ids, outputs)?;

            Ok(())
        }
        Transaction::Consolidate { inputs, witness, outputs, salt, .. } => {
            // The same floor as both apply paths. Admitting a one-input
            // Consolidate that no block can include lets it sit at the top of
            // the fee order for its whole TTL, never paying its fee.
            if inputs.len() < 2 { bail!("Consolidate transactions must spend at least two coins"); }
            if outputs.is_empty() { bail!("Must create at least one coin"); }
            if inputs.len() > crate::core::types::MAX_CONSOLIDATE_INPUTS { bail!("Too many inputs (max {})", crate::core::types::MAX_CONSOLIDATE_INPUTS); }
            if outputs.len() > MAX_TX_OUTPUTS { bail!("Too many outputs (max {})", MAX_TX_OUTPUTS); }

            let first_addr = inputs[0].predicate.address();
            {
                let mut seen = std::collections::HashSet::new();
                for input in inputs {
                    if input.predicate.address() != first_addr { bail!("Consolidate inputs must share the same address"); }
                    if !seen.insert(input.coin_id()) { bail!("Duplicate input coin"); }
                    if input.commitment.is_some() && input.value != 0 { bail!("State Thread inputs must have a value of exactly 0"); }
                }
            }
            for (i, out) in outputs.iter().enumerate() {
                if out.value() == 0 && !out.allows_zero_value() {
                    bail!("Zero-value output {}", i);
                } else if out.value() != 0 && !out.value().is_power_of_two() {
                    bail!("Invalid denomination: output {} value {} is not a power of 2", i, out.value());
                }
                if let OutputData::DataBurn { payload, .. } = out {
                    if payload.len() > crate::core::types::MAX_BURN_DATA_SIZE { bail!("DataBurn payload exceeds max size"); }
                }
            }

            let in_sum = inputs.iter().try_fold(0u64, |acc, i| acc.checked_add(i.value)).ok_or_else(|| anyhow::anyhow!("Input value overflow"))?;
            let out_sum = outputs.iter().try_fold(0u64, |acc, o| acc.checked_add(o.value())).ok_or_else(|| anyhow::anyhow!("Output value overflow"))?;
            if in_sum <= out_sum { bail!("Input value must exceed output value"); }

            let input_coin_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
            let output_commit_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
            let expected = compute_commitment(&input_coin_ids, &output_commit_hashes, salt);

            if !state.commitments.contains(&expected) { bail!("No matching commitment found"); }
            if let Some(&commit_height) = state.commitment_heights.get(&expected) {
                if state.height.saturating_sub(commit_height) > COMMITMENT_TTL {
                    bail!("Commitment expired (committed at height {}, current {})", commit_height, state.height);
                }
            }

            for input in inputs.iter() {
                let coin_id = input.coin_id();
                if !state.coins.contains(&coin_id) { bail!("Coin {} not found", hex::encode(coin_id)); }
                check_coinbase_maturity(state, &coin_id)?;
            }
            let sums = covenant_input_sums(inputs);
            // From V5, reject a Consolidate whose shared predicate reads per-input
            // context (see verify_transaction_sigs for the rationale). Pre-V5:
            // unchanged.
            if state.height >= crate::core::types::V5_ACTIVATION_HEIGHT {
                let crate::core::types::Predicate::Script { bytecode } = &inputs[0].predicate;
                if crate::core::script::reads_per_input_context(bytecode) {
                    bail!("Consolidate predicate reads per-input context; spend via Reveal");
                }
            }
            if !verify_predicate(&inputs[0].predicate, witness, &expected, state.height, outputs, inputs[0].value, inputs[0].commitment, &sums) {
                bail!("Predicate execution failed for Consolidate witness");
            }
            check_output_coin_ids(state, &input_coin_ids, outputs)?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mmr::UtxoAccumulator;
    use crate::core::wots;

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

    /// Mine a commit nonce the way the node actually does.
    ///
    /// This deliberately calls production `mine_pow` rather than reimplementing
    /// the hash. The previous local version computed `hash(commitment || nonce)`,
    /// omitting the height prefix the validator mixes in, so it produced nonces
    /// that could never validate at any difficulty — and it silently survived a
    /// V2 and a V3 fork because the rejection tests still passed.
    fn mine_commit_nonce_at(commitment: &[u8; 32], state: &crate::core::State) -> u64 {
        mine_pow(commitment, MIN_COMMIT_POW_BITS, state.height, [0u8; 32]).expect("a nonce at test difficulty")
    }

    fn mine_commit_nonce(commitment: &[u8; 32]) -> u64 {
        mine_commit_nonce_at(commitment, &empty_state())
    }

    #[test]
    fn commit_pow_valid_nonce_passes() {
        let commitment = hash(b"test commitment");
        let nonce = mine_commit_nonce(&commitment);
        let state = empty_state();
        // Tests use V1 path (height 0), where target_height in nonce is unused.
        assert!(validate_commit_pow(&commitment, nonce, &state).is_ok());
    }

    #[test]
    fn commit_pow_invalid_nonce_fails() {
        let commitment = hash(b"test commitment");
        let state = empty_state();
        // Find a nonce that does NOT meet the PoW threshold
        let mut bad_nonce = 0u64;
        loop {
            let h = hash_concat(&commitment, &bad_nonce.to_le_bytes());
            if count_leading_zeros(&h) < MIN_COMMIT_POW_BITS {
                break;
            }
            bad_nonce += 1;
        }
        assert!(validate_commit_pow(&commitment, bad_nonce, &state).is_err());
    }

    #[test]
    fn commit_pow_benchmark() {
        // Measure time to mine a valid nonce — should be ~10-50ms
        let commitment = hash(b"benchmark commitment");
        let start = std::time::Instant::now();
        let nonce = mine_commit_nonce(&commitment);
        let elapsed = start.elapsed();
        let state = empty_state();
        assert!(validate_commit_pow(&commitment, nonce, &state).is_ok());
        eprintln!("Commit PoW mining took {:?} (nonce: {})", elapsed, nonce);
        assert!(elapsed.as_secs() < 5, "PoW took too long: {:?}", elapsed);
    }

    #[test]
    fn validate_transaction_rejects_bad_commit_pow() {
        let state = empty_state();
        let commitment = hash(b"reject test");
        // Find an invalid nonce
        let mut bad_nonce = 0u64;
        loop {
            let h = hash_concat(&commitment, &bad_nonce.to_le_bytes());
            if count_leading_zeros(&h) < MIN_COMMIT_POW_BITS {
                break;
            }
            bad_nonce += 1;
        }
        let tx = Transaction::Commit { commitment, spam_nonce: bad_nonce };
        assert!(validate_transaction(&state, &tx).is_err());
    }

    #[test]
    fn validate_transaction_accepts_good_commit_pow() {
        let state = empty_state();
        let commitment = hash(b"accept test");
        let nonce = mine_commit_nonce(&commitment);
        let tx = Transaction::Commit { commitment, spam_nonce: nonce };
        assert!(validate_transaction(&state, &tx).is_ok());
    }

    // ── Full Commit + Reveal flow ───────────────────────────────────────

    /// Helper: create a state with a spendable coin, returning (state, seed, coin_id, salt).
    fn state_with_coin(value: u64) -> (State, [u8; 32], [u8; 32], [u8; 32]) {
        let mut state = empty_state();
        let v2 = crate::core::types::is_v2_at(state.height);
        let seed: [u8; 32] = [0x42; 32];
        let owner_pk = wots::keygen(&seed);
        let address = compute_address(&owner_pk);
        let salt = hash(b"test salt");
        let coin_id = compute_coin_id(&address, value, &salt);
        state.coins.insert(coin_id, v2);
        (state, seed, coin_id, salt)
    }

    fn do_commit(state: &mut State, input_ids: &[[u8; 32]], output_ids: &[[u8; 32]], salt: &[u8; 32]) -> [u8; 32] {
        let commitment = compute_commitment(input_ids, output_ids, salt);
        let nonce = mine_commit_nonce(&commitment);
        let tx = Transaction::Commit { commitment, spam_nonce: nonce };
        apply_transaction(state, &tx).unwrap();
        commitment
    }

    #[test]
    fn full_commit_reveal_flow() {
        let (mut state, seed, coin_id, input_salt) = state_with_coin(16);

        // Build output
        let out_addr = hash(b"recipient");
        let out_salt: [u8; 32] = [0x11; 32];
        let output = OutputData::Standard { address: out_addr, value: 8, salt: out_salt };
        let output_coin_id = output.coin_id();

        // Commit
        let commit_salt: [u8; 32] = [0x22; 32];
        let commitment = do_commit(
            &mut state,
            &[coin_id],
            &[output_coin_id.unwrap()],
            &commit_salt,
        );

        // Reveal
        let owner_pk = wots::keygen(&seed);
        let sig = wots::sign(&seed, &commitment);
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&owner_pk),
                value: 16,
                salt: input_salt,
                commitment: None,
            }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        };
        apply_transaction(&mut state, &tx).unwrap();

        // Input coin spent
        assert!(!state.coins.contains(&coin_id));
        // Output coin created
        assert!(state.coins.contains(&output_coin_id.unwrap()));
    }

    #[test]
    fn reveal_rejects_without_commit() {
        let (mut state, seed, _coin_id, input_salt) = state_with_coin(16);
        let owner_pk = wots::keygen(&seed);
        let output = OutputData::Standard { address: hash(b"r"), value: 8, salt: [0; 32] };
        let fake_commitment = hash(b"not committed");
        let sig = wots::sign(&seed, &fake_commitment);

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: [0; 32],
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_wrong_signature() {
        let (mut state, seed, coin_id, input_salt) = state_with_coin(16);
        let owner_pk = wots::keygen(&seed);
        let output = OutputData::Standard { address: hash(b"r"), value: 8, salt: [0; 32] };
        let commit_salt: [u8; 32] = [0x33; 32];
        let commitment = do_commit(&mut state, &[coin_id], &[output.coin_id().unwrap()], &commit_salt);

        // Sign with wrong key
        let wrong_seed: [u8; 32] = [0xFF; 32];
        let bad_sig = wots::sign(&wrong_seed, &commitment);

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&bad_sig))],
            outputs: vec![output],
            salt: commit_salt,
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_nonexistent_coin() {
        let mut state = empty_state();
        let seed: [u8; 32] = [0x42; 32];
        let owner_pk = wots::keygen(&seed);
        let input_salt = [0u8; 32];
        let address = compute_address(&owner_pk);
        let coin_id = compute_coin_id(&address, 16, &input_salt);
        // Do NOT insert coin into state

        let output = OutputData::Standard { address: hash(b"r"), value: 8, salt: [0; 32] };
        let commit_salt = [1u8; 32];

        // Commit is allowed (doesn't check coins)
        let commitment = do_commit(&mut state, &[coin_id], &[output.coin_id().unwrap()], &commit_salt);
        let sig = wots::sign(&seed, &commitment);

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    // ── Value conservation ──────────────────────────────────────────────

    #[test]
    fn reveal_rejects_output_exceeding_input() {
        let (mut state, seed, coin_id, input_salt) = state_with_coin(8);
        let owner_pk = wots::keygen(&seed);
        let output = OutputData::Standard { address: hash(b"r"), value: 8, salt: [0; 32] };
        let commit_salt = [0u8; 32];
        let commitment = do_commit(&mut state, &[coin_id], &[output.coin_id().unwrap()], &commit_salt);
        let sig = wots::sign(&seed, &commitment);

        // output value == input value, no fee → rejected
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 8, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    // ── Edge cases ──────────────────────────────────────────────────────

    #[test]
    fn reveal_rejects_empty_inputs() {
        let mut state = empty_state();
        let tx = Transaction::Reveal {
            inputs: vec![],
            witnesses: vec![],
            outputs: vec![OutputData::Standard { address: [0; 32], value: 1, salt: [0; 32] }],
            salt: [0; 32],
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_empty_outputs() {
        let (mut state, seed, _coin_id, input_salt) = state_with_coin(8);
        let owner_pk = wots::keygen(&seed);
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 8, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(vec![0; wots::SIG_SIZE])],
            outputs: vec![],
            salt: [0; 32],
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_mismatched_sig_count() {
        let (mut state, seed, _coin_id, input_salt) = state_with_coin(8);
        let owner_pk = wots::keygen(&seed);
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 8, salt: input_salt , commitment: None }],
            witnesses: vec![], // 0 sigs for 1 input
            outputs: vec![OutputData::Standard { address: [0; 32], value: 4, salt: [0; 32] }],
            salt: [0; 32],
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_zero_value_output() {
        let (mut state, seed, coin_id, input_salt) = state_with_coin(8);
        let owner_pk = wots::keygen(&seed);
        let output = OutputData::Standard { address: hash(b"r"), value: 0, salt: [0; 32] };
        let commit_salt = [0u8; 32];
        let commitment = do_commit(&mut state, &[coin_id], &[output.coin_id().unwrap()], &commit_salt);
        let sig = wots::sign(&seed, &commitment);

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 8, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_non_power_of_two_output() {
        let (mut state, seed, coin_id, input_salt) = state_with_coin(16);
        let owner_pk = wots::keygen(&seed);
        let output = OutputData::Standard { address: hash(b"r"), value: 3, salt: [0; 32] };
        let commit_salt = [0u8; 32];
        let commitment = do_commit(&mut state, &[coin_id], &[output.coin_id().unwrap()], &commit_salt);
        let sig = wots::sign(&seed, &commitment);

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs: vec![output],
            salt: commit_salt,
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn reveal_rejects_duplicate_inputs() {
        let (mut state, seed, _coin_id, input_salt) = state_with_coin(16);
        let owner_pk = wots::keygen(&seed);
        let same_input = InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None };
        let tx = Transaction::Reveal {
            inputs: vec![same_input.clone(), same_input],
            witnesses: vec![Witness::sig(vec![0; wots::SIG_SIZE]), Witness::sig(vec![0; wots::SIG_SIZE])],
            outputs: vec![OutputData::Standard { address: [0; 32], value: 16, salt: [0; 32] }],
            salt: [0; 32],
        };
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    #[test]
    fn double_spend_prevented() {
        let (mut state, seed, coin_id, input_salt) = state_with_coin(16);
        let owner_pk = wots::keygen(&seed);

        // First spend
        let out1 = OutputData::Standard { address: hash(b"r1"), value: 8, salt: [1; 32] };
        let salt1 = [0xA0; 32];
        let commitment1 = do_commit(&mut state, &[coin_id], &[out1.coin_id().unwrap()], &salt1);
        let sig1 = wots::sign(&seed, &commitment1);
        let tx1 = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig1))],
            outputs: vec![out1],
            salt: salt1,
        };
        apply_transaction(&mut state, &tx1).unwrap();

        // Second spend of same coin should fail
        let out2 = OutputData::Standard { address: hash(b"r2"), value: 4, salt: [2; 32] };
        let salt2 = [0xB0; 32];
        let commitment2 = do_commit(&mut state, &[coin_id], &[out2.coin_id().unwrap()], &salt2);
        let sig2 = wots::sign(&seed, &commitment2);
        let tx2 = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value: 16, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig2))],
            outputs: vec![out2],
            salt: salt2,
        };
        assert!(apply_transaction(&mut state, &tx2).is_err());
    }

    // ── MSS signature path ──────────────────────────────────────────────

    #[test]
    fn reveal_with_mss_signature() {
        use crate::core::mss;

        let mut state = empty_state();
        let v2 = crate::core::types::is_v2_at(state.height);
        let mss_seed = hash(b"mss test seed");
        let mut keypair = mss::keygen(&mss_seed, 4).unwrap();
        let master_pk = keypair.public_key(); // this is the owner_pk

        // The address = hash(master_pk)
        let address = compute_address(&master_pk);
        let input_salt = hash(b"mss coin salt");
        let value = 16u64;
        let coin_id = compute_coin_id(&address, value, &input_salt);
        state.coins.insert(coin_id, v2);

        let output = OutputData::Standard { address: hash(b"dest"), value: 8, salt: [0; 32] };
        let commit_salt = [0xCC; 32];
        let commitment = do_commit(&mut state, &[coin_id], &[output.coin_id().unwrap()], &commit_salt);

        // Sign with MSS
        let mss_sig = keypair.sign(&commitment).unwrap();
        let sig_bytes = mss_sig.to_bytes();

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&master_pk), value, salt: input_salt , commitment: None }],
            witnesses: vec![Witness::sig(sig_bytes)],
            outputs: vec![output],
            salt: commit_salt,
        };
        apply_transaction(&mut state, &tx).unwrap();
        assert!(!state.coins.contains(&coin_id));
    }

    // ── Duplicate commitment ────────────────────────────────────────────

    #[test]
    fn commit_duplicate_rejected() {
        let mut state = empty_state();
        let commitment = hash(b"dup commit");
        let nonce = mine_commit_nonce(&commitment);
        let tx = Transaction::Commit { commitment, spam_nonce: nonce };

        apply_transaction(&mut state, &tx.clone()).unwrap();
        assert!(apply_transaction(&mut state, &tx).is_err());
    }

    // ── validate_transaction (read-only) ────────────────────────────────

    #[test]
    fn validate_commit_does_not_mutate() {
        let state = empty_state();
        let commitment = hash(b"validate only");
        let nonce = mine_commit_nonce(&commitment);
        let tx = Transaction::Commit { commitment, spam_nonce: nonce };
        validate_transaction(&state, &tx).unwrap();
        // State should not have the commitment
        assert!(!state.commitments.contains(&commitment));
    }

    // ── Parallel commit proof of work ───────────────────────────────────

    /// The leading zero bits of a packed nonce's hash, rebuilt as
    /// `mine_pow` hashes it.
    fn pow_zeros(commitment: &[u8; 32], packed: u64, height: u64, header_hash: [u8; 32]) -> (u32, u32) {
        let (anchor, n) = unpack_spam_nonce(packed);
        let h = if height >= crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
            let mut d = [0u8; 68];
            d[0..32].copy_from_slice(&header_hash);
            d[32..64].copy_from_slice(commitment);
            d[64..68].copy_from_slice(&n.to_le_bytes());
            hash(&d)
        } else {
            commit_pow_hash(commitment, n, anchor)
        };
        (count_leading_zeros(&h), anchor)
    }

    /// `mine_pow_at` against a tip past the anchored-PoW fork: the tip's
    /// anchor first, then older ones, each accepted by `evaluate_commit_pow`.
    #[test]
    fn mine_pow_at_anchors_to_the_tip_or_older_blocks() {
        let mut state = crate::core::State::genesis().0;
        let height = crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT + 20;
        // One leaf per block 0..height, as the chain MMR holds them.
        while state.chain_mmr.leaf_count() < height {
            let n = state.chain_mmr.leaf_count();
            state.chain_mmr.append(&hash(&n.to_le_bytes()), true);
        }
        state.height = height;
        state.header_hash = *state.chain_mmr.get(crate::core::mmr::mmr_size(height - 1)).unwrap();
        let commitment = hash(b"anchored commit");

        let at_tip = mine_pow_at(&commitment, MIN_COMMIT_POW_BITS, &state).unwrap();
        assert_eq!(unpack_spam_nonce(at_tip).0 as u64, height - 1);
        assert!(evaluate_commit_pow(&commitment, at_tip, &state).unwrap() >= MIN_COMMIT_POW_BITS);

        // As when the tip's 2^32 nonces hold no solution: three anchors back.
        let older = mine_pow_from(&commitment, MIN_COMMIT_POW_BITS, &state, 3).unwrap();
        assert_eq!(unpack_spam_nonce(older).0 as u64, height - 4);
        assert!(evaluate_commit_pow(&commitment, older, &state).unwrap() >= MIN_COMMIT_POW_BITS);
    }

    /// One thread finds exactly `mine_pow`'s nonce; several find a valid one
    /// under the same anchor. Both preimage layouts.
    #[test]
    fn parallel_commit_pow_agrees_with_mine_pow() {
        let header_hash = hash(b"tip header");
        for height in [5, crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT + 5] {
            for i in 0..4u8 {
                let commitment = hash(&[i, height as u8]);
                let one = mine_pow_parallel(&commitment, 12, height, header_hash, 1).unwrap();
                assert_eq!(Some(one), mine_pow(&commitment, 12, height, header_hash));
                let many = mine_pow_parallel(&commitment, 12, height, header_hash, 3).unwrap();
                let (zeros, anchor) = pow_zeros(&commitment, many, height, header_hash);
                assert!(zeros >= 12);
                assert_eq!(anchor, unpack_spam_nonce(one).0);
            }
        }
    }

    /// A space with no solution ends the search rather than looping.
    #[test]
    fn a_commit_pow_search_without_a_solution_ends() {
        let c = hash(b"no solution");
        assert_eq!(search_pow(&c, 255, 10, [0; 32], 2, 10_000), None);
        assert!(search_pow(&c, 1, 10, [0; 32], 2, 10_000).is_some());
    }

    // ── Coinbase maturity ───────────────────────────────────────────────

    /// A state at height `at` holding rewards (16 units each) that block
    /// `mined` paid to one P2PK address, with a sealed commitment spending
    /// them: as a Reveal of the first, or a Consolidate of both.
    fn reward_spend(mined: u64, at: u64, consolidate: bool) -> (State, Transaction) {
        let mut state = empty_state();
        state.height = at;
        let v2 = is_v2_at(at);
        let seed = [0x42u8; 32];
        let owner_pk = wots::keygen(&seed);
        let rewards: Vec<InputReveal> = [b"reward a", b"reward b"]
            .iter()
            .map(|tag| InputReveal {
                predicate: Predicate::p2pk(&owner_pk),
                value: 16,
                salt: hash(*tag),
                commitment: None,
            })
            .collect();
        let ids: Vec<[u8; 32]> = rewards.iter().map(|r| r.coin_id()).collect();
        for id in &ids {
            state.coins.insert(*id, v2);
        }
        state.coinbase_window.record(mined, &ids);

        let inputs = if consolidate { rewards } else { rewards[..1].to_vec() };
        let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
        let outputs = vec![OutputData::Standard { address: hash(b"recipient"), value: 8, salt: [0x11; 32] }];
        let hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
        let salt = [0x22u8; 32];
        let commitment = compute_commitment(&input_ids, &hashes, &salt);
        state.commitments.insert(commitment, v2);
        state.commitment_heights.insert(commitment, at);

        let sig = Witness::sig(wots::sig_to_bytes(&wots::sign(&seed, &commitment)));
        let tx = if consolidate {
            Transaction::Consolidate { inputs, witness: sig, outputs, salt }
        } else {
            Transaction::Reveal { inputs, witnesses: vec![sig], outputs, salt }
        };
        (state, tx)
    }

    /// Every path that spends a coin, for a reward mined at `mined` and spent
    /// at `at`: the mempool, a template, a block (signatures pre-verified).
    fn spend_verdicts(mined: u64, at: u64, consolidate: bool) -> Vec<Result<()>> {
        let (state, tx) = reward_spend(mined, at, consolidate);
        vec![
            validate_transaction(&state, &tx),
            apply_transaction(&mut state.clone(), &tx),
            apply_transaction_no_sig_check(&mut state.clone(), &tx),
        ]
    }

    fn all_ok(verdicts: &[Result<()>]) -> bool {
        verdicts.iter().all(|v| v.is_ok())
    }

    fn all_immature(verdicts: &[Result<()>]) -> bool {
        verdicts
            .iter()
            .all(|v| matches!(v, Err(e) if e.to_string().contains("immature")))
    }

    /// Before activation a reward spends at any age; from activation it
    /// waits exactly `COINBASE_MATURITY` blocks, on every path, for a Reveal
    /// and for a Consolidate.
    #[test]
    fn a_reward_waits_coinbase_maturity_blocks_from_activation() {
        let a = COINBASE_MATURITY_ACTIVATION_HEIGHT;
        let n = COINBASE_MATURITY;
        for consolidate in [false, true] {
            assert!(all_ok(&spend_verdicts(a - 2, a - 1, consolidate)), "before activation: not enforced");
            assert!(all_immature(&spend_verdicts(a - 1, a, consolidate)), "mined just before activation, held from it");
            assert!(all_immature(&spend_verdicts(a, a + n - 1, consolidate)), "one block short");
            assert!(all_ok(&spend_verdicts(a, a + n, consolidate)), "exactly matured");
            assert!(all_ok(&spend_verdicts(a - 1, a - 1 + n, consolidate)), "a pre-activation reward matures the same way");
        }
    }

    /// The refusal leaves the state as it found it (the check runs before
    /// any mutation), and names the block the reward is spendable from.
    #[test]
    fn a_refused_reward_spend_changes_nothing() {
        let a = COINBASE_MATURITY_ACTIVATION_HEIGHT;
        for consolidate in [false, true] {
            let (state, tx) = reward_spend(a, a + 1, consolidate);
            let mut after = state.clone();
            let err = apply_transaction(&mut after, &tx).unwrap_err().to_string();
            assert!(err.contains(&format!("spendable from block {}", a + COINBASE_MATURITY)), "{err}");
            let v2 = is_v2_at(state.height);
            assert_eq!(after.coins.root(v2), state.coins.root(v2));
            assert_eq!(after.commitments.root(v2), state.commitments.root(v2));
            assert_eq!(after.midstate, state.midstate);
        }
    }

    /// A coin that no coinbase made is never held, however young.
    #[test]
    fn ordinary_coins_are_not_held() {
        let a = COINBASE_MATURITY_ACTIVATION_HEIGHT;
        let (mut state, tx) = reward_spend(a, a + 1, false);
        state.coinbase_window = Default::default();
        assert!(validate_transaction(&state, &tx).is_ok());
        assert!(apply_transaction(&mut state, &tx).is_ok());
    }
}
