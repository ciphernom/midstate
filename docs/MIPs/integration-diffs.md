# Source-anchored integration sketches — NOT an apply-ready patch

The accompanying `01-arithmetic.patch` is a genuine unified diff adding the pure arithmetic module and its module declaration. The excerpts below identify minimal integration changes in the current architecture. Placeholder functions/types are intentionally marked with `PROPOSED` and need implementation. These sketches must not be applied as a production patch. In particular, do not add a positional bincode field without versioning the data format. The checked sources were public web snapshots, not a local pinned checkout.

## A. `src/core/types.rs`: retain header layout, introduce a versioned batch envelope

```diff
@@ struct State (new snapshot schema only)
+    pub bonded: BondState, // PROPOSED: authenticated ledger, ring and counters
@@ struct Batch (new wire schema only)
+    pub bond_sidecar: BondSidecar, // PROPOSED: bounded canonical ops, auth
@@ compute_header_hash / BatchHeader::to_record
     // NO CHANGE to mining hash field layout or HEADER_RECORD_LEN.
```

Proposed operation types (exact serialization to be reviewed):

```rust
struct BondSidecar {
    descriptor: Option<MiningDescriptor>,
    ops: Vec<BondOp>,
    // Excluded from descriptor and ops hashes, produced only after PoW.
    mining_sig: Option<Vec<u8>>,
}
struct MiningDescriptor { bond_id: [u8; 32], delegate_seq: u64 }
enum BondOp {
    Register { /* canonical coin opening, fixed payout, initial delegate, owner MSS sig */ },
    Delegate { /* bond id, sequence, delegate, expiry, owner MSS sig */ },
    Claim { /* bond id, next claim sequence */ },
}
```

Add an explicit v2 batch/envelope discriminator and decoder in the actual persistence/network codec; decode all historical batches exactly as before. Gate the new schema at REGISTER_HEIGHT. Update `Batch::header`, `State::header`, snapshot header consumers, and any hand-rolled candidate reconstruction; do not change historical saved header records. An uncommitted cached bond index is not sufficient.

## B. `src/core/state.rs`: one contextual preparation function shared with mining

The present `apply_batch_internal` first applies transactions and fees, then validates the coinbase against scheduled reward and fees, derives the state root, reconstructs the candidate header, and checks PoW. The following replacement is schematic, with surrounding real symbols as anchors:

```diff
@@ apply_batch_internal: BEFORE ordinary transaction application
+    // PROPOSED: freeze parent-derived quota, eligible weight, and claims.
+    // Stage A pre-PoW operations do not use current PoW or post signature.
+    let bond_plan = prepare_bond_plan(state, &batch.bond_sidecar)?;
@@ apply_batch_internal: AFTER ordinary txs / fee sum, before coinbase folding
-    let reward = block_reward(state.height);
-    let allowed_value = reward.checked_add(total_fees).ok_or_else(|| anyhow::anyhow!("Reward overflow"))?;
+    let scheduled = block_reward(state.height);
+    let split = if state.height < REGISTER_HEIGHT {
+        Split { miner: scheduled, dividend: 0, unminted: 0 }
+    } else {
+        bonded_pow::split(state.height, scheduled,
+            bond_plan.validated_bond, bond_plan.eligible_value)
+            .ok_or_else(|| anyhow::anyhow!("Invalid bond context"))?
+    };
+    // PROPOSED: validate registration/delegate ops against post-tx live state;
+    // deduct prior claims; credit dividends; update ring and candidate root.
+    let payout = finalize_bond_plan(state, batch, bond_plan, split)?;
+    let reward = split.miner;
+    let allowed_value = reward.checked_add(total_fees)
+        .and_then(|x| x.checked_add(payout.claim_total))
+        .ok_or_else(|| anyhow::anyhow!("Reward overflow"))?;
+    // PROPOSED: verify exact claim suffix and miner-only prefix separately.
+    verify_claim_outputs(&batch.coinbase, &payout, reward, total_fees)?;
@@ existing coinbase denomination, uniqueness and total checks
     // Retain checks; add existing-set collision check for claim outputs.
@@ after legacy expected_state_root computation, before comparing batch.state_root
+    if state.height >= REGISTER_HEIGHT {
+        expected_state_root = bond_committed_root(
+            expected_state_root, payout.bond_root,
+            payout.ops_digest, payout.descriptor_digest);
+    }
@@ after compute_header_hash and verify_extension_at / preverified equality
+    // PROPOSED: validate canonical post-PoW signature using parent delegate.
+    verify_bond_mining_signature(&payout, &batch.bond_sidecar,
+        &candidate_header, &mining_target)?;
@@ existing state.depth calculation
     // NO CHANGE: retain existing work, including commit-work bonus rules.
```

The signature is checked on the exact reconstructed candidate and parent even if PoW is preverified. Apply all monetary and state transitions under the same transaction/rollback boundary as UTXO changes. Never allow a malformed authorization to be interpreted as unsigned. Do not mutate a live parent state and leave it partially changed if verification fails. Pre-REGISTER_HEIGHT code paths must not touch new root logic or require sidecar fields. Use existing legacy code for history. `apply_batch_skip_pow` and `apply_batch_trusted` must route through the same deterministic transitions.

## C. `src/node.rs`: cached template prefix / finish_template

The current `finish_template` derives reward using `block_reward(height)` and validates the request's coinbase total. The prefix already carries a post-transaction candidate. The new design also requires an authenticated parent-derived plan; it cannot be reconstructed merely from the mutated prefix.

```diff
@@ build_template_prefix / TemplatePrefix (PROPOSED)
+    // Store a parent bond snapshot (persistent immutable data) and
+    // parent-derived lifecycle/claim context; no per-miner side effects.
@@ finish_template
-    let reward = block_reward(height);
-    let expected_total = reward + total_fees;
+    let plan = prepare_template_bond_plan(prefix, &req.bond_request)?;
+    let reward = plan.split.miner;
+    let expected_total = reward.checked_add(total_fees).ok_or(...)?;
     // Existing request.coinbase denotes ONLY the miner's outputs.
@@ after validating miner coinbase
+    // Append deterministic reserve claim outputs server-side.
+    coinbase.extend(plan.claim_outputs.clone());
@@ after legacy state_root construction
+    if height >= REGISTER_HEIGHT {
+        state_root = bond_committed_root(state_root, plan.bond_root,
+            plan.ops_digest, plan.descriptor_digest);
+    }
@@ template response construction
+    // Include contextual reward quote, descriptor, ops, and auth challenge.
```

Share the *same* transition/root functions with consensus, not parallel implementations. A two-stage quote/template protocol can let the miner construct power-of-two coinbase outputs after seeing actual reward; quotes bind tip and descriptor; stale requests fail and refresh. The template cache must distinguish bond-specific state and operation selections; preserve the common immutable prefix but never reuse a per-bond result for another miner. On submit, sign with the delegate only for a completed network-valid candidate and validate signature before broadcast. An unsigned fallback requires a newly computed template and new work. All current local/remote mining paths, WASM and merged-mining integrations must be traced and tested.

## D. `src/mining.rs`: eliminate schedule-only assumptions for mining payout

```diff
@@ generate_coinbase
     mining_seed: &[u8; 32],
     height: u64,
+    miner_subsidy: u64,
     total_fees: u64,
@@
-    let reward = block_reward(height);
-    let total_value = reward.saturating_add(total_fees);
+    let total_value = miner_subsidy.checked_add(total_fees)
+        .expect("validated contextual reward + fees");
@@ log_coinbase
-    let reward = block_reward(height);
-    let total_value = reward + total_fees;
+    // Use actual miner outputs and their real salts/key indices, NOT
+    // dividend payout outputs or a schedule-derived decomposition.
```

Update call sites and tests, prefer propagating checked arithmetic errors over `expect` in production. Preserve the existing denomination function. Claim outputs are appended independently and must not be treated as miner-generated keys. For unsigned fee-only blocks an empty coinbase is legal if fees and claims are zero; explicitly check other code paths that currently assume nonempty coinbase.

## E. Native bond parser and signature interfaces

Use `compile_mining_bond` unchanged. A registration carries its opening, so an alternative to parsing arbitrary bytecode is to reconstruct the exact recognized script from explicit fields, derive address and coin ID with the existing helpers, and verify membership. No new VM opcode. Use `core::mss::verify` with its native signature decoder; enforce exact canonical bytes and bounds before verification. New mining signature domain binds height, parent, bond ID, delegation sequence, header mining hash, nonce and final hash. Register and delegate signatures use independent tags; wallet leaf reservation must be shared across all uses of a given owner tree. Do not reuse an owner's one-time WOTS key to register and later spend principal.

## F. Storage, network, supply and RPC integration

These are required changes, not optional UI work. The public source confirms `State`, `Batch`, fixed saved header records and Redb state storage. A complete file-by-file call graph could not be obtained without a local checkout. In the pinned repo, enumerate every `block_reward(`, `generate_coinbase(`, `state_root`, `Batch {`, `State {`, header-record codec and `compute_header_hash(` call; inspect all historical replay, pruned snapshot, reorg and pool paths. The registration fork is an explicit wire/snapshot version change even with unchanged header records. Update peer compatibility and network max message limits, atomic state undo and old-format migration. Update rich-list and supply reconciliation to include the virtual reserve; actual subsidy issuance is M+D, not the scheduled subsidy or total coinbase value. Claims move reserve into UTXOs. Index reserve dust as an explicit burn. Display scheduled, earned, redistributed, unminted and claim amounts independently. Keep external dependencies out of consensus.

## G. Minimal patch boundary and staging

1. Merge pure arithmetic and vectors with no consensus activation (new module only). Cross-check independent Python implementation.
2. Implement deterministic ledger, canonical state hash/sidecar and lifecycle, with tests and migration. Add shared plan/root functions.
3. Wire all validators and template paths behind test activation; exercise storage, snapshots, reorgs, supply and wallet.
4. Release public testnet; only after review replace candidate constants in production, pin the final revision and publish release vectors.

The first patch can be reviewed independently, but it does not activate the proposal and does not implement the dividend ledger or cryptographic authorization. Full Rust implementation requires access to the pinned working tree and a Rust build/test environment. Do not merge the schematic diffs blindly.
