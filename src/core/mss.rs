//! # Merkle Signature Scheme (MSS)
//!
//! Wraps WOTS one-time keys in a binary Merkle tree so that a single
//! **master public key** (the tree root, 32 bytes) can authorise up to
//! `2^H` signatures.
//!
//! ```text
//!             root  ←  master public key
//!            /    \
//!          h1      h2
//!         /  \    /  \
//!       pk0  pk1 pk2  pk3   ← WOTS public keys
//! ```
//!
//! ## Signing (stateful)
//!
//! Each call to `sign()` consumes the next unused leaf.  The signer
//! **must** persist `next_leaf` — reusing a WOTS leaf is catastrophic.
//!
//! ## Signature contents
//!
//! `MssSignature` = WOTS sig (576 B) + WOTS pk (32 B) + leaf index (8 B)
//!                + auth path (H × 33 B).
//! At height 10: ~950 bytes total — compact for post-quantum.
//!
//! ## Integration with midstate
//!
//! The master public key **is** the coin ID.  On-chain, the verifier:
//!   1. Checks the WOTS sig against `sig.wots_pk`.
//!   2. Checks the Merkle path from `sig.wots_pk` to the coin ID.
//!
//! This means `Transaction::Reveal` signatures can carry either a raw
//! WOTS sig (legacy, one-time) or an `MssSignature` (reusable address).
//! The verifier distinguishes them by length.

use super::types::hash_concat;
use super::wots;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
// ── Config ──────────────────────────────────────────────────────────────────

/// Default tree height. 2^10 = 1024 signatures per master key.
pub const DEFAULT_HEIGHT: u32 = 10;

/// Max supported height. 2^20 ≈ 1M keys.
pub const MAX_HEIGHT: u32 = 20;

// ── Types ───────────────────────────────────────────────────────────────────

/// Full MSS keypair (private — stored in wallet).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MssKeypair {
    pub height: u32,
    /// All WOTS seeds derive from this: seed_i = BLAKE3(master_seed || i).
    pub master_seed: [u8; 32],
    /// 1-indexed binary tree.  tree[1] = root, leaves at [2^H .. 2^{H+1}).
    pub tree: Vec<[u8; 32]>,
    /// Next unused leaf (0-based among leaves).
    pub next_leaf: u64,
    /// Cached root = tree[1].
    pub master_pk: [u8; 32],
}

pub type MasterPublicKey = [u8; 32];

/// An MSS signature: WOTS sig + Merkle auth path to root.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MssSignature {
    pub leaf_index: u64,
    /// WOTS public key for this leaf (Merkle-verified against master PK).
    pub wots_pk: [u8; 32],
    /// The WOTS signature 
    pub wots_sig: [[u8; 32]; wots::CHAINS],
    /// Auth path: H sibling hashes from leaf to root.
    pub auth_path: Vec<[u8; 32]>,
}

// ── Key generation ──────────────────────────────────────────────────────────

/// Derive WOTS seed for leaf `i`.
fn derive_wots_seed(master_seed: &[u8; 32], index: u64) -> [u8; 32] {
    hash_concat(master_seed, &index.to_le_bytes())
}

/// Generate an MSS keypair.
///
/// Cost: 2^height WOTS key generations (~1-2 ms each at w=16).
/// Height 10 ≈ 1-2 s, height 16 ≈ 1-2 min.
/// Generate an MSS keypair with progress tracking and chunked checkpointing.
pub fn keygen(master_seed: &[u8; 32], height: u32) -> Result<MssKeypair> {
    if height == 0 || height > MAX_HEIGHT {
        bail!("height must be in 1..={}", MAX_HEIGHT);
    }

    let num_leaves = 1u64 << height;
    let tree_size = (num_leaves * 2) as usize;
    let mut tree = vec![[0u8; 32]; tree_size];
    let leaf_start = num_leaves as usize;

    #[cfg(target_arch = "wasm32")]
    {
        // Wasm-safe: Pure sequential math, no OS features, no threading
        for i in 0..num_leaves as usize {
            let global_idx = i as u64;
            let seed = derive_wots_seed(master_seed, global_idx);
            tree[leaf_start + i] = wots::keygen_seq(&seed);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        // Native: Multi-threaded with Rayon, checkpoints, and time tracking
        let checkpoint_path = checkpoint_path(master_seed, height);
        let mut leaves_completed = 0usize;

        if checkpoint_path.exists() {
            if let Ok(file) = std::fs::File::open(&checkpoint_path) {
                let reader = std::io::BufReader::new(file);
                if let Ok(saved_leaves) = bincode::deserialize_from::<_, Vec<[u8; 32]>>(reader) {
                    if saved_leaves.len() == num_leaves as usize {
                        tree[leaf_start..].copy_from_slice(&saved_leaves);
                        leaves_completed = saved_leaves.iter().filter(|&&l| l != [0u8; 32]).count();
                        tracing::info!("Loaded checkpoint for height {}. Resuming from {} leaves.", height, leaves_completed);
                    }
                }
            }
        }

        let start_time = std::time::Instant::now();
        let total_finished = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(leaves_completed));
        let chunk_size = 4096;

        tracing::info!("Starting MSS Leaf Generation (Height {})...", height);

        for chunk_start_idx in (leaves_completed..num_leaves as usize).step_by(chunk_size) {
            let chunk_end_idx = (chunk_start_idx + chunk_size).min(num_leaves as usize);
            
            {
                let chunk = &mut tree[leaf_start + chunk_start_idx .. leaf_start + chunk_end_idx];
                use rayon::prelude::*;
                chunk.par_iter_mut().enumerate().for_each(|(i, leaf)| {
                    let global_idx = (chunk_start_idx + i) as u64;
                    let seed = derive_wots_seed(master_seed, global_idx);
                    *leaf = wots::keygen_seq(&seed);
                    total_finished.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                });
            }

            let count = total_finished.load(std::sync::atomic::Ordering::Relaxed);
            let pct = (count as f64 / num_leaves as f64) * 100.0;
            let leaves_this_session = count - leaves_completed;
            let elapsed = start_time.elapsed().as_secs_f64();
            let rate = if elapsed > 0.0 { leaves_this_session as f64 / elapsed } else { 0.0 };
            let eta = if rate > 0.0 { (num_leaves as usize - count) as f64 / rate } else { 0.0 };
            
            use std::io::Write;
            print!(
                "\r[MSS] Progress: {:.2}% ({}/{}) | Rate: {:.1} leaf/s | ETA: {:.1}m    ",
                pct, count, num_leaves, rate, eta / 60.0
            );
            let _ = std::io::stdout().flush();

            if (chunk_start_idx / chunk_size) % 10 == 0 || count == num_leaves as usize {
                save_checkpoint(&checkpoint_path, &tree[leaf_start..]);
            }
        }
        println!();

        if checkpoint_path.exists() {
            let _ = std::fs::remove_file(&checkpoint_path);
        }
        tracing::info!("MSS Keypair generated in {:?}", start_time.elapsed());
    }

    // Build Internal Nodes
    for i in (1..leaf_start).rev() {
        tree[i] = hash_concat(&tree[2 * i], &tree[2 * i + 1]);
    }

    Ok(MssKeypair {
        height,
        master_seed: *master_seed,
        master_pk: tree[1],
        tree,
        next_leaf: 0,
    })
}

/// Where `keygen` checkpoints the leaves of the tree for `master_seed`.
///
/// Named after the tree it belongs to. It used to be `mss_h{height}.checkpoint`
/// for every seed, so a file left behind by a keygen interrupted between its
/// final save and its removal (or written by a second keygen in the same
/// directory) was loaded into the NEXT tree of that height: the new tree got
/// another seed's leaves, its address no longer matched its signing keys, and
/// coins sent there could never be spent. The tag is a hash of the seed, never
/// the seed itself.
#[cfg(not(target_arch = "wasm32"))]
fn checkpoint_path(master_seed: &[u8; 32], height: u32) -> std::path::PathBuf {
    let mut h = blake3::Hasher::new();
    h.update(b"MSS_KEYGEN_CHECKPOINT");
    h.update(master_seed);
    let tag = hex::encode(&h.finalize().as_bytes()[..8]);
    std::path::PathBuf::from(format!("mss_h{}_{}.checkpoint", height, tag))
}

#[cfg(not(target_arch = "wasm32"))]
fn save_checkpoint(path: &std::path::Path, leaves: &[[u8; 32]]) {
    if let Ok(file) = std::fs::File::create(path) {
        let writer = std::io::BufWriter::new(file);
        let _ = bincode::serialize_into(writer, leaves);
    }
}

/// Generate a random MSS keypair with default height.
pub fn keygen_random() -> Result<MssKeypair> {
    let seed: [u8; 32] = rand::random();
    keygen(&seed, DEFAULT_HEIGHT)
}

// ── Signing ─────────────────────────────────────────────────────────────────

impl MssKeypair {
    pub fn remaining(&self) -> u64 { (1u64 << self.height).saturating_sub(self.next_leaf) }
    pub fn used(&self) -> u64 { self.next_leaf }
    pub fn public_key(&self) -> MasterPublicKey { self.master_pk }

    /// Sign a 32-byte message, consuming the next leaf.
    pub fn sign(&mut self, message: &[u8; 32]) -> Result<MssSignature> {
        let num_leaves = 1u64 << self.height;
        if self.next_leaf >= num_leaves {
            bail!("MSS tree exhausted: all {} leaves used", num_leaves);
        }

        let leaf_idx = self.next_leaf;
        self.next_leaf += 1;

        let wots_seed = derive_wots_seed(&self.master_seed, leaf_idx);
        let wots_pk = wots::keygen(&wots_seed);
        let wots_sig = wots::sign(&wots_seed, message);
        let auth_path = self.auth_path(leaf_idx);

        Ok(MssSignature { leaf_index: leaf_idx, wots_pk, wots_sig, auth_path })
    }

    /// Merkle auth path for leaf `leaf_idx`.
    fn auth_path(&self, leaf_idx: u64) -> Vec<[u8; 32]> {
        let num_leaves = 1u64 << self.height;
        let mut path = Vec::with_capacity(self.height as usize);
        let mut node = (num_leaves + leaf_idx) as usize; 

        for _ in 0..self.height {
            let sibling_hash = if node % 2 == 0 {
                self.tree[node + 1]
            } else {
                self.tree[node - 1]
            };
            path.push(sibling_hash);
            node /= 2;
        }
        path
    }

    pub fn peek_next_leaf(&self) -> u64 { self.next_leaf }

    /// Force leaf index (recovery only — reuse breaks security).
    pub fn set_next_leaf(&mut self, idx: u64) { self.next_leaf = idx; }
}

// ── Verification ────────────────────────────────────────────────────────────

/// Verify MSS signature: check WOTS sig, then Merkle path to master PK.
pub fn verify(sig: &MssSignature, message: &[u8; 32], master_pk: &MasterPublicKey) -> bool {
    // SECURITY FIX: Prevent high-bit malleability
    let capacity = 1u64.checked_shl(sig.auth_path.len() as u32).unwrap_or(u64::MAX);
    if sig.leaf_index >= capacity {
        return false; 
    }
    // 1. WOTS
    if !wots::verify(&sig.wots_sig, message, &sig.wots_pk) {
        return false;
    }

    // 2. Merkle auth path - STRICTLY ENFORCED BY LEAF INDEX
    let mut current = sig.wots_pk;
    let mut current_idx = sig.leaf_index;

    for node_hash in &sig.auth_path {
        // Implicit spatial position enforcement prevents path malleability
        let is_right = current_idx % 2 == 0;
        current = if is_right {
            hash_concat(&current, node_hash)
        } else {
            hash_concat(node_hash, &current)
        };
        current_idx /= 2;
    }
    current == *master_pk
}

/// The master public key an MSS signature commits to.
///
/// # Reasoning
///
/// `Predicate::owner_pk()` recognises exactly one bytecode shape — the 40-byte
/// P2PK script — and returns `None` for everything else. But
/// `script::verify_signature` accepts an MSS signature at ANY `OP_CHECKSIG` /
/// `OP_CHECKSIGVERIFY`, so a leaf is equally burnable through `compile_htlc`,
/// `compile_covenant_htlc`, `compile_limit_order_covenant` and both multisig
/// scripts. Attributing a leaf by predicate SHAPE therefore recorded the burn in
/// `SPENT_ADDRESSES_TABLE` while silently skipping `MSS_LEAF_INDEX_TABLE`:
/// `/mss_state` under-reported the high-water leaf for every covenant spend, a
/// wallet that lost its local counter could not recover it from any source,
/// re-signed a burned leaf, and the node evicted the reveal on every block with
/// no error surfaced at any layer.
///
/// The signature already determines the key. `verify` folds `wots_pk` up the
/// `auth_path` and requires the result to equal the master public key; this is
/// that fold exposed on its own, so a leaf can be attributed to the key that
/// ACTUALLY authorised the spend rather than the one the predicate advertised.
///
/// # Formal Specification
///
/// ```text
/// Pre:  true   (total over well-formed MssSignature; empty auth_path ⇒ wots_pk)
///
/// Post: result! = fold of sig.auth_path over sig.wots_pk under the
///                 leaf-index parity rule, and
///       verify(sig, m, pk) = true  ⇒  result! = pk
///       result! ≠ pk               ⇒  verify(sig, m, pk) = false
///       state unchanged (pure — no Z schema; §2.2 requires one only where the
///       operation has non-trivial state impact)
/// ```
///
/// # Safety / Invariants
///
/// - **No widening of trust.** `script::verify_signature` passes the pubkey off
///   the script stack into `verify`, which succeeds only when this same root
///   equals it. On any signature that cleared consensus the recovered root IS
///   the key the script checked against, for every predicate type.
/// - **Authenticates nothing on its own.** The WOTS signature is not checked
///   here. Call it only on consensus-verified signatures, or compare the result
///   against a caller-supplied key — that comparison is self-validating, since a
///   forged path cannot match a key it does not hash to without a Merkle second
///   preimage.
/// - **Must mirror the fold in `verify` exactly.** `verify` is deliberately NOT
///   refactored to call this function: it is consensus code and this change is
///   an indexing fix. `recover_master_pk_matches_verify` below is what keeps the
///   two honest. If either fold changes, change both and keep that test green.
pub fn recover_master_pk(sig: &MssSignature) -> MasterPublicKey {
    let mut current = sig.wots_pk;
    let mut current_idx = sig.leaf_index;
    for node_hash in &sig.auth_path {
        let is_right = current_idx % 2 == 0;
        current = if is_right {
            hash_concat(&current, node_hash)
        } else {
            hash_concat(node_hash, &current)
        };
        current_idx /= 2;
    }
    current
}

/// Every MSS signature in one witness stack.
///
/// # Reasoning
///
/// Burn accounting, the reuse pre-flight check and the spent-address oracle all
/// read only `wit_inputs.first()`. That is correct for P2PK, where the stack is
/// `[signature]`, and wrong for `compile_multisig_2of2` / `compile_multisig_2of3`,
/// where the second signer's one-time leaf is never recorded as spent and its
/// reuse is therefore never detected.
///
/// Exists as ONE function so the six call sites that walk a witness stack cannot
/// drift apart again — the same rationale as `search_index::block_level_items`.
/// Two independent copies of this walk is exactly how the `owner_pk()` hole
/// survived in both `storage.rs` and `node.rs`.
///
/// # Formal Specification
///
/// ```text
/// Pre:  true   (stack items are untrusted bytes)
///
/// Post: result! = ⟨MssSignature::from_bytes(item)
///                  | item ∈ stack?, #item ≠ wots::SIG_SIZE,
///                    from_bytes(item) succeeds⟩,  in stack order
///       state unchanged (pure)
/// ```
///
/// # Safety / Invariants
///
/// - **Length discriminator must match `script::verify_signature`**: exactly
///   `wots::SIG_SIZE` ⇒ legacy WOTS and skipped here; anything else is tried as
///   MSS. If consensus and this function disagree about what a stack item is,
///   the burn tables silently diverge from what was actually verified.
/// - **Bounded work.** `from_bytes` rejects `auth_len > MAX_HEIGHT`, so each
///   recovered path folds at most `MAX_HEIGHT` hashes. Callers may run this on
///   unvalidated mempool bytes without an unbounded-work exposure.
/// - Returns signatures, not nullifiers: WOTS nullifiers are derived from the
///   input's predicate and cannot be recovered from a stack item alone, so WOTS
///   handling deliberately stays at the call site.
pub fn mss_sigs_in_stack(stack: &[Vec<u8>]) -> Vec<MssSignature> {
    let mut out = Vec::new();
    for item in stack {
        if item.len() == wots::SIG_SIZE {
            continue; // legacy one-time WOTS — nullifier comes from the predicate
        }
        if let Ok(sig) = MssSignature::from_bytes(item) {
            out.push(sig);
        }
    }
    out
}

// ── Serialization ───────────────────────────────────────────────────────────

impl MssSignature {
    /// Layout: leaf_index(8) || wots_pk(32) || wots_sig(576) ||
    ///         auth_len(4) || auth_path(len × 33)
    pub fn to_bytes(&self) -> Vec<u8> {
        let wots_bytes = wots::sig_to_bytes(&self.wots_sig);
        let auth_len = self.auth_path.len();
        let mut buf = Vec::with_capacity(8 + 32 + wots_bytes.len() + 4 + auth_len * 32);

        buf.extend_from_slice(&self.leaf_index.to_le_bytes());
        buf.extend_from_slice(&self.wots_pk);
        buf.extend_from_slice(&wots_bytes);
        buf.extend_from_slice(&(auth_len as u32).to_le_bytes());
        for hash in &self.auth_path {
            buf.extend_from_slice(hash);
        }
        buf
    }

    /// Parse an MSS signature from its wire format.
    ///
    /// # Reasoning
    /// This function is called on completely untrusted data coming from the
    /// P2P network (reveals, consolidates), RPC, and script execution.
    /// Any panic here is a remote crash / DoS vector and was flagged as
    /// Critical in the security review.
    ///
    /// The previous implementation used multiple `try_into().unwrap()` after
    /// only a minimal length check, and had an ambiguous auto-detection
    /// heuristic for 32-byte vs 33-byte auth nodes.
    ///
    /// # Formal Specification
    ///
    /// ```text
    /// Pre:
    ///   data.len() >= minimum_size_for_format
    ///
    /// Post:
    ///   result = Ok(sig)  ⇒  sig is a well-formed MssSignature
    ///   result = Err(_)   ⇒  no panic occurred, error is descriptive
    /// ```
    ///
    /// ```zed
    ///     ParseMssSignature
    ///     -----------------
    ///     data? : seq Byte
    ///     sig!  : MssSignature
    ///
    ///     pre  #data ≥ 8 + 32 + WOTS_SIG_SIZE + 4
    ///     post result = Ok(sig!) ⇒
    ///            leaf_index ∈ 0..2^MAX_HEIGHT
    ///          ∧ #auth_path = auth_len
    ///          ∧ node_size ∈ {32, 33}
    ///     post result = Err(_) ⇒ true   (never panics)
    /// ```
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        const MIN: usize = 8 + 32 + wots::SIG_SIZE + 4;
        if data.len() < MIN {
            bail!("MSS signature too short ({} < {})", data.len(), MIN);
        }

        let leaf_index = u64::from_le_bytes(
            data[0..8].try_into().map_err(|_| anyhow::anyhow!("leaf_index slice error"))?
        );
        let wots_pk: [u8; 32] = data[8..40]
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid wots_pk length"))?;

        let wots_sig = wots::sig_from_bytes(&data[40..40 + wots::SIG_SIZE])
            .ok_or_else(|| anyhow::anyhow!("invalid WOTS signature inside MSS signature"))?;

        let ao = 40 + wots::SIG_SIZE;
        if ao + 4 > data.len() {
            bail!("MSS signature truncated before auth_len");
        }
        let auth_len = u32::from_le_bytes(
            data[ao..ao + 4].try_into().map_err(|_| anyhow::anyhow!("auth_len slice error"))?
        ) as usize;

        if auth_len > MAX_HEIGHT as usize {
            bail!("MSS auth path too long: {} > {}", auth_len, MAX_HEIGHT);
        }

        let ps = ao + 4;
        let remaining = data.len() - ps;

        // Strict format: we now only accept the modern 32-byte node size.
        // 33-byte legacy support is removed to eliminate the ambiguous heuristic.
        let node_size = 32;
        if auth_len > 0 && remaining != auth_len * node_size {
            bail!(
                "MSS auth path length mismatch: expected {} bytes for {} nodes, got {}",
                auth_len * node_size, auth_len, remaining
            );
        }

        let mut auth_path = Vec::with_capacity(auth_len);
        for i in 0..auth_len {
            let o = ps + i * node_size;
            if o + 32 > data.len() {
                bail!("MSS auth path truncated at node {}", i);
            }
            auth_path.push(
                data[o..o + 32]
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("auth node slice error"))?
            );
        }

        Ok(Self { leaf_index, wots_pk, wots_sig, auth_path })
    }

    pub fn size(&self) -> usize {
        8 + 32 + wots::SIG_SIZE + 4 + self.auth_path.len() * 32
    }
}


// --- special web wallet function
pub fn keygen_with_progress<F>(master_seed: &[u8; 32], height: u32, mut progress_cb: F) -> Result<MssKeypair>
where
    F: FnMut(u32, u32),
{
    use anyhow::bail;
    if height == 0 || height > MAX_HEIGHT {
        bail!("height must be in 1..={}", MAX_HEIGHT);
    }

    let num_leaves = 1u64 << height;
    let tree_size = (num_leaves * 2) as usize;
    let mut tree = vec![[0u8; 32]; tree_size];
    let leaf_start = num_leaves as usize;

    for i in 0..num_leaves as usize {
        let global_idx = i as u64;
        let seed = derive_wots_seed(master_seed, global_idx);
        tree[leaf_start + i] = wots::keygen_seq(&seed);
        
        // Fire the callback every 2 leaves, and on the final leaf
        if i % 2 == 0 || i == (num_leaves as usize - 1) {
            progress_cb((i + 1) as u32, num_leaves as u32);
        }
    }

    // Build Internal Nodes
    for i in (1..leaf_start).rev() {
        tree[i] = hash_concat(&tree[2 * i], &tree[2 * i + 1]);
    }

    Ok(MssKeypair {
        height,
        master_seed: *master_seed,
        master_pk: tree[1],
        tree,
        next_leaf: 0,
    })
}

// ── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::hash;
    
    fn test_seed() -> [u8; 32] { hash(b"test mss master seed") }

    #[test]
    fn keygen_valid() {
        let kp = keygen(&test_seed(), 4).unwrap();
        assert_eq!(kp.height, 4);
        assert_eq!(kp.remaining(), 16);
        assert_ne!(kp.master_pk, [0u8; 32]);
    }

    #[test]
    fn sign_verify() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let msg = hash(b"hello");
        let sig = kp.sign(&msg).unwrap();
        assert!(verify(&sig, &msg, &kp.public_key()));
        assert_eq!(kp.remaining(), 15);
    }

    #[test]
    fn sign_all_leaves() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let pk = kp.public_key();
        for i in 0..16u8 {
            let msg = hash(&[i]);
            let sig = kp.sign(&msg).unwrap();
            assert!(verify(&sig, &msg, &pk));
        }
        assert_eq!(kp.remaining(), 0);
    }

    #[test]
    fn exhausted_errors() {
        let mut kp = keygen(&test_seed(), 2).unwrap();
        for _ in 0..4 { kp.sign(&hash(b"m")).unwrap(); }
        assert!(kp.sign(&hash(b"one more")).is_err());
    }

    #[test]
    fn wrong_message_fails() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let sig = kp.sign(&hash(b"correct")).unwrap();
        assert!(!verify(&sig, &hash(b"wrong"), &kp.public_key()));
    }

    #[test]
    fn wrong_master_pk_fails() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let sig = kp.sign(&hash(b"test")).unwrap();
        let other = keygen(&hash(b"other"), 4).unwrap();
        assert!(!verify(&sig, &hash(b"test"), &other.public_key()));
    }

    #[test]
    fn ser_deser_round_trip() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let msg = hash(b"serialize");
        let sig = kp.sign(&msg).unwrap();
        let bytes = sig.to_bytes();
        let sig2 = MssSignature::from_bytes(&bytes).unwrap();
        assert!(verify(&sig2, &msg, &kp.public_key()));
    }

    #[test]
    fn deterministic_keygen() {
        let s = test_seed();
        assert_eq!(keygen(&s, 4).unwrap().master_pk, keygen(&s, 4).unwrap().master_pk);
    }

    #[test]
    fn different_leaves_both_verify() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let msg = hash(b"same");
        let s1 = kp.sign(&msg).unwrap();
        let s2 = kp.sign(&msg).unwrap();
        assert_ne!(s1.leaf_index, s2.leaf_index);
        let pk = kp.public_key();
        assert!(verify(&s1, &msg, &pk));
        assert!(verify(&s2, &msg, &pk));
    }

    #[test]
    fn sig_size_reasonable() {
        let mut kp = keygen(&test_seed(), 2).unwrap();
        let sig = kp.sign(&hash(b"t")).unwrap();
        // Derive rather than hardcode: the old literal (686) assumed 33-byte
        // auth-path nodes and drifted when they became 32.
        // 8 (index) + 32 (leaf pk) + SIG_SIZE + 4 (height) + 32 per auth node.
        let expected = 8 + 32 + crate::core::wots::SIG_SIZE + 4 + sig.auth_path.len() * 32;
        assert_eq!(sig.size(), expected);
        assert_eq!(sig.auth_path.len(), 2, "height-2 key has a 2-node auth path");
    }
    #[test]
    fn keygen_rejects_zero_height() {
        assert!(keygen(&test_seed(), 0).is_err());
    }

    #[test]
    fn keygen_rejects_excessive_height() {
        assert!(keygen(&test_seed(), MAX_HEIGHT + 1).is_err());
    }

    #[test]
    fn from_bytes_truncated_fails() {
        let mut kp = keygen(&test_seed(), 4).unwrap();
        let sig = kp.sign(&hash(b"test")).unwrap();
        let bytes = sig.to_bytes();
        assert!(MssSignature::from_bytes(&bytes[..bytes.len() - 10]).is_err());
    }

    #[test]
    fn from_bytes_too_short_fails() {
        assert!(MssSignature::from_bytes(&[0u8; 10]).is_err());
    }

    /// A checkpoint left behind by one tree's keygen must never be loaded into
    /// another tree of the same height.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_checkpoint_belongs_to_one_tree() {
        let a = hash(b"mss checkpoint test: tree A");
        let b = hash(b"mss checkpoint test: tree B");
        let path_a = checkpoint_path(&a, 2);
        assert_eq!(path_a, checkpoint_path(&a, 2));
        assert_ne!(path_a, checkpoint_path(&b, 2));
        assert_ne!(path_a, checkpoint_path(&a, 3));
        assert!(!path_a.to_string_lossy().contains(&hex::encode(&a[..8])), "the name never carries the seed");

        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _cleanup = Cleanup(path_a.clone());

        let clean_b = keygen(&b, 2).unwrap().master_pk;
        // Tree A's finished leaves, left on disk as if its keygen had died
        // before removing the file.
        let tree_a = keygen(&a, 2).unwrap();
        save_checkpoint(&path_a, &tree_a.tree[4..]);
        assert_eq!(keygen(&b, 2).unwrap().master_pk, clean_b, "tree B must not pick up tree A's leaves");
        // Tree A itself still resumes from its own checkpoint, then removes it.
        assert_eq!(keygen(&a, 2).unwrap().master_pk, tree_a.master_pk);
        assert!(!path_a.exists());
    }
}

#[cfg(test)]
mod recovery_tests {
    use super::*;

    /// `recover_master_pk` must agree with the fold inside `verify` for every
    /// leaf of a real tree. `verify` is left untouched (consensus code), so this
    /// test is the only thing preventing the two folds from drifting apart.
    #[test]
    fn recover_master_pk_matches_verify() {
        let seed = [7u8; 32];
        let mut kp = keygen(&seed, 4).unwrap();
        let master_pk = kp.public_key();
        for i in 0..16u8 {
            let msg = [i; 32];
            let sig = kp.sign(&msg).unwrap();
            assert!(verify(&sig, &msg, &master_pk), "setup: signature must verify");
            assert_eq!(
                recover_master_pk(&sig),
                master_pk,
                "recovered root disagrees with verify at leaf {}",
                i
            );
        }
    }

    /// A stack holding two MSS signatures must yield both. This is the multisig
    /// case where only the first was ever burned.
    #[test]
    fn mss_sigs_in_stack_finds_every_signature() {
        let mut a = keygen(&[1u8; 32], 3).unwrap();
        let mut b = keygen(&[2u8; 32], 3).unwrap();
        let msg = [9u8; 32];
        let sa = a.sign(&msg).unwrap();
        let sb = b.sign(&msg).unwrap();

        let stack = vec![sa.to_bytes(), sb.to_bytes(), vec![0x01]];
        let found = mss_sigs_in_stack(&stack);
        assert_eq!(found.len(), 2, "both signers' leaves must be visible");
        assert_eq!(recover_master_pk(&found[0]), a.public_key());
        assert_eq!(recover_master_pk(&found[1]), b.public_key());
    }

    /// A raw WOTS signature is not an MSS signature and must not be reported as
    /// one, or its nullifier would be attributed to the wrong key space.
    #[test]
    fn mss_sigs_in_stack_skips_raw_wots() {
        let stack = vec![vec![0u8; wots::SIG_SIZE]];
        assert!(mss_sigs_in_stack(&stack).is_empty());
    }
}
