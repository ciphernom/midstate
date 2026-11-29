//! Node-side bonded proof of work: the mining key a node signs its bonded
//! blocks with, the pool of bond operations waiting for a block, and the
//! bond transactions every template ends with. Consensus is in
//! [`crate::core::bonds`].
//!
//! # The mining key
//!
//! A bond's owner delegates it to an MSS root (`wallet bond-delegate`); the
//! node holding that root's key (`--bond-key <file>`, made with
//! `midstate bond-key new`) mines with the bond and signs each solved block
//! with one leaf. A leaf is written to the key file as used before its
//! signature leaves this process, so a crash can skip a leaf but never sign
//! twice with one. Never copy a key file between running nodes.

use crate::core::bonded_pow::{self as bp, LegacyBond};
use crate::core::bonds::{self, BondTx, Prepared};
use crate::core::mss::{self, MssKeypair};
use crate::core::types::{block_reward, compute_header_hash, Batch, State, Transaction};
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

// ── Mining key ──────────────────────────────────────────────────────────────

/// Default height of a mining key's tree: 65,536 signatures, about 45 days
/// of every block on the network (MIP Section 5.2).
pub const DEFAULT_KEY_HEIGHT: u32 = 16;

/// Solved blocks whose signatures are remembered, so a block submitted twice
/// is signed once.
const SIGNED_CACHE: usize = 16;

#[derive(Serialize, Deserialize)]
struct KeyFile {
    version: u32,
    /// The MSS master seed (secret).
    seed: String,
    height: u32,
    /// First leaf never used: every leaf below it may have signed.
    next_leaf: u64,
    /// The tree's root, so it can be read without generating the tree.
    #[serde(default)]
    root: Option<String>,
}

/// What a key file says without generating its tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyInfo {
    pub root: Option<[u8; 32]>,
    pub height: u32,
    pub next_leaf: u64,
}

impl KeyInfo {
    pub fn remaining(&self) -> u64 {
        (1u64 << self.height).saturating_sub(self.next_leaf)
    }
}

/// Read a key file's root and counter without generating the tree.
pub fn peek_key(path: &Path) -> Result<KeyInfo> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let file: KeyFile = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let root = match &file.root {
        Some(h) => {
            let mut r = [0u8; 32];
            hex::decode_to_slice(h, &mut r).map_err(|_| anyhow!("bad root in {}", path.display()))?;
            Some(r)
        }
        None => None,
    };
    Ok(KeyInfo { root, height: file.height, next_leaf: file.next_leaf })
}

/// A bond mining key and the file that keeps its leaf counter.
pub struct BondKey {
    path: PathBuf,
    seed: [u8; 32],
    keypair: MssKeypair,
    signed: std::collections::VecDeque<([u8; 32], Vec<u8>)>,
}

impl BondKey {
    /// Make a new key at `path`. Refuses to overwrite one.
    pub fn create(path: &Path, height: u32) -> Result<Self> {
        if path.exists() {
            bail!("{} already exists; a mining key is never overwritten", path.display());
        }
        let seed: [u8; 32] = rand::random();
        let keypair = mss::keygen(&seed, height)?;
        let key = BondKey { path: path.to_path_buf(), seed, keypair, signed: Default::default() };
        key.persist(0)?;
        Ok(key)
    }

    /// Load a key: one tree generation, which takes a while at height 16.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let file: KeyFile = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        if file.version != 1 {
            bail!("unknown mining key version {}", file.version);
        }
        let mut seed = [0u8; 32];
        hex::decode_to_slice(&file.seed, &mut seed).map_err(|_| anyhow!("bad seed in {}", path.display()))?;
        let mut keypair = mss::keygen(&seed, file.height)?;
        if let Some(root) = &file.root {
            if *root != hex::encode(keypair.master_pk) {
                bail!("{} does not hold the key its root says", path.display());
            }
        }
        keypair.set_next_leaf(file.next_leaf);
        Ok(BondKey { path: path.to_path_buf(), seed, keypair, signed: Default::default() })
    }

    /// The MSS root bonds are delegated to.
    pub fn root(&self) -> [u8; 32] {
        self.keypair.master_pk
    }

    pub fn remaining(&self) -> u64 {
        self.keypair.remaining()
    }

    pub fn next_leaf(&self) -> u64 {
        self.keypair.next_leaf
    }

    /// Move the counter up to `leaf` (never down): the chain's leaf index
    /// may know of signatures a restored file does not.
    pub fn advance_to(&mut self, leaf: u64) -> Result<()> {
        if leaf > self.keypair.next_leaf {
            self.persist(leaf)?;
            self.keypair.set_next_leaf(leaf);
        }
        Ok(())
    }

    fn persist(&self, next_leaf: u64) -> Result<()> {
        use std::io::Write;
        let file = KeyFile {
            version: 1,
            seed: hex::encode(self.seed),
            height: self.keypair.height,
            next_leaf,
            root: Some(hex::encode(self.keypair.master_pk)),
        };
        let tmp = self.path.with_extension("tmp");
        {
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
            f.write_all(serde_json::to_string_pretty(&file)?.as_bytes())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, &self.path).with_context(|| format!("replacing {}", self.path.display()))?;
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            if let Ok(d) = std::fs::File::open(dir) {
                let _ = d.sync_all();
            }
        }
        Ok(())
    }

    /// Sign a solved block's seal at `height` on the parent `prev_header_hash`,
    /// when it names a bond and carries no signature yet. The leaf is saved as
    /// used first. Returns whether the block was signed.
    pub fn sign_block(&mut self, batch: &mut Batch, height: u64, prev_header_hash: &[u8; 32]) -> Result<bool> {
        let needs = matches!(
            batch.transactions.last(),
            Some(Transaction::Bond(BondTx::Seal { mine: Some(_), sig, .. })) if sig.is_empty()
        );
        if !needs {
            return Ok(false);
        }
        let mining_hash = compute_header_hash(&batch.header());
        let cache_key = crate::core::types::hash_concat(&mining_hash, &batch.extension.final_hash);
        if let Some((_, sig)) = self.signed.iter().find(|(k, _)| *k == cache_key) {
            if let Some(Transaction::Bond(BondTx::Seal { sig: s, .. })) = batch.transactions.last_mut() {
                *s = sig.clone();
            }
            return Ok(true);
        }
        if self.keypair.remaining() == 0 {
            bail!("mining key {} is exhausted", hex::encode(self.root()));
        }
        self.persist(self.keypair.next_leaf + 1)?;
        let signed = bonds::sign_seal(
            &mut batch.transactions,
            &mut self.keypair,
            height,
            prev_header_hash,
            &mining_hash,
            &batch.extension,
        )?;
        if let Some(Transaction::Bond(BondTx::Seal { sig, .. })) = batch.transactions.last() {
            self.signed.push_back((cache_key, sig.clone()));
            while self.signed.len() > SIGNED_CACHE {
                self.signed.pop_front();
            }
        }
        Ok(signed)
    }
}

// ── Bond operation pool ─────────────────────────────────────────────────────

/// Bond operations waiting for a block, in arrival order. Every queued
/// operation applies, in order, to the tip: a block may take a prefix of
/// them as they stand.
#[derive(Default)]
pub struct BondPool {
    ops: Vec<BondTx>,
}

impl BondPool {
    pub const MAX_OPS: usize = 256;

    pub fn ops(&self) -> &[BondTx] {
        &self.ops
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Queue an operation for the block after `tip`. `Ok(false)` if it is
    /// queued already.
    pub fn admit(&mut self, tip: &State, op: BondTx, legacy: &[LegacyBond]) -> Result<bool> {
        if op.is_seal() {
            bail!("a seal belongs to its block and is not relayed");
        }
        if tip.height < bp::REGISTER_HEIGHT {
            bail!("bond operations are valid from height {} (next block is {})", bp::REGISTER_HEIGHT, tip.height);
        }
        let item = bonds::commit_hash(&op);
        if self.ops.iter().any(|o| bonds::commit_hash(o) == item) {
            return Ok(false);
        }
        if self.ops.len() >= Self::MAX_OPS {
            bail!("the bond pool is full ({} operations)", Self::MAX_OPS);
        }
        let mut trial = tip.bonds.clone();
        for o in &self.ops {
            let _ = trial.apply_op(&tip.coins, &tip.coinbase_window, tip.height, o, legacy, false);
        }
        trial.apply_op(&tip.coins, &tip.coinbase_window, tip.height, &op, legacy, true)?;
        self.ops.push(op);
        Ok(true)
    }

    /// Drop what no longer applies to the new tip: operations its block
    /// took, and any it made stale. Signatures were checked on admission.
    /// Returns whether anything was dropped.
    pub fn refresh(&mut self, tip: &State, legacy: &[LegacyBond]) -> bool {
        let before = self.ops.len();
        let mut trial = tip.bonds.clone();
        self.ops.retain(|o| {
            tip.height >= bp::REGISTER_HEIGHT
                && trial.apply_op(&tip.coins, &tip.coinbase_window, tip.height, o, legacy, false).is_ok()
        });
        self.ops.len() != before
    }

    /// The pool a restarted node had: each saved operation admitted again,
    /// in order and with every check, against `tip`. Returns the pool and how
    /// many operations no longer applied (mined meanwhile, or made stale).
    pub fn restore(tip: &State, saved: Vec<BondTx>, legacy: &[LegacyBond]) -> (Self, usize) {
        let mut pool = BondPool::default();
        let mut dropped = 0;
        for op in saved {
            match pool.admit(tip, op, legacy) {
                Ok(true) => {}
                Ok(false) | Err(_) => dropped += 1,
            }
        }
        (pool, dropped)
    }
}

// ── Templates ───────────────────────────────────────────────────────────────

/// What a template builder needs for bonded PoW.
#[derive(Clone, Copy)]
pub struct TemplateBonds<'a> {
    /// Queued operations, in order.
    pub ops: &'a [BondTx],
    /// The mining key this node signs with, if it has one with leaves left.
    pub mining_root: Option<[u8; 32]>,
    pub legacy: &'a [LegacyBond],
}

impl TemplateBonds<'static> {
    /// No operations and no mining key: unbonded templates.
    pub fn none() -> Self {
        TemplateBonds { ops: &[], mining_root: None, legacy: bp::LEGACY_BONDS }
    }
}

/// The bond transactions a template ends with, and what they decide.
#[derive(Clone, Debug)]
pub struct BondTail {
    /// The operations taken, then the (unsigned) seal.
    pub txs: Vec<Transaction>,
    pub prepared: Prepared,
}

/// The bond tail for a template over `candidate`: the parent state with the
/// template's other transactions applied. The operations that still apply,
/// in order, up to `MAX_BOND_OPS` and `byte_budget`, and the bond furthest
/// under its quota among those delegated to `mining_root`. `None` below
/// `REGISTER_HEIGHT`.
pub fn bond_tail(candidate: &State, ctx: TemplateBonds<'_>, byte_budget: u64) -> Option<BondTail> {
    let height = candidate.height;
    if height < bp::REGISTER_HEIGHT {
        return None;
    }
    let scheduled = block_reward(height);
    let mut trial = candidate.bonds.clone();
    let mut chosen: Vec<&BondTx> = Vec::new();
    let mut bytes = 0u64;
    for op in ctx.ops {
        if chosen.len() >= bonds::MAX_BOND_OPS {
            break;
        }
        let size = bincode::serialized_size(op).unwrap_or(u64::MAX);
        if bytes.saturating_add(size) > byte_budget {
            continue;
        }
        if trial
            .apply_op(&candidate.coins, &candidate.coinbase_window, height, op, ctx.legacy, true)
            .is_ok()
        {
            bytes += size;
            chosen.push(op);
        }
    }
    let mine = ctx.mining_root.and_then(|r| bonds::choose_mine(&candidate.bonds, height, &r));
    let run = |ops: &[&BondTx], mine: Option<&bonds::MineAuth>| {
        bonds::prepare(
            &candidate.bonds,
            height,
            scheduled,
            ops,
            mine,
            &candidate.coins,
            &candidate.coinbase_window,
            ctx.legacy,
            false,
        )
    };
    let (chosen, prepared) = match run(&chosen, mine.as_ref()) {
        Ok(p) => (chosen, p),
        Err(e) => {
            tracing::warn!("bond template at height {height} fell back to an unbonded seal: {e}");
            (Vec::new(), run(&[], None).ok()?)
        }
    };
    let mut txs: Vec<Transaction> = chosen.into_iter().cloned().map(Transaction::Bond).collect();
    txs.push(prepared.seal());
    Some(BondTail { txs, prepared })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A restored pool keeps what still applies, in order, and drops what
    /// the chain has taken or made stale.
    #[test]
    fn a_pool_survives_a_restart_without_what_went_stale() {
        use crate::core::bonds::{register_digest, BondOpening};
        let mut tip = State::genesis().0;
        tip.height = bp::REGISTER_HEIGHT + 5;
        let mut owner = mss::keygen(&[4; 32], 2).unwrap();
        let open = |salt: u8| BondOpening {
            identifier: [1; 32],
            unlock_height: tip.height + bp::WINDOW + bp::MARGIN + 1_000,
            owner_pk: owner.master_pk,
            value: 1 << 40,
            salt: [salt; 32],
        };
        let (a, b) = (open(1), open(2));
        let mut reg = |o: &BondOpening| {
            let msg = register_digest(o, &None, 0, &None);
            BondTx::Register {
                opening: o.clone(),
                mining_root: None,
                delegate_until: 0,
                payout: None,
                owner_sig: owner.sign(&msg).unwrap().to_bytes(),
            }
        };
        let (ra, rb) = (reg(&a), reg(&b));
        for o in [&a, &b] {
            tip.coins.insert(o.coin_id(), false);
        }
        let mut pool = BondPool::default();
        assert!(pool.admit(&tip, ra.clone(), &[]).unwrap());
        assert!(pool.admit(&tip, rb.clone(), &[]).unwrap());
        let saved = pool.ops().to_vec();

        let (back, dropped) = BondPool::restore(&tip, saved.clone(), &[]);
        assert_eq!((back.ops(), dropped), (&saved[..], 0));

        // Meanwhile a block registered `a`, and `b`'s coin was spent.
        let w = tip.coinbase_window.clone();
        let c = tip.coins.clone();
        tip.bonds.apply_op(&c, &w, tip.height, &ra, &[], true).unwrap();
        tip.coins.remove(&b.coin_id(), false);
        let (back, dropped) = BondPool::restore(&tip, saved.clone(), &[]);
        assert_eq!((back.len(), dropped), (0, 2));
        let mut pool = pool;
        assert!(pool.refresh(&tip, &[]), "refresh reports what it dropped");
        assert!(!pool.refresh(&tip, &[]));
    }

    #[test]
    fn a_key_file_reserves_each_leaf_before_signing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mining.key");
        let key = BondKey::create(&path, 2).unwrap();
        assert!(BondKey::create(&path, 2).is_err(), "never overwritten");
        let root = key.root();
        drop(key);
        let mut key = BondKey::load(&path).unwrap();
        assert_eq!((key.root(), key.next_leaf(), key.remaining()), (root, 0, 4));
        assert_eq!(peek_key(&path).unwrap(), KeyInfo { root: Some(root), height: 2, next_leaf: 0 });
        key.advance_to(2).unwrap();
        key.advance_to(1).unwrap();
        assert_eq!(BondKey::load(&path).unwrap().next_leaf(), 2, "advance persists and never goes back");

        let auth = bonds::MineAuth { bond_id: [1; 32], delegate_seq: 0 };
        let mut batch = Batch {
            prev_midstate: [0; 32],
            transactions: vec![Transaction::Bond(BondTx::Seal { mine: Some(auth), root: [0; 32], sig: vec![] })],
            extension: crate::core::types::Extension { nonce: 1, final_hash: [2; 32] },
            coinbase: vec![],
            timestamp: 1,
            target: [0xff; 32],
            state_root: [0; 32],
            prev_header_hash: [3; 32],
        };
        assert!(key.sign_block(&mut batch, bp::REGISTER_HEIGHT, &[3; 32]).unwrap());
        assert_eq!(BondKey::load(&path).unwrap().next_leaf(), 3);
        // The same solved block again: the same signature, no new leaf.
        let first = batch.clone();
        if let Some(Transaction::Bond(BondTx::Seal { sig, .. })) = batch.transactions.last_mut() {
            sig.clear();
        }
        assert!(key.sign_block(&mut batch, bp::REGISTER_HEIGHT, &[3; 32]).unwrap());
        assert_eq!(batch.transactions, first.transactions);
        assert_eq!(key.next_leaf(), 3);
        // Already signed, or unbonded: nothing to do.
        assert!(!key.sign_block(&mut batch, bp::REGISTER_HEIGHT, &[3; 32]).unwrap());
        let plan = bonds::Plan { bond: Some((1, 1)), mine: Some(auth), mining_root: Some(root) };
        let Some(Transaction::Bond(seal)) = batch.transactions.last() else { unreachable!() };
        let mining_hash = compute_header_hash(&batch.header());
        bonds::verify_seal(&plan, seal, bp::REGISTER_HEIGHT, &[3; 32], &mining_hash, &batch.extension).unwrap();
    }
}
