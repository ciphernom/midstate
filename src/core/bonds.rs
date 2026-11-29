//! Bonded proof of work: bond state, bond transactions and per-block
//! processing (MIP bonded PoW, revision 4). The arithmetic is in
//! [`super::bonded_pow`]; this module applies it to blocks.
//!
//! # Where the data lives
//!
//! Bond transactions travel as [`Transaction::Bond`], appended to the
//! `Transaction` enum, so every block below [`bp::REGISTER_HEIGHT`] encodes
//! byte for byte as before. From `REGISTER_HEIGHT` every block ends with one
//! [`BondTx::Seal`]: the bond that authorizes the block, if any, and the root
//! of the bond state after the block. The seal is folded into the
//! transaction midstate like any transaction ([`commit_hash`]), so the header
//! commits to it; its mining signature is made after the proof of work and is
//! left out of the fold.
//!
//! `state_root` keeps its formula. Midwimble rebuilds it from the coin,
//! commitment, chain and burned-WOTS roots to verify bond proofs against
//! Midstate headers, so a fifth term there would break every Midwimble node.
//! Committing the bond root through the fold keeps those proofs, merged
//! mining and Midwimble's anchors working unchanged (see
//! `Transaction`'s JSON form for the last two).
//!
//! # One block, in order
//!
//! 1. [`scan_block`]: bond transactions after every other transaction, at
//!    most [`MAX_BOND_OPS`] operations, the seal last; none below
//!    `REGISTER_HEIGHT`, and a seal in every block from it.
//! 2. Ordinary transactions.
//! 3. [`prepare`] from the parent's bond state: the seal's plan, then each
//!    operation against the coins left after the ordinary transactions
//!    (operations take effect from the next block), then the payout and
//!    [`BondState::end_block`]. The seal's root must be the result's root.
//! 4. The coinbase ([`check_coinbase`]), the state root, the proof of work,
//!    then the seal's signature ([`verify_seal`]).

use super::bonded_pow::{self as bp, LegacyBond};
use super::mmr::UtxoAccumulator;
use super::mss;
use super::script::compile_mining_bond;
use super::types::{
    compute_coin_id, decompose_value, hash, CoinbaseOutput, CoinbaseWindow, Extension, Transaction,
    MAX_SIGNATURE_SIZE, NETWORK_MAGIC,
};
use anyhow::{anyhow, bail, ensure, Result};
use serde::{Deserialize, Serialize};

/// Most bond operations (registrations and delegations) in one block.
pub const MAX_BOND_OPS: usize = 16;

const REGISTER_DOMAIN: &[u8] = b"midstate/bond-register/v1";
const DELEGATE_DOMAIN: &[u8] = b"midstate/bond-delegate/v1";
const MINE_DOMAIN: &[u8] = b"midstate/bond-mine/v1";
const SEAL_COMMIT_DOMAIN: &[u8] = b"midstate/bond-seal/v1";
const OP_COMMIT_DOMAIN: &[u8] = b"midstate/bond-op/v1";
const STATE_DOMAIN: &[u8] = b"midstate/bond-state/v1";
const ROYALTY_SALT_DOMAIN: &[u8] = b"midstate/legacy-royalty/v1";

// ── Transactions ────────────────────────────────────────────────────────────

/// What a registration reveals about a bond coin: the fields of the
/// `compile_mining_bond` script, its value and its salt.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct BondOpening {
    /// The script's 32-byte identifier (a Midwimble mining key). Not
    /// interpreted here.
    pub identifier: [u8; 32],
    pub unlock_height: u64,
    /// The owner's MSS master public key, which signs bond operations.
    pub owner_pk: [u8; 32],
    pub value: u64,
    pub salt: [u8; 32],
}

impl BondOpening {
    /// The exact script `compile_mining_bond` makes for these fields. A coin
    /// whose script was encoded any other way has a different coin id, so it
    /// cannot register.
    pub fn script(&self) -> Vec<u8> {
        compile_mining_bond(&self.identifier, self.unlock_height, &self.owner_pk)
    }

    pub fn address(&self) -> [u8; 32] {
        hash(&self.script())
    }

    pub fn coin_id(&self) -> [u8; 32] {
        compute_coin_id(&self.address(), self.value, &self.salt)
    }
}

/// The bond that authorizes a block, and the delegation it signs under.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct MineAuth {
    pub bond_id: [u8; 32],
    pub delegate_seq: u64,
}

/// A bond transaction: the payload of [`Transaction::Bond`].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum BondTx {
    /// Register a live bond coin, signed by its owner key.
    Register {
        opening: BondOpening,
        /// MSS root allowed to sign this bond's blocks; none for no miner.
        mining_root: Option<[u8; 32]>,
        /// The delegation ends here; at most the bond's `eligible_until`.
        delegate_until: u64,
        /// Royalty payout address, for coins on the legacy list only.
        payout: Option<[u8; 32]>,
        owner_sig: Vec<u8>,
    },
    /// Change who may mine with a registered bond, from the next block.
    Delegate {
        bond_id: [u8; 32],
        /// The record's current sequence plus one.
        seq: u64,
        mining_root: Option<[u8; 32]>,
        delegate_until: u64,
        owner_sig: Vec<u8>,
    },
    /// The last transaction of every block from `REGISTER_HEIGHT`.
    Seal {
        /// The bond authorizing this block; none for an unbonded block.
        mine: Option<MineAuth>,
        /// Root of the bond state after this block.
        root: [u8; 32],
        /// The mining key's signature over the solved block
        /// ([`mine_digest`]); empty for an unbonded block. Made after the
        /// proof of work, so not folded into the midstate.
        sig: Vec<u8>,
    },
}

impl BondTx {
    pub fn is_seal(&self) -> bool {
        matches!(self, BondTx::Seal { .. })
    }
}

fn digest(domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for p in [NETWORK_MAGIC, domain].iter().chain(parts) {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    *h.finalize().as_bytes()
}

fn opt32(x: &Option<[u8; 32]>) -> Vec<u8> {
    match x {
        Some(v) => [&[1u8][..], v].concat(),
        None => vec![0],
    }
}

fn opt_mine(x: &Option<MineAuth>) -> Vec<u8> {
    match x {
        Some(m) => [&[1u8][..], &m.bond_id, &m.delegate_seq.to_le_bytes()].concat(),
        None => vec![0],
    }
}

/// What the owner signs to register: the coin, its first delegation and its
/// payout address.
pub fn register_digest(
    opening: &BondOpening,
    mining_root: &Option<[u8; 32]>,
    delegate_until: u64,
    payout: &Option<[u8; 32]>,
) -> [u8; 32] {
    digest(
        REGISTER_DOMAIN,
        &[&opening.coin_id(), &opt32(mining_root), &delegate_until.to_le_bytes(), &opt32(payout)],
    )
}

/// What the owner signs to delegate.
pub fn delegate_digest(bond_id: &[u8; 32], seq: u64, mining_root: &Option<[u8; 32]>, delegate_until: u64) -> [u8; 32] {
    digest(DELEGATE_DOMAIN, &[bond_id, &seq.to_le_bytes(), &opt32(mining_root), &delegate_until.to_le_bytes()])
}

/// What the mining key signs after the proof of work: the exact candidate,
/// its parent and its work.
pub fn mine_digest(
    height: u64,
    prev_header_hash: &[u8; 32],
    mine: &MineAuth,
    mining_hash: &[u8; 32],
    extension: &Extension,
) -> [u8; 32] {
    digest(
        MINE_DOMAIN,
        &[
            &height.to_le_bytes(),
            prev_header_hash,
            &mine.bond_id,
            &mine.delegate_seq.to_le_bytes(),
            mining_hash,
            &extension.nonce.to_le_bytes(),
            &extension.final_hash,
        ],
    )
}

/// The midstate fold item of a bond transaction. A seal contributes its
/// authorization and root but not its signature, which is made after the
/// proof of work over the header this fold feeds. Operations contribute
/// everything, their owner signatures included.
pub fn commit_hash(tx: &BondTx) -> [u8; 32] {
    match tx {
        BondTx::Seal { mine, root, .. } => digest(SEAL_COMMIT_DOMAIN, &[&opt_mine(mine), root]),
        op => digest(OP_COMMIT_DOMAIN, &[&bincode::serialize(op).expect("bond operation serializes")]),
    }
}

/// Verify a canonical MSS signature from `pk` over `msg`.
pub fn verify_mss(pk: &[u8; 32], msg: &[u8; 32], sig: &[u8]) -> Result<()> {
    ensure!(!sig.is_empty() && sig.len() <= MAX_SIGNATURE_SIZE, "signature size out of bounds");
    let parsed = mss::MssSignature::from_bytes(sig).map_err(|e| anyhow!("malformed MSS signature: {e}"))?;
    ensure!(parsed.to_bytes() == sig, "non-canonical MSS signature encoding");
    ensure!(mss::verify(&parsed, msg, pk), "signature does not verify");
    Ok(())
}

/// The MSS leaves a bond transaction's signatures use, as `(master key,
/// leaf index)`, so the node's leaf index can keep wallets off them. The
/// seal's key is the mining root `plan_root` the block was checked against.
pub fn signature_leaves(tx: &BondTx, plan_root: Option<[u8; 32]>) -> Vec<([u8; 32], u64)> {
    let leaf = |sig: &[u8]| mss::MssSignature::from_bytes(sig).ok().map(|s| s.leaf_index);
    match tx {
        BondTx::Register { opening, owner_sig, .. } => {
            leaf(owner_sig).map(|l| (opening.owner_pk, l)).into_iter().collect()
        }
        // The owner key is in the bond record, not the operation.
        BondTx::Delegate { .. } => Vec::new(),
        BondTx::Seal { sig, .. } => match (plan_root, leaf(sig)) {
            (Some(root), Some(l)) => vec![(root, l)],
            _ => Vec::new(),
        },
    }
}

// ── State ───────────────────────────────────────────────────────────────────

/// One registered bond, keyed by its coin id.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BondRecord {
    pub value: u64,
    pub owner: [u8; 32],
    /// Registration height plus `WINDOW`.
    pub eligible_from: u64,
    /// Unlock height minus `MARGIN`: the first height it can no longer mine
    /// or be paid a royalty.
    pub eligible_until: u64,
    pub mining_root: Option<[u8; 32]>,
    pub delegate_until: u64,
    pub delegate_seq: u64,
    pub payout: Option<[u8; 32]>,
}

impl BondRecord {
    /// Whether this record can authorize the block at `height`.
    pub fn can_mine(&self, height: u64) -> bool {
        self.eligible_from <= height
            && height < self.eligible_until
            && self.mining_root.is_some()
            && height < self.delegate_until
    }

    fn commit(&self, id: &[u8; 32], out: &mut Vec<u8>) {
        out.extend_from_slice(id);
        out.extend_from_slice(&self.value.to_le_bytes());
        out.extend_from_slice(&self.owner);
        out.extend_from_slice(&self.eligible_from.to_le_bytes());
        out.extend_from_slice(&self.eligible_until.to_le_bytes());
        out.extend_from_slice(&opt32(&self.mining_root));
        out.extend_from_slice(&self.delegate_until.to_le_bytes());
        out.extend_from_slice(&self.delegate_seq.to_le_bytes());
        out.extend_from_slice(&opt32(&self.payout));
    }
}

/// Bond state, part of `State`. `counts` and `prune_at` are derived from
/// `ring` and `records`; they are not serialized and are rebuilt on load
/// ([`BondState::rebuild_derived`]).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct BondState {
    pub records: im::OrdMap<[u8; 32], BondRecord>,
    /// The mining bonds of the last `WINDOW - 1` blocks from
    /// `REGISTER_HEIGHT`, oldest first; `None` for an unbonded block.
    pub ring: im::Vector<Option<[u8; 32]>>,
    /// Subsidy never issued from `TAPER_HEIGHT`: withheld subsidy plus owed
    /// royalties nobody could be paid.
    pub never_issued: u128,
    #[serde(skip)]
    pub counts: im::OrdMap<[u8; 32], u64>,
    #[serde(skip)]
    pub prune_at: im::OrdMap<u64, Vec<[u8; 32]>>,
}

/// The parent state's view of a block's mining bond.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// `(value, n)` for `bonded_pow::split`; `None` for an unbonded block.
    pub bond: Option<(u64, u64)>,
    pub mine: Option<MineAuth>,
    /// The key that must sign the seal.
    pub mining_root: Option<[u8; 32]>,
}

/// How a block's scheduled subsidy is paid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Payout {
    pub scheduled: u64,
    pub split: bp::Split,
    /// Owed out of `split.miner`; zero when none is owed.
    pub royalty: u64,
    /// `(legacy coin id, payout address)` when the owed royalty is paid.
    pub payee: Option<([u8; 32], [u8; 32])>,
}

impl Payout {
    /// The original schedule, untouched: below `TAPER_HEIGHT` and with no
    /// royalty owed.
    pub fn scheduled(scheduled: u64) -> Self {
        Payout { scheduled, split: bp::Split { miner: scheduled, unminted: 0 }, royalty: 0, payee: None }
    }

    /// What the producer's own coinbase outputs carry, before fees.
    pub fn producer(&self) -> u64 {
        self.split.miner - self.royalty
    }

    /// What the royalty outputs carry: the royalty, when it is paid.
    pub fn paid_royalty(&self) -> u64 {
        if self.payee.is_some() { self.royalty } else { 0 }
    }

    /// Subsidy issued: the producer's share and a paid royalty.
    pub fn issued(&self) -> u64 {
        self.producer() + self.paid_royalty()
    }

    /// Subsidy this block leaves unissued.
    pub fn unissued(&self) -> u128 {
        (self.scheduled - self.issued()) as u128
    }
}

impl BondState {
    /// Blocks `id` mined among the last `WINDOW - 1`.
    pub fn count(&self, id: &[u8; 32]) -> u64 {
        self.counts.get(id).copied().unwrap_or(0)
    }

    /// The commitment a seal carries: records, ring and counter, in a fixed
    /// order and fixed-width encoding.
    pub fn root(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(64 + self.records.len() * 160 + self.ring.len() * 33);
        buf.extend_from_slice(&(self.records.len() as u64).to_le_bytes());
        for (id, r) in self.records.iter() {
            r.commit(id, &mut buf);
        }
        buf.extend_from_slice(&(self.ring.len() as u64).to_le_bytes());
        for slot in self.ring.iter() {
            match slot {
                Some(id) => {
                    buf.push(1);
                    buf.extend_from_slice(id);
                }
                None => buf.push(0),
            }
        }
        buf.extend_from_slice(&self.never_issued.to_le_bytes());
        digest(STATE_DOMAIN, &[&buf])
    }

    /// Recompute `counts` and `prune_at` from `ring` and `records`.
    pub fn rebuild_derived(&mut self) {
        let mut counts = im::OrdMap::new();
        for id in self.ring.iter().flatten() {
            let c: u64 = counts.get(id).copied().unwrap_or(0);
            counts.insert(*id, c + 1);
        }
        self.counts = counts;
        let mut prune_at: im::OrdMap<u64, Vec<[u8; 32]>> = im::OrdMap::new();
        for (id, r) in self.records.iter() {
            let key = r.eligible_until.saturating_add(bp::WINDOW);
            let mut ids = prune_at.get(&key).cloned().unwrap_or_default();
            ids.push(*id);
            prune_at.insert(key, ids);
        }
        self.prune_at = prune_at;
    }

    /// The plan for the block at `height`, from this (parent) state.
    pub fn plan(&self, height: u64, mine: Option<&MineAuth>) -> Result<Plan> {
        let Some(m) = mine else {
            return Ok(Plan::default());
        };
        let r = self
            .records
            .get(&m.bond_id)
            .ok_or_else(|| anyhow!("mining bond {} is not registered", hex::encode(m.bond_id)))?;
        ensure!(r.can_mine(height), "bond {} cannot authorize height {}", hex::encode(m.bond_id), height);
        ensure!(
            m.delegate_seq == r.delegate_seq,
            "stale delegation sequence {} for bond {} (now {})",
            m.delegate_seq,
            hex::encode(m.bond_id),
            r.delegate_seq
        );
        Ok(Plan { bond: Some((r.value, self.count(&m.bond_id) + 1)), mine: Some(*m), mining_root: r.mining_root })
    }

    /// Apply one registration or delegation at `height`. `coins` and
    /// `window` are the state after the block's ordinary transactions and
    /// before its coinbase. Owner signatures are checked unless `check_sigs`
    /// is false (trusted replay of the node's own database only).
    pub fn apply_op(
        &mut self,
        coins: &UtxoAccumulator,
        window: &CoinbaseWindow,
        height: u64,
        op: &BondTx,
        legacy: &[LegacyBond],
        check_sigs: bool,
    ) -> Result<()> {
        match op {
            BondTx::Register { opening, mining_root, delegate_until, payout, owner_sig } => {
                let id = opening.coin_id();
                ensure!(
                    bp::registration_ok(height, opening.value, opening.unlock_height),
                    "bond {} misses the floor or lock at height {} (value {}, unlock {}, floor {})",
                    hex::encode(id),
                    height,
                    opening.value,
                    opening.unlock_height,
                    bp::min_bond_value(height)
                );
                ensure!(coins.contains(&id), "bond coin {} is not live", hex::encode(id));
                ensure!(window.created_at(&id).is_none(), "bond coin {} is an immature coinbase output", hex::encode(id));
                ensure!(!self.records.contains_key(&id), "bond {} is already registered", hex::encode(id));
                let eligible_until = bp::eligible_until(opening.unlock_height);
                ensure!(*delegate_until <= eligible_until, "delegation outlasts the bond's eligibility");
                if payout.is_some() {
                    ensure!(
                        legacy.binary_search_by(|b| b.coin_id.cmp(&id)).is_ok(),
                        "only bonds on the legacy list may set a payout address"
                    );
                }
                if check_sigs {
                    let msg = register_digest(opening, mining_root, *delegate_until, payout);
                    verify_mss(&opening.owner_pk, &msg, owner_sig).map_err(|e| anyhow!("owner signature: {e}"))?;
                }
                let record = BondRecord {
                    value: opening.value,
                    owner: opening.owner_pk,
                    eligible_from: height + bp::WINDOW,
                    eligible_until,
                    mining_root: *mining_root,
                    delegate_until: *delegate_until,
                    delegate_seq: 0,
                    payout: *payout,
                };
                let key = eligible_until.saturating_add(bp::WINDOW);
                let mut ids = self.prune_at.get(&key).cloned().unwrap_or_default();
                ids.push(id);
                self.prune_at.insert(key, ids);
                self.records.insert(id, record);
            }
            BondTx::Delegate { bond_id, seq, mining_root, delegate_until, owner_sig } => {
                ensure!(height >= bp::REGISTER_HEIGHT, "bond operations are invalid below height {}", bp::REGISTER_HEIGHT);
                let record = self
                    .records
                    .get(bond_id)
                    .cloned()
                    .ok_or_else(|| anyhow!("bond {} is not registered", hex::encode(bond_id)))?;
                ensure!(height < record.eligible_until, "bond {} is past its eligibility", hex::encode(bond_id));
                ensure!(*seq == record.delegate_seq + 1, "delegation sequence must be {}", record.delegate_seq + 1);
                ensure!(*delegate_until <= record.eligible_until, "delegation outlasts the bond's eligibility");
                if check_sigs {
                    let msg = delegate_digest(bond_id, *seq, mining_root, *delegate_until);
                    verify_mss(&record.owner, &msg, owner_sig).map_err(|e| anyhow!("owner signature: {e}"))?;
                }
                self.records.insert(
                    *bond_id,
                    BondRecord { mining_root: *mining_root, delegate_until: *delegate_until, delegate_seq: *seq, ..record },
                );
            }
            BondTx::Seal { .. } => bail!("a seal is not a bond operation"),
        }
        Ok(())
    }

    /// Close the block at `height`: record its mining bond in the ring, drop
    /// records whose history has aged out, and add what it left unissued.
    pub fn end_block(&mut self, height: u64, mined: Option<[u8; 32]>, unissued: u128) {
        self.ring.push_back(mined);
        if let Some(id) = mined {
            let c = self.count(&id);
            self.counts.insert(id, c + 1);
        }
        while self.ring.len() as u64 > bp::WINDOW - 1 {
            if let Some(Some(old)) = self.ring.pop_front() {
                match self.count(&old) {
                    0 | 1 => {
                        self.counts.remove(&old);
                    }
                    c => {
                        self.counts.insert(old, c - 1);
                    }
                }
            }
        }
        while let Some((key, _)) = self.prune_at.get_min().cloned() {
            if key > height {
                break;
            }
            if let Some(ids) = self.prune_at.remove(&key) {
                for id in ids {
                    self.records.remove(&id);
                }
            }
        }
        self.never_issued += unissued;
    }
}

// ── Blocks ──────────────────────────────────────────────────────────────────

/// A block's bond transactions, in order.
pub struct BlockBonds<'a> {
    pub ops: Vec<&'a BondTx>,
    pub seal: Option<&'a BondTx>,
}

impl BlockBonds<'_> {
    /// The seal's authorization, if the block is bonded.
    pub fn mine(&self) -> Option<&MineAuth> {
        match self.seal {
            Some(BondTx::Seal { mine, .. }) => mine.as_ref(),
            _ => None,
        }
    }

    pub fn root(&self) -> Option<&[u8; 32]> {
        match self.seal {
            Some(BondTx::Seal { root, .. }) => Some(root),
            _ => None,
        }
    }
}

/// Collect and shape-check a block's bond transactions: none below
/// `REGISTER_HEIGHT`; from it, after every other transaction, at most
/// `MAX_BOND_OPS` operations and exactly one seal, last.
pub fn scan_block(height: u64, txs: &[Transaction]) -> Result<BlockBonds<'_>> {
    let mut ops = Vec::new();
    let mut seal = None;
    let mut in_bond_tail = false;
    for (i, tx) in txs.iter().enumerate() {
        let Transaction::Bond(b) = tx else {
            ensure!(!in_bond_tail, "bond transactions must follow every other transaction");
            continue;
        };
        ensure!(height >= bp::REGISTER_HEIGHT, "bond transactions are invalid below height {}", bp::REGISTER_HEIGHT);
        in_bond_tail = true;
        match b {
            BondTx::Seal { mine, sig, .. } => {
                ensure!(i + 1 == txs.len(), "the seal must be the block's last transaction");
                ensure!(sig.len() <= MAX_SIGNATURE_SIZE, "mining signature too large");
                ensure!(mine.is_some() || sig.is_empty(), "an unbonded seal carries no signature");
                seal = Some(b);
            }
            BondTx::Register { owner_sig, .. } | BondTx::Delegate { owner_sig, .. } => {
                ensure!(owner_sig.len() <= MAX_SIGNATURE_SIZE, "owner signature too large");
                ops.push(b);
            }
        }
    }
    ensure!(ops.len() <= MAX_BOND_OPS, "{} bond operations exceed {}", ops.len(), MAX_BOND_OPS);
    ensure!(height < bp::REGISTER_HEIGHT || seal.is_some(), "a block at height {} must end with a seal", height);
    Ok(BlockBonds { ops, seal })
}

/// The split, the royalty and its payee for the block at `height`, from the
/// parent state and the block's plan.
pub fn payout(parent: &BondState, height: u64, scheduled: u64, plan: &Plan, legacy: &[LegacyBond]) -> Result<Payout> {
    let split = bp::split(height, scheduled, plan.bond).map_err(|e| anyhow!("invalid bond context: {e:?}"))?;
    let (royalty, payee) = match bp::royalty_owed(height, legacy) {
        Some(j) => {
            let id = legacy[j].coin_id;
            let payee = parent.records.get(&id).and_then(|r| r.payout).map(|p| (id, p));
            (bp::royalty(height, scheduled, split.miner), payee)
        }
        None => (0, None),
    };
    Ok(Payout { scheduled, split, royalty, payee })
}

/// The coinbase outputs that pay a block's royalty:
/// `decompose_value(royalty)` to the payout address, with salts
/// [`royalty_salt`].
pub fn royalty_outputs(height: u64, payout: &Payout) -> Vec<CoinbaseOutput> {
    let Some((coin_id, address)) = payout.payee else {
        return Vec::new();
    };
    decompose_value(payout.royalty)
        .into_iter()
        .enumerate()
        .map(|(i, value)| CoinbaseOutput { address, value, salt: royalty_salt(height, &coin_id, i as u32) })
        .collect()
}

/// The salt of the `index`-th royalty output of the block at `height`, paid
/// for the legacy coin `coin_id`: `BLAKE3(domain || height LE || coin id ||
/// index LE)`.
pub fn royalty_salt(height: u64, coin_id: &[u8; 32], index: u32) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(ROYALTY_SALT_DOMAIN);
    h.update(&height.to_le_bytes());
    h.update(coin_id);
    h.update(&index.to_le_bytes());
    *h.finalize().as_bytes()
}

/// Where a block's royalty outputs for `coin_id` sit in its coinbase, in
/// output order: the outputs carrying the salts `royalty_salt(height,
/// coin_id, 0..)`, up to the first index missing. For display (the
/// explorer); validity is `check_coinbase`'s.
pub fn find_royalty(coinbase: &[CoinbaseOutput], height: u64, coin_id: &[u8; 32]) -> Vec<usize> {
    let mut found = Vec::new();
    for i in 0..coinbase.len() as u32 {
        let salt = royalty_salt(height, coin_id, i);
        match coinbase.iter().position(|c| c.salt == salt) {
            Some(at) => found.push(at),
            None => break,
        }
    }
    found
}

/// Everything a block's bond rules decide, from the parent's bond state and
/// the block's operations and authorization.
#[derive(Clone, Debug)]
pub struct Prepared {
    /// The bond state after the block.
    pub bonds: BondState,
    pub plan: Plan,
    pub payout: Payout,
    /// Coinbase outputs the block must include to pay the royalty.
    pub royalty: Vec<CoinbaseOutput>,
    /// What the block's seal must carry: `bonds.root()`.
    pub root: [u8; 32],
}

impl Prepared {
    /// What the producer's own coinbase outputs total, with `fees`.
    pub fn producer_total(&self, fees: u64) -> Option<u64> {
        self.payout.producer().checked_add(fees)
    }

    /// The seal this block carries, unsigned.
    pub fn seal(&self) -> Transaction {
        Transaction::Bond(BondTx::Seal { mine: self.plan.mine, root: self.root, sig: Vec::new() })
    }
}

/// Run a block's bond rules: the plan from the parent, the operations against
/// `coins` and `window` (the state after the block's ordinary transactions),
/// the payout from the parent's records, and the end of the block. Used by
/// validation and by template builders alike.
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    parent: &BondState,
    height: u64,
    scheduled: u64,
    ops: &[&BondTx],
    mine: Option<&MineAuth>,
    coins: &UtxoAccumulator,
    window: &CoinbaseWindow,
    legacy: &[LegacyBond],
    check_sigs: bool,
) -> Result<Prepared> {
    let plan = parent.plan(height, mine)?;
    let payout = payout(parent, height, scheduled, &plan, legacy)?;
    let mut bonds = parent.clone();
    for op in ops {
        bonds.apply_op(coins, window, height, op, legacy, check_sigs)?;
    }
    bonds.end_block(height, plan.mine.map(|m| m.bond_id), payout.unissued());
    let royalty = royalty_outputs(height, &payout);
    let root = bonds.root();
    Ok(Prepared { bonds, plan, payout, royalty, root })
}

/// Check a coinbase against a block's payout: it holds each royalty output
/// exactly once, anywhere, and its other outputs total the producer's share
/// plus `fees`. Values are checked to be nonzero powers of two by the caller.
pub fn check_coinbase(coinbase: &[CoinbaseOutput], payout: &Payout, royalty: &[CoinbaseOutput], fees: u64) -> Result<()> {
    let wanted: std::collections::HashSet<[u8; 32]> = royalty.iter().map(|o| o.coin_id()).collect();
    let mut found = 0usize;
    let mut producer: u64 = 0;
    for cb in coinbase {
        if wanted.contains(&cb.coin_id()) {
            found += 1;
        } else {
            producer = producer.checked_add(cb.value).ok_or_else(|| anyhow!("coinbase value overflow"))?;
        }
    }
    ensure!(found == wanted.len(), "coinbase is missing {} of the royalty's {} outputs", wanted.len() - found, wanted.len());
    let expected = payout.producer().checked_add(fees).ok_or_else(|| anyhow!("reward overflow"))?;
    ensure!(
        producer == expected,
        "Coinbase total {} != expected {} (reward {} + fees {})",
        producer,
        expected,
        payout.producer(),
        fees
    );
    Ok(())
}

/// Check a seal's mining signature after the block's proof of work.
pub fn verify_seal(
    plan: &Plan,
    seal: &BondTx,
    height: u64,
    prev_header_hash: &[u8; 32],
    mining_hash: &[u8; 32],
    extension: &Extension,
) -> Result<()> {
    let BondTx::Seal { mine, sig, .. } = seal else {
        bail!("not a seal");
    };
    let Some(m) = mine else {
        return Ok(());
    };
    let root = plan.mining_root.ok_or_else(|| anyhow!("bonded block without a mining root"))?;
    let msg = mine_digest(height, prev_header_hash, m, mining_hash, extension);
    verify_mss(&root, &msg, sig).map_err(|e| anyhow!("mining signature: {e}"))
}

// ── Templates ───────────────────────────────────────────────────────────────

/// The authorization a template at `height` should carry for a node holding
/// the mining key `root`: among bonds delegated to that key, the one furthest
/// under its quota, by the parent state. `None` below `REGISTER_HEIGHT` or
/// when none can mine.
pub fn choose_mine(parent: &BondState, height: u64, root: &[u8; 32]) -> Option<MineAuth> {
    if height < bp::REGISTER_HEIGHT {
        return None;
    }
    parent
        .records
        .iter()
        .filter(|(_, r)| r.mining_root.as_ref() == Some(root) && r.can_mine(height))
        // Lowest (n + 1) / value first. Values are powers of two below 2^64
        // and counts below 2^32, so the cross products fit u128.
        .min_by(|(a, ra), (b, rb)| {
            let na = (parent.count(a) + 1) as u128 * rb.value as u128;
            let nb = (parent.count(b) + 1) as u128 * ra.value as u128;
            na.cmp(&nb).then(a.cmp(b))
        })
        .map(|(id, r)| MineAuth { bond_id: *id, delegate_seq: r.delegate_seq })
}

/// A template's coinbase: the caller's outputs with the royalty outputs
/// placed after the first. The caller's first output stays first (pools
/// commit their share tree in its salt) and its last stays last (Midwimble's
/// merge commitment must be the coinbase's last output).
pub fn with_royalty(mut caller: Vec<CoinbaseOutput>, royalty: &[CoinbaseOutput]) -> Vec<CoinbaseOutput> {
    let at = caller.len().min(1);
    caller.splice(at..at, royalty.iter().cloned());
    caller
}

/// Add a solved block's mining signature to its seal, signing with `key`
/// when the seal names a bond delegated to it. Returns whether it signed.
pub fn sign_seal(
    txs: &mut [Transaction],
    key: &mut mss::MssKeypair,
    height: u64,
    prev_header_hash: &[u8; 32],
    mining_hash: &[u8; 32],
    extension: &Extension,
) -> Result<bool> {
    let Some(Transaction::Bond(BondTx::Seal { mine: Some(m), sig, .. })) = txs.last_mut() else {
        return Ok(false);
    };
    if !sig.is_empty() {
        return Ok(false);
    }
    let msg = mine_digest(height, prev_header_hash, m, mining_hash, extension);
    *sig = key.sign(&msg)?.to_bytes();
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opening(value: u64, unlock: u64, owner: &mss::MssKeypair, salt: u8) -> BondOpening {
        BondOpening { identifier: [7; 32], unlock_height: unlock, owner_pk: owner.master_pk, value, salt: [salt; 32] }
    }

    fn keys(seed: u8) -> mss::MssKeypair {
        mss::keygen(&[seed; 32], 4).unwrap()
    }

    fn sign(k: &mut mss::MssKeypair, msg: &[u8; 32]) -> Vec<u8> {
        k.sign(msg).unwrap().to_bytes()
    }

    fn register(owner: &mut mss::MssKeypair, o: &BondOpening, root: Option<[u8; 32]>, until: u64, payout: Option<[u8; 32]>) -> BondTx {
        let msg = register_digest(o, &root, until, &payout);
        BondTx::Register { opening: o.clone(), mining_root: root, delegate_until: until, payout, owner_sig: sign(owner, &msg) }
    }

    fn coins_with(ids: &[[u8; 32]]) -> UtxoAccumulator {
        let mut c = UtxoAccumulator::new();
        for id in ids {
            c.insert(*id, true);
        }
        c
    }

    fn record(value: u64, root: Option<[u8; 32]>, payout: Option<[u8; 32]>) -> BondRecord {
        BondRecord {
            value,
            owner: [0; 32],
            eligible_from: 0,
            eligible_until: u64::MAX,
            mining_root: root,
            delegate_until: u64::MAX,
            delegate_seq: 0,
            payout,
        }
    }

    const H: u64 = bp::REGISTER_HEIGHT + 10;

    #[test]
    fn register_then_mine_after_maturity() {
        let mut owner = keys(1);
        let o = opening(1 << 40, H + bp::WINDOW + bp::MARGIN + 10_000, &owner, 1);
        let id = o.coin_id();
        let coins = coins_with(&[id]);
        let w = CoinbaseWindow::default();
        let mut st = BondState::default();
        let op = register(&mut owner, &o, Some([9; 32]), u64::MAX >> 1, None);
        assert!(st.apply_op(&coins, &w, H, &op, &[], true).is_err(), "delegation past eligibility");
        let until = bp::eligible_until(o.unlock_height);
        let op = register(&mut owner, &o, Some([9; 32]), until, None);
        st.apply_op(&coins, &w, H, &op, &[], true).unwrap();
        assert!(st.apply_op(&coins, &w, H, &op, &[], true).is_err(), "twice");
        let r = &st.records[&id];
        assert_eq!((r.eligible_from, r.eligible_until, r.delegate_seq), (H + bp::WINDOW, until, 0));
        let auth = MineAuth { bond_id: id, delegate_seq: 0 };
        assert!(st.plan(H + bp::WINDOW - 1, Some(&auth)).is_err(), "immature");
        let p = st.plan(H + bp::WINDOW, Some(&auth)).unwrap();
        assert_eq!((p.bond, p.mining_root), (Some((1 << 40, 1)), Some([9; 32])));
        let stale = MineAuth { delegate_seq: 1, ..auth };
        assert!(st.plan(H + bp::WINDOW, Some(&stale)).is_err(), "stale sequence");
        assert!(st.plan(until, Some(&auth)).is_err(), "past eligibility");
        assert_eq!(st.plan(H, None).unwrap(), Plan::default());
    }

    #[test]
    fn register_checks() {
        let mut owner = keys(2);
        let mut other = keys(3);
        let o = opening(1 << 40, H + bp::WINDOW + bp::MARGIN + 10_000, &owner, 2);
        let id = o.coin_id();
        let until = bp::eligible_until(o.unlock_height);
        let empty = UtxoAccumulator::new();
        let coins = coins_with(&[id]);
        let w = CoinbaseWindow::default();
        let mut st = BondState::default();
        let op = register(&mut owner, &o, None, 0, None);
        assert!(st.apply_op(&empty, &w, H, &op, &[], true).is_err(), "not live");
        let op = register(&mut other, &o, None, 0, None);
        assert!(st.apply_op(&coins, &w, H, &op, &[], true).is_err(), "wrong signer");
        let small = opening(1, o.unlock_height, &owner, 2);
        let op = register(&mut owner, &small, None, 0, None);
        assert!(st.apply_op(&coins_with(&[small.coin_id()]), &w, H, &op, &[], true).is_err(), "floor");
        let short = opening(1 << 40, H + bp::WINDOW + bp::MARGIN, &owner, 2);
        let op = register(&mut owner, &short, None, 0, None);
        assert!(st.apply_op(&coins_with(&[short.coin_id()]), &w, H, &op, &[], true).is_err(), "lock");
        let op = register(&mut owner, &o, None, 0, Some([5; 32]));
        assert!(st.apply_op(&coins, &w, H, &op, &[], true).is_err(), "payout off the list");
        let listed = [LegacyBond { coin_id: id, value: 1 << 40, until }];
        st.apply_op(&coins, &w, H, &op, &listed, true).unwrap();
        assert_eq!(st.records[&id].payout, Some([5; 32]));
        let o2 = opening(1 << 40, o.unlock_height, &owner, 3);
        let mut win = CoinbaseWindow::default();
        win.record(H - 1, &[o2.coin_id()]);
        let op = register(&mut owner, &o2, None, 0, None);
        assert!(st.apply_op(&coins_with(&[o2.coin_id()]), &win, H, &op, &[], true).is_err(), "immature coinbase");
        let o3 = opening(1 << 40, o.unlock_height, &owner, 4);
        let op = register(&mut owner, &o3, None, 0, None);
        let below = bp::REGISTER_HEIGHT - 1;
        assert!(st.apply_op(&coins_with(&[o3.coin_id()]), &w, below, &op, &[], true).is_err(), "too early");
        // Trusted replay skips only the signature.
        let forged = BondTx::Register {
            opening: o3.clone(), mining_root: None, delegate_until: 0, payout: None, owner_sig: vec![1, 2, 3],
        };
        assert!(st.apply_op(&coins_with(&[o3.coin_id()]), &w, H, &forged, &[], true).is_err());
        st.apply_op(&coins_with(&[o3.coin_id()]), &w, H, &forged, &[], false).unwrap();
    }

    #[test]
    fn delegate_rules() {
        let mut owner = keys(4);
        let o = opening(1 << 40, H + bp::WINDOW + bp::MARGIN + 10_000, &owner, 5);
        let id = o.coin_id();
        let until = bp::eligible_until(o.unlock_height);
        let coins = coins_with(&[id]);
        let w = CoinbaseWindow::default();
        let mut st = BondState::default();
        st.apply_op(&coins, &w, H, &register(&mut owner, &o, None, 0, None), &[], true).unwrap();
        let mk = |owner: &mut mss::MssKeypair, seq: u64, root: Option<[u8; 32]>, du: u64| {
            let msg = delegate_digest(&id, seq, &root, du);
            BondTx::Delegate { bond_id: id, seq, mining_root: root, delegate_until: du, owner_sig: sign(owner, &msg) }
        };
        assert!(st.apply_op(&coins, &w, H + 1, &mk(&mut owner, 2, Some([1; 32]), until), &[], true).is_err(), "seq");
        assert!(st.apply_op(&coins, &w, H + 1, &mk(&mut owner, 1, Some([1; 32]), until + 1), &[], true).is_err(), "until");
        st.apply_op(&coins, &w, H + 1, &mk(&mut owner, 1, Some([1; 32]), until), &[], true).unwrap();
        assert_eq!(st.records[&id].mining_root, Some([1; 32]));
        assert_eq!(st.records[&id].delegate_seq, 1);
        let mut other = keys(5);
        assert!(st.apply_op(&coins, &w, H + 2, &mk(&mut other, 2, None, 0), &[], true).is_err(), "signer");
        assert!(st.apply_op(&coins, &w, until, &mk(&mut owner, 2, None, 0), &[], true).is_err(), "expired");
    }

    #[test]
    fn ring_counts_and_pruning() {
        let mut st = BondState::default();
        let a = [1; 32];
        let b = [2; 32];
        for i in 0..(bp::WINDOW - 1) {
            st.end_block(H + i, if i % 2 == 0 { Some(a) } else { None }, 0);
        }
        assert_eq!(st.ring.len() as u64, bp::WINDOW - 1);
        let expect_a = (bp::WINDOW - 1).div_ceil(2);
        assert_eq!(st.count(&a), expect_a);
        st.end_block(H + bp::WINDOW, Some(b), 7);
        assert_eq!(st.ring.len() as u64, bp::WINDOW - 1);
        assert_eq!(st.count(&a), expect_a - 1);
        assert_eq!(st.count(&b), 1);
        assert_eq!(st.never_issued, 7);
        let mut rebuilt = st.clone();
        rebuilt.counts = Default::default();
        rebuilt.rebuild_derived();
        assert_eq!(rebuilt.counts, st.counts);
        // A record goes once its quota history has aged out.
        st.records.insert(a, BondRecord { eligible_until: H, ..record(1, None, None) });
        st.rebuild_derived();
        st.end_block(H + bp::WINDOW - 1, None, 0);
        assert!(st.records.contains_key(&a));
        st.end_block(H + bp::WINDOW, None, 0);
        assert!(!st.records.contains_key(&a));
    }

    #[test]
    fn root_is_deterministic_and_covers_everything() {
        let mut st = BondState::default();
        let r0 = st.root();
        st.end_block(H, None, 0);
        let r1 = st.root();
        assert_ne!(r0, r1, "ring slot");
        let mut s2 = st.clone();
        s2.never_issued += 1;
        assert_ne!(s2.root(), r1, "counter");
        let mut s3 = st.clone();
        s3.counts.insert([3; 32], 9);
        assert_eq!(s3.root(), r1, "derived fields are not committed");
        let mut s4 = st.clone();
        s4.records.insert([4; 32], record(1, None, None));
        let mut s5 = s4.clone();
        s5.records.insert([4; 32], record(1, None, Some([1; 32])));
        assert_ne!(s4.root(), r1, "a record");
        assert_ne!(s5.root(), s4.root(), "a record's fields");
        let bytes = bincode::serialize(&st).unwrap();
        let mut back: BondState = bincode::deserialize(&bytes).unwrap();
        back.rebuild_derived();
        assert_eq!(back.root(), r1);
        assert_eq!(back, st);
    }

    #[test]
    fn commit_hash_ignores_only_the_mining_signature() {
        let auth = Some(MineAuth { bond_id: [1; 32], delegate_seq: 3 });
        let a = BondTx::Seal { mine: auth, root: [5; 32], sig: vec![] };
        let b = BondTx::Seal { mine: auth, root: [5; 32], sig: vec![9; 10] };
        let c = BondTx::Seal { mine: Some(MineAuth { bond_id: [1; 32], delegate_seq: 4 }), root: [5; 32], sig: vec![] };
        let d = BondTx::Seal { mine: auth, root: [6; 32], sig: vec![] };
        let e = BondTx::Seal { mine: None, root: [5; 32], sig: vec![] };
        assert_eq!(commit_hash(&a), commit_hash(&b));
        for other in [&c, &d, &e] {
            assert_ne!(commit_hash(&a), commit_hash(other));
        }
        let f = BondTx::Delegate { bond_id: [1; 32], seq: 1, mining_root: None, delegate_until: 0, owner_sig: vec![1] };
        let g = BondTx::Delegate { bond_id: [1; 32], seq: 1, mining_root: None, delegate_until: 0, owner_sig: vec![2] };
        assert_ne!(commit_hash(&f), commit_hash(&g), "operation signatures are committed");
    }

    #[test]
    fn scan_shapes() {
        let seal = Transaction::Bond(BondTx::Seal { mine: Some(MineAuth { bond_id: [1; 32], delegate_seq: 0 }), root: [0; 32], sig: vec![] });
        let bare = Transaction::Bond(BondTx::Seal { mine: None, root: [0; 32], sig: vec![1] });
        let op = Transaction::Bond(BondTx::Delegate {
            bond_id: [1; 32], seq: 1, mining_root: None, delegate_until: 0, owner_sig: vec![],
        });
        let commit = Transaction::Commit { commitment: [3; 32], spam_nonce: 0 };
        assert!(scan_block(bp::REGISTER_HEIGHT - 1, std::slice::from_ref(&op)).is_err(), "too early");
        assert!(scan_block(bp::REGISTER_HEIGHT - 1, &[commit.clone()]).is_ok());
        assert!(scan_block(H, &[commit.clone()]).is_err(), "no seal");
        assert!(scan_block(H, &[seal.clone(), op.clone()]).is_err(), "seal not last");
        assert!(scan_block(H, &[op.clone(), commit.clone(), seal.clone()]).is_err(), "op before a transaction");
        assert!(scan_block(H, &[bare]).is_err(), "signature on an unbonded seal");
        let ok = [commit, op.clone(), seal.clone()];
        let s = scan_block(H, &ok).unwrap();
        assert_eq!(s.ops.len(), 1);
        assert_eq!(s.mine(), Some(&MineAuth { bond_id: [1; 32], delegate_seq: 0 }));
        let mut many = vec![op; MAX_BOND_OPS + 1];
        many.push(seal);
        assert!(scan_block(H, &many).is_err());
    }

    #[test]
    fn payout_and_royalty() {
        let s = 1u64 << 29;
        let id = [4; 32];
        let list = [LegacyBond { coin_id: id, value: 1 << 37, until: u64::MAX }];
        let mut st = BondState::default();
        let h = bp::ROYALTY_FROM + 5;
        // Owed, unregistered: never issued.
        let p = payout(&st, h, s, &Plan::default(), &list).unwrap();
        assert_eq!(p.royalty, bp::royalty(h, s, p.split.miner));
        assert_eq!(p.payee, None);
        assert_eq!(p.unissued(), p.split.unminted as u128 + p.royalty as u128);
        assert_eq!(p.issued() as u128 + p.unissued(), s as u128);
        // Registered with a payout: paid, as one output when it is S/64.
        st.records.insert(id, record(1 << 37, None, Some([8; 32])));
        let plan = Plan { bond: Some((1 << 62, 1)), mine: None, mining_root: None };
        let p = payout(&st, h, s, &plan, &list).unwrap();
        assert_eq!(p.split.miner, s);
        assert_eq!(p.royalty, s >> bp::ROYALTY_SHIFT);
        assert_eq!(p.producer(), s - (s >> bp::ROYALTY_SHIFT));
        assert_eq!((p.issued(), p.unissued()), (s, 0));
        let outs = royalty_outputs(h, &p);
        assert_eq!(outs.len(), 1);
        assert_eq!((outs[0].address, outs[0].value), ([8; 32], s >> 6));
        assert_ne!(royalty_outputs(h + 1, &p)[0].salt, outs[0].salt);
        // Before the royalty starts: nothing owed.
        let p = payout(&st, bp::ROYALTY_FROM - 1, s, &Plan::default(), &list).unwrap();
        assert_eq!((p.royalty, p.payee), (0, None));
        assert_eq!(p, Payout::scheduled(s));
    }

    #[test]
    fn coinbase_holds_the_royalty_anywhere() {
        let payout = Payout {
            scheduled: 64,
            split: bp::Split { miner: 64, unminted: 0 },
            royalty: 1,
            payee: Some(([1; 32], [2; 32])),
        };
        let royalty = royalty_outputs(bp::ROYALTY_FROM, &payout);
        let out = |v: u64, s: u8| CoinbaseOutput { address: [3; 32], value: v, salt: [s; 32] };
        let mine = vec![out(32, 1), out(16, 2), out(8, 3), out(4, 4), out(2, 5), out(1, 6), out(4, 7)];
        let fees = 4;
        assert!(check_coinbase(&mine, &payout, &royalty, fees).is_err(), "royalty missing");
        let cb = with_royalty(mine.clone(), &royalty);
        assert_eq!(cb[0].salt, mine[0].salt, "the caller's first output stays first");
        assert_eq!(cb.last().unwrap().salt, mine.last().unwrap().salt, "and its last stays last");
        check_coinbase(&cb, &payout, &royalty, fees).unwrap();
        let mut moved = cb.clone();
        moved.rotate_left(1);
        check_coinbase(&moved, &payout, &royalty, fees).unwrap();
        assert!(check_coinbase(&cb, &payout, &royalty, fees + 1).is_err(), "total");
        // A royalty to the wrong address is a producer output, and short.
        let mut wrong = cb.clone();
        wrong[1].address = [9; 32];
        assert!(check_coinbase(&wrong, &payout, &royalty, fees).is_err());
        assert_eq!(with_royalty(Vec::new(), &royalty).len(), royalty.len());
    }

    /// Pinned for wallets that sign bond operations outside this crate: the
    /// web wallet's `bondedpow.js` carries the same values in its tests.
    #[test]
    fn operation_digest_vectors() {
        let opening = BondOpening { identifier: [0x11; 32], unlock_height: 600_000, owner_pk: [0x22; 32], value: 1 << 34, salt: [0x33; 32] };
        let id = opening.coin_id();
        assert_eq!(hex::encode(id), "f7976d654e8d8ffdc11052a6520f82da6aae3ae54268c69797b4be3289437fee");
        let hex32 = |x: [u8; 32]| hex::encode(x);
        assert_eq!(
            hex32(register_digest(&opening, &Some([0x44; 32]), 556_800, &Some([0x55; 32]))),
            "c7a134659a407bf8a92ebfedd8b6b644e0c1d167d82ed8dd83f8918b8155b6f6"
        );
        assert_eq!(
            hex32(register_digest(&opening, &None, 0, &None)),
            "5771c6eba1293873d5ed38e63425674233cbdf276ff896c92d6429f5c0e5ca6a"
        );
        assert_eq!(
            hex32(delegate_digest(&id, 3, &Some([0x66; 32]), 556_800)),
            "42b91efe644b717074011581d887ba7f23b0b231287d2a54e3741edb22ab9976"
        );
        assert_eq!(
            hex32(delegate_digest(&id, 4, &None, 0)),
            "c83c23365cada90343f21a610d54c0d5d1328e50ebb70dbee86912d06cc1160e"
        );
    }

    #[test]
    fn royalty_outputs_are_found_by_salt() {
        let h = bp::ROYALTY_FROM + 3;
        let id = [7; 32];
        let payout = Payout {
            scheduled: 64,
            split: bp::Split { miner: 64, unminted: 0 },
            royalty: 13,
            payee: Some((id, [2; 32])),
        };
        let royalty = royalty_outputs(h, &payout);
        assert_eq!(royalty.len(), 3, "13 = 8 + 4 + 1");
        let out = |v: u64, s: u8| CoinbaseOutput { address: [3; 32], value: v, salt: [s; 32] };
        let cb = with_royalty(vec![out(32, 1), out(16, 2), out(4, 3)], &royalty);
        assert_eq!(find_royalty(&cb, h, &id), vec![1, 2, 3]);
        let mut moved = cb.clone();
        moved.rotate_left(2);
        let at = find_royalty(&moved, h, &id);
        assert_eq!(at.iter().map(|&i| moved[i].value).sum::<u64>(), 13);
        assert!(find_royalty(&cb, h + 1, &id).is_empty(), "another height");
        assert!(find_royalty(&cb, h, &[8; 32]).is_empty(), "another coin");
        assert!(find_royalty(&[], h, &id).is_empty());
    }

    #[test]
    fn prepare_runs_plan_ops_payout_and_end() {
        let mut owner = keys(7);
        let o = opening(1 << 40, H + bp::WINDOW + bp::MARGIN + 10_000, &owner, 9);
        let id = o.coin_id();
        let coins = coins_with(&[id]);
        let w = CoinbaseWindow::default();
        let parent = BondState::default();
        let op = register(&mut owner, &o, Some([1; 32]), bp::eligible_until(o.unlock_height), None);
        let p = prepare(&parent, H, 1 << 29, &[&op], None, &coins, &w, &[], true).unwrap();
        assert!(p.bonds.records.contains_key(&id));
        assert_eq!(p.bonds.ring.len(), 1);
        assert_eq!(p.root, p.bonds.root());
        assert_eq!(p.producer_total(5), Some((1 << 29) + 5));
        match p.seal() {
            Transaction::Bond(BondTx::Seal { mine: None, root, sig }) => assert!(root == p.root && sig.is_empty()),
            other => panic!("{other:?}"),
        }
        // The new registration cannot mine the block that carries it.
        let auth = MineAuth { bond_id: id, delegate_seq: 0 };
        assert!(prepare(&parent, H, 1 << 29, &[&op], Some(&auth), &coins, &w, &[], true).is_err());
    }

    #[test]
    fn seal_signature_round_trip() {
        let mut key = keys(6);
        let auth = MineAuth { bond_id: [1; 32], delegate_seq: 0 };
        let plan = Plan { bond: Some((1, 1)), mine: Some(auth), mining_root: Some(key.master_pk) };
        let ext = Extension { nonce: 5, final_hash: [3; 32] };
        let mut txs = vec![Transaction::Bond(BondTx::Seal { mine: Some(auth), root: [0; 32], sig: vec![] })];
        let seal = |txs: &[Transaction]| match &txs[0] {
            Transaction::Bond(b) => b.clone(),
            _ => unreachable!(),
        };
        assert!(verify_seal(&plan, &seal(&txs), H, &[2; 32], &[4; 32], &ext).is_err(), "unsigned");
        assert!(sign_seal(&mut txs, &mut key, H, &[2; 32], &[4; 32], &ext).unwrap());
        assert!(!sign_seal(&mut txs, &mut key, H, &[2; 32], &[4; 32], &ext).unwrap(), "already signed");
        assert_eq!(key.next_leaf, 1);
        let signed = seal(&txs);
        verify_seal(&plan, &signed, H, &[2; 32], &[4; 32], &ext).unwrap();
        assert!(verify_seal(&plan, &signed, H + 1, &[2; 32], &[4; 32], &ext).is_err(), "height");
        assert!(verify_seal(&plan, &signed, H, &[9; 32], &[4; 32], &ext).is_err(), "parent");
        assert!(verify_seal(&plan, &signed, H, &[2; 32], &[9; 32], &ext).is_err(), "work");
        let other = Extension { nonce: 6, ..ext.clone() };
        assert!(verify_seal(&plan, &signed, H, &[2; 32], &[4; 32], &other).is_err(), "nonce");
        assert_eq!(signature_leaves(&signed, Some(key.master_pk)), vec![(key.master_pk, 0)]);
        let bare = BondTx::Seal { mine: None, root: [0; 32], sig: vec![] };
        verify_seal(&Plan::default(), &bare, H, &[2; 32], &[4; 32], &ext).unwrap();
    }

    #[test]
    fn template_picks_the_least_used_usable_bond() {
        let mut st = BondState::default();
        st.records.insert([1; 32], BondRecord { delegate_seq: 2, ..record(1 << 40, Some([9; 32]), None) });
        st.records.insert([2; 32], BondRecord { delegate_seq: 2, ..record(1 << 40, Some([9; 32]), None) });
        st.records.insert([3; 32], record(1 << 41, Some([8; 32]), None));
        st.records.insert([4; 32], BondRecord { eligible_from: u64::MAX, ..record(1 << 50, Some([9; 32]), None) });
        st.end_block(H, Some([1; 32]), 0);
        assert_eq!(choose_mine(&st, H + 1, &[9; 32]), Some(MineAuth { bond_id: [2; 32], delegate_seq: 2 }));
        assert_eq!(choose_mine(&st, H + 1, &[8; 32]), Some(MineAuth { bond_id: [3; 32], delegate_seq: 0 }));
        assert_eq!(choose_mine(&st, H + 1, &[7; 32]), None);
        assert_eq!(choose_mine(&st, bp::REGISTER_HEIGHT - 1, &[9; 32]), None);
    }
}
