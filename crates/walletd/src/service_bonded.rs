//! Midstate's bonded proof of work in the wallet (`midstate::core::bonds`):
//! registering this wallet's bonds with the chain, delegating them to a
//! mining key, this app's node's own mining key ([`crate::mining_key`]), and
//! the legacy royalty.
//!
//! This is apart from midwimble's registration (`register_bond`,
//! `mwb_mining`): the two chains count the same bond coin separately. The
//! operations are the CLI's (`wallet bond-register`, `wallet bond-delegate`),
//! signed by the same code (`midstate::wallet::bonds`), and queued with the
//! embedded node, which relays them.
//!
//! A child of `service`, sharing the actor's state, as `service_burns` is.

use super::Service;
use crate::api::{BondMidstateView, BondedPowView, DelegateTarget, WalletEvent};
use crate::bond::{self, BondRecord, OwnerKind};
use anyhow::{anyhow, bail, Context, Result};
use midstate::core::bonded_pow as bp;
use midstate::core::bonds::{BondOpening, BondRecord as ChainRecord, BondTx};
use midstate::core::mss::MssKeypair;
use midstate::core::types::{block_reward, encode_address_with_checksum};
use midstate::core::Transaction;
use midstate::wallet::bonds as wb;
use std::collections::HashMap;

/// The mining key being made, or why making or loading one failed.
#[derive(Clone, Debug, Default)]
pub(super) enum KeyJob {
    #[default]
    Idle,
    Making,
    Failed(String),
}

/// What [`midstate_view`] reads about one bond, gathered from the node.
#[derive(Clone, Debug, Default)]
pub(super) struct Seen<'a> {
    /// The next block's height.
    pub next: u64,
    /// The bond coin is unspent.
    pub live: bool,
    pub record: Option<&'a ChainRecord>,
    /// Blocks it authorized in the last window.
    pub used: u64,
    /// The quota price at `next`.
    pub price: u64,
    /// A registration for it waits in the node's bond pool.
    pub queued: bool,
    /// A delegation of it waits there.
    pub queued_delegation: bool,
    pub node_root: Option<[u8; 32]>,
    /// On the legacy list.
    pub listed: bool,
    /// Signatures its owner key has left.
    pub owner_left: u64,
    /// Coins this wallet holds at its royalty address, and their value.
    pub royalty: (u64, u64),
}

fn short(root: &[u8; 32]) -> String {
    format!("{}…", &hex::encode(root)[..12])
}

/// Where one of this wallet's bonds stands under Midstate's bonded proof of
/// work, and what can be done with it.
pub(super) fn midstate_view(b: &BondRecord, s: &Seen) -> BondMidstateView {
    let rented = b.owner == OwnerKind::Rented;
    let mut v = BondMidstateView { legacy: s.listed, owner_left: s.owner_left, ..Default::default() };
    if s.next < bp::REGISTER_HEIGHT {
        return v;
    }
    let keep_one = " Its owner key's last signature is kept for the unbond, so it cannot be delegated again.";
    if let Some(r) = s.record {
        v.mining_root = r.mining_root.map(hex::encode).unwrap_or_default();
        v.mines_here = r.mining_root.is_some() && r.mining_root == s.node_root;
        v.delegate_until = r.delegate_until;
        v.delegate_seq = r.delegate_seq;
        v.eligible_from = r.eligible_from;
        v.eligible_until = r.eligible_until;
        v.can_mine = r.can_mine(s.next);
        v.window_blocks = s.used;
        v.capacity = r.value / s.price.max(1);
        v.payout = r.payout.map(|p| encode_address_with_checksum(&p)).unwrap_or_default();
        (v.royalty_coins, v.royalty_value) = s.royalty;
        if s.next >= r.eligible_until {
            v.status = "ended".into();
            v.note = format!(
                "Its Midstate mining ended at block {}, {} blocks before it unlocks.",
                r.eligible_until,
                bp::MARGIN
            );
            return v;
        }
        v.status = "registered".into();
        v.can_delegate = !rented && s.owner_left > 1;
        let who = match r.mining_root {
            Some(_) if v.mines_here => "this computer's mining key".to_string(),
            Some(root) => format!("mining key {}", short(&root)),
            None => String::new(),
        };
        v.note = match r.mining_root {
            None => "Registered with no miner: it does not mine until it is delegated.".into(),
            Some(_) if s.next >= r.delegate_until => {
                format!("Its delegation to {who} ended at block {}: delegate it again to mine.", r.delegate_until)
            }
            Some(_) if s.next < r.eligible_from => format!(
                "Registered: it mines with {who} from block {} (in about {}).",
                r.eligible_from,
                bond::blocks_human(r.eligible_from - s.next)
            ),
            Some(_) => format!(
                "Mines with {who}: {} of the {} blocks a window its value covers at full subsidy.",
                s.used, v.capacity
            ),
        };
        if s.queued_delegation {
            v.note.push_str(" A new delegation waits for the next block.");
        }
        if s.listed && r.payout.is_none() {
            v.note.push_str(" It is on the legacy list but has no royalty address, so its royalties are never issued.");
        }
        if !rented && s.owner_left <= 1 {
            v.note.push_str(keep_one);
        }
        return v;
    }
    if s.queued {
        v.status = "queued".into();
        v.note = "Its registration with Midstate waits for the next block.".into();
        return v;
    }
    // Nothing to register: the coin is gone, or it is someone else's.
    if !s.live || rented {
        return v;
    }
    v.status = "unregistered".into();
    let floor = bp::min_bond_value(s.next);
    if !b.value.is_power_of_two() || b.value < floor {
        v.note = format!("Too small to register for Midstate mining: a bond needs {} now.", bond::gmds(floor));
        return v;
    }
    if !bp::registration_ok(s.next, b.value, b.bonded_until) {
        v.note = "Too close to its unlock to register for Midstate mining.".into();
        return v;
    }
    if s.owner_left < 2 {
        v.note = "Its owner key has too few signatures left to register: the last is kept for the unbond.".into();
        return v;
    }
    v.can_register = true;
    v.note = if s.listed {
        "On the legacy list: register it with Midstate to be paid its royalty, and to mine.".into()
    } else {
        format!(
            "Not registered with Midstate. Registered, it lets a mining key keep the full subsidy of the blocks it \
             authorizes once the taper starts at block {}.",
            bp::TAPER_HEIGHT
        )
    };
    v
}

fn listed(id: &[u8; 32]) -> bool {
    bp::LEGACY_BONDS.binary_search_by(|b| b.coin_id.cmp(id)).is_ok()
}

fn parse_id(id: &str) -> Result<[u8; 32]> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(id.trim(), &mut out).map_err(|_| anyhow!("a bond id is 64 hex characters"))?;
    Ok(out)
}

impl Service {
    /// The node's bond operations waiting for a block.
    async fn queued_ops(&self) -> Vec<BondTx> {
        self.node.bond_ops().await
    }

    /// What may hold signatures the chain does not have yet: the mempool's
    /// transactions and the queued bond operations.
    async fn pending_txs(&self, queued: &[BondTx]) -> Vec<Transaction> {
        let (_, mut txs) = self.node.get_mempool_info().await;
        txs.extend(queued.iter().cloned().map(Transaction::Bond));
        txs
    }

    /// The first leaf of `pk` nothing has used: not the chain, and none of
    /// `pending`.
    fn network_next_leaf(&self, pk: &[u8; 32], pending: &[Transaction]) -> u64 {
        let chain = self.node.storage.query_mss_leaf_index(pk).unwrap_or(0);
        chain.max(midstate::node::scan_txs_for_mss_index(pending, pk))
    }

    /// The height of a bond's owner key and the first of its leaves this
    /// wallet has not used, if this wallet can sign with it.
    fn owner_key_use(&self, b: &BondRecord) -> Option<(u32, u64)> {
        match b.owner {
            OwnerKind::Derived => Some((bond::OWNER_HEIGHT, b.owner_next_leaf)),
            OwnerKind::WalletTree => self
                .wallet
                .as_ref()?
                .data
                .mss_keys
                .iter()
                .find(|k| k.master_pk == b.owner_pk)
                .map(|k| (k.height, k.next_leaf.max(b.owner_next_leaf))),
            OwnerKind::Rented => None,
        }
    }

    /// Each of this wallet's bonds under bonded proof of work, by coin id.
    pub(super) async fn midstate_views(&self) -> HashMap<[u8; 32], BondMidstateView> {
        let state = self.node.get_state().await;
        let next = state.height;
        let queued = self.queued_ops().await;
        let pending = self.pending_txs(&queued).await;
        let node_root = self.node.mining_root().await;
        let price = bp::quota_price(next);
        let coins: Vec<([u8; 32], u64)> = self
            .wallet
            .as_ref()
            .map(|w| w.data.coins.iter().map(|c| (c.address, c.value)).collect())
            .unwrap_or_default();
        let mut out = HashMap::new();
        for b in &self.bonds.bonds {
            let id = b.coin_id();
            let record = state.bonds.records.get(&id);
            let owner_left = match self.owner_key_use(b) {
                Some((h, local)) => (1u64 << h).saturating_sub(self.network_next_leaf(&b.owner_pk, &pending).max(local)),
                None => 0,
            };
            let royalty = record.and_then(|r| r.payout).map_or((0, 0), |p| {
                coins.iter().filter(|(a, _)| *a == p).fold((0, 0), |(n, v), (_, x)| (n + 1, v + x))
            });
            let seen = Seen {
                next,
                live: state.coins.contains(&id),
                record,
                used: state.bonds.count(&id),
                price,
                queued: queued.iter().any(|op| matches!(op, BondTx::Register { opening, .. } if opening.coin_id() == id)),
                queued_delegation: queued.iter().any(|op| matches!(op, BondTx::Delegate { bond_id, .. } if *bond_id == id)),
                node_root,
                listed: listed(&id),
                owner_left,
                royalty,
            };
            out.insert(id, midstate_view(b, &seen));
        }
        out
    }

    /// Bonded proof of work on the node, and its mining key.
    pub(super) async fn bonded_pow_view(&self) -> Result<BondedPowView> {
        let state = self.node.get_state().await;
        let h = state.height;
        let scheduled = block_reward(h);
        let root = self.node.mining_root().await;
        let info = crate::mining_key::info(&self.data_dir);
        let job = self.key_job.lock().map(|j| j.clone()).unwrap_or_default();
        let (key_status, key_note) = match (&job, &info, root) {
            (KeyJob::Making, ..) => ("making", String::new()),
            (_, Some(i), Some(r)) if i.root == Some(r) => ("ready", String::new()),
            (_, Some(i), _) if i.remaining() == 0 => ("spent", String::new()),
            (KeyJob::Failed(e), ..) => ("failed", e.clone()),
            (_, Some(_), _) => ("failed", "the node has not loaded the key: restart the app".to_string()),
            (_, None, _) => ("none", String::new()),
        };
        let ids: Vec<[u8; 32]> = self.bonds.bonds.iter().map(|b| b.coin_id()).collect();
        let mine: Vec<&ChainRecord> = ids.iter().filter_map(|id| state.bonds.records.get(id)).collect();
        Ok(BondedPowView {
            height: h,
            register_height: bp::REGISTER_HEIGHT,
            taper_height: bp::TAPER_HEIGHT,
            full_height: bp::FULL_HEIGHT,
            window: bp::WINDOW,
            margin: bp::MARGIN,
            quota_price: bp::quota_price(h),
            min_bond_value: bp::min_bond_value(h),
            scheduled_reward: scheduled,
            unbonded_reward: bp::split(h, scheduled, None).map(|s| s.miner).unwrap_or(0),
            key_status: key_status.into(),
            key_note,
            key_root: info.as_ref().and_then(|i| i.root).map(hex::encode).unwrap_or_default(),
            key_left: info.as_ref().map_or(0, |i| i.remaining()),
            key_total: info.as_ref().map_or(0, |i| 1u64 << i.height),
            registered: mine.len() as u64,
            delegated_here: mine.iter().filter(|r| r.mining_root.is_some() && r.mining_root == root).count() as u64,
        })
    }

    /// Start making a mining key for the node, in the background, and load
    /// it into the node once it is made.
    pub(super) fn create_mining_key(&mut self) -> Result<()> {
        {
            let mut job = self.key_job.lock().map_err(|_| anyhow!("mining key state is poisoned"))?;
            if matches!(*job, KeyJob::Making) {
                bail!("a mining key is being made already");
            }
            *job = KeyJob::Making;
        }
        let (dir, node, job, events) = (self.data_dir.clone(), self.node.clone(), self.key_job.clone(), self.events.clone());
        tokio::spawn(async move {
            let made = tokio::task::spawn_blocking(move || crate::mining_key::create(&dir, crate::mining_key::HEIGHT))
                .await
                .map_err(|e| anyhow!("the key task stopped: {e}"))
                .and_then(|r| r);
            let outcome = match made {
                Ok((path, _)) => node.load_bond_key(path).await.map(|_| ()),
                Err(e) => Err(e),
            };
            if let Ok(mut j) = job.lock() {
                *j = match outcome {
                    Ok(()) => KeyJob::Idle,
                    Err(e) => KeyJob::Failed(format!("{e:#}")),
                };
            }
            let _ = events.send(WalletEvent::WalletChanged);
        });
        Ok(())
    }

    async fn target_root(&self, target: &DelegateTarget) -> Result<Option<[u8; 32]>> {
        match target {
            DelegateTarget::Nobody => Ok(None),
            DelegateTarget::ThisNode => match self.node.mining_root().await {
                Some(r) => Ok(Some(r)),
                None => bail!("this computer's node has no mining key yet: make one first"),
            },
            DelegateTarget::Root(text) => {
                let t = text.trim().to_lowercase();
                if t.len() == 72 {
                    bail!("that looks like an address: a mining key's root is 64 hex characters");
                }
                let mut root = [0u8; 32];
                hex::decode_to_slice(&t, &mut root).map_err(|_| anyhow!("a mining key's root is 64 hex characters"))?;
                Ok(Some(root))
            }
        }
    }

    /// Sign a bond operation as the bond's owner with the first leaf nothing
    /// has used, keeping the last leaf for the unbond. The leaf is saved as
    /// used (in the bond book, and for a wallet tree in the wallet) before
    /// the signature exists.
    async fn sign_as_owner(
        &mut self,
        id: &[u8; 32],
        make: impl FnOnce(&mut MssKeypair, u64) -> Result<BondTx>,
    ) -> Result<BondTx> {
        let rec = self.bonds.find(id).cloned().ok_or_else(|| anyhow!("no such bond in this wallet"))?;
        let mut key = match rec.owner {
            OwnerKind::Rented => bail!("this bond is rented: its owner registers and delegates it"),
            OwnerKind::Derived => {
                let master = self
                    .wallet
                    .as_ref()
                    .and_then(|w| w.data.master_seed)
                    .ok_or_else(|| anyhow!("this wallet has no recovery phrase"))?;
                let (mk, until) = (rec.mining_key, rec.bonded_until);
                tokio::task::spawn_blocking(move || bond::derive_owner(&master, &mk, until))
                    .await
                    .context("owner key task panicked")??
            }
            OwnerKind::WalletTree => {
                self.verify_mss_indices().await?;
                let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
                w.data
                    .mss_keys
                    .iter()
                    .find(|k| k.master_pk == rec.owner_pk)
                    .cloned()
                    .ok_or_else(|| anyhow!("the bond's owner key is no longer in this wallet"))?
            }
        };
        if key.master_pk != rec.owner_pk {
            bail!("this wallet's recovery phrase does not hold the bond's owner key");
        }
        let queued = self.queued_ops().await;
        let pending = self.pending_txs(&queued).await;
        let leaf = self.network_next_leaf(&rec.owner_pk, &pending).max(rec.owner_next_leaf).max(key.next_leaf);
        let total = 1u64 << key.height;
        if leaf + 1 >= total {
            bail!(
                "the bond's owner key has {} signature(s) left, kept for the unbond",
                total.saturating_sub(leaf)
            );
        }
        if let Some(r) = self.bonds.find_mut(id) {
            r.owner_next_leaf = r.owner_next_leaf.max(leaf + 1);
        }
        self.bonds
            .save(&self.wallet_path)
            .context("could not record the owner key's use, so nothing was signed")?;
        if rec.owner == OwnerKind::WalletTree {
            let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
            if let Some(k) = w.data.mss_keys.iter_mut().find(|k| k.master_pk == rec.owner_pk) {
                k.set_next_leaf(k.next_leaf.max(leaf + 1));
            }
            w.save().context("could not record the owner key's use, so nothing was signed")?;
        }
        make(&mut key, leaf)
    }

    /// Register bond `id` with Midstate, delegated to `target` until it can
    /// no longer mine. A bond on the legacy list gets a new reusable address
    /// of this wallet's for its royalties. Returns what happened, in words.
    pub(super) async fn midstate_register(&mut self, id: &str, target: DelegateTarget) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        let id = parse_id(id)?;
        let rec = self.bonds.find(&id).cloned().ok_or_else(|| anyhow!("no such bond in this wallet"))?;
        let state = self.node.get_state().await;
        let h = state.height;
        if h < bp::REGISTER_HEIGHT {
            bail!("bonds register with Midstate from block {} (the next block is {h})", bp::REGISTER_HEIGHT);
        }
        if !state.coins.contains(&id) {
            bail!("the bond's coin is not on chain: it is still being locked, or it has been spent");
        }
        let queued = self.queued_ops().await;
        if state.bonds.records.contains_key(&id)
            || queued.iter().any(|op| matches!(op, BondTx::Register { opening, .. } if opening.coin_id() == id))
        {
            bail!("this bond is registered with Midstate already, or its registration is waiting for a block");
        }
        if !bp::registration_ok(h, rec.value, rec.bonded_until) {
            bail!(
                "this bond cannot register now: it needs a power-of-two value of at least {} and a lock past block {}",
                bond::gmds(bp::min_bond_value(h)),
                h + bp::WINDOW + bp::MARGIN
            );
        }
        let root = self.target_root(&target).await?;
        let eligible_until = bp::eligible_until(rec.bonded_until);
        let delegate_until = if root.is_some() { eligible_until } else { 0 };
        let opening = BondOpening {
            identifier: rec.mining_key,
            unlock_height: rec.bonded_until,
            owner_pk: rec.owner_pk,
            value: rec.value,
            salt: rec.salt,
        };
        debug_assert_eq!(opening.coin_id(), id);
        let payout = if listed(&id) {
            let a = self.new_address(true, None)?;
            Some(midstate::core::types::parse_address_flexible(&a.address).map_err(|e| anyhow!(e))?)
        } else {
            None
        };
        let op = self
            .sign_as_owner(&id, |key, leaf| wb::register(&opening, key, leaf, root, delegate_until, payout))
            .await?;
        self.node.submit_bond_op(op).await.context("the node refused the registration")?;
        let _ = self.events.send(WalletEvent::WalletChanged);
        let mut text = match (&target, root) {
            (DelegateTarget::ThisNode, _) => "Registration sent: this computer mines with the bond".to_string(),
            (_, Some(r)) => format!("Registration sent: mining key {} mines with the bond", short(&r)),
            (_, None) => "Registration sent, with no miner".to_string(),
        };
        if root.is_some() {
            text.push_str(&format!(" from {} blocks after it lands", bp::WINDOW));
        }
        text.push('.');
        if let Some(p) = payout {
            text.push_str(&format!(" Its royalties go to {}.", encode_address_with_checksum(&p)));
        }
        Ok(text)
    }

    /// Delegate registered bond `id` to `target`, from the block after the
    /// delegation lands, until the bond can no longer mine.
    pub(super) async fn midstate_delegate(&mut self, id: &str, target: DelegateTarget) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        let id = parse_id(id)?;
        let state = self.node.get_state().await;
        let record = state
            .bonds
            .records
            .get(&id)
            .cloned()
            .ok_or_else(|| anyhow!("this bond is not registered with Midstate yet"))?;
        if state.height >= record.eligible_until {
            bail!("this bond can no longer mine: its eligibility ended at block {}", record.eligible_until);
        }
        let root = self.target_root(&target).await?;
        if root == record.mining_root && root.is_some() && state.height < record.delegate_until {
            bail!("the bond is delegated to that key already");
        }
        let delegate_until = if root.is_some() { record.eligible_until } else { 0 };
        let queued_seq = self
            .queued_ops()
            .await
            .iter()
            .filter_map(|op| match op {
                BondTx::Delegate { bond_id, seq, .. } if *bond_id == id => Some(*seq),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let seq = record.delegate_seq.max(queued_seq) + 1;
        let op = self.sign_as_owner(&id, |key, leaf| wb::delegate(&id, seq, key, leaf, root, delegate_until)).await?;
        self.node.submit_bond_op(op).await.context("the node refused the delegation")?;
        let _ = self.events.send(WalletEvent::WalletChanged);
        Ok(match (&target, root) {
            (DelegateTarget::ThisNode, _) => "Delegation sent: this computer mines with the bond from the block after it lands.".into(),
            (_, Some(r)) => format!("Delegation sent: mining key {} mines with the bond from the block after it lands.", short(&r)),
            (_, None) => "Delegation sent: the bond stops mining from the block after it lands.".into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bond(value: u64, until: u64, owner: OwnerKind) -> BondRecord {
        BondRecord {
            mining_key: [1; 32],
            bonded_until: until,
            owner_pk: [2; 32],
            owner,
            value,
            salt: [3; 32],
            label: String::new(),
            created_at: 0,
            fund_commitment: None,
            unbond_commitment: None,
            unbond_sig: None,
            owner_next_leaf: 0,
            seen_live: true,
            bond_file: None,
            pool: None,
            reg: Default::default(),
        }
    }

    fn record(root: Option<[u8; 32]>, from: u64, until: u64) -> ChainRecord {
        ChainRecord {
            value: 1 << 40,
            owner: [2; 32],
            eligible_from: from,
            eligible_until: until,
            mining_root: root,
            delegate_until: if root.is_some() { until } else { 0 },
            delegate_seq: 0,
            payout: None,
        }
    }

    const LOCK: u64 = bp::REGISTER_HEIGHT + 100 * bp::WINDOW + bp::MARGIN;

    #[test]
    fn nothing_to_do_before_registration_opens_or_without_the_coin() {
        let b = bond(1 << 40, LOCK, OwnerKind::Derived);
        let before = Seen { next: bp::REGISTER_HEIGHT - 1, live: true, owner_left: 16, ..Default::default() };
        assert_eq!(midstate_view(&b, &before).status, "");
        let gone = Seen { next: bp::REGISTER_HEIGHT, live: false, owner_left: 16, price: 1, ..Default::default() };
        assert_eq!(midstate_view(&b, &gone).status, "");
        let rented = bond(1 << 40, LOCK, OwnerKind::Rented);
        let live = Seen { next: bp::REGISTER_HEIGHT, live: true, owner_left: 0, price: 1, ..Default::default() };
        assert_eq!(midstate_view(&rented, &live).status, "", "its owner registers it");
    }

    #[test]
    fn a_live_bond_can_register_when_it_meets_the_floor_and_the_lock() {
        let next = bp::REGISTER_HEIGHT;
        let floor = bp::min_bond_value(next);
        let s = Seen { next, live: true, owner_left: 16, price: bp::quota_price(next), ..Default::default() };
        let ok = bond(floor.next_power_of_two(), LOCK, OwnerKind::Derived);
        let v = midstate_view(&ok, &s);
        assert_eq!((v.status.as_str(), v.can_register), ("unregistered", true));
        let small = bond((floor.next_power_of_two() / 2).max(1), LOCK, OwnerKind::Derived);
        if small.value < floor {
            let v = midstate_view(&small, &s);
            assert!(!v.can_register && v.note.starts_with("Too small"), "{}", v.note);
        }
        let short_lock = bond(floor.next_power_of_two(), next + bp::WINDOW, OwnerKind::Derived);
        let v = midstate_view(&short_lock, &s);
        assert!(!v.can_register && v.note.starts_with("Too close"), "{}", v.note);
        let spent_key = Seen { owner_left: 1, ..s.clone() };
        assert!(!midstate_view(&ok, &spent_key).can_register, "the last leaf is the unbond's");
        let listed = Seen { listed: true, ..s.clone() };
        assert!(midstate_view(&ok, &listed).note.contains("royalty"));
        let queued = Seen { queued: true, ..s };
        assert_eq!(midstate_view(&ok, &queued).status, "queued");
    }

    #[test]
    fn a_registered_bond_says_who_mines_with_it_and_until_when() {
        let next = bp::REGISTER_HEIGHT + 10;
        let b = bond(1 << 40, LOCK, OwnerKind::Derived);
        let here = [9; 32];
        let until = bp::eligible_until(LOCK);
        let r = record(Some(here), next + 5, until);
        let s = Seen { next, live: true, record: Some(&r), price: 1 << 30, node_root: Some(here), owner_left: 15, ..Default::default() };
        let v = midstate_view(&b, &s);
        assert_eq!((v.status.as_str(), v.mines_here, v.can_delegate, v.can_mine), ("registered", true, true, false));
        assert!(v.note.contains("from block"), "{}", v.note);
        assert_eq!(v.capacity, 1 << 10);
        let mining = Seen { next: next + 5, ..s.clone() };
        let v = midstate_view(&b, &mining);
        assert!(v.can_mine && v.note.starts_with("Mines with this computer"), "{}", v.note);
        let moving = Seen { queued_delegation: true, ..mining.clone() };
        assert!(midstate_view(&b, &moving).note.contains("delegation waits"));
        let elsewhere = Seen { node_root: None, ..mining.clone() };
        assert!(midstate_view(&b, &elsewhere).note.contains("mining key 0909"));
        let nobody = record(None, next, until);
        let v = midstate_view(&b, &Seen { record: Some(&nobody), ..mining.clone() });
        assert!(!v.can_mine && v.note.contains("no miner"), "{}", v.note);
        let last = Seen { owner_left: 1, ..mining.clone() };
        assert!(!midstate_view(&b, &last).can_delegate);
        let ended = Seen { next: until, ..mining };
        let v = midstate_view(&b, &ended);
        assert_eq!((v.status.as_str(), v.can_delegate), ("ended", false));
    }
}
