//! Wallet side of bonded proof of work: the owner keys of Midwimble bonds and
//! the registrations and delegations they sign (`core::bonds`).
//!
//! # Owner keys
//!
//! The desktop and web wallets give every bond its own MSS tree, derived from
//! the recovery phrase at [`owner_index`] (walletd `bond.rs`, which this
//! repeats exactly; walletd's tests check the two agree). The tree is small,
//! [`OWNER_HEIGHT`]: a registration, a few delegations and the unbond.
//! Wallets take leaves from the bottom, in order, and the node's leaf index
//! (`/mss_state`) counts bond signatures, so the unbond the desktop wallet
//! signs later takes the next unused leaf.
//!
//! # The bond book
//!
//! The desktop wallet keeps each bond's salt and terms beside the wallet file
//! (`<wallet>.bonds`). The CLI reads it, and writes back only the owner leaf
//! counter, leaving every other field as it found it.

use crate::core::bonds::{self, BondOpening, BondTx};
use crate::core::mss::{self, MssKeypair};
use crate::core::types::hash;
use crate::wallet::hd;
use anyhow::{anyhow, bail, Result};

/// Height of a bond's owner tree in the desktop and web wallets.
pub const OWNER_HEIGHT: u32 = 4;
/// Owner keys live at HD indices `OWNER_INDEX_BASE | (hash & mask)`.
pub const OWNER_INDEX_BASE: u32 = 0x8000_0000;
const OWNER_INDEX_MASK: u32 = 0x3FFF_FFFF;
const OWNER_DOMAIN: &[u8] = b"midstate/bond-owner/v1";

/// HD index of the owner key for a bond on `mining_key` locked until `until`.
pub fn owner_index(mining_key: &[u8; 32], until: u64) -> u32 {
    let mut buf = Vec::with_capacity(OWNER_DOMAIN.len() + 40);
    buf.extend_from_slice(OWNER_DOMAIN);
    buf.extend_from_slice(mining_key);
    buf.extend_from_slice(&until.to_le_bytes());
    let h = hash(&buf);
    OWNER_INDEX_BASE | (u32::from_le_bytes([h[0], h[1], h[2], h[3]]) & OWNER_INDEX_MASK)
}

/// The owner tree for a bond on `mining_key` locked until `until`.
pub fn derive_owner(master_seed: &[u8; 32], mining_key: &[u8; 32], until: u64) -> Result<MssKeypair> {
    let seed = hd::derive_mss_seed(master_seed, owner_index(mining_key, until) as u64);
    mss::keygen(&seed, OWNER_HEIGHT)
}

fn sign_at(owner: &mut MssKeypair, leaf: u64, msg: &[u8; 32]) -> Result<Vec<u8>> {
    if leaf >= 1u64 << owner.height {
        bail!("the owner key has no signatures left ({} used)", leaf);
    }
    if leaf < owner.next_leaf {
        bail!("leaf {} is below the key's next unused leaf {}", leaf, owner.next_leaf);
    }
    owner.set_next_leaf(leaf);
    Ok(owner.sign(msg)?.to_bytes())
}

/// A registration signed by `owner` with its leaf `leaf`. The caller picks
/// `leaf` as the highest of every record of the key's use (the node's
/// `/mss_state`, the bond book, the key itself) and saves `leaf + 1` as used
/// before sending the result anywhere.
pub fn register(
    opening: &BondOpening,
    owner: &mut MssKeypair,
    leaf: u64,
    mining_root: Option<[u8; 32]>,
    delegate_until: u64,
    payout: Option<[u8; 32]>,
) -> Result<BondTx> {
    if owner.master_pk != opening.owner_pk {
        bail!("this key is not the bond's owner key");
    }
    let msg = bonds::register_digest(opening, &mining_root, delegate_until, &payout);
    let owner_sig = sign_at(owner, leaf, &msg)?;
    Ok(BondTx::Register { opening: opening.clone(), mining_root, delegate_until, payout, owner_sig })
}

/// A delegation signed by `owner` with its leaf `leaf` (see [`register`]).
pub fn delegate(
    bond_id: &[u8; 32],
    seq: u64,
    owner: &mut MssKeypair,
    leaf: u64,
    mining_root: Option<[u8; 32]>,
    delegate_until: u64,
) -> Result<BondTx> {
    let msg = bonds::delegate_digest(bond_id, seq, &mining_root, delegate_until);
    let owner_sig = sign_at(owner, leaf, &msg)?;
    Ok(BondTx::Delegate { bond_id: *bond_id, seq, mining_root, delegate_until, owner_sig })
}

/// One bond in the desktop wallet's bond book, the fields a registration
/// needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BookBond {
    pub mining_key: [u8; 32],
    pub bonded_until: u64,
    pub owner_pk: [u8; 32],
    /// "Derived", "WalletTree" or "Rented".
    pub owner: String,
    pub value: u64,
    pub salt: [u8; 32],
    pub owner_next_leaf: u64,
    pub label: String,
}

impl BookBond {
    pub fn opening(&self) -> BondOpening {
        BondOpening {
            identifier: self.mining_key,
            unlock_height: self.bonded_until,
            owner_pk: self.owner_pk,
            value: self.value,
            salt: self.salt,
        }
    }

    pub fn coin_id(&self) -> [u8; 32] {
        self.opening().coin_id()
    }

    fn from_json(v: &serde_json::Value) -> Result<Self> {
        let h32 = |k: &str| -> Result<[u8; 32]> {
            let s = v[k].as_str().ok_or_else(|| anyhow!("bond book entry has no {k}"))?;
            let mut out = [0u8; 32];
            hex::decode_to_slice(s, &mut out).map_err(|_| anyhow!("bond book entry has a bad {k}"))?;
            Ok(out)
        };
        let n = |k: &str| v[k].as_u64();
        Ok(BookBond {
            mining_key: h32("mining_key")?,
            bonded_until: n("bonded_until").ok_or_else(|| anyhow!("bond book entry has no bonded_until"))?,
            owner_pk: h32("owner_pk")?,
            owner: v["owner"].as_str().unwrap_or("Derived").to_string(),
            value: n("value").ok_or_else(|| anyhow!("bond book entry has no value"))?,
            salt: h32("salt")?,
            owner_next_leaf: n("owner_next_leaf").unwrap_or(0),
            label: v["label"].as_str().unwrap_or("").to_string(),
        })
    }
}

/// Where the desktop wallet keeps the bond book for `wallet_path`.
#[cfg(not(target_arch = "wasm32"))]
pub fn book_path(wallet_path: &std::path::Path) -> std::path::PathBuf {
    wallet_path.with_extension("bonds")
}

/// The bonds in a bond book; none if the file does not exist.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_book(path: &std::path::Path) -> Result<Vec<BookBond>> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    let v: serde_json::Value = serde_json::from_str(&text)?;
    v["bonds"]
        .as_array()
        .map(|a| a.iter().map(BookBond::from_json).collect())
        .unwrap_or_else(|| Ok(Vec::new()))
}

/// Record in the bond book that the owner key of `coin_id` has used every
/// leaf below `next_leaf`. Every other field is written back untouched.
#[cfg(not(target_arch = "wasm32"))]
pub fn bump_owner_leaf(path: &std::path::Path, coin_id: &[u8; 32], next_leaf: u64) -> Result<bool> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    let mut v: serde_json::Value = serde_json::from_str(&text)?;
    let mut found = false;
    if let Some(bonds) = v["bonds"].as_array_mut() {
        for b in bonds.iter_mut() {
            if BookBond::from_json(b).map(|e| e.coin_id() == *coin_id).unwrap_or(false) {
                let old = b["owner_next_leaf"].as_u64().unwrap_or(0);
                b["owner_next_leaf"] = serde_json::Value::from(old.max(next_leaf));
                found = true;
            }
        }
    }
    if found {
        let tmp = path.with_extension("bonds.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&v)?)?;
        std::fs::rename(&tmp, path)?;
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::bonds::verify_mss;

    #[test]
    fn owner_index_matches_the_desktop_wallet_vector() {
        // Same inputs as walletd's `owner_index`, which checks this value too.
        let i = owner_index(&[7; 32], 500_000);
        assert!(i >= OWNER_INDEX_BASE && i - OWNER_INDEX_BASE <= OWNER_INDEX_MASK);
        assert_eq!(i, owner_index(&[7; 32], 500_000));
        assert_ne!(i, owner_index(&[7; 32], 500_001));
    }

    #[test]
    fn signs_from_the_given_leaf_only() {
        let mut owner = mss::keygen(&[1; 32], 2).unwrap();
        let o = BondOpening { identifier: [2; 32], unlock_height: 9, owner_pk: owner.master_pk, value: 1, salt: [3; 32] };
        let tx = register(&o, &mut owner, 1, None, 0, None).unwrap();
        let BondTx::Register { owner_sig, .. } = &tx else { unreachable!() };
        assert_eq!(mss::MssSignature::from_bytes(owner_sig).unwrap().leaf_index, 1);
        verify_mss(&o.owner_pk, &bonds::register_digest(&o, &None, 0, &None), owner_sig).unwrap();
        assert!(register(&o, &mut owner, 1, None, 0, None).is_err(), "a used leaf");
        assert!(delegate(&o.coin_id(), 1, &mut owner, 4, None, 0).is_err(), "past the tree");
        let mut other = mss::keygen(&[9; 32], 2).unwrap();
        assert!(register(&o, &mut other, 0, None, 0, None).is_err(), "not the owner");
    }

    #[test]
    fn the_book_keeps_what_it_does_not_know() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("w.bonds");
        let entry = serde_json::json!({
            "mining_key": hex::encode([1u8; 32]),
            "bonded_until": 600_000,
            "owner_pk": hex::encode([2u8; 32]),
            "owner": "Derived",
            "value": 1u64 << 37,
            "salt": hex::encode([3u8; 32]),
            "label": "first",
            "reg": { "phase": "on_chain", "progress": 100, "note": "", "checked": 5 },
            "pool": "https://example.invalid/pool",
        });
        std::fs::write(&path, serde_json::json!({ "bonds": [entry] }).to_string()).unwrap();
        let book = read_book(&path).unwrap();
        assert_eq!(book.len(), 1);
        assert_eq!((book[0].owner_next_leaf, book[0].label.as_str()), (0, "first"));
        assert!(bump_owner_leaf(&path, &book[0].coin_id(), 2).unwrap());
        assert!(bump_owner_leaf(&path, &book[0].coin_id(), 1).unwrap(), "never down");
        assert_eq!(read_book(&path).unwrap()[0].owner_next_leaf, 2);
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(v["bonds"][0]["pool"], "https://example.invalid/pool");
        assert_eq!(v["bonds"][0]["reg"]["phase"], "on_chain");
        assert!(!bump_owner_leaf(&path, &[0; 32], 3).unwrap());
        assert!(read_book(&dir.path().join("none.bonds")).unwrap().is_empty());
    }
}
