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
use midwimble::core::lact::params::SEED_LEN;
use midwimble::core::lact::Poly;
use midwimble::core::lact::stealth::{MasterSeed, PqAddress, ScanKey, SpendKey, MASTER_SEED_BYTES};
use midwimble::core::lact::tx::{LactKind, LactTx, MintTicket, PayRef, SpendRef};
use midwimble::core::lact::RngCore;
use midwimble::core::mw::builder::Spendable;
use midwimble::core::mw::stealth::StealthAddress;
use midwimble::core::mw::transaction::Transaction;
use midwimble::core::types::LactBatch;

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
}
