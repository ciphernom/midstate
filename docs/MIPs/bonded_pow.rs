//! Bonded proof of work: the pure consensus arithmetic of MIP bonded PoW,
//! revision 2 (`docs/MIPs/MIP-bonded-pow.md`).
//!
//! A bond of value `B` carries `B / quota_price(h)` blocks of quota per window
//! of `WINDOW` block slots. The price depends on height alone:
//! `ceil(phi(h) * ScheduledSupply(h) / WINDOW)`, where `ScheduledSupply(h)` is
//! the existing `cumulative_reward(h)`. Subsidy a block cannot claim is never
//! issued: there are no dividends. Nothing here reads hashrate, timestamps,
//! prices or how much capital is registered, so no participant can change
//! another's quota.
//!
//! No node, storage or signature integration. Callers pass values they have
//! already validated: a live, registered, eligible bond and its window count.
//! All values are base MDS units. The constants are testnet candidates.
//!
//! Standalone: `rustc --edition=2021 --test bonded_pow.rs -o bonded_pow_tests`.
#![allow(dead_code)]

/// Standalone build only: verbatim copies from `src/core/types.rs`. In the
/// crate this module imports the real functions instead.
mod types {
    pub const TARGET_BLOCK_TIME: u64 = 60;
    pub const BLOCKS_PER_YEAR: u64 = 365 * 24 * 3600 / TARGET_BLOCK_TIME;
    pub const INITIAL_REWARD: u64 = 1_073_741_824;
    pub fn block_reward(height: u64) -> u64 {
        let halvings = height / BLOCKS_PER_YEAR;
        INITIAL_REWARD >> halvings.min(30)
    }
    pub const fn cumulative_reward(blocks: u64) -> u64 {
        let mut total: u64 = 0;
        let mut era: u64 = 0;
        loop {
            let start = era * BLOCKS_PER_YEAR;
            if start >= blocks {
                return total;
            }
            if era >= 30 {
                // Floor reward of 1 from here on: one unit per remaining block.
                return total.saturating_add(blocks - start);
            }
            let end = if blocks < start + BLOCKS_PER_YEAR { blocks } else { start + BLOCKS_PER_YEAR };
            total = total.saturating_add((end - start) * (INITIAL_REWARD >> era));
            era += 1;
        }
    }
}
use types::{block_reward, cumulative_reward};

/// Stage A: registration, delegation, bond transactions and the bond-state
/// commitment start. This is the hard-fork height.
#[cfg(not(feature = "fast-mining"))]
pub const REGISTER_HEIGHT: u64 = 460_000;
/// Stage B: the subsidy taper starts (beta = 0 here), and so do the phi ramp
/// and the legacy royalty.
#[cfg(not(feature = "fast-mining"))]
pub const TAPER_HEIGHT: u64 = 530_000;
/// Stage C: full taper; unbonded blocks earn fees only.
#[cfg(not(feature = "fast-mining"))]
pub const FULL_HEIGHT: u64 = 659_600;
/// Quota window, in block slots (nominal 14 days).
#[cfg(not(feature = "fast-mining"))]
pub const WINDOW: u64 = 20_160;
/// Lock a bond must still have, in blocks, at every block it authorizes
/// (nominal 30 days).
#[cfg(not(feature = "fast-mining"))]
pub const MARGIN: u64 = 43_200;
/// Length of the phi ramp, in blocks.
#[cfg(not(feature = "fast-mining"))]
pub const PHI_RAMP: u64 = 525_600;

// Test builds (`fast-mining`): every stage within a few hundred blocks, as
// `types.rs` does for its own activations. Never in a production build.
#[cfg(feature = "fast-mining")]
pub const REGISTER_HEIGHT: u64 = 60;
#[cfg(feature = "fast-mining")]
pub const TAPER_HEIGHT: u64 = 100;
#[cfg(feature = "fast-mining")]
pub const FULL_HEIGHT: u64 = 160;
#[cfg(feature = "fast-mining")]
pub const WINDOW: u64 = 32;
#[cfg(feature = "fast-mining")]
pub const MARGIN: u64 = 16;
#[cfg(feature = "fast-mining")]
pub const PHI_RAMP: u64 = 400;

/// phi, the share of scheduled supply that covers a full window, in parts per
/// million: `PHI_START` up to `TAPER_HEIGHT`, rising linearly to `PHI_END` over
/// `PHI_RAMP` blocks, then constant.
pub const PHI_DEN: u64 = 1_000_000;
pub const PHI_START: u64 = 20_000;
pub const PHI_END: u64 = 50_000;
/// Blocks of quota a coin must carry, at its registration height, to register.
pub const Q_MIN: u64 = 16;
/// Largest scheduled reward `split` accepts: the initial reward.
pub const MAX_SCHEDULED: u64 = 1 << 30;

const _: () = assert!(REGISTER_HEIGHT < TAPER_HEIGHT && TAPER_HEIGHT < FULL_HEIGHT);
// The overflow bounds in `split` assume phi stays at or below 20%.
const _: () = assert!(PHI_START <= PHI_END && PHI_END <= PHI_DEN / 5);
const _: () = assert!(PHI_RAMP > 0 && Q_MIN > 0 && WINDOW > 1);

/// `phi(h) * PHI_DEN * PHI_RAMP`, exact.
fn phi_scaled(height: u64) -> u128 {
    let elapsed = height.saturating_sub(TAPER_HEIGHT).min(PHI_RAMP);
    PHI_START as u128 * PHI_RAMP as u128 + (PHI_END - PHI_START) as u128 * elapsed as u128
}

/// `phi(h)` in parts per million, rounded down: for display. Consensus uses
/// the exact `phi_scaled`.
pub fn phi_ppm(height: u64) -> u64 {
    (phi_scaled(height) / PHI_RAMP as u128) as u64
}

/// The schedule's issuance of heights `0..height`, genesis included. A pure
/// function of height: burns and subsidy that was never issued do not move it.
pub fn scheduled_supply(height: u64) -> u64 {
    cumulative_reward(height)
}

/// Bond value, in base MDS, per block of quota per window at `height`:
/// `ceil(phi(h) * ScheduledSupply(h) / WINDOW)`, and never less than 1.
pub fn quota_price(height: u64) -> u64 {
    // phi <= 20% keeps phi_scaled < 2^37; supply < 2^64, so num < 2^101.
    let num = phi_scaled(height) * scheduled_supply(height) as u128;
    let den = PHI_DEN as u128 * PHI_RAMP as u128 * WINDOW as u128;
    ((num + den - 1) / den).max(1) as u64
}

/// Blocks per window that `value` covers at full subsidy at `height`: the
/// largest n with `n * quota_price(height) <= value`.
pub fn capacity(height: u64, value: u64) -> u64 {
    value / quota_price(height)
}

/// Smallest value a coin may have to register at `height`: `Q_MIN` blocks of
/// quota. Checked at registration only; quota itself is always proportional.
pub fn min_bond_value(height: u64) -> u64 {
    Q_MIN.saturating_mul(quota_price(height))
}

/// Checks on a registration that depend only on height, value and lock. The
/// caller separately checks the script, live membership, the owner's
/// signature and that the coin has no current registration.
pub fn registration_ok(height: u64, value: u64, unlock_height: u64) -> bool {
    height >= REGISTER_HEIGHT
        && value.is_power_of_two()
        && value >= min_bond_value(height)
        && unlock_height > height.saturating_add(WINDOW).saturating_add(MARGIN)
}

/// First height at which a bond unlocking at `unlock_height` can no longer
/// authorize a block: it must keep more than `MARGIN` blocks of lock.
pub fn eligible_until(unlock_height: u64) -> u64 {
    unlock_height.saturating_sub(MARGIN)
}

/// Whether a bond registered at `registered_at` can authorize the block at
/// `height`: matured (`WINDOW` blocks after registration) and before
/// `eligible_until`.
pub fn eligible(height: u64, registered_at: u64, unlock_height: u64) -> bool {
    height >= registered_at.saturating_add(WINDOW) && height < eligible_until(unlock_height)
}

/// At candidate height `height`, an earlier block at `prior` is in the quota
/// window iff `height - WINDOW < prior < height`. The caller adds 1 for the
/// candidate itself. Never use wall-clock time.
pub fn in_prior_window(height: u64, prior: u64) -> bool {
    prior < height && height - prior < WINDOW
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    /// Paid to the block producer, before fees.
    pub miner: u64,
    /// Never issued.
    pub unminted: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitError {
    ScheduledTooLarge,
    BondValue,
    CountZero,
    CountAboveWindow,
}

/// Subsidy split of the candidate block at `height` with scheduled reward
/// `scheduled`. `bond` is `None` for an unbonded block, or `Some((value, n))`
/// for a validated eligible bond, where `n` is 1 plus that bond's blocks at
/// heights `height - WINDOW < p < height`. Malformed authorization must be
/// rejected by the caller, never passed as `None`.
pub fn split(height: u64, scheduled: u64, bond: Option<(u64, u64)>) -> Result<Split, SplitError> {
    if scheduled > MAX_SCHEDULED {
        return Err(SplitError::ScheduledTooLarge);
    }
    if let Some((value, n)) = bond {
        if !value.is_power_of_two() {
            return Err(SplitError::BondValue);
        }
        if n == 0 {
            return Err(SplitError::CountZero);
        }
        if n > WINDOW {
            return Err(SplitError::CountAboveWindow);
        }
    }
    if height < TAPER_HEIGHT {
        return Ok(Split { miner: scheduled, unminted: 0 });
    }
    let ramp = (FULL_HEIGHT - TAPER_HEIGHT) as u128;
    let elapsed = (height - TAPER_HEIGHT).min(FULL_HEIGHT - TAPER_HEIGHT) as u128;
    let (a, b) = match bond {
        None => (ramp - elapsed, ramp),
        Some((value, n)) => {
            // q: the value that would cover all n blocks; p: what the bond has.
            let q = n as u128 * quota_price(height) as u128;
            let p = q.min(value as u128);
            (q * (ramp - elapsed) + p * elapsed, q * ramp)
        }
    };
    // With phi <= 20%, price < 2^48 at any u64 height, so q < 2^62, a and
    // b < 2^79, and scheduled * a < 2^109: no u128 overflow.
    let s = scheduled as u128;
    let miner = s * a / b;
    Ok(Split { miner: miner as u64, unminted: (s - miner) as u64 })
}

/// `split` with the schedule's own reward at `height`: the entry point for
/// block validation and templates.
pub fn scheduled_split(height: u64, bond: Option<(u64, u64)>) -> Result<Split, SplitError> {
    split(height, block_reward(height), bond)
}

// ── Legacy royalty (MIP Section 7A) ─────────────────────────────────────────

/// First height whose block pays the legacy royalty.
pub const ROYALTY_FROM: u64 = TAPER_HEIGHT;
/// The royalty is `1 / 2^ROYALTY_SHIFT` of the scheduled subsidy: 1/64.
pub const ROYALTY_SHIFT: u32 = 6;

/// One entry of the legacy list: a Midstate coin id, its value, and the
/// first height at which it owes no royalty (`bonded_until - MARGIN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyBond {
    pub coin_id: [u8; 32],
    pub value: u64,
    pub until: u64,
}

/// The legacy list: the Midwimble bonds registered at the snapshot, by
/// Midstate coin id (Midwimble's bond id), value and royalty end, sorted by
/// coin id. Generated at release into `legacy_bonds.rs` by
/// `docs/MIPs/legacy_snapshot.py`; empty until then, which leaves the royalty
/// dormant.
pub const LEGACY_BONDS: &[LegacyBond] =
// The legacy royalty list (MIP bonded PoW, Section 7A): every Midwimble bond
// registered at the snapshot, by Midstate coin id, value and royalty end
// (`bonded_until - MARGIN`), sorted by coin id. Included by
// `bonded_pow::LEGACY_BONDS`.
//
// Generated at release, never edited by hand:
//
//     python3 docs/MIPs/legacy_snapshot.py bonds.json \
//         --midstate-height <H0> --midwimble-height <M0> > src/core/legacy_bonds.rs
//
// from a Midwimble node's `/bonds` output captured at the snapshot, published
// with the release together with this file's SHA-256 line. Empty until then,
// which leaves the royalty dormant: no block owes one.
&[];

/// The size of the royalty a block owes out of its miner subsidy `miner`,
/// when `royalty_owed` says it owes one: 1/64 of the scheduled reward, or all
/// of `miner` if that is less. The producer keeps `miner - royalty`, which
/// never falls as `miner` rises.
pub fn royalty(height: u64, scheduled: u64, miner: u64) -> u64 {
    if height < ROYALTY_FROM {
        return 0;
    }
    miner.min(scheduled >> ROYALTY_SHIFT)
}

/// 2^64 divided by the golden ratio, rounded to odd.
const WEYL: u64 = 0x9e37_79b9_7f4a_7c15;

/// Which entry of `list` the block at `height` pays. Each height maps to a
/// point of the golden-ratio sequence over the list's total value, so every
/// entry is picked in proportion to its value, evenly spread, and from
/// height alone: there is nothing to grind. `None` for an empty list or a
/// total of zero or of 2^64 and above.
pub fn legacy_pick(height: u64, list: &[LegacyBond]) -> Option<usize> {
    let total: u128 = list.iter().map(|b| b.value as u128).sum();
    if total == 0 || total > u64::MAX as u128 {
        return None;
    }
    // Both factors are below 2^64, so the product fits u128.
    let point = (height.wrapping_mul(WEYL) as u128 * total) >> 64;
    let mut end = 0u128;
    list.iter().position(|b| {
        end += b.value as u128;
        point < end
    })
}

/// The entry the block at `height` owes a royalty to, if it owes one: the
/// `legacy_pick` entry, while `height` is below its `until`. This depends on
/// height and the list alone, never on who has registered: the royalty goes to
/// the entry's payout address if its coin is registered with one, and is
/// otherwise never issued, so no producer gains by leaving a registration out.
pub fn royalty_owed(height: u64, list: &[LegacyBond]) -> Option<usize> {
    if height < ROYALTY_FROM {
        return None;
    }
    legacy_pick(height, list).filter(|&j| height < list[j].until)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// block_reward over heights 525,600..1,051,199.
    const S: u64 = 536_870_912;
    /// A 16 gMDS bond.
    const BOND: u64 = 1 << 34;
    /// Half way through the taper ramp.
    #[cfg_attr(feature = "fast-mining", allow(dead_code))]
    const MID: u64 = TAPER_HEIGHT + 64_800;

    #[cfg_attr(feature = "fast-mining", allow(dead_code))]
    fn ok(miner: u64, unminted: u64) -> Result<Split, SplitError> {
        Ok(Split { miner, unminted })
    }

    /// splitmix64: deterministic inputs without a dependency.
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    #[cfg(not(feature = "fast-mining"))]
    fn schedule_anchors() {
        assert_eq!(block_reward(FULL_HEIGHT), S);
        assert_eq!(scheduled_supply(TAPER_HEIGHT), 527_800 << 30);
        assert_eq!(scheduled_supply(FULL_HEIGHT), 592_600 << 30);
        assert_eq!(scheduled_supply(TAPER_HEIGHT + PHI_RAMP), 789_500 << 30);
    }

    #[test]
    #[cfg(not(feature = "fast-mining"))]
    fn price_vectors() {
        let expect = [
            (460_000, 490_001_230, 7_840_019_680),
            (530_000, 562_223_150, 8_995_570_400),
            (594_800, 707_091_619, 11_313_465_904),
            (659_600, 864_725_219, 13_835_603_504),
            (1_051_200, 2_089_003_067, 33_424_049_072),
            (1_055_600, 2_102_478_101, 33_639_649_616),
            (1_576_800, 2_449_473_536, 39_191_576_576),
        ];
        for (h, price, floor) in expect {
            assert_eq!(quota_price(h), price, "price at {h}");
            assert_eq!(min_bond_value(h), floor, "floor at {h}");
        }
        assert_eq!(quota_price(0), 1);
        assert_eq!(capacity(FULL_HEIGHT, BOND), 19);
        assert_eq!(capacity(MID, BOND), 24);
    }

    #[test]
    #[cfg(not(feature = "fast-mining"))]
    fn split_vectors() {
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, 1))), ok(S, 0));
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, 19))), ok(S, 0));
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, 20))), ok(533_312_307, 3_558_605));
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, 38))), ok(280_690_688, 256_180_224));
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, 76))), ok(140_345_344, 396_525_568));
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, WINDOW))), ok(529_079, 536_341_833));
        assert_eq!(split(FULL_HEIGHT, 1 << 30, Some((BOND, 38))), ok(561_381_376, 512_360_448));
        assert_eq!(split(MID, S, Some((BOND, 48))), ok(404_311_471, 132_559_441));
        assert_eq!(split(TAPER_HEIGHT - 1, S, None), ok(S, 0));
        assert_eq!(split(TAPER_HEIGHT, S, None), ok(S, 0));
        assert_eq!(split(MID, S, None), ok(S / 2, S / 2));
        assert_eq!(split(FULL_HEIGHT, S, None), ok(0, S));
        assert_eq!(split(TAPER_HEIGHT - 1, S, Some((BOND, WINDOW))), ok(S, 0));
        assert_eq!(split(FULL_HEIGHT, 7, Some((BOND, 3))), ok(7, 0));
        assert_eq!(split(FULL_HEIGHT, 1, Some((1, WINDOW))), ok(0, 1));
        assert_eq!(scheduled_split(FULL_HEIGHT, Some((BOND, 20))), split(FULL_HEIGHT, S, Some((BOND, 20))));
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, 0))), Err(SplitError::CountZero));
        assert_eq!(split(FULL_HEIGHT, S, Some((BOND, WINDOW + 1))), Err(SplitError::CountAboveWindow));
        assert_eq!(split(FULL_HEIGHT, S, Some((0, 1))), Err(SplitError::BondValue));
        assert_eq!(split(FULL_HEIGHT, S, Some((3, 1))), Err(SplitError::BondValue));
        assert_eq!(split(FULL_HEIGHT, MAX_SCHEDULED + 1, None), Err(SplitError::ScheduledTooLarge));
    }

    #[test]
    #[cfg(not(feature = "fast-mining"))]
    fn lifecycle_boundaries() {
        // Registered at 500,000, unlocking at 700,000: eligible 520,160..=656,799.
        assert!(!eligible(520_159, 500_000, 700_000));
        assert!(eligible(520_160, 500_000, 700_000));
        assert!(eligible(656_799, 500_000, 700_000));
        assert!(!eligible(656_800, 500_000, 700_000));
        assert_eq!(eligible_until(700_000), 656_800);
        assert_eq!(eligible_until(MARGIN - 1), 0);
        assert!(!registration_ok(500_000, BOND, 563_360));
        assert!(registration_ok(500_000, BOND, 563_361));
        assert!(registration_ok(500_000, 1 << 33, 600_000)); // floor 7.94 gMDS
        assert!(!registration_ok(550_000, 1 << 33, 650_000)); // floor 9.02 gMDS
        assert!(!registration_ok(REGISTER_HEIGHT - 1, BOND, 600_000));
        assert!(!registration_ok(500_000, BOND + 1, 600_000));
        assert!(in_prior_window(20_160, 1));
        assert!(!in_prior_window(20_160, 0));
        assert!(!in_prior_window(5, 5));
    }

    #[test]
    fn invariants() {
        let mut st = 927;
        for _ in 0..20_000 {
            let h = TAPER_HEIGHT.saturating_sub(2_000) + next(&mut st) % 602_000;
            let s = next(&mut st) % (MAX_SCHEDULED + 1);
            let n = 1 + next(&mut st) % WINDOW;
            let v = 1u64 << (next(&mut st) % 63);
            let x = split(h, s, Some((v, n))).unwrap();
            let unbonded = split(h, s, None).unwrap();
            assert_eq!(x.miner + x.unminted, s);
            assert_eq!(unbonded.miner + unbonded.unminted, s);
            assert!(unbonded.miner <= x.miner);
            if n < WINDOW {
                assert!(split(h, s, Some((v, n + 1))).unwrap().miner <= x.miner);
            }
            if v < 1 << 62 {
                assert!(split(h, s, Some((2 * v, n))).unwrap().miner >= x.miner);
            }
            if h >= FULL_HEIGHT && n * quota_price(h) <= v {
                assert_eq!(x.miner, s);
            }
        }
    }

    #[test]
    fn price_is_monotone_and_bounded() {
        let mut h = 0;
        while h < 40 * 525_600 {
            assert!(quota_price(h + 1) >= quota_price(h), "price fell at {h}");
            h += 997;
        }
        let edges = (1..=30u64).map(|era| era * 525_600).chain([TAPER_HEIGHT, TAPER_HEIGHT + PHI_RAMP]);
        for edge in edges {
            for x in edge - 2..edge + 2 {
                assert!(quota_price(x + 1) >= quota_price(x), "price fell at {x}");
            }
        }
        // Worst case for split's u128 products: the largest price, n = WINDOW.
        let q = WINDOW as u128 * quota_price(u64::MAX) as u128;
        let a = q * (FULL_HEIGHT - TAPER_HEIGHT) as u128;
        assert!(a.checked_mul(MAX_SCHEDULED as u128).is_some());
        assert!(split(u64::MAX, MAX_SCHEDULED, Some((1 << 63, WINDOW))).is_ok());
    }

    #[test]
    fn splitting_never_adds_capacity() {
        let mut st = 42;
        for _ in 0..5_000 {
            let h = TAPER_HEIGHT + next(&mut st) % (40 * 525_600);
            let a = 1u64 << (next(&mut st) % 50);
            let b = 1u64 << (next(&mut st) % 50);
            let (ca, cb, cab) = (capacity(h, a), capacity(h, b), capacity(h, a + b));
            assert!(ca + cb <= cab && cab <= ca + cb + 1);
        }
    }

    fn test_list() -> [LegacyBond; 4] {
        let entry = |b: u8, value: u64, until: u64| LegacyBond { coin_id: [b; 32], value, until };
        [
            entry(1, 1 << 37, 600_000),
            entry(2, 1 << 37, 887_000),
            entry(3, 1 << 38, 550_001),
            entry(4, 1 << 39, 700_000),
        ]
    }

    #[test]
    fn royalty_vectors() {
        assert_eq!(royalty(ROYALTY_FROM - 1, S, S), 0);
        assert_eq!(royalty(ROYALTY_FROM, S, S), 8_388_608);
        assert_eq!(royalty(FULL_HEIGHT, S, 5_000_000), 5_000_000);
        assert_eq!(royalty(FULL_HEIGHT, S, 0), 0);
        assert_eq!(royalty(FULL_HEIGHT, 1 << 30, 1 << 30), 16_777_216);
        assert!(LEGACY_BONDS.is_empty() || legacy_pick(ROYALTY_FROM, LEGACY_BONDS).is_some());
    }

    #[test]
    fn royalty_owed_vectors() {
        let list = test_list();
        // Picks at these heights are 3, 2, 3, 3, 3 and 3 (see pick_vectors).
        assert_eq!(royalty_owed(ROYALTY_FROM - 1, &list), None);
        assert_eq!(royalty_owed(550_000, &list), Some(3));
        assert_eq!(royalty_owed(550_001, &list), None); // entry 2 ends at 550,001
        assert_eq!(royalty_owed(679_600, &list), Some(3));
        assert_eq!(royalty_owed(1_000_000, &list), None); // entry 3 ended at 700,000
        if LEGACY_BONDS.is_empty() {
            assert_eq!(royalty_owed(ROYALTY_FROM, LEGACY_BONDS), None);
        }
        // Owed slots follow value among the entries still within their lock.
        let mut owed = [0u64; 4];
        for h in 550_000..600_000 {
            if let Some(j) = royalty_owed(h, &list) {
                owed[j] += 1;
            }
        }
        assert_eq!(owed[2], 0);
        assert!(owed[0] > 0 && owed[1] > 0 && owed[3] > 0);
    }

    #[test]
    fn miner_share_never_falls_with_subsidy() {
        let mut st = 7;
        for _ in 0..20_000 {
            let h = ROYALTY_FROM.saturating_sub(1_000) + next(&mut st) % 600_000;
            let s = 1u64 << (next(&mut st) % 31);
            let m = next(&mut st) % (s + 1);
            let r = royalty(h, s, m);
            assert!(r <= m && r <= s >> ROYALTY_SHIFT);
            if m < s {
                assert!(m + 1 - royalty(h, s, m + 1) >= m - r);
            }
        }
    }

    #[test]
    fn pick_vectors() {
        let list = test_list();
        let expect = [
            (0, 0), (1, 3), (2, 1), (3, 3), (550_000, 3), (550_001, 2),
            (550_002, 3), (550_003, 3), (679_600, 3), (1_000_000, 3), (u64::MAX, 2),
        ];
        for (h, i) in expect {
            assert_eq!(legacy_pick(h, &list), Some(i), "pick at {h}");
        }
        assert_eq!(legacy_pick(ROYALTY_FROM, &[]), None);
        let zero = [LegacyBond { coin_id: [9; 32], value: 0, until: u64::MAX }];
        assert_eq!(legacy_pick(ROYALTY_FROM, &zero), None);
        let huge = [
            LegacyBond { coin_id: [9; 32], value: u64::MAX, until: u64::MAX },
            LegacyBond { coin_id: [8; 32], value: 1, until: u64::MAX },
        ];
        assert_eq!(legacy_pick(ROYALTY_FROM, &huge), None);
        let one = [LegacyBond { coin_id: [9; 32], value: 1 << 37, until: u64::MAX }];
        assert!((0..1_000).all(|h| legacy_pick(h, &one) == Some(0)));
    }

    #[test]
    fn picks_follow_value() {
        let list = test_list();
        let mut count = [0u64; 4];
        for h in 550_000..1_550_000 {
            count[legacy_pick(h, &list).unwrap()] += 1;
        }
        assert_eq!(count, [125_000, 124_999, 250_000, 500_001]);
        // 97 equal bonds: every 20,160-block window gives each 206 to 210
        // picks (207.8 expected).
        let equal: Vec<LegacyBond> =
            (0..97u8).map(|b| LegacyBond { coin_id: [b; 32], value: 1 << 37, until: u64::MAX }).collect();
        let (span, mut start) = (20_160u64, 550_000u64);
        while start + span <= 887_000 {
            let mut c = [0u32; 97];
            for h in start..start + span {
                c[legacy_pick(h, &equal).unwrap()] += 1;
            }
            assert!(c.iter().all(|&x| (206..=210).contains(&x)), "window at {start}");
            start += span;
        }
    }

    #[test]
    #[cfg(not(feature = "fast-mining"))]
    fn window_costs_phi_of_scheduled_supply() {
        // WINDOW blocks of quota cost phi * ScheduledSupply, rounded up by less
        // than WINDOW base units.
        let scale = PHI_DEN as u128 * PHI_RAMP as u128;
        for h in [TAPER_HEIGHT, FULL_HEIGHT, TAPER_HEIGHT + PHI_RAMP, 2_102_400] {
            let exact = phi_scaled(h) * scheduled_supply(h) as u128;
            let paid = WINDOW as u128 * quota_price(h) as u128 * scale;
            assert!(paid >= exact && paid - exact < WINDOW as u128 * scale);
        }
        // 5% of 789,500 gMDS at the end of the ramp.
        let k = WINDOW * quota_price(TAPER_HEIGHT + PHI_RAMP);
        assert!(k >= 39_475 << 30 && k < (39_475 << 30) + WINDOW);
    }

    /// What consensus assumes of the list: sorted by coin id with no
    /// duplicates (registration looks coins up by binary search), power-of-two
    /// values, a total `legacy_pick` accepts, and every entry payable.
    #[test]
    fn legacy_list_is_canonical() {
        let list = LEGACY_BONDS;
        assert!(list.windows(2).all(|w| w[0].coin_id < w[1].coin_id), "sorted and unique");
        assert!(list.iter().all(|b| b.value.is_power_of_two()));
        assert!(list.iter().all(|b| b.until > ROYALTY_FROM), "every entry can be paid");
        let total: u128 = list.iter().map(|b| b.value as u128).sum();
        assert!(total < 1u128 << 64);
        assert_eq!(legacy_pick(ROYALTY_FROM, list).is_some(), !list.is_empty());
    }
}
