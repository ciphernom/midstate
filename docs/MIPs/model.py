#!/usr/bin/env python3
"""Reproducible study for MIP bonded PoW, revision 2.

Revision 2 rule: a bond of value B carries B / price(h) blocks of quota per
window, where price(h) = ceil(phi(h) * ScheduledSupply(h) / W) and
ScheduledSupply(h) = types.rs::cumulative_reward(h). Withheld subsidy is never
issued (alpha = 0): there are no dividends.

Python 3, NumPy, SciPy.  python3 model.py  (a few seconds)

Subsidy figures are normalised to the scheduled reward S. The integer
functions mirror bonded_pow.rs and are checked against its test vectors. No
live chain data, market price, difficulty response, attack or entry model is
used; the single dollar column uses a stated reference price.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.stats import binom

# ── Chain schedule: src/core/types.rs at edde915 ────────────────────────────
BPY = 525_600                  # BLOCKS_PER_YEAR, one halving era
INITIAL_REWARD = 1 << 30
G = 1 << 30                    # base units per gMDS
DAY = 1_440                    # blocks per day at the 60 s target


def block_reward(h):
    return INITIAL_REWARD >> min(h // BPY, 30)


def cumulative_reward(blocks):
    """Port of types.rs::cumulative_reward: scheduled issuance of heights 0..blocks-1."""
    total, era = 0, 0
    while True:
        start = era * BPY
        if start >= blocks:
            return total
        if era >= 30:
            return total + (blocks - start)
        end = min(blocks, start + BPY)
        total += (end - start) * (INITIAL_REWARD >> era)
        era += 1


# ── Candidate constants: bonded_pow.rs ──────────────────────────────────────
REGISTER_HEIGHT, TAPER_HEIGHT, FULL_HEIGHT = 460_000, 530_000, 659_600
WINDOW = 20_160
MARGIN = 43_200                # remaining lock required at every bonded block
PHI_DEN = 1_000_000            # phi in parts per million
PHI_START = 20_000             # 2% at TAPER_HEIGHT
PHI_END = 50_000               # 5% from TAPER_HEIGHT + PHI_RAMP on
PHI_RAMP = 525_600
Q_MIN = 16                     # blocks of quota a new registration must carry
PHI_END_REVIEW = 100_000       # 10%: the cap proposed in public review
REF_PRICE = 0.25               # USD per gMDS, 29 Nov 2026 reference; not consensus
LOCK_DAYS = 365                # bond lock length assumed for utilisation


# ── Exact consensus integers (mirror of bonded_pow.rs) ──────────────────────
def phi_scaled(h, phi_end=PHI_END):
    e = min(max(h - TAPER_HEIGHT, 0), PHI_RAMP)
    return PHI_START * PHI_RAMP + (phi_end - PHI_START) * e


def quota_price(h, phi_end=PHI_END):
    """Base MDS per block of quota per window."""
    num = phi_scaled(h, phi_end) * cumulative_reward(h)
    den = PHI_DEN * PHI_RAMP * WINDOW
    return max(1, -(-num // den))


def capacity(h, v):
    """Blocks per window bond value v can produce at full subsidy."""
    return v // quota_price(h)


def min_bond_value(h):
    return Q_MIN * quota_price(h)


def eligible(h, registered_at, unlock):
    return h >= registered_at + WINDOW and h + MARGIN < unlock


def registration_ok(h, v, unlock):
    return (h >= REGISTER_HEIGHT and v > 0 and v & (v - 1) == 0
            and v >= min_bond_value(h) and unlock > h + WINDOW + MARGIN)


def split(h, s, bond=None):
    """(miner, unminted). bond is None or (value, n), n counting the candidate."""
    if s > 1 << 30:
        raise ValueError("scheduled reward above 2^30")
    if bond is not None:
        v, n = bond
        if v <= 0 or v & (v - 1):
            raise ValueError("bond value not a power of two")
        if n == 0:
            raise ValueError("count zero")
        if n > WINDOW:
            raise ValueError("count above window")
    if h < TAPER_HEIGHT:
        return s, 0
    L = FULL_HEIGHT - TAPER_HEIGHT
    e = min(h - TAPER_HEIGHT, L)
    if bond is None:
        a, b = L - e, L
    else:
        q = n * quota_price(h)
        p = min(q, v)
        a, b = q * (L - e) + p * e, q * L
    m = s * a // b
    return m, s - m


# ── Legacy royalty (bonded_pow.rs, MIP Section 7A) ──────────────────────────
ROYALTY_FROM = TAPER_HEIGHT
ROYALTY_SHIFT = 6              # 1/64 of the scheduled subsidy
WEYL = 0x9E3779B97F4A7C15      # 2^64 / golden ratio


def royalty(h, s, miner):
    """Owed out of the miner subsidy to the picked legacy bond: S/64, or all
    of the miner subsidy when that is less. The miner keeps max(0, M - S/64)."""
    if h < ROYALTY_FROM:
        return 0
    return min(miner, s >> ROYALTY_SHIFT)


def legacy_pick(h, values):
    """Index of the legacy entry the block at h pays; weights in list order.
    A golden-ratio (Weyl) point over the total: proportional, height-only."""
    total = sum(values)
    if total == 0 or total >= 1 << 64:
        return None
    point = ((h * WEYL) % (1 << 64)) * total >> 64
    end = 0
    for i, v in enumerate(values):
        end += v
        if point < end:
            return i
    raise AssertionError("unreachable")


def royalty_owed(h, entries):
    """entries: (value, until). The picked entry while h < its until; depends on
    height and the list only. Paid if registered with a payout, else never issued."""
    if h < ROYALTY_FROM:
        return None
    j = legacy_pick(h, [v for v, _ in entries])
    return j if j is not None and h < entries[j][1] else None


# ── Continuous helpers ──────────────────────────────────────────────────────
def S(h):
    return block_reward(h) / G


def supply(h):
    return cumulative_reward(h) / G


def out_day(h):
    return DAY * S(h)


def K(h, phi_end=PHI_END):
    """Network bonded gMDS whose quota exactly covers the window."""
    return WINDOW * quota_price(h, phi_end) / G


def beta(h):
    return min(max((h - TAPER_HEIGHT) / (FULL_HEIGHT - TAPER_HEIGHT), 0.0), 1.0)


def lock_multiplier(lock_days=LOCK_DAYS, margin_blocks=MARGIN):
    """Average locked value / quota-bearing value for a miner that keeps
    capacity continuously: a bond is usable from registration + W until
    unlock - margin."""
    usable = lock_days - WINDOW / DAY - margin_blocks / DAY
    return lock_days / usable


def t_of(n, c, b):
    return 1 - b * (1 - np.minimum(1.0, c / np.maximum(n, 1)))


@lru_cache(None)
def expected_miner(p, c, w=WINDOW, b=1.0):
    """E[M/S] for a bond holding share p of all blocks with quota c per window.
    Prior count over the W-1 earlier slots is Binomial(W-1, p); n = 1 + that."""
    if c <= 0:
        return 1.0 - b
    k = np.arange(w)
    return float(binom.pmf(k, w - 1, p) @ t_of(k + 1, c, b))


def network(groups, b=1.0, w=WINDOW):
    """groups: (hash share, bonds, x) where x = the group's bonded value as a
    multiple of what its share needs (share * W blocks of quota), split
    equally over its bonds. Returns network miner fraction and per-group rows."""
    rows = []
    for share, bonds, x in groups:
        if bonds == 0 or x == 0:
            rows.append(share * (1 - b))
        else:
            c = x * share * w / bonds
            rows.append(share * expected_miner(share / bonds, c, w, b))
    return sum(rows), rows


def quota_for(p, target):
    lam = p * WINDOW
    lo, hi = 0.0, 4 * lam + 20
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if expected_miner(p, mid) >= target else (mid, hi)
    return hi


def sim(groups, blocks=201_600, w=WINDOW, seed=20261129):
    """Least-used adaptive dispatch over a rolling ring of W-1 slots, W warm-up.
    groups: (hash share, bonds, per-bond quota)."""
    rng = np.random.default_rng(seed)
    ps = [g[0] for g in groups]
    start = np.cumsum([0] + [g[1] for g in groups])
    quota = np.concatenate([np.full(g[1], g[2], dtype=float) for g in groups])
    counters = np.zeros(start[-1], dtype=np.int64)
    ring = np.full(w - 1, -1, dtype=np.int64)
    out = np.zeros(len(groups))
    wins = np.zeros(len(groups), dtype=np.int64)
    for h, g in enumerate(rng.choice(len(groups), size=blocks + w, p=ps)):
        a, z = start[g], start[g + 1]
        selected = -1
        if a != z:
            selected = a + int(np.argmin((counters[a:z] + 1) / quota[a:z]))
            reward = min(1.0, quota[selected] / (counters[selected] + 1))
        else:
            reward = 0.0
        if h >= w:
            out[g] += reward
            wins[g] += 1
        slot = h % (w - 1)
        old = ring[slot]
        if old >= 0:
            counters[old] -= 1
        if selected >= 0:
            counters[selected] += 1
        ring[slot] = selected
    return out / blocks, wins / blocks


def pct(x):
    return f"{100 * x:.4f}%"


def heading(title):
    print()
    print(title)
    print("-" * len(title))


# ── Checks and vectors ──────────────────────────────────────────────────────
VECTOR_HEIGHTS = (460_000, 530_000, 594_800, 659_600, 1_051_200, 1_055_600, 1_576_800)
BOND = 1 << 34                 # 16 gMDS
MID = TAPER_HEIGHT + 64_800    # half way through the taper ramp
RAMP_END = TAPER_HEIGHT + PHI_RAMP


def check():
    rng = np.random.default_rng(927)
    cases = 0
    for _ in range(20_000):
        h = int(rng.integers(TAPER_HEIGHT - 2_000, FULL_HEIGHT + 600_000))
        s = int(rng.integers(0, (1 << 30) + 1))
        n = int(rng.integers(1, WINDOW + 1))
        v = 1 << int(rng.integers(0, 63))
        m, u = split(h, s, (v, n))
        mu, uu = split(h, s, None)
        m2, _ = split(h, s, (v, n + 1)) if n < WINDOW else (m, 0)
        m3, _ = split(h, s, (2 * v, n)) if v < 1 << 62 else (m, 0)
        assert m + u == s and 0 <= m <= s and mu + uu == s
        assert m2 <= m <= m3 and mu <= m
        if h >= FULL_HEIGHT and n * quota_price(h) <= v:
            assert m == s
        cases += 1
    for h in range(0, 40 * BPY, 997):
        assert quota_price(h + 1) >= quota_price(h)
    for era in range(1, 31):
        for h in (era * BPY - 1, era * BPY, era * BPY + 1):
            assert quota_price(h + 1) >= quota_price(h)
    for _ in range(5_000):
        h = int(rng.integers(TAPER_HEIGHT, 40 * BPY))
        a = 1 << int(rng.integers(0, 50))
        b = 1 << int(rng.integers(0, 50))
        assert capacity(h, a) + capacity(h, b) <= capacity(h, a + b) <= capacity(h, a) + capacity(h, b) + 1
    print(f"integer invariant cases: {cases}; price monotone; splitting never adds capacity")


def vectors():
    heading("13.1 VECTORS (base MDS; also asserted in bonded_pow.rs)")
    for h in VECTOR_HEIGHTS:
        print(f"quota_price({h}) = {quota_price(h)}  min_bond_value = {min_bond_value(h)}  "
              f"smallest registrable coin = 2^{max(min_bond_value(h) - 1, 1).bit_length()}")
    s = block_reward(FULL_HEIGHT)
    cap = capacity(FULL_HEIGHT, BOND)
    print(f"capacity({FULL_HEIGHT}, 2^34) = {cap}")
    for n in (1, cap, cap + 1, 2 * cap, 4 * cap, WINDOW):
        print(f"split({FULL_HEIGHT}, {s}, (2^34, {n})) = {split(FULL_HEIGHT, s, (BOND, n))}")
    print(f"split({FULL_HEIGHT}, 2^30, (2^34, {2 * cap})) = {split(FULL_HEIGHT, 1 << 30, (BOND, 2 * cap))}")
    capm = capacity(MID, BOND)
    print(f"capacity({MID}, 2^34) = {capm}")
    print(f"split({MID}, {s}, (2^34, {2 * capm})) = {split(MID, s, (BOND, 2 * capm))}")
    for h in (TAPER_HEIGHT - 1, TAPER_HEIGHT, MID, FULL_HEIGHT):
        print(f"split({h}, {s}, unbonded) = {split(h, s, None)}")
    print(f"split({TAPER_HEIGHT - 1}, {s}, (2^34, {WINDOW})) = {split(TAPER_HEIGHT - 1, s, (BOND, WINDOW))}")
    print(f"split({FULL_HEIGHT}, 7, (2^34, 3)) = {split(FULL_HEIGHT, 7, (BOND, 3))}, "
          f"split({FULL_HEIGHT}, 1, (1, {WINDOW})) = {split(FULL_HEIGHT, 1, (1, WINDOW))}")
    print(f"eligible: registered 500000, unlock 700000 -> 520159 {eligible(520_159, 500_000, 700_000)}, "
          f"520160 {eligible(520_160, 500_000, 700_000)}, 656799 {eligible(656_799, 500_000, 700_000)}, "
          f"656800 {eligible(656_800, 500_000, 700_000)}")
    print(f"registration_ok(500000, 2^34, 563360) = {registration_ok(500_000, BOND, 563_360)}, "
          f"563361 = {registration_ok(500_000, BOND, 563_361)}, "
          f"2^33 at 500000 = {registration_ok(500_000, 1 << 33, 600_000)}, "
          f"2^33 at 550000 = {registration_ok(550_000, 1 << 33, 650_000)}, "
          f"{REGISTER_HEIGHT - 1} = {registration_ok(REGISTER_HEIGHT - 1, BOND, 600_000)}")
    s29 = 1 << 29
    print(f"royalty: {ROYALTY_FROM - 1} -> {royalty(ROYALTY_FROM - 1, s29, s29)}, "
          f"{ROYALTY_FROM} -> {royalty(ROYALTY_FROM, s29, s29)}, "
          f"M=5,000,000 at {FULL_HEIGHT} -> {royalty(FULL_HEIGHT, s29, 5_000_000)}, "
          f"S=2^30 -> {royalty(FULL_HEIGHT, 1 << 30, 1 << 30)}")
    test = [1 << 37, 1 << 37, 1 << 38, 1 << 39]
    picks = {h: legacy_pick(h, test) for h in (0, 1, 2, 3, 550_000, 550_001, 550_002, 550_003,
                                               679_600, 1_000_000, (1 << 64) - 1)}
    print(f"legacy_pick over values [2^37, 2^37, 2^38, 2^39]: {picks}")
    entries = list(zip(test, (600_000, 887_000, 550_001, 700_000)))
    owed = {h: royalty_owed(h, entries) for h in (ROYALTY_FROM - 1, 550_000, 550_001, 679_600, 1_000_000)}
    print(f"royalty_owed with ends [600000, 887000, 550001, 700000]: {owed}")


# ── Section 11 tables ───────────────────────────────────────────────────────
SCHED_HEIGHTS = (TAPER_HEIGHT, MID, FULL_HEIGHT, 1_051_199, RAMP_END, 1_576_800, 2_102_400, 2_628_000)


def flow(h, phi_end=PHI_END):
    """Share of new issuance that must be newly locked just after h."""
    return WINDOW * (quota_price(h + 1, phi_end) - quota_price(h, phi_end)) / block_reward(h)


def schedules():
    heading("11.2 CAPITAL REQUIREMENT K(h) = W * price(h); days = K / network output per day")
    k263 = WINDOW / 263 * 128
    plans = (("candidate phi 2% -> 5%", PHI_END), ("review phi 2% -> 10%", PHI_END_REVIEW))
    for name, end in plans:
        print(f"\n{name}")
        print(f"{'height':>10} {'S':>7} {'supply':>10} {'phi':>7} {'K gMDS':>9} {'C-eq':>6} "
              f"{'days':>6} {'flow':>6} {'vs C=263':>9}")
        for h in SCHED_HEIGHTS:
            k = K(h, end)
            print(f"{h:>10,} {S(h):>7.4f} {supply(h):>10,.0f} {phi_scaled(h, end) / PHI_RAMP / PHI_DEN:>7.2%} "
                  f"{k:>9,.0f} {WINDOW * 128 / k:>6.1f} {k / out_day(h):>6.0f} {flow(h, end):>6.1%} "
                  f"{k / k263:>8.2f}x")
    print(f"\nrevision 1, C=263: K = {k263:,.0f} gMDS at every height; days of output "
          + ", ".join(f"{k263 / out_day(h):.0f}" for h in (FULL_HEIGHT, RAMP_END, 1_576_800, 2_102_400)))
    for name, end in plans:
        peak1 = max(flow(h, end) for h in range(TAPER_HEIGHT, 2 * BPY, 600))
        peak2 = max(flow(h, end) for h in range(2 * BPY, TAPER_HEIGHT + PHI_RAMP, 600))
        print(f"{name}: peak flow {peak1:.1%} before the second halving, {peak2:.1%} after it")
    print("\nDecomposition against C=263 (phi ramp x supply growth since taper start):")
    phi263 = k263 / supply(TAPER_HEIGHT)
    for name, end in plans:
        h = TAPER_HEIGHT + PHI_RAMP
        ramp = phi_scaled(h, end) / PHI_RAMP / PHI_DEN / phi263
        grow = supply(h) / supply(TAPER_HEIGHT)
        print(f"  {name} at {h:,}: x{K(h, end) / k263:.2f} = x{ramp:.2f} * x{grow:.2f}")
    print(f"\nLock utilisation multipliers (T days locked, usable T - 14 - margin):")
    for margin_days in (0, 30, 90):
        print(f"  margin {margin_days:>2}d: " + "  ".join(
            f"T={T}: x{lock_multiplier(T, margin_days * DAY):.2f}" for T in (180, 365, 730)))


def stress():
    heading("11.3 PARTICIPATION: 92 equal mining bonds, bonded value x * K(h), full activation")
    print(f"{'x':>6} {'miner':>10} {'never issued':>13}")
    for x in (0.10, 0.25, 0.50, 0.75, 0.90, 1.00, 1.10, 1.20, 1.50):
        m, _ = network([(1.0, 92, x)])
        print(f"{x:>6.2f} {pct(m):>10} {pct(1 - m):>13}")


def farm():
    heading("11.4 FARM 80% / COMMUNITY 20%: community bonded at x=1.2 on 20 bonds; farm on 64 bonds")
    print(f"{'farm x':>7} {'network miner':>14} {'never issued':>13} {'farm share of S':>16} "
          f"{'community share':>16}")
    for xf in (0.0, 0.25, 0.50, 0.75, 1.00, 1.20):
        tot, rows = network([(0.8, 64 if xf else 0, xf), (0.2, 20, 1.2)])
        print(f"{xf:>7.2f} {pct(tot):>14} {pct(1 - tot):>13} {pct(rows[0]):>16} {pct(rows[1]):>16}")
    mult = lock_multiplier()
    print(f"\nFarm capital path, candidate schedule (x=1 nominal; locked = nominal * {mult:.3f} "
          f"for {LOCK_DAYS}-day locks and the {MARGIN // DAY}-day margin; ${REF_PRICE}/gMDS reference):")
    print(f"{'height':>10} {'nominal gMDS':>13} {'locked gMDS':>12} {'days of output':>15} {'locked USD':>11}")
    for h in (TAPER_HEIGHT, MID, FULL_HEIGHT, 1_051_199, RAMP_END, 1_576_800):
        k = 0.8 * K(h)
        print(f"{h:>10,} {k:>13,.0f} {k * mult:>12,.0f} {k * mult / (0.8 * out_day(h)):>15.0f} "
              f"{k * mult * REF_PRICE:>11,.0f}")
    print("\nAdaptive dispatch, aggregate quota 1.2 * W split unevenly: farm 30 bonds, community 62 bonds")
    c = 1.2 * WINDOW / 92
    tot, _ = network([(0.8, 30, 30 * c / (0.8 * WINDOW)), (0.2, 62, 62 * c / (0.2 * WINDOW))])
    print(f"  iid: miner {pct(tot)}, never issued {pct(1 - tot)}")
    for seed in (17, 42, 91):
        res, won = sim([(0.8, 30, c), (0.2, 62, c)], seed=seed)
        print(f"  least-used seed {seed}: miner {pct(res.sum())}, never issued {pct(1 - res.sum())}, "
              f"observed hash {won.round(4).tolist()}")


def window():
    heading("11.5 WINDOW LENGTH: 92 equal bonds, same capacity per day, iid")
    print(f"{'days':>5} {'miner, x=1.2':>13} {'miner, x=1.0':>13}")
    for days in (1, 3, 7, 14, 30):
        w = days * DAY
        a, _ = network([(1.0, 92, 1.2)], w=w)
        b, _ = network([(1.0, 92, 1.0)], w=w)
        print(f"{days:>5} {pct(a):>13} {pct(b):>13}")
    print("Pure 14-day timestamp window at changed block rates (x=1.2 at nominal rate):")
    for speed in (0.5, 2, 4):
        w = int(WINDOW * speed)
        m = expected_miner(1 / 92, 1.2 * WINDOW / 92, w)
        print(f"  {speed}x blocks per day: miner {pct(m)} (height window unchanged: "
              f"{pct(network([(1.0, 92, 1.2)])[0])})")


def yields():
    heading("11.6 YIELD AND CARRYING COST, candidate schedule")
    mult = lock_multiplier()
    print(f"yield = subsidy a fully used quota unlocks per gMDS-year = 365 * output/day / K(h)")
    print(f"carrying cost = r * K * {mult:.3f} / annual output (price-independent)")
    print(f"{'height':>10} {'yield':>8} {'cost r=10%':>11} {'cost r=20%':>11}")
    for h in (TAPER_HEIGHT, FULL_HEIGHT, 1_051_199, RAMP_END, 1_576_800, 2_102_400, 2_628_000):
        y = 365 * out_day(h) / K(h)
        print(f"{h:>10,} {y:>8.0%} {0.10 * mult / y:>11.1%} {0.20 * mult / y:>11.1%}")


def ramp():
    heading(f"11.8 RAMPS: miner share if bonded value stays at 1.2 * K({TAPER_HEIGHT:,}) (92 equal bonds)")
    fixed = 1.2 * K(TAPER_HEIGHT)
    print(f"bonded value held at {fixed:,.0f} gMDS; census reference 97 x 128 = 12,416")
    print(f"{'height':>10} {'beta':>5} {'x cand':>7} {'miner cand':>11} {'x review':>9} {'miner review':>13}")
    for h in (TAPER_HEIGHT, TAPER_HEIGHT + 32_400, MID, TAPER_HEIGHT + 97_200, FULL_HEIGHT, 800_000, RAMP_END):
        b = beta(h)
        xc, xr = fixed / K(h), fixed / K(h, PHI_END_REVIEW)
        mc, _ = network([(1.0, 92, xc)], b=b)
        mr, _ = network([(1.0, 92, xr)], b=b)
        print(f"{h:>10,} {b:>5.2f} {xc:>7.2f} {pct(mc):>11} {xr:>9.2f} {pct(mr):>13}")
    print("Unbonded blocks over the taper ramp: miner 1 - beta, never issued beta.")


def floor():
    heading("11.9 MINIMUM BOND: B >= Q_MIN * price(h) at registration")
    print(f"{'height':>10} {'price gMDS':>11} " + "".join(f"{'Q=' + str(q):>9}" for q in (4, 8, 16, 32))
          + f"{'coin@16':>9}")
    for h in VECTOR_HEIGHTS:
        p = quota_price(h) / G
        coin = 1 << max(min_bond_value(h) - 1, 1).bit_length()
        print(f"{h:>10,} {p:>11.4f} " + "".join(f"{q * p:>9.2f}" for q in (4, 8, 16, 32))
              + f"{coin / G:>9.0f}")
    print("\nshare below which a solo miner holding one floor-sized coin is over-bonded (coin / K):")
    for h in (TAPER_HEIGHT, FULL_HEIGHT, RAMP_END):
        coin = 1 << max(min_bond_value(h) - 1, 1).bit_length()
        print(f"  {h:>10,}: smallest coin {coin / G:.0f} gMDS -> {coin / G / K(h):.3%}; "
              f"1 gMDS -> {1 / K(h):.4%}; 128 gMDS -> {128 / K(h):.3%}")
    print("\nVariance headroom: quota needed per expected block for a given efficiency (ideal dispatch)")
    for p in (0.0001, 0.0005, 0.001, 0.01, 0.2, 0.8):
        lam = p * WINDOW
        print(f"  share {p:>7.2%}: E[blocks/window] {lam:>8.1f}  97%: x{quota_for(p, 0.97) / lam:.2f}  "
              f"90%: x{quota_for(p, 0.90) / lam:.2f}")


CENSUS = 97                     # reported registered Midwimble bonds, 128 gMDS each
LEGACY_VALUE = 1 << 37


def legacy():
    heading("11.10 LEGACY BONDS: capacity edge vs royalty")
    census_g = CENSUS * LEGACY_VALUE / G
    frozen = quota_price(TAPER_HEIGHT)
    print(f"Census {CENSUS} x 128 gMDS = {census_g:,.0f} gMDS. Capacity as a multiple of W:")
    print(f"{'height':>10} {'neutral':>8} {'frozen price':>13}")
    for h in (TAPER_HEIGHT, MID, FULL_HEIGHT, 800_000, 880_000):
        neutral = CENSUS * LEGACY_VALUE / quota_price(h) / WINDOW
        print(f"{h:>10,} {neutral:>8.2f} {CENSUS * LEGACY_VALUE / frozen / WINDOW:>13.2f}")
    print("Locked coins cost nothing to delegate, so capacity above 1.0 W is offered at ~0 rent.")

    heading("Royalty: S/64 per block to one legacy bond, weighted by value")
    for era_h in (TAPER_HEIGHT, 1_051_200):
        s = block_reward(era_h) / G
        pot = DAY * s / 64
        per = pot * LEGACY_VALUE / (CENSUS * LEGACY_VALUE)
        print(f"S={s}: pot {pot:.2f} gMDS/day; per 128 gMDS bond {per:.4f} gMDS/day = "
              f"{365 * per / 128:.1%} of the bond a year; cost to miners 1/64 = {1 / 64:.4%} of S")
    print(f"Lifetime royalty of a 128 gMDS bond registered by {ROYALTY_FROM:,}, up to its royalty end (until), "
          f"{CENSUS}-bond list:")
    for until in (600_000, 656_800, 700_000, 800_000, 887_000):
        total = sum((block_reward(h) >> ROYALTY_SHIFT) for h in range(ROYALTY_FROM, until)) / CENSUS
        print(f"  until {until:>9,}: {total / G:6.2f} gMDS = {total / LEGACY_VALUE:6.2%} of the bond")
    for shift in (5, 7):
        per = DAY * 0.5 / (1 << shift) / CENSUS
        print(f"  1/{1 << shift}: {365 * per / 128:.1%} of the bond a year at S=0.5")

    heading(f"Royalty game checks (simulated over {ROYALTY_FROM:,}..887,000)")
    rng = np.random.default_rng(1129)
    values = [LEGACY_VALUE] * 80 + [2 * LEGACY_VALUE] * 12 + [4 * LEGACY_VALUE] * 5
    total = sum(values)
    hs = range(ROYALTY_FROM, 887_000)
    counts = np.zeros(len(values), dtype=np.int64)
    for h in hs:
        counts[legacy_pick(h, values)] += 1
    expect = np.array(values) / total * len(hs)
    print(f"proportional: {len(values)} unequal entries, worst |picks/expected - 1| = "
          f"{np.max(np.abs(counts / expect - 1)):.4%}")
    for share in (0.25, 0.5, 0.9):
        reg = rng.random(len(values)) < share
        paid = counts[reg].sum() / len(hs)
        print(f"registered {reg.mean():.0%} of entries: each registered entry still gets its own "
              f"picks; royalty paid on {paid:.1%} of blocks, never issued on {1 - paid:.1%}; "
              f"producers owe it on 100% either way")
    s = 1 << 29
    ms = np.arange(0, s + 1, s // 4096)
    keep = [m - royalty(FULL_HEIGHT, s, int(m)) for m in ms]
    print(f"miner keeps max(0, M - S/64): non-decreasing over {len(ms)} sampled M: "
          f"{all(b >= a for a, b in zip(keep, keep[1:]))}")


def main():
    check()
    vectors()
    schedules()
    stress()
    farm()
    window()
    yields()
    ramp()
    floor()
    legacy()


if __name__ == "__main__":
    main()
