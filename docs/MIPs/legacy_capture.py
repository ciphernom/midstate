#!/usr/bin/env python3
"""Capture the inputs of the legacy list (MIP bonded PoW, Section 7A).

Finds the two snapshot blocks and saves the Midwimble bonds registered by
then, together with the raw responses they came from:

  H0  the last Midstate block timestamped before the MIP's publication,
      2026-11-28 14:33:36 UTC (unix 1795876416);
  M0  the last Midwimble block timestamped at or before H0's timestamp;
  the bonds in Midwimble's bond set now that were registered at or below M0,
      from the explorer's /explorer/bonds (checked against the node's /bonds
      where that is served too; a public node may serve only the explorer).

A bond leaves Midwimble's set only once it can no longer sign, when its lock
ends within MIN_REMAINING_BOND_LOCK (43,200 blocks) of the estimated Midstate
height: around 449,000 at the end of November 2026. The list can only pay a
bond locked past ROYALTY_FROM + MARGIN = 573,200, so no such bond can have
left since the snapshot, and today's set cut at M0 holds every payable entry.

Timestamps need not increase from block to block, so the heights are found
by bisection and then confirmed. Both chains require a block's timestamp to
exceed the median of the 11 before it: once at most 5 of 11 consecutive
blocks are at or before a time, every later block is after it, so nothing
past that point can be the last block before it.

    python3 legacy_capture.py > capture.json
    python3 docs/MIPs/legacy_snapshot.py capture.json \\
        --midstate-height <H0> --midwimble-height <M0> > src/core/legacy_bonds.rs

Standard library only. H0, M0 and a summary go to stderr.
"""
import argparse
import datetime
import json
import sys
import time
import urllib.error
import urllib.request

SNAPSHOT_TIME = 1_795_876_416      # 2026-11-28 14:33:36 UTC
STAGE_A = 460_000                  # bonded PoW's hard fork (registration)
MTP = 11                           # blocks in the median-time window


def get(base, path, tries=4, optional=False):
    """GET a JSON document; with `optional`, None if the node doesn't serve the path."""
    url = base.rstrip("/") + path
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "midstate-legacy-capture/1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if optional and e.code == 404:
                return None
            if attempt == tries - 1:
                sys.exit(f"GET {url}: {e}")
        except Exception as e:  # noqa: BLE001 - report and retry anything
            if attempt == tries - 1:
                sys.exit(f"GET {url}: {e}")
        time.sleep(1 + 2 * attempt)


def hexify(v):
    """A 32-byte value as hex, whether served as hex or as a list of bytes."""
    return bytes(v).hex() if isinstance(v, list) else v


def utc(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Chain:
    """One chain's block timestamps and hashes by height, fetched in pages."""

    def __init__(self, name, tip, fetch):
        self.name, self.tip, self.fetch, self.blocks = name, tip, fetch, {}

    def ts(self, h, ahead=1):
        if h not in self.blocks:
            self.blocks.update(self.fetch(h, min(ahead, self.tip - h)))
        if h not in self.blocks:
            sys.exit(f"{self.name}: no block at height {h}")
        return self.blocks[h][0]

    def last_before(self, limit, strict):
        """The last height timestamped before `limit` (or at or before it, if not `strict`)."""
        early = (lambda t: t < limit) if strict else (lambda t: t <= limit)
        lo, hi = 0, self.tip - 1
        if not early(self.ts(lo)) or early(self.ts(hi)):
            sys.exit(f"{self.name}: {utc(limit)} is not inside the chain (heights 0..{hi})")
        while hi - lo > 1:  # invariant: lo is early, hi is not
            mid = (lo + hi) // 2
            if early(self.ts(mid)):
                lo = mid
            else:
                hi = mid
        # The last early block is lo or later. Walk on until the median rule
        # rules out any more.
        best, h = lo, lo + 1
        while True:
            if h >= self.tip:
                sys.exit(f"{self.name}: reached the tip before the timestamps settled past {utc(limit)}")
            if early(self.ts(h, ahead=200)):
                best = h
            if h >= MTP - 1:
                window = [self.ts(x) for x in range(h - MTP + 1, h + 1)]
                if sum(early(t) for t in window) <= MTP // 2:
                    return best
            h += 1


def midstate_chain(rpc):
    tip = int(get(rpc, "/state")["height"])

    def fetch(start, count):
        hs = get(rpc, f"/headers/{start}/{max(count, 1)}")["headers"]
        return {int(x["height"]): (int(x["timestamp"]), None) for x in hs}

    return Chain("Midstate", tip, fetch)


def midwimble_chain(rpc):
    state = get(rpc, "/state")
    tip = int(state["height"])

    def fetch(start, count):
        count = max(1, min(count, 200))
        bs = get(rpc, f"/explorer/blocks?before={start + count}&count={count}")["blocks"]
        return {int(x["height"]): (int(x["timestamp"]), x["hash"]) for x in bs}

    return Chain("Midwimble", tip, fetch), state


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--midstate", default="https://rpc.cypherpunk.gold", help="a Midstate node's RPC")
    ap.add_argument("--midwimble", default="https://mw.cypherpunk.gold", help="a Midwimble node's RPC")
    a = ap.parse_args()

    ms = midstate_chain(a.midstate)
    h0 = ms.last_before(SNAPSHOT_TIME, strict=True)
    ts0 = ms.ts(h0)
    hash0 = hexify(get(a.midstate, f"/batch/{h0}")["extension"]["final_hash"])

    mw, mw_state = midwimble_chain(a.midwimble)
    m0 = mw.last_before(ts0, strict=False)
    tsm, hashm = mw.blocks[m0]

    explorer = get(a.midwimble, "/explorer/bonds")
    by_id = {b["bond_id"]: b for b in explorer["bonds"]}
    for i, b in by_id.items():
        if b.get("value") is None or b.get("bonded_until") is None:
            sys.exit(f"the explorer lists bond {i} without its terms")
        if b.get("registered_height") is None:
            sys.exit(f"the explorer has no registration height for bond {i}")
    # The node's own bond list, as a cross-check where it is served (a
    # public node may serve only the explorer).
    plain = get(a.midwimble, "/bonds", optional=True)
    if plain is not None:
        terms = {b["bond_id"]: (int(b["value"]), int(b["bonded_until"])) for b in plain["bonds"]}
        if set(by_id) != set(terms):
            sys.exit("/explorer/bonds and /bonds list different bonds (a block in between?): run it again")
        for i, b in by_id.items():
            if (int(b["value"]), int(b["bonded_until"])) != terms[i]:
                sys.exit(f"/explorer/bonds and /bonds disagree on bond {i}")

    def entry(b):
        return {
            "bond_id": b["bond_id"],
            "value": int(b["value"]),
            "bonded_until": int(b["bonded_until"]),
            "registered_height": int(b["registered_height"]),
            "mining_key": b.get("mining_key"),
        }

    rows = sorted((entry(b) for b in by_id.values()), key=lambda e: e["bond_id"])
    keep = [e for e in rows if e["registered_height"] <= m0]
    later = [e for e in rows if e["registered_height"] > m0]

    json.dump({
        "about": "Inputs of the legacy list, MIP bonded PoW Section 7A (docs/MIPs/legacy_capture.py)",
        "snapshot_time": SNAPSHOT_TIME,
        "captured_at": int(time.time()),
        "midstate": {"rpc": a.midstate, "tip": ms.tip, "snapshot_height": h0,
                     "snapshot_timestamp": ts0, "snapshot_hash": hash0},
        "midwimble": {"rpc": a.midwimble, "tip": mw.tip, "tip_hash": mw_state.get("tip"),
                      "snapshot_height": m0, "snapshot_timestamp": tsm, "snapshot_hash": hashm},
        "bonds": keep,
        "registered_after_snapshot": later,
        "raw": {"explorer_bonds": explorer, "bonds": plain},
    }, sys.stdout, indent=1)
    sys.stdout.write("\n")

    days = (STAGE_A - ms.tip) * 60 / 86400
    print(f"Midstate tip {ms.tip}: {STAGE_A - ms.tip} blocks, about {days:.1f} days, to {STAGE_A}", file=sys.stderr)
    if days < 30:
        print("WARNING: under 30 days to Stage A; the MIP asks for at least 30 days of binaries first", file=sys.stderr)
    print(f"H0 = {h0} (timestamp {ts0}, {utc(ts0)})", file=sys.stderr)
    print(f"M0 = {m0} (timestamp {tsm}, {utc(tsm)})", file=sys.stderr)
    print(f"{len(keep)} of {len(rows)} live bonds registered at or below M0; "
          f"{len(later)} after it", file=sys.stderr)
    if plain is None:
        print("(the node doesn't serve /bonds, so the explorer's list wasn't cross-checked against it)", file=sys.stderr)
    print(f"next: python3 docs/MIPs/legacy_snapshot.py capture.json --midstate-height {h0} "
          f"--midwimble-height {m0} > src/core/legacy_bonds.rs", file=sys.stderr)


if __name__ == "__main__":
    main()
