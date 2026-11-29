#!/usr/bin/env python3
"""Build docs/MIPs/bonded_pow.rs (standalone, `rustc --test`) from the in-crate
module, so the two never drift: the only differences are a dead-code allow,
verbatim copies of the schedule functions from src/core/types.rs, and the
legacy list inlined from src/core/legacy_bonds.rs.

    python3 docs/MIPs/make_standalone.py src/core/bonded_pow.rs \
        src/core/types.rs src/core/legacy_bonds.rs docs/MIPs/bonded_pow.rs
"""
import re
import sys

crate_src, types_rs, legacy_rs, out = sys.argv[1:5]
src = open(crate_src).read()
types = open(types_rs).read()
legacy = open(legacy_rs).read()


def grab(pattern):
    m = re.search(pattern, types, re.S | re.M)
    if not m:
        sys.exit(f"not found in types.rs: {pattern}")
    return m.group(0)


pieces = [
    grab(r"^pub const BLOCKS_PER_YEAR: u64 = [^\n]*\n"),
    grab(r"^pub const INITIAL_REWARD: u64 = [^\n]*\n"),
    grab(r"^pub fn block_reward\(height: u64\) -> u64 \{.*?^\}\n"),
    grab(r"^pub const fn cumulative_reward\(blocks: u64\) -> u64 \{.*?^\}\n"),
]
TARGET = "pub const TARGET_BLOCK_TIME: u64 = 60;\n"
shim = (
    "/// Standalone build only: verbatim copies from `src/core/types.rs`. In the\n"
    "/// crate this module imports the real functions instead.\n"
    "mod types {\n"
    + "".join(("    " + line.rstrip() + "\n") if line.strip() else "\n"
              for line in (TARGET + "".join(pieces)).splitlines(True))
    + "}\n"
    "use types::{block_reward, cumulative_reward};\n"
)
use_line = "use super::types::{block_reward, cumulative_reward};\n"
assert src.count(use_line) == 1
src = src.replace(use_line, shim)
include = ' include!("legacy_bonds.rs")'
assert src.count(include) == 1
src = src.replace(include, "\n" + legacy.rstrip())
header_end = re.match(r"(//![^\n]*\n)+", src).end()
src = (src[:header_end]
       + "//!\n//! Standalone: `rustc --edition=2021 --test bonded_pow.rs -o bonded_pow_tests`.\n"
       + "#![allow(dead_code)]\n"
       + src[header_end:])
open(out, "w").write(src)
print(f"wrote {out}")
