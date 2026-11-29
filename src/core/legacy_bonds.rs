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
&[]
