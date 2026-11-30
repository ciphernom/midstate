# MIP-XXXX: Bonded Proof of Work with a Supply-Indexed Capital Requirement

| Field | Value |
|---|---|
| Status | Revision 5; released in Midstate v7.0.0, Stage A at height 460,000 (implementation: Section 13) |
| Type | Consensus hard fork (monetary policy and authenticated state) |
| Target | Midstate mainnet; testnet first |
| Source baseline | `ciphernom/midstate` main at `edde915` (29 November 2026) with revisions 2 and 3 of this folder applied. The implementation (Section 13) is a patch on that tree. |
| Candidate registration height | 460,000 (the hard fork) |
| Candidate taper start | 530,000 |
| Candidate full enforcement | 659,600 |
| Candidate capital ramp end | 1,055,600 |
| Legacy snapshot | Midstate block 398,337 (14:33:30 UTC, the last before this MIP's publication at 2026-11-28 14:33:36 UTC) and Midwimble block 63,498; 24 entries, 3,328 gMDS (Section 7A) |
| Dependencies | Native MDS, existing BLAKE3/WOTS/MSS and script rules only |

## Revision 5 changes

- **Stage A also lowers the commit-weight cap from 1/4 to 1/64 of a block's Proof-of-Work.** A Commit's 2^24 credit is cheap BLAKE3 work standing in for Walk work, and at mainnet difficulty two self-mined Commits fill a 1/4 cap, so an attacker who always does that out-weighs honest blocks without Commits with 44.4% of the hashpower. At 1/64 that takes 64/129 ≈ 49.6%. Ties between blocks on one parent still go to the block with a Commit (both have the same target, so any bonus decides), and the bonus is still earned by the first Commit, as it was by the first two. The change rides on Stage A because every node upgrades for it anyway (Sections 12 and 14).

## Revision 4 changes

- **Implemented.** Consensus, block templates, mining signatures, RPC and wallet commands are in the node (Section 13). Fast-mining builds run the whole lifecycle on a short schedule.
- **Earlier activation.** Stage A moves to 460,000, about six weeks after release; taper start to 530,000; full enforcement to 659,600; the phi ramp ends at 1,055,600. The spacing is unchanged, so every table moves by 20,000 blocks.
- **The bond state is committed by a seal, not by `state_root`.** Every block from Stage A ends with a seal transaction that names its mining bond, if any, and the root of the bond state after the block. The header commits to it through the transaction midstate. `state_root` keeps its formula, because Midwimble rebuilds it from four component roots to verify bond proofs against Midstate headers; a fifth term would break every Midwimble node at Stage A (Section 9).
- **Royalty outputs may sit anywhere in the coinbase.** Consensus checks that the coinbase holds them; templates put them after the caller's first output. Pools commit their share tree in the first output, and Midwimble's merged mining needs its commitment in the last (Section 7A).
- **One monetary counter.** The bond state commits the cumulative never-issued amount; actual issuance is `cumulative_reward(h)` minus it, which the supply index checks against the UTXO set (Section 8).
- **The legacy list is a generated file**, `src/core/legacy_bonds.rs`, written by `legacy_snapshot.py` at release.
- **Old miners keep working through pools.** Pools show Stratum and browser miners each bond transaction as the `Commit` its fold item makes it, so miners released before bonded PoW still parse and audit templates; the pool builds the block from its own copy.
- `integration-diffs.md` and `01-arithmetic.patch` are removed: the implementation replaces the first, and the second is already applied. `make_standalone.py` builds the standalone module from the crate.

## Revision 3 changes

- **A royalty for Midwimble bonders (Section 7A).** From taper start, every block pays 1/64 of its scheduled subsidy to one bond on a fixed legacy list: the Midwimble bonds registered when this MIP was published. The bond is picked by height, in proportion to value. The list fixed at release has 24 entries worth 3,328 gMDS, on which a 128 gMDS listed bond earns about 123% of its value a year while it stays locked. Whether a block owes the royalty depends only on height and the list. A royalty owed to a bond that has not registered is never issued, so producers gain nothing by leaving registrations out of their blocks.
- **Quota stays neutral.** A grandfathered quota price was considered and rejected. The listed bonds already cover 1.18x the network's quota at taper start, and coins that are locked anyway cost nothing to delegate. Holders would undercut each other towards zero rent, and the largest miner would get capacity almost free (Section 11.10). Listed bonds therefore pay price(h) like any other, and the capital requirement still binds.
- **MDW holders are not covered.** Midstate consensus cannot see MDW balances (Section 15).

## Revision 2 changes

Revision 2 incorporates public review.

- **A supply-indexed quota price replaces the fixed cap.** Revision 1 gave each 128 gMDS standard bond C = 263 blocks per window: a fixed stock of about 9,812 gMDS for the whole network. Once a miner locked its share of that (about 14 days of an 80% farm's output after the first halving) it could sell all further income. Revision 2 prices quota at `price(h) = ceil(phi(h) · ScheduledSupply(h) / W)` base MDS per block of quota per window. Mining share s then needs s · phi(h) · ScheduledSupply(h) bonded. Supply grows, so the requirement keeps growing: whoever mines must keep locking phi of what they earn.
- **No dividends (alpha = 0).** All withheld subsidy is never issued. Revision 1's reward reserve, cumulative index, dust accounting, claim operations and payout suffix (Section 8) are removed; they were the largest new consensus surface. With a fixed cap, the community's dividends fell to about 0.5% of S once the large miner bonded (revision 1, Section 11.4), so they were never a dependable yield.
- **An indexed minimum bond.** The fixed 128 gMDS floor becomes Q_MIN = 16 blocks of quota at registration: an 8 gMDS coin at Stage A, 16 gMDS at Stages B and C, 32 gMDS at the end of the ramp.
- **Remaining lock checked at every use.** A bond must keep more than MARGIN = 43,200 blocks (30 days) of lock at every block it authorizes, not only at registration. A miner's stake therefore stays locked for at least 30 days after its last bonded block.
- **A pinned baseline.** Anchors are checked against a local checkout. `01-arithmetic.patch` is supplied, applies to `edde915`, and its tests pass inside the crate.

## 1. Abstract

Introduce native MDS mining bonds. A valid block may be bonded or unbonded. A mature bond supplies a rolling mining quota proportional to its locked value, at a quota price that depends on height alone and rises with scheduled supply. The scheduled subsidy is reduced when that quota is exceeded, and the reduction is never issued. Transaction fees are untouched. Unbonded blocks transition to fee-only mining. Bonds registered on Midwimble when this MIP was published also receive a small fixed royalty from each block's subsidy for as long as they stay locked. Bonding does not change existing proof of work, difficulty, finality or chain selection rules.

This is an economic consensus upgrade, not a PoS voting or slashing system. All eligibility and authorization are native to Midstate. Midwimble, MDW, external checkpoints, exchange prices, bridges, and elliptic-curve verification are explicitly outside the consensus rules.

## 2. Rationale and goals

A miner can presently sell its entire subsidy without maintaining any locked capital. Bonded PoW makes mining capital-intensive in proportion to output: to earn the full subsidy on a share s of blocks, a miner must hold, or pay a holder for, bonds worth s · phi(h) · ScheduledSupply(h). Existing standard bond scripts can be recognized unchanged. Capital holders may earn market rent; no treasury or discretionary issuer is necessary.

The protocol sees coins, not producers. A rule that is nonlinear in a coin's value is defeated by splitting coins (if convex) or merging them (if concave). Quota is therefore linear in value, and the protocol cannot issue less to a large miner specifically. What it can set is how much capital a unit of output requires, for everyone.

A fixed requirement is a one-off lock: once a miner holds it, all further income can be sold. Indexing the price to scheduled supply makes the requirement grow with supply, so a miner holding a constant share must keep locking phi of its subsidy income (5% after the ramp at the candidate parameters) on top of the initial stock. Over the year of the ramp the requirement grows 3.7x: 2.5x from phi rising from 2% to 5%, and 1.50x from supply growth (Section 11.2).

Holders who locked MDS for Midwimble before this proposal was published committed capital before its rules were known. Section 7A pays them a royalty out of each block's subsidy for as long as their existing coins stay locked. It is paid as income rather than extra quota, because extra quota would mostly benefit whoever rents it (Section 11.10).

The reported ecosystem census is 97 registered bonds, 92 active. This is a design input supplied by the proposer, not a chain-verified balance distribution. It says nothing about who will delegate to Midstate, bond sizes, distinct owners, or the farm's actual share of hashpower. No census is imported into validation.

The goal is to make sustained selling of all mining income less attractive and to ensure that nobody mines at full subsidy without a stake in MDS. It is not to prohibit sales, decentralize hashrate or guarantee a price. A miner with inventory can lock it and keep mining; a miner without inventory must buy or rent, which is a payment to holders. There is no human-versus-bot test.

Non-goals: preferential consensus treatment for MDW holders, forced reduction of a specific miner's hashpower, strict subsidy guarantee, mandatory rental, dividends from withheld subsidy, and any new validator voting rights. No MDS issuance above the pre-existing schedule, including its perpetual one-base-unit tail, is authorized.

## 3. Existing implementation and upgrade scope

The source at `edde915` has the following relevant properties (see source references at the end):

- `core/types.rs::block_reward(height)` defines scheduled issuance, with a first halving at 525,600 and a minimum reward of one base MDS. Do not change this function's schedule. It is a ceiling, not a fixed finite lifetime cap because of the tail.
- `core/types.rs::cumulative_reward(blocks)` is a `const fn` giving the schedule's issuance of heights `0..blocks`, genesis included. ScheduledSupply(h) is this function, unchanged. The supply RPC already uses it.
- `core/state.rs::apply_batch_internal` sums transaction fees and requires the coinbase to total exactly `block_reward(height)` plus fees, in nonzero power-of-two outputs. It reconstructs the state root and verifies PoW against `compute_header_hash`.
- `BatchHeader` is a fixed 216-byte saved record (`HEADER_RECORD_LEN`). Its mining hash commits to the parent hash, transaction midstate, state root, timestamp and target. Preserve this record format and the hash function. New data is committed through the transaction midstate (Section 9), not `state_root`, whose formula Midwimble depends on.
- Midwimble reads Midstate in three places: bond proofs rebuild `state_root` from the coin, commitment, chain-MMR and burned-WOTS roots (`midwimble::core::bond::MidstateRoots::state_root`); merged mining rebuilds a template's fold from its JSON and needs its commitment in the coinbase's last output (`auxpow::ParentTemplate::from_midstate_json`); anchors rebuild a block's fold from its JSON (`anchor::midstate_fold_items`). Its parsers fold `Commit`, `Reveal` and `Consolidate` and reject other kinds.
- `State` holds hash-only coin membership. The coin identifier commits to script address, value and salt. A historical coin birth height is not generally recoverable from the current UTXO root alone.
- Existing chain depth includes a transaction-commit work bonus under the current rules. This MIP preserves that bonus and other existing fork-choice/finality rules. "Full work" means no bond-dependent discount, not removal of existing commit work.
- `core/script.rs::compile_mining_bond` and the rental module provide the canonical existing bond template. No VM opcode change is necessary for recognition. Existing rentals authorize a Midwimble mining key; native Midstate mining delegation requires an explicit new authorization contract or wallet flow.
- The currently documented Walk fork is 371,500, coinbase maturity activation is 400,000, and the first halving is 525,600. Separate taper activation from the halving.

This requires a hard fork: exact coinbase validation changes and every block from Stage A carries a new transaction kind. A software-only policy change, a covenant alone, or a modification to `block_reward()` is insufficient.

## 4. Proposed parameters

| Parameter | Candidate |
|---|---|
| Quota price | `price(h) = ceil(phi(h) · ScheduledSupply(h) / W)` base MDS per block of quota per window, at least 1 |
| ScheduledSupply(h) | `cumulative_reward(h)`, unchanged |
| Capital ratio phi(h) | 2% (20,000 ppm) through 530,000; linear to 5% (50,000 ppm) over 525,600 blocks; 5% from 1,055,600 |
| Minimum registered value | Q_MIN = 16 blocks of quota at the registration height: `B >= 16 · price(h_reg)` |
| Window W | 20,160 block slots (nominal 14 days) |
| Registration maturity | W blocks |
| Remaining lock at every bonded block (MARGIN) | 43,200 blocks (nominal 30 days) |
| Lock at registration | `unlock_height > h_reg + W + MARGIN` |
| Withheld subsidy | Never issued (alpha = 0); no dividends, reserve or claims |
| Legacy royalty | From 530,000: `min(M, S >> 6)` of each block, out of the producer's share, owed to one listed bond picked by height in proportion to value while that bond's lock lasts; paid if it is registered, otherwise never issued (Section 7A) |
| Legacy list | Midwimble bonds registered at the snapshot, at least 2^37, each with its royalty end `until = bonded_until − MARGIN` above 530,000; built by `legacy_snapshot.py` into `src/core/legacy_bonds.rs` |
| Transition L | 129,600 blocks (nominal 90 days) |
| Bond weight | Face value in base MDS |
| Slashing | None |
| Fee distribution | 100% to block producer |
| Bond transactions | From Stage A: <= 16 registrations and delegations per block after every other transaction, then exactly one seal; each signature <= 1,536 bytes (`MAX_SIGNATURE_SIZE`), so under 27 KiB in all; all existing block/network limits still apply |

The window counts block slots, not time. A fixed count of slots is sufficient because quota is an allocation of scheduled block issuance. It removes direct timestamp control over quota, makes the retained history exactly bounded, and avoids subsidy collapse when the network produces blocks faster than target. Calendar durations are nominal. If wall-clock aging is an explicit policy objective, it is a separate variant requiring retention bounds and additional tests; do not mix the rules at activation.

phi(h) and Q_MIN are the only capital parameters; W, MARGIN and L are mechanics. The royalty rate (`ROYALTY_SHIFT`) and the legacy list are the only legacy parameters. The phi ramp starts with the taper, so Stage B opens at a requirement of 10,556 gMDS, close to the reported census. It ends 3 days after the second halving. Public review proposed a 10% cap. This draft uses 5% because the 10% schedule needs 6.4x the census bonded by the end of the ramp and an entry stake of 219 days of expected output (Section 11.2). Midstate v7.0.0 ships the values above. There is no adjustment authority: changing them after activation requires a new public consensus proposal.

## 5. Native bond registration and delegation

### 5.1 Canonical bond

Recognize exactly the bytecode generated by the existing compiler:

```text
PUSH_DATA <32-byte opaque identifier>
DROP
PUSH_INT <unlock_height>
CHECKTIMEVERIFY
PUSH_DATA <32-byte owner public key>
CHECKSIGVERIFY
PUSH_INT 1
```

Parse bounded push lengths, decode height as canonical minimal LE, reconstruct using `compile_mining_bond` and require byte equality. Do not interpret the opaque identifier cryptographically. Use the existing timelock semantics: spending is allowed at height `unlock_height`.

Registration provides the script fields, amount, salt, owner authorization and initial dedicated MSS mining root (or no delegate). Reconstruct `coin_id = compute_coin_id(hash(script), value, salt)` and check live membership; the full node already maintains its accumulator. Do not trust a client-provided creation height. Only positive standard, power-of-two UTXOs with `value >= Q_MIN · price(registration_height)` qualify. No state-thread outputs qualify. A coin may have exactly one current registration. Check coinbase maturity if applicable. Registration must not register a coin spent in the same block or created by that block's coinbase.

All bonds, including pre-existing ones, mature W blocks after their registration. This is simpler than a historical-age exception and prevents an unverifiable age claim against a hash-only UTXO. Stage A provides ample notice. An owner authorizes the registration with the actual script owner key using the supported native signature format. Recommend MSS owners; a legacy single-use WOTS owner must not sign a second message to spend principal later. For a WOTS-only owner, reject registration unless a new separately reviewed mechanism safely supports it; otherwise the owner must create a fresh MSS-controlled bond through normal spending at expiry.

Registration requires `unlock_height > registration_height + W + MARGIN`, so every registered bond has at least one eligible height. Let `eligible_from = registration_height + W` and `eligible_until = unlock_height − MARGIN`. At each candidate height h, a registered live coin is eligible iff `eligible_from <= h < eligible_until`. Both bounds are fixed at registration from the script and the height, so eligibility never ends unexpectedly. The margin means a bond's principal stays locked for at least MARGIN blocks after the last block it authorizes.

The floor is checked at registration only. A bond registered at an earlier, lower price stays registered as the price rises; its capacity falls with the price, like every other bond's.

### 5.2 Authorization operations

Bond transactions are a new transaction kind, `Transaction::Bond`, appended as variant 3 so every existing variant keeps its encoding; they are not VM instructions:

```text
Register { opening: {identifier, unlock_height, owner_pk, value, salt},
           mining_root?, delegate_until, payout?, owner_sig }
Delegate { bond_id, seq, mining_root?, delegate_until, owner_sig }
Seal     { mine?: {bond_id, delegate_seq}, root, sig }
```

Below Stage A no block may carry any of them. From it, registrations and delegations follow every other transaction in the block, at most 16, and every block ends with exactly one seal. They do not enter the mempool: nodes keep a separate pool of up to 256 operations, each checked against the tip as it arrives and kept across restarts (checked again on start, so one mined or made stale meanwhile is dropped), relay them as ordinary transaction gossip (old nodes cannot decode them and drop them), and take a prefix of them into templates. The RPC accepts them at `POST /bond/submit`.

An absent mining root means no authorized miner. A payout address is accepted only for a coin on the legacy list (Section 7A); it is covered by the owner's signature and fixed for the life of the record. A delegation is effective from the next block, never retroactively. Only the owner may change it; in a rental product, the owner can revoke unless a later covenant explicitly enforces a lease. The first release should call revocable delegation what it is, not promise trustless enforceable rental. With no dividends, rent is the only income a passive bond can earn apart from the legacy royalty for listed coins, so an enforceable lease matters more than in revision 1 (Section 15). A new optional rental covenant can create a bond whose authorization is irrevocable for a specified lease; it is separate work and must not hand the renter the principal spending key.

All owner messages commit to network magic, protocol/version and op tag, coin ID, sequence, new root, expiry and payout address as applicable; use canonical, length-delimited encoding and distinct domain separators for registration and delegation. The implementation hashes `NETWORK_MAGIC`, a domain (`midstate/bond-register/v1`, `midstate/bond-delegate/v1`, `midstate/bond-mine/v1`) and each field, every one prefixed with its length as a u64 LE, with BLAKE3. Owner and mining signatures are MSS only, in canonical encoding (the bytes must re-encode identically); a WOTS-only owner cannot register. `delegate_until <= eligible_until`, and h must be less than delegate_until for mining. Require a fresh strictly increasing sequence. Registration cannot repeat while the same coin is registered. Use domain-separated MSS verification and one-time leaf allocation coordinated with wallet spending. Never use a local spent-key oracle as a consensus dependency. The existing code comments explicitly warn about that failure mode.

A block's seal either declares no authorization or supplies one bond ID and delegation sequence, and then an MSS signature. The seal is committed before mining; after finding work, the node holding the mining key signs a domain-separated digest of network, height, parent, bond ID, delegation sequence, mining hash, nonce and final work hash. No signing circularity: the post-PoW signature is excluded from the fold the PoW input commits to. Canonical signature encoding is required; reject malformed or invalid *present* authorization rather than silently downgrade to unsigned. An unbonded seal must carry no signature, and an unbonded block is always permitted. The signature does not control ownership or the destination of mining proceeds. Templates name the delegated bond furthest under its quota; external miners and pools mine a template the node built and submit the solved block back, and the node signs it once it has checked the work, so it never spends a leaf on a block without valid proof of work.

Dedicated mining trees may be rotated before exhaustion. A height-16 tree (the default of `midstate bond-key new`) has 65,536 leaves, around 45.5 days at 100% of 1,440 accepted blocks/day before stale attempts. Choose height and renewal threshold from signing throughput, including orphaned winners; height-18 provides 262,144 leaves at greater generation cost. Persist allocation before any signature leaves the signer; never clone signing state across pool workers or restore stale state. The node writes the next leaf to its key file and syncs it before it signs, and on start moves the counter up to the chain's leaf index for the key. Only actual network-valid PoW candidates need signatures, not pool shares. The pool coordinator can sign once per completed candidate. Use authenticated monitoring for remaining leaves; signing failure may fall back to unsigned mining with the correct lower-subsidy template, requiring fresh PoW.

## 6. Rolling quota and lifecycle

Let h be the candidate batch height (`State.height` before the block is applied) and B a bond's value in base MDS. Define:

```text
phi(h)   = (PHI_START·PHI_RAMP + (PHI_END − PHI_START)·clamp(h − Ht, 0, PHI_RAMP))
           / (PHI_DEN·PHI_RAMP)
price(h) = max(1, ceil(phi(h) · cumulative_reward(h) / W))   // base MDS per block of quota
c(B, h)  = B / price(h)                                       // blocks per window, rational
```

with PHI_DEN = 1,000,000, PHI_START = 20,000, PHI_END = 50,000 and PHI_RAMP = 525,600. Do not round capacity. Compare integers: a block is within quota iff `n · price(h) <= B`.

price(h) depends on height alone. It does not depend on registered, active or idle capital, hashrate, timestamps, prices or any observed chain activity, so no bond's capacity can be changed by another's registration or activity. Capacity is evaluated at the candidate height, so a bond's capacity falls as the price rises. A miner that keeps its output share constant must keep adding bond value; that growth is the ongoing part of the requirement.

Summed over all bonds, quota equals W blocks when bonded value equals phi(h) · ScheduledSupply(h), to within W base units of rounding. A miner with output share s therefore needs s · phi(h) · ScheduledSupply(h) to mine at full subsidy on average, plus headroom for variance (Section 11.9). ScheduledSupply is used rather than actual supply because it cannot be moved by burns or by the subsidy this MIP withholds. When the network is under-bonded, actual supply grows more slowly than scheduled, so the requirement is a slightly larger share of coins that exist: about 39,475 / 527,800 = 7.5% at 1,055,600 even if nothing were issued after taper start.

For candidate height h, let `n = 1 + count(bond_id, p where h−W < p < h)`. The candidate is included, hence `1 <= n <= W`. Include one authenticated bond per block, never multiple. An unbonded block advances the window by one slot but increments no bond. Per-bond counts are derived from a single canonical ring of the previous W−1 slots, stored as `(height, optional bond_id)` or an implicit-height equivalent. Evict the oldest slot before counting, append the candidate on commit. The expiry boundary is exact: a prior block at h−W does not count.

Track counts by coin ID, not owner, script address, miner identity or delegation key. Registering a second delegation cannot reset n. Capacity is additive in capital: splitting value V across several coins never yields more than V / price(h) blocks of quota and loses at most one block of rounding per coin. Distributing hashpower across more coins can improve variance or scheduling but does not produce extra nominal capacity. Re-locking principal into a new coin requires W new registration blocks, ensuring old uses age out. Do not transfer quota or accumulated counts to replacement coin IDs. Records past eligible_until lose mining eligibility before transactions execute and retain any necessary quota history until it ages out. Reject same-ID resurrection/re-registration while historical count remains; alternatively introduce a registration generation explicitly into the record and signature scheme, after reviewing coin-ID resurrection across reorgs. This draft selects rejection. A previously expired locking script cannot satisfy the registration lock check anyway.

Use no per-window active-bond denominator. An activity-based denominator, even one that excludes idle capital, can be manipulated by mining one block under many surplus bonds, and it lets one participant change another's capacity. The same applies to any adjustment of the price driven by observed bonded value, hashrate, timestamps or exchange prices: price(h) moves only with height.

## 7. Subsidy rule (normative)

Let S = the original `block_reward(h)`, expressed in base MDS. Let Ht be taper start, Hf full activation, L = Hf − Ht. For bonded blocks, raw efficiency `r = min(1, B / (n · price(h)))`. For unbonded blocks, r = 0. Then:

```text
beta(h) = clamp((h − Ht)/L, 0, 1)
t = 1 − beta · (1 − r)
M = floor(S · t)     # paid to the producer, before fees
U = S − M            # never issued
```

Before Ht, M = S and U = 0. After Hf, unbonded M = 0. Fees are added to M without taper. Do not replace `block_reward(h)` in the original schedule. Call the new pure function with fully validated contextual bond data.

Integer formulation, with `e = clamp(h − Ht, 0, L)`:

```text
q = n · price(h)
p = min(q, B)
a = q·(L − e) + p·e
b = q·L
M = (S·a) // b
U = S − M
```

Unbonded uses `a = L − e, b = L`. Bounds: phi is capped at 20% at compile time, which keeps price(h) below 2^48 at any u64 height (below 2^32 through the last halving at the candidate 5%). Then q < 2^62, a and b < 2^79, and S·a < 2^109 with S <= 2^30, so all products fit u128. Cross-multiplying `n · phi · ScheduledSupply` directly instead of going through price(h) would put S·a within a bit of the u128 limit at a 10% cap; do not. Reject impossible input count and noncanonical values; do not saturate arithmetic silently. The attached Rust module implements this exact function. No fractional base MDS may be issued.

| c/n case at full activation | Miner | Never issued |
|---|---:|---:|
| n <= c | 100% | 0% |
| n = 1.25c | 80% | 20% |
| n = 1.5c | 66.67% | 33.33% |
| n = 2c | 50% | 50% |
| n = 4c | 25% | 75% |
| n = 10c | 10% | 90% |
| Unbonded | 0% | 100% |

With no dividends, a miner recovers none of its own withheld subsidy, and no participant gains issuance from another's over-quota or unbonded blocks. (Revision 1's alpha = 1/2 let a miner holding fraction f of eligible capital recover up to f·F/2 of its own penalty.)

At the one-unit tail, an over-cap bonded block may round to zero subsidy. Fees remain. This is a deliberate consequence of the floor rule; any change to tail handling needs a separately specified monetary policy.

## 7A. Legacy royalty (normative)

Bonds registered on Midwimble before this MIP was published receive a royalty out of every block's subsidy for as long as their locks last. It is paid as income, not as extra quota; Section 11.10 explains why.

**Legacy list.** The list is a constant in consensus code: the Midstate coin ID, value and royalty end `until = bonded_until − MARGIN` of every bond in Midwimble's registered bond set at the snapshot, sorted by coin ID. Midwimble's bond ID is the Midstate coin ID, so the list comes straight from that set. The Midstate snapshot is the last block timestamped before this MIP's publication (commit `6574ee4`, 2026-11-28 14:33:36 UTC); the Midwimble snapshot is its last block at or before that block's timestamp. Entries below 2^37 (Midwimble's mainnet minimum) are left out, and so are entries whose `until` is at or below ROYALTY_FROM = 530,000, which could never be paid.

`legacy_snapshot.py` builds the list from a Midwimble node's `/bonds` output at the snapshot, as the file `src/core/legacy_bonds.rs` that `LEGACY_BONDS` includes. Publish that output, the file and its SHA-256 with the release, so anyone can rebuild and compare.

**The list in v7.0.0.** The Midstate snapshot is block 398,337 (timestamp 1795876410), the Midwimble snapshot block 63,498 (timestamp 1795876230). `legacy_capture.py` found both, and saved the bonds Midwimble's explorer listed on 2026-11-30 that were registered by block 63,498, with the raw responses, as `docs/MIPs/legacy_capture.json`. A bond only leaves Midwimble's set once its lock ends within 43,200 blocks of the chain, around Midstate height 449,000 at the capture, so none that could be paid had left since the snapshot. Of the 90 bonds in the set, 66 end their locks at or below 573,200 and could never be paid; the other 24, worth 3,328 gMDS, make the list. The SHA-256 of the canonical list is `aff86bfcf64a4b8aa5ab7faaeb28d24c04fc3861e2de6302b1386da2288c6b22`:

```text
python3 docs/MIPs/legacy_snapshot.py docs/MIPs/legacy_capture.json \
    --midstate-height 398337 --midwimble-height 63498
```

rebuilds `src/core/legacy_bonds.rs` byte for byte and prints it. A test checks the list is sorted by coin ID with no duplicates, power-of-two values, a total below 2^64 and every entry payable. Consensus never reads Midwimble: it only matches Midstate coin IDs against the constant, and every listed coin must still pass Midstate's own registration checks before it is paid. The list is closed. Nothing can be added, and an entry stops being owed anything at its `until`.

**Registration.** A listed coin registers like any other bond (Section 5) and may add a payout address. The address is covered by the owner's signature and fixed for the life of the record. A listed coin registered without one earns no royalty, and an unlisted coin may not carry one. Registration follows Section 5.1's checks, so a listed coin must register more than W blocks before its `until`; its royalty is paid from the block after registration, with no maturity wait.

**Payment.** For every block at height h >= ROYALTY_FROM = 530,000, with S = `block_reward(h)` and M from Section 7:

```text
x = ((h · 0x9E3779B97F4A7C15) mod 2^64) · V >> 64     # V = total value of the list
j = first entry whose cumulative value exceeds x      # legacy_pick(h)
owed iff h < until_j                                   # royalty_owed(h)
R = min(M, S >> ROYALTY_SHIFT)                        # ROYALTY_SHIFT = 6: 1/64
```

When a royalty is owed, the producer's own outputs total M − R plus fees. If entry j's coin is registered with a payout address (in the parent state), the coinbase must also hold, once each and in any position, the `decompose_value(R)` outputs to that address with salts `BLAKE3("midstate/legacy-royalty/v1" || h as u64 LE || coin ID || output index as u32 LE)`; consensus finds them by coin ID. If it is not, R is never issued. When no royalty is owed, the producer's outputs total M plus fees. R is normally S/64: a power of two, so one output.

Templates put the royalty outputs after the caller's first coinbase output. Pools commit their share tree in the salt of their first output, which miners audit, and Midwimble's merged mining requires its commitment to be the coinbase's last output (`auxpow::MAX_COINBASE_AFTER = 0`), so neither end can move. A caller of `/block_template` gives its own outputs for M − R plus fees (`block_reward` in the response is M − R; a mismatch answers with the expected total, as before) and the node adds the royalty outputs.

The design rests on these properties:

- **Fixed share.** Each registered listed coin's expected income is (value / V) · S/64 per block until its `until`, whatever other listed holders do. An unregistered entry's royalty is never issued, and an expired entry's slots go back to the producer; neither goes to other holders.
- **Nothing to steer.** The pick depends on height alone, so no producer can grind it, and the golden-ratio sequence spreads every entry's picks evenly.
- **No reason to lower M.** The producer keeps max(0, M − S/64), which never falls as M rises. Unbonded and over-quota blocks pay the same royalty unless M is below S/64.
- **No reason to withhold capacity.** The royalty does not grow when other miners are under-bonded, unlike revision 1's dividends.
- **Capital requirement unchanged.** Listed coins get quota at price(h) like any other bond, so a miner without stock must still lock or rent new capital.
- **Nothing to gain from censorship.** Whether a royalty is owed depends only on height and the list, never on registrations, so a producer keeps nothing by leaving a listed holder's registration out of its blocks.
- **Small, fixed variation across heights.** A height that owes the royalty is worth at most S/64 less to mine than one that does not, and which heights those are is fixed by the list.
- **Co-bonds too.** A co-bond (a bond locked on a pool's Midwimble mining key, with the co-bonder's own owner key) is a coin in Midwimble's set like any other. Its owner registers it with their own key and names their own payout address, so the royalty goes to the co-bonder, not the pool.
- **Coins, not people.** Every bond in Midwimble's set at the snapshot qualifies, whoever owns it.

At the candidate rate, a 128 gMDS bond on a 97-bond list would earn about 0.116 gMDS a day while S = 0.5 gMDS: 33% of its value a year. The list fixed at release has 24 entries worth 3,328 gMDS, so a 128 gMDS listed bond earns about 0.433 gMDS a day, 123% of its value a year. Every listed lock ends before the second halving, so S stays at 0.5 gMDS throughout, and if every entry registers the royalty pays out about 1,620 gMDS in all. Producers pay at most 1/64 = 1.5625% of scheduled subsidy, falling as listed locks end, until the last entry's `until`. That is around height 890,000 at the latest, because Midwimble caps a bond's lock at a year past its registration.

## 8. Never-issued accounting

Revision 1 specified a dividend reserve, cumulative reward index, dust accounting and permissionless claims here. Revision 2 removes all of it: U is never issued, and no state records an entitlement.

Supply identity (excluding genesis handling): `spendable + locked UTXO value = cumulative issued − cumulative burned`, where the issued increment per block is M, burned includes explicit transaction burns, and U is not issued. The bond state commits one monetary counter, the cumulative never-issued amount; actual issuance is `cumulative_reward(h) − never_issued`. The identity is then checked independently: the supply index sums the UTXO set and compares it with actual issuance minus burns. A paid legacy royalty (Section 7A) is part of M: it moves from the producer to a listed payout address within the same coinbase and is not new issuance. An owed royalty that cannot be paid is never issued and is counted with U.

`rpc/handlers.rs::supply_report` reports `scheduled` (the schedule's issuance), `never_issued` and `issued = scheduled − never_issued`, and marks the index verified when `unspent_value == issued − burned`. The rich-list index (`storage/balance_index.rs`) counts never-issued subsidy block by block as `block_reward(h) + fees − coinbase` from Stage A, so it needs no bond state, reads 0 from an index written before it and needs no rebuild. The rich-list and address-balance endpoints use the same issuance. `max_supply` stays the schedule ceiling. Historical pre-activation reporting is unchanged. MSB-1 burn weights (`core/burns.rs`) use `block_reward(h)` as a yardstick and are client-side; they can stay on the schedule, and changing them is an MSB-1 decision, not part of this MIP.

## 9. Consensus application order and commitment

At h >= REGISTER_HEIGHT (`core::state::apply_batch_internal` with `core::bonds`):

1. **Shape** (`bonds::scan_block`). No bond transaction below Stage A. From it: bond transactions after every other transaction, at most 16 registrations and delegations, exactly one seal and it last, each signature within `MAX_SIGNATURE_SIZE`, and no signature on an unbonded seal.
2. **Ordinary transactions** apply as before. A bond transaction only joins the transaction midstate here, by its fold item: `BLAKE3` of `NETWORK_MAGIC`, `midstate/bond-op/v1` and the operation's bincode encoding (owner signature included), or for the seal `midstate/bond-seal/v1`, its authorization and its root (signature excluded).
3. **Bond rules** (`bonds::prepare`), from the parent's bond state, which ordinary transactions never touch:
   - the seal's plan: its bond is registered, matured (`eligible_from <= h`), before `eligible_until`, delegated (`h < delegate_until`, a mining root set) and named at its current delegation sequence; n = 1 + its count in the ring; the split of Section 7;
   - the payout: whether the height owes a royalty (height and list only) and, from the parent's records, whether its entry's coin is registered with a payout address;
   - each operation in block order, against the coins left after the ordinary transactions and before the coinbase: a registration's coin is live and not an immature coinbase output, meets the floor and lock at h, is not registered already, and its owner signature verifies; a delegation's record exists, h is before its eligibility end, its sequence is the record's plus one and the record's owner signed it. Changes take effect from the next block;
   - the end of the block: append the mining bond (or an empty slot) to the ring and evict the slot W behind, drop records W blocks after their eligibility ended (their quota history has aged out), and add U and any unpaid royalty to the never-issued counter.
4. **The seal's root** must equal the root of the resulting bond state.
5. **Coinbase** (`bonds::check_coinbase`): the royalty outputs once each if a royalty is paid, and the rest totalling M − R + fees, all nonzero powers of two with distinct coin IDs, as today.
6. **State root, header hash and PoW** exactly as before. The `state_root` formula is unchanged.
7. **The seal's signature** over the solved block, against the record's mining root. Trusted replay of the node's own database skips owner and mining signatures, as it skips transaction signatures, and applies every other rule.
8. Commit the new bond state with the rest of the state; on any error nothing changes.

**Why the seal and not `state_root`.** The bond root must be committed by the header before the PoW, and recomputable from the block alone, since `Batch::header()` derives headers from stored blocks for headers-first sync. `state_root` would satisfy both, but Midwimble verifies Midstate bond proofs by rebuilding `state_root` from exactly four roots (Section 3), so a fifth would make every Midwimble node reject proofs against Midstate headers from Stage A until Midwimble hard-forked too. Committing the root through the transaction midstate is invisible to that check, and Midwimble's merged-mining and anchor proofs treat everything before their committed item as an opaque fold state. The seal is mandatory in every block so that the bond state is committed at every height.

**Midwimble's JSON parsers.** Midwimble rebuilds a Midstate block's fold from its JSON to build merged-mining and anchor proofs, and its parser fails on a transaction kind it does not know. A bond transaction's JSON therefore carries, beside its `Bond` key, a `Commit` key holding its fold item: `{"Bond": {...}, "Commit": {"commitment": <fold item>}}`. Midwimble's parser reads a `Commit` key as an item to fold, so every Midwimble release folds bonded blocks correctly without changing. Nothing trusts the alias: Midstate recomputes the item and ignores the alias on input, and a wrong alias only makes Midwimble's own comparison with the node's mining hash fail. The binary encoding has no alias.

**Root.** `BondState::root()` is BLAKE3 over `NETWORK_MAGIC`, `midstate/bond-state/v1` and a fixed-width encoding of the record count, every record in coin-ID order (ID, value, owner, eligible_from, eligible_until, optional mining root, delegate_until, delegate_seq, optional payout), the ring length, every ring slot (a tag byte and the ID) and the never-issued counter. Counts and the pruning queue are derived from the ring and records, are not committed and are rebuilt on load. Rehashing the whole state each block hashes about 0.67 MB at a full ring plus 170 bytes per record; an incremental tree can replace it in a later version without changing anything else.

**Wire and storage.** Blocks below Stage A encode byte for byte as before; the network message format is unchanged. The saved state gains the bond state as its last field; a state saved by a release without it loads with empty bond state (`storage::deserialize_state`'s fallback), which is exact below Stage A. Reorgs restore the bond state with the rest of the state from the state cache or by replay; the bond pool is node-local and simply revalidated against the new tip.

## 10. State size and resource limits

Raw per-record size as committed (before indexes, allocator or database overhead): 32-byte coin ID, 8 value, 32 owner, 8 + 8 eligible_from/eligible_until, 33 optional mining root, 8 delegation expiry, 8 delegation sequence, 33 optional payout = 170 bytes. Revision 1's checkpoint, accrued entitlement and claim sequence are gone. The legacy list is a constant of 40 bytes per entry, about 4 KiB for 100 entries. A ring with W−1 × 33-byte tagged IDs occupies about 0.635 MiB (height implicit). Explicit height adds about 0.154 MiB. Derived counts cost at most W distinct keys. At 97 bonds raw records are about 15 KiB; at 10,000 about 1.5 MiB. Actual persistent map/SMT and snapshot overhead must be benchmarked, not inferred from these raw estimates.

Pending and active registrations are rate-limited to <= 16 operations per block and backed by distinct locked coins worth at least Q_MIN · price(h). The floor bounds records by value: bonded value equal to K(h) can back at most W / Q_MIN = 1,260 records registered at or after h. Filling every registration slot for one day at the Stage B floor would take 16 × 1,440 × 16 = 368,640 gMDS, locked for at least W + MARGIN; at a 1 gMDS floor it would take 23,040 gMDS. With no claims, a record carries no liability: once its eligibility ends and its quota history ages out (W blocks later) it can be pruned. A permanent global registry cap would allow registration monopolization and is not recommended without further design.

Eligibility-end and maturity queues must be bounded per block or processed as deterministic aggregated buckets. Many bonds can share an unlock height; a registration limit alone does NOT bound one eligibility-end event. Without dividends, eligibility end is a logical bound checked when a bond is used, and records can be removed lazily; no settlement at the boundary is needed. Benchmark worst-case same-height pruning.

Existing pruning depth is 1,000 blocks; W is 20,160. The ring and bond state are part of the saved state and of every snapshot, so a pruned node never needs old blocks to rebuild them. Old-format snapshots load (with empty bond state, exact below Stage A). The network needs archival sources for full sync.

## 11. Economic and statistical modelling

### 11.1 Method

A candidate block has already been found by bond i. Under independent stationary arrivals, its prior mining count over W−1 slots is `X_i ~ Binomial(W−1, p_i)`, where p_i is its fraction of discovered blocks; n = 1 + X_i. With capacity c_i = B_i / price(h):

```text
E[M_i/S] = sum_{x=0}^{W-1} BinomPMF(x; W-1, p_i) · t(1+x)
t(n)     = 1 − beta · (1 − min(1, c_i/n))
E[U_i/S] = 1 − E[M_i/S]
network fractions = sum_i p_i · expected fractions_i
```

An unbonded share contributes `(1−beta, beta)`. The expectations are continuous percentages; exact integer issuance is tested separately. Bonded value is expressed as x, the multiple of what a group's hash share needs (share · W blocks of quota), so results at a given x are the same at every height; heights enter only through K(h) = W · price(h). The attached `model.py` evaluates the exact binomial distribution with SciPy and simulates least-used dispatch across a rolling ring, with 201,600 measured blocks and 20,160 warm-up slots per seed. Rates are normalized to S. One table uses a reference price of $0.25 per gMDS (29 November 2026); it is illustrative and used nowhere else. The entire console result is included in `model-results.txt`.

### 11.2 Capital requirement and parameter selection

K(h) = W · price(h) = phi(h) · ScheduledSupply(h) is the network capital that exactly covers the window. "Days" is K divided by network subsidy per day; it is also the stake any miner needs in days of its own output, whatever its share. "Flow" is the share of new issuance that must be newly locked to keep up. C-equivalent is the revision-1 cap with the same requirement, W · 128 gMDS / K.

Candidate, phi 2% → 5%:

| Height | S (gMDS) | ScheduledSupply (gMDS) | phi | K (gMDS) | C-equivalent | Days | Flow |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 530,000 | 0.5 | 527,800 | 2.00% | 10,556 | 244.5 | 15 | 8.0% |
| 594,800 | 0.5 | 560,200 | 2.37% | 13,276 | 194.4 | 18 | 8.8% |
| 659,600 | 0.5 | 592,600 | 2.74% | 16,236 | 158.9 | 23 | 9.5% |
| 1,051,199 | 0.5 | 788,400 | 4.97% | 39,222 | 65.8 | 54 | 14.0% |
| 1,055,600 | 0.25 | 789,500 | 5.00% | 39,475 | 65.4 | 110 | 5.0% |
| 1,576,800 | 0.125 | 919,800 | 5.00% | 45,990 | 56.1 | 256 | 5.0% |
| 2,102,400 | 0.0625 | 985,500 | 5.00% | 49,275 | 52.4 | 548 | 5.0% |
| 2,628,000 | 0.03125 | 1,018,350 | 5.00% | 50,918 | 50.7 | 1,132 | 5.0% |

For comparison, revision 1's C = 263 is a fixed 9,812 gMDS: 14, 27, 55 and 109 days of output at 659,600, 1,055,600, 1,576,800 and 2,102,400. The 10% cap proposed in review reaches 78,950 gMDS (C-equivalent 32.7, 219 days) at 1,055,600, 91,980 gMDS (511 days) at 1,576,800 and 98,550 gMDS (1,095 days) at 2,102,400. Its flow peaks at 33.9% of new issuance before the second halving and 58.1% after it, against 14.0% and 23.0% for the candidate.

At the end of the ramp the candidate requirement is 4.02x revision 1's (C-equivalent 65 against 263). Of that, 2.69x is phi ending at 5% where revision 1 amounted to 1.86% of supply at taper start, and 1.50x is supply growth since taper start. The ongoing part is phi of new issuance, 5% after the ramp. For any fixed phi, and for a fixed C, days of output roughly double with each halving, because the stake is held against a shrinking flow.

Actual locked capital exceeds K. A bond is usable from registration + W until unlock − MARGIN, so a miner that keeps capacity continuously holds, on average, K · T / (T − 14 − 30) for locks of T days: 1.32x for 180-day locks, 1.14x for 365-day, 1.06x for 730-day. A 90-day margin, as proposed in review, gives 2.37x, 1.40x and 1.17x; revision 1 (no margin at use) gives 1.08x, 1.04x and 1.02x.

Calibrate phi in days of output rather than in a currency. The carrying cost of a bond relative to the subsidy it unlocks is r · K · m / annual output, where r is the holder's required return and m the lock multiplier: the MDS price cancels. Against hardware, bond ÷ rig ≈ (stake in days of output) ÷ (rig cost in days of its own output), also free of price. At a 20%/yr cost of capital, revision 1 costs a fully bonded miner under 1% of its subsidy, which is why it does not change behaviour; the candidate costs 1.4% at full enforcement and 6.8% at the end of the ramp (Section 11.6).

Before release, select phi from a native Midstate survey of locked value and willingness to delegate, not from an ongoing consensus denominator. There is no future adjustment authority; changing phi later requires a new public consensus proposal.

### 11.3 Participation stress

92 equally sized, equally mining bonds holding x times K(h), at full activation:

| x | Miner | Never issued |
|---:|---:|---:|
| 0.10 | 10.0000% | 90.0000% |
| 0.25 | 25.0000% | 75.0000% |
| 0.50 | 50.0000% | 50.0000% |
| 0.75 | 74.9999% | 25.0001% |
| 0.90 | 89.8125% | 10.1875% |
| 1.00 | 97.3200% | 2.6800% |
| 1.10 | 99.7836% | 0.2164% |
| 1.20 | 99.9961% | 0.0039% |

Below x = 1 the subsidy shortfall is roughly proportional; above it, the remaining loss is variance. At full activation with zero mining bonds, all blocks can be unsigned and subsidy issuance is zero; fees are the only mining revenue. The network is syntactically live, not necessarily economically live. Do not activate on the assumption that this will be sustainable.

### 11.4 Dominant miner / community scenarios

Hypothetical fixed hash distribution: farm 80%, community 20%. The community is bonded at x = 1.2 on 20 bonds; the farm's bonds are split equally over 64 coins. None of these ownership or hash fractions is inferred from the two reported hashrates, which use different units. Shares exclude fees, rent, power and capital opportunity cost.

| Farm x | Network miner | Never issued | Farm share of S | Community share of S |
|---:|---:|---:|---:|---:|
| 0 (unbonded) | 19.9988% | 80.0012% | 0% | 19.9988% |
| 0.25 | 39.9988% | 60.0012% | 20.0000% | 19.9988% |
| 0.50 | 59.9988% | 40.0012% | 40.0000% | 19.9988% |
| 0.75 | 79.9988% | 20.0012% | 60.0000% | 19.9988% |
| 1.00 | 98.0016% | 1.9984% | 78.0028% | 19.9988% |
| 1.20 | 99.9974% | 0.0026% | 79.9986% | 19.9988% |

Community income from its own PoW does not depend on the farm's bonding. price(h) does not depend on registered capital, so the farm cannot depress it by registering or idling bonds, and with no dividends the farm gains nothing from anyone else's shortfall.

Farm capital at x = 1 on the candidate schedule, with 365-day locks and the 30-day margin (m = 1.137):

| Height | Nominal (gMDS) | Locked (gMDS) | Days of farm output | Locked at $0.25/gMDS |
|---:|---:|---:|---:|---:|
| 530,000 | 8,445 | 9,602 | 17 | $2,401 |
| 594,800 | 10,621 | 12,077 | 21 | $3,019 |
| 659,600 | 12,988 | 14,769 | 26 | $3,692 |
| 1,051,199 | 31,378 | 35,679 | 62 | $8,920 |
| 1,055,600 | 31,580 | 35,909 | 125 | $8,977 |
| 1,576,800 | 36,792 | 41,835 | 291 | $10,459 |

Revision 1 at C = 263 needed 7,936 gMDS once, about 14 days of farm output, after which the farm could sell all income. A farm with inventory meets the requirement from stock; a new entrant must buy or rent the same number of days of its expected output up front.

Adaptive stress: aggregate quota of 1.2 W split unevenly, with the farm (80% of hash) on 30 equal bonds and the community (20%) on 62. The iid model gives 59.1304% miner / 40.8696% never issued. Least-used dispatch across seeds 17, 42 and 91 gives 59.0368%, 59.1033% and 59.2450% miner. Ample aggregate capital does not ensure full mining efficiency if its allocation is uneven. Adaptive dispatch helps capacity scheduling but does not solve an actual shortage.

### 11.5 Window and rate sensitivity

Same capacity per day, window length varied, 92 equal bonds, iid:

| Nominal window | Miner share at x = 1.2 | Miner share at x = 1.0 |
|---|---:|---:|
| 1 day | 96.7201% | 89.9509% |
| 3 days | 99.3676% | 94.2175% |
| 7 days | 99.9253% | 96.2080% |
| 14 days | 99.9961% | 97.3200% |
| 30 days | ~100% | 98.1688% |

At the 14-day height window, halving or quadrupling block production per wall-clock day does not change the above conditional count distribution if hash shares stay fixed. A pure timestamp window of fixed 14 days would change expected subsidy from ~100% at half speed to 60.0000% at double speed and 30.0000% at quadruple speed in this model. A height-only window trades clock-time guarantees for stable issuance per block and bounded history. A network stall pauses quota aging; once block production resumes, old quota ages out normally and over-cap blocks remain valid throughout. price(h) also moves only with height, so a stall does not change it.

### 11.6 Rental pricing and capital cost

A bond of value B carries B / price(h) blocks per window. Fully used, it unlocks 365 · 1,440 · S / K(h) of subsidy per gMDS-year ("yield"). For an under-bonded miner that is the gross marginal value of the bond, before fees, power and the rent or opportunity cost of the capital. Carrying cost is r · m / yield, with m = 1.137 for 365-day locks.

| Height | Yield | Carrying cost at r = 10% | Carrying cost at r = 20% |
|---:|---:|---:|---:|
| 530,000 | 2,490% | 0.5% | 0.9% |
| 659,600 | 1,619% | 0.7% | 1.4% |
| 1,051,199 | 670% | 1.7% | 3.4% |
| 1,055,600 | 333% | 3.4% | 6.8% |
| 1,576,800 | 143% | 8.0% | 15.9% |
| 2,102,400 | 67% | 17.1% | 34.1% |
| 2,628,000 | 32% | 35.2% | 70.5% |

For an active miner, bonding costs at most about a third of the subsidy it unlocks through the fourth halving at r = 20%. With phi fixed at 5%, that reaches 70% by the fifth halving and exceeds the subsidy (143%) by the sixth; past that point rational miners stop bonding and the residual subsidy goes unissued. Section 15 lists a cap on K in days of output as an open choice.

A rational miner compares marginal income with rent, opportunity cost, risk, and the return from other mining activities. A bond owner compares rent with liquidity and alternative returns; a holder who would hold MDS anyway needs only an illiquidity premium. Rental transfers value; it does not generate issuance. A fully endogenous model needs farm inventory, power costs, market price and liquidity, distribution of bonds and actual network hash shares, which are unavailable here. The fixed-hash scenarios are not forecasts.

### 11.7 Concentration and manipulation

price(h) depends on height only, so there is no denominator to manipulate: registering, idling or splitting bonds cannot change another bond's capacity, and splitting never adds capacity. Without dividends, nobody earns income from other miners' shortfalls, and there is no dividend stream to compound into a larger capital share (revision 1's reinvestment analysis no longer applies).

Remaining levers: a miner can censor others' registrations in its own blocks, though not in others'; it can choose unsigned blocks to cut issuance, sacrificing all its subsidy at full activation; and it can mine at a loss. The requirement itself favours holders of inventory. The stake is the same number of days of output for every miner, but incumbents with accumulated MDS meet it from stock while new entrants must buy or rent, so a high phi is a barrier to entry as well as a stake. Model these strategies under realistic costs before ratification.

### 11.8 Activation ramps

The taper (beta, 530,000 → 659,600) and the phi ramp (530,000 → 1,055,600) start together. Suppose bonded value stays at 1.2 · K(530,000) = 12,667 gMDS, close to the census (97 × 128 = 12,416 gMDS), while the price rises. Then 92 equal bonds get:

| Height | beta | x, candidate | Miner, candidate | x, 10% cap | Miner, 10% cap |
|---:|---:|---:|---:|---:|---:|
| 530,000 | 0 | 1.20 | 100.0000% | 1.20 | 100.0000% |
| 562,400 | 0.25 | 1.07 | 99.8496% | 0.93 | 98.2092% |
| 594,800 | 0.50 | 0.95 | 97.2212% | 0.76 | 87.8594% |
| 627,200 | 0.75 | 0.86 | 89.4860% | 0.63 | 72.3704% |
| 659,600 | 1 | 0.78 | 78.0205% | 0.54 | 53.8076% |
| 800,000 | 1 | 0.54 | 53.9710% | 0.31 | 31.2814% |
| 1,055,600 | 1 | 0.32 | 32.0892% | 0.16 | 16.0446% |

Bonded capital has to grow 3.7x over the ramp at the candidate parameters (7.5x at a 10% cap), or the subsidy is not issued. For unbonded mining, the transition is instead `(1−beta, beta)`. The phase-in allows registration and rental markets to respond before meaningful tapering, but cannot ensure they do.

### 11.9 Minimum bond

The floor sets the smallest registrable coin and who is forced to over-bond. It does not set anyone's stake: with proportional quota, a miner with share s locks s · K(h) whatever the floor.

Floor in gMDS for several Q_MIN, and the smallest power-of-two coin that meets the candidate Q_MIN = 16:

| Height | price (gMDS/block) | Q_MIN = 4 | 8 | 16 | 32 | Smallest coin at 16 |
|---:|---:|---:|---:|---:|---:|---:|
| 460,000 | 0.4563 | 1.83 | 3.65 | 7.30 | 14.60 | 8 |
| 530,000 | 0.5236 | 2.09 | 4.19 | 8.38 | 16.76 | 16 |
| 594,800 | 0.6585 | 2.63 | 5.27 | 10.54 | 21.07 | 16 |
| 659,600 | 0.8053 | 3.22 | 6.44 | 12.89 | 25.77 | 16 |
| 1,051,200 | 1.9455 | 7.78 | 15.56 | 31.13 | 62.26 | 32 |
| 1,055,600 | 1.9581 | 7.83 | 15.66 | 31.33 | 62.66 | 32 |
| 1,576,800 | 2.2812 | 9.12 | 18.25 | 36.50 | 73.00 | 64 |

A solo miner holding one smallest coin is over-bonded below 0.152% of hash at 530,000, 0.099% at 659,600 and 0.081% at 1,055,600. Revision 1's fixed 128 gMDS floor binds below 1.213%, 0.788% and 0.324%. A 1 gMDS floor would carry 0.51 blocks of quota per window at 1,055,600, too little to mine one full-subsidy block, and would let registrations fill every operation slot for a day for 23,040 gMDS. Q_MIN = 16 corresponds to a solo miner finding about one block a day.

Small solo miners also pay a variance cost under r = min(1, c/n). To keep 97% of their subsidy they need quota of 2.14x their expected blocks at 0.01% of hash, 1.32x at 0.05% and 1.17x at 0.10%, against about 1.0x at 1% or more. Pools remove both effects: the operator holds bonds for the pool's share, and others can delegate theirs to the pool's mining root, as Midwimble pools already work.

### 11.10 Legacy bonds: extra quota or royalty

A grandfathered quota price was considered first: listed coins would keep price(530,000) for as long as they stay locked. If the list holds the 97 census bonds at 128 gMDS each, their capacity as a multiple of the window would be:

| Height | Neutral price | Frozen price |
|---:|---:|---:|
| 530,000 | 1.18 W | 1.18 W |
| 594,800 | 0.94 W | 1.18 W |
| 659,600 | 0.76 W | 1.18 W |
| 800,000 | 0.53 W | 1.18 W |
| 880,000 | 0.44 W | 1.18 W |

The coins are locked whatever their owners do, so delegating them costs nothing. With frozen-price capacity above 1.0 W, owners would undercut each other towards zero rent. The largest miner would then get almost free capacity, and the capital requirement would not bind on anyone until the listed coins expired: the edge would go mostly to the farm. At the neutral price, listed capacity falls below the network's need from about 575,000, which is when it can command rent.

The royalty pays listed holders directly, at a rate nothing else depends on:

| | S = 0.5 gMDS | S = 0.25 gMDS |
|---|---:|---:|
| Royalty pot per day | 11.25 gMDS | 5.62 gMDS |
| Per 128 gMDS listed bond per day (97-bond list) | 0.1160 gMDS | 0.0580 gMDS |
| Per year, as a share of the bond (97-bond list) | 33.1% | 16.5% |
| Per 128 gMDS listed bond per day (v7.0.0 list: 24 entries, 3,328 gMDS) | 0.4327 gMDS | — |
| Per year, as a share of the bond (v7.0.0 list) | 123.4% | — |

Every lock on the v7.0.0 list ends before S falls to 0.25 gMDS.

Lifetime royalty of a 128 gMDS listed bond registered by 530,000, up to its royalty end `until` (the same height at which its mining eligibility ends):

| Royalty end (until) | Royalty, 97-bond list (gMDS) | Share of the bond | Royalty, v7.0.0 list (gMDS) | Share of the bond |
|---:|---:|---:|---:|---:|
| 600,000 | 5.64 | 4.40% | 21.03 | 16.43% |
| 656,800 | 10.21 | 7.98% | 38.10 | 29.77% |
| 700,000 | 13.69 | 10.70% | 51.08 | 39.91% |
| 800,000 | 21.75 | 16.99% | 81.13 | 63.38% |
| 887,000 | 28.75 | 22.46% | 107.27 | 83.81% |

The reward therefore grows with the lock a holder already committed to. A rate of 1/32 doubles these figures (66.1% a year at S = 0.5); 1/128 halves them (16.5%).

The game checks were simulated over heights 530,000 to 887,000:

- **Proportional picks.** With 97 entries of unequal value, every entry's picks are within 0.05% of its value share. In each 20,160-block window, each of 97 equal entries is picked 206 to 210 times (207.8 expected).
- **Independent income.** Picks depend only on the list and the height, so registering a random quarter, half or nine-tenths of the entries changes nothing for those that register. The royalty is paid on 26.6%, 46.0% and 87.1% of blocks and never issued on the rest; producers owe the same either way.
- **No reason to under-mine.** Over 4,097 sampled values of M, the producer's share max(0, M − S/64) never falls as M rises.

## 12. Activation and rollout

Proposed fixed heights, chosen to put Stage A about six weeks after release. Heights are authoritative; wall-clock intervals below assume 60-second blocks. At release, on 2026-11-30, the public node's tip was 400,965: 59,035 blocks, about 41 days, before Stage A.

| Height | Event | Time from previous milestone |
|---:|---|---|
| 400,000 | Existing coinbase maturity fork (not changed by this MIP) | — |
| 460,000 | Stage A: hard fork; registration, delegation, seals and the bond commitment enabled; original subsidy retained; commit-weight cap lowered to 1/64 | ~41.7 days |
| 480,160 | Earliest eligibility for bonds registered at Stage A | 14 days |
| 525,600 | Existing first scheduled halving (not changed by this MIP) | ~31.6 days |
| 530,000 | Stage B: taper, phi ramp and legacy royalty start; beta = 0 at this height, first reduction possible at next height | ~3.1 days |
| 594,800 | 50% taper | 45 days |
| 659,600 | Stage C: full taper | 45 days |
| 1,051,200 | Existing second scheduled halving (not changed by this MIP) | ~271.9 days |
| 1,055,600 | phi reaches 5% and stays there | ~3.1 days |

The legacy snapshot is Midstate block 398,337 and Midwimble block 63,498; the captured bonds (`docs/MIPs/legacy_capture.json`), the generated `src/core/legacy_bonds.rs` and its SHA-256 ship with v7.0.0 (Section 7A). Listed holders can register with a payout address from Stage A; the royalty starts at Stage B, 70,000 blocks (about 49 days) later. Between Stage A and B, track valid bonded blocks for quota history while maintaining full scheduled subsidy. Unbonded blocks remain valid at every stage. Stage A changes the block format (every block ends with a seal) even though the reward is unchanged, so **460,000 is the actual hard-fork height**, not 530,000. Testnet uses smaller constants under the `fast-mining` feature (registration 60, taper 100, full 160, window 32, margin 16, ramp 400), as it already does for existing activations; production builds never use them.

Release gate (off-chain engineering and community process, never a local consensus switch):

- Pin a source revision, merge all consensus, snapshot, mining and supply changes, and run legacy/full replay plus independent cross-implementation vectors.
- Public testnet with at least one complete scaled window, taper and phi ramp, eligibility end, adversarial and reorg cases; run an additional realistic-length window in a fast replay harness. Exercise merged mining compatibility separately.
- Obtain a native survey of locked value and signed willingness to delegate, distribution by miner, actual unbonded mining share, and market rental offers. Target registered, mining-ready value of at least 1.2 · K(530,000) = 12,667 gMDS at Stage B and a credible path to 1.1 · K(h) through the ramp (17,860 gMDS at 659,600; 43,423 gMDS at 1,055,600), with no major miner unintentionally stranded. Check allocation, not just aggregate.
- All major miners/pools, node operators, exchanges, explorers and wallet/template clients should confirm upgrade readiness. No assumed hashpower endorsement based on the 92 MDW bonds. Allow at least 30 days of public binary availability and operational testing before Stage A; if current tip or readiness precludes that, move the whole schedule in a coordinated release before activation. Pools must run the new `midstate pool` (it finds its Midwimble merge commitment in the template the node returns, which may now hold royalty outputs); Midwimble needs no release. Never make block validity depend on a node's subjective readiness, API uptime, observed hash rate or wall clock.
- Between A and B, publish registered and mining-ready value against the price(h) schedule, actual quota distribution, signed versus unsigned blocks, taper counterfactuals, projected subsidy budget, rental availability, and MSS leaf usage. If the release gates fail, coordinate a new network upgrade before taper begins; do not add an admin freeze key or hidden emergency subsidy toggle. A change after the Stage A fork must preserve a single deterministic schedule.

No new checkpoint or consensus vote is required by the design itself. Users must upgrade before Stage A. Old nodes reject new commitments and/or coinbase amounts and may remain on a separate chain.

## 13. Implementation

The implementation applies on top of revision 3 of this folder (`edde915` with `bonded-pow-rev2.patch`, `01-arithmetic.patch` and `bonded-pow-rev3.patch`). It changes no existing rule below Stage A and no existing encoding. The revision 5 cap applies on top of the implementation and the follow-up patches.

| Path | What it does |
|---|---|
| `src/core/bonded_pow.rs` | The arithmetic: price, floor, eligibility, split, royalty, pick (unchanged rules; new heights; `phi_ppm` for display) |
| `src/core/legacy_bonds.rs` (new) | The legacy list, generated for v7.0.0 by `legacy_snapshot.py` from `docs/MIPs/legacy_capture.json` |
| `docs/MIPs/legacy_capture.py`, `legacy_capture.json` (new) | Finds the two snapshot blocks and saves the bond set they fix, with the raw responses (Section 7A) |
| `src/core/bonds.rs` (new) | Bond transactions and digests, `BondState` (records, ring, never-issued counter, root), `scan_block`, `prepare`, `check_coinbase`, `verify_seal`, template helpers |
| `src/core/types.rs` | `Transaction::Bond` (variant 3) with the derived binary encoding and the JSON fold alias; `Batch::header()` folds bond transactions; `State.bonds` |
| `src/core/state.rs` | Section 9 in `apply_batch_internal`, on every apply path; `block_weight`, the weight a block adds to depth, with the 1/64 commit-weight cap from Stage A (`COMMIT_WEIGHT_CAP_V2_*` in `types.rs`) |
| `src/core/transaction.rs`, `src/mempool.rs` | Bond transactions fold into the midstate and never enter the mempool |
| `src/storage.rs`, `src/storage/*.rs` | State migration (V5 fallback), bond signatures in the MSS leaf index, never-issued in the rich-list index, indexes skip bond transactions |
| `src/bond_node.rs` (new) | The mining key file (leaf reserved on disk before each signature), the bond operation pool, the bond tail every template ends with |
| `src/node.rs` | Templates for the node's miner, `/block_template` and the light protocol; signing solved blocks after checking their work; relay and pool upkeep; a running node takes a new mining key (`NodeHandle::load_bond_key`) |
| `src/mining.rs`, `src/pool.rs` | Coinbases for a given total; the pool finds its merge commitment in the returned template |
| `src/rpc/bonds.rs` (new), `src/rpc/*.rs` | `GET /bond_params`, `GET /bonds`, `GET /bond_queue`, `GET /bond/:id`, `GET /bond_block/:height` (a block's seal, operations, subsidy and royalty outputs), `GET /legacy_bond/:id`, `POST /bond/submit`; template fields (`scheduled_reward`, `royalty`, `unissued`, `mining_bond`); supply with `scheduled` and `never_issued`; `/mss_state` counts queued bond signatures; `/batch` serves bond signatures as their sizes |
| `src/rpc/explorer.html` | Bond seals, registrations and delegations on block and transaction pages, the subsidy each block took and the royalty it paid, a Bonds page, a page per bond, and queued operations on the Pending page |
| `src/wallet/bonds.rs` (new), `src/main.rs` | Owner keys (the desktop wallet's derivation), the desktop wallet's bond book, `wallet bond-register`, `wallet bond-delegate`, `wallet bond-list`, `midstate bond-key new/show`, `midstate bonds`, `midstate node --bond-key` |
| `crates/walletd` | Registration and delegation of the desktop wallet's bonds, signed as the CLI signs them and queued with the embedded node; where each bond stands with Midstate, its quota and its royalty; the node's mining key (`mining_key.rs`: made in the background, loaded into the running node, never overwritten); a test that its owner-key derivation equals the node crate's |
| `apps/desktop` | The Bonds tab: bonded mining's phase, this computer's mining key, and on each bond card its Midstate registration, delegation (this computer, another key or nobody) and royalty |
| `wasm-wallet` | `bondedpow.js`: the digests an owner signs, checked against vectors the Rust tests pin, and the operations as `/bond/submit` reads them; registration and delegation on the classic page's bond cards, signed with the bond's owner key in the browser |

**Operating it.** A miner makes a key (`midstate bond-key new --out mining.key`) and runs `midstate node --mine --bond-key mining.key`, or serves a pool from that node. A bond owner registers each bond from the wallet that holds its owner key: `midstate wallet bond-register --bond <coin id> --mining-root <key root>` reads the bond's terms from the desktop wallet's bond book beside the wallet file, derives its owner key from the recovery phrase (or uses one of the wallet's MSS trees), takes the first leaf no record has used, saves that leaf as used, and submits the registration. A listed bond gets a reusable MSS payout address unless one is given. `wallet bond-delegate` moves a bond to another key or to none. Owner trees made by the desktop wallet have 16 leaves: a registration, the unbond and up to 14 delegations.

**Tests.** Unit tests cover the arithmetic and its vectors, the transactions, state, root, shape rules, payout, coinbase placement, signatures, encodings and the Midwimble fold alias, storage migration and leaf indexing, the key file and the wallet book. Fast-mining integration tests run chains through `apply_batch` across every activation height: registration, maturity, signed and unsigned bonded blocks, a tampered or foreign signature, a wrong root, the taper, the royalty to a registered listed bond and its absence for an unregistered one, a missing royalty output, delegation, over-quota blocks and the window forgetting them, and the supply identity `issued + never_issued = cumulative_reward(h)` at every step.

### 13.1 Required exact arithmetic vectors (base MDS)

Asserted by `bonded_pow.rs` and reproduced by `model.py`. Legacy royalty vectors are at the end of this section. Pick and royalty-end vectors use fixed example heights; they do not depend on the schedule.

Quota price and floor:

| Height | price(h) | Q_MIN · price(h) | Smallest registrable coin |
|---:|---:|---:|---:|
| 460,000 | 490,001,230 | 7,840,019,680 | 2^33 |
| 530,000 | 562,223,150 | 8,995,570,400 | 2^34 |
| 594,800 | 707,091,619 | 11,313,465,904 | 2^34 |
| 659,600 | 864,725,219 | 13,835,603,504 | 2^34 |
| 1,051,200 | 2,089,003,067 | 33,424,049,072 | 2^35 |
| 1,055,600 | 2,102,478,101 | 33,639,649,616 | 2^35 |
| 1,576,800 | 2,449,473,536 | 39,191,576,576 | 2^36 |

price(0) = 1. A 2^34 (16 gMDS) bond covers 19 blocks at 659,600 and 24 at 594,800. Splits with that bond, S = 536,870,912 unless stated:

| Height | n | M | U |
|---:|---:|---:|---:|
| 659,600 | 1 | 536,870,912 | 0 |
| 659,600 | 19 | 536,870,912 | 0 |
| 659,600 | 20 | 533,312,307 | 3,558,605 |
| 659,600 | 38 | 280,690,688 | 256,180,224 |
| 659,600 | 76 | 140,345,344 | 396,525,568 |
| 659,600 | 20,160 | 529,079 | 536,341,833 |
| 659,600, S = 2^30 | 38 | 561,381,376 | 512,360,448 |
| 594,800 | 48 | 404,311,471 | 132,559,441 |
| 529,999 | 20,160 | 536,870,912 | 0 |
| 659,600, S = 7 | 3 | 7 | 0 |

Unbonded: 529,999 and 530,000 give M = S; 594,800 gives 268,435,456 / 268,435,456; 659,600 gives 0 / S. A 1-base-unit bond at S = 1 and n = 20,160 gives 0 / 1.

Reject n = 0, n > W, a bond value of 0 or not a power of two, and S > 2^30. Lifecycle: a bond registered at 500,000 and unlocking at 700,000 is eligible from 520,160 through 656,799, and not at 520,159 or 656,800. Registration at 500,000 needs an unlock height above 563,360; a 2^33 coin registers at 500,000 but not at 550,000; nothing registers before 460,000. At h = W, prior p = 0 is excluded and p = 1 included. Randomized: M + U = S; M is non-increasing in n and non-decreasing in B; unbonded M <= bonded M; full subsidy whenever n · price(h) <= B after Hf; price is non-decreasing in h, including at every halving and at both ramp ends; splitting a value never adds capacity and loses at most one block.

Legacy royalty, with S = 536,870,912: R = 0 at 529,999; 8,388,608 at 530,000 with M = S; 5,000,000 when M = 5,000,000; 0 when M = 0; 16,777,216 when S = M = 2^30. `legacy_pick` over values [2^37, 2^37, 2^38, 2^39] picks entries 0, 3, 1, 3 at heights 0 to 3; 3, 2, 3, 3 at heights 550,000 to 550,003; 3 at 679,600 and 1,000,000; and 2 at 2^64 − 1. Over heights 550,000 to 1,549,999 the four entries are picked 125,000, 124,999, 250,000 and 500,001 times. An empty list, a zero total or a total of 2^64 or more picks nothing. With royalty ends [600,000, 887,000, 550,001, 700,000] for the same four entries, `royalty_owed` gives nothing at 529,999, entry 3 at 550,000, nothing at 550,001 (entry 2's end), entry 3 at 679,600 and nothing at 1,000,000 (entry 3's end). Randomized: R <= M, R <= S/64, and the producer's share never falls as M rises.

## 14. Security analysis and required tests

| Threat | Rule / test |
|---|---|
| Capacity dilution or inflation by others | price(h) depends on height only. Insert 1,000 idle or newly active bonds; existing bond capacity unchanged. |
| Bond splitting/rounding | Exact integer comparison n · price(h) <= B; splitting value never adds capacity; compare adaptive dispatch advantages. |
| Price schedule | Non-decreasing in height across halvings and ramp ends; matches vectors; no u128 overflow at any u64 height. |
| Floor | Registration below Q_MIN · price(h) rejected at the exact boundary; the floor is not re-checked at use. |
| Delegation rotation | Same bond ID retains count; rotate keys mid-window and reorg. |
| Collateral recycling | Registration maturity W; test boundary h−W, eligibility end at unlock − MARGIN, and fresh re-lock. |
| Cheap weight from Commits | From Stage A a block's commit bonus is at most 1/64 of its Proof-of-Work (`block_weight`), so a fork that always maxes it out needs 64/129 ≈ 49.6% of the hashpower; test the cap on both sides of Stage A and that a Commit still breaks a same-parent tie. |
| Selling straight after use | Eligibility ends MARGIN blocks before unlock: no bond can authorize a block within 30 days of becoming spendable. |
| Invalid proof or wrong script | Recompute coin ID and canonical compiler output; reject nonexistent coin, bad opening, early spend and duplicate registration. |
| Signature replay | Domain/network/coin/sequence binding; post-PoW signature binds exact candidate, parent and work. Replay against another parent, bond or nonce fails. |
| WOTS leaf reuse | Dedicated signer state, persistent reservation before release, crash and restore tests, concurrent pool tests. No reliance on local oracle for consensus. |
| Oversized input / signature DoS | Bound operation count, byte length, signature path length and coinbase output count before expensive hashing. Test a large eligibility-end bucket. |
| Unbonded and over-cap blocks | Both valid if correctly paid; unchanged existing chain weight. Explicitly reject pretending invalid authorization is unsigned. |
| Timestamp abuse | Quota and price independent of timestamp. Preserve existing timestamp/ASERT validation. |
| Zero eligible bonds | Fee-only after ramp, valid blocks; test recovery through subsequent registration. |
| Miner censorship | Standard relay of bond operations cannot compel majority inclusion. Review optional future inclusion commitments, not arbitrary mempool visibility rules. |
| Midwimble compatibility | `state_root` keeps its formula; bond transactions carry a `Commit` fold alias in JSON; royalty outputs never take the coinbase's first or last place in templates. Tests check the alias against Midwimble's parsing rule and the placement. |
| Deep reorg / pruned sync | Recompute bond state, monetary counters and ring on competing branches. Test restarts and snapshot migration crossing each activation boundary. |
| Pool template mismatch | External/solo/Stratum/WASM paths produce identical accepted roots; verify stale templates, unsigned fallback, signature challenge. |
| Historical replay | Reproduce original header hashes, supply and state below Stage A. Verify all existing fork activations remain intact. |
| Royalty steering | The pick depends on height only; check the vectors; no input from hashes, timestamps or producers. |
| Royalty theft or redirection | Exact royalty suffix to the owner-signed payout address; payout fixed for the record's life; unlisted coins cannot set one. |
| Legacy list integrity | Anyone can rebuild the list from the published `/bonds` capture and compare the SHA-256; every entry must still pass Midstate registration. |
| Royalty avoidance | The producer's share max(0, M − S/64) is non-decreasing in M; whether a royalty is owed depends on height and the list only; unbonded blocks owe it too. |
| Registration censorship for gain | An owed royalty that cannot be paid is never issued, so a producer keeps nothing by excluding listed registrations. |
| Supply index | Compare scheduled ceiling, actual issuance, never-issued and UTXO totals on randomized and real replay; actual + never-issued = cumulative_reward(h). |
| Hashpower exit / low difficulty | Simulate abrupt farm departure and ASERT response, changing fees, mining costs, orphan rates and majority attacks. Not covered by stationary model. |

A miner can still dominate chain selection with enough work, regardless of being bonded, and can choose to mine at a loss. Bonded PoW here is not an additional Sybil-resistance or majority-attack guarantee. Liveness is guaranteed only in the narrow sense that no eligible bond or quota is required for block validity. It does not guarantee that fees will attract miners. Lower subsidy can weaken security and deepen censorship risk.

## 15. Open implementation issues and ratification checklist

Blocking consensus decisions before mainnet: choose phi(h), Q_MIN, MARGIN and confirm the height schedule against the live tip; choose the royalty rate and capture the legacy snapshot and list; decide whether K should be capped at a number of days of output after the ramp (with phi fixed, the stake roughly doubles in days with each halving and bonding stops paying around the sixth; a cap would let K step down at halvings once it binds); benchmark worst-case state changes on mainnet-sized state; run the fast-mining lifecycle on a public testnet with real pools and merged mining.

Implementation follow-ups that are not consensus: Stratum-side bond selection for pools that sign with more than one key.

MDW holders are not rewarded. MDW amounts are Pedersen commitments on Ristretto255 and Midwimble keys are Schnorr over Ristretto, so balances are not public, and ownership cannot be proven to Midstate without elliptic-curve verification, which this MIP keeps out of consensus. A list built from holders' voluntary off-chain disclosures would rest on whoever checked them, so it is not proposed; rewarding MDW holders belongs in Midwimble's own rules. A rollover operation could let a listed holder carry an entry to a new lock when the old one expires; it is not proposed, to keep the list closed and the royalty bounded.

The existing rental compiler is useful, but v1 owner-revocable delegation is not a trustless term lease. With no dividends, rent is the only income a passive bond can earn, apart from the legacy royalty for listed coins, so the holder side of the market depends on a lease a renter can rely on. A robust covenant that guarantees delegation for the agreed period requires a separate contract specification or an explicit consensus constraint. Do not market the market as noncustodial and enforceable until that exists.

Censorship resistance, rational mining/difficulty feedback, ownership concentration and real collateral inventory remain unmodelled or partially modelled. The reference code tests arithmetic only; it is not a consensus implementation, security audit or an endorsement of the candidate heights. The project must ratify changes to monetary policy in public before activation.

## 16. Reproducibility and source references

Files accompanying this MIP:

```sh
python3 -m pip install numpy scipy
python3 model.py > model-results.txt
# Standalone reference module, built from the crate's (with copies of the two
# schedule functions and the legacy list inlined):
python3 make_standalone.py ../../src/core/bonded_pow.rs ../../src/core/types.rs \
    ../../src/core/legacy_bonds.rs bonded_pow.rs
rustc --edition=2021 --test bonded_pow.rs -o bonded_pow_tests
./bonded_pow_tests
# The implementation, at production and at fast-mining heights:
cargo test -p midstate --lib --no-default-features --locked
cargo test -p midstate --lib --no-default-features --features fast-mining --locked
# At release: the legacy list, from Midwimble's /bonds saved at the snapshot
python3 legacy_snapshot.py bonds.json --midstate-height <H0> --midwimble-height <M0> \
    > ../../src/core/legacy_bonds.rs
```

Results actually run for this revision: `model.py` (20,000 randomized subsidy invariant cases, price monotonicity across 40 eras, 5,000 split-capacity cases, the binomial tables, three 201,600-block adaptive simulations and the Section 11.10 royalty simulations; output in `model-results.txt`); the standalone `bonded_pow.rs` with rustc 1.97.0 (15 tests pass); the library's full test suite with `--features fast-mining` (791 pass, among them the bonded-chain and bonded-node tests of Section 13) and without it at production heights, where all 506 tests that finished in the time available passed and none failed (the rest are node sync and reorg tests that mine at production difficulty for hours, and pass in the fast-mining run); `walletd` type-checks with all targets, devnet included, and its owner-key test passes; `legacy_snapshot.py` on a synthetic `/bonds` capture, its output compiled into the standalone module with the tests passing; and a fast-mining devnet driven only through the node and the CLI: rewards imported into a wallet, a bond coin funded with `wallet send` to a bond script address, registered with `wallet bond-register` and delegated to a `bond-key` root, sixteen bonded blocks mined and signed until the key ran out, `wallet bond-delegate` to a new key (taking the owner key's next leaf from the chain's index), bonded mining resumed under the new delegation, and `scheduled − never_issued = issued` throughout. The real legacy list is not built here: it needs the Midwimble capture at the snapshot. Live RPC verification is not claimed.

Primary source references, pinned to `edde915`:

- [Midstate repository and README](https://github.com/ciphernom/midstate/tree/edde915f3b9a045fba48aea03fb815f3994c8c3c) — chain behavior, supply endpoints, denominated coins, mining and wallet interface.
- [core/types.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/core/types.rs) — coin ID, State, Batch, 216-byte header, header hashing, activations, reward schedule (`block_reward`, `cumulative_reward`) and resource limits.
- [core/state.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/core/state.rs) — apply_batch variants, transaction fees, exact coinbase, roots, existing depth calculation and ASERT.
- [core/script.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/core/script.rs) — compile_mining_bond, native height lock and rental covenant.
- [core/rental.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/core/rental.rs) — existing rental offer flow.
- [core/mss.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/core/mss.rs) — stateful signatures, signature encoding and verification.
- [node.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/node.rs), [mining.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/mining.rs), [rpc/types.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/rpc/types.rs) — local/external template construction and coinbase generation.
- [rpc/handlers.rs](https://github.com/ciphernom/midstate/blob/edde915f3b9a045fba48aea03fb815f3994c8c3c/src/rpc/handlers.rs) — supply report and its verification.
- [Public explorer](https://rpc.cypherpunk.gold/) — tip 400,965 on 2026-11-30, when the legacy list was captured.

**Design principle:** Work earns subsidy. Locked MDS determines how efficiently it is earned, at a price that rises with supply. Withheld subsidy is never issued. No external cryptographic assumption is imported.
