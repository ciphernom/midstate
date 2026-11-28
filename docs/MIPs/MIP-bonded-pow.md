# MIP-XXXX: Bonded Proof of Work with Capped Dual-Taper Emissions

| Field | Value |
|---|---|
| Status | Draft for public review; not ratified |
| Type | Consensus hard fork (monetary policy and authenticated state) |
| Target | Midstate mainnet; testnet first |
| Source baseline | Public `ciphernom/midstate` main, reviewed 29 November 2026; commit listing shows `95fb4ed` (v6.7.0 release notes). Not a pinned checkout. |
| Candidate registration height | 480,000 |
| Candidate taper start | 550,000 |
| Candidate full enforcement | 679,600 |
| Dependencies | Native MDS, existing BLAKE3/WOTS/MSS and script rules only |

## 1. Abstract

Introduce native MDS mining bonds. A valid block may be bonded or unbonded. A mature bond supplies a rolling mining quota proportional to its locked value. The scheduled subsidy is reduced when that quota is exceeded, and a capped portion of the reduction is allocated to all eligible bonds. The balance is never issued. Transaction fees are untouched. Unbonded blocks transition to fee-only mining and do not generate dividends. Bonding does not change existing proof of work, difficulty, finality or chain selection rules.

This is an economic consensus upgrade, not a PoS voting or slashing system. All eligibility and authorization are native to Midstate. Midwimble, MDW, external checkpoints, exchange prices, bridges, and elliptic-curve verification are explicitly outside the consensus rules.

## 2. Rationale and goals

A miner can presently sell its entire subsidy without maintaining any locked capital. Bonded PoW gives miners a reason to retain MDS or pay its holders for access to locked capital. Existing standard bond scripts can be recognized unchanged. Capital holders may earn market rent and conditional dividends; no treasury or discretionary issuer is necessary.

The reported ecosystem census is 97 registered bonds, 92 active. This is a design input supplied by the proposer, not a chain-verified balance distribution. It says nothing about who will delegate to Midstate, bond sizes, distinct owners, or the farm's actual share of hashpower. No census is imported into validation.

The goal is to make sustained selling of all mining income less attractive, not to prohibit sales or guarantee a price. A well-capitalized farm can buy or lock enough MDS once and then sell future income. A farm can also collect dividends on its own bonds. The mechanism creates a capital stock requirement, not an ongoing mandatory buyback. There is no human-versus-bot test.

Non-goals: preferential consensus treatment for MDW holders, forced reduction of a specific miner's hashpower, strict subsidy guarantee, mandatory rental, and any new validator voting rights. No MDS issuance above the pre-existing schedule, including its perpetual one-base-unit tail, is authorized.

## 3. Existing implementation and upgrade scope

The current source has the following relevant properties (see source references at the end):

- `core/types.rs::block_reward(height)` defines scheduled issuance, with a first halving at 525,600 and a minimum reward of one base MDS. Do not change this function's schedule. It is a ceiling, not a fixed finite lifetime cap because of the tail.
- `core/state.rs::apply_batch_internal` sums transaction fees and requires exact coinbase value. All coinbase denominations must be powers of two. It reconstructs the state root and verifies PoW against `compute_header_hash`.
- `BatchHeader` is a fixed 216-byte saved record. Its mining hash commits to the parent hash, transaction midstate, state root, timestamp and target. Preserve this record format and the hash function; commit new data through `state_root`.
- `State` holds hash-only coin membership. The coin identifier commits to script address, value and salt. A historical coin birth height is not generally recoverable from the current UTXO root alone.
- Existing chain depth includes a transaction-commit work bonus under the current rules. This MIP preserves that bonus and other existing fork-choice/finality rules. "Full work" means no bond-dependent discount, not removal of existing commit work.
- `core/script.rs::compile_mining_bond` and the rental module provide the canonical existing bond template. No VM opcode change is necessary for recognition. Existing rentals authorize a mining identifier for another use; native mining delegation requires an explicit new authorization contract or wallet flow.
- The currently documented Walk fork is 371,500, coinbase maturity activation is 400,000, and the first halving is 525,600. Separate taper activation from the halving.

This requires a hard fork: exact coinbase validation and the state-root formula change. A software-only policy change, a covenant alone, or a modification to `block_reward()` is insufficient.

## 4. Proposed parameters

| Parameter | Candidate |
|---|---:|
| Standard bond and minimum registered value | 128 gMDS = 137,438,953,472 base MDS |
| Standard quota C | 263 blocks |
| Window W | 20,160 block slots (nominal 14 days) |
| Registration maturity | W blocks |
| Minimum remaining lock at registration | 43,200 blocks (nominal 30 days) |
| Redistribution cap alpha | 1/2 of withheld amount |
| Absolute dividend ceiling | 1/4 of scheduled subsidy per block |
| Transition length L | 129,600 blocks (nominal 90 days) |
| Bond weight | Face value in base MDS |
| Slashing | None |
| Fee distribution | 100% to block producer |
| Proposed sidecar bounds | <= 16 operations/block; <= 32 KiB encoded sidecar including signatures; <= 16 claim operations/block; all existing block/network limits still apply |
| Suggested active dividend claim threshold | 1 mMDS (2^20 base MDS); any positive whole-unit balance claimable after expiry |

**Change from the earlier draft:** use a height-only window for the initial implementation rather than a dual timestamp-and-height window. A fixed count of block slots is sufficient because quota is an allocation of scheduled block issuance. It removes direct timestamp control over quota, makes the retained history exactly bounded, and avoids subsidy collapse when the network produces blocks faster than target. Calendar durations are nominal. If wall-clock aging is an explicit policy objective, it is a separate variant requiring retention bounds and additional tests; do not mix the rules at activation.

Values above are testnet candidates. A cap of 263 is conservative for the mining budget, not necessarily strong enough to materially affect a dominant farm. Section 11 quantifies alternatives.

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

Parse bounded push lengths, decode height as canonical minimal LE, reconstruct using `compile_mining_bond` and require byte equality. Do not interpret the opaque identifier cryptographically. Use the existing timelock semantics: spending is allowed at height `unlock_height`, so eligibility ends **before** that height.

Registration provides the script fields, amount, salt, owner authorization, a fixed dividend payout address and initial dedicated MSS mining root (or no delegate). Reconstruct `coin_id = compute_coin_id(hash(script), value, salt)` and check live membership; the full node already maintains its accumulator. Do not trust a client-provided creation height. Only positive standard, power-of-two UTXOs of at least the minimum value qualify. No state-thread outputs qualify. A coin may have exactly one current registration. Check coinbase maturity if applicable. Registration must not register a coin spent in the same block or created by that block's coinbase.

All bonds, including pre-existing ones, mature W blocks after their registration. This deliberate departure from the earlier historical-age exception is simpler and prevents an unverifiable age claim against a hash-only UTXO. Stage A provides ample notice. An owner authorizes the registration with the actual script owner key using the supported native signature format. Recommend MSS owners; a legacy single-use WOTS owner must not sign a second message to spend principal later. For a WOTS-only owner, reject registration unless a new separately reviewed mechanism safely supports it; otherwise the owner must create a fresh MSS-controlled bond through normal spending at expiry.

Registration requires `unlock_height >= registration_height + MIN_LOCK`. Let `eligible_from = registration_height + W`. At each candidate height h, a registered live coin is eligible iff `eligible_from <= h < unlock_height`. The minimum remaining lock is checked at registration, not repeatedly (otherwise expiry would unexpectedly move earlier).

### 5.2 Authorization operations

Proposed versioned sidecar operations, not new VM instructions:

```text
Register(coin opening, payout_address, mining_root?, delegate_until, owner_sig)
Delegate(bond_id, next_sequence, new_mining_root?, delegate_until, owner_sig)
Claim(bond_id, next_claim_sequence)
```

An absent mining root means no authorized miner; the bond can still receive dividends. A delegation is effective from the next block, never retroactively. Only the owner may change it; in a rental product, the owner can revoke unless a later covenant explicitly enforces a lease. The first release should call revocable delegation what it is, not promise trustless enforceable rental. A new optional rental covenant can create a bond whose authorization is irrevocable for a specified lease; it is separate work and must not hand the renter the principal spending key.

All owner messages commit to network magic, protocol/version and op tag, coin ID, sequence, new root, expiry and payout address as applicable; use canonical, length-delimited encoding and distinct domain separators for registration and delegation. `delegate_until <= unlock_height`, and h must be less than delegate_until for mining. Require a fresh strictly increasing sequence. Registration cannot repeat while the same coin is registered. Use domain-separated MSS verification and one-time leaf allocation coordinated with wallet spending. Never use a local spent-key oracle as a consensus dependency. The existing code comments explicitly warn about that failure mode.

A block either declares no authorization or supplies one bond ID, delegation sequence and MSS signature. The descriptor is committed before mining; after finding work, sign a domain-separated digest of network, height, parent, bond ID, delegation sequence, mining hash, nonce and final work hash. No signing circularity: the post-PoW signature is excluded from the PoW input. Canonical signature encoding is required; reject malformed or invalid *present* authorization rather than silently downgrade to unsigned. An unsigned block is always permitted. The signature does not control ownership or the destination of mining proceeds.

Dedicated mining trees may be rotated before exhaustion. A height-16 tree has 65,536 leaves, around 45.5 days at 100% of 1,440 accepted blocks/day before stale attempts. Choose height and renewal threshold from signing throughput, including orphaned winners; height-18 provides 262,144 leaves at greater generation cost. Persist allocation before any signature leaves the signer; never clone signing state across pool workers or restore stale state. Only actual network-valid PoW candidates need signatures, not pool shares. The pool coordinator can sign once per completed candidate. Use authenticated monitoring for remaining leaves; signing failure may fall back to unsigned mining with the correct lower-subsidy template, requiring fresh PoW.

## 6. Rolling quota and lifecycle

For a bond with value B in base MDS, define rational capacity:

```text
c(B) = C * B / UNIT
```

Do not round quota up per bond. Since standard denominations are powers of two and at least UNIT, c is integral in this initial design; retaining rational arithmetic makes the rule robust to later denomination changes. The denominator is fixed. Passive or newly active bonds cannot reduce another bond's capacity.

For candidate height h, let `n = 1 + count(bond_id, p where h-W < p < h)`. The candidate is included, hence `1 <= n <= W`. Include one authenticated bond per block, never multiple. An unbonded block advances the window by one slot but increments no bond. Per-bond counts are derived from a single canonical ring of the previous W-1 slots, stored as `(height, optional bond_id)` or an implicit-height equivalent. Evict the oldest slot before counting, append the candidate on commit. The expiry boundary is exact: a prior block at h-W does not count.

Track counts by coin ID, not owner, script address, miner identity or delegation key. Registering a second delegation cannot reset n. Capacity is additive in capital; distributing hashpower across more independently locked coins can improve variance or quota scheduling but does not produce extra nominal capacity. Re-locking principal into a new coin requires W new registration blocks, ensuring old uses age out. Do not transfer quota or accumulated counts to replacement coin IDs. Expired records lose mining eligibility before transactions execute, preserve accrued dividends, and retain any necessary quota history until it ages out. Reject same-ID resurrection/re-registration while an old claim record or historical count remains; alternatively introduce a registration generation explicitly into the record and signature scheme, after reviewing coin-ID resurrection across reorgs. This draft selects rejection. A previously expired locking script cannot satisfy the remaining-lock check anyway.

Use no per-window active-bond denominator. An activity-based denominator, even when it excludes idle capital, can be manipulated by mining one block under many surplus bonds. With redistribution, depressing another miner's cap can create income for the attacker. Fixed capacity eliminates that particular direct coupling.

## 7. Subsidy rule (normative)

Let S = the original `block_reward(h)`, expressed in base MDS; alpha = 1/2. Let Ht be taper start, Hf full activation, L = Hf - Ht. For bonded blocks, raw efficiency `r = min(1, c/n)`. For unbonded blocks, r = 0. During transition:

```text
beta(h) = clamp((h-Ht)/L, 0, 1)
t = 1 - beta * (1-r)
M = floor(S*t)
F = S-M
D = min(floor(F*t), floor(F/2), floor(S/4))  # bonded, eligible denominator > 0
U = S-M-D
```

For unbonded blocks D=0 even during the ramp. Before Ht, M=S and D=U=0. After Hf, unbonded M=D=0. If no eligible capital exists D=0 (a valid bonded block should not reach that case). Fees are added to M without taper. Do not replace `block_reward(h)` in the original schedule. Call the new pure function with fully validated contextual bond data.

Integer formulation, with `e = clamp(h-Ht,0,L)`:

```text
q = UNIT*n
p = min(q, C*B)
a = q*(L-e)+p*e
b = q*L
M = (S*a) // b
F = S-M
D = min((F*a)//b, F//2, S//4)
U = F-D
```

Unbonded uses `a=L-e, b=L`, D=0. Bounds for this parameterization: q < 2^52, b < 2^69, and S <= 2^30; products fit u128. Reject impossible input count and noncanonical values; do not saturate arithmetic silently. The attached Rust module implements this exact function. The explicit quarter ceiling handles discrete rounding at small tail rewards. No fractional base MDS may be issued.

| c/n case at full activation | Miner | Bond dividend | Unminted |
|---|---:|---:|---:|
| n <= c | 100% | 0% | 0% |
| n = 1.25c | 80% | 10% | 10% |
| n = 1.5c | 66.67% | 16.67% | 16.67% |
| n = 2c | 50% | 25% | 25% |
| n = 4c | 25% | 18.75% | 56.25% |
| n = 10c | 10% | 9% | 81% |
| Unbonded | 0% | 0% | 100% |

For continuous arithmetic, D/S = (1-t)min(t,1/2), and U/S = (1-t)(1-min(t,1/2)). The maximum dividend is at t=1/2. With integer arithmetic D <= floor(S/4) explicitly. M+D+U=S exactly, U>=D, and U>=ceil(F/2). If a miner owns fraction f of the eligible capital, its recovery of its own block's penalty is at most f*F/2, leaving a net penalty at least F(1-f/2). This is a local guarantee; it does not prove a global game-theoretic equilibrium.

At the one-unit tail, an over-cap bonded block may round to zero subsidy and no dividends. Fees remain. This is a deliberate consequence of the floor rule; any change to tail handling needs a separately specified monetary policy.

## 8. Dividend ledger and claims

Avoid a trusted entitlement root or an iteration over all bonds each block. Add a native authenticated reward reserve and a cumulative fixed-point index. Every eligible bond has weight equal to locked base MDS value, active or idle, whether delegated or not. Only the owner-authorized payout address gets its dividends. No claim can change that address in v1.

Let Q=2^64, A be the cumulative scaled reward per base unit, T the total eligible value, R the integer reserve, and Z fractional undistributable dust. For each block with D>0 and T>0:

```text
step, rem = divmod(D*Q,T)
A += step
R += D
Z += rem
burn, Z = divmod(Z,Q)
R -= burn
```

A record has `value, checkpoint, accrued_scaled, active`. On activation set checkpoint=A and add value to T. Settle an active record lazily by `accrued_scaled += value*(A-checkpoint); checkpoint=A`. At expiry, freeze its effective index before subtracting value from T. On physical settlement (which may occur lazily), truncate its residual fraction into Z and apply the same dust burn; the whole-unit entitlement survives. Until settlement, the frozen fractional entitlement remains part of R and the conservation sum. No redistribution of old fractional balances to new participants. Use checked U256 for scaled entitlement, products, index and dust; use u128 for total value, reserve and monetary counters. Convert to u64 only for a bounded individual claim. Define serialization as fixed-width LE, not implementation-dependent map iteration or floating point. Reserve burns are explicit issuance-then-destruction accounting, distinct from never-issued U.

**Conservation invariant** at every successful transition:

```text
R*Q = Z + sum(accrued_scaled + (unsettled ? value*(effective_index-checkpoint) : 0))
0 <= Z < Q
R = cumulative_credited_D - cumulative_paid_claims - cumulative_dust_burns
```

When T=0 no new D is credited; old claims can still be paid. For a claim, settle its record and pay up to u64::MAX whole units to the fixed payout address, retaining any scaled remainder for active records. Require amount >=1 mMDS while active, >=1 base MDS after expiry, and sequence increment. Permissionless claiming is safe with a fixed destination, avoids consuming owner WOTS leaves, and permits others to settle expired records. An owner may submit the request themselves. Claim requests pay no new minting; they merely transfer R into standard coinbase denominations with the usual coinbase maturity. No redirection. Fee mechanism for sidecar claims may be added via a normal fee-paying transaction; the first version uses bounded optional sidecar inclusion.

For each accepted claim, append deterministic `decompose_value(amount)` coinbase outputs to the miner's ordinary coinbase prefix. Derive each salt from a dedicated domain, network, parent header hash, candidate height, bond ID, claim sequence and denomination index. Reject duplicates against the whole block coinbase and existing coin state; check all output limits, and bound the total sum within u64. Require exact suffix equality, not merely total equality, to prevent a miner from taking the dividend. The ordinary prefix must total M+fees. Total coinbase then equals M+fees+claims, where claims <= prior reserve and are deducted exactly once. No same-block entitlement from current D can be claimed. Preserve standard coinbase maturity for payout outputs. Claims cannot be counted as newly minted subsidy by supply or explorer code.

Supply identity (excluding genesis handling): `spendable+locked UTXO value + dividend reserve = cumulative issued - cumulative burned`, where issued increment is M+D, burned includes explicit transaction burns and reserve dust burns; U is not issued. This requires updating the existing rich-list and supply index, including issuance, outstanding reserve, circulating/spendable definitions, and the UTXO reconciliation check. Report schedule ceiling, actual issuance, never-issued amount, outstanding dividends and reserve dust burns separately. Historical pre-activation reporting remains unchanged.

The accompanying `ledger.py` validates the scaled accounting invariant across randomized activation, expiry, credit and claim transitions. This is an executable reference, not an authenticated-state implementation.

## 9. Consensus application order and commitment

At h >= registration height:

1. Decode bounded versioned block sidecar, validate canonical shape and existing consensus checks. Read parent bond state; evict aged history. Process expiry and maturity events before choosing eligible capital, index and mining authority. Current-block new registrations and delegation changes are not usable for the same block. The eligible underlying coin must be live and not spendable at h.
2. Compute the mining descriptor, inclusive n and exact subsidy split from the parent-derived view. Prepare claim amounts from index before current D, enforce claim sequence and payout suffix. Apply normal transactions through the existing validation and commit/reveal rules; registrations require live membership after ordinary transactions and before coinbase insertion. Reject duplicate or conflicting sidecar operations, registration of a pending/spent coin, and invalid owner authorization. Apply accepted registration/delegation operations in a deterministic order, with delegation effective h+1.
3. Deduct claims from reserve; credit D using the previously sampled eligible total. Insert new registrations as pending; no current-block dividends go to pending records. Append the current mining descriptor to the ring (if unbonded, empty slot). Update expiry/maturity scheduling and monetary counters. A bond that expires at h can claim its already accrued balance but cannot authorize the block.
4. Compute ordinary coinbase prefix total and verify deterministic claim suffix. Compute existing coin/commit/MMR/burn roots with normal coinbase IDs folded in. Compute the authenticated bond root from records and counters, ring commitment, eligible-value total, reward index, reserve and dust, and all fields necessary for deterministic future state. Derived count maps/queues must be provably reconstructible from authenticated inputs or also committed. Do not hash hash-map iteration order. Use canonical field serialization with domain-separated tree/leaf tags, ordered keys and test vectors. Use a sparse Merkle map or other incremental authenticated structure; the exact tree algorithm is an implementation blocker, not silently specified here.
5. Commit the sidecar payload (including registration/delegation signatures and claims, excluding the post-PoW mining signature) and the mining descriptor via the existing header state-root field, e.g. `root = H(domain || legacy_root || bond_root || ops_digest || descriptor_digest)`. Digests use fixed 32-byte elements. The existing header hash thereby commits to the selection before PoW. The parent header hash binds the chain. Neither current final PoW hash nor its post-signature may enter the root. Fold this root into the existing transaction midstate just as before. Verify the completed PoW and the post-PoW MSS signature against this reconstructed mining commitment. For preverified paths, verify equality with the preverified hash and still perform all new contextual checks. Trusted replay may bypass cryptography only with the same pre-existing trust conditions; it must always apply the identical monetary and state transitions.
6. Commit candidate state, existing accumulators, work and chain height atomically, or roll everything back on failure. Reorgs restore ledger, ring, counters, registrations, delegates, coin outputs and claim sequences together. No external database index may change a consensus verdict.

Avoid circularity in `state_root`: distinguish the consensus state digest from the operation commitment at the containing block; both are part of the committed candidate root. Existing `State::header()` and snapshot consumers require review because a synthesized current-state header is not necessarily an actual historical header. Use a versioned snapshot format that stores the exact last committed root and any required digest metadata. Retain the 216-byte `BatchHeader` and mining hash layout. Add new Batch wire version only at registration height; keep old bytes replayable. A raw serde field with `#[serde(default)]` is not a safe migration for old positional bincode records.

## 10. State size and resource limits

Proposed raw per-record budget (before tree nodes, indexes, allocator, or database overhead): 32-byte coin ID, 8 value, 8+8 maturity/expiry, 32 owner, 32 payout, 32 mining root, 8 delegation expiry, 8 delegation seq, 8 claim seq, 32 checkpoint, 32 accrued, 1 status = 241 bytes; budget 256. An expired claim-only record can drop live bond/delegate fields after quota history expires. A ring with W-1 * 33-byte tagged IDs occupies about 0.635 MiB (height implicit). Explicit height adds about 0.154 MiB. Derived counts cost at most W distinct keys. At 97 bonds raw records ~24 KiB; 10,000 ~2.44 MiB. Actual persistent map/SMT and snapshot overhead must be benchmarked, not inferred from these raw estimates.

Pending and active registrations are rate-limited to <=16 sidecar ops/block and backed by distinct locked coins. Historical claim records may persist indefinitely if owners never claim. Permissionless claims to fixed addresses allow pruning, but do not guarantee a finite bound on outstanding records; do not confiscate dividends silently. At the current issuance levels the minimum bond makes eligible record spam capital-expensive. Repeated dust-only registrations should be dropped after expiry once no liability/history remains. A permanent global registry cap would allow registration monopolization and is not recommended without further design.

Registration, expiry and maturity queues must be bounded per block or processed as deterministic aggregated buckets. Many bonds can share a lock expiry; a registration limit alone does NOT bound one expiry event. Candidate implementation must either benchmark the full feasible same-height expiry, introduce a per-expiry-bucket registration limit (with a clearly specified policy and denial-of-service analysis), or design an aggregate authenticated index that settles lazily while subtracting total expiring capital exactly. Proposed for v1: aggregate total value by expiry height and maintain the index at that boundary for lazy settlement; avoid a scan of all expiries in one block. Same-height activation is bounded by the registration limit, and expiry of individual records is logical, not a mandatory scan. Store expiry checkpoint until the final record for that height settles. This is a necessary engineering item, not yet implemented by the reference ledger.

Existing pruning depth is 1,000 blocks; W is 20,160. Persist the ring and ledger in snapshots and undo/checkpoint data rather than trying to reconstruct them from already-pruned raw batches. Preserve old-format snapshots or rebuild from archival history and include migration/replay tests. The network needs archival sources for full sync.

## 11. Economic and statistical modelling

### 11.1 Method

A candidate block has already been found by bond i. Under independent stationary arrivals, its prior mining count over W-1 slots is `X_i ~ Binomial(W-1,p_i)` where p_i is its fraction of discovered blocks. Thus n=1+X_i (not X_i). With capacity c_i, compute:

```text
E[M_i/S] = sum_{x=0}^{W-1} BinomPMF(x; W-1,p_i) * min(1,c_i/(1+x))
E[D_i/S] = sum_x BinomPMF(x; W-1,p_i) * (1-t_x)*min(t_x,1/2)
E[U_i/S] = 1 - E[M_i/S] - E[D_i/S]
network fractions = sum_i p_i * expected fractions_i
```

Use the transition-adjusted t where relevant. Unbonded share contributes `(1-beta,0,beta)` instead. The expectations are continuous percentages; exact integer issuance is independently tested. The attached `model.py` evaluates the exact binomial distribution with SciPy (not an approximation to its mean). It also simulates adaptive least-used-bond dispatch across a rolling ring, with 201,600 measured blocks and 20,160 warm-up slots per seed. All rates are normalized to S; no MDS market price is assumed. The entire console result is included in `model-results.txt`.

### 11.2 Collateral requirement and parameter selection

At 60 seconds per target block, W=14*1440. Assuming 92 equally sized standard bonds and all available to mining, 20% nominal headroom gives `ceil(1.2*20160/92)=263`. Nominal full-network collateral requirement is `ceil(W/C)*128 gMDS` for standard-sized coins. The exact minimum using a mixture of power-of-two denominations is still constrained to multiples of 128 gMDS. This is a capacity threshold, not a guarantee of no taper.

| C per 14 days | Nominal standard bonds required | Nominal capital (gMDS) | Mining retained with 92 equally mining bonds | Dividend | Unminted |
|---:|---:|---:|---:|---:|---:|
| 150 | 135 | 17,280 | 68.4524% | 15.7738% | 15.7738% |
| 180 | 112 | 14,336 | 82.1369% | 8.9316% | 8.9316% |
| 200 | 101 | 12,928 | 90.9808% | 4.5096% | 4.5096% |
| 220 | 92 | 11,776 | 97.5127% | 1.2437% | 1.2437% |
| **263** | **77** | **9,856** | **99.9961%** | **0.0019%** | **0.0019%** |
| 300 | 68 | 8,704 | ~100% | ~0% | ~0% |

Conservative recommendation: C=263 initially, because the reported 92 active bonds may not be available to Midstate at all. For the objective of absorbing a large miner's liquid inventory, C=200 or 180 is more effective but riskier for the mining security budget. Select C before release, based on a native Midstate registration/delegation survey, not an ongoing consensus denominator. No arbitrary future adjustment authority. Changing C later requires a new public consensus proposal.

At C=263 the minimum capital requirement for an 80% hashpower farm is only `ceil(.8*20160/263)*128=7,936 gMDS` in a mean-rate model. A farm with that capital can meet nominal capacity without renting or buying new MDS. This is why the proposal must not claim that the farm necessarily needs to rent from the community. Relative to the original cumulative scheduled issuance at 400,000 blocks (roughly 400,000 gMDS before genesis treatment), this represents about 2% of issued supply. This is a substantial lock for small holders, but possibly modest for a dominant early miner. Actual inventory is unknown.

### 11.3 Participation stress (C=263)

Assume all mined blocks are bonded, independent uniform dispatch across the available standard bonds, and all other eligible bonds passive. Mining fractions are unconditional network averages:

| Available mining bonds | Miner | Dividends | Never issued |
|---:|---:|---:|---:|
| 1 | 1.3046% | 1.2875% | 97.4079% |
| 10 | 13.0456% | 11.3430% | 75.6114% |
| 25 | 32.6141% | 21.9646% | 45.4213% |
| 46 | 60.0099% | 19.9950% | 19.9950% |
| 60 | 78.2738% | 10.8631% | 10.8631% |
| 77 | 97.7686% | 1.1157% | 1.1157% |
| 92 | 99.9961% | 0.0019% | 0.0019% |

At full activation with zero mining bonds, all blocks can be unsigned and subsidy issuance is zero; fees are the only mining revenue. The network is syntactically live, not necessarily economically live. Do not activate on the assumption that this will be sustainable.

### 11.4 Dominant miner / community scenarios

Hypothetical fixed hash distribution: farm 80%, community 20%. Community has 97 eligible dividend bonds, of which 20 are assigned mining; farm registers additional equal-sized bonds. None of these ownership or hash fractions is inferred from the two reported hashrates, which use different units. Farm gross subsidy income includes its share of dividends; excludes fees, rent, power, and capital opportunity cost.

| Farm mining bonds | Network miner | Network dividends | Unminted | Farm gross share of S | Community dividend share of S |
|---:|---:|---:|---:|---:|---:|
| 0 (unbonded) | 20.00% | 0% | 80.00% | 0% | 0% |
| 10 | 33.05% | 10.92% | 56.04% | 14.07% | 9.90% |
| 30 | 59.14% | 19.80% | 21.06% | 43.81% | 15.12% |
| 46 | 80.01% | 10.00% | 10.00% | 63.23% | 6.78% |
| 60 | 97.09% | 1.46% | 1.46% | 77.65% | 0.90% |
| 62 | 98.44% | 0.78% | 0.78% | 78.75% | 0.48% |
| 77 | ~100% | ~0% | ~0% | ~80% | ~0% |

Owning rather than renting improves the farm's dividend fraction. A rent model where community retains ownership yields different results. Community mining revenue from its own PoW stays at about 20% of scheduled emissions in this particular model because its quota is sufficient; adding idle farm bonds cannot depress that direct reward. Farm buying enough collateral makes dividends largely disappear. This is desirable for reducing taper, but means dividends are not a predictable source of yield.

Adaptive stress: for 80% hashpower on 30 bonds and 20% on 62 bonds (92 total), the iid model gives 59.1369% miner / 19.7985% dividend / 21.0646% unminted. Least-used adaptive bond selection gives across seeds 17,42,91 respectively:

| Seed | Miner | Dividends | Unminted |
|---:|---:|---:|---:|
| 17 | 59.0433% | 20.0141% | 20.9426% |
| 42 | 59.1098% | 19.9959% | 20.8943% |
| 91 | 59.2515% | 19.9530% | 20.7955% |

This demonstrates that ample aggregate collateral does not ensure full mining efficiency if its allocation is uneven. Adaptive dispatch helps capacity scheduling but does not solve an actual shortage.

### 11.5 Window and rate sensitivity

Keep the same nominal daily capacity rate (263/14), varying window length and scaling C proportionally. Exact iid results with 92 evenly mining bonds:

| Nominal window | Miner share with headroom | Miner share at exactly mean capacity |
|---|---:|---:|
| 1 day | 96.7246% | 89.9509% |
| 3 days | 99.3693% | 94.2175% |
| 7 days | 99.9257% | 96.2080% |
| 14 days | 99.9961% | 97.3200% |
| 30 days | ~100% | 98.1688% |

At the 14-day height window, halving or quadrupling block production per wall-clock day does not change the above conditional count distribution if hash shares stay fixed. A pure timestamp window of fixed 14 days would change expected subsidy from ~100% at half speed to 60.0099% at double speed and 30.0050% at quadruple speed in this model. A height-only window trades clock-time guarantees for stable issuance per block and bounded history. It is the cleaner starting point. A network stall pauses quota aging; once block production resumes, old quota ages out normally and over-cap blocks remain valid throughout.

### 11.6 Rental pricing and capital cost

In the severely underbonded steady state, a new standard bond increases expected mining income by roughly `C/W * 1440 * S = 18.7857 S/day`. After the first halving S=0.5 gMDS, so the upper *gross* incremental mining income is approximately 9.3929 gMDS/day per bond before dividends, fees and costs. Relative to 128 gMDS capital, this is large; prices and capital allocation would likely respond. It is not a guaranteed rental yield, nor an observed market quote.

For an 80% farm, iid per-bond dispatch:

| Bonds after adding one | Total daily gross subsidy (units of S) | Marginal gain (S/day) |
|---:|---:|---:|
| 10 | 187.8571 | 18.7857 |
| 30 | 563.5714 | 18.7857 |
| 55 | 1032.3028 | 18.2677 |
| 60 | 1110.0813 | 12.6767 |
| 62 | 1129.5519 | 8.7372 |
| 65 | 1145.1753 | 3.6792 |
| 70 | 1151.5190 | 0.3901 |
| 77 | 1151.9965 | 0.0041 |

A rational miner compares marginal income (minus its own lost dividend share when taper declines) with rent, opportunity cost, risk, and the return from other mining activities. A bond owner compares rent plus dividends with liquidity and alternative returns. Rental transfers value; it does not generate issuance. Rental demand may be weak if the farm has enough existing inventory. A fully endogenous model needs farm inventory, power costs, market price and liquidity, distribution of bonds and actual network hash shares, which are unavailable here. The fixed-hash scenarios are not forecasts.

### 11.7 Concentration and manipulation

For equal pro-rata reinvestment, relative dividend ownership remains constant absent other income or new entrants. If one of two equally sized groups reinvests all dividends and the other spends them, with daily scheduled subsidy fixed at 0.1% of initial aggregate bonded capital and the dividend rate fixed externally, the reinvesting group's capital share evolves by `a_{d+1}=a_d+E*delta*a_d/(a_d+b)`.

| Dividend rate of scheduled subsidy | Year 1 share | Year 5 share |
|---:|---:|---:|
| 1% | 50.0912% | 50.4542% |
| 10% | 50.9041% | 54.3497% |
| 25% | 52.2284% | 60.0670% |

This is a sensitivity example, not a projection: dividend rates are actually endogenous to taper, and mining income, rent, halvings and new entrants are omitted. A low cap and high dividend rate can concentrate capital over time. Fixed C prevents active-bond denominator attacks, and the half-withheld cap bounds the recovery on one's own tapered blocks. It does not prevent deliberate income sacrifice to deny competitors, censor registration, or gain strategic market leverage. A miner may choose unsigned blocks to deny dividends, but sacrifices all subsidy at full activation. Model these strategies under realistic costs before ratification.

### 11.8 Activation ramp example

46 equally mining bonds, C=263:

| Progress beta | Miner | Dividends | Unminted |
|---:|---:|---:|---:|
| 0 | 100% | 0% | 0% |
| 0.25 | 90.0025% | 4.9988% | 4.9988% |
| 0.50 | 80.0050% | 9.9975% | 9.9975% |
| 0.75 | 70.0074% | 14.9963% | 14.9963% |
| 1 | 60.0099% | 19.9950% | 19.9950% |

For unbonded mining, the transition is instead `(1-beta,0,beta)`. The phase-in allows registration and rental markets to respond before meaningful tapering, but cannot ensure they do.

## 12. Activation and rollout

Proposed fixed heights, assuming the software is ready and activation notice is adequate. Heights are authoritative; wall-clock intervals below assume 60-second blocks. The live tip could not be verified through the public RPC during this review; do not represent this as an announced schedule.

| Height | Event | Time from previous milestone |
|---:|---|---|
| 400,000 | Existing coinbase maturity fork (not changed by this MIP) | — |
| 480,000 | Stage A: hard fork; registration/delegation, sidecar and commitment enabled; original subsidy retained | ~55.6 days |
| 500,160 | Earliest eligibility for bonds registered at Stage A | 14 days |
| 525,600 | Existing first scheduled halving (not changed by this MIP) | ~17.7 days |
| 550,000 | Stage B: start ramp; beta=0 at this height, first reduction possible at next height | ~16.9 days |
| 614,800 | 50% ramp | 45 days |
| 679,600 | Stage C: full taper | 45 days |

Between Stage A and B, track valid bonded blocks for quota history while maintaining full scheduled subsidy. Unsigned blocks remain valid at every stage. Stage A changes commitment/encoding even though the reward is unchanged, so **480,000 is the actual hard-fork height**, not 550,000. Testnet may use smaller feature-gated constants; production builds must never use fast-mining heights.

Release gate (off-chain engineering and community process, never a local consensus switch):

- Pin a source revision, merge all consensus, snapshot, mining and supply changes, and run legacy/full replay plus independent cross-implementation vectors.
- Public testnet with at least one complete scaled window and ramp, expiry, claim, adversarial and reorg cases; run an additional realistic-length window in a fast replay harness. Exercise merged mining compatibility separately.
- Obtain a native survey of locked value and signed willingness to delegate, distribution by miner, actual unbonded mining share, and market rental offers. At C=263, target at least 92 standard-equivalent mining-ready bonds (20% aggregate headroom), with no major miner unintentionally stranded. Check allocation, not just aggregate.
- All major miners/pools, node operators, exchanges, explorers and wallet/template clients should confirm upgrade readiness. No assumed hashpower endorsement based on the 92 MDW bonds. Allow at least 30 days of public binary availability and operational testing before Stage A; if current tip or readiness precludes that, move the whole schedule in a coordinated release before activation. Never make block validity depend on a node's subjective readiness, API uptime, observed hash rate or wall clock.
- Between A and B, publish registered and mining-ready collateral, actual quota distribution, signed versus unsigned blocks, taper counterfactuals, projected subsidy budget, rental availability, and MSS leaf usage. If the release gates fail, coordinate a new network upgrade before taper begins; do not add an admin freeze key or hidden emergency subsidy toggle. A change after the state-root fork must preserve a single deterministic schedule.

No new checkpoint or consensus vote is required by the design itself. Users must upgrade before Stage A. Old nodes reject new commitments and/or coinbase amounts and may remain on a separate chain.

## 13. Proposed minimal source changes

The actual source paths and anchor functions below were inspected in the public repository; exact line numbers may move. See `01-arithmetic.patch` for a real new-file/module-declaration unified diff and `integration-diffs.md` for source-anchored schematic diffs. Only the pure arithmetic module is supplied as a directly applicable *candidate* patch. Full integration is intentionally not represented as a working or build-tested patch.

| Path / anchor | Required change |
|---|---|
| `src/core/mod.rs` | Add `pub mod bonded_pow;` |
| `src/core/bonded_pow.rs` (new) | Constants, exact split, inclusive-window logic, canonical operations, authenticated ledger interfaces and tests |
| `src/core/types.rs`: State, Batch, BatchHeader, header builders | Versioned bond state and batch sidecar; preserve header record length and mining hash; centralize new root logic; migration |
| `src/core/state.rs`: apply_batch_internal, reward check, candidate root, apply paths | Validate operations, shared pre-PoW plan, reserve accounting, exact payout suffix, signature and state commit |
| `src/core/script.rs`: compile_mining_bond | Reuse unchanged; add canonical parser/recompile helper if desired, no opcode changes |
| `src/mining.rs`: generate_coinbase, log_coinbase | Use contextual miner reward; no schedule-only payout assumption; do not log dividend outputs as miner-derived keys |
| `src/node.rs`: build_template_prefix, finish_template, local mining, block submission | Shared contextual preparation, sidecar and descriptor selection, cache keys, post-PoW signing and verification |
| `src/rpc/types.rs`: BlockTemplateRequest/Response | Optional bond ID/delegate/ops and quote of scheduled/actual reward, claim suffix, auth challenge fields |
| Storage / sync / network / checkpoints | Versioned batch/state encoding, migration, undo/prune/snapshot, envelope limits and peer capability, all validation paths |
| Supply, wallet, explorer, pool and WASM/SDK consumers | Correct actual issuance and reward reserve, registration/delegation/claims, template signing and displays |

Do not change the Walk function, target computation, commit/reveal rules, UTXO coin ID formula, existing bond bytecode, existing fork-choice weighting or 216-byte header record. New state/sidecar serialization is an unavoidable consensus change. An incremental authenticated map can share existing hashing machinery; prove membership and update semantics rather than inventing an unverified new root. Minimize the consensus surface by placing common payout and bond preparation in one shared pure transition function used by template builders and validation.

### 13.1 Required exact arithmetic vectors (base MDS)

Using a 128 gMDS bond, full activation and S=1 gMDS for test purposes (actual reward at the candidate activation height is 0.5 gMDS):

| n | M | D | U |
|---:|---:|---:|---:|
| 263 | 1,073,741,824 | 0 | 0 |
| 526 | 536,870,912 | 268,435,456 | 268,435,456 |
| 1,052 | 268,435,456 | 201,326,592 | 603,979,776 |
| unsigned | 0 | 0 | 1,073,741,824 |

For actual S=536,870,912, n=526, the expected M/D/U are 268,435,456 / 134,217,728 / 134,217,728. At transition midpoint, unsigned S=1 gMDS gives 536,870,912 / 0 / 536,870,912. Invalid n=0 or n>W for a bonded block must fail. At h=W, prior p=0 is excluded, p=1 is included. At S=1, D=0 for every t. Explicitly test rounding with odd S and tiny taper, and exact total invariants.

## 14. Security analysis and required tests

| Threat | Rule / test |
|---|---|
| Passive/active cap dilution | Fixed C. Insert 1,000 idle or newly active bonds; existing bond quota unchanged. |
| Bond splitting/rounding | Exact rational arithmetic. Equal total face value gives equal nominal quota; compare adaptive dispatch advantages. |
| Delegation rotation | Same bond ID retains count; rotate keys mid-window and reorg. |
| Collateral recycling | Registration maturity W; test boundary h-W, expiry and fresh re-lock. |
| Invalid proof or wrong script | Recompute coin ID and canonical compiler output; reject nonexistent coin, bad opening, early spend and duplicate registration. |
| Signature replay | Domain/network/coin/sequence binding; post-PoW signature binds exact candidate, parent and work. Replay against another parent, bond or nonce fails. |
| WOTS leaf reuse | Dedicated signer state, persistent reservation before release, crash and restore tests, concurrent pool tests. No reliance on local oracle for consensus. |
| Dividend theft / duplicate claim | Exact deterministic suffix, fixed payout, sequence, reserve check, repeated claim, dust and expiry, reorg through paid claim. |
| Oversized input / signature DoS | Bound operation count, byte length, signature path length and coinbase output count before expensive hashing. Test large expiry bucket. |
| Unbonded and over-cap blocks | Both valid if correctly paid; unchanged existing chain weight. Explicitly reject pretending invalid authorization is unsigned. |
| Timestamp abuse | Quota independent of timestamp. Preserve existing timestamp/ASERT validation. |
| Zero eligible bonds | No dividends, fee-only after ramp, valid blocks; test recovery through subsequent registration. |
| Miner censorship | Standard transaction/sidecar relay and fees cannot compel majority inclusion. Review optional future inclusion commitments, not arbitrary mempool visibility rules. |
| Deep reorg / pruned sync | Recompute ledger, monetary counters and ring on competing branches. Test restarts and snapshot migration crossing each activation boundary. |
| Pool template mismatch | External/solo/Stratum/WASM paths produce identical accepted roots; verify stale templates, unsigned fallback, signature challenge. |
| Historical replay | Reproduce original header hashes, supply and state below Stage A. Verify all existing fork activations remain intact. |
| Supply index | Compare scheduled ceiling, actual issuance, reserve, paid claims, dust burn and UTXO totals on randomized and real replay. |
| Hashpower exit / low difficulty | Simulate abrupt farm departure and ASERT response, changing fees, mining costs, orphan rates and majority attacks. Not covered by stationary model. |

A miner can still dominate chain selection with enough work, regardless of being bonded, and can choose to mine at a loss. Bonded PoW here is not an additional Sybil-resistance or majority-attack guarantee. Liveness is guaranteed only in the narrow sense that no eligible bond or quota is required for block validity. It does not guarantee that fees will attract miners. Lower subsidy can weaken security and deepen censorship risk.

## 15. Open implementation issues and ratification checklist

Blocking consensus decisions before mainnet: choose C and the exact height schedule; select/version canonical authenticated ledger and sidecar encoding; finalize aggregate expiry checkpoint semantics (logical expiration freezes at the boundary index, lazy settlement later retires fractional dust); benchmark worst-case state changes; implement signed owner delegation and safe key handling; ensure deterministic payout and supply accounting; implement versioned storage/network migration; audit all template and merged-mining consumers; define a public rollout/release process.

The existing rental compiler is useful, but v1 owner-revocable delegation is not a trustless term lease. A robust covenant that guarantees delegation for the agreed period requires a separate contract specification or an explicit consensus constraint. Do not market the market as noncustodial and enforceable until that exists.

Censorship resistance, rational mining/difficulty feedback, ownership concentration and real collateral inventory remain unmodelled or partially modelled. The reference code tests arithmetic and accounting only; it is not a consensus implementation, security audit or an endorsement of the candidate heights. The project must ratify changes to monetary policy in public before activation.

## 16. Reproducibility and source references

Files accompanying this MIP:

```sh
python -m pip install numpy scipy
python model.py
python ledger.py
# In a Rust-equipped environment, standalone reference module:
rustc --edition=2021 --test bonded_pow.rs -o bonded_pow_tests
./bonded_pow_tests
# From a clean checkout (review and pin the baseline first):
git apply --check /path/to/01-arithmetic.patch
```

Results actually run for this draft: `model.py` (20,000 randomized subsidy invariant checks; binomial sweep and three 201,600-block adaptive simulations), and `ledger.py` (15,000 randomized ledger operations, ending with zero outstanding reserve after settlement). Raw outputs included. The environment did not have a Rust compiler or direct GitHub network access for a clone; Rust compilation, git apply against the real tree, complete consensus integration and live RPC verification are not claimed.

Primary source references (public main, reviewed on 29 November 2026; web snapshots may differ by crawl date, so pin the exact commit before implementation):

- [Midstate repository and README](https://github.com/ciphernom/midstate) — chain behavior, supply endpoints, denominated coins, mining and wallet interface.
- [Recent commits](https://github.com/ciphernom/midstate/commits/main/) — release notes and current public baseline.
- [core/types.rs](https://github.com/ciphernom/midstate/blob/main/src/core/types.rs) — coin ID, State, Batch, 216-byte header, header hashing, activations, reward schedule and resource limits.
- [core/state.rs](https://github.com/ciphernom/midstate/blob/main/src/core/state.rs) — apply_batch variants, transaction fees, exact coinbase, roots, existing depth calculation and ASERT.
- [core/script.rs](https://github.com/ciphernom/midstate/blob/main/src/core/script.rs) — compile_mining_bond, native height lock and rental covenant.
- [core/rental.rs](https://github.com/ciphernom/midstate/blob/main/src/core/rental.rs) — existing rental offer flow.
- [core/mss.rs](https://github.com/ciphernom/midstate/blob/main/src/core/mss.rs) — stateful signatures, signature encoding and verification.
- [node.rs](https://github.com/ciphernom/midstate/blob/main/src/node.rs), [mining.rs](https://github.com/ciphernom/midstate/blob/main/src/mining.rs), [rpc/types.rs](https://github.com/ciphernom/midstate/blob/main/src/rpc/types.rs) — local/external template construction and coinbase generation.
- [Public explorer](https://rpc.cypherpunk.gold/) — live tip not retrievable in the review environment.

**Design principle:** Work earns subsidy. Locked MDS determines how efficiently it is earned. Part of the withheld subsidy rewards committed capital, and the rest is permanently never issued. No external cryptographic assumption is imported.
