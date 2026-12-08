# Midstate Stratum Pool Guide

Midstate's Stratum implementation includes a Merkle precommitment in every block template. Miners automatically verify inclusion of their accumulated shares before hashing. This prevents pool operators from skimming rewards or stealing blocks.

## Critical Requirement: Use MSS Addresses

Midstate uses hash-based one-time signatures (WOTS) by default. Because mining pools issue many separate payouts over time, **you MUST use a reusable MSS address** to receive them. 

If you provide the pool with a standard WOTS address, your funds will become unspendable (burned) due to the network's one-time-use security rules.

Do not use `wallet receive`. Always use `wallet generate-mss` for pool configurations.

---

## Part 1: Running a Pool Server

Running a pool requires a synced Midstate backend node and the Stratum pool server.

### 1. Generate an MSS Pool Address
The pool takes a percentage fee from blocks found by its miners. Generate a reusable MSS address to receive these fees. Height 14 allows 16,384 payouts.
```bash
midstate wallet generate-mss --height 14 --label "Pool Fee Wallet"
```
*Save this address as `<POOL_ADDRESS>`.*

### 2. Start the Backend Node
Start your core node and expose the RPC interface. Do not use the `--mine` flag; the pool server manages mining coordination.
```bash
midstate node --rpc-bind 0.0.0.0 --rpc-port 8545
```
Wait for the node to fully sync to the network tip.

### 3. Start the Stratum Pool
In a new terminal, start the pool server. Point it at your backend node and supply your pool address.

**Standard startup (1% default fee):**
```bash
midstate pool --pool-address <POOL_ADDRESS>
```

**Custom fee and remote backend node:**
```bash
midstate pool --pool-address <POOL_ADDRESS> --fee 2.5 --rpc-host 10.0.0.5 --rpc-port 8545
```

**Port Binding:** 
The server will attempt to bind the Stratum TCP service to port `3333` and the HTTP Audit API to port `8081`. If these ports are in use, it will automatically increment the ports (e.g., `3334` and `8082`) until it finds an available pair. Check the startup logs to confirm the active ports. 

You must open/port-forward the Stratum TCP port (e.g., `3333`) on your firewall to accept external miners.

**Browser miners.** The web wallet mines over the HTTP API: `/api/template`, `/api/submit` and `/api/proof`. The pool also serves them under `/pool/api/…`, so a reverse proxy that already forwards `/pool` (the dashboard) to the API port carries browser miners with no extra rule. A browser miner enters the pool's base URL, for example `https://your.host/pool`, and the web wallet's built-in default is `https://rpc.cypherpunk.gold/pool`. It must be HTTPS, because a wallet served over HTTPS cannot call an `http://` pool.

### Midstate Walk (from block 371,500)

From block 371,500 the proof of work is Midstate Walk (`docs/MIDSTATE_WALK.md`). Pools and miners must run v6.2.0 or later before then (v6.0.0 to v6.1.1 still switch at 420,000 and split off):

- Jobs say which proof of work they take. `mining.notify` carries the block height as a fifth parameter, and the HTTP and WebRTC templates carry `height` and `pow`. A miner that predates Walk keeps mining the BLAKE3 chain, and its shares are rejected after the switch.
- A core makes about 20 times more Walk attempts per second than BLAKE3-chain attempts, so at the same `--share-bits` it finds shares about 20 times as often. Each share is about 20 times cheaper to verify, but there are 20 times as many messages, so consider adding 4 to `--share-bits` at the switch.
- Merged mining pauses while one chain has switched and the other has not. Midwimble's `/merge/job` says which proof of work its block takes, and the pool merges only matching jobs (the dashboard says why when it does not). The midwimble node must run v1.3-DIMEBAG or later, which switches at its block 37,300 and mirrors midstate's 371,500.

### 4. Merge-Mine Midwimble (Optional)
The pool can mine midwimble with the same work and pay its miners in both coins. Run a midwimble node that holds the pool's mining bonds (see `docs/BONDED_POW.md` in midwimble), then point the pool at it:
```bash
midwimble node --mining-bond bond.json --co-bond cobond.json
midstate pool --pool-address <POOL_ADDRESS> --midwimble-rpc 127.0.0.1:9434 --midwimble-address <POOL_MW_ADDRESS> \
  --midwimble-pq-address <POOL_MWPQ_ADDRESS>
```
`<POOL_MW_ADDRESS>` (`mw1…`) receives the pool's fee in midwimble, plus the midwimble share of any miner who hasn't given a midwimble address. If the midwimble node can't be reached or has no usable bond, the pool mines midstate alone.

`--midwimble-pq-address` (`mwpq1…`, from `midwimble wallet pq-address`) is where the pool's fee goes **from midwimble block 87,000 on**, when a midwimble block's reward is a single PQ coinbase that pays one address. From that height the pool draws **one** winner per block, weighted by score over the miners that gave a PQ address (the pool's fee weight among them), with a draw seeded by both chains' tips and the score root — none of which the pool can re-roll. The whole block goes to that winner, so a miner's expected payout is still proportional over many blocks, but it is paid in fewer, larger blocks. A miner that gave only a PQ address earns score from the start and is paid from 87,000 on; one that gave only a legacy address earns score but is out of the draw until it gives a PQ address. Without `--midwimble-pq-address` the pool's fee weight is out of the draw too, and with no eligible miner at all the pool mines midstate alone rather than ask for a block it cannot pay.

A miner may give a name, `nick.mds`, instead of a midstate address. Its shares are credited to the name, and each job resolves it afresh, by the wallet's own rule: the first record that takes a payment, and an MSS key only while it has 16 signatures left; a name that has lapsed or lapses within a day is not paid. So when the name's wallet swaps in a fresh payment key, the next payout goes there. A name that resolves to nothing is left out of that job, and its score waits for the next. The pool checks the name at login and refuses one that does not resolve. Each payout's name and the address it went to are logged and kept with the block (`payouts[].name`), and `/api/proof?address=nick.mds` says where this job pays it (`pays`), which the miner's audit checks against the coinbase.

A merge-mining pool also takes miners who give only a midwimble address, as the midwimble web wallet's miner does. Their shares earn midwimble score as usual, and the midstate part of each one goes to `<POOL_ADDRESS>`, the way the pool keeps the midwimble part of a miner who gives no midwimble address. A pool that doesn't merge-mine turns them away. In the dashboard's rig list they appear under the pool's own address, each named after its midwimble address.

Every accepted share earns a point of midwimble score for its miner's midwimble address. Each midwimble block the pool finds pays those scores, then clears them. Below block 87,000 a midwimble coinbase has room for 31 miners: a miner with at least 1/31 of the score is paid exactly, and the rest share the remaining outputs by a draw seeded with both chains' tips, so each one's expected payout is exactly its share. From 87,000 on there is one PQ coinbase for the whole block, so the pool pays it to one drawn winner instead (see above), and only that winner's score is cleared.

Midwimble's nodes replace a run of blocks that went over their bond's cap with a block that counts in full (`docs/BONDED_POW.md` in midwimble), so a pool with too few bonds for its share of the work loses some of its midwimble blocks. A replaced block paid nobody, so the pool gives back the scores it took, once, for its next midwimble block to pay. It watches each block it finds until 10 blocks that counted in full bury it, or more than 100 blocks do: the dashboard marks a block settling until then, and orphaned once another block has settled in its place. The node replaces other bonds' over-cap blocks the same way (unless started with `--no-orphan-over-cap`), so a job can build past them, and the dashboard says when one does.

### 5. Take Co-bonds (Optional)
Midwimble lets each mining bond sign an even share of full-weight blocks, so the bonds behind a pool decide how many of its midwimble blocks count. A **co-bond** is a bond someone else locks on the pool's mining key: they keep the coin, which only their recovery phrase can spend, and the pool's midwimble node signs with it.

A merge-mining pool publishes its mining key and takes co-bonds at `/pool/api/co-bonds`, and the dashboard shows both. A co-bonder's desktop wallet does the rest: Bonds, New bond, A pool, with the pool's address. The wallet locks the bond, and once the lock confirms it hands the bond's script, value and salt to the pool. The pool's midwimble node then registers the bond itself, through its `--midstate-rpc`, which takes about a day. The node must run a midwimble release that takes co-bonds while it runs (`GET`/`POST /co-bonds`); older nodes take them only as files, with `--co-bond`.

The pool can pay co-bonders, in midwimble only:
```bash
midstate pool --pool-address <POOL_ADDRESS> --midwimble-rpc 127.0.0.1:9434 --midwimble-address <POOL_MW_ADDRESS> \
  --midwimble-fee 2 --co-bond-reward 50 --co-bond-fee-cut 1
```
* `--co-bond-reward 50`: half of the pool's midwimble fee from each block goes to the co-bonds signing for it, an even cut per bond, paid in the block to the midwimble address each was handed in with.
* `--co-bond-fee-cut 1`: each such co-bond takes 1 percentage point off its owner's own midwimble fee when they mine, down to zero. With `--midwimble-fee 2`, one co-bond means a 1% fee, and two mean none.

Both default to 0. A bond's reward address is set by its first hand-in, and only for a bond the node had never seen: until then only its owner knows its script, so nobody else can claim it. Every payout is in the midwimble coinbase, as the miners' are, so it is as auditable.

### 6. Back the Pool (Optional)
A pool can burn MDS to back its fee address (MSB-1, `docs/MSB-1.md`): proof that it put something at stake that a throwaway pool would not. The dashboard shows the backing in its header and `/pool/stats` carries it (`backing`), asked of the backend node every five minutes; miners' own dashboards show it beside the pool's fee, and the explorer ranks pools by it. Backing is counted in blocks of issuance and halves every year, so it is kept up rather than bought once:
```bash
midstate wallet burn --purpose pool --subject <POOL_ADDRESS> --blocks 1440 --label "your.host/pool"
```
Anyone can back a pool; burning from the pool's own wallet, and saying so in the label, is what makes it the pool's word.

---

## Part 2: Mining on a Pool

You do not need to run a full node to mine. Midstate provides a standalone hashing client.

### 1. Generate an MSS Payout Address
Generate a reusable MSS address to receive your mining payouts. Height 10 allows 1,024 payouts.
```bash
midstate wallet generate-mss --height 10 --label "Mining Payouts"
```
*Save this address as `<PAYOUT_ADDRESS>`.*

### 2. Start the Miner
Run the `miner` command, providing the pool URL, your payout address, and the number of CPU threads to utilize.

```bash
midstate miner --pool-url stratum+tcp://<POOL_IP_ADDRESS>:3333 --payout-address <PAYOUT_ADDRESS> --threads 4
```
*(Omitting the `--threads` flag will utilize all available CPU cores).*

### 3. View the Dashboard
The miner runs silently by default. Press `[ENTER]` in the terminal at any time to print the live status dashboard:

```text
╔════════════ MINER STATUS ════════════╗
║ Hashrate:      301.20 nonces/s
║ Network:       2854.10 nonces/s
║ Your Share:    10.5532%
║ Solo ETA:      9m 28s
╠┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈╣
║ Your Shares:   142 acc / 0 rej
║ Expecting:     1 block per 4096 shares
║ Session Luck:  3.46% ⏳
╚══════════════════════════════════════╝
```

### 4. Get Paid in Midwimble (Optional)
If the pool merge-mines midwimble, give it your midwimble address (`midwimble wallet address`) to be paid your share of every midwimble block it finds:
```bash
midstate miner --pool-url stratum+tcp://<POOL_IP_ADDRESS>:3333 --payout-address <PAYOUT_ADDRESS> --midwimble-address <MW_ADDRESS>
```
A node mining in pool mode reads it from `midwimble_address` in `miner.toml`. Other Stratum miners send it as the third `mining.authorize` parameter, after the worker name. Without one, the pool keeps your midwimble share.

From midwimble block 87,000 a block's reward is one PQ coinbase, so give the pool an `mwpq1…` address too (`midwimble wallet pq-address`): the fourth `mining.authorize` parameter, or `midwimble_pq_address` with each share and template request over HTTP or WebRTC. It can also be the third parameter instead of a legacy address, and a miner that gives only that one is paid once activation arrives. A miner that never gives one is still credited score, but it is not in the single-winner draw until it does.

Browser miners send `midwimble_address` with each share and template request over HTTP or WebRTC. The web wallet has a field for it under its pool settings, and the midwimble web wallet mines with its own address. A miner paid only in midwimble leaves `address` empty. Templates carry a `midwimble` section (`null` when the pool doesn't merge-mine) saying whether the job also makes a midwimble block (`active`), why not (`note`), its `height`, `target` and `reward`, the pool's `fee_percent` of it, and the miner's `score` out of `total_score`. Shares earn midwimble score while merged mining is paused, and the pool's next midwimble block pays it. Each accepted share reports `midwimble_score` beside the midstate `score`, which is `null` for a miner paid only in midwimble.

---

## Part 3: Manual Auditing

Your miner automatically audits the pool when a new block is found. To manually verify your current score, you can query the pool's HTTP Audit API. 

If the pool's Stratum port is `3333`, the corresponding Audit API runs on port `8081`.

```bash
curl "http://<POOL_IP_ADDRESS>:8081/api/proof?address=<PAYOUT_ADDRESS>"
```

**Response format:**
```json
{
  "index": 4,
  "proof": [
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
  ],
  "root": "bd4b0d014c99738090b8f2c3d100dcdeef457636e788bc53caee0e181829e2f9",
  "score": 145
}
```

---

## Troubleshooting

*   **`audit failed: template header hash mismatch`** or **`merkle root mismatch`**
    The pool operator modified the block template to redirect rewards or omitted your address from the payout structure. The miner automatically disconnected to prevent wasted work. Switch to a different pool.

*   **`share rejected: Duplicate share`** or **`Low difficulty`**
    Your miner submitted a share for a block that was just solved by the network (stale share), or network latency caused a duplicate submission. The miner will fetch the updated job and continue automatically.

*   **`fatal: could not find available stratum/api port pairs`**
    The pool server failed to bind to any ports in the `3333-3343` range. Check for lingering processes (e.g., `killall midstate`) or specify a custom bind address using `--bind-addr 0.0.0.0:<PORT>`.
