# Midstate Operational Manual

This document details the operational mechanics, configuration, disaster recovery, and troubleshooting procedures for a Midstate node and wallet.

## 1. Directory Structure and Configuration

Midstate separates node data from wallet data to ensure that running a public node does not expose private keys.

### Node Directory (`./data` by default)

* `db/`: The Redb database containing the state accumulator (`state.redb`), historical blocks (`batches/`), and the `snapshots/` directory used for instant deep-reorg recovery.
* `config.toml`: Node P2P configuration file (contains bootstrap peers and your persistent `peer_id`).
* `miner.toml`: Mining configuration file (Solo/Pool mode, pool URLs, payout addresses).
* `peer_key`: The libp2p identity key. This ensures your node maintains a static `PeerId` across restarts for Bayesian routing reputation.
* `coinbase_seeds.jsonl`: Append-only log of mined solo block rewards.
* `mining_seed.key`: The persistent master seed used to generate deterministic solo coinbase outputs.

### Wallet Directory (`~/.midstate/` by default)

* `wallet.dat`: Encrypted JSON payload containing HD seeds, WOTS keys, MSS trees, unspent coin data, and transaction history.

## 2. Backup and Disaster Recovery

The `wallet.dat` file is encrypted using AES-256-GCM. The encryption key is derived from the password via Argon2id. Passwords cannot be recovered.

### Primary Backup: BIP39 Seed Phrase

By default, wallets are Hierarchical Deterministic (HD). The 24-word phrase generated at creation is your primary backup. **Do not lose it.**

To restore an HD wallet to a new machine:
```bash
midstate wallet restore --path wallet.dat
```

*Note: Because MSS keys are stateful, restoring a wallet requires scanning the blockchain. The node will automatically query the chain to fast-forward your MSS `leaf_index` to prevent cryptographic key reuse.*

### Mining Reward Recovery

If you solo-mine blocks, the rewards are tied to the node's `mining_seed.key`, *not* your wallet's HD seed. To sweep mined block rewards into your wallet, run:
```bash
midstate wallet import-rewards --coinbase-file ./data/coinbase_seeds.jsonl --data-dir ./data
```

### Legacy/Advanced: Raw Data Extraction

If dealing with a legacy (non-HD) wallet or for specific offline backups, extract the raw coin data:
```bash
midstate wallet export --path wallet.dat --coin <COIN_ID_HEX>
```

To rebuild a single coin from raw data:
```bash
midstate wallet import --path wallet.dat --seed <SEED_HEX> --value <INTEGER> --salt <SALT_HEX>
```

## 3. Node Maintenance and Troubleshooting

### Thread Management

By default, the solo miner utilizes all available CPU cores. This can starve the asynchronous network executor (Tokio) on low-power devices, causing peer disconnects. Use the `--threads` flag to restrict the miner and reserve CPU time for network keep-alives (e.g., on a 4-core Raspberry Pi, use 3 threads). You can also restrict verification threads to prevent CPU spikes during heavy chain syncs.

```bash
midstate node --mine --threads 3 --verify-threads 2
```

### Archival vs Pruned Mode

Midstate nodes can run in two modes regarding historical data:

- **Archival mode** (default): The node keeps the full history of all blocks. This is required for serving new peers that want to sync from genesis. At least a few archival nodes must exist on the network.

- **Pruned mode**: The node automatically deletes block data older than `PRUNE_DEPTH` (currently 1000 blocks). This dramatically reduces disk usage (roughly 98% savings on historical data) at the cost of not being able to serve old blocks to others.

**CLI flag:**

```bash
midstate node --prune
```

**Config file (`config.toml`):**

```toml
prune = true
```

When `--prune` is passed on the command line, it takes precedence over the value in `config.toml`.

**Startup messages:**

- Archival: `Running in archival mode (full history retained, PRUNE_DEPTH = 1000)`
- Pruned: `Running in pruned mode (retaining only the last 1000 blocks of history)`

**Recommendation:** Most operators should run in archival mode unless disk space is a serious constraint. The network relies on having enough archival nodes for bootstrapping new participants.

Pruning is safe from a consensus perspective because blocks older than `PRUNE_DEPTH` have their UTXO state fully represented in the rolling accumulator. However, pruned nodes cannot help new peers perform a full historical sync.

The node checks once a minute whether there is anything to prune, and prunes in the background while it keeps running. Turning `--prune` on for a node that has the full history deletes it on the first pass.

**What a pruned node can't do:**

- **Serve old blocks.** Peers that ask it for blocks it no longer has get an empty reply, and sync from other nodes for a while.
- **Answer wallets about old history.** `/filters`, `/scan` and `/batch` (and the same requests from browser wallets) refuse heights below the oldest block it keeps, with an error that starts with `pruned:`. `/state` reports that height as `history_from`. To restore a wallet with coins older than that, use an archival node.
- **Follow a very deep reorg.** It can switch to a chain that forks from its own normally 840 or more blocks below its tip (about 14 hours of blocks): it rebuilds the state at the fork from a snapshot it keeps, and needs the 60 blocks below that snapshot too. A heavier chain that forks deeper than that is logged as an error, and the node stays on its own chain. If the network has really moved to the other chain, stop the node, delete `db` and `sync_state.bin` in its data directory, and start it again to sync from scratch.

### WOTS Address Reuse & Co-spending (Consolidation)

WOTS addresses are strictly single-use. The protocol enforces this at the consensus level. 

* **Siblings:** If you receive multiple payments to the same WOTS address *before* spending from it, the wallet creates "Sibling" UTXOs. To prevent key reuse, the wallet enforces a **Co-spend Rule**: you must spend all siblings in the exact same transaction. 
* **Dust Sweeping:** If you accumulate too many siblings (exceeding the `MAX_TX_INPUTS` limit of 256), you must sweep them into a reusable MSS address using the consolidate command:
  ```bash
  midstate wallet consolidate --address <WOTS_ADDRESS>
  ```
* **Quarantine:** If a sender transmits funds to a WOTS address that has *already* been spent from, the wallet will quarantine the incoming transaction to protect your private key. The second coin is mathematically unspendable (burnt).

### Database Corruption & Self-Healing

Midstate employs an ultra-fast $O(\log N)$ periodic health check. If the node loses power abruptly and the `Redb` state accumulator falls out of sync with the block headers, the node will log a `CRITICAL` error and initiate a **Self-Healing Rollback**. It will automatically rewind the chain state to the last safe `snapshot` (taken every 100 blocks) and replay the blocks to repair the database without requiring a full resync from Genesis.

## 4. Privacy Mechanics

### Smart Contract Auto-Solving

Because every address is a smart contract, the wallet performs Ahead-Of-Time (AOT) decompilation when you attempt to spend a coin. If the wallet detects a matching public key, it automatically generates the required WOTS or MSS signature and injects it into the execution stack.

### Private Sends

The standard `send` command aggregates inputs. The `--private` flag splits the transaction into independent, denomination-specific transactions with decoy change outputs, thwarting chain-analysis linking.

```bash
midstate wallet send --to <ADDRESS>:15 --private
```

### Auto-Shatter & Drip Mixing (`automix`)

For maximum anonymity, Midstate includes an automated dark-pool routing command. `automix` takes a large UTXO, shatters it into standard power-of-2 denominations, and stochastically "drips" them into active P2P CoinJoin pools over time with random delays, breaking temporal heuristics.

```bash
midstate wallet automix --coin <COIN_ID>
```

### CoinJoin P2P Timeouts

CoinJoin (`wallet mix`) operates in phases: `Collecting`, `Signing`, and `CommitSubmitted`. If a peer disconnects or fails to provide a signature within 60 seconds, they are penalized via the node's Bayesian routing system and temporarily banned from the pool, halting the session. Because the final `Reveal` transaction is never broadcast, your inputs remain unspent and cryptographically safe.

## 5. Midstate Axe & Hardware Operations

Midstate runs on bare-metal ARM hardware. The MidstateAxe is a **Raspberry Pi 5** (or a Pi 500 or Compute Module 5): from block 371,500 the proof of work is Midstate Walk, which wants AES instructions, and the Pi 5 is the first Pi that has them. In testing, a Pi 5 at 3.1 GHz with an active cooler made 1,545 Walk attempts a second; at the stock 2.4 GHz expect about 1,200. A Pi 4, Pi 3 or Zero 2 W has no AES instructions: it still runs a full node well, but it mines the Walk at a few percent of a Pi 5.

When the node is running, you can access the local hardware dashboard by navigating a browser to:
`http://127.0.0.1:8545/axe` (or the IP of the device on your local network).

From the dashboard, you can:

1. Reconfigure network Wi-Fi settings (Captive Portal). On Raspberry Pi OS, which runs its network with NetworkManager, the dashboard joins the network through `nmcli`; Buildroot images use `wpa_supplicant`.
2. Toggle between Solo Mining and Decentralized Pool Mining, with a midwimble address for a pool that merge-mines midwimble.
3. See the board, whether it has the AES instructions the Walk needs, and whether its power supply keeps up (`vcgencmd get_throttled`). Under-voltage holds a Pi 5's clock down without saying so anywhere else: use the official 27 W supply.
4. Overclock. The dashboard offers presets for the board it runs on, and limits for its family: 1,500–3,200 MHz and up to +100 mV (`over_voltage_delta`) on a Pi 5, smaller ranges and `over_voltage` up to 6 on older Pis. It writes them to a marked `[all]` block at the end of `config.txt` and reboots. It never sets `force_turbo`, which with any `over_voltage` permanently sets an older Pi's warranty bit. **Fit an active cooler before going past the stock clock.**
5. **Test this unit.** Every core checks it computes the Walk's known answers, counts attempts for five seconds, then checks again while hot. A core that gets one wrong is past what it can do: it would lose shares, which the pool re-checks, and waste power. Test after every overclock. `midstate bench-pow` does the same check from the command line ("known answers: correct on all 4 threads").

## 6. Mining Without a Node (`midstate miner`)

`midstate miner` hashes for a pool and runs nothing else: no node, no chain, no sync. It is what a rig with only hashrate to offer runs, an Axe included.

```bash
midstate miner --pool-url pool.example:3333 --payout-address <mss address> \
    --worker rig1 --midwimble-address mw1… --threads 0
```

### What hashes

From block 371,500 the proof of work is Midstate Walk. It runs on the CPU, on NVIDIA GPUs through CUDA, or on both:

| `--backend` | Midstate Walk | Below block 371,500 (the BLAKE3 chain) |
|---|---|---|
| `auto` (default) | every CUDA GPU **and** the CPU threads | GPUs through wgpu, else the CPU |
| `gpu` | CUDA GPUs only; the CPU if there are none | GPUs through wgpu, else the CPU |
| `cpu` | CPU threads only | CPU threads only |

- `--threads N`: CPU threads (0, the default, uses every core). With `--backend gpu` none are used.
- `--cuda-devices 0,2`: which GPUs (default: all; or `MINER_CUDA_DEVICES`).
- `--cuda-walks N`: walks a GPU runs at once (default: sized to its multiprocessors and free memory; or `MINER_CUDA_WALKS`).
- `MINER_DISABLE_GPU=1` keeps every GPU out, whatever `--backend` says.
- `MINER_WALKS_PER_THREAD=1` to `4` sets how many walks each CPU thread
  steps in turn. Unset, the miner measures 1 to 4 on all its threads before
  its first Walk job (about 6 s) and logs the rates: one on a Pi 5, more on
  CPUs with a lot of cache per core (docs/MIDSTATE_WALK.md).

CUDA needs only the NVIDIA driver: the kernels are built into midstate, and the driver compiles them for the card it finds. Each GPU must reproduce the Walk's known answers before it mines. Every hash a GPU finds below a target is checked again on the CPU before it is sent, so a GPU that goes wrong (an overclock running hot) loses work, never a share or a block, and the log says which card. Where there is no driver, no GPU, or no GPU that passes, the miner says why once and mines on the CPU. The GPUs and the CPU threads never try the same nonce, and all of them drop a job as soon as the pool sends the next one.

`midstate node --mine --backend …` uses the same backends.

### Pools and heat

- `--fallback-pool-url host:port`: a second pool. After three failed tries in a row to reach the first (or a connection that never brings a job), the miner mines on the fallback. Meanwhile it knocks on the first pool every two minutes, a connection opened and closed at once, and goes back as soon as it answers.
- A pool that stops talking without closing the connection is left after five minutes of silence, and a pool that doesn't accept a connection within ten seconds counts as a failed try. A pool that refuses the login (a bad payout or midwimble address) is not tried again until the settings change.
- `--heat-limit 80`: at or above this many degrees Celsius (50–85), the miner drops a hashing thread every 30 seconds, down to none, and adds them back one at a time once the board is 5 °C under the limit. The Pi itself slows its clock at 85 °C whatever this says.

### The dashboard

The miner serves its own dashboard at `http://127.0.0.1:8546/axe`, laid out as a Bitaxe's AxeOS is:

- **Along the top:** the hashrate over the last minute, ten minutes and an hour; efficiency, in attempts per joule; shares accepted and rejected; and the best share's difficulty, this run and ever. The best ever is kept in `miner-best.json`, beside the miner.
- **The chart:** hashrate and temperature over 15 minutes, an hour, 6 hours or a day. The miner keeps a day of history, so the chart survives a reload.
- **Power:** what the board's rails draw, the input and core voltages, and under-voltage. These come from a Raspberry Pi 5's power monitor (`vcgencmd pmic_read_adc`). That is the SoC's side, a little under what the wall supplies.
- **Heat:** temperature against the Pi's 80 °C and 85 °C limits, the fan's speed and duty, and any limits hit.
- **Performance:** the clock, the threads, each backend's part of the attempts (the CPU and each GPU), and the proof of work.
- **Pool:**
  - the connection and how long it has held, the last job and how long the pool takes to answer a share, and reconnects;
  - the share and network difficulty, with how often a share comes at this hashrate, and a block alone;
  - this miner's part of the round, what a pool block would pay it, the pool's fee and miners, and merged mining. Merged mining pauses while the two chains are on different proofs of work: between midwimble's switch at its block 37,300 and midstate's at block 371,500.
- **System:** the board, host name, versions, uptimes, load and memory.
- **Logs:** a tab with the miner's last 500 lines, following new ones, or warnings alone.

A line across the top says when something needs you: no pool connection, no new job from the pool for over three minutes, under-voltage now, or the heat limit holding threads back.

### Settings

The Settings tab changes the miner while it runs:

- **Mining:** the pool and the fallback pool, the payout address, the worker name, the midwimble address, the threads and the heat limit. Each is checked before it is used. New pool settings reconnect at once; new threads restart the job's threads. Saved settings are kept in `miner-settings.toml` in the miner's working directory and replace the command line's whole, at every start too, until **Use the command line's** removes the file. The log says at start which it uses, and the tab shows where the command line differs.
- **Board** (a Raspberry Pi): the clock and the extra voltage, with presets and limits for the board's family as on the node's page (section 5), and on a Pi 5 the fan curve: the Pi's own (on at 50 °C), cooler (on at 40 °C, full at 68 °C), full all the time, or a fixed speed of 20–100% with full speed above 75 °C. Both go into marked `[all]` blocks at the end of `config.txt` and take effect when the Pi restarts; the file as it was is kept in `config.txt.midstate-bak`. **Fit an active cooler before going past the stock clock.**
- **Test this unit:** mining pauses for five seconds while every core checks it computes Midstate Walk's known answers, cold and hot, and counts attempts. Run it after changing the clock: a core that gets an answer wrong loses shares.
- **Restart the Pi.**

The board settings and the restart need root, and the miner should not run as root. Set them up once, on the Pi, as the user the miner runs as:

```bash
sudo /path/to/midstate board-setup
```

This installs a copy of midstate owned by root at `/usr/local/sbin/midstate-axe-board`, and a line in `/etc/sudoers.d/midstate-axe-board` that lets that user run it, and only it, without a password. The copy knows it is the helper by its name and does three things: report itself, write a clock and fan curve it checks against the board's limits itself, and restart the Pi. Run the setup again after installing a new midstate; `sudo midstate board-setup --remove` takes it all away. A service with `NoNewPrivileges=yes` can't use sudo: the tab says so.

- **Access.** It answers this machine only. To open it to your network, give `--dashboard 0.0.0.0:8546`, or `MINER_DASHBOARD`. `--dashboard off` turns it off. On the network, anyone may look; a change is taken only from this machine or the local network, addressed by an IP address or a local name (`midstate5axe`, `midstate5axe.local`) and not a public one, and not sent by another site's page. Anyone on your network can change the settings, as on a Bitaxe.
- **Cost.** The hashing threads only bump counters they already had. A sampler reads them and the board every 5 seconds and keeps a day of it, a few hundred kilobytes. `vcgencmd` runs at most every 10 seconds. The pool's stats are asked for at most every 30 seconds, and only while the page is open.

### As a service

```ini
# /etc/systemd/system/midstate-miner.service
[Unit]
Description=Midstate miner
After=network-online.target
Wants=network-online.target

[Service]
User=midstate
# Where miner-settings.toml and miner-best.json are kept.
WorkingDirectory=/home/midstate
ExecStart=/usr/local/bin/midstate miner --pool-url pool.example:3333 \
    --payout-address <mss address> --worker rig1 --midwimble-address mw1…
# Uncomment to keep GPUs out (a shared desktop, say):
#Environment=MINER_DISABLE_GPU=1
#Environment=MINER_DASHBOARD=0.0.0.0:8546
Restart=always
RestartSec=10
Nice=10

[Install]
WantedBy=multi-user.target
```

`sudo systemctl enable --now midstate-miner`, then `journalctl -u midstate-miner -f` for the log. Settings saved on the dashboard replace these flags at every start until you go back to the command line's; delete `miner-settings.toml` from the working directory to do that from a shell.

## 7. Bonded Proof of Work (from height 460,000)

Bonded PoW (`docs/MIPs/MIP-bonded-pow.md`) is a hard fork at height 460,000: every node must run a release that has it before then. From 530,000 a block's subsidy tapers unless a registered bond with quota left authorizes it, reaching fee-only for unbonded blocks at 659,600. Fees are never touched, and unbonded blocks stay valid.

### Mining with a bond

1. Make a mining key: `midstate bond-key new --out mining.key` prints its root. Keep the file private and never run two nodes with copies of it: each signature uses a one-time leaf, and the node records every leaf in the file before it signs. The default 65,536 leaves last about 45 days of every block on the network; `--height 18` lasts four times as long and loads four times slower.
2. Have bond owners delegate to the root (below).
3. Run `midstate node --mine --bond-key mining.key`. Templates the node builds, for its own miner, for `/block_template` callers and for light-protocol miners, name the delegated bond furthest under its quota, and the node signs each solved block once it has checked its work. `midstate bonds` shows the quota price, the floor and whether this node mines with a key. The node warns when a key has under 1,000 signatures left; make a new key and delegate to it before it runs out.

A pool needs nothing else: `midstate pool` uses its node's templates, and the node signs the blocks the pool submits.

The node's explorer shows the same from the chain: its Bonds page (`?q=bonds`) lists every registered bond with its quota use and the operations waiting for a block, a bond's page shows its record and history, and each block's page shows the bond that authorized it, its subsidy and any royalty it paid. `GET /bond_block/<height>` answers the same per block.

### Registering a bond

A bond is a coin locked with the Midwimble bond script; the desktop wallet keeps each bond's terms in `<wallet>.bonds` beside the wallet file. From 460,000:

```sh
midstate wallet bond-list --path ~/.midstate/wallet.dat
midstate wallet bond-register --path ~/.midstate/wallet.dat --bond <coin id> --mining-root <key root>
```

The command reads the bond's terms from the bond book (or from `--identifier --unlock --owner-pk --value --salt`), finds its owner key (one of the wallet's MSS trees, or the bond's own key derived from the recovery phrase, as the desktop wallet makes it), takes the first owner-key leaf no record has used, saves it as used and queues the registration. It refuses before signing anything if the coin is not unspent, is registered already, or misses the floor or lock. The bond can mine from 20,160 blocks after the registration until 43,200 blocks before it unlocks.

`--mining-key mining.key` reads the root from a key file; leaving both out registers the bond without a miner. `midstate wallet bond-delegate --bond <coin id> --mining-root <root>` (or `--none`) changes who mines with it, from the block after the delegation is mined.

A desktop-wallet bond's owner key has 16 signatures: the registration, the unbond and up to 14 delegations. Keep one for the unbond.

### In the desktop and web wallets

The desktop wallet's Bonds tab shows where bonded mining stands and this computer's mining key. **Make a mining key** makes one in the background (a few minutes; 16,384 signatures, kept under the chain directory in `mining-keys/`) and the app's node loads it: blocks the app's miner finds then carry a bond delegated to it, signed. Each bond card has a Midstate section: **Register with Midstate** delegates the bond to this computer, to another key (a pool's root) or to nobody, and **Change who mines with it** delegates it again. Each uses one of the owner key's signatures, and the wallet refuses the last, which is the unbond's. A bond on the legacy list gets a new reusable address for its royalties, and the card shows the royalty coins held there.

The web wallet does the same on the classic page's bond cards, with a mining key's root pasted in (a pool's, or your own node's from `midstate bond-key new`); its royalties go to the wallet's latest reusable address. Neither wallet can register a rented bond: its owner does.

### The legacy royalty

Bonds registered with Midwimble when bonded PoW was proposed, co-bonds included, are on a fixed list. From 530,000 every block pays 1/64 of its subsidy to one of them, picked by height in proportion to value, for as long as its lock lasts. To receive it, register the bond: `wallet bond-register` gives a listed bond a new reusable MSS payout address in the wallet (or `--payout <address>`), and `wallet scan` finds the royalty coins. A listed bond that never registers is never paid, and its share is never issued.
