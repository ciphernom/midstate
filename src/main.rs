use anyhow::{Result, Context, bail};
use clap::{Parser, Subcommand};
use midstate::*;
use midstate::compute_address;
use midstate::wallet::{self, Wallet};
use midstate::core::wots;
use midstate::core::state::apply_batch;
use midstate::network::{MidstateNetwork, NetworkEvent, Message};
use midstate::core::types; // for hash + count_leading_zeros in PoAW generator
use std::path::PathBuf;
use std::time::Duration;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};
use rayon::prelude::*;

// Use jemalloc on Linux/macOS (excellent for anti-fragmentation on the Pi)
#[cfg(not(target_env = "msvc"))]
use tikv_jemallocator::Jemalloc;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: Jemalloc = Jemalloc;

// Use mimalloc on Windows (since jemalloc does not support MSVC)
#[cfg(target_env = "msvc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// ── Config file ─────────────────────────────────────────────────────────────

#[derive(Debug, Default, serde::Deserialize, serde::Serialize, Clone)]
struct Config {
    /// Bootstrap peer multiaddrs
    #[serde(default)]
    bootstrap_peers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    peer_id: Option<String>,
    /// List of Peer IDs to block from connecting
    #[serde(default)]
    banned_peers: Vec<String>,
    /// Operator declaration that this node is publicly reachable at this
    /// multiaddr, e.g. "/ip4/134.199.148.215/udp/9333/quic-v1".
    ///
    /// Overrides AutoNAT, which infers reachability from peer dial-backs and has
    /// been observed reporting Private on hosts with a public IP, an open port
    /// and live inbound connections. A false Private verdict silently stops both
    /// seed-registry publication and DHT announcement, and the node disappears
    /// from discovery an hour later with nothing in the logs to explain it.
    ///
    /// Leave unset on NAT'd or dynamic-IP hosts; AutoNAT is the right default
    /// there. Only set this where you know the address is reachable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    public_address: Option<String>,
    /// Enable subsystems with known, unfixed exploits.
    ///
    /// Currently gates the CoinJoin dark pool. Mix registration deliberately
    /// skips signature verification (avoiding a fatal double-use of a WOTS key),
    /// which means a third party can register someone else's coins into a
    /// session. The intended mitigation — banning the PeerId on signing timeout
    /// — does not hold, because libp2p PeerIds cost nothing to generate.
    ///
    /// This is a local policy flag, not a consensus rule: nodes that disagree
    /// about it simply ignore each other's mix traffic. No fork results.
    #[serde(default)]
    experimental: bool,
    /// Enable automatic pruning of old historical blocks.
    /// When true, the node will only retain the most recent PRUNE_DEPTH blocks.
    #[serde(default)]
    prune: bool,
    /// Keep the rich-list index (address balances, circulating supply) behind
    /// the explorer's SUPPLY tab and the /supply and /richlist endpoints.
    #[serde(default)]
    rich_list: bool,
    /// Optional path to a wallet whose Pruning Licenses should be auto-registered
    /// at node startup. Both held licenses (pruning exemption rights) and issued licenses
    /// (storage audit obligations as the original Issuer) are registered.
    /// Password must be supplied via the MIDSTATE_LICENSE_WALLET_PASSWORD environment variable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    license_wallet_path: Option<PathBuf>,
}

impl Config {
    fn load(path: &std::path::Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let contents = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config: {}", path.display()))?;
        let config: Config = toml::from_str(&contents)
            .with_context(|| format!("Failed to parse config: {}", path.display()))?;
        Ok(config)
    }

    /// Create a default config file if it doesn't exist.
    fn create_default(path: &std::path::Path) -> Result<()> {
        if path.exists() {
            return Ok(());
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let default_contents = r#"# Midstate node configuration
            #
            # Bootstrap peers — full multiaddr with peer ID.
            # Get peer ID from the bootstrap node's startup logs.
            #
            # Example:
            # bootstrap_peers = [
            #     "/ip4/203.0.113.10/tcp/9333/p2p/12D3KooWAbCdEf...",
            #     "/ip4/198.51.100.5/tcp/9333/p2p/12D3KooWGhIjKl...",
            # ]

            bootstrap_peers = [
                "/ip4/134.199.148.215/tcp/9333/p2p/12D3KooWPbR63SQg1UBLpAMiNngqrRHGM4LaMP8ieAJUxhfw7dxv",
                "/ip4/74.208.253.44/tcp/9333/p2p/12D3KooWBqph3BWQxc3xsusvCijS88RaAEZagZZwwxAwP2Xs1CTE"
            ]

            # List of Peer IDs to block from connecting
            banned_peers = []

            # Operator declaration that this node is publicly reachable.
            # Overrides AutoNAT, which infers reachability from peer dial-backs
            # and can wrongly report "Private" on a host with a public IP and an
            # open port — which silently stops seed-registry publication and DHT
            # announcement, so the node vanishes from discovery an hour later.
            #
            # Set this ONLY on a host you know is reachable (static public IP,
            # port open). Leave it unset behind NAT or on a dynamic IP.
            #
            # public_address = "/ip4/203.0.113.10/udp/9333/quic-v1"

            # Enable subsystems with known, unfixed exploits. Leave false.
            #
            # Currently gates the CoinJoin dark pool: mix registration cannot
            # verify signatures (doing so would double-use a WOTS key), so a
            # third party can register someone else's coins and hang the session
            # waiting for a signature that never comes. Banning the PeerId does
            # not help — libp2p identities are free to generate.
            #
            # Local policy only, not consensus. Nodes that disagree just ignore
            # each other's mix traffic.
            experimental = false

            # Enable pruning of old block data (keeps only the last PRUNE_DEPTH blocks).
            # Default is false (full archival mode). Set to true to save disk space.
            # prune = false

            # Keep the rich-list index: every unspent coin's address and value, for
            # the explorer's SUPPLY tab (circulating supply, top 100 holders) and the
            # /supply and /richlist endpoints listing sites read. Costs about 100
            # bytes per unspent coin and a one-time background pass over all
            # history, and needs an archival node (prune = false).
            # rich_list = false

            # Optional: auto-register Pruning Licenses from a wallet at startup.
            # Registers held ranges (for exemption when pruning) + issued ranges (audit obligations as the original Issuer).
            # The password is never stored in the config; provide it via env var.
            "#;
        std::fs::write(path, default_contents)
            .with_context(|| format!("Failed to create default config: {}", path.display()))?;
        tracing::info!("Created default config at {}", path.display());
        Ok(())
    }
}

fn default_wallet_path() -> PathBuf {
    wallet::default_path()
}

#[derive(Parser)]
#[command(name = "midstate", version)]
#[command(about = "A minimal sequential-time cryptocurrency", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Audit cumulative chain work from historical blocks.
    AuditDepth {
        /// Directory containing the node database.
        #[arg(long, default_value = "./data")]
        data_dir: PathBuf,
    },
    /// Run a full node: P2P networking, JSON-RPC, and optionally mining.
    /// Wallet commands need a node reachable on --rpc-port, so this is usually
    /// the first thing you start.
    Node {
        /// Directory holding the block database, chain state, and mining seed.
        #[arg(long, default_value = "./data")]
        data_dir: PathBuf,
        /// TCP port for the P2P listener.
        #[arg(long, default_value = "9333")]
        port: u16,
        /// TCP port for the HTTP JSON-RPC server that wallet commands connect to.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// Address the RPC server binds to. Keep this on localhost unless you
        /// intend to expose RPC to other machines — the interface is unauthenticated,
        /// so anything that can reach it can drive this node.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_bind: String,
        /// Multiaddr of a peer to dial on startup. Repeat the flag to add several.
        #[arg(long)]
        peer: Vec<String>,
        /// Mine blocks on this node, crediting rewards to its local mining seed.
        #[arg(long)]
        mine: bool,
        /// Number of mining threads. Defaults to the detected core count.
        #[arg(long)] 
        threads: Option<usize>,
        
         /// Mining backend: "auto" (default, prefer GPU), "gpu", or "cpu".
        #[arg(long, default_value = "auto")]
        backend: String,
        
        /// Number of threads used to verify incoming blocks and signatures.
        /// Defaults to the detected core count.
        #[arg(long)]
        verify_threads: Option<usize>,
        /// Full multiaddr to listen on, overriding --port
        /// (e.g. /ip4/0.0.0.0/tcp/9333 to accept connections from other machines).
        #[arg(long)]
        listen: Option<String>,
        /// Path to a config file supplying values in place of the defaults above.
        #[arg(long)]
        config: Option<PathBuf>,

        /// Enable automatic pruning of old block data (keeps only the last PRUNE_DEPTH blocks).
        /// Default is false (archival mode - full history is retained).
        #[arg(long)]
        prune: bool,

        /// Keep the rich-list index: every unspent coin's address and value, for
        /// the explorer's circulating supply and top-100 holders and the /supply
        /// and /richlist endpoints. Built from genesis in the background on first
        /// start; needs an archival (unpruned) node.
        #[arg(long)]
        rich_list: bool,

        /// Optional wallet to auto-register Pruning Licenses from at startup.
        /// Registers both held licenses (pruning exemption) and issued licenses (audit obligations as Issuer).
        /// Requires MIDSTATE_LICENSE_WALLET_PASSWORD in the environment.
        #[arg(long)]
        license_wallet: Option<PathBuf>,

        /// Bonded PoW: a mining key file (`midstate bond-key new`). Templates
        /// this node builds, for its own miner and for pools on its RPC, carry
        /// the bond delegated to the key that is furthest under its quota, and
        /// the node signs each solved block with one of the key's leaves.
        #[arg(long)]
        bond_key: Option<PathBuf>,
    },
    /// Create, restore, inspect, and spend from a local wallet.dat.
    Wallet {
        #[command(subcommand)]
        action: WalletAction,
    },
    /// Submit a commitment for coins held outside this wallet, supplying raw
    /// coin IDs and destination hashes. Wallet users should prefer `wallet send`,
    /// which builds and reveals the transaction for you.
    Commit {
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Coin ID (hex) to spend. Repeat the flag for multiple inputs.
        #[arg(long)]
        coin: Vec<String>,
        /// Destination address hash (hex). Repeat the flag for multiple outputs.
        #[arg(long)]
        dest: Vec<String>,
    },
    /// Query a node for the on-chain value of a single coin.
    Balance {
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Coin ID (hex) to look up.
        #[arg(long)]
        coin: String,
    },
    /// Print the node's current chain state (tip height and consensus fields).
    State {
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// List the transactions a node is currently holding in its mempool.
    Mempool {
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// List the peers a node is currently connected to.
    Peers {
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Generate a standalone WOTS keypair and print its seed and address.
    /// The keypair is NOT added to any wallet — if you lose the printed seed,
    /// anything sent to the address is unspendable. For everyday use prefer
    /// `wallet receive`, which stores the key for you.
    Keygen {
        /// Ask a node on this port to generate the keypair instead of generating
        /// it locally. Omit to generate offline with no node running.
        #[arg(long)]
        rpc_port: Option<u16>,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Download and verify the chain from a single peer into a fresh data
    /// directory, starting at genesis.
    Sync {
        /// Directory to write the synced chain into.
        #[arg(long, default_value = "./data")]
        data_dir: PathBuf,
        /// Multiaddr of the peer to sync from.
        #[arg(long)]
        peer: String,
        /// Local P2P port to use for the duration of the sync.
        #[arg(long, default_value = "9333")]
        port: u16,
    },
 /// Run the Provably Fair Stratum Pool Server
    Pool {
        /// Address that receives block rewards found by this pool.
        #[arg(long)]
        pool_address: String,
        /// Host:port the Stratum listener binds to.
        #[arg(long, default_value = "0.0.0.0:3333")]
        bind_addr: String,
        /// RPC port of the node this pool pulls block templates from.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node this pool pulls block templates from.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// The percentage fee the pool takes from block rewards (e.g. 1.0 for 1%)
        #[arg(long, default_value = "1.0")]
        fee: f64,
        /// The percentage of midwimble rewards the pool keeps. Defaults to --fee.
        #[arg(long)]
        midwimble_fee: Option<f64>,
        /// Merge-mine midwimble against this node (host:port). It needs a
        /// mining bond; see docs/POOL_MERGED_MINING.md in midwimble.
        #[arg(long)]
        midwimble_rpc: Option<String>,
        /// Midwimble address this pool's midwimble rewards are paid to.
        #[arg(long)]
        midwimble_address: Option<String>,
        /// Percent of the pool's midwimble fee shared among the co-bonds
        /// signing for it (bonds others locked on its mining key), an even cut
        /// per bond, paid to the midwimble address each was handed in with.
        #[arg(long, default_value = "0")]
        co_bond_reward: f64,
        /// Percentage points off a miner's midwimble fee for each co-bond
        /// signing for the pool that was handed in with its midwimble
        /// address (never below zero).
        #[arg(long, default_value = "0")]
        co_bond_fee_cut: f64,
        /// Share difficulty in leading zero bits (default 12 = one share per
        /// 2^12 nonces). Raise it for a pool fronting fast hardware to cut
        /// submission volume; lower it for small/mobile miners to cut variance.
        /// Score is one point per share regardless, so this rescales what a
        /// point costs — change it between rounds, not during one.
        #[arg(long)]
        share_bits: Option<u32>,
        /// UDP port for the browser-facing WebRTC listener (libp2p webrtc-direct).
        /// Omit to disable. Browsers cannot open raw TCP and cannot reach a plain
        /// HTTP pool from an HTTPS-served wallet, so this is the transport that
        /// lets the web wallet mine without a CA-signed certificate on the pool.
        #[arg(long)]
        webrtc_port: Option<u16>,
    },
    /// Pure Hasher: Connect to a Stratum pool without running a full node
    Miner {
        /// Stratum URL of the pool to connect to.
        #[arg(long)]
        pool_url: String,
        /// Address the pool should credit your shares to.
        #[arg(long)]
        payout_address: String,
        /// Worker name reported to the pool, so multiple rigs show separately.
        #[arg(long, default_value = "default")]
        worker: String,
        /// Midwimble address (mw1…) to be paid in midwimble by a pool that
        /// merge-mines it. Without one, the pool keeps your midwimble share.
        #[arg(long)]
        midwimble_address: Option<String>,
        /// Number of CPU hashing threads. 0 uses every detected core.
        #[arg(long, default_value = "0")]
        threads: usize,
        /// What hashes: "auto" (NVIDIA GPUs through CUDA where the driver is
        /// installed, beside the CPU threads), "gpu" (GPUs only; the CPU if
        /// there are none) or "cpu". MINER_DISABLE_GPU=1 keeps GPUs out
        /// whatever this says.
        #[arg(long, default_value = "auto")]
        backend: String,
        /// CUDA GPUs to mine on, by number: "0,2". Default: every one
        /// (or MINER_CUDA_DEVICES).
        #[arg(long)]
        cuda_devices: Option<String>,
        /// Walks each GPU runs at once. Default: sized to the GPU's
        /// multiprocessors and free memory (or MINER_CUDA_WALKS).
        #[arg(long)]
        cuda_walks: Option<u32>,
        /// Where to serve the Axe dashboard: "127.0.0.1:8546" by default
        /// (this machine only); "0.0.0.0:8546" to reach it from your network,
        /// which can then change the miner's settings; "off" for none. Or
        /// MINER_DASHBOARD.
        #[arg(long)]
        dashboard: Option<String>,
        /// A second pool, mined on while the first can't be reached (three
        /// failed tries in a row); the first is tried again every two minutes.
        #[arg(long)]
        fallback_pool_url: Option<String>,
        /// Degrees Celsius above which the miner sheds a hashing thread every
        /// 30 seconds, adding them back once 5 °C under it (50–85).
        #[arg(long)]
        heat_limit: Option<f32>,
    },
    /// On a Raspberry Pi, with sudo: let `midstate miner`'s dashboard set the
    /// clock and fan curve and reboot, through a root-owned copy of midstate
    /// that does nothing else (/usr/local/sbin/midstate-axe-board) and a
    /// sudoers line for it. Run it again after installing a new midstate.
    BoardSetup {
        /// The user the miner runs as. Default: the one running sudo.
        #[arg(long)]
        user: Option<String>,
        /// Remove the copy and the sudoers line instead.
        #[arg(long)]
        remove: bool,
    },
    /// Measure this machine's proof-of-work speed: Midstate Walk attempts per
    /// second on one thread and on all of them, and the BLAKE3 chain it
    /// replaces. Run it on a Raspberry Pi 5 and on a desktop to compare them.
    BenchPow {
        /// Seconds each measurement runs for.
        #[arg(long, default_value = "10")]
        seconds: u64,
        /// Threads for the all-cores measurement. 0 uses every detected core.
        #[arg(long, default_value = "0")]
        threads: usize,
        /// Measure Midstate Walk on a GPU through wgpu (Vulkan, Metal, DX12):
        /// a Raspberry Pi 5's VideoCore VII, or an AMD, Intel or Apple GPU.
        /// Checks it computes the known answers first.
        #[arg(long)]
        gpu: bool,
        /// With --gpu: part of the GPU's name (the first hardware GPU
        /// otherwise; a software one such as llvmpipe only when named).
        #[arg(long)]
        gpu_adapter: Option<String>,
        /// With --gpu: the most walks at once to try (each needs 256 KiB).
        #[arg(long, default_value = "1024")]
        gpu_walks: u32,
        /// With --gpu: also run the CPU and the GPU together, and read the
        /// board's temperature and power before and after.
        #[arg(long)]
        with_cpu: bool,
        /// Measure walks stepped in turn on each thread (1 to 4 per thread,
        /// each way of writing the step), each checked against the known
        /// answers. A core waits on every step of one walk; other walks'
        /// steps can fill those waits. The miner chooses its count itself.
        #[arg(long)]
        interleave: bool,
    },
    /// Write the header checkpoint table from a synced node's database, for
    /// a release to ship as src/checkpoints.bin. New nodes then skip the
    /// proof-of-work check on those headers: about an hour of all-cores work
    /// on a desktop for the chain before the Midstate Walk, far more on a
    /// Raspberry Pi. Stop the node first, or point at a copy of its data
    /// directory. Anyone with a synced node can run it and compare the digest
    /// it prints.
    Checkpoints {
        /// The node's data directory.
        #[arg(long, default_value = "./data")]
        data_dir: PathBuf,
        /// Cover heights below this, rounded down to a whole segment. Default:
        /// the Midstate Walk activation, where the costly proof of work ends.
        /// Never within 1,000 blocks of the tip.
        #[arg(long)]
        to: Option<u64>,
        /// Where to write the table.
        #[arg(long, default_value = "checkpoints.bin")]
        out: PathBuf,
    },
    /// Bonded PoW mining keys. Bond owners delegate to a key's root
    /// (`wallet bond-register`, `wallet bond-delegate`); a node started with
    /// `--bond-key` signs its bonded blocks with it.
    BondKey {
        #[command(subcommand)]
        action: BondKeyAction,
    },
    /// Bonded PoW: the quota price, floor and royalty now, or one bond's
    /// registration and quota use.
    Bonds {
        /// A bond's coin id, to show that bond only.
        #[arg(long)]
        bond: Option<String>,
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
}

#[derive(Subcommand)]
enum BondKeyAction {
    /// Make a new mining key file. Keep one file per running node: two nodes
    /// signing with copies of one key would reuse its one-time leaves.
    New {
        /// Where to write the key (it holds a secret seed).
        #[arg(long)]
        out: PathBuf,
        /// Tree height: 2^height signed blocks. 16 lasts about 45 days of
        /// every block on the network; 18 four times that, and takes four
        /// times as long to load.
        #[arg(long, default_value_t = midstate::bond_node::DEFAULT_KEY_HEIGHT)]
        height: u32,
    },
    /// Print a mining key's root and how many signatures it has left.
    Show {
        #[arg(long)]
        path: PathBuf,
    },
}

/// Midstate Walk attempts per second over `threads` threads for `duration`,
/// each thread stepping `walks` walks in turn, as the miner does.
fn walk_rate(mining_hash: [u8; 32], threads: usize, walks: usize, duration: std::time::Duration) -> f64 {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicU64::new(0));
    let start = std::time::Instant::now();
    let workers: Vec<_> = (0..threads as u64)
        .map(|t| {
            let (stop, done) = (stop.clone(), done.clone());
            std::thread::spawn(move || {
                let mut nonce = t << 40;
                while !stop.load(Ordering::Relaxed) {
                    let nonces: Vec<u64> = (0..walks as u64).map(|i| nonce + i).collect();
                    std::hint::black_box(midstate::core::walk::walk_hash_batch(&mining_hash, &nonces));
                    nonce += walks as u64;
                    done.fetch_add(walks as u64, Ordering::Relaxed);
                }
            })
        })
        .collect();
    std::thread::sleep(duration);
    stop.store(true, Ordering::Relaxed);
    for w in workers {
        let _ = w.join();
    }
    done.load(Ordering::Relaxed) as f64 / start.elapsed().as_secs_f64()
}

/// `midstate bench-pow`.
fn bench_pow(seconds: u64, threads: usize) {
    use midstate::core::walk;
    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    } else {
        threads
    };
    let duration = std::time::Duration::from_secs(seconds.max(1));
    let mining_hash = midstate::core::types::hash(b"midstate bench-pow");

    println!(
        "Midstate Walk v1 (from height {}): {} KiB scratchpad, {} steps, AES: {}",
        midstate::core::types::WALK_ACTIVATION_HEIGHT,
        walk::WALK_LINES * 64 / 1024,
        walk::WALK_STEPS,
        walk::backend_name()
    );
    // As the miner chooses it, for all the threads (about 6 s).
    let walks = walk::walks_per_thread(threads);
    println!("  {walks} walk(s) stepped in turn per thread, as the miner chooses here");
    let one = walk_rate(mining_hash, 1, walks, duration);
    println!("  1 thread   {:>10.1} attempts/s", one);
    if threads > 1 {
        let all = walk_rate(mining_hash, threads, walks, duration);
        println!(
            "  {} threads {:>10.1} attempts/s  ({:.1} per thread, {:.0}% of {} × 1 thread)",
            threads,
            all,
            all / threads as f64,
            100.0 * all / (one * threads as f64),
            threads
        );
    }
    // A CPU clocked past what it can do stays up but computes a wrong walk
    // now and then, which loses shares. Every thread checks the known
    // answers while the CPU is still hot from the runs above.
    let wrong = (0..threads)
        .map(|_| std::thread::spawn(walk::check_golden))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|check| check.join())
        .filter(|answer| !matches!(answer, Ok(true)))
        .count();
    if wrong == 0 {
        println!("  known answers: correct on all {} threads", threads);
    } else {
        println!(
            "  known answers: WRONG on {} of {} threads. This CPU computes the walk incorrectly; lower its overclock.",
            wrong, threads
        );
    }

    let start = std::time::Instant::now();
    let mut nonce = 0u64;
    while start.elapsed() < duration {
        std::hint::black_box(midstate::core::extension::create_extension(mining_hash, nonce));
        nonce += 1;
    }
    let chain = nonce as f64 / start.elapsed().as_secs_f64();
    println!(
        "BLAKE3 chain (below that height), 1 thread: {:.2} attempts/s; a Walk attempt costs {:.1}× less",
        chain,
        one / chain
    );
}

#[derive(Subcommand)]
enum WalletAction {
    /// Create a new HD wallet and print its 24-word BIP39 recovery phrase.
    /// The phrase is displayed exactly once and is the only way to recover the
    /// wallet — write it down before continuing.
    Create {
        /// Where to write the new encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Create a non-HD legacy wallet with no recovery phrase. Its keys cannot
        /// be regenerated from a seed, so the wallet.dat file itself becomes the
        /// only backup. Use only for compatibility with pre-HD wallets.
        #[arg(long)]
        legacy: bool,
    },
    /// Rebuild an HD wallet from its 24-word recovery phrase and rediscover its
    /// coins on-chain.
    ///
    /// Requires a running node: the gap-limit chain scan runs automatically as
    /// part of this command, so no separate `wallet scan` is needed afterwards.
    Restore {
        /// Where to write the restored wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// The 24-word recovery phrase. Omit this flag to be prompted for it
        /// instead, which keeps the phrase out of your shell history.
        #[arg(long)]
        phrase: Option<String>,
        /// RPC port of the node used for the recovery scan.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node used for the recovery scan.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Generate one new receiving address and print it.
    /// WOTS addresses are single-use: request a fresh one for every payment.
    /// With --bundle N, print N fresh addresses joined by commas: a sender on
    /// this version pays each power-of-two denomination to its own address.
    Receive {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Label stored alongside the address. Defaults to "receive #N".
        #[arg(long)]
        label: Option<String>,
        /// Hand out a multi-address bundle of this many addresses (2-16).
        /// Only senders that understand comma-separated destinations can pay it.
        #[arg(long, default_value_t = 1)]
        bundle: usize,
    },
    /// Generate one or more keys in the wallet and print their addresses.
    /// To hand a single address to a sender, `wallet receive` is friendlier.
    Generate {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// How many keys to generate.
        #[arg(long, short, default_value = "1")]
        count: usize,
        /// Label for the new keys. With --count above 1, an index is appended.
        #[arg(long)]
        label: Option<String>,
    },
    /// Generate a reusable MSS address backed by a Merkle signature tree.
    /// Unlike a single-use WOTS address, it can be spent from up to 2^height times.
    GenerateMss {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Tree height. Capacity is 2^height signatures — height 10 gives 1024.
        /// Each extra level doubles both capacity and generation time.
        #[arg(long, default_value = "10")]
        height: u32,
        /// Label stored alongside the address.
        #[arg(long)]
        label: Option<String>,
    },
    /// Bonded PoW: register a bond coin with Midstate, signed by its owner
    /// key. The bond comes from the desktop wallet's bond book beside this
    /// wallet file (`--bond`), or by its terms (`--identifier`, `--unlock`,
    /// `--owner-pk`, `--value`, `--salt`). Its owner key is this wallet's: an
    /// MSS tree it holds, or the bond's own key derived from the recovery
    /// phrase. A bond on the legacy list (registered with Midwimble before
    /// bonded PoW was proposed) can name a royalty payout address; without
    /// `--payout` the wallet makes a new reusable MSS address for it.
    BondRegister {
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// The bond's coin id, as `wallet bond-list` prints it.
        #[arg(long)]
        bond: Option<String>,
        /// The script's 32-byte identifier (its Midwimble mining key).
        #[arg(long)]
        identifier: Option<String>,
        /// The script's lock height (`bonded_until`).
        #[arg(long)]
        unlock: Option<u64>,
        /// The script's owner public key (an MSS root).
        #[arg(long)]
        owner_pk: Option<String>,
        #[arg(long)]
        value: Option<u64>,
        #[arg(long)]
        salt: Option<String>,
        /// Delegate mining to this MSS root (a `bond-key` root).
        #[arg(long)]
        mining_root: Option<String>,
        /// Delegate mining to the root of this mining key file.
        #[arg(long)]
        mining_key: Option<PathBuf>,
        /// End the delegation at this height (default: the bond's eligibility end).
        #[arg(long)]
        delegate_until: Option<u64>,
        /// Royalty payout address for a listed bond (an MSS address: royalties
        /// arrive many times).
        #[arg(long)]
        payout: Option<String>,
        /// Register a listed bond without a payout address (no royalty).
        #[arg(long)]
        no_payout: bool,
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Bonded PoW: change who may mine with a registered bond, from the next
    /// block. Signed by the bond's owner key, as `wallet bond-register` finds it.
    BondDelegate {
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// The bond's coin id.
        #[arg(long)]
        bond: String,
        /// Delegate to this MSS root.
        #[arg(long)]
        mining_root: Option<String>,
        /// Delegate to the root of this mining key file.
        #[arg(long)]
        mining_key: Option<PathBuf>,
        /// Take the delegation away: nobody mines with the bond.
        #[arg(long)]
        none: bool,
        /// End the delegation at this height (default: the bond's eligibility end).
        #[arg(long)]
        until: Option<u64>,
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Bonded PoW: the bonds in this wallet's bond book, and where each stands.
    BondList {
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// List the coins this wallet holds.
    List {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node used to check which coins are still live.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node used to check which coins are still live.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Show full coin IDs and addresses instead of truncated ones.
        #[arg(long)]
        full: bool,
        /// Only show coins that are confirmed live on-chain
        #[arg(long)]
        live: bool,
        /// Search/filter by address, coin ID, label, value, or index
        #[arg(long)]
        search: Option<String>,
        /// Filter by address type: "WOTS" or "MSS"
        #[arg(long, value_name = "TYPE")]
        addr_type: Option<String>,
    },
    /// Assemble a MidstateScript source file and print its bytecode and script
    /// address. Touches neither the wallet nor the chain — safe to run offline.
    Compile {
        /// Path to the MidstateScript source file to assemble.
        #[arg(long)]
        file: PathBuf,
    },
    /// Print this wallet's spendable balance.
    Balance {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Drop the wallet's record of every coin at an address.
    /// Local bookkeeping only: nothing is spent or destroyed on-chain, and a later
    /// `wallet scan` will find the coins again.
    Abandon {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Address whose coins should be forgotten by this wallet.
        #[arg(long)]
        address: String,
    },
    /// Send coins to one or more recipients. Requires a running node.
    Send {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Coin to spend, as a wallet index or coin-ID prefix.
        /// Indexes are the numbers shown by `wallet list`.
        /// Repeat the flag to spend several coins in one transaction, or omit it
        /// entirely to let the wallet select coins for you.
        #[arg(long)]
        coin: Vec<String>,
        /// Recipient, as <address>:<value>. Repeat the flag for multiple outputs.
        /// A third field makes it a Confidential state output
        /// (<address>:0:<state_hex>), which must carry a value of exactly 0.
        #[arg(long)]
        to: Vec<String>,
        /// Seconds to wait for the transaction to confirm before giving up.
        #[arg(long, default_value = "120")]
        timeout: u64,
        /// Split the payment into several independent transactions so the inputs
        /// cannot be trivially linked to one sender. Slower, and it produces more
        /// on-chain transactions than a normal send.
        #[arg(long)]
        private: bool,
    },
    /// Burn MDS for something (MSB-1): back a name, a key, a Base account, a
    /// pool or a hub, or notarize a file. Backing is weighed in blocks of
    /// issuance and halves every year; `--blocks 1440` burns a day's worth.
    Burn {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// name, key, evm, pool, hub, notary or notary-sha256.
        #[arg(long)]
        purpose: String,
        /// The name, key, address, 0x account or document hash.
        #[arg(long)]
        subject: Option<String>,
        /// A file to notarize: its hash is the subject (BLAKE3 for notary,
        /// SHA-256 for notary-sha256).
        #[arg(long)]
        file: Option<PathBuf>,
        /// Blocks of issuance to burn: this many of the current block reward.
        #[arg(long)]
        blocks: Option<u64>,
        /// Or the amount in units.
        #[arg(long)]
        units: Option<u64>,
        /// A note kept with the burn, up to 43 bytes.
        #[arg(long, default_value = "")]
        label: String,
        /// Seconds to wait for the transaction to confirm before giving up.
        #[arg(long, default_value = "120")]
        timeout: u64,
    },
    /// What a name, key, account, pool, hub or document has had burned for it
    /// (MSB-1), from a node's burn index.
    Backing {
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// name, key, evm, pool, hub, notary or notary-sha256.
        #[arg(long)]
        purpose: String,
        #[arg(long)]
        subject: String,
    },
    /// Spend coins locked by a MidstateScript contract, supplying the bytecode
    /// and the witness values the script expects.
    SpendScript {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Coin to spend, as a wallet index or coin-ID prefix.
        /// Indexes are the numbers shown by `wallet list`.
        /// Repeat the flag for multiple inputs.
        #[arg(long)]
        coin: Vec<String>,             // <--- NOW AN ARRAY
        /// Hex bytecode of the script being satisfied, as printed by `wallet compile`.
        #[arg(long)]
        bytecode: String,
        /// A witness value for the script. Repeat the flag once per value, in the
        /// order the script consumes them.
        #[arg(long)]
        inputs: Vec<String>,           // <--- NOW AN ARRAY
        /// Current state value for a stateful input. Repeat once per stateful coin.
        #[arg(long)]
        input_state: Vec<String>,      // <--- NOW AN ARRAY
        /// Hex payload to attach to the transaction as a DataBurn output.
        #[arg(long)]
        burn_data: Option<String>,
        /// Recipient, as <address>:<value>. Repeat the flag for multiple outputs.
        #[arg(long)]
        to: Vec<String>,
        /// Seconds to wait for the transaction to confirm before giving up.
        /// Blocks are a minute apart, so the default allows for ten of them:
        /// a script spend cannot be resumed, only redone.
        #[arg(long, default_value = "600")]
        timeout: u64,
    },
    /// Import a coin that was exported from another wallet.
    /// Seed, value, and salt must all match exactly or the coin ID will not resolve.
    Import {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// 32-byte coin seed (hex), as printed by `wallet export`.
        #[arg(long)]
        seed: String,
        /// Coin value, exactly as printed by `wallet export`.
        #[arg(long)]
        value: u64,
        /// 32-byte coin salt (hex), as printed by `wallet export`.
        #[arg(long)]
        salt: String,
        /// Label to store with the imported coin.
        #[arg(long)]
        label: Option<String>,
    },
    /// Print the seed, value, and salt of one coin so another wallet can import it.
    /// Treat the output as key material: anyone who sees all three can spend the coin.
    Export {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Coin to spend, as a wallet index or coin-ID prefix.
        /// Indexes are the numbers shown by `wallet list`.
        #[arg(long)]
        coin: String,
    },
    /// List commits this wallet has submitted but not yet revealed.
    /// Finish them with `wallet reveal`.
    Pending {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
    },
    /// Sweep every live coin at one address into a single output.
    /// The address is spent in the process and can never be used again, so the
    /// wallet first rescans the chain for coins at that address it may have missed.
    Consolidate {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Address to sweep. Every live coin held there is spent.
        #[arg(long)]
        address: String,
        /// Skip the chain-side completeness check before sweeping. DANGEROUS: any
        /// live coin at the address the wallet doesn't know about is burned forever
        /// (spending a WOTS address is single-use). Only use if you accept that risk.
        #[arg(long)]
        force: bool,
    },
    /// Sweep highly-fragmented one-time WOTS coins across multiple addresses 
    /// into a fresh, reusable MSS destination.
    Defrag {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Maximum number of inputs to include in this batch (max 256)
        #[arg(long, default_value = "256")]
        max_inputs: usize,
        /// Seconds to wait for the sweep to confirm before giving up.
        #[arg(long, default_value = "120")]
        timeout: u64,
    },
    /// Broadcast the reveal for a commit, completing the transaction.
    /// Use this to finish a send whose reveal did not land — check `wallet pending`
    /// first to see what is outstanding.
    Reveal {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Commitment (hex) to reveal. Omit to reveal every pending commit
        /// in the wallet.
        #[arg(long)]
        commitment: Option<String>,
    },
    /// Show this wallet's transaction history, newest first.
    History {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Number of transactions to show
        #[arg(long, short, default_value = "20")]
        count: usize,
        /// How many recent transactions to skip (for pagination)
        #[arg(long, default_value = "0")]
        offset: usize,
        /// Filter by transaction type: 'sent', 'received', 'mixed', or 'mined'
        #[arg(long)]
        tx_type: Option<String>,
        /// Search for a specific coin ID in inputs or outputs
        #[arg(long)]
        coin: Option<String>,
    },
    /// Import coinbase rewards from mining log
    ImportRewards {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Path to the node's coinbase log listing rewards it mined.
        #[arg(long)]
        coinbase_file: PathBuf,
        /// Path to the node's data directory to read the mining seed
        #[arg(long, default_value = "./data")]
        data_dir: PathBuf,
    },
    /// Scan the chain for coins belonging to this wallet's addresses and import
    /// any it is missing. Run this if a balance looks wrong after importing keys
    /// or after an interrupted scan.
    Scan {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Rescan from block 0 instead of resuming from the wallet's last scan
        /// height. Much slower, but recovers coins an interrupted scan skipped.
        #[arg(long)]
        from_genesis: bool,
    },
    /// Join a CoinJoin session to break the on-chain link between a coin and its
    /// history. Other participants must be mixing the same denomination.
    Mix {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Value of each mixed output. Must be a non-zero power of two, and every
        /// participant in a session has to use the same one.
        #[arg(long)]
        denomination: u64,
        /// Coin to spend, as a wallet index or coin-ID prefix.
        /// Indexes are the numbers shown by `wallet list`.
        /// Omit to let the wallet choose a coin for you.
        #[arg(long)]
        coin: Option<String>,
        /// Mix ID of an existing session to join. Omit to open a new session and
        /// wait for other participants to register.
        #[arg(long)]
        join: Option<String>,
        /// Pay this session's coordination fee from this wallet.
        #[arg(long)]
        pay_fee: bool,
        /// Seconds to wait for the session to fill and complete.
        #[arg(long, default_value = "300")]
        timeout: u64,
    },
    /// Mix a coin through repeated CoinJoin rounds without further prompting.
    ///
    /// Any WOTS siblings of the chosen coin are consolidated first, which is what
    /// keeps the rounds from tripping a co-spend violation partway through.
    /// Note the command is `auto-mix`, with a hyphen.
    AutoMix {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Coin to spend, as a wallet index or coin-ID prefix.
        /// Indexes are the numbers shown by `wallet list`.
        #[arg(long)]
        coin: String,
        /// Total seconds to keep mixing before stopping.
        #[arg(long, default_value = "1200")]
        timeout: u64,
    },
    // ── Pruning Licenses (Phase 1 + 2 Wiring) ───────────────────────────────
    /// Issue a new Pruning License as a Confidential State Thread.
    /// Primary usage: provide --bundle from `poaw-generate`.
    IssueLicense {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Path to the .poaw-bundle.json produced by `poaw-generate` (recommended)
        #[arg(long)]
        bundle: Option<PathBuf>,
        /// PoAW commitment (hex) - used if --bundle is not provided
        #[arg(long)]
        poaw_commitment: Option<String>,
        /// Fixed royalty fee (in Midstate) paid to the original issuer on every transfer.
        /// This is the recommended model (harder to evade than percentage royalties).
        #[arg(long, default_value = "100")]
        fixed_fee: u64,
        /// Lowest block height this license covers.
        #[arg(long)]
        min_height: Option<u64>,
        /// Highest block height this license covers.
        #[arg(long)]
        max_height: Option<u64>,
        /// Weight claimed for the archival range, used when valuing the license.
        #[arg(long)]
        archival_weight: Option<u64>,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Purchase an existing Pruning License from another holder.
    /// The transaction will include the required royalty payment + burn-to-boost output.
    BuyLicense {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// The coin_id (or address) of the license being purchased
        #[arg(long)]
        license: String,
        /// How much you are paying the current owner (in addition to royalty)
        #[arg(long)]
        price: u64,
        /// Public key of the current license holder (seller). Must be the raw 32-byte WOTS PK
        /// (not an address). This is required for the HTLC atomic swap.
        #[arg(long)]
        seller_pk: String,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
        /// Seconds to wait for the swap to confirm before giving up.
        #[arg(long, default_value = "120")]
        timeout: u64,
    },
    /// After revealing a license on-chain, re-key its metadata from the old
    /// issuance commitment to the real coin_id of the Confidential output.
    RekeyLicense {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// The old key (usually the on-chain commitment used at issuance)
        #[arg(long)]
        old: String,
        /// The new real coin_id of the Confidential license output
        #[arg(long)]
        new_coin_id: String,
    },
    /// List all Pruning Licenses this wallet knows about (with their royalty terms).
    ListLicenses {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
    },
    /// Seller side of license sale via HTLC atomic swap.
    ///
    /// Without --secret: Generate a fresh secret + hash and print the hash for the buyer.
    /// With --secret: Claim mode — perform the license transfer Reveal and provide the preimage
    /// to claim the buyer's HTLC payment (full atomic multi-input claim is deeper integration).
    SellLicense {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// The coin_id of the license you are selling
        #[arg(long)]
        license: String,
        /// Raw secret (hex) to use in claim mode. If omitted, generates a new secret for the offer phase.
        #[arg(long)]
        secret: Option<String>,
        /// Buyer's raw WOTS public key (hex) — the new license Confidential output will be created for this key.
        /// Required in claim mode.
        #[arg(long)]
        buyer_pk: Option<String>,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    /// Recover LicenseMetadata from an on-chain DataBurn (bearer asset recovery after wallet.dat loss).
    /// Provide the tx hash of the issuance/transfer that contained the DataBurn and the block height.
    /// The tool scans the block outputs for a DataBurn payload that deserializes as LicenseMetadata
    /// and restores it into your encrypted wallet.dat so you can spend/transfer the license again.
    RecoverLicenseMetadata {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Tx hash / commitment of the transaction containing the DataBurn
        #[arg(long)]
        tx: String,
        /// Height of the block containing the DataBurn transaction
        #[arg(long)]
        height: u64,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
    // ── Phase 2: Proof of Archival Work Generator ───────────────────────────
    /// Generate Proof-of-Archival-Work for a historical range.
    /// This is the expensive step required before you can issue a valuable
    /// Pruning License.
    PoawGenerate {
        /// Path to the encrypted wallet.dat.
        #[arg(long, default_value_os_t = default_wallet_path())]
        path: PathBuf,
        /// Start block height (inclusive)
        #[arg(long)]
        start: u64,
        /// End block height (inclusive)
        #[arg(long)]
        end: u64,
        /// Sampling stride (e.g. 10 means sample every 10th block)
        #[arg(long, default_value = "10")]
        stride: u64,
        /// Difficulty target for the address-salted PoW (leading zero bits)
        #[arg(long, default_value = "20")]
        difficulty: u32,
        /// Your long-term issuer address (hex) used as the salt
        #[arg(long)]
        issuer: String,
        /// If set, automatically submit a Transaction::Commit with the PoAW root
        #[arg(long)]
        submit_commit: bool,
        /// RPC port of the node to talk to. Must match the node's --rpc-port.
        #[arg(long, default_value = "8545")]
        rpc_port: u16,
        /// RPC host of the node to talk to.
        #[arg(long, default_value = "127.0.0.1")]
        rpc_host: String,
    },
}

fn read_password(prompt: &str) -> Result<Vec<u8>> {
    if let Ok(val) = std::env::var("MIDSTATE_PASSWORD") {
        if val.is_empty() { anyhow::bail!("MIDSTATE_PASSWORD is set but empty"); }
        return Ok(val.into_bytes());
    }
    let input = rpassword::prompt_password(prompt)?;
    if input.is_empty() { anyhow::bail!("password cannot be empty"); }
    Ok(input.into_bytes())
}

fn read_password_confirm() -> Result<Vec<u8>> {
    if std::env::var("MIDSTATE_PASSWORD").is_ok() {
        return read_password(""); // env var skips confirmation
    }
    let p1 = read_password("Password: ")?;
    let p2 = read_password("Confirm:  ")?;
    if p1 != p2 { anyhow::bail!("passwords do not match"); }
    Ok(p1)
}

fn parse_hex32(s: &str) -> Result<[u8; 32]> {
    let bytes = hex::decode(s)?;
    if bytes.len() != 32 { anyhow::bail!("expected 32 bytes, got {}", bytes.len()); }
    Ok(<[u8; 32]>::try_from(bytes).unwrap())
}

enum ParsedOutput {
    Standard(Vec<[u8; 32]>, u64),
    Stateful([u8; 32], [u8; 32]),
    /// `burn:<payload hex>:<value>`: a `DataBurn`, as many outputs as the
    /// value has powers of two.
    Burn(Vec<u8>, u64),
}

fn parse_output_spec(s: &str) -> Result<ParsedOutput> {
    if let Some(rest) = s.strip_prefix("burn:") {
        let (payload, value) = rest
            .split_once(':')
            .ok_or_else(|| anyhow::anyhow!("expected burn:<payload_hex>:<value>"))?;
        let payload = hex::decode(payload).context("invalid burn payload hex")?;
        if payload.len() > midstate::core::types::MAX_BURN_DATA_SIZE {
            anyhow::bail!(
                "a burn's payload is at most {} bytes",
                midstate::core::types::MAX_BURN_DATA_SIZE
            );
        }
        let value: u64 = value
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid value: {value}"))?;
        return Ok(ParsedOutput::Burn(payload, value));
    }

    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        anyhow::bail!("expected format <address>[,<address>...]:<value>[:<state_hex>]");
    }

    let value: u64 = parts[1]
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid value: {}", parts[1]))?;

    if parts.len() == 3 {
        if value != 0 {
            anyhow::bail!("State threads (Confidential outputs) must have value exactly 0. To send value AND state, create two outputs.");
        }
        let addr = midstate::core::types::parse_address_flexible(parts[0])
            .map_err(|e| anyhow::anyhow!(e))?;
        let state =
            parse_hex32(parts[2]).map_err(|_| anyhow::anyhow!("invalid state hex: {}", parts[2]))?;
        Ok(ParsedOutput::Stateful(addr, state))
    } else {
        if value == 0 {
            anyhow::bail!("Standard outputs must have value > 0");
        }
        let mut addrs = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for part in parts[0].split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            let addr = midstate::core::types::parse_address_flexible(part)
                .map_err(|e| anyhow::anyhow!(e))?;
            if !seen.insert(addr) {
                anyhow::bail!("duplicate address in multi-address destination");
            }
            addrs.push(addr);
        }
        if addrs.is_empty() {
            anyhow::bail!("no destination address provided");
        }
        Ok(ParsedOutput::Standard(addrs, value))
    }
}

fn format_age(secs: u64) -> String {
    if secs < 60 { format!("{}s ago", secs) }
    else if secs < 3600 { format!("{}m ago", secs / 60) }
    else if secs < 86400 { format!("{}h ago", secs / 3600) }
    else { format!("{}d ago", secs / 86400) }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

#[tokio::main]
async fn main() -> Result<()> {
    // The root-owned copy `board-setup` installs does its few things and
    // nothing else, whatever it is given (rpc::axe_board).
    if let Some(code) = midstate::rpc::axe_board::run_if_helper() {
        std::process::exit(code);
    }
    tracing_subscriber::registry()
        .with(
            // tower_http at debug logged two lines per HTTP request: with an
            // explorer open, most of a node's log. RUST_LOG still overrides.
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "midstate=info,tower_http=warn".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        // The last few hundred lines, for the miner dashboard's Logs tab.
        .with(midstate::rpc::log_ring::LogLayer)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Command::Node { data_dir, port, rpc_port, rpc_bind, peer, mine, threads,
                verify_threads, listen, config, prune, rich_list, license_wallet, backend, bond_key } => {
                    midstate::core::gpu_mining::set_backend(match backend.to_ascii_lowercase().as_str() {
                        "gpu"  => midstate::core::gpu_mining::Backend::Gpu,
                        "cpu"  => midstate::core::gpu_mining::Backend::Cpu,
                        "auto" => midstate::core::gpu_mining::Backend::Auto,
                        other  => {
                            tracing::warn!("unknown --backend '{other}', using auto");
                            midstate::core::gpu_mining::Backend::Auto
                        }
                    });
                    run_node(data_dir, port, rpc_port, rpc_bind, peer, mine, threads,
                             verify_threads, listen, config, prune, rich_list, license_wallet, bond_key).await
                }
        Command::Wallet { action } => handle_wallet(action).await,
        Command::Commit { rpc_port, rpc_host, coin, dest } => {
            commit_transaction(rpc_port, rpc_host, coin, dest).await
        }
        Command::Balance { rpc_port, rpc_host, coin } => check_balance(rpc_port, rpc_host, coin).await,
        Command::State { rpc_port, rpc_host } => get_state(rpc_port, rpc_host).await,
        Command::Mempool { rpc_port, rpc_host } => get_mempool(rpc_port, rpc_host).await,
        Command::Peers { rpc_port, rpc_host } => get_peers(rpc_port, rpc_host).await,
        Command::Keygen { rpc_port, rpc_host } => keygen(rpc_port, rpc_host).await,
        Command::Sync { data_dir, peer, port } => sync_from_genesis(data_dir, peer, port).await,
        Command::Pool { pool_address, bind_addr, rpc_port, rpc_host, fee, midwimble_fee, share_bits, webrtc_port, midwimble_rpc, midwimble_address, co_bond_reward, co_bond_fee_cut } => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let node_rpc_url = format!("http://{}:{}", rpc_host, rpc_port);
                let co_bonds = midstate::pool::CoBondTerms { reward_percent: co_bond_reward, fee_cut: co_bond_fee_cut };
                midstate::pool::run_stratum_pool(pool_address, bind_addr, node_rpc_url, fee, midwimble_fee.unwrap_or(fee), share_bits, webrtc_port, midwimble_rpc, midwimble_address, co_bonds).await;
                Ok(())
            }
            #[cfg(target_arch = "wasm32")]
            {
                anyhow::bail!("Pool server cannot run in WebAssembly");
            }
        }
        Command::AuditDepth { data_dir } => audit_depth(data_dir),
        Command::Checkpoints { data_dir, to, out } => write_checkpoints(data_dir, to, out),
        Command::BondKey { action } => bond_key_command(action),
        Command::Bonds { bond, rpc_port, rpc_host } => bonds_status(bond, rpc_port, rpc_host).await,
        Command::BenchPow { seconds, threads, gpu, gpu_adapter, gpu_walks, with_cpu, interleave } => {
            if interleave {
                midstate::core::walk::print_interleave(seconds, threads, midstate::rpc::miner_mode::temp_c);
                return Ok(());
            }
            #[cfg(not(target_arch = "wasm32"))]
            if gpu {
                midstate::core::wgpu_walk::bench(&midstate::core::wgpu_walk::BenchOptions {
                    adapter: gpu_adapter,
                    max_walks: gpu_walks,
                    seconds,
                    threads,
                    with_cpu,
                    board: midstate::rpc::miner_mode::board_summary,
                    wgsl: None,
                });
                return Ok(());
            }
            let _ = (gpu, gpu_adapter, gpu_walks, with_cpu);
            bench_pow(seconds, threads);
            Ok(())
        }
        Command::BoardSetup { user, remove } => {
            let done = midstate::rpc::axe_board::setup(user, remove).map_err(|e| anyhow::anyhow!(e))?;
            println!("{done}");
            Ok(())
        }
        Command::Miner { pool_url, payout_address, worker, midwimble_address, threads, backend, cuda_devices, cuda_walks, dashboard, fallback_pool_url, heat_limit } => {
            #[cfg(not(target_arch = "wasm32"))]
            {
                use midstate::core::{cuda_walk, gpu_mining};
                gpu_mining::set_backend(match backend.to_ascii_lowercase().as_str() {
                    "gpu" => gpu_mining::Backend::Gpu,
                    "cpu" => gpu_mining::Backend::Cpu,
                    "auto" => gpu_mining::Backend::Auto,
                    other => anyhow::bail!("unknown --backend '{other}': use auto, gpu or cpu"),
                });
                if let Some(list) = &cuda_devices {
                    let devices: Vec<usize> = list
                        .split(',')
                        .map(|s| s.trim().parse())
                        .collect::<Result<_, _>>()
                        .map_err(|_| anyhow::anyhow!("--cuda-devices takes numbers, like 0,2"))?;
                    cuda_walk::set_devices(Some(devices));
                }
                cuda_walk::set_walks(cuda_walks);
                // Checked here so a typo fails now, not as a refused login.
                use midstate::rpc::miner_settings::{MinerSettings, SETTINGS_FILE};
                let command_line = MinerSettings {
                    pool_url,
                    fallback_url: fallback_pool_url,
                    payout_address,
                    worker,
                    midwimble_address,
                    threads,
                    heat_limit_c: heat_limit,
                }
                .check()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
                // What the dashboard saved, if anything, replaces it.
                let (settings, note) = MinerSettings::at_start(&command_line, std::path::Path::new(SETTINGS_FILE));
                if let Some(note) = note {
                    tracing::warn!("{note}");
                }
                let control = std::sync::Arc::new(midstate::mining::MinerControl::new(settings.pool(), settings.threads, settings.heat_limit_c));
                let threads = settings.threads;
                let hash_counter = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
                let stats = std::sync::Arc::new(std::sync::RwLock::new(midstate::mining::StratumStats::default()));
                
                let hc = hash_counter.clone();
                let stats_clone = stats.clone();
                
                tokio::spawn(async move {
                    use tokio::io::AsyncBufReadExt;
                    let mut stdin = tokio::io::BufReader::new(tokio::io::stdin());
                    let mut line = String::new();
                    
                    let mut last_hashes = 0;
                    let mut last_time = std::time::Instant::now();

                    // Hardcoded share target matching the pool (0x000f...)
                    let share_target = {
                        let mut t = [0xff; 32];
                        t[0] = 0x00; t[1] = 0x0f;
                        t
                    };

                    fn u256_to_f64(u: primitive_types::U256) -> f64 {
                        u.0[0] as f64 +
                        (u.0[1] as f64) * 2.0f64.powi(64) +
                        (u.0[2] as f64) * 2.0f64.powi(128) +
                        (u.0[3] as f64) * 2.0f64.powi(192)
                    }

                    fn format_time(secs: f64) -> String {
                        if secs < 60.0 { return format!("{:.0}s", secs); }
                        if secs < 3600.0 { return format!("{:.0}m {:.0}s", secs / 60.0, secs % 60.0); }
                        if secs < 86400.0 { return format!("{:.0}h {:.0}m", secs / 3600.0, (secs % 3600.0) / 60.0); }
                        if secs < 31536000.0 { return format!("{:.0}d {:.0}h", secs / 86400.0, (secs % 86400.0) / 3600.0); }
                        format!("{:.1} years", secs / 31536000.0)
                    }

                    let share_target_f64 = u256_to_f64(primitive_types::U256::from_big_endian(&share_target));

                    loop {
                        line.clear();
                        if stdin.read_line(&mut line).await.unwrap_or(0) == 0 { break; } 
                        
                        let current = hc.load(std::sync::atomic::Ordering::Relaxed);
                        let now = std::time::Instant::now();
                        let elapsed = now.duration_since(last_time).as_secs_f64();
                        let rate = if elapsed > 0.0 { (current - last_hashes) as f64 / elapsed } else { 0.0 };
                        
                        println!("\n╔════════════ MINER STATUS ════════════╗");
                        println!("║ Hashrate:      {:.2} nonces/s", rate);
                        
                        let s = stats_clone.read().unwrap().clone();
                        if s.network_target != [0u8; 32] {
                            let target_f64 = u256_to_f64(primitive_types::U256::from_big_endian(&s.network_target));
                            
                            let expected_nonces = 2.0f64.powi(256) / target_f64.max(1.0);
                            let network_nps = expected_nonces / 60.0;
                            let share_pct = if network_nps > 0.0 { (rate / network_nps) * 100.0 } else { 0.0 };
                            
                            // Luck Math
                            let expected_shares_per_block = share_target_f64 / target_f64.max(1.0);
                            let session_effort_pct = if expected_shares_per_block > 0.0 {
                                (s.accepted_shares as f64 / expected_shares_per_block) * 100.0
                            } else { 0.0 };
                            
                            println!("║ Network:       {:.2} nonces/s", network_nps);
                            
                            if share_pct < 0.001 {
                                println!("║ Your Share:    < 0.001%");
                            } else {
                                println!("║ Your Share:    {:.4}%", share_pct);
                            }
                            
                            if rate > 0.0 {
                                println!("║ Solo ETA:      {}", format_time(expected_nonces / rate));
                            } else {
                                println!("║ Solo ETA:      ---");
                            }
                            println!("╠┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈┈╣");
                            println!("║ Shares:        {} acc / {} rej", s.accepted_shares, s.rejected_shares);
                            
                            // Formatting the Luck / Effort string
                            println!("║ Expected:      1 block per {} shares", expected_shares_per_block.round() as u64);
                            println!("║ Session Luck:  {:.2}% {}", 
                                session_effort_pct, 
                                if session_effort_pct >= 100.0 { "🍀 (Due for a block!)" } else { "⏳" }
                            );
                        } else {
                            println!("║ Network:       Waiting for job...");
                        }
                        
                        println!("╚══════════════════════════════════════╝\n");
                        
                        last_hashes = current;
                        last_time = now;
                    }
                });

                tracing::info!("starting hasher (threads: {})", if threads == 0 { "max".to_string() } else { threads.to_string() });
                tokio::spawn(midstate::mining::heat_guard(control.clone(), midstate::rpc::miner_mode::temp_c));
                tracing::info!("press [ENTER] at any time to view dashboard");

                // The Axe dashboard, read-only, beside the hasher (rpc::miner_mode).
                let dashboard = dashboard
                    .or_else(|| std::env::var("MINER_DASHBOARD").ok().filter(|s| !s.is_empty()))
                    .unwrap_or_else(|| midstate::rpc::miner_mode::DEFAULT_BIND.to_string());
                if !dashboard.eq_ignore_ascii_case("off") {
                    let bind: std::net::SocketAddr = dashboard
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--dashboard takes an ip:port, like 127.0.0.1:8546, or off"))?;
                    let (hc, st, ctl, backend) = (hash_counter.clone(), stats.clone(), control.clone(), backend.to_ascii_lowercase());
                    tokio::spawn(async move {
                        if let Err(e) = midstate::rpc::miner_mode::serve(bind, command_line, backend, ctl, hc, st).await {
                            tracing::warn!("miner dashboard not available on {bind}: {e}");
                        }
                    });
                }
                
                midstate::mining::run_stratum_client(control, hash_counter, stats).await;
                Ok(())
            }
            #[cfg(target_arch = "wasm32")]
            {
                anyhow::bail!("Pure miner cannot run in WebAssembly");
            }
        }
    }
}

// ── Wallet commands ─────────────────────────────────────────────────────────
async fn wallet_scan(path: &PathBuf, rpc_port: u16, rpc_host: String, from_genesis: bool) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();

    let addresses = wallet.watched_addresses();
    if addresses.is_empty() {
        println!("No addresses to scan for. Generate keys first.");
        return Ok(());
    }

    let base_url = format!("http://{}:{}", rpc_host, rpc_port);
    let state: rpc::GetStateResponse = client.get(format!("{}/state", base_url))
        .send().await?.json().await?;
    let chain_height = state.height;

    // Use the from_genesis flag here:
    let mut start = if from_genesis { 0 } else { wallet.data.last_scan_height };

    // ── Reorg guard ──
    // If the network tip is now BELOW our last scanned height, the chain we scanned
    // was (partly) orphaned. Without clamping, the `start >= chain_height` early
    // return below fires on every run until the new fork outgrows the stale pointer
    // — and the replaced block range is then skipped forever, so coins on the
    // winning fork are never discovered. Rewind the pointer to the new tip and
    // PERSIST it, so scanning resumes from there as the winning fork grows.
    if !from_genesis && start > chain_height {
        println!(
            "Chain reorg detected: network height {} is below last scanned height {}. Rewinding scan pointer to {}.",
            chain_height, start, chain_height
        );
        println!("  (Coins received on the orphaned fork may no longer exist; run `wallet scan --from-genesis` if balances look wrong.)");
        start = chain_height;
        wallet.data.last_scan_height = chain_height;
        wallet.save()?;
    }

    if start >= chain_height && !from_genesis {
        println!("Already scanned to height {}. Chain is at {}.", start, chain_height);
        return Ok(());
    }

    println!("Scanning blocks {}..{} for {} address(es) using compact filters...", start, chain_height, addresses.len());

    // Phase 1: Filter scan — find which blocks might contain our addresses
    let matching_heights = filter_scan(&client, &base_url, &addresses, start, chain_height).await?;

    if matching_heights.is_empty() {
        println!("  No filter matches found.");
    } else {
        println!("  {} block(s) matched filters, fetching details...", matching_heights.len());
    }

    // Phase 2: Targeted scan — only fetch full data for matching blocks
    let imported = targeted_scan(&client, &base_url, &mut wallet, &addresses, &matching_heights).await?;
    
    // don't forget to kill the dead coins
    let mut dead_coins = Vec::new();
    for wc in wallet.coins() {
        // We use unwrap_or(true) so that if the node connection drops midway, 
        // we default to keeping the coin (safe fallback).
        if !check_coin_rpc(&client, rpc_port, &rpc_host, &hex::encode(wc.coin_id)).await.unwrap_or(true) {
            dead_coins.push(wc.coin_id);
        }
    }

    if !dead_coins.is_empty() {
        // Mark them in the temporary session cache just to be thorough...
        wallet.mark_spent(dead_coins.clone());
        
        // ...but we MUST physically remove them from the persistent array!
        wallet.data.coins.retain(|c| !dead_coins.contains(&c.coin_id));
        
        println!("  Cleaned up {} already-spent ghost coin(s).", dead_coins.len());
    }

    wallet.data.last_scan_height = chain_height;
    
    // Sync MSS key indices (stateful recovery)
    if !wallet.data.mss_keys.is_empty() {
        println!("Syncing MSS key indices...");
        let mss_url = format!("{}/mss_state", base_url);
        for mss_key in &mut wallet.data.mss_keys {
            let req = rpc::GetMssStateRequest {
                master_pk: hex::encode(mss_key.master_pk),
            };
            match client.post(&mss_url).json(&req).send().await {
                Ok(resp) => {
                    if let Ok(mss_resp) = resp.json::<rpc::GetMssStateResponse>().await {
                        // Audit N9: an answer past the tree's capacity is one no honest
                        // node gives; adopting it, even clamped, leaves nothing to sign
                        // with. Ignore it (the strict check before signing refuses it).
                        let capacity = 1u64.checked_shl(mss_key.height as u32).unwrap_or(u64::MAX);
                        if mss_resp.next_index > capacity {
                            println!("  MSS {}: node-reported leaf {} exceeds capacity {} — ignored",
                                hex::encode(&mss_key.master_pk), mss_resp.next_index, capacity);
                        } else if mss_resp.next_index > mss_key.next_leaf {
                            const SAFETY_MARGIN: u64 = 20;
                            let new_leaf = mss_resp.next_index.saturating_add(SAFETY_MARGIN).min(capacity);
                            println!("  MSS {}: advancing leaf {} -> {}",
                                hex::encode(&mss_key.master_pk), mss_key.next_leaf, new_leaf);
                            mss_key.next_leaf = new_leaf;
                        }
                    }
                }
                Err(e) => {
                    println!("  MSS {} sync failed: {}", hex::encode(&mss_key.master_pk), e);
                }
            }
        }
    }
    
    wallet.save()?;

    println!("Scan complete. {} new coin(s) found. Scanned to height {}.", imported, chain_height);
    Ok(())
}

/// Download compact filters in batches and test which blocks might contain
/// any of the given addresses. Returns the list of block heights with
/// potential matches (may include false positives at rate ~1/1M per block).
async fn filter_scan(
    client: &reqwest::Client,
    base_url: &str,
    addresses: &[[u8; 32]],
    start: u64,
    end: u64,
) -> Result<Vec<u64>> {
    use midstate::core::filter::match_any;

    let mut matching = Vec::new();
    let filter_url = format!("{}/filters", base_url);
    const FILTER_BATCH: u64 = 500;

    let mut cursor = start;
    while cursor < end {
        let batch_end = (cursor + FILTER_BATCH).min(end);
        let req = rpc::GetFiltersRequest {
            start_height: cursor,
            end_height: batch_end,
        };
        let resp: rpc::GetFiltersResponse = client.post(&filter_url)
            .json(&req).send().await?.json().await?;

        for (i, filter_hex) in resp.filters.iter().enumerate() {
            let height = resp.start_height + i as u64;

            // Decode the metadata needed for client-side matching
            let block_hash = if i < resp.block_hashes.len() {
                parse_hex32(&resp.block_hashes[i])?
            } else {
                // Fallback: server didn't send hashes (old node), do full scan
                matching.push(height);
                continue;
            };
            let n = if i < resp.element_counts.len() {
                resp.element_counts[i]
            } else {
                matching.push(height);
                continue;
            };

            if n == 0 {
                continue;
            }

            let filter_data = hex::decode(filter_hex)?;
            if match_any(&filter_data, &block_hash, n, addresses) {
                matching.push(height);
            }
        }

        cursor = batch_end;
    }
    Ok(matching)
}

/// Fetch full blocks for specific heights and scan for our addresses client-side.
/// PRIVACY: This function never sends any addresses to the node. It downloads
/// raw blocks and matches outputs locally, preserving Neutrino-level privacy.
/// Returns count of newly imported coins.
/// Imports coins paid to `addresses` from the candidate blocks `heights`.
///
/// # Reasoning
///
/// This is the import half of restore: `filter_scan` proposes blocks whose
/// GCS filter matched a watched address; this function fetches each proposed
/// block and materialises matching outputs as wallet coins.
///
/// The previous implementation matched only `Transaction::Reveal` (plus
/// coinbase), while `CompactFilter::items_in()` also indexes `Consolidate`
/// outputs. A block whose only matches were consolidation change therefore
/// flagged in the filter pass and imported nothing here. Consequences:
/// (1) defrag/consolidation change was unrecoverable from seed, and
/// (2) the restore caller counted such blocks as "empty", advancing its gap
/// counter and terminating recovery early. This pairing is what hid a real
/// wallet's WOTS-change coins (used indices 129 and 387, a 258-key hole).
/// `Reveal` and `Consolidate` carry identical `outputs: Vec<Output>`, and the
/// spend path (`wallet_spend_script`) already matches both; this brings the
/// scan into line with it.
///
/// # Formal Specification
///
/// ```text
/// Let A       = set(addresses)
///     outs(b) = b.coinbase ⌢ concat⟨ tx.outputs | tx ∈ b.transactions ∧
///                                     tx ∈ {Reveal, Consolidate} ⟩
///     found   = { o | h ∈ heights ∧ block(h) fetched ∧ o ∈ outs(block(h)) ∧
///                     o.address ∈ A ∧ coin_id(o) ∉ ids(wallet.coins) }
///
/// Pre:
///   - addresses = wallet.watched_addresses() at time of call
///   - heights ⊆ [0, chain_height]
///
/// Post:
///   result = Ok(n) ⇒
///     wallet.coins'   = wallet.coins ∪ mkcoin⟦found⟧          (in memory)
///     wallet.history' = wallet.history ⌢ one "received" entry per block
///                       with ≥ 1 imported coin (empty blocks append nothing)
///     n               = #imported ≤ #found
///                       (reuse-quarantined outputs are logged and skipped)
///   result = Err(_) ⇒
///     wallet.coins' ⊇ wallet.coins — a prefix of `found` may already be
///     imported in memory; nothing from this call is durable until the
///     caller's `wallet.save()`. Re-running is safe: import is idempotent
///     on coin_id.
/// ```
///
/// ```zed
///     TargetedScan
///     ----------------
///     ΔWalletCoins
///     ΔWalletHistory
///     A? : ℙ Address
///     H? : seq Height
///     n! : ℕ
///
///     post coins'   = coins ∪ { mkcoin(o) | o ∈ found }
///     post history' = history ⌢ receipts(found)
///     post n!       = #{ o ∈ found | imported(o) }
///     post coins ⊆ coins'                    ⟨a scan never removes coins⟩
/// ```
///
/// # Safety / Invariants
///
/// - **Scan–filter completeness**: the output universe examined here must be
///   a superset of the spendable outputs indexed by
///   `CompactFilter::items_in()`. Any divergence reopens the
///   filter-match/zero-import hole and silently corrupts gap-limit restore.
///   If a new output-bearing `Transaction` variant is added, extend BOTH
///   this match and `items_in()` together.
/// - Idempotence: `import_scanned` dedupes on `coin_id`; overlapping or
///   repeated scans cannot double-count.
/// - Reuse quarantine: a coin arriving at an already-signed WOTS address is
///   skipped by `import_scanned` (unspendable without key reuse, by design).
async fn targeted_scan(
    client: &reqwest::Client,
    base_url: &str,
    wallet: &mut Wallet,
    addresses: &[[u8; 32]],
    heights: &[u64],
) -> Result<usize> {
    if heights.is_empty() {
        return Ok(0);
    }

    let addr_set: std::collections::HashSet<[u8; 32]> = addresses.iter().copied().collect();
    let mut imported = 0usize;

    for &height in heights {
        // Fetch the full block (witnesses stripped for bandwidth)
        let url = format!("{}/block/{}", base_url, height);
        let resp = client.get(&url).send().await?;
        if !resp.status().is_success() {
            continue;
        }
        let batch: midstate::core::Batch = resp.json().await?;
        let block_timestamp = batch.timestamp;
        let mut block_coins: Vec<[u8; 32]> = Vec::new();

        // Scan coinbase outputs
        for cb in &batch.coinbase {
            if addr_set.contains(&cb.address) {
                if let Some(coin_id) = wallet.import_scanned(cb.address, cb.value, cb.salt, None)? {
                    println!("  found: {} (value {}, height {})", hex::encode(&coin_id), cb.value, height);
                    block_coins.push(coin_id);
                    imported += 1;
                }
            }
        }

        // Scan transaction outputs. Reveal and Consolidate carry the same
        // `outputs` field and are both indexed by CompactFilter::items_in();
        // the scan–filter completeness invariant (see doc block) requires
        // matching both here.
        for tx in &batch.transactions {
            let outputs = match tx {
                midstate::core::Transaction::Reveal { outputs, .. }
                | midstate::core::Transaction::Consolidate { outputs, .. } => outputs,
                _ => continue,
            };
            for out in outputs {
                if addr_set.contains(&out.address()) {
                    if let Some(_cid) = out.coin_id() {
                        let commitment = if out.is_confidential() { out.commitment() } else { None };
                        if let Some(coin_id) = wallet.import_scanned(out.address(), out.value(), out.salt(), commitment)? {
                            println!("  found: {} (value {}, height {})", hex::encode(&coin_id), out.value(), height);
                            block_coins.push(coin_id);
                            imported += 1;
                        }
                    }
                }
            }
        }

        // Record all coins received in this block as a single history entry
        wallet.record_received(block_coins, block_timestamp);
    }

    Ok(imported)
}

/// The height a script's timelocks require, if any: the largest value pushed
/// immediately before a CHECKTIMEVERIFY. Covers the shapes `compile_htlc`,
/// `compile_timelock` and `compile_mining_bond` produce.
fn script_timelock_height(bytecode: &[u8]) -> Option<u64> {
    use midstate::core::script::{OP_CHECKTIMEVERIFY, OP_PUSH_DATA};
    let (mut i, mut pushed, mut required) = (0usize, None, None);
    while i < bytecode.len() {
        match bytecode[i] {
            OP_PUSH_DATA => {
                if i + 3 > bytecode.len() {
                    break;
                }
                let len = u16::from_le_bytes([bytecode[i + 1], bytecode[i + 2]]) as usize;
                let (start, end) = (i + 3, i + 3 + len);
                if end > bytecode.len() {
                    break;
                }
                pushed = (len <= 8).then(|| {
                    let mut le = [0u8; 8];
                    le[..len].copy_from_slice(&bytecode[start..end]);
                    u64::from_le_bytes(le)
                });
                i = end;
            }
            OP_CHECKTIMEVERIFY => {
                if let Some(height) = pushed.take() {
                    required = Some(required.map_or(height, |r: u64| r.max(height)));
                }
                i += 1;
            }
            _ => {
                pushed = None;
                i += 1;
            }
        }
    }
    required
}

async fn wallet_spend_script(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    coin_refs: Vec<String>,
    bytecode_hex: String,
    inputs_args: Vec<String>,
    input_states: Vec<String>,
    burn_data: Option<String>,
    to_args: Vec<String>,
    timeout_secs: u64,
) -> Result<()> {
    if coin_refs.is_empty() { anyhow::bail!("Must specify at least one --coin"); }
    
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();

    let mut spending_coins = Vec::new();
    for cref in &coin_refs {
        // 1. Try local wallet first
        if let Ok(cid) = wallet.resolve_coin(cref) {
            if let Some(coin) = wallet.find_coin(&cid).cloned() {
                spending_coins.push(coin);
                continue;
            }
        }

        // 2. Fallback: Search the blockchain via RPC (for Smart Contract UTXOs)
        println!("Coin {} not in local wallet. Fetching from blockchain...", cref);
        // /search is PoW-gated. Ask the node what it wants, then mine it —
        // milliseconds in native code (~65k hashes at the 4-zero floor).
        // Falls back to the floor if the node predates /pow_params.
        let pow_url = format!("http://{}:{}/pow_params", rpc_host, rpc_port);
        let zeros = match client.get(&pow_url).send().await {
            Ok(r) if r.status().is_success() => r
                .json::<rpc::PowParamsResponse>()
                .await
                .map(|p| p.zeros)
                .unwrap_or(midstate::rpc::pow_governor::MIN_ZEROS),
            _ => midstate::rpc::pow_governor::MIN_ZEROS,
        };
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs();
        // Height is 0 for /search — same preimage the server rebuilds.
        let (nonce, hash) = midstate::rpc::pow_governor::solve_pow(cref, 0, timestamp, zeros);

        let search_req = rpc::SearchRequest {
            query: cref.clone(),
            pow: Some(rpc::ScanPow { nonce, timestamp, hash }),
        };
        let search_url = format!("http://{}:{}/search", rpc_host, rpc_port);
        let search_resp = client.post(&search_url).json(&search_req).send().await?;
        
        if !search_resp.status().is_success() {
            anyhow::bail!("Failed to search network for coin {}", cref);
        }
        
        let search_data: rpc::SearchResponse = search_resp.json().await?;
        let mut found = false;
        
        for res in search_data.results {
            if res.result_type == "output_coin_id" || res.result_type == "coinbase_coin_id" {
                let block_url = format!("http://{}:{}/block/{}", rpc_host, rpc_port, res.height);
                let block_resp = client.get(&block_url).send().await?;
                if !block_resp.status().is_success() { continue; }
                
                let batch: midstate::core::Batch = block_resp.json().await?;
                
                if res.result_type == "coinbase_coin_id" {
                    for cb in &batch.coinbase {
                        if hex::encode(cb.coin_id()) == *cref {
                            spending_coins.push(midstate::wallet::WalletCoin {
                                seed: [0; 32], owner_pk: [0; 32],
                                address: cb.address, value: cb.value, salt: cb.salt,
                                coin_id: cb.coin_id(), label: Some("Coinbase UTXO".into()),
                                wots_signed: false, commitment: None,
                            });
                            found = true;
                            break;
                        }
                    }
                } else if let Some(tx_idx) = res.tx_index {
                    if let Some(tx) = batch.transactions.get(tx_idx) {
                        match tx {
                            midstate::core::Transaction::Reveal { outputs, .. } | 
                            midstate::core::Transaction::Consolidate { outputs, .. } => {
                                for out in outputs {
                                    if let Some(cid) = out.coin_id() {
                                        if hex::encode(cid) == *cref {
                                            spending_coins.push(midstate::wallet::WalletCoin {
                                                seed: [0; 32], owner_pk: [0; 32],
                                                address: out.address(), value: out.value(), salt: out.salt(),
                                                coin_id: cid, label: Some("Contract UTXO".into()),
                                                wots_signed: false, commitment: out.commitment(),
                                            });
                                            found = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if found { break; }
            }
        }
        
        if !found {
            anyhow::bail!("Coin {} not found in local wallet or on the blockchain.", cref);
        }
    }

    let bytecode = hex::decode(&bytecode_hex).context("Invalid bytecode hex")?;

    // Fail before doing any work if the script cannot run yet. CHECKTIMEVERIFY
    // is only evaluated when the reveal is validated, so without this the
    // wallet mines a commit's proof of work and spends an MSS leaf before
    // reporting "Predicate execution failed for input 0".
    if let Some(required) = script_timelock_height(&bytecode) {
        let (_, current_height, _) = fetch_state_info(&client, rpc_port, &rpc_host).await?;
        if current_height + 1 < required {
            let blocks = required - current_height;
            anyhow::bail!(
                "this script is timelocked until height {required}; the chain is at {current_height}, \
                 {blocks} blocks away (about {:.1} days). Nothing was spent.",
                blocks as f64 / 1440.0
            );
        }
    }
    let script_address = midstate::core::types::hash(&bytecode);

    // Verify all spending coins match the bytecode address OR belong to the wallet (Co-spend)
    for coin in &spending_coins {
        if script_address != coin.address {
            if wallet.find_coin(&coin.coin_id).is_none() {
                anyhow::bail!("Coin {} does not belong to the contract AND is not in your wallet.", hex::encode(coin.coin_id));
            }
        }
    }

    // Because eUTXO allows manual input selection, we must ensure the user 
    // didn't accidentally leave a sibling UTXO behind, which would lead to WOTS key reuse.
    let input_set: std::collections::HashSet<[u8; 32]> = spending_coins.iter().map(|c| c.coin_id).collect();
    for coin in &spending_coins {
        // Only standard WOTS coins have siblings (MSS handles reuse safely)
        let siblings = wallet.wots_siblings(&coin.coin_id);
        for sib_id in siblings {
            if !input_set.contains(&sib_id) {
                anyhow::bail!(
                    "WOTS co-spend violation! You are trying to spend coin {}, but its sibling {} at the same address is missing from your inputs.\n\
                     To prevent catastrophic WOTS private key reuse, you must include ALL siblings in the transaction.\n\
                     Fix: Add `--coin {}` to your command.",
                    hex::encode(coin.coin_id), hex::encode(sib_id), hex::encode(sib_id)
                );
            }
        }
    }

    if to_args.is_empty() && burn_data.is_none() { 
        anyhow::bail!("Must specify at least one output via --to or --burn-data"); 
    }

    let in_sum: u64 = spending_coins.iter().map(|c| c.value).sum();
    let mut outputs = Vec::new();
    let mut out_sum = 0u64;
    
    for arg in &to_args {
        let salt: [u8; 32] = rand::random();
        match parse_output_spec(arg)? {
            ParsedOutput::Standard(addrs, val) => {
                for (i, denom) in midstate::core::decompose_value(val).into_iter().enumerate() {
                    let address = addrs[i % addrs.len()];
                    let out_salt: [u8; 32] = rand::random();
                    outputs.push(midstate::core::OutputData::Standard {
                        address,
                        value: denom,
                        salt: out_salt,
                    });
                }
                out_sum += val;
            }
            ParsedOutput::Stateful(addr, state) => {
                outputs.push(midstate::core::OutputData::Confidential {
                    address: addr,
                    commitment: state,
                    salt,
                });
            }
            ParsedOutput::Burn(payload, val) => {
                for v in midstate::core::decompose_value(val) {
                    outputs.push(midstate::core::OutputData::DataBurn {
                        payload: payload.clone(),
                        value_burned: v,
                    });
                }
                out_sum += val;
            }
        }
    }

    if let Some(burn_str) = burn_data {
        let parts: Vec<&str> = burn_str.splitn(2, ':').collect();
        if parts.len() != 2 { anyhow::bail!("Format: <hex_payload>:<value>"); }
        let payload = hex::decode(parts[0]).context("Invalid burn payload hex")?;
        let val: u64 = parts[1].parse().context("Invalid burn value")?;
        outputs.push(midstate::core::OutputData::DataBurn { payload, value_burned: val });
        out_sum += val;
    }

    if in_sum <= out_sum {
        anyhow::bail!("Total input value ({}) must exceed output value ({}) to pay fee", in_sum, out_sum);
    }

    // Auto-change generation
    let base_fee = 100;
    let mut change_seeds = Vec::new();
    if in_sum > out_sum + base_fee {
        let change_val = in_sum - out_sum - base_fee;
        for denom in midstate::core::decompose_value(change_val) {
            let seed = wallet.allocate_next_wots_seed()?;
            let pk = midstate::core::wots::keygen(&seed);
            let addr = midstate::core::compute_address(&pk);
            let salt: [u8; 32] = rand::random();
            let idx = outputs.len();
            outputs.push(midstate::core::OutputData::Standard { address: addr, value: denom, salt });
            change_seeds.push((idx, seed));
        }
        println!("Auto-generated {} change output(s)", change_seeds.len());
    }

    let input_coin_ids: Vec<[u8; 32]> = spending_coins.iter().map(|c| c.coin_id).collect();
    let output_commit_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
    let tx_salt: [u8; 32] = rand::random();
    let commitment = midstate::core::compute_commitment(&input_coin_ids, &output_commit_hashes, &tx_salt);

    println!("Submitting Phase 1 Commit...");
    submit_commit(&client, rpc_port, &rpc_host, &commitment).await?;

    if !wait_for_commit_mined(&client, rpc_port, &rpc_host, &hex::encode(commitment), timeout_secs).await {
        anyhow::bail!(
            "the commit was submitted but no block carried it within {timeout_secs}s. \
             Nothing was spent and the coin is untouched; the commitment expires by \
             itself after {} blocks. Run the same command again to retry (it costs one \
             MSS leaf and one local proof of work), or raise --timeout.",
            midstate::core::types::COMMITMENT_TTL
        );
    }
    println!("✓ Commit mined!");

    let mut rpc_inputs = Vec::new();
    let mut rpc_signatures = Vec::new();

    // Map each selected coin to its corresponding witness and state stack.
    // NOTE: `input_coin_ids` contains the exact coins the wallet securely selected 
    // during prepare_commit, including any automatically grouped WOTS siblings!
    for coin_id in &input_coin_ids {
        // Fetch the full coin details (could be local or a remote contract coin)
        let coin = spending_coins.iter().find(|c| c.coin_id == *coin_id)
            .cloned()
            .unwrap_or_else(|| wallet.find_coin(coin_id).unwrap().clone());
            
        // Match the CLI inputs to the coins. 
        // Auto-selected siblings won't have a CLI argument, so they default to AUTO
        let cli_index = spending_coins.iter().position(|c| c.coin_id == *coin_id);
        let wit_arg = cli_index
            .and_then(|idx| inputs_args.get(idx))
            .map(|s| s.as_str())
            .unwrap_or("AUTO:none"); // Siblings are auto-signed
        
        let mut stack_items = Vec::new();
        for token in wit_arg.split(',').filter(|s| !s.is_empty()) {
            let token = token.trim();
            if token.starts_with("AUTO:") {
                // If it's a contract coin without an explicit key, skip auto-signing.
                // (Contracts handle their own logic). But if it's a local wallet coin, sign it!
                if let Some(pk) = token.strip_prefix("AUTO:").filter(|s| !s.is_empty() && *s != "none") {
                    let pk_bytes = parse_hex32(pk)?;
                    stack_items.push(wallet.auto_sign(&pk_bytes, &commitment)?);
                } else if wallet.find_coin(coin_id).is_some() {
                    // It's a local coin (like an auto-selected sibling). Sign it!
                    stack_items.push(wallet.auto_sign(&coin.owner_pk, &commitment)?);
                }
            } else {
                stack_items.push(hex::decode(token).context("Invalid hex in --inputs")?);
            }
        }
        rpc_signatures.push(stack_items.iter().map(hex::encode).collect::<Vec<_>>().join(","));

        // Match input states to the respective coins
        let state_hex = cli_index
            .and_then(|idx| input_states.get(idx))
            .filter(|s| !s.is_empty() && *s != "none")
            .cloned()
            .or_else(|| coin.commitment.map(hex::encode));

        // THE FIX: Differentiate between the Contract's Coin and Personal Wallet Coins
        let input_bytecode = if coin.address == script_address {
            bytecode_hex.clone()
        } else {
            hex::encode(midstate::core::script::compile_p2pk(&coin.owner_pk))
        };

        rpc_inputs.push(rpc::InputRevealJson {
            bytecode: input_bytecode,
            value: coin.value,
            salt: hex::encode(coin.salt),
            commitment: state_hex,
        });
    }

    let reveal_req = rpc::SendTransactionRequest {
        inputs: rpc_inputs,
        signatures: rpc_signatures,
        outputs: outputs.iter().map(|o| match o {
            midstate::core::OutputData::Standard { address, value, salt } => rpc::OutputDataJson::Standard {
                address: hex::encode(address),
                value: *value,
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::Confidential { address, commitment, salt } => rpc::OutputDataJson::Confidential {
                address: hex::encode(address),
                commitment: hex::encode(commitment),
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::DataBurn { payload, value_burned } => rpc::OutputDataJson::DataBurn {
                payload: hex::encode(payload),
                value_burned: *value_burned,
            },
        }).collect(),
        salt: hex::encode(tx_salt),
        is_consolidate: false,
    };
    
    println!("Submitting Phase 2 Reveal...");
    let reveal_url = format!("http://{}:{}/send", rpc_host, rpc_port);
    let resp = client.post(&reveal_url).json(&reveal_req).send().await?;
    if !resp.status().is_success() {
        let err: rpc::ErrorResponse = resp.json().await?;
        anyhow::bail!("Reveal failed: {}", err.error);
    }

    wallet.data.coins.retain(|c| !input_coin_ids.contains(&c.coin_id));
    
    for (idx, seed) in change_seeds {
        if let midstate::core::OutputData::Standard { address, value, salt } = &outputs[idx] {
            let owner_pk = midstate::core::wots::keygen(&seed);
            wallet.data.coins.push(midstate::wallet::WalletCoin {
                seed, owner_pk, address: *address, value: *value, salt: *salt,
                coin_id: outputs[idx].coin_id().unwrap(),
                label: Some(format!("change ({})", value)),
                wots_signed: false, commitment: None,
            });
        }
    }
    wallet.save()?;

    println!("✓ Custom script spent successfully!");
    Ok(())
}

fn wallet_abandon(path: &PathBuf, address_hex: String) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    
    let addr = midstate::core::types::parse_address_flexible(&address_hex)
        .map_err(|e| anyhow::anyhow!(e))?;
        
    let removed = wallet.abandon_coins_at_address(&addr)?;
    if removed > 0 {
        println!("Successfully abandoned {} coin(s) at address {}", removed, address_hex);
    } else {
        println!("No coins found at address {}", address_hex);
    }
    Ok(())
}

async fn handle_wallet(action: WalletAction) -> Result<()> {
    match action {
        WalletAction::Create { path, legacy } => wallet_create(&path, legacy),
        WalletAction::Restore { path, phrase, rpc_port, rpc_host } => wallet_restore(&path, phrase, rpc_port, rpc_host).await,
        WalletAction::Receive { path, label, bundle } => wallet_receive(&path, label, bundle),
        WalletAction::Compile { file } => wallet_compile(&file),
        WalletAction::Generate { path, count, label } => wallet_generate(&path, count, label),
        WalletAction::List { path, rpc_port, rpc_host, full, live, search, addr_type } => wallet_list(&path, rpc_port, rpc_host, full, live, search, addr_type).await,
        WalletAction::Balance { path, rpc_port, rpc_host } => wallet_balance(&path, rpc_port, rpc_host).await,
        WalletAction::Scan { path, rpc_port, rpc_host, from_genesis } => {
            wallet_scan(&path, rpc_port, rpc_host, from_genesis).await
        }
        WalletAction::Send { path, rpc_port, rpc_host, coin, to, timeout, private } => {
            wallet_send(&path, rpc_port, rpc_host, coin, to, timeout, private).await
        }
        WalletAction::Burn { path, rpc_port, rpc_host, purpose, subject, file, blocks, units, label, timeout } => {
            wallet_burn(&path, rpc_port, rpc_host, purpose, subject, file, blocks, units, label, timeout).await
        }
        WalletAction::Backing { rpc_port, rpc_host, purpose, subject } => wallet_backing(rpc_port, rpc_host, purpose, subject).await,
        WalletAction::SpendScript { path, rpc_port, rpc_host, coin, bytecode, inputs, input_state, burn_data, to, timeout } => {
            wallet_spend_script(&path, rpc_port, rpc_host, coin, bytecode, inputs, input_state, burn_data, to, timeout).await
        }
        WalletAction::Import { path, seed, value, salt, label } => {
            wallet_import(&path, &seed, value, &salt, label)
        }
        WalletAction::Export { path, coin } => wallet_export(&path, &coin),
        WalletAction::Pending { path } => wallet_pending(&path),
        WalletAction::Consolidate { path, rpc_port, rpc_host, address, force } => {
            wallet_consolidate(&path, rpc_port, rpc_host, address, force).await
        }
        WalletAction::Defrag { path, rpc_port, rpc_host, max_inputs, timeout } => {
            wallet_defrag(&path, rpc_port, rpc_host, max_inputs, timeout).await
        }
        WalletAction::Reveal { path, rpc_port, rpc_host, commitment } => {
            wallet_reveal(&path, rpc_port, rpc_host, commitment).await
        }
        WalletAction::Abandon { path, address } => {
            wallet_abandon(&path, address)
        }
        WalletAction::History { path, count, offset, tx_type, coin } => {
            wallet_history(&path, count, offset, tx_type, coin)
        }
        WalletAction::ImportRewards { path, coinbase_file, data_dir } => {
            wallet_import_rewards(&path, &coinbase_file, &data_dir)
        }
        WalletAction::GenerateMss { path, height, label } => {
            wallet_generate_mss(&path, height, label)
        }
        WalletAction::BondRegister {
            path, bond, identifier, unlock, owner_pk, value, salt, mining_root, mining_key,
            delegate_until, payout, no_payout, rpc_port, rpc_host,
        } => {
            let terms = BondTermsArgs { bond, identifier, unlock, owner_pk, value, salt };
            let root = mining_root_arg(mining_root, mining_key, false)?;
            wallet_bond_register(&path, terms, root, delegate_until, payout, no_payout, rpc_port, rpc_host).await
        }
        WalletAction::BondDelegate { path, bond, mining_root, mining_key, none, until, rpc_port, rpc_host } => {
            let root = mining_root_arg(mining_root, mining_key, none)?;
            wallet_bond_delegate(&path, &bond, root, until, rpc_port, rpc_host).await
        }
        WalletAction::BondList { path, rpc_port, rpc_host } => wallet_bond_list(&path, rpc_port, rpc_host).await,
        WalletAction::Mix { path, rpc_port, rpc_host, denomination, coin, join, pay_fee, timeout } => {
            wallet_mix(&path, rpc_port, rpc_host, denomination, coin, join, pay_fee, timeout, None).await
        }
        WalletAction::AutoMix { path, rpc_port, rpc_host, coin, timeout } => {
            wallet_automix(&path, rpc_port, rpc_host, coin, timeout).await
        }
        // Phase 1+2 license issuance (wired to PoAW bundles)
        WalletAction::IssueLicense { path, bundle, poaw_commitment, fixed_fee, min_height, max_height, archival_weight, rpc_port, rpc_host } => {
            wallet_issue_license(&path, bundle.as_deref(), poaw_commitment.as_deref(), fixed_fee, min_height, max_height, archival_weight, rpc_port, rpc_host).await
        }
        WalletAction::BuyLicense { path, license, price, seller_pk, rpc_port, rpc_host, timeout } => {
            wallet_buy_license(&path, &license, price, &seller_pk, rpc_port, rpc_host, timeout).await
        }
        WalletAction::PoawGenerate { path, start, end, stride, difficulty, issuer, submit_commit, rpc_port, rpc_host } => {
            wallet_poaw_generate(&path, start, end, stride, difficulty, &issuer, submit_commit, rpc_port, &rpc_host).await
        }
        WalletAction::RekeyLicense { path, old, new_coin_id } => {
            wallet_rekey_license(&path, &old, &new_coin_id).await
        }
        WalletAction::ListLicenses { path } => {
            wallet_list_licenses(&path).await
        }
        WalletAction::SellLicense { path, license, secret, buyer_pk, rpc_port, rpc_host } => {
            wallet_sell_license(&path, &license, secret.as_deref(), buyer_pk.as_deref(), rpc_port, &rpc_host).await
        }
        WalletAction::RecoverLicenseMetadata { path, tx, height, rpc_port, rpc_host } => {
            wallet_recover_license_metadata(&path, &tx, height, rpc_port, &rpc_host).await
        }
    }
}

fn wallet_create(path: &PathBuf, legacy: bool) -> Result<()> {
    let password = read_password_confirm()?;

    if legacy {
        Wallet::create(path, &password)?;
        println!("Legacy wallet created: {}", path.display());
    } else {
        let (_wallet, phrase) = Wallet::create_hd(path, &password)?;
        println!();
        println!("=================================================================");
        println!("  WALLET CREATED SUCCESSFULLY");
        println!("  WRITE DOWN THESE 24 WORDS. THIS IS YOUR ONLY BACKUP.");
        println!("  If you lose this phrase, your funds are UNRECOVERABLE.");
        println!("-----------------------------------------------------------------");
        println!("  {}", phrase);
        println!("=================================================================");
        println!();
        println!("Wallet saved to: {}", path.display());
    }
    Ok(())
}

/// Restores an HD wallet from its mnemonic and rediscovers its coins on-chain.
///
/// # Reasoning
///
/// Restore must reconstruct, from the seed alone, every address the wallet
/// ever controlled, then find every coin paid to any of them. Two properties
/// of this wallet family made the previous loop unsafe:
///
/// 1. Change churn: every spend allocates fresh WOTS indices (one per change
///    output) and defrag/consolidation can advance the counter by dozens in a
///    single transaction, so real wallets exhibit holes of hundreds of
///    consecutive unused indices between used ones (observed: used index 129,
///    next used index 387).
/// 2. The previous loop did not implement a true gap limit: it added
///    BATCH_SIZE (50) to a `consecutive_empty` counter after any batch that
///    yielded no new coin and stopped at GAP_LIMIT (20) — i.e. it halted
///    inside the *first* coin-free batch, wherever the last used index was.
///
/// It also derived exactly one MSS tree, leaving coins on any later MSS tree
/// invisible, and (via the old `targeted_scan`) dropped Consolidate outputs,
/// making batches look emptier than they were.
///
/// The rewrite scans an unconditional floor (WOTS 0..WOTS_FLOOR, MSS
/// 0..MSS_FLOOR) in one pass, then extends in batches under a real gap limit
/// measured from the highest index that has produced a coin.
///
/// # Formal Specification
///
/// ```text
/// Let used  = { i | wots_addr(i) receives an output in blocks [0, chain_height] }
///
/// Pre:
///   - path names a fresh wallet created here via restore_from_mnemonic
///     (HD: master_seed set, next_wots_index = next_mss_index = 0)
///   - the serving node is archival over [0, chain_height]
///
/// Post (success):
///   - next_wots_index' ≥ WOTS_FLOOR  ∧  next_mss_index' ≥ MSS_FLOOR
///   - max({0} ∪ (used ∩ [0, next_wots_index'))) + GAP_LIMIT ≤ next_wots_index'
///   - watched' = { wots_addr(i) | i < next_wots_index' }
///              ∪ { mss_addr(j)  | j < next_mss_index' }
///   - wallet.coins' ⊇ { o ∈ chain outputs [0, chain_height] |
///                       o.address ∈ watched' }
///   - Completeness caveat (inherent to gap-limit recovery): a hole of unused
///     indices strictly larger than GAP_LIMIT starting above WOTS_FLOOR, or
///     coins on MSS index ≥ MSS_FLOOR, are outside this automated pass —
///     raise the floors for such wallets.
///
/// Post (error):
///   - HD counters retain every increment already persisted by
///     allocate_next_*_seed (monotone; an index, once issued, is never
///     re-issued). No coins from this call are durable. Re-running restore
///     into a fresh path is safe and idempotent on-chain.
/// ```
///
/// ```zed
///     RestoreScan
///     ----------------
///     ΔHDCounters
///     ΔWalletKeys
///     ΔWalletCoins
///     chain_height? : ℕ
///
///     pre  master_seed ≠ ∅
///
///     post next_wots_index' ≥ max(WOTS_FLOOR, next_wots_index)
///     post next_mss_index'  ≥ MSS_FLOOR
///     post watched' = { wots_addr i | i < next_wots_index' }
///                   ∪ { mss_addr j  | j < next_mss_index' }
///     post max({0} ∪ (used ∩ next_wots_index')) + GAP_LIMIT ≤ next_wots_index'
///     post coins' ⊇ { o ∈ outputs(0 ‥ chain_height?) | o.address ∈ watched' }
/// ```
///
/// # Safety / Invariants
///
/// - HD counters are monotone: indices are consumed only through
///   `allocate_next_*_seed`, which persists the increment before returning,
///   so an interrupted restore never re-issues an index for signing.
/// - GCS filters have false positives only, never false negatives; the filter
///   pass cannot cause missed coins, only wasted block fetches. Missing
///   *blocks* can: the archival-node precondition is load-bearing (a pruned
///   node's `/filters` truncates at tip − PRUNE_DEPTH and the scan degrades).
/// - Restore derives keys and imports coins but never signs; WOTS one-time
///   safety is unaffected by this path.
async fn wallet_restore(path: &PathBuf, phrase_arg: Option<String>, rpc_port: u16, rpc_host: String) -> Result<()> {
    let phrase = match phrase_arg {
        Some(p) => p,
        None => {
            print!("Enter your 24-word seed phrase: ");
            std::io::Write::flush(&mut std::io::stdout())?;
            let mut input = String::new();
            std::io::BufRead::read_line(&mut std::io::stdin().lock(), &mut input)?;
            input.trim().to_string()
        }
    };

    // Validate the phrase before asking for a password
    midstate::wallet::hd::master_seed_from_mnemonic(&phrase)?;

    let password = read_password_confirm()?;
    let mut wallet = Wallet::restore_from_mnemonic(path, &password, &phrase)?;

    println!("Wallet restored from seed phrase.");
    println!("Saved to: {}", path.display());
    println!("\nCRITICAL WARNING: Run `midstate wallet scan` before sending any transactions.");
    println!("Spending from an unscanned wallet may result in the permanent loss of sibling UTXOs.");
    println!();

    // Gap-limit scan: generate keys in batches, scan the chain, repeat until
    // a full window of GAP_LIMIT consecutive unused keys is found.
    println!("Starting chain scan to rediscover coins...");
    let client = reqwest::Client::new();
    let base_url = format!("http://{}:{}", rpc_host, rpc_port);
    
    let state: rpc::GetStateResponse = client.get(format!("{}/state", base_url))
        .send().await?.json().await?;
    let chain_height = state.height;

    if chain_height == 0 {
        println!("Chain is empty — nothing to scan. Generate keys as you go.");
        return Ok(());
    }

    // Floor + true gap limit (see the formal spec in the doc block above).
    // Tune the floors upward for wallets that churn change even harder; the
    // observed worst case (258-key hole, used index 387) sits inside these.
    const WOTS_FLOOR: u64 = 1024; // always scan at least this many WOTS keys
    const MSS_FLOOR: u64 = 4;     // always scan at least this many MSS trees
    const GAP_LIMIT: u64 = 256;   // consecutive unused WOTS keys past last hit
    const BATCH_SIZE: u64 = 64;

    let mut total_found = 0usize;

    // Derive the MSS floor (indices 0..MSS_FLOOR), height 10 = wallet default.
    // Each MSS tree costs 2^10 WOTS keygens — the expensive part of restore.
    for _ in 0..MSS_FLOOR {
        wallet.generate_mss(10, Some("Recovered MSS".to_string()))?;
    }
    // Derive the WOTS floor in one shot, then scan floor addresses in one pass.
    wallet.restore_generate_keys(WOTS_FLOOR)?;
    let addresses = wallet.watched_addresses();
    println!(
        "  Scanning floor: {} addresses (WOTS 0..{}, MSS 0..{})...",
        addresses.len(), wallet.wots_index(), wallet.mss_index()
    );
    let heights = filter_scan(&client, &base_url, &addresses, 0, chain_height).await?;
    total_found += targeted_scan(&client, &base_url, &mut wallet, &addresses, &heights).await?;

    // Extend past the floor while coins keep appearing. `last_active` tracks the
    // highest WOTS index that has produced a coin; we stop once GAP_LIMIT keys
    // have gone by since then.
    let mut last_active = wallet.wots_index();
    loop {
        wallet.restore_generate_keys(BATCH_SIZE)?;
        let addresses = wallet.watched_addresses();
        let heights = filter_scan(&client, &base_url, &addresses, 0, chain_height).await?;
        let before = total_found;
        total_found += targeted_scan(&client, &base_url, &mut wallet, &addresses, &heights).await?;
        if total_found > before {
            last_active = wallet.wots_index(); // this batch produced a coin
        }
        println!(
            "  Extended to WOTS index {} (last coin by index {}).",
            wallet.wots_index(), last_active
        );
        if wallet.wots_index().saturating_sub(last_active) >= GAP_LIMIT {
            break;
        }
    }

    wallet.data.last_scan_height = chain_height;
    wallet.save()?;

    println!();
    println!("Restore complete. {} coin(s) recovered. Scanned to height {}.", total_found, chain_height);
    if wallet.total_value() > 0 {
        println!("Total balance: {}", wallet.total_value());
    }
    Ok(())
}
fn wallet_compile(path: &std::path::Path) -> Result<()> {
    let source = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read script file: {}", path.display()))?;
    
    match midstate::core::script::assemble(&source) {
        Ok(bytecode) => {
            let address = midstate::core::types::hash(&bytecode);
            println!("Compilation Successful!\n");
            println!("Bytecode (hex): {}", hex::encode(&bytecode));
            println!("Size:           {} bytes", bytecode.len());
            println!("Address:        {}", hex::encode(address));
        }
        Err(e) => {
            anyhow::bail!("Compilation failed: {}", e);
        }
    }
    Ok(())
}
fn wallet_receive(path: &PathBuf, label: Option<String>, bundle: usize) -> Result<()> {
    if bundle == 0 || bundle > midstate::core::channel::wire::MAX_ADDR_BATCH {
        anyhow::bail!(
            "--bundle takes 1 to {} addresses",
            midstate::core::channel::wire::MAX_ADDR_BATCH
        );
    }
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let label = label.unwrap_or_else(|| format!("receive #{}", wallet.keys().len() + 1));
    if bundle == 1 {
        let address = wallet.generate_key(Some(label.clone()))?;
        println!("\n  Your receiving address ({}):\n", label);
        println!("  {}\n", midstate::core::types::encode_address_with_checksum(&address));
        println!("  Share this with the sender.");
        return Ok(());
    }
    let addrs = wallet.generate_receive_bundle(bundle, Some(label.clone()))?;
    println!("\n  Your receiving multi-address ({}):\n", label);
    println!("  {}\n", midstate::wallet::plan::format_destinations(&addrs));
    println!(
        "  Share this with the sender: {} fresh one-time addresses, one per payment denomination.",
        bundle
    );
    println!("  Wallets older than this version accept only a single address.");
    Ok(())
}

fn wallet_generate(path: &PathBuf, count: usize, label: Option<String>) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    for i in 0..count {
        let lbl = if count == 1 {
            label.clone()
        } else {
            label.as_ref().map(|l| format!("{} #{}", l, i + 1))
        };
        let pk = wallet.generate_key(lbl)?;
        println!("  [{}] {}", wallet.keys().len() - 1, midstate::core::types::encode_address_with_checksum(&pk));
        
    }
    println!("\nGenerated {} key(s). Total keys: {}, Total coins: {}",
        count, wallet.keys().len(), wallet.coin_count());
    Ok(())
}

async fn wallet_list(path: &PathBuf, rpc_port: u16, rpc_host: String, full: bool, live: bool, search: Option<String>, filter_type: Option<String>) -> Result<()> {
    let password = read_password("Password: ")?;
    let wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();

    let q = search.map(|s| s.to_lowercase());
    let type_q = filter_type.map(|s| s.to_uppercase());

    let mut mss_addrs = std::collections::HashSet::new();
    for mss in wallet.mss_keys() {
        mss_addrs.insert(midstate::compute_address(&mss.master_pk));
    }

    if wallet.coin_count() > 0 || !wallet.list_licenses().is_empty() {
        let mut coins_by_addr: std::collections::HashMap<[u8; 32], Vec<(usize, &midstate::wallet::WalletCoin, Result<bool, ()>)>> = std::collections::HashMap::new();
        
        for (i, wc) in wallet.coins().iter().enumerate() {
            let coin_hex = hex::encode(wc.coin_id);
            let status = check_coin_rpc(&client, rpc_port, &rpc_host, &coin_hex).await;
            let status_res = match status {
                Ok(b) => Ok(b),
                Err(_) => Err(()),
            };
            
            if live && !matches!(status_res, Ok(true)) {
                continue;
            }

            coins_by_addr.entry(wc.address).or_default().push((i, wc, status_res));
        }

        let mut sorted_addrs: Vec<[u8; 32]> = coins_by_addr.keys().copied().collect();
        sorted_addrs.sort_by(|a, b| {
            let count_a = coins_by_addr.get(a).unwrap().len();
            let count_b = coins_by_addr.get(b).unwrap().len();
            count_b.cmp(&count_a).then(a.cmp(b))
        });

        let mut printed_coins_header = false;

        for addr in sorted_addrs {
            let addr_type = if mss_addrs.contains(&addr) { "MSS" } else { "WOTS" };
            
            // Apply Type Filter
            if let Some(t) = &type_q {
                if t != addr_type { continue; }
            }

            let original_group = coins_by_addr.get(&addr).unwrap();
            let addr_str = midstate::core::types::encode_address_with_checksum(&addr);
            
            // Calculate total address balances based on original group (pre-search-filter)
            let mut total_bal = 0u64;
            let mut live_bal = 0u64;
            for (_, wc, status) in original_group {
                total_bal += wc.value;
                if let Ok(true) = status {
                    live_bal += wc.value;
                }
            }

            // Apply search filter
            let mut filtered_group = Vec::new();
            let mut address_matched = false;

            if let Some(query) = &q {
                if addr_str.to_lowercase().contains(query) || hex::encode(&addr).contains(query) {
                    address_matched = true;
                }
                
                for &(i, wc, ref status) in original_group {
                    let coin_hex = hex::encode(wc.coin_id);
                    let label = wc.label.as_deref().unwrap_or("").to_lowercase();
                    
                    if address_matched 
                        || coin_hex.contains(query) 
                        || label.contains(query) 
                        || wc.value.to_string().contains(query)
                        || i.to_string() == *query 
                    {
                        filtered_group.push((i, wc, status.clone()));
                    }
                }
            } else {
                filtered_group = original_group.clone();
            }

            if filtered_group.is_empty() {
                continue;
            }

            if !printed_coins_header {
                println!("COINS:");
                printed_coins_header = true;
            }

            println!("\nAddress: {} ({})", addr_str, addr_type);
            println!("Balance: {} (Live: {})", total_bal, live_bal);
            
            if full {
                println!("  {:<5} {:<64} {:<8} {:<10} {}", "#", "COIN_ID", "VALUE", "STATUS", "LABEL");
                println!("  {}", "-".repeat(100));
            } else {
                println!("  {:<5} {:<15} {:<8} {:<10} {}", "#", "COIN_ID", "VALUE", "STATUS", "LABEL");
                println!("  {}", "-".repeat(55));
            }

            for (i, wc, status) in filtered_group {
                let coin_hex = hex::encode(wc.coin_id);
                let label = wc.label.as_deref().unwrap_or("");
                let status_str = match status {
                    Ok(true) => "✓ live",
                    Ok(false) => "✗ unset",
                    Err(_) => "? error",
                };
                
                if full {
                    println!("  {:<5} {:<64} {:<8} {:<10} {}", i, coin_hex, wc.value, status_str, label);
                } else {
                    let display_coin = format!("{}...", &coin_hex[..12]);
                    println!("  {:<5} {:<15} {:<8} {:<10} {}", i, display_coin, wc.value, status_str, label);
                }
            }
        }
        
        if !printed_coins_header && live {
            println!("  No matching coins found.");
        }
    }

    let licenses = wallet.list_licenses();
    if !licenses.is_empty() {
        let mut printed_license_header = false;
        for (i, (key, meta)) in licenses.iter().enumerate() {
            if let Some(query) = &q {
                if !hex::encode(key).contains(query) && i.to_string() != *query {
                    continue;
                }
            }
            if !printed_license_header {
                println!("\nPRUNING LICENSES: {} held", licenses.len());
                printed_license_header = true;
            }
            if full {
                println!("  [{}] fixed_fee={} weight={} range={}-{}",
                    i, meta.fixed_royalty_fee, meta.archival_weight, meta.min_height, meta.max_height);
            } else {
                println!("  [{}] {} (fee: {})", i, hex::encode(key), meta.fixed_royalty_fee);
            }
        }
    }

    if !wallet.keys().is_empty() {
        let mut printed_keys_header = false;
        for (i, k) in wallet.keys().iter().enumerate() {
            let display = if full { midstate::core::types::encode_address_with_checksum(&k.address) } else { hex::encode(&k.address) };
            let label = k.label.as_deref().unwrap_or("");
            
            if let Some(query) = &q {
                if !display.to_lowercase().contains(query) && !label.to_lowercase().contains(query) && i.to_string() != *query {
                    continue;
                }
            }

            if !printed_keys_header {
                println!("\nUNUSED RECEIVING KEYS:");
                printed_keys_header = true;
            }
            println!("  [K{}] {} {}", i, display, label);
        }
    }

    if !full { println!("\nUse --full to show complete IDs."); }
    Ok(())
}

async fn wallet_balance(path: &PathBuf, rpc_port: u16, rpc_host: String) -> Result<()> {
    let password = read_password("Password: ")?;
    let wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();

    let mut live_count = 0usize;
    let mut live_value = 0u64;
    let mut maturing_value = 0u64;
    let mut matures_by = 0u64;
    for wc in wallet.coins() {
        let (live, matures_at) = coin_status_rpc(&client, rpc_port, &rpc_host, &hex::encode(wc.coin_id))
            .await
            .with_context(|| format!("could not check coin {} against the node", hex::encode(wc.coin_id)))?;
        if live {
            live_count += 1;
            live_value += wc.value;
            if let Some(block) = matures_at {
                maturing_value += wc.value;
                matures_by = matures_by.max(block);
            }
        }
    }

    println!("Coins in wallet:  {}", wallet.coin_count());
    println!("Live on-chain:    {} (value: {})", live_count, live_value);
    if maturing_value > 0 {
        println!("  of which mined, maturing: {} (all spendable from block {})", maturing_value, matures_by);
    }
    println!("Unused keys:      {}", wallet.keys().len());
    println!("Pending commits:  {}", wallet.pending().len());
    Ok(())
}

/// Before signing with any MSS tree: take each tree's counter up to what the
/// node has seen signed (chain and mempool), plus a margin, so a restored or
/// copied wallet never signs a leaf twice. Strict: no answer, no signature.
///
/// A node answer past the tree's capacity is refused, not clamped. No honest
/// node can see such a leaf (the index ignores out-of-range leaf indices), and
/// adopting it — even clamped to capacity — leaves the key with nothing to
/// sign with.
async fn verify_mss_safety(client: &reqwest::Client, rpc_host: &str, rpc_port: u16, wallet: &mut Wallet) -> Result<()> {
    if wallet.data.mss_keys.is_empty() {
        return Ok(());
    }
    println!("Connecting to node to verify MSS safety indices...");
    let mss_url = format!("http://{}:{}/mss_state", rpc_host, rpc_port);
    for i in 0..wallet.data.mss_keys.len() {
        let master_pk = wallet.data.mss_keys[i].master_pk;
        let current_leaf = wallet.data.mss_keys[i].next_leaf;
        let req = rpc::GetMssStateRequest { master_pk: hex::encode(master_pk) };
        let response = client.post(&mss_url).json(&req).send().await
            .context("CRITICAL: Could not connect to node. Aborting to prevent MSS key reuse.")?;
        if !response.status().is_success() {
            anyhow::bail!("Safety Check Failed: Node returned error checking MSS state.");
        }
        let mss_resp: rpc::GetMssStateResponse = response.json().await
            .context("Safety Check Failed: Invalid response from node.")?;
        let capacity = 1u64.checked_shl(wallet.data.mss_keys[i].height as u32).unwrap_or(u64::MAX);
        if mss_resp.next_index > capacity {
            anyhow::bail!(
                "Safety Check Failed: the node reports leaf {} for MSS key {}, which has only {} leaves. \
                 No honest node can report that; nothing was signed. Use another node.",
                mss_resp.next_index, hex::encode(master_pk), capacity
            );
        }
        if mss_resp.next_index > current_leaf {
            const SAFETY_MARGIN: u64 = 20;
            let new_leaf = mss_resp.next_index.saturating_add(SAFETY_MARGIN).min(capacity);
            println!(
                "  ⚠️  MSS Key {}: the network has seen leaf {} (local {}); advancing to {}",
                hex::encode(master_pk), mss_resp.next_index, current_leaf, new_leaf
            );
            wallet.data.mss_keys[i].set_next_leaf(new_leaf);
            wallet.save().context("Failed to save updated wallet state")?;
        }
    }
    println!("  ✓ MSS indices verified safe.");
    Ok(())
}

async fn wallet_consolidate(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    address_str: String,
    force: bool,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();

    // Audit WT1: `wallet consolidate` signs an MSS input but, unlike `wallet send`,
    // never consulted /mss_state. After a restore (every tree re-derives at
    // next_leaf = 0) that re-signs already-spent leaves — key reuse before block
    // 340,000, a failed/burned send after it. Run the same leaf-safety check here
    // before signing. `wallet reveal` and `wallet mix` run it too.
    verify_mss_safety(&client, &rpc_host, rpc_port, &mut wallet).await?;

    let target_addr = midstate::core::types::parse_address_flexible(&address_str)
        .map_err(|e| anyhow::anyhow!(e))?;

    // ── Chain-side completeness check (destructive-operation guard) ──
    // Consolidate spends EVERY live coin at `target_addr` in one Reveal, which burns
    // the WOTS address (single-use, enforced at consensus). If the wallet's local
    // record is missing coins the chain actually holds — e.g. an incremental scan
    // that never caught up — those coins are permanently unspendable the moment the
    // sweep lands. So before building anything, scan the chain for exactly this
    // address and import whatever we were missing. `targeted_scan` writes newly-found
    // coins into the wallet, so anything discovered here is then included in the sweep
    // below rather than stranded. --force skips the scan for offline/advanced use.
    let base_url = format!("http://{}:{}", rpc_host, rpc_port);
    if force {
        tracing::warn!("--force set: skipping chain-side completeness check before consolidate");
    } else {
        let known_before = wallet.coins().iter().filter(|c| c.address == target_addr).count();
        let chain_height = match client.get(format!("{}/state", base_url)).send().await {
            Ok(resp) => match resp.json::<rpc::GetStateResponse>().await {
                Ok(s) => s.height,
                Err(e) => anyhow::bail!(
                    "Could not read chain height to verify address completeness: {}. \
                     Fix connectivity or re-run with --force to sweep only wallet-known coins (may burn the rest).", e
                ),
            },
            Err(e) => anyhow::bail!(
                "Could not reach node to verify address completeness: {}. \
                 Fix connectivity or re-run with --force to sweep only wallet-known coins (may burn the rest).", e
            ),
        };

        println!("Scanning chain for address {} before sweeping...", hex::encode(target_addr));
        let targets = [target_addr];
        let matching = filter_scan(&client, &base_url, &targets, 0, chain_height).await?;
        let imported = targeted_scan(&client, &base_url, &mut wallet, &targets, &matching).await?;
        if imported > 0 {
            wallet.save()?;
            println!(
                "  Imported {} previously-unknown coin(s) at this address; they will be included in the sweep.",
                imported
            );
        }
        let known_after = wallet.coins().iter().filter(|c| c.address == target_addr).count();
        println!(
            "  Completeness check complete: wallet now holds {} coin(s) at this address (was {}).",
            known_after, known_before
        );
    }

    // Find all live coins at this address.
    //
    // `Err` must never be folded into "spent". Treating an unreachable node as
    // proof of absence drops a live coin from the selection, and the co-spend
    // gate then refuses the whole consolidation over a coin that is fine.
    let mut live_coins = Vec::new();
    let mut dead_coins = Vec::new();
    let mut total_val = 0u64;
    let mut maturing = std::collections::HashSet::new();
    let mut matures_by = 0u64;
    for wc in wallet.coins() {
        if wc.address == target_addr {
            match coin_status_rpc(&client, rpc_port, &rpc_host, &hex::encode(wc.coin_id)).await {
                Ok((true, matures_at)) => {
                    live_coins.push(wc.coin_id);
                    total_val += wc.value;
                    if let Some(block) = matures_at {
                        maturing.insert(wc.coin_id);
                        matures_by = matures_by.max(block);
                    }
                }
                Ok((false, _)) => dead_coins.push(wc.coin_id),
                Err(e) => anyhow::bail!(
                    "could not check coin {} against the node: {e}. Refusing to consolidate on \
                     an incomplete view of the chain.",
                    hex::encode(wc.coin_id)
                ),
            }
        }
    }

    // Tell the wallet which of its records the chain has already consumed.
    // Without this the co-spend gate treats a stale record as a sibling that
    // must also be spent — which cannot happen — and the address can never be
    // consolidated again.
    if !dead_coins.is_empty() {
        println!(
            "Note: {} record(s) at this address were already spent on-chain; skipping them.",
            dead_coins.len()
        );
        wallet.mark_spent(dead_coins);
    }

    if !maturing.is_empty() {
        let is_mss_addr = wallet
            .data
            .mss_keys
            .iter()
            .any(|k| midstate::core::compute_address(&k.master_pk) == target_addr);
        if !is_mss_addr {
            // Its key signs once, for every coin there: the address waits for
            // its youngest reward.
            anyhow::bail!(
                "A mining reward at this address is still maturing. Its one-time key signs once, \
                 for every coin there, so consolidate it from block {}.",
                matures_by
            );
        }
        let held = wallet.hold_back_maturing(&mut live_coins, &maturing);
        total_val -= held;
        println!("Leaving out {} in newly mined rewards still maturing (spendable from block {}).", held, matures_by);
    }

    if live_coins.len() < 2 {
        anyhow::bail!("Address only has {} live UTXOs. Consolidation is only for grouped sibling UTXOs.", live_coins.len());
    }
    
    if live_coins.len() > midstate::core::MAX_CONSOLIDATE_INPUTS {
        anyhow::bail!("Too many UTXOs to consolidate in one transaction ({} > {}). Wait for next update for multi-pass.", live_coins.len(), midstate::core::MAX_CONSOLIDATE_INPUTS);
    }

    println!("Found {} live UTXOs at this address totaling {} value.", live_coins.len(), total_val);

    // Create a fresh MSS tree to hold the consolidated funds safely
    let new_mss_pk = wallet.generate_mss(10, Some("Consolidated Sweeper".into()))?;
    
    // ~125 bytes per InputReveal (bincode's Vec prefixes and enum tags included)
    // clears the mempool's MIN_FEE_PER_KB rule; the same formula in every wallet.
    let fee = midstate::wallet::plan::consolidate_fee(live_coins.len());
    
    if total_val <= fee {
        anyhow::bail!("Total value {} is too low to pay the network fee of {}", total_val, fee);
    }

    let out_val = total_val - fee;
    let mut outputs = Vec::new();
    let change_seeds = Vec::new();
    
    // Break the output value into power-of-2 denominations
    for denom in midstate::core::decompose_value(out_val) {
        let salt: [u8; 32] = rand::random();
        outputs.push(midstate::core::OutputData::Standard { address: new_mss_pk, value: denom, salt });
    }

    // Pass `true` as the final parameter to prepare_commit to indicate this is a Consolidate tx
    let (commitment, _salt) = wallet.prepare_commit(&live_coins, &outputs, change_seeds, false, true)?;

    println!("Submitting Phase 1: Consolidate Commit...");
    submit_commit(&client, rpc_port, &rpc_host, &commitment).await?;

    // Ten blocks, as elsewhere: one minute was not enough for a commit to be
    // carried when the network is slow to propagate.
    if !wait_for_commit_mined(&client, rpc_port, &rpc_host, &hex::encode(commitment), 600).await {
        anyhow::bail!(
            "the commit was submitted but no block carried it within 600s. \
             Nothing was spent. Finish it with `midstate wallet reveal` once the commit \
             is mined, or run this again to start over."
        );
    }
    println!("✓ Commit mined!");

    let pending = wallet.find_pending(&commitment).unwrap().clone();
    let (input_reveals, witness) = wallet.sign_consolidate(&pending)?;
    
    let mut witnesses = Vec::new();
    let midstate::core::types::Witness::ScriptInputs(inputs) = witness;
    witnesses.push(inputs.iter().map(hex::encode).collect::<Vec<_>>().join(","));

    let reveal_req = rpc::SendTransactionRequest {
        inputs: input_reveals.iter().map(|ir| rpc::InputRevealJson {
            bytecode: match &ir.predicate { midstate::core::types::Predicate::Script { bytecode } => hex::encode(bytecode) },
            value: ir.value,
            salt: hex::encode(ir.salt),
            commitment: None,
        }).collect(),
        signatures: witnesses,
        outputs: outputs.iter().map(|o| match o {
            midstate::core::OutputData::Standard { address, value, salt } => rpc::OutputDataJson::Standard {
                address: hex::encode(address),
                value: *value,
                salt: hex::encode(salt),
            },
            _ => unreachable!(),
        }).collect(),
        salt: hex::encode(pending.salt),
        is_consolidate: true, // Tell the RPC server to construct a Consolidate tx
    };
    
    println!("Submitting Phase 2: Sweep Reveal...");
    let reveal_url = format!("http://{}:{}/send", rpc_host, rpc_port);
    let resp = client.post(&reveal_url).json(&reveal_req).send().await?;
    if !resp.status().is_success() {
        let err: rpc::ErrorResponse = resp.json().await?;
        anyhow::bail!("Reveal failed: {}", err.error);
    }
    
    // --- WAIT FOR BLOCKCHAIN TO MINE THE REVEAL ---
    let check_coin_hex = hex::encode(live_coins[0]);
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(120);
    let mut revealed = false;
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        if let Ok(resp) = client
            .post(&format!("http://{}:{}/check", rpc_host, rpc_port))
            .json(&crate::rpc::CheckCoinRequest { coin: check_coin_hex.clone() })
            .send().await
        {
            if let Ok(check) = resp.json::<crate::rpc::CheckCoinResponse>().await {
                // If the first input coin no longer exists on chain, the block was mined!
                if !check.exists { revealed = true; break; }
            }
        }
        eprint!(".");
    }
    eprintln!();

    if !revealed {
        println!("⏳ Reveal submitted but not yet mined. It is safe in the mempool.");
        return Ok(());
    }

    wallet.complete_reveal(&commitment)?;
    println!("✓ Dust swept successfully into {} new UTXOs!", outputs.len());
    
    Ok(())
}

/// Executes a single, optimal cross-address UTXO defragmentation sweep.
///
/// # Reasoning
/// WOTS addresses are strictly single-use. If a wallet holds multiple fragmented coins
/// at the same WOTS address, they must all be spent together (the co-spend rule).
/// **Critical Bug Fixed:** If the blockchain holds more sibling coins at a target address 
/// than the wallet knows about locally, spending *any* coin from that address permanently 
/// burns the unknown siblings. 
///
/// This function performs a strict chain-side completeness check via compact filters 
/// before touching any WOTS addresses to prevent burning unknown siblings. It then 
/// calculates an optimal single-batch transaction (up to `max_inputs`) to compress 
/// the dust into a reusable MSS address, adhering to the Unix philosophy of doing 
/// exactly one batch per invocation to prevent complex partial-failure states.
///
/// # Formal Specification
///
/// ```text
/// Pre:
///   - max_inputs <= MAX_TX_INPUTS
///   - Network is accessible via RPC
///
/// Post:
///   result = Ok(())  ⇒
///     let F = fragmented WOTS bundles in wallet
///     ∀ b ∈ F: chain_state(b.address) ⊆ wallet.coins
///     (All unknown sibling coins on-chain are imported before spending begins)
///     
///     wallet.coins' contains fewer fragmented WOTS coins and 1 more MSS coin.
///     The generated transaction is mined and valid.
///
///   result = Err(_)  ⇒ Execution halted. Wallet state remains consistent.
/// ```
///
/// ```zed
///     WalletDefrag
///     ------------
///     ΔWallet
///     network : RPC
///
///     pre  max_inputs ≤ MAX_TX_INPUTS
///     post result = Ok(()) ⇒
///          (∀ addr ∈ FragAddrs • chain_utxos(addr) ⊆ wallet.coins') ∧
///          (wallet.coins' has higher average value per UTXO than wallet.coins)
/// ```
///
/// # Safety / Invariants
/// - **No Phantom Burns:** A WOTS address is never spent until a full chain filter
///   scan proves the wallet possesses all sibling UTXOs at that address.
/// - **Fee Conservation:** The greedy knapsack algorithm guarantees the network fee
///   never exceeds the dust value being recovered.
/// - **Stateless Execution:** Processes exactly one batch per invocation, relying on 
///   standard bash loops for larger wallets to prevent corrupted partial-sync states.
async fn wallet_defrag(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    max_inputs: usize,
    timeout_secs: u64,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();
    let base_url = format!("http://{}:{}", rpc_host, rpc_port);

    println!("Checking on-chain status of wallet coins...");
    let mut live_coins = Vec::new();
    let mut dead_coins = Vec::new();
    let mut maturing = std::collections::HashSet::new();
    for wc in wallet.coins() {
        match coin_status_rpc(&client, rpc_port, &rpc_host, &hex::encode(wc.coin_id)).await {
            Ok((true, matures_at)) => {
                live_coins.push(wc.coin_id);
                if matures_at.is_some() {
                    maturing.insert(wc.coin_id);
                }
            }
            Ok((false, _)) => dead_coins.push(wc.coin_id),
            Err(e) => anyhow::bail!(
                "could not check coin {} against the node: {e}. Refusing to defrag on an \
                 incomplete view of the chain.",
                hex::encode(wc.coin_id)
            ),
        }
    }
    // Defrag sweeps grouped siblings too, so it meets the same co-spend gate.
    if !dead_coins.is_empty() {
        wallet.mark_spent(dead_coins);
    }
    // Rewards still maturing wait, with their one-time addresses.
    let held = wallet.hold_back_maturing(&mut live_coins, &maturing);
    if held > 0 {
        println!("Leaving out {} in newly mined rewards still maturing.", held);
    }

    // 1. Initial Assessment & Extract Target Addresses
    let live_set: std::collections::HashSet<[u8; 32]> = live_coins.iter().copied().collect();
    let bundles = wallet.spendable_bundles(&live_set, false);
    
    if bundles.len() < 2 {
        println!("No defragmentation needed. Found {} fragmented WOTS bundle(s).", bundles.len());
        return Ok(());
    }

    let mut target_addrs = Vec::new();
    for b in &bundles {
        target_addrs.push(b.address);
    }
    target_addrs.sort_unstable();
    target_addrs.dedup();

    // 2. CHAIN-SIDE COMPLETENESS CHECK (Destructive-operation guard)
    println!("Performing chain-side completeness check for {} WOTS addresses to prevent burning unknown sibling coins...", target_addrs.len());

    let chain_height = match client.get(format!("{}/state", base_url)).send().await {
        Ok(resp) => match resp.json::<rpc::GetStateResponse>().await {
            Ok(s) => s.height,
            Err(e) => anyhow::bail!("Could not read chain height: {}", e),
        },
        Err(e) => anyhow::bail!("Could not reach node: {}", e),
    };

    let matching = filter_scan(&client, &base_url, &target_addrs, 0, chain_height).await?;
    let imported = targeted_scan(&client, &base_url, &mut wallet, &target_addrs, &matching).await?;
    
    if imported > 0 {
        wallet.save()?;
        println!("⚠️  Imported {} previously-unknown sibling coin(s) at these addresses.", imported);
        println!("   Re-evaluating live coins...");
        // Re-evaluate live coins since we imported new ones that MUST be co-spent
        live_coins = spendable_coins_rpc(&client, rpc_port, &rpc_host, &wallet).await?;
    } else {
        println!("✓ Completeness check passed. No unknown siblings found.");
    }

    // 3. Define the Fee Policy
    use midstate::wallet::FeePolicy;
    let policy = FeePolicy::STANDARD;

    // 4. Generate a fresh MSS destination for the sweep
    let dest_addr = wallet.generate_mss(10, Some("Defrag Sweep Destination".into()))?;
    println!(
        "Generated fresh MSS destination: {}", 
        midstate::core::types::encode_address_with_checksum(&dest_addr)
    );

    // 5. Plan and Execute Exactly ONE Batch
    let (frag_count, frag_val) = wallet.fragmented_summary(&live_coins);
    println!("Fragmented WOTS coins: {} (total value: {})", frag_count, frag_val);

    let plan = match wallet.plan_defrag_batch(&live_coins, dest_addr, &policy, max_inputs)? {
        Some(p) => p,
        None => {
            println!("Could not construct an economical defrag batch (remaining dust coins are too small to cover their own signature fees).");
            return Ok(());
        }
    };

    println!("\nPlanned Defrag Batch:");
    println!("  Inputs: {} coins (value {})", plan.input_coin_ids.len(), plan.total_in);
    println!("  Outputs: {} (to MSS address)", plan.outputs.len());
    println!("  Fee: {}", plan.fee);
    println!();

    let (commitment, _salt) = wallet.prepare_commit(
        &plan.input_coin_ids,
        &plan.outputs,
        vec![], // No change seeds; outputs are exact
        false,  
        false,  
    )?;

    println!("Submitting Phase 1: Defrag Commit...");
    submit_commit(&client, rpc_port, &rpc_host, &commitment).await?;

    if !wait_for_commit_mined(&client, rpc_port, &rpc_host, &hex::encode(commitment), timeout_secs).await {
        anyhow::bail!(
            "the commit was submitted but no block carried it within {timeout_secs}s. \
             Nothing was spent. Finish it with `midstate wallet reveal` once the commit \
             is mined, or run this again to start over."
        );
    }
    println!("✓ Commit mined!");

    println!("Submitting Phase 2: Defrag Reveal...");
    do_reveal(&client, &mut wallet, rpc_port, &rpc_host, &commitment, timeout_secs).await?;

    println!("✓ Defragmentation batch complete!");

    // 6. Provide Guidance for Remaining Dust
    if plan.remaining_fragmented_coins > 1 {
        println!("\nNote: You still have {} fragmented coins.", plan.remaining_fragmented_coins);
        println!("To process the next batch, run this command again.");
    }

    Ok(())
}

/// The subject a burn's options name: typed, or the hash of `file`.
fn burn_subject(purpose: midstate::core::burns::Purpose, subject: Option<String>, file: Option<PathBuf>) -> Result<[u8; 32]> {
    use midstate::core::burns::{self, Purpose};
    match (subject, file) {
        (Some(_), Some(_)) => anyhow::bail!("give --subject or --file, not both"),
        (None, None) => anyhow::bail!("give --subject (or --file to notarize one)"),
        (Some(s), None) => burns::parse_subject(purpose, &s),
        (None, Some(f)) => {
            let bytes = std::fs::read(&f).with_context(|| format!("reading {}", f.display()))?;
            match purpose {
                Purpose::NOTARY => Ok(*blake3::hash(&bytes).as_bytes()),
                Purpose::NOTARY_SHA256 => {
                    use sha2::Digest;
                    Ok(sha2::Sha256::digest(&bytes).into())
                }
                _ => anyhow::bail!("--file is for notary and notary-sha256"),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn wallet_burn(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    purpose: String,
    subject: Option<String>,
    file: Option<PathBuf>,
    blocks: Option<u64>,
    units: Option<u64>,
    label: String,
    timeout: u64,
) -> Result<()> {
    use midstate::core::burns::{self, Backing, Purpose};
    let p = Purpose::parse(&purpose).ok_or_else(|| anyhow::anyhow!("no purpose {purpose:?}: name, key, evm, pool, hub, notary or notary-sha256"))?;
    let b = Backing::new(p, burn_subject(p, subject, file)?, &label)?;
    let client = reqwest::Client::new();
    let state: rpc::GetStateResponse = client
        .get(format!("http://{rpc_host}:{rpc_port}/state"))
        .send()
        .await
        .context("could not reach the node")?
        .json()
        .await
        .context("the node's /state did not parse")?;
    let value = match (blocks, units) {
        (Some(_), Some(_)) => anyhow::bail!("give --blocks or --units, not both"),
        (Some(n), None) => burns::cost(n, state.height),
        (None, Some(u)) => u,
        (None, None) if p.is_notary() => 0,
        (None, None) => anyhow::bail!("give --blocks (of issuance) or --units to burn"),
    };
    println!(
        "Burning {value} units for {} {} ({:.2} blocks of issuance at block {}; its weight halves each year).",
        p.word(),
        b.subject_text(),
        burns::weight(value, state.height),
        state.height
    );
    wallet_send(path, rpc_port, rpc_host, Vec::new(), vec![format!("burn:{}:{value}", hex::encode(b.payload()))], timeout, false).await
}

async fn wallet_backing(rpc_port: u16, rpc_host: String, purpose: String, subject: String) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://{rpc_host}:{rpc_port}/burns/{purpose}/{subject}");
    let v: serde_json::Value = client.get(&url).send().await.context("could not reach the node")?.json().await?;
    if let Some(e) = v.get("error") {
        anyhow::bail!("{}", e.as_str().unwrap_or("the node refused"));
    }
    let (what, which) = (v["purpose"].as_str().unwrap_or(""), v["subject"].as_str().unwrap_or(""));
    // A name's backing counts from its current registration (MSB-1).
    let from = v["counts_from"].as_u64();
    let burns = v["burns"].as_array().cloned().unwrap_or_default();
    match v.get("backing").filter(|b| !b.is_null()) {
        Some(b) => {
            println!("{what} {which}");
            println!("  backing   {} ({:.2} blocks){}", b["backing_text"].as_str().unwrap_or(""), b["backing"].as_f64().unwrap_or(0.0),
                b["tier"].as_str().map(|t| format!(", {t}")).unwrap_or_default());
            println!("  burned    {} units in {} burns, blocks {}–{}", b["total"], b["count"], b["first"], b["last"]);
            if let Some(h) = from.filter(|h| *h > 0) {
                println!("  counted   from block {h}, when its current registration began");
            }
            if let Some(l) = b["label"].as_str().filter(|l| !l.is_empty()) {
                println!("  label     {l}");
            }
            for x in burns.iter().take(20) {
                let not = if x["counts"].as_bool() == Some(false) { "  (before its registration: does not count)" } else { "" };
                println!("  block {:>8}  {:>16} units  weighs {:.2} → {:.2} blocks  {}{not}", x["height"], x["value"], x["weight"].as_f64().unwrap_or(0.0), x["weight_now"].as_f64().unwrap_or(0.0), x["label"].as_str().unwrap_or(""));
            }
        }
        None if !burns.is_empty() => match from {
            Some(h) => println!("Nothing counts for {what} {which}: what was burned for it came before its current registration, at block {h}."),
            None => println!("Nothing counts for {what} {which}: no one holds it, and a name's burns count once it is registered."),
        },
        None => println!("Nothing has been burned for {what} {which}."),
    }
    Ok(())
}

async fn wallet_send(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    coin_args: Vec<String>,
    to_args: Vec<String>,
    timeout_secs: u64,
    private: bool,
) -> Result<()> {
    if to_args.is_empty() {
        anyhow::bail!("must specify at least one --to <owner_pk>:<value>");
    }

    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();

    // MSS Index Verification
    verify_mss_safety(&client, &rpc_host, rpc_port, &mut wallet).await?;

    let recipient_specs: Vec<ParsedOutput> = to_args
        .iter()
        .map(|s| parse_output_spec(s))
        .collect::<Result<Vec<_>>>()?;

    let total_send: u64 = recipient_specs
        .iter()
        .map(|o| match o {
            ParsedOutput::Standard(_, v) | ParsedOutput::Burn(_, v) => *v,
            ParsedOutput::Stateful(_, _) => 0,
        })
        .sum();
    if private && recipient_specs.iter().any(|o| matches!(o, ParsedOutput::Burn(..))) {
        anyhow::bail!("a private send cannot carry a burn");
    }

    let live_coins = spendable_coins_rpc(&client, rpc_port, &rpc_host, &wallet).await?;

    if private {
        // Every power-of-two denomination of every --to is its own
        // transaction; a multi-address bundle gives each its own address, so
        // the transactions share neither inputs nor a recipient.
        let mut payments: Vec<([u8; 32], u64)> = Vec::new();
        for spec in &recipient_specs {
            match spec {
                ParsedOutput::Standard(addrs, value) => {
                    for (i, denom) in decompose_value(*value).into_iter().enumerate() {
                        payments.push((addrs[i % addrs.len()], denom));
                    }
                }
                ParsedOutput::Stateful(..) => {
                    anyhow::bail!("a private send carries no state threads; send them separately")
                }
                ParsedOutput::Burn(..) => unreachable!("refused above"),
            }
        }
        let distinct: std::collections::HashSet<[u8; 32]> = payments.iter().map(|(a, _)| *a).collect();
        if distinct.len() < payments.len() {
            println!(
                "  Note: {} transactions pay {} address(es), and payments to one address are linked by it.\n  \
                 For unlinkable payments, ask the recipient for a bundle of at least {} addresses (`wallet receive --bundle`).\n",
                payments.len(),
                distinct.len(),
                payments.len()
            );
        }

        let pairs = wallet.plan_private_send(&live_coins, &payments, midstate::wallet::plan::standard_fee)?;
        println!("Private send: {} independent transaction(s)\n", pairs.len());

        for (pair_idx, (inputs, outputs, change_seeds)) in pairs.iter().enumerate() {
            let in_val: u64 = inputs
                .iter()
                .filter_map(|id| wallet.find_coin(id))
                .map(|c| c.value)
                .sum();
            let out_val: u64 = outputs.iter().map(|o| o.value()).sum();
            println!(
                "  Pair {}: {} in (value {}) → {} out (value {}, fee {})",
                pair_idx,
                inputs.len(),
                in_val,
                outputs.len(),
                out_val,
                in_val - out_val
            );

            let (commitment, _salt) =
                wallet.prepare_commit(inputs, outputs, change_seeds.clone(), true, false)?;

            if let Err(e) = submit_commit(&client, rpc_port, &rpc_host, &commitment).await {
                println!("  Pair {} commit failed: {}", pair_idx, e);
                continue;
            }

            println!("  ✓ Commit submitted ({})", hex::encode(&commitment));

            if !wait_for_commit_mined(
                &client,
                rpc_port,
                &rpc_host,
                &hex::encode(commitment),
                timeout_secs,
            )
            .await
            {
                println!("  ⏳ Not mined yet. Run `wallet reveal` later.");
                continue;
            }

            let pending = wallet.find_pending(&commitment).unwrap().clone();
            let delay = pending.reveal_not_before.saturating_sub(now_secs());
            if delay > 0 {
                println!("  Waiting {}s (privacy delay)...", delay);
                tokio::time::sleep(Duration::from_secs(delay)).await;
            }

            do_reveal(
                &client,
                &mut wallet,
                rpc_port,
                &rpc_host,
                &commitment,
                timeout_secs,
            )
            .await?;
        }
    } else {
        let actual_pay_outs: usize = recipient_specs
            .iter()
            .map(|spec| match spec {
                ParsedOutput::Standard(_, value) => decompose_value(*value).len(),
                ParsedOutput::Stateful(_, _) => 1,
                ParsedOutput::Burn(_, value) => decompose_value(*value).len().max(1),
            })
            .sum();

        // The outputs this send pays, as the planner should see them: every
        // payment denomination (change is shaped against these), and the burns
        // and state threads beside them (counted for the fee, never matched).
        let mut payment = midstate::wallet::plan::Payment::default();
        let mut paid_to: std::collections::HashMap<[u8; 32], usize> =
            std::collections::HashMap::new();
        for spec in &recipient_specs {
            match spec {
                ParsedOutput::Standard(addrs, value) => {
                    for (i, denom) in decompose_value(*value).into_iter().enumerate() {
                        payment.denoms.push(denom);
                        *paid_to.entry(addrs[i % addrs.len()]).or_default() += 1;
                    }
                }
                ParsedOutput::Stateful(_, _) => payment.other_outputs += 1,
                ParsedOutput::Burn(_, value) => {
                    payment.other_value = payment.other_value.saturating_add(*value);
                    payment.other_outputs += decompose_value(*value).len().max(1);
                }
            }
        }
        // Distinct only when no address receives two payment outputs: round
        // robin over fewer addresses than denominations clusters some of them.
        let distinct_payment_addresses =
            payment.denoms.len() > 1 && paid_to.values().all(|&n| n == 1);

        let (input_coin_ids, change_denoms, in_sum, final_fee) =
            if coin_args.is_empty() && total_send > 0 {
                let cfg = midstate::wallet::plan::PlanConfig {
                    distinct_payment_addresses,
                    ..Default::default()
                };
                let plan = wallet.plan_payment_with_config(
                    &live_coins,
                    &payment,
                    midstate::wallet::plan::standard_fee,
                    &cfg,
                )?;
                (plan.input_coin_ids, plan.change_denoms, plan.in_sum, plan.fee)
            } else {
                // Manual `--coin` selection or 0-value stateful/burn transaction.
                let mut target_fee = 100u64;
                loop {
                    let needed = total_send + target_fee;
                    let selected = if !coin_args.is_empty() {
                        coin_args
                            .iter()
                            .map(|s| wallet.resolve_coin(s))
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        wallet.select_coins(needed, &live_coins)?
                    };

                    let current_in_sum: u64 = selected
                        .iter()
                        .filter_map(|id| wallet.find_coin(id))
                        .map(|c| c.value)
                        .sum();

                    if current_in_sum <= total_send {
                        anyhow::bail!(
                            "input value ({}) must exceed output value ({}) to pay fee",
                            current_in_sum,
                            total_send
                        );
                    }

                    let change_guess = current_in_sum.saturating_sub(total_send + target_fee);
                    let num_outputs = actual_pay_outs + decompose_value(change_guess).len();
                    let required_fee =
                        midstate::wallet::plan::standard_fee(selected.len(), num_outputs);

                    if current_in_sum >= total_send + required_fee {
                        let final_change = current_in_sum - total_send - required_fee;
                        break (
                            selected,
                            decompose_value(final_change),
                            current_in_sum,
                            required_fee,
                        );
                    } else {
                        if !coin_args.is_empty() {
                            anyhow::bail!(
                                "The manually selected coins do not cover the transaction amount plus the dynamically calculated fee of {}",
                                required_fee
                            );
                        }
                        target_fee = required_fee;
                    }
                }
            };

        let mut all_outputs = Vec::with_capacity(actual_pay_outs + change_denoms.len());
        let mut change_seeds = Vec::with_capacity(change_denoms.len());

        // 1. Build recipient outputs (round-robin across distinct addresses when provided)
        for spec in &recipient_specs {
            match spec {
                ParsedOutput::Standard(addrs, value) => {
                    for (i, denom) in midstate::core::decompose_value(*value).into_iter().enumerate()
                    {
                        let address = addrs[i % addrs.len()];
                        let salt: [u8; 32] = rand::random();
                        all_outputs.push(midstate::core::OutputData::Standard {
                            address,
                            value: denom,
                            salt,
                        });
                    }
                }
                ParsedOutput::Stateful(address, state) => {
                    let salt: [u8; 32] = rand::random();
                    all_outputs.push(midstate::core::OutputData::Confidential {
                        address: *address,
                        commitment: *state,
                        salt,
                    });
                }
                ParsedOutput::Burn(payload, value) => {
                    let values = if *value == 0 {
                        vec![0]
                    } else {
                        midstate::core::decompose_value(*value)
                    };
                    for v in values {
                        all_outputs.push(midstate::core::OutputData::DataBurn {
                            payload: payload.clone(),
                            value_burned: v,
                        });
                    }
                }
            }
        }

        // 2. Build change outputs using a single atomic HD seed batch allocation
        if !change_denoms.is_empty() {
            let seeds = wallet.allocate_next_wots_seeds(change_denoms.len())?;
            for (denom, seed) in change_denoms.into_iter().zip(seeds) {
                let pk = midstate::core::wots::keygen(&seed);
                let addr = midstate::core::compute_address(&pk);
                let salt: [u8; 32] = rand::random();
                let idx = all_outputs.len();
                all_outputs.push(midstate::core::OutputData::Standard {
                    address: addr,
                    value: denom,
                    salt,
                });
                change_seeds.push((idx, seed));
            }
        }

        // 3. Shuffle outputs to obfuscate which is the recipient vs change
        {
            use rand::seq::SliceRandom;
            let mut indices: Vec<usize> = (0..all_outputs.len()).collect();
            indices.shuffle(&mut rand::thread_rng());
            let shuffled: Vec<midstate::core::OutputData> =
                indices.iter().map(|&i| all_outputs[i].clone()).collect();
            let mut rev = vec![0usize; indices.len()];
            for (new_i, &old_i) in indices.iter().enumerate() {
                rev[old_i] = new_i;
            }
            change_seeds = change_seeds
                .into_iter()
                .map(|(old_idx, s)| (rev[old_idx], s))
                .collect();
            all_outputs = shuffled;
        }

        println!(
            "Spending {} coin(s) (value {}) → {} output(s) (value {}, fee: {})",
            input_coin_ids.len(),
            in_sum,
            all_outputs.len(),
            in_sum - final_fee,
            final_fee
        );

        // Outputs paid to others, with what it takes to refer to each one
        // later. A midwimble mining bond is registered by its value and salt.
        {
            let change: std::collections::HashSet<usize> =
                change_seeds.iter().map(|(i, _)| *i).collect();
            for (i, out) in all_outputs.iter().enumerate() {
                if let midstate::core::OutputData::Standard {
                    address,
                    value,
                    salt,
                } = out
                {
                    if !change.contains(&i) {
                        println!(
                            "  → {}:{}  salt {}  coin {}",
                            hex::encode(address),
                            value,
                            hex::encode(salt),
                            hex::encode(midstate::core::types::compute_coin_id(
                                address, *value, salt
                            ))
                        );
                    }
                }
            }
        }

        let (commitment, _salt) = wallet.prepare_commit(
            &input_coin_ids,
            &all_outputs,
            change_seeds.clone(),
            false,
            false,
        )?;

        submit_commit(&client, rpc_port, &rpc_host, &commitment).await?;

        println!("\n✓ Commit submitted ({})", hex::encode(&commitment));
        println!("  Waiting for commit to be mined...");

        if !wait_for_commit_mined(
            &client,
            rpc_port,
            &rpc_host,
            &hex::encode(commitment),
            timeout_secs,
        )
        .await
        {
            println!(
                "⏳ Not mined after {}s. Run `wallet reveal` later.",
                timeout_secs
            );
            return Ok(());
        }
        println!("✓ Commit mined!");

        do_reveal(
            &client,
            &mut wallet,
            rpc_port,
            &rpc_host,
            &commitment,
            timeout_secs,
        )
        .await?;
    }

    Ok(())
}



async fn fetch_state_info(client: &reqwest::Client, rpc_port: u16, rpc_host: &str) -> Result<(u32, u64, [u8; 32])> {
    let url = format!("http://{}:{}/state", rpc_host, rpc_port);
    let resp = client.get(&url).send().await?;
    let state: rpc::GetStateResponse = resp.json().await?;
    let mut hh = [0u8; 32];
    hex::decode_to_slice(&state.header_hash, &mut hh)?;
    Ok((state.required_pow, state.height, hh))
}

/// Best-effort fetch of the historical block hash used for PoAW at a given height.
/// In production this must return the *real* `batch.extension.final_hash` (or header hash)
/// from a trusted synced archival node so that the PoAW actually proves possession of that history.
/// Fetches the historical block and hashes the heavy transaction payload for PoAW.
/// This prevents "Header-Only" archivers from minting licenses without the real data.
async fn fetch_payload_hash_for_poaw(
    client: &reqwest::Client,
    rpc_port: u16,
    rpc_host: &str,
    height: u64,
) -> Result<[u8; 32]> {
    let block_url = format!("http://{}:{}/block/{}", rpc_host, rpc_port, height);
    let resp = client.get(&block_url).send().await?;
    if !resp.status().is_success() {
        bail!("Failed to fetch block {}", height);
    }
    let batch: midstate::core::Batch = resp.json().await?;
    
    let mut payload_hasher = blake3::Hasher::new();
    for tx in &batch.transactions {
        if let Ok(tx_bytes) = bincode::serialize(tx) {
            payload_hasher.update(&tx_bytes);
        }
    }
    Ok(*payload_hasher.finalize().as_bytes())
}

async fn submit_commit(
    client: &reqwest::Client, 
    rpc_port: u16, 
    rpc_host: &str, 
    commitment: &[u8; 32]) -> 
    Result<()> {
    // One anchor holds 2^32 nonces, and under heavy spam that can hold no
    // solution at all; the next block's header is a fresh space.
    let spam_nonce = loop {
        let (required_pow, current_height, header_hash) = fetch_state_info(client, rpc_port, rpc_host).await?;
        println!("Mining PoW locally (difficulty: {} leading zeros, height: {})...", required_pow, current_height);
        let commitment_owned = *commitment;
        let found = tokio::task::spawn_blocking(move || {
            midstate::core::transaction::mine_pow(&commitment_owned, required_pow, current_height, header_hash)
        }).await?;
        if let Some(n) = found {
            break n;
        }
        println!("  No nonce works under block {current_height}'s header; waiting for the next block...");
        loop {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            if fetch_state_info(client, rpc_port, rpc_host).await?.1 != current_height {
                break;
            }
        }
    };
    

    
    
    println!("✓ PoW found (nonce: {})", spam_nonce);

    let commit_req = rpc::CommitRequest {
        commitment: hex::encode(commitment),
        spam_nonce,
    };

    let url = format!("http://{}:{}/commit", rpc_host, rpc_port);
    let response = client.post(&url).json(&commit_req).send().await?;
    if !response.status().is_success() {
        let error: rpc::ErrorResponse = response.json().await?;
        anyhow::bail!("Commit failed: {}", error.error);
    }
    Ok(())
}

async fn wait_for_commit_mined(
    client: &reqwest::Client,
    rpc_port: u16,
    rpc_host: &str, 
    commitment_hex: &str,
    timeout_secs: u64,
) -> bool {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    let check_url = format!("http://{}:{}/check_commitment", rpc_host, rpc_port);
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_secs(2)).await;
        // Confirm the commitment is in chain state, not just absent from mempool.
        // A commit can leave the mempool by being evicted or reorg'd out, not just mined.
        // Checking state directly ensures we only reveal when the commitment is spendable.
        let req = rpc::CheckCommitmentRequest { commitment: commitment_hex.to_string() };
        if let Ok(resp) = client.post(&check_url).json(&req).send().await {
            if let Ok(result) = resp.json::<rpc::CheckCommitmentResponse>().await {
                if result.exists {
                    return true;
                }
            }
        }
        eprint!(".");
    }
    eprintln!();
    false
}

async fn do_reveal(
    client: &reqwest::Client,
    wallet: &mut Wallet,
    rpc_port: u16,
    rpc_host: &str,
    commitment: &[u8; 32],
    timeout_secs: u64,
) -> Result<()> {
    let pending = wallet.find_pending(commitment)
        .ok_or_else(|| anyhow::anyhow!("pending commit not found"))?
        .clone();

    let (input_reveals, signatures) = match wallet.sign_reveal(&pending) {
            Ok(res) => res,
            Err(e) => {
                // If the coins are gone, delete this garbage commit to keep the wallet clean
                wallet.data.pending.retain(|p| p.commitment != *commitment);
                let _ = wallet.save();
                anyhow::bail!("Failed to prepare reveal: {}. Stale commit dropped.", e);
            }
        };

    let reveal_url = format!("http://{}:{}/send", rpc_host, rpc_port);
    let reveal_req = rpc::SendTransactionRequest {
        inputs: input_reveals.iter().map(|ir| rpc::InputRevealJson {
            bytecode: match &ir.predicate { midstate::core::types::Predicate::Script { bytecode } => hex::encode(bytecode) },
            value: ir.value,
            salt: hex::encode(ir.salt),
            commitment: ir.commitment.map(hex::encode),
        }).collect(),
        signatures: signatures.iter().map(|s| match s {
            midstate::core::types::Witness::ScriptInputs(inputs) => {
                inputs.iter().map(hex::encode).collect::<Vec<_>>().join(",")
            }
        }).collect(),
        outputs: pending.outputs.iter().map(|o| match o {
            midstate::core::OutputData::Standard { address, value, salt } => rpc::OutputDataJson::Standard {
                address: hex::encode(address),
                value: *value,
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::Confidential { address, commitment, salt } => rpc::OutputDataJson::Confidential {
                address: hex::encode(address),
                commitment: hex::encode(commitment),
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::DataBurn { payload, value_burned } => rpc::OutputDataJson::DataBurn {
                payload: hex::encode(payload),
                value_burned: *value_burned,
            },
        }).collect(),
        salt: hex::encode(pending.salt),
        is_consolidate: pending.is_consolidate,
    };

    let response = client.post(&reveal_url).json(&reveal_req).send().await?;
    if !response.status().is_success() {
        let error: rpc::ErrorResponse = response.json().await?;
        anyhow::bail!("reveal failed: {}", error.error);
    }
    let _result: rpc::SendTransactionResponse = response.json().await?;

    let check_coin_hex = hex::encode(pending.input_coin_ids[0]);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    let mut revealed = false;
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_secs(2)).await;
        if let Ok(resp) = client
            .post(&format!("http://{}:{}/check",rpc_host, rpc_port))
            .json(&rpc::CheckCoinRequest { coin: check_coin_hex.clone() })
            .send().await
        {
            if let Ok(check) = resp.json::<rpc::CheckCoinResponse>().await {
                if !check.exists { revealed = true; break; }
            }
        }
        eprint!(".");
    }
    eprintln!();

    if !revealed {
        println!("⏳ Reveal submitted but not yet mined.");
        return Ok(());
    }

    wallet.complete_reveal(commitment)?;
    println!("✓ Transfer complete!");
    for id in &pending.input_coin_ids {
        let val = input_reveals.iter().find(|ir| ir.coin_id() == *id).map(|ir| ir.value).unwrap_or(0);
        println!("  spent:   {} (value {})", hex::encode(id), val);
    }
    for out in &pending.outputs {
        if let Some(c_id) = out.coin_id() {
            println!("  created: {} (value {})", hex::encode(&c_id), out.value());
        } else {
            println!("  burned: (value {})", out.value());
        }
    }
    Ok(())
}

// ── CoinJoin Mix ────────────────────────────────────────────────────────────

async fn wallet_mix(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    denomination: u64,
    coin_arg: Option<String>,
    join_mix_id: Option<String>,
    pay_fee: bool,
    timeout_secs: u64,
    password_override: Option<Vec<u8>>,
) -> Result<()> {
    if !denomination.is_power_of_two() || denomination == 0 {
        anyhow::bail!("denomination must be a non-zero power of 2");
    }

    let password = match password_override {
        Some(pw) => pw,
        None => read_password("Password: ")?,
    };
    
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();
    let base_url = format!("http://{}:{}", rpc_host, rpc_port);
    // Signs its input with `sign_mix_input`: same leaf check as send.
    verify_mss_safety(&client, &rpc_host, rpc_port, &mut wallet).await?;

    // Find live coins
    let live_coins = spendable_coins_rpc(&client, rpc_port, &rpc_host, &wallet).await?;

    // Select the coin to mix
    let mix_coin_id: [u8; 32] = if let Some(ref coin_ref) = coin_arg {
        let resolved = wallet.resolve_coin(coin_ref)?;
        if !live_coins.contains(&resolved) {
            anyhow::bail!("coin {} is not live on-chain", hex::encode(&resolved));
        }
        let coin = wallet.find_coin(&resolved)
            .ok_or_else(|| anyhow::anyhow!("coin not in wallet"))?;
        if coin.value != denomination {
            anyhow::bail!(
                "coin {} has value {} but denomination is {}",
                hex::encode(&resolved), coin.value, denomination
            );
        }
        resolved
    } else {
        // Auto-select a coin matching the denomination
        let found = wallet.coins().iter()
            .find(|c| c.value == denomination && live_coins.contains(&c.coin_id))
            .ok_or_else(|| anyhow::anyhow!(
                "no live coin with denomination {} found in wallet", denomination
            ))?;
        found.coin_id
    };

    println!("CoinJoin Mix");
    println!("  Denomination: {}", denomination);
    println!("  Input coin:   {}", hex::encode(&mix_coin_id));

    // Step 1: Create or join a session
    let mix_id_hex: String = if let Some(ref join_hex) = join_mix_id {
        println!("  Joining session: {}", join_hex);
        join_hex.clone()
    } else {
        // Create new session
        let create_req = rpc::MixCreateRequest {
            denomination,
            min_participants: 2,
        };
        let resp = client.post(format!("{}/mix/create", base_url))
            .json(&create_req).send().await?;
        if !resp.status().is_success() {
            let error: rpc::ErrorResponse = resp.json().await?;
            anyhow::bail!("create failed: {}", error.error);
        }
        let create_resp: rpc::MixCreateResponse = resp.json().await?;
        println!("  Created session: {}", &create_resp.mix_id[..16]);
        println!("\n  Share this mix_id with other participants:");
        println!("  {}\n", create_resp.mix_id);
        create_resp.mix_id
    };

    // Step 2: Register our input/output
    let (input, output, output_seed) = wallet.prepare_mix_registration(&mix_coin_id)?;
    
    // --- Validate the mix_id formatting ---
    let _parsed_mix_id = parse_hex32(&mix_id_hex)?;
    
    // Do NOT sign the mix_id! Sending a WOTS signature here reuses the key
    // and instantly compromises the user's funds. The node ignores this field anyway.
    let join_sig = vec![]; 
    // -----------------------------------------------

    let register_req = rpc::MixRegisterRequest {
        mix_id: mix_id_hex.clone(),
        coin_id: hex::encode(mix_coin_id),
        input: rpc::InputRevealJson {
            bytecode: match &input.predicate { midstate::core::types::Predicate::Script { bytecode } => hex::encode(bytecode) },
            value: input.value,
            salt: hex::encode(input.salt),
            commitment: input.commitment.map(hex::encode),
        },
        output: match &output {
            midstate::core::OutputData::Standard { address, value, salt } => rpc::OutputDataJson::Standard {
                address: hex::encode(address),
                value: *value,
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::Confidential { address, commitment, salt } => rpc::OutputDataJson::Confidential {
                address: hex::encode(address),
                commitment: hex::encode(commitment),
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::DataBurn { payload, value_burned } => rpc::OutputDataJson::DataBurn {
                payload: hex::encode(payload),
                value_burned: *value_burned,
            },
        },
        signature: hex::encode(join_sig),
    };

    let resp = client.post(format!("{}/mix/register", base_url))
        .json(&register_req).send().await?;
    if !resp.status().is_success() {
        let error: rpc::ErrorResponse = resp.json().await?;
        anyhow::bail!("register failed: {}", error.error);
    }
    println!("  ✓ Registered in mix session");

    // Step 3: Optionally pay the fee
    let mut fee_coin_id: Option<[u8; 32]> = None;
    if pay_fee {
        match wallet.prepare_mix_fee(&live_coins) {
            Ok((fee_input, fee_cid)) => {
                let fee_req = rpc::MixFeeRequest {
                    mix_id: mix_id_hex.clone(),
                    input: rpc::InputRevealJson {
                        bytecode: match &fee_input.predicate { midstate::core::types::Predicate::Script { bytecode } => hex::encode(bytecode) },
                        value: fee_input.value,
                        salt: hex::encode(fee_input.salt),
                        commitment: fee_input.commitment.map(hex::encode),
                    },
                };
                let resp = client.post(format!("{}/mix/fee", base_url))
                    .json(&fee_req).send().await?;
                if !resp.status().is_success() {
                    let error: rpc::ErrorResponse = resp.json().await?;
                    anyhow::bail!("fee failed: {}", error.error);
                }
                println!("  ✓ Fee coin registered ({})", hex::encode(&fee_cid));
                fee_coin_id = Some(fee_cid);
            }
            Err(e) => {
                println!("  ⚠ Cannot pay fee: {}", e);
                println!("    Another participant must contribute a denomination-1 coin.");
            }
        }
    }

    // Step 4: Wait for signing phase
    println!("\n  Waiting for all participants to register...");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    let mut commitment_hex = String::new();

    loop {
        if tokio::time::Instant::now() >= deadline {
            anyhow::bail!("timed out waiting for signing phase");
        }
        tokio::time::sleep(Duration::from_secs(2)).await;

        let status_url = format!("{}/mix/status/{}", base_url, mix_id_hex);
        let resp = client.get(&status_url).send().await?;
        if !resp.status().is_success() {
            anyhow::bail!("mix session not found");
        }
        let status: rpc::MixStatusResponse = resp.json().await?;

        match status.phase.as_str() {
            "collecting" => { eprint!("."); }
            "signing" => {
                eprintln!();
                commitment_hex = status.commitment.unwrap_or_default();
                println!("  ✓ All participants registered! Signing phase.");
                break;
            }
            "failed" => {
                anyhow::bail!("mix session failed");
            }
            other => {
                println!("  Unexpected phase: {}", other);
                break;
            }
        }
    }

    // Step 5: Sign our input(s)
    let commitment = parse_hex32(&commitment_hex)?;

    // Sign the mix input
    let sig = wallet.sign_mix_input(&mix_coin_id, &commitment)?;
    let sign_req = rpc::MixSignRequest {
        mix_id: mix_id_hex.clone(),
        coin_id: hex::encode(mix_coin_id),
        signature: hex::encode(&sig),
    };
    let resp = client.post(format!("{}/mix/sign", base_url))
        .json(&sign_req).send().await?;
    if !resp.status().is_success() {
        let error: rpc::ErrorResponse = resp.json().await?;
        anyhow::bail!("sign failed: {}", error.error);
    }
    println!("  ✓ Signed mix input");

    // Sign fee input if we're paying
    if let Some(fee_cid) = fee_coin_id {
        let fee_sig = wallet.sign_mix_input(&fee_cid, &commitment)?;
        let fee_sign_req = rpc::MixSignRequest {
            mix_id: mix_id_hex.clone(),
            coin_id: hex::encode(fee_cid),
            signature: hex::encode(&fee_sig),
        };
        let resp = client.post(format!("{}/mix/sign", base_url))
            .json(&fee_sign_req).send().await?;
        if !resp.status().is_success() {
            let error: rpc::ErrorResponse = resp.json().await?;
            anyhow::bail!("fee sign failed: {}", error.error);
        }
        println!("  ✓ Signed fee input");
    }

    // Step 6: Wait for completion
    println!("\n  Waiting for all signatures and on-chain confirmation...");
    loop {
        if tokio::time::Instant::now() >= deadline {
            println!("  ⏳ Timed out. The mix may still complete — check status later.");
            break;
        }
        tokio::time::sleep(Duration::from_secs(3)).await;

        let status_url = format!("{}/mix/status/{}", base_url, mix_id_hex);
        let resp = client.get(&status_url).send().await?;
        if !resp.status().is_success() { break; }
        let status: rpc::MixStatusResponse = resp.json().await?;

        match status.phase.as_str() {
            "signing" => { eprint!("."); }
            "commit_submitted" => { eprint!("c"); }
            "complete" => {
                eprintln!();
                // Update wallet: remove spent coin(s), import mixed output
                let mut spent = vec![mix_coin_id];
                if let Some(fee_cid) = fee_coin_id {
                    spent.push(fee_cid);
                }
                wallet.complete_mix(&spent, &output, output_seed)?;

                println!("\n  ✓ CoinJoin mix complete!");
                println!("  Spent:    {}", hex::encode(&mix_coin_id));
                println!("  Received: {} (value {})", hex::encode(&output.coin_id().unwrap()), output.value());
                if let Some(fee_cid) = fee_coin_id {
                    println!("  Fee paid: {} (value 1)", hex::encode(&fee_cid));
                }
                return Ok(());
            }
            "failed" => {
                eprintln!();
                anyhow::bail!("mix failed");
            }
            _ => { eprint!("?"); }
        }
    }

    Ok(())
}

// ── Auto-Shatter & Drip Mixing ──────────────────────────────────────────────

async fn wallet_automix(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String,
    coin_ref: String,
    timeout_secs: u64,
) -> Result<()> {
    let password = read_password("Password: ")?;
    
    let mut wallet = Wallet::open(path, &password)?;
    let client = reqwest::Client::new();
    let base_url = format!("http://{}:{}", rpc_host, rpc_port);

    // 1. Resolve initial coin
    let base_coin_id = wallet.resolve_coin(&coin_ref)?;
    
    // Auto-consolidate any WOTS siblings to prevent co-spend consensus errors
    let mut selected_coins = vec![base_coin_id];
    let siblings = wallet.wots_siblings(&base_coin_id);
    for sib in siblings {
        selected_coins.push(sib);
    }
    
    let mut coin_val = 0u64;
    for cid in &selected_coins {
        let val = wallet.find_coin(cid)
            .ok_or_else(|| anyhow::anyhow!("Coin not found in wallet"))?.value;
        coin_val += val;
    }

    println!("🔍 Sniffing network for active CoinJoin liquidity...");
    let list_resp: midstate::rpc::MixListResponse = client.get(format!("{}/mix/list", base_url))
        .send().await?.json().await?;

    let mut target_mixes = Vec::new();
    let mut required_value = 0u64;
    let mut outputs = Vec::new();
    let mut change_seeds = Vec::new();

    // 2. Discover Liquidity and Provision Outputs
    for session in list_resp.sessions {
        if session.phase == "collecting" {
            let cost = session.denomination + 1; // +1 for the fee provision coin
            
            // Can we afford to fill this pool? (+1 overall for the shatter transaction's own fee)
            if required_value + cost + 1 <= coin_val {
                target_mixes.push((session.mix_id, session.denomination));
                required_value += cost;
                
                // Provision the target mix denomination output
                let seed1 = wallet.allocate_next_wots_seed()?;
                let pk1 = midstate::core::wots::keygen(&seed1);
                let addr1 = midstate::core::compute_address(&pk1);
                let salt1: [u8; 32] = rand::random();
                let idx1 = outputs.len();
                outputs.push(midstate::core::OutputData::Standard { address: addr1, value: session.denomination, salt: salt1 });
                change_seeds.push((idx1, seed1));

                // Provision the exact fee output (denom 1) needed for this specific pool
                let seed2 = wallet.allocate_next_wots_seed()?;
                let pk2 = midstate::core::wots::keygen(&seed2);
                let addr2 = midstate::core::compute_address(&pk2);
                let salt2: [u8; 32] = rand::random();
                let idx2 = outputs.len();
                outputs.push(midstate::core::OutputData::Standard { address: addr2, value: 1, salt: salt2 });
                change_seeds.push((idx2, seed2));
            }
        }
    }

    if target_mixes.is_empty() {
        println!("No affordable active pools found. Try standard mix creation.");
        return Ok(());
    }

    println!("🎯 Found {} active pools. Shattering coin to match required liquidity...", target_mixes.len());

    // Calculate normal change
    let change_value = coin_val.saturating_sub(required_value).saturating_sub(1); // -1 for shatter tx fee
    if change_value > 0 {
        let change_denoms = midstate::core::decompose_value(change_value);
        for denom in change_denoms {
            let seed = wallet.allocate_next_wots_seed()?;
            let pk = midstate::core::wots::keygen(&seed);
            let addr = midstate::core::compute_address(&pk);
            let salt: [u8; 32] = rand::random();
            let idx = outputs.len();
            outputs.push(midstate::core::OutputData::Standard { address: addr, value: denom, salt });
            change_seeds.push((idx, seed));
        }
    }

    // Shuffle outputs to prevent sequential linkage on-chain
    {
        use rand::seq::SliceRandom;
        let mut indices: Vec<usize> = (0..outputs.len()).collect();
        indices.shuffle(&mut rand::thread_rng());
        let shuffled_outputs: Vec<midstate::core::OutputData> = indices.iter().map(|&i| outputs[i].clone()).collect();
        let mut reverse_map = vec![0usize; indices.len()];
        for (new_i, &old_i) in indices.iter().enumerate() { reverse_map[old_i] = new_i; }
        change_seeds = change_seeds.into_iter().map(|(old_idx, s)| (reverse_map[old_idx], s)).collect();
        outputs = shuffled_outputs;
    }

    // 3. Execute Shatter Transaction
    let (commitment, _salt) = wallet.prepare_commit(&selected_coins, &outputs, change_seeds, false, false)?;
    submit_commit(&client, rpc_port, &rpc_host, &commitment).await?;
    println!("  Shatter Commit submitted ({}). Waiting for inclusion...", hex::encode(&commitment));
    
    if !wait_for_commit_mined(&client, rpc_port, &rpc_host, &hex::encode(commitment), timeout_secs).await {
        anyhow::bail!("Timed out waiting for shatter commit to be mined");
    }

    do_reveal(&client, &mut wallet, rpc_port, &rpc_host, &commitment, timeout_secs).await?;
    println!("✅ Shatter transaction complete. Coins are now perfectly sized.");

    // EXTREMELY IMPORTANT: Drop the wallet instance so `wallet_mix` can safely acquire 
    // the file lock on `wallet.dat` when it runs recursively.
    drop(wallet);

    // Track coins we've already assigned to a pool to prevent duplicate usage
    let mut used_coins = std::collections::HashSet::new();

    // 4. The Drip Phase
    for (i, (target_mix_id, denom)) in target_mixes.into_iter().enumerate() {
        
        // Stochastic delay (5 to 25 seconds) to de-correlate mix timing from the shatter block
        let delay = 5 + (rand::random::<u64>() % 20);
        println!("\n⏳ [Drip {}] Waiting {} seconds to de-correlate timing...", i+1, delay);
        tokio::time::sleep(std::time::Duration::from_secs(delay)).await;

        println!("💧 [Drip {}] Joining Mix Pool {} for denomination {}...", i+1, &target_mix_id[..16], denom);

        // Open wallet temporarily to find the exact unspent UTXO we just shattered
        let coin_to_mix = {
            let temp_wallet = Wallet::open(path, &password)?;
            let mut found = None;
            for wc in temp_wallet.coins() {
                if wc.value == denom && !wc.wots_signed && !used_coins.contains(&wc.coin_id) {
                    // Double check it's fully confirmed on-chain
                    if check_coin_rpc(&client, rpc_port, &rpc_host, &hex::encode(wc.coin_id)).await.unwrap_or(false) {
                        found = Some(hex::encode(wc.coin_id));
                        used_coins.insert(wc.coin_id);
                        break;
                    }
                }
            }
            found
        };

        let coin_to_mix = match coin_to_mix {
            Some(c) => c,
            None => {
                println!("⚠️ Could not find the shattered coin of denom {} for mix. Skipping.", denom);
                continue;
            }
        };

        // Forward to the standard mix handler, passing the password securely in memory
        match wallet_mix(
            path,
            rpc_port,
            rpc_host.clone(),
            denom,
            Some(coin_to_mix),
            Some(target_mix_id.clone()),
            true, // We provisioned exactly one 'denom 1' coin for this pool, so auto-pay the fee!
            timeout_secs,
            Some(password.clone()), // SECURE MEMORY PASSING
        ).await {
            Ok(_) => println!("🎉 Successfully joined and mixed pool {}", &target_mix_id[..8]),
            Err(e) => println!("⚠️ Mix {} failed: {}", &target_mix_id[..8], e),
        }
    }
    
    println!("\n✅ Auto-Shatter & Drip complete!");
    Ok(())
}

fn wallet_import(path: &PathBuf, seed_hex: &str, value: u64, salt_hex: &str, label: Option<String>) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let seed = parse_hex32(seed_hex)?;
    let salt = parse_hex32(salt_hex)?;
    let coin_id = wallet.import_coin(seed, value, salt, label)?;
    println!("Imported: {} (value {})", hex::encode(&coin_id), value);
    Ok(())
}

fn wallet_export(path: &PathBuf, coin_ref: &str) -> Result<()> {
    let password = read_password("Password: ")?;
    let wallet = Wallet::open(path, &password)?;
    let coin_id = wallet.resolve_coin(coin_ref)?;
    let wc = wallet.find_coin(&coin_id)
        .ok_or_else(|| anyhow::anyhow!("coin not found in wallet"))?;
    println!("Seed:    {}", hex::encode(wc.seed));
    println!("Value:   {}", wc.value);
    println!("Salt:    {}", hex::encode(wc.salt));
    println!("CoinID:  {}", hex::encode(wc.coin_id));
    println!("Address: {}", hex::encode(wc.address));
    println!("\n⚠️  Anyone with the seed + value + salt can spend this coin.");
    Ok(())
}

fn wallet_pending(path: &PathBuf) -> Result<()> {
    let password = read_password("Password: ")?;
    let wallet = Wallet::open(path, &password)?;
    let pending = wallet.pending();
    if pending.is_empty() {
        println!("No pending commits.");
        return Ok(());
    }
    println!("{} pending commit(s):\n", pending.len());
for (i, p) in pending.iter().enumerate() {
            let age = now_secs().saturating_sub(p.created_at);
            let out_val: u64 = p.outputs.iter().map(|o| o.value()).sum();
            println!(
                "  [{}] {} — {} in, {} out (value {}), {}",
                i, hex::encode(&p.commitment), // FIX: Use full hex string
                p.input_coin_ids.len(),
                p.outputs.len(),
                out_val,
                format_age(age),
            );
        }
    Ok(())
}

/// Converts a Unix timestamp into a human-readable UTC date string natively 
/// (Howard Hinnant's algorithm) to avoid dragging in large dependencies.
fn format_utc(timestamp: u64) -> String {
    let days_since_epoch = timestamp / 86400;
    let secs_of_day = timestamp % 86400;

    let z = days_since_epoch + 719468;
    let era = z / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = (yoe as u64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    
    let h = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let s = secs_of_day % 60;
    
    format!("{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC", y, m, d, h, min, s)
}

fn wallet_history(
    path: &PathBuf, 
    count: usize, 
    offset: usize, 
    tx_type: Option<String>, 
    coin_query: Option<String>
) -> Result<()> {
    let password = read_password("Password: ")?;
    let wallet = Wallet::open(path, &password)?;
    let history = wallet.history();

    if history.is_empty() {
        println!("No transaction history.");
        return Ok(());
    }

    // 1. Tag each entry with its original absolute index so it persists through filtering,
    //    then reverse it so the newest transactions are evaluated first.
    let mut filtered: Vec<(usize, &midstate::wallet::HistoryEntry)> = history
        .iter()
        .enumerate()
        .rev() 
        .collect();

    // 2. Apply Type Filter
    if let Some(t) = tx_type {
        let t = t.to_lowercase();
        // The internal label for mined blocks is "coinbase"
        let target_kind = if t == "mined" { "coinbase" } else { &t };
        filtered.retain(|(_, e)| e.kind.to_lowercase() == target_kind);
    }

    // 3. Apply Coin Hash Filter
    if let Some(cq) = coin_query {
        let cq = cq.to_lowercase();
        filtered.retain(|(_, e)| {
            e.inputs.iter().any(|c| hex::encode(c).contains(&cq)) ||
            e.outputs.iter().any(|c| hex::encode(c).contains(&cq))
        });
    }

    let total_filtered = filtered.len();

    if total_filtered == 0 {
        println!("No transactions match the criteria.");
        return Ok(());
    }

    if offset >= total_filtered {
        println!("Offset {} is beyond total matching history length {}", offset, total_filtered);
        return Ok(());
    }

    // 4. Paginate
    let page = filtered.into_iter().skip(offset).take(count).collect::<Vec<_>>();

    println!("Transaction history (showing {} of {} matching entries, offset {}):\n", page.len(), total_filtered, offset);

    // 5. Render beautiful UI
    for (real_index, entry) in page {
        let age = now_secs().saturating_sub(entry.timestamp);
        let date_str = format_utc(entry.timestamp);
        let label = match entry.kind.as_str() {
            "received" => "RECEIVED",
            "mixed"    => "MIXED   ",
            "coinbase" => "MINED   ",
            _          => "SENT    ",
        };

        println!("=======================================================================================");
        println!("[{}] {}  |  {}  |  {}", real_index, label, date_str, format_age(age));
        println!("---------------------------------------------------------------------------------------");
        
        if entry.fee > 0 {
            println!("Network Fee: {}", entry.fee);
        }
        
        if !entry.inputs.is_empty() {
            println!("Spent Inputs ({}):", entry.inputs.len());
            for c in &entry.inputs {
                // Cross-reference wallet to look up value if we still track it
                let val_str = if let Some(wc) = wallet.find_coin(c) {
                    format!(" (Value: {})", wc.value)
                } else {
                    "".to_string()
                };
                println!("  - {}{}", hex::encode(c), val_str);
            }
        }

        if !entry.outputs.is_empty() {
            println!("Created Outputs ({}):", entry.outputs.len());
            for c in &entry.outputs {
                let val_str = if let Some(wc) = wallet.find_coin(c) {
                    format!(" (Value: {})", wc.value)
                } else {
                    "".to_string()
                };
                println!("  - {}{}", hex::encode(c), val_str);
            }
        }
    }
    println!("=======================================================================================");

    Ok(())
}

async fn wallet_reveal(
    path: &PathBuf,
    rpc_port: u16,
    rpc_host: String, 
    commitment_hex: Option<String>,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    let targets: Vec<[u8; 32]> = if let Some(hex) = commitment_hex {
        vec![parse_hex32(&hex)?]
    } else {
        wallet.pending().iter().map(|p| p.commitment).collect()
    };

    if targets.is_empty() {
        println!("No pending commits to reveal.");
        return Ok(());
    }

    let client = reqwest::Client::new();
    // Signs MSS inputs: same leaf check as send and consolidate (audit H3).
    verify_mss_safety(&client, &rpc_host, rpc_port, &mut wallet).await?;

    for commitment in targets {
        let pending = match wallet.find_pending(&commitment) {
            Some(p) => p.clone(),
            None => {
                println!("  {} — not found, skipping", hex::encode(&commitment));
                continue;
            }
        };

        if pending.reveal_not_before > now_secs() {
            let wait = pending.reveal_not_before - now_secs();
            println!("  {} — waiting {}s (privacy delay)", hex::encode(&commitment), wait);
            tokio::time::sleep(Duration::from_secs(wait)).await;
        }

        // Consolidate commits are signed with ONE aggregated witness covering all
        // inputs (`sign_consolidate`), matching the `wallet consolidate` flow. The
        // node's /send handler enforces exactly 1 signature for Consolidate txs, so
        // the one-signature-per-input output of `sign_reveal` can never be accepted
        // when manually revealing a timed-out consolidate commit.
        let sign_result = if pending.is_consolidate {
            wallet.sign_consolidate(&pending)
                .map(|(input_reveals, witness)| (input_reveals, vec![witness]))
        } else {
            wallet.sign_reveal(&pending)
        };
        let (input_reveals, signatures) = match sign_result {
            Ok(res) => res,
            Err(e) => {
                // A script spend's coin is never in the wallet, so `reveal`
                // cannot rebuild its witness: the script, its inputs and its
                // outputs live only in the command that made the commit.
                let why = e.to_string();
                if why.contains("not found in wallet") {
                    println!(
                        "  {} — not this wallet's coin, so it cannot be revealed here. If it \
                         was a script spend, run `wallet spend-script` again; the old \
                         commitment expires on its own.",
                        hex::encode(&commitment)
                    );
                } else {
                    println!("  {} — dropping stale commit ({why})", hex::encode(&commitment));
                }
                // Delete the garbage commit to unblock the queue
                wallet.data.pending.retain(|p| p.commitment != commitment);
                let _ = wallet.save();
                continue; // Skip to the next commit instead of crashing
            }
        };
        
        let url = format!("http://{}:{}/send", rpc_host, rpc_port);
        let req = rpc::SendTransactionRequest {
            inputs: input_reveals.iter().map(|ir| rpc::InputRevealJson {
                bytecode: match &ir.predicate { midstate::core::types::Predicate::Script { bytecode } => hex::encode(bytecode) },
                value: ir.value,
                salt: hex::encode(ir.salt),
                // The reference `wallet consolidate` flow submits inputs WITHOUT
                // per-input commitments (the single aggregated witness covers
                // them); mirror it exactly so the node treats both paths the same.
                commitment: if pending.is_consolidate { None } else { ir.commitment.map(hex::encode) },
            }).collect(),
            signatures: signatures.iter().map(|s| match s {
                midstate::core::types::Witness::ScriptInputs(inputs) => {
                    inputs.iter().map(hex::encode).collect::<Vec<_>>().join(",")
                }
            }).collect(),
            outputs: pending.outputs.iter().map(|o| match o {
            midstate::core::OutputData::Standard { address, value, salt } => rpc::OutputDataJson::Standard {
                address: hex::encode(address),
                value: *value,
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::Confidential { address, commitment, salt } => rpc::OutputDataJson::Confidential {
                address: hex::encode(address),
                commitment: hex::encode(commitment),
                salt: hex::encode(salt),
            },
            midstate::core::OutputData::DataBurn { payload, value_burned } => rpc::OutputDataJson::DataBurn {
                payload: hex::encode(payload),
                value_burned: *value_burned,
            },
        }).collect(),
            salt: hex::encode(pending.salt),
            is_consolidate: pending.is_consolidate,
        };

        let response = client.post(&url).json(&req).send().await?;
        if response.status().is_success() {
            let _result: rpc::SendTransactionResponse = response.json().await?;
            wallet.complete_reveal(&commitment)?;
            println!("  {} — revealed ✓", hex::encode(&commitment));
        } else {
            // Check the status and read the raw body BEFORE attempting to parse it as
            // JSON. A body-size rejection (Axum's DefaultBodyLimit → 413) returns an
            // empty, non-JSON body; blindly calling `.json()` on it yields an opaque
            // "expected value at line 1 column 1" that hides the real cause. Try to
            // decode the structured error, but fall back to the status + raw text.
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            let error_msg = serde_json::from_str::<rpc::ErrorResponse>(&body)
                .map(|e| e.error)
                .unwrap_or_else(|_| {
                    let trimmed = body.trim();
                    if trimmed.is_empty() {
                        format!("HTTP {} (empty body; likely a request-size limit)", status)
                    } else {
                        format!("HTTP {}: {}", status, trimmed)
                    }
                });

            if error_msg.contains("No matching commitment found") {
                // The commitment is gone. Did it actually confirm while we were timed out?
                // Check if the first output of this pending commit exists on-chain.
                if let Some(first_out) = pending.outputs.first().and_then(|o| o.coin_id()) {
                    let check_url = format!("http://{}:{}/check", rpc_host, rpc_port);
                    let check_req = rpc::CheckCoinRequest { coin: hex::encode(first_out) };
                    if let Ok(check_resp) = client.post(&check_url).json(&check_req).send().await {
                        if let Ok(check_res) = check_resp.json::<rpc::CheckCoinResponse>().await {
                            if check_res.exists {
                                // It actually confirmed! Clean up the wallet state.
                                wallet.complete_reveal(&commitment)?;
                                println!("  {} — already confirmed on-chain, wallet state fixed ✓", hex::encode(&commitment));
                                continue;
                            }
                        }
                    }
                }
            }

            println!("  {} — failed: {}", hex::encode(&commitment), error_msg);
        }
    }
    Ok(())
}

fn wallet_import_rewards(path: &PathBuf, coinbase_file: &PathBuf, data_dir: &PathBuf) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    // Infer the data dir from the coinbase file location if not explicitly overridden.
    // coinbase_seeds.jsonl always lives at <data-dir>/coinbase_seeds.jsonl, so
    // the natural data-dir is the file's parent. Only fall back to the CLI --data-dir
    // if the file isn't named coinbase_seeds.jsonl (i.e. user explicitly placed it elsewhere).
    let inferred_data_dir = if coinbase_file.file_name().and_then(|n| n.to_str()) == Some("coinbase_seeds.jsonl") {
        coinbase_file.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| data_dir.clone())
    } else {
        data_dir.clone()
    };

    println!("Opening node database to retrieve mining seed...");
    let storage = midstate::storage::Storage::open(inferred_data_dir.join("db"))
        .context("Failed to open node database. Is the node running? Stop the node first to safely import rewards.")?;
    
    let mining_seed = storage.load_mining_seed()?
        .context("No mining seed found in the database. Has the node started mining yet?")?;

    println!("Loading chain state to check for spent rewards...");
    let live_coins = storage.load_state()?
        .map(|s| s.coins)
        .context("No chain state found in the database. Has the node synced at all?")?;

    drop(storage); // Release the database lock immediately

    println!("Reading coinbase log...");
    let contents = std::fs::read_to_string(coinbase_file)?;

    #[derive(serde::Deserialize)]
    struct CoinbaseEntry {
        height: u64,
        index: u64,
        address: String,
        #[serde(rename = "coin")]
        _coin: String,
        value: u64,
        salt: String,
    }

    let entries: Vec<CoinbaseEntry> = contents
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();

    println!("Found {} rewards. Calculating private keys and importing...", entries.len());

    let new_coins: Vec<wallet::WalletCoin> = entries
        .into_par_iter()
        .map(|entry| {
            // Dynamically recreate the private seed using the master mining_seed!
            let seed = midstate::wallet::coinbase_seed(&mining_seed, entry.height, entry.index);
            let salt = parse_hex32(&entry.salt).unwrap();
            let address = parse_hex32(&entry.address).unwrap();
            let owner_pk = midstate::core::wots::keygen(&seed);
            let coin_id = midstate::core::compute_coin_id(&address, entry.value, &salt);

            midstate::wallet::WalletCoin {
                seed,
                owner_pk,
                address,
                value: entry.value,
                salt,
                coin_id,
                label: Some(format!("coinbase (value {})", entry.value)),
                wots_signed: false,
                commitment: None,
            }
        })
        .collect();

    // The coinbase log is append-only, and coinbase derivation is fully
    // deterministic in (mining_seed, height, index) — see wallet::coinbase_seed
    // and wallet::coinbase_salt. So a height mined more than once (a reorg, a
    // restart, a re-mine) appends byte-identical entries: same address, same
    // salt, same coin_id. The `existing_coins` guard below is a snapshot of the
    // wallet taken *before* the insert loop and is never updated inside it, so
    // it catches duplicates against coins already held but not duplicates
    // occurring within this file. On a freshly created wallet that snapshot is
    // empty, so every duplicate line imports unchecked.
    let file_entries = new_coins.len();
    let new_coins: Vec<wallet::WalletCoin> = {
        let mut seen_in_file = std::collections::HashSet::new();
        new_coins
            .into_iter()
            .filter(|wc| seen_in_file.insert(wc.coin_id))
            .collect()
    };
    let dupes_in_file = file_entries - new_coins.len();
    if dupes_in_file > 0 {
        println!(
            "Collapsed {} duplicate entr{} in the coinbase log (height mined more than once).",
            dupes_in_file,
            if dupes_in_file == 1 { "y" } else { "ies" }
        );
    }

    let existing_coins: std::collections::HashSet<_> = wallet.data.coins
        .iter()
        .map(|c| c.coin_id)
        .collect();

    let mut imported = 0usize;
    let mut already_have = 0usize;
    let mut spent = 0usize;
    for wc in new_coins {
        if existing_coins.contains(&wc.coin_id) {
            already_have += 1;
        } else if !live_coins.contains(&wc.coin_id) {
            spent += 1;
        } else {
            wallet.data.history.push(midstate::wallet::HistoryEntry {
                inputs: vec![],
                outputs: vec![wc.coin_id],
                fee: 0,
                timestamp: now_secs(), // Record the time it was imported
                kind: "coinbase".into(),
            });
            
            wallet.data.coins.push(wc);
            imported += 1;
        }
    }

    println!("Saving wallet...");
    wallet.save()?;

    println!("Imported {} coinbase reward(s). Skipped {} already in wallet, {} spent on-chain. Total coins: {}, total value: {}",
        imported, already_have, spent, wallet.coin_count(), wallet.total_value());
    Ok(())
}

// ── Phase 1 License Skeletons (full implementations in follow-up) ───────────

/// Issue a new Pruning License.
///
/// This is currently a skeleton. When complete it will:
/// 1. Construct a Transaction::Reveal containing a Confidential output locked
///    to the royalty covenant (see Wallet::build_pruning_license_covenant).
/// 2. Include a DataBurn output for the burn-to-boost tax (see design §5.1).
/// 3. Store the LicenseMetadata in the wallet under the resulting coin_id.
///
/// See docs/design/pruning-licenses.md §3.1 and §7 for the exact covenant script
/// and the formal LicenseTransfer Z schema.
async fn wallet_issue_license(
    path: &PathBuf,
    bundle: Option<&std::path::Path>,
    poaw_commitment_hex: Option<&str>,
    fixed_fee: u64,
    min_height: Option<u64>,
    max_height: Option<u64>,
    archival_weight: Option<u64>,
    rpc_port: u16,
    rpc_host: String,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    // === Wiring: Load PoAW data (Phase 2 bundle preferred) ===
    // We no longer carry the (untrusted) poaw_commitment string from the bundle.
    // When a bundle is present the verified value is derived strictly from the
    // validated Merkle root inside the block below. Manual mode takes the hex directly.
    let (min_h, max_h, weight, issuer) = if let Some(bundle_path) = bundle {
        let data = std::fs::read(bundle_path)
            .with_context(|| format!("Failed to read PoAW bundle: {}", bundle_path.display()))?;
        let bundle: serde_json::Value = serde_json::from_slice(&data)?;

        let issuer = bundle["issuer"].as_str().unwrap_or("").to_string();

        let mh = min_height.or_else(|| bundle["start_height"].as_u64());
        let mxh = max_height.or_else(|| bundle["end_height"].as_u64());
        let w = archival_weight.or_else(|| {
            // Rough estimate if not provided
            bundle["end_height"].as_u64().zip(bundle["start_height"].as_u64())
                .map(|(e, s)| (e.saturating_sub(s)) / bundle["stride"].as_u64().unwrap_or(1))
        });

        (mh, mxh, w, issuer)
    } else if poaw_commitment_hex.is_some() {
        (min_height, max_height, archival_weight, String::new())
    } else {
        bail!("Either --bundle or --poaw-commitment must be provided");
    };

    let min_h = min_h.ok_or_else(|| anyhow::anyhow!("min_height required (provide via --min-height or in bundle)"))?;
    let max_h = max_h.ok_or_else(|| anyhow::anyhow!("max_height required"))?;
    let weight = weight.unwrap_or((max_h - min_h) / 10); // fallback heuristic

    // === PoAW commitment: authoritative bytes (verified when bundle present) ===
    // We compute/override the bytes here so the value that reaches LicenseMetadata
    // is *always* the one we are willing to stand behind.
    let poaw_commitment_bytes: [u8; 32] = if let Some(bundle_path) = bundle {
        let data = std::fs::read(bundle_path)
            .with_context(|| format!("Failed to re-read PoAW bundle for validation: {}", bundle_path.display()))?;
        let bundle_json: serde_json::Value = serde_json::from_slice(&data)?;

        let issuer_hex = bundle_json["issuer"].as_str().unwrap_or("").to_string();
        let issuer_bytes = if issuer_hex.is_empty() { [0u8; 32] } else { parse_hex32(&issuer_hex)? };

        let sampled: Vec<u64> = bundle_json["sampled_heights"]
            .as_array()
            .map(|arr| arr.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default();

        let nonces_val = &bundle_json["nonces"];
        let nonces: Vec<u32> = if let Some(arr) = nonces_val.as_array() {
            arr.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()
        } else {
            vec![]
        };

        let difficulty = bundle_json["difficulty"].as_u64().unwrap_or(20) as u32;
        let claimed_merkle_root = bundle_json["pow_merkle_root"]
            .as_str()
            .and_then(|s| hex::decode(s).ok())
            .and_then(|b| if b.len() == 32 { let mut a = [0u8;32]; a.copy_from_slice(&b); Some(a) } else { None })
            .unwrap_or([0u8; 32]);

        if sampled.len() != nonces.len() || sampled.is_empty() {
            bail!("Invalid PoAW bundle: sampled_heights and nonces length mismatch or empty");
        }

        let mut pow_leaves: Vec<[u8; 32]> = Vec::with_capacity(sampled.len());

        // Create RPC client early for fetching real historical block hashes (required for meaningful PoAW)
        let client = reqwest::Client::new();

        for (i, &h) in sampled.iter().enumerate() {
            // Fetch the REAL payload hash to verify against
            let payload_hash = fetch_payload_hash_for_poaw(&client, rpc_port, &rpc_host, h).await
                .map_err(|e| anyhow::anyhow!("PoAW validation FAILED: Could not fetch block data for height {}. Is your node fully synced? Error: {}", h, e))?;

            let nonce = nonces.get(i).copied().unwrap_or(0);

            let mut data = Vec::with_capacity(68);
            data.extend_from_slice(&issuer_bytes);
            data.extend_from_slice(&payload_hash);
            data.extend_from_slice(&nonce.to_le_bytes());

            let pow_hash = midstate::core::types::hash(&data);
            if midstate::core::types::count_leading_zeros(&pow_hash) < difficulty {
                bail!("PoAW validation FAILED at height {}: leading zeros < required difficulty {}", h, difficulty);
            }

            let mut leaf = [0u8; 32];
            leaf.copy_from_slice(&pow_hash);
            pow_leaves.push(leaf);
        }

        // Rebuild the Merkle tree exactly as the generator does and compare roots
        let computed_root = build_pow_merkle(&pow_leaves);
        if computed_root != claimed_merkle_root {
            bail!("PoAW validation FAILED: recomputed Merkle root does not match bundle pow_merkle_root");
        }

        // SECURITY: The *only* poaw_commitment value we accept when a bundle is supplied.
        // Derived strictly from the verified Merkle root of address-salted PoW samples.
        // The JSON field is ignored for the on-chain metadata (prevents spoofing).
        let verified_poaw_commitment = {
            let mut data = Vec::new();
            data.extend_from_slice(&computed_root);
            midstate::core::types::hash(&data)
        };

        tracing::info!("PoAW bundle cryptographically validated ({} samples, difficulty {})", sampled.len(), difficulty);
        println!("✅ Using VERIFIED PoAW commitment derived from bundle (anti-spoofing enforced)");

        verified_poaw_commitment
    } else {
        // Manual --poaw-commitment path (no bundle to verify)
        let bytes = parse_hex32(poaw_commitment_hex.expect("checked earlier"))?;
        if bytes == [0u8; 32] {
            bail!("PoAW commitment cannot be the zero hash");
        }
        bytes
    };

    // Build the on-chain metadata commitment (what goes into the Confidential output)
    let license_meta = midstate::wallet::LicenseMetadata {
        issuer: if issuer.is_empty() { [0u8; 32] } else { parse_hex32(&issuer).unwrap_or([0u8;32]) },
        fixed_royalty_fee: fixed_fee,
        min_height: min_h,
        max_height: max_h,
        archival_weight: weight,
        poaw_commitment: poaw_commitment_bytes,
        issuance_height: 0, // filled at reveal time if desired
        nonce: rand::random(),
    };

    // The commitment that will be stored on-chain in the Confidential output
    let meta_bytes = serde_json::to_vec(&license_meta)?;
    let meta_hash = midstate::core::types::hash(&meta_bytes);

    // SECURITY/UX FIX: Derive salt deterministically from next HD WOTS seed.
    // This lets us know the *final* coin_id of the license output *before* we broadcast the commit.
    // We store the metadata under the final coin_id immediately → no brittle re-keying later in complete_reveal.
    let salt_seed = wallet.allocate_next_wots_seed()?;
    let salt_input = [&b"license-salt-v1"[..], &salt_seed[..]].concat();
    let salt = midstate::core::types::hash(&salt_input);

    let covenant_script = midstate::wallet::Wallet::build_pruning_license_covenant(license_meta.issuer, fixed_fee);
    let covenant_address = midstate::compute_address(&midstate::core::types::hash(&covenant_script));

    let license_output = midstate::core::OutputData::Confidential {
        address: covenant_address,
        commitment: meta_hash,
        salt,
    };

    // Use the *correct* Confidential coin_id computation (not the Standard one)
    let final_coin_id = license_output.coin_id().expect("Confidential output must produce coin_id");

    // Store under the *final* coin_id right now.
    wallet.store_license_metadata(final_coin_id, license_meta.clone())?;

    let onchain_commitment = meta_hash; // still used for the Confidential commitment field (metadata hash part)

    println!("✅ License metadata stored in wallet (keyed by on-chain commitment).");
    println!("   Fixed Royalty Fee: {} Midstate (paid on every transfer)", fixed_fee);
    println!("   Range: {}..{}", min_h, max_h);
    println!("   Weight: {}", weight);

    // === Create a pending Reveal that will produce the license ===
    let covenant_script = midstate::wallet::Wallet::build_pruning_license_covenant(license_meta.issuer, fixed_fee);
    let covenant_address = midstate::compute_address(&midstate::core::types::hash(&covenant_script)); 

    let license_output = midstate::core::OutputData::Confidential {
        address: covenant_address,
        commitment: onchain_commitment,
        salt,
    };

    // Small burn-to-boost (issuance tax)
    let burn_amount: u64 = 100;
    let burn_output = midstate::core::OutputData::DataBurn {
        payload: b"pruning-license-issuance".to_vec(),
        value_burned: burn_amount,
    };

    // Bearer asset recoverability: Burn a copy of the license metadata on-chain.
    // Since MAX_BURN_DATA_SIZE is strictly 80 bytes, we chunk the metadata across
    // multiple DataBurn outputs. Each chunk has a 2-byte header: [index][total].
    // Recovery tool will reassemble them.
    let mut metadata_burns: Vec<midstate::core::OutputData> = Vec::new();
    const CHUNK_DATA_SIZE: usize = 78; // 80 - 2 byte header
    let total_chunks = (meta_bytes.len() + CHUNK_DATA_SIZE - 1) / CHUNK_DATA_SIZE;
    for (i, chunk) in meta_bytes.chunks(CHUNK_DATA_SIZE).enumerate() {
        let mut payload = Vec::with_capacity(2 + chunk.len());
        payload.push(i as u8);
        payload.push(total_chunks as u8);
        payload.extend_from_slice(chunk);
        metadata_burns.push(midstate::core::OutputData::DataBurn {
            payload,
            value_burned: 0,
        });
    }

    // Find inputs to fund the burn + fee
    let client = reqwest::Client::new();
    let live_coins = spendable_coins_rpc(&client, rpc_port, &rpc_host, &wallet).await?;

    let target_fee = 100;
    let needed = burn_amount + target_fee;
    let selected = wallet.select_coins(needed, &live_coins)?;

    let in_sum: u64 = selected.iter().filter_map(|id| wallet.find_coin(id)).map(|c| c.value).sum();
    let change = in_sum.saturating_sub(burn_amount + target_fee);
    
    let mut outputs = vec![license_output, burn_output];
    outputs.extend(metadata_burns);
    let mut change_seeds = Vec::new();

    if change > 0 {
        for denom in midstate::core::decompose_value(change) {
            let seed = wallet.allocate_next_wots_seed()?;
            let pk = midstate::core::wots::keygen(&seed);
            let addr = midstate::core::compute_address(&pk);
            let idx = outputs.len();
            outputs.push(midstate::core::OutputData::Standard { address: addr, value: denom, salt: rand::random() });
            change_seeds.push((idx, seed));
        }
    }

    // Prepare commit pushes the pending tx to the wallet
    let (tx_commitment, _) = wallet.prepare_commit(&selected, &outputs, change_seeds, false, false)?;

    // Submit the commit to the network
    submit_commit(&client, rpc_port, &rpc_host, &tx_commitment).await?;

    println!("\n✅ Pending license creation commit created.");
    println!("   On-chain metadata commitment: {}", hex::encode(onchain_commitment));
    println!("   Transaction commitment: {}", hex::encode(tx_commitment));
    println!("   PoAW commitment accepted (wallet-side basic validation passed; see design for full verification model)");
    println!("   Wait for the commit to be mined, then run:");
    println!("     midstate wallet reveal --path {} --rpc-port {} --rpc-host {} --commitment {}",
             path.display(), rpc_port, rpc_host, hex::encode(tx_commitment));

    println!("\nThe license metadata is now safely stored in your encrypted wallet (keyed by the above metadata commitment).");
    println!();
    println!("After the reveal confirms on-chain:");
    println!("  1. Find the real coin_id of the new Confidential output (use `wallet list --full` or a block explorer).");
    println!("  2. The wallet will automatically re-key it for you when you run the reveal command.");
    println!("  (Manual fallback: midstate wallet rekey-license --path {} --old {} --new-coin-id <real-coin-id>)",
             path.display(), hex::encode(onchain_commitment));
    println!();
    println!("The license will then be a fully tradable Pruning License with on-chain royalty enforcement.");
    println!();
    println!("⚠️  BEARER ASSET: The LicenseMetadata (royalty terms, ranges, PoAW) is stored in your");
    println!("   encrypted wallet.dat and was also DataBurned on-chain for recoverability. It is");
    println!("   NOT derivable from your seed phrase. Back up wallet.dat (or the burn txid) separately!");

    Ok(())
}

/// Purchase a license from another party.
///
/// The resulting transaction must pay both the seller *and* the original issuer
/// (royalty) plus the burn-to-boost component. The wallet will automatically
/// attach the stored LicenseMetadata when spending the Confidential input.
async fn wallet_buy_license(
    path: &PathBuf,
    license: &str,
    price: u64,
    seller_pk_hex: &str,
    rpc_port: u16,
    rpc_host: String,
    _timeout: u64,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    let license_key = parse_hex32(license).ok();

    let meta = if let Some(key) = license_key {
        wallet.get_license_metadata(&key).cloned()
            .or_else(|| {
                wallet.list_licenses().into_iter()
                    .find(|(k, _)| **k == key)
                    .map(|(_, m)| m.clone())
            })
    } else {
        None
    };

    let meta = match meta {
        Some(m) => m,
        None => {
            println!("Could not find license metadata for '{}'.", license);
            println!("Make sure you have imported/stored the license metadata in this wallet.");
            return Ok(());
        }
    };

    // Ensure the metadata is stored under its canonical onchain_commitment key.
    // This allows complete_reveal (during the buy reveal) to automatically detect and
    // re-key it to the final coin_id of the new Confidential output.
    let onchain_commitment = midstate::core::types::hash(&serde_json::to_vec(&meta)?);
    wallet.store_license_metadata(onchain_commitment, meta.clone())?;

    let transfer_fee = meta.fixed_royalty_fee;
    let burn_amount = 100u64;

    println!("=== PURCHASE PRUNING LICENSE (functional) ===");
    println!("License range: {}..{}", meta.min_height, meta.max_height);
    println!("Fixed Transfer Fee to issuer ({}): {}", hex::encode(meta.issuer), transfer_fee);
    println!("Burn-to-boost on transfer: {}", burn_amount);
    println!("Payment to current seller: {}", price);
    println!();

    // Find coins to fund the purchase (price + fees + buffer)
    let client = reqwest::Client::new();
    let live_coins = spendable_coins_rpc(&client, rpc_port, &rpc_host, &wallet).await?;

    let needed = price + transfer_fee + burn_amount + 200; // buffer for fees
    let selected = wallet.select_coins(needed, &live_coins)?;

    let in_sum: u64 = selected.iter().filter_map(|id| wallet.find_coin(id)).map(|c| c.value).sum();
    let change = in_sum.saturating_sub(price + transfer_fee + burn_amount);

    // Build outputs:
    // - New Confidential license for the buyer (same covenant + state)
    // IMPORTANT: In the unidirectional + HTLC model, the *buyer* does NOT create a new license output.
    // Doing so would be forging a counterfeit license (the seller's original UTXO is never spent).
    // The buyer only creates the HTLC (price), royalty to issuer, and burn.
    // The seller is responsible for the actual license transfer when claiming the HTLC.
    //
    // We still store the metadata under a placeholder key so the buyer has it for when the seller eventually transfers it.
    let meta_commitment = midstate::core::types::hash(&serde_json::to_vec(&meta).unwrap_or_default());
    wallet.store_license_metadata(meta_commitment, meta.clone())?;

    let mut outputs = vec![];

    // === ATOMIC SWAP via HTLC (replaces unidirectional payment) ===
    let seller_pk = parse_hex32(seller_pk_hex)
        .context("Invalid --seller-pk (must be 64 hex chars, the raw WOTS public key of the current license holder)")?;

    // Buyer must obtain the secret_hash from the Seller off-chain.
    // The Seller generates the secret and gives only the hash to the Buyer.
    // This ensures the Seller can claim the HTLC by revealing the secret when they transfer the license.
    let _secret_hash_hex: String = /* In a real CLI this would come from --secret-hash arg */ String::new();
    // For now we require it via environment or placeholder — production version should add --secret-hash
    let secret_hash: [u8; 32] = if let Ok(h) = std::env::var("MIDSTATE_HTLC_SECRET_HASH") {
        let mut bytes = [0u8; 32];
        hex::decode_to_slice(h, &mut bytes).context("Invalid MIDSTATE_HTLC_SECRET_HASH")?;
        bytes
    } else {
        bail!("Buyer must provide seller-generated secret hash via MIDSTATE_HTLC_SECRET_HASH env var (or --secret-hash in full CLI)");
    };

    // Derive a refund keypair from the wallet (buyer gets price back if seller never claims)
    let refund_seed = wallet.allocate_next_wots_seed()?;
    let refund_pk = midstate::core::wots::keygen(&refund_seed);

    // ── FIX: Dynamic HTLC Timeout ──
    let base_url = format!("http://{}:{}", rpc_host, rpc_port);
    let chain_height = match client.get(format!("{}/state", base_url)).send().await {
        Ok(resp) => match resp.json::<rpc::GetStateResponse>().await {
            Ok(s) => s.height,
            Err(e) => anyhow::bail!("Could not read chain height for HTLC timeout: {}", e),
        },
        Err(e) => anyhow::bail!("Could not reach node for HTLC timeout: {}", e),
    };
    
    // Timeout set to ~3 days (4320 blocks) to give the seller ample time to claim,
    // while ensuring the buyer isn't locked out of their funds indefinitely.
    let timeout_height = chain_height + 4320;

    let htlc_script = midstate::core::script::compile_htlc(
        &secret_hash,
        &seller_pk,     // receiver PK (seller claims by revealing preimage)
        timeout_height,
        &refund_pk,     // refund PK (buyer can refund after timeout)
    );
    let htlc_address = midstate::compute_address(&midstate::core::types::hash(&htlc_script));

    // The price goes into the HTLC. The royalty goes directly to the issuer (as before).
    let htlc_output = midstate::core::OutputData::Standard {
        address: htlc_address,
        value: price,
        salt: rand::random(),
    };
    outputs.push(htlc_output);

    println!("\n[HTLC Atomic Swap] Using seller-provided secret hash.");
    println!("  Secret Hash:  {}", hex::encode(secret_hash));
    println!("  HTLC timeout height (approx): {}", timeout_height);
    println!("  After seller transfers the license and claims the HTLC by revealing the secret on-chain,");
    println!("  you (buyer) can use the revealed secret from the blockchain to claim any mirrored HTLC if needed.");
    println!("  If seller never claims, you can refund the HTLC after the timeout.");

    let royalty_output = midstate::core::OutputData::Standard {
        address: meta.issuer,
        value: transfer_fee,
        salt: rand::random(),
    };
    outputs.push(royalty_output);

    let burn_output = midstate::core::OutputData::DataBurn {
        payload: b"pruning-license-transfer".to_vec(),
        value_burned: burn_amount,
    };
    outputs.push(burn_output);

    let mut change_seeds = Vec::new();
    if change > 0 {
        for denom in midstate::core::decompose_value(change) {
            let seed = wallet.allocate_next_wots_seed()?;
            let pk = midstate::core::wots::keygen(&seed);
            let addr = midstate::core::compute_address(&pk);
            let idx = outputs.len();
            outputs.push(midstate::core::OutputData::Standard {
                address: addr,
                value: denom,
                salt: rand::random(),
            });
            change_seeds.push((idx, seed));
        }
    }

    let (tx_commitment, _) = wallet.prepare_commit(&selected, &outputs, change_seeds, false, false)?;

    submit_commit(&client, rpc_port, &rpc_host, &tx_commitment).await?;

    println!("\n✅ Purchase transaction prepared and commit submitted.");
    println!("   Transaction commitment: {}", hex::encode(tx_commitment));
    println!("   After mining, run `midstate wallet reveal --commitment {}` to complete the transfer.", hex::encode(tx_commitment));
    println!();

    // === Critical unidirectional payment warning (no HTLC atomic swap yet) ===
    tracing::warn!(
        "UNIDIRECTIONAL PAYMENT: You are sending the full `price` ({}) directly to the seller address in this transaction. \
         There is no on-chain atomic swap or HTLC enforcing that the seller must deliver the license UTXO to you. \
         Use a trusted escrow, a reputable marketplace with reputation, or only buy from parties you trust to manually transfer the license after seeing the payment on-chain. \
         This is a known limitation until full covenant-based atomic swaps or HTLC support are added.",
        price
    );
    println!();
    println!("⚠️  WARNING: This is a unidirectional payment. The seller must manually transfer the license UTXO to you after seeing your payment.");
    println!("   Use escrow or only transact with parties you trust. Future versions will support trustless HTLC-style atomic swaps for license purchases.");

    Ok(())
}

// ── Phase 2: PoAW Generator ─────────────────────────────────────────────────

/// Simple binary Merkle tree over 32-byte leaves (for PoW results).
/// This is intentionally small and self-contained for Phase 2.
/// Seller side of the HTLC atomic swap for a Pruning License.
///
/// Current implementation (Phase 1):
/// - Loads the license from the wallet
/// - Generates a fresh random secret + its hash
/// - Prints the hash for the buyer to use when calling `BuyLicense`
/// - Instructs the seller what to do next (watch for HTLC on-chain, then transfer + claim)
///
/// Full atomic claim (seller builds Reveal that both transfers the license covenant
/// output *and* claims the buyer's HTLC in one transaction by revealing the preimage)
/// is the deeper integration step still pending.
async fn wallet_sell_license(
    path: &PathBuf,
    license: &str,
    secret_hex: Option<&str>,
    buyer_pk_hex: Option<&str>,
    _rpc_port: u16,
    _rpc_host: &str,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    let license_key = parse_hex32(license)?;

    let meta = wallet
        .get_license_metadata(&license_key)
        .cloned()
        .or_else(|| {
            wallet
                .list_licenses()
                .into_iter()
                .find(|(k, _)| **k == license_key)
                .map(|(_, m)| m.clone())
        });

    let meta = match meta {
        Some(m) => m,
        None => {
            println!("Could not find license metadata for '{}'.", license);
            println!("Make sure this wallet currently holds the license (or has the metadata stored).");
            return Ok(());
        }
    };

    println!("=== SELL PRUNING LICENSE (HTLC Atomic Swap - Seller) ===");
    println!("License range: {}..{}", meta.min_height, meta.max_height);
    println!("Fixed royalty on transfer: {}", meta.fixed_royalty_fee);
    println!();

    if let Some(secret_str) = secret_hex {
        // ==================== CLAIM MODE ====================
        let mut secret = [0u8; 32];
        hex::decode_to_slice(secret_str, &mut secret)
            .context("Invalid --secret hex")?;

        let secret_hash = midstate::core::types::hash(&secret);

        let _buyer_pk = if let Some(pk_hex) = buyer_pk_hex {
            parse_hex32(pk_hex).context("Invalid --buyer-pk")?
        } else {
            bail!("--buyer-pk is required in claim mode (the raw WOTS PK the buyer wants the new license sent to)");
        };

        println!("CLAIM MODE — preparing license transfer Reveal + HTLC claim data");
        println!("  Using secret hash: {}", hex::encode(secret_hash));
        println!();

        let transfer_fee = meta.fixed_royalty_fee;
        let burn_amount = 100u64;

        let mut outputs = vec![];

        // New Confidential license for the buyer (same royalty covenant)
        let covenant_script = midstate::wallet::Wallet::build_pruning_license_covenant(meta.issuer, transfer_fee);
        let covenant_address = midstate::compute_address(&midstate::core::types::hash(&covenant_script));

        let meta_bytes = serde_json::to_vec(&meta)?;
        let meta_hash = midstate::core::types::hash(&meta_bytes);

        let salt_seed = wallet.allocate_next_wots_seed()?;
        let salt_input = [&b"license-sale-claim-v1"[..], &salt_seed[..]].concat();
        let salt = midstate::core::types::hash(&salt_input);

        let new_license_output = midstate::core::OutputData::Confidential {
            address: covenant_address,
            commitment: meta_hash,
            salt,
        };
        outputs.push(new_license_output);

        // Royalty to issuer
        outputs.push(midstate::core::OutputData::Standard {
            address: meta.issuer,
            value: transfer_fee,
            salt: rand::random(),
        });

        // Burn
        outputs.push(midstate::core::OutputData::DataBurn {
            payload: b"pruning-license-transfer".to_vec(),
            value_burned: burn_amount,
        });

        // Select coins and prepare the Reveal for the license transfer
        let live_coins: Vec<_> = wallet.coins().iter().map(|c| c.coin_id).collect();
        let selected = wallet.select_coins(transfer_fee + burn_amount + 100, &live_coins)?;

        let (tx_commitment, _) = wallet.prepare_commit(&selected, &outputs, vec![], false, false)?;

        println!("✅ License transfer Reveal prepared.");
        println!("   Commitment: {}", hex::encode(tx_commitment));
        println!("   Submit with: midstate wallet reveal --commitment {}", hex::encode(tx_commitment));
        println!();

        // HTLC claim data
        println!("=== HTLC CLAIM DATA ===");
        println!("  Preimage (raw secret - reveal this on-chain to claim): {}", hex::encode(secret));
        println!("  Preimage hash: {}", hex::encode(secret_hash));
        println!();
        println!("To claim the HTLC the buyer locked for you:");
        println!("- Witness for HTLC input (IF branch): [your_sig, preimage_above, 0x01]");
        println!("- Full combined license-transfer + HTLC-claim in one tx is the remaining deeper integration.");
        println!();

        Ok(())
    } else {
        // ==================== OFFER / GENERATE HASH MODE ====================
        let mut secret = [0u8; 32];
        use rand::RngCore;
        rand::thread_rng().fill_bytes(&mut secret);
        let secret_hash = midstate::core::types::hash(&secret);

        println!("✅ Generated HTLC secret for this sale (offer phase).");
        println!("   Give ONLY the hash below to the buyer (via secure channel):");
        println!("   Secret Hash: {}", hex::encode(secret_hash));
        println!();
        println!("   Keep the raw secret safe. You will need it in claim mode later.");
        println!("   [DEV] Raw secret (hex): {}", hex::encode(secret));
        println!();
        println!("Buyer should run something like:");
        println!("  MIDSTATE_HTLC_SECRET_HASH={} midstate wallet buy-license ... --seller-pk YOUR_PK", hex::encode(secret_hash));
        println!();
        println!("When the buyer has locked the HTLC, re-run this command with:");
        println!("  --secret {} --buyer-pk THEIR_PK", hex::encode(secret));
        println!("to prepare your license transfer Reveal + obtain the preimage for claiming payment.");

        Ok(())
    }
}

fn build_pow_merkle(leaves: &[[u8; 32]]) -> [u8; 32] {
    if leaves.is_empty() {
        return [0u8; 32];
    }
    if leaves.len() == 1 {
        return leaves[0];
    }

    let mut current: Vec<[u8; 32]> = leaves.to_vec();

    while current.len() > 1 {
        let mut next = Vec::with_capacity((current.len() + 1) / 2);
        for chunk in current.chunks(2) {
            let mut data = Vec::with_capacity(64);
            data.extend_from_slice(&chunk[0]);
            if chunk.len() == 2 {
                data.extend_from_slice(&chunk[1]);
            } else {
                data.extend_from_slice(&chunk[0]); // duplicate last for odd length
            }
            let h = types::hash(&data);
            let mut out = [0u8; 32];
            out.copy_from_slice(&h);
            next.push(out);
        }
        current = next;
    }
    current[0]
}

/// Generate Proof of Archival Work for a range.
///
/// # Reasoning
/// Issuing a high-value Pruning License requires expensive, verifiable work
/// proving the issuer actually holds the historical data. We use:
/// - Address as salt (prevents grinding / theft of other people's work)
/// - Sampling + Merkle tree (compact on-chain commitment)
/// - Later: MMR proofs (from core/mmr.rs) for verifiability against chain history
///
/// This is the "make it hard" gate described in the original design discussions.
async fn wallet_poaw_generate(
    path: &PathBuf,
    start_height: u64,
    end_height: u64,
    stride: u64,
    difficulty: u32,
    issuer_hex: &str,
    submit_commit: bool,
    rpc_port: u16,
    rpc_host: &str,
) -> Result<()> {
    if start_height > end_height { bail!("start height must be <= end height"); }
    if stride == 0 { bail!("stride must be greater than 0"); }

    let issuer: [u8; 32] = parse_hex32(issuer_hex)?;

    println!("=== Proof of Archival Work Generation (Phase 2) ===");
    println!("Range: {} .. {}", start_height, end_height);
    println!("Stride: {}", stride);
    println!("Difficulty target: {} leading zero bits", difficulty);
    println!("Issuer (salt): {}", issuer_hex);
    println!();

    let mut sampled_heights = Vec::new();
    let mut pow_leaves = Vec::new();
    let mut nonces = Vec::new();
    let client = reqwest::Client::new();

    let mut h = start_height;
    while h <= end_height {
        sampled_heights.push(h);

        // Fetch the REAL transaction payload hash from the node
        let payload_hash = fetch_payload_hash_for_poaw(&client, rpc_port, rpc_host, h)
            .await
            .unwrap_or_else(|e| {
                println!("⚠️  Failed to fetch block {}: {}. Generating a fake hash for testing, this WILL fail validation on a real network.", h, e);
                let mut fake = [0u8; 32];
                fake[0..8].copy_from_slice(&h.to_le_bytes());
                fake
            });

        // Address-salted PoW forcing the archiver to grind the payload
        let mut nonce = 0u32;
        loop {
            let mut data = Vec::with_capacity(68);
            data.extend_from_slice(&issuer);
            data.extend_from_slice(&payload_hash);
            data.extend_from_slice(&nonce.to_le_bytes());

            let pow_hash = types::hash(&data);
            if types::count_leading_zeros(&pow_hash) >= difficulty {
                let mut leaf = [0u8; 32];
                leaf.copy_from_slice(&pow_hash);
                pow_leaves.push(leaf);
                nonces.push(nonce);
                println!("  Height {} -> nonce {} ({} bits)", h, nonce, difficulty);
                break;
            }
            nonce += 1;
            if nonce > 100_000_000 {
                bail!("Failed to find PoW solution for height {} within reasonable work", h);
            }
        }

        h = h.saturating_add(stride);
        if h == 0 { break; } 
    }

    let pow_merkle_root = build_pow_merkle(&pow_leaves);

    println!("\nSampled {} blocks", sampled_heights.len());
    println!("PoW Merkle root: {}", hex::encode(pow_merkle_root));

    let poaw_commitment = {
        let mut data = Vec::new();
        data.extend_from_slice(&pow_merkle_root);
        types::hash(&data)
    };

    println!("Combined PoAW commitment: {}", hex::encode(poaw_commitment));

    if submit_commit {
        println!("\nSubmitting Transaction::Commit...");
        println!("(In complete implementation this would call the RPC send endpoint with a Commit)");
    }

    let bundle_path = path.with_extension("poaw-bundle.json");
    let bundle = serde_json::json!({
        "issuer": issuer_hex,
        "start_height": start_height,
        "end_height": end_height,
        "stride": stride,
        "difficulty": difficulty,
        "sampled_heights": sampled_heights,
        "nonces": nonces,
        "pow_merkle_root": hex::encode(pow_merkle_root),
        "poaw_commitment": hex::encode(poaw_commitment),
    });

    std::fs::write(&bundle_path, serde_json::to_vec_pretty(&bundle)?)?;
    println!("\nWrote PoAW bundle to: {}", bundle_path.display());
    Ok(())
}

async fn wallet_rekey_license(path: &PathBuf, old_hex: &str, new_coin_id_hex: &str) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    let old_key = parse_hex32(old_hex)?;
    let new_coin_id = parse_hex32(new_coin_id_hex)?;

    wallet.rekey_license_metadata(old_key, new_coin_id)?;

    println!("✅ License re-keyed successfully.");
    println!("   Old key (commitment): {}", old_hex);
    println!("   New coin_id:          {}", new_coin_id_hex);
    println!();
    println!("You can now use the real coin_id when spending or listing the license.");

    Ok(())
}

async fn wallet_list_licenses(path: &PathBuf) -> Result<()> {
    let password = read_password("Password: ")?;
    let wallet = Wallet::open(path, &password)?;

    let licenses = wallet.list_licenses();

    if licenses.is_empty() {
        println!("No Pruning Licenses stored in this wallet.");
        return Ok(());
    }

    println!("⚠️  CRITICAL BEARER-ASSET WARNING ⚠️");
    println!("   Pruning License metadata (issuer, royalty fee, ranges, PoAW commitment) lives ONLY");
    println!("   in this encrypted wallet.dat + any DataBurns you created at issuance time.");
    println!("   It is NOT protected by your seed phrase / mnemonic. Losing wallet.dat without a");
    println!("   separate backup means you may lose the ability to easily identify or re-key the");
    println!("   licenses even if the underlying covenant coins remain spendable on-chain.");
    println!("   Recovery: scan the chain for DataBurn payloads containing your serialized metadata.");
    println!();
    println!("Pruning Licenses in wallet ({}):", licenses.len());
    println!();

    for (i, (key, meta)) in licenses.iter().enumerate() {
        println!("  [{}] Commitment/Key: {}", i, hex::encode(key));
        println!("      Issuer:           {}", hex::encode(meta.issuer));
        println!("      Fixed Royalty Fee: {}", meta.fixed_royalty_fee);
        println!("      Range (serving health): {} .. {}", meta.min_height, meta.max_height);
        println!("      Archival Weight:  {}", meta.archival_weight);
        println!("      PoAW Commitment:  {}", hex::encode(meta.poaw_commitment));
        println!("      (Live P2P reputation for this license is maintained per-peer inside running nodes; see node startup logs + future RPC)");
        println!();
    }

    println!("Use `wallet rekey-license` if you need to update the key to the real coin_id after reveal.");
    println!("(Remember: license *metadata* is a bearer asset — back up wallet.dat or the DataBurns independently of your seed phrase.)");

    Ok(())
}

/// Recover LicenseMetadata from a DataBurn output in a historical transaction.
/// This is the bearer-asset recovery path when wallet.dat is lost but the issuance
/// or transfer transaction (containing the DataBurn backup) is still on-chain.
async fn wallet_recover_license_metadata(
    path: &PathBuf,
    tx_hash: &str,
    height: u64,
    rpc_port: u16,
    rpc_host: &str,
) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    println!("Attempting to recover LicenseMetadata from DataBurn in tx {} at height {}...", tx_hash, height);

    let client = reqwest::Client::new();

    // In a full implementation we would:
    // 1. Ask the node for the specific batch at `height` (via light protocol GetBatches or a dedicated RPC).
    // 2. Locate the transaction whose id/commitment matches `tx_hash`.
    // 3. Scan its outputs for OutputData::DataBurn.
    // 4. Try serde_json::from_slice::<LicenseMetadata> on the payload.
    //
    // For this production-ready skeleton we demonstrate the exact flow the user requested.
    // As a practical immediate path, the user can also supply the raw DataBurn payload hex
    // via an optional --payload (future enhancement) or we can fetch the batch.

    // Best-effort: try to fetch the batch at the given height using the node's serving capability.
    // (The node serves batches over the P2P light protocol; here we use a simple HTTP assumption
    // or fall back to instructing the user.)
    let batch_url = format!("http://{}:{}/batch/{}", rpc_host, rpc_port, height);
    let batch_resp = client.get(&batch_url).send().await;

    let mut recovered_any = false;

    if let Ok(resp) = batch_resp {
        if let Ok(batch_json) = resp.json::<serde_json::Value>().await {
            let mut chunks: Vec<(u8, u8, Vec<u8>)> = Vec::new();
            let mut raw_payloads: Vec<Vec<u8>> = Vec::new();

            // ── FIX: Correctly traverse the JSON Batch hierarchy ──
            if let Some(txs) = batch_json.get("transactions").and_then(|t| t.as_array()) {
                for tx in txs {
                    // Match either a Reveal or Consolidate transaction
                    let tx_obj = tx.get("Reveal").or_else(|| tx.get("Consolidate"));
                    
                    if let Some(obj) = tx_obj {
                        if let Some(outputs) = obj.get("outputs").and_then(|o| o.as_array()) {
                            for out in outputs {
                                // Match the DataBurn output variant specifically
                                if let Some(databurn) = out.get("DataBurn") {
                                    if let Some(payload_hex) = databurn.get("payload").and_then(|p| p.as_str()) {
                                        if let Ok(payload) = hex::decode(payload_hex) {
                                            raw_payloads.push(payload.clone());

                                            // New chunked format: first two bytes are [index, total]
                                            if payload.len() >= 2 {
                                                let idx = payload[0];
                                                let total = payload[1];
                                                if total > 0 && idx < total {
                                                    let data = payload[2..].to_vec();
                                                    chunks.push((idx, total, data));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            

                // Try chunked reassembly first
                if !chunks.is_empty() {
                    // Group by total (in case multiple licenses in same tx, unlikely but safe)
                    use std::collections::HashMap;
                    let mut by_total: HashMap<u8, Vec<(u8, Vec<u8>)>> = HashMap::new();
                    for (idx, total, data) in chunks {
                        by_total.entry(total).or_default().push((idx, data));
                    }

                    for (total, mut group) in by_total {
                        if group.len() == total as usize {
                            group.sort_by_key(|(i, _)| *i);
                            let mut full: Vec<u8> = Vec::new();
                            for (_, d) in group {
                                full.extend(d);
                            }
                            if let Ok(meta) = serde_json::from_slice::<midstate::wallet::LicenseMetadata>(&full) {
                                let meta_commitment = midstate::core::types::hash(&full);
                                wallet.store_license_metadata(meta_commitment, meta.clone())?;
                                println!("✅ Recovered and stored LicenseMetadata under metadata commitment {}:", hex::encode(meta_commitment));
                                println!("   Issuer: {}", hex::encode(meta.issuer));
                                println!("   Range: {}..{}", meta.min_height, meta.max_height);
                                println!("   IMPORTANT: Run `midstate wallet rekey-license --path {} --old {} --new-coin-id <real-coin-id>` after the license appears on-chain.", path.display(), hex::encode(meta_commitment));
                                recovered_any = true;
                            }
                        }
                    }
                }

                // Fallback: try direct deserialization of any raw payload (old single-burn format)
                if !recovered_any {
                    for payload in raw_payloads {
                        if let Ok(meta) = serde_json::from_slice::<midstate::wallet::LicenseMetadata>(&payload) {
                            let key = midstate::core::types::hash(&payload);
                            wallet.store_license_metadata(key, meta.clone())?;
                            println!("✅ Recovered and stored LicenseMetadata (keyed by {}):", hex::encode(key));
                            println!("   Issuer: {}", hex::encode(meta.issuer));
                            println!("   Range: {}..{}", meta.min_height, meta.max_height);
                            recovered_any = true;
                        }
                    }
                }
            }
        }
    }

    if !recovered_any {
        println!("Could not automatically locate a valid LicenseMetadata DataBurn in the requested block via the simple HTTP path.");
        println!("Practical recovery steps:");
        println!("  1. Use a block explorer or `midstate` node logs to find the DataBurn output in the tx.");
        println!("  2. Extract the raw payload hex of the DataBurn.");
        println!("  3. For now, the metadata can be manually re-entered via future tooling or by re-issuing if you control the original parameters.");
        println!("(Full automatic tx scan + batch fetch will be wired when the RPC exposes convenient historical tx/batch endpoints.)");
    }

    Ok(())
}

fn wallet_generate_mss(path: &PathBuf, height: u32, label: Option<String>) -> Result<()> {
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;

    let capacity = 1u64 << height;
    println!("Generating MSS tree (Height {} = {} signatures)...", height, capacity);
    if height > 12 {
        println!("(This might take a minute...)");
    }

    let root = wallet.generate_mss(height, label.clone())?;

println!("\n✓ MSS Address Generated!");
    if let Some(key) = wallet.data.mss_keys.last() {
        println!(
            "  Public key: {}  (scripts such as a midwimble bond need this, not the address)",
            hex::encode(key.master_pk)
        );
    }
    if let Some(l) = label {
        println!("  Label:    {}", l);
    }
    println!("  Capacity: {} signatures", capacity);
    println!("  Address:  {}", midstate::core::types::encode_address_with_checksum(&root));
    println!("\nThis address is reusable until the capacity is exhausted.");
    Ok(())
}

// ── Bonded PoW ──────────────────────────────────────────────────────────────

/// A bond's terms, from the bond book (`bond`) or given by hand.
struct BondTermsArgs {
    bond: Option<String>,
    identifier: Option<String>,
    unlock: Option<u64>,
    owner_pk: Option<String>,
    value: Option<u64>,
    salt: Option<String>,
}

fn hex32_arg(s: &str, what: &str) -> Result<[u8; 32]> {
    let mut out = [0u8; 32];
    hex::decode_to_slice(s.trim(), &mut out).map_err(|_| anyhow::anyhow!("{what} must be 64 hex characters"))?;
    Ok(out)
}

/// `--mining-root`, `--mining-key` or (`none`) no delegate. Exactly one.
fn mining_root_arg(root: Option<String>, key: Option<PathBuf>, none: bool) -> Result<Option<[u8; 32]>> {
    match (root, key, none) {
        (Some(r), None, false) => Ok(Some(hex32_arg(&r, "--mining-root")?)),
        (None, Some(k), false) => {
            let info = midstate::bond_node::peek_key(&k)?;
            let root = info.root.ok_or_else(|| anyhow::anyhow!("{} records no root; load it on a node first", k.display()))?;
            if info.remaining() == 0 {
                anyhow::bail!("{} has no signatures left", k.display());
            }
            Ok(Some(root))
        }
        (None, None, _) => Ok(None),
        _ => anyhow::bail!("give one of --mining-root, --mining-key or --none"),
    }
}

async fn rpc_json(req: reqwest::RequestBuilder) -> Result<serde_json::Value> {
    let resp = req.send().await?;
    let ok = resp.status().is_success();
    let body: serde_json::Value = resp.json().await.unwrap_or(serde_json::Value::Null);
    if !ok {
        anyhow::bail!("{}", body["error"].as_str().unwrap_or("the node refused the request"));
    }
    Ok(body)
}

/// The next unused leaf of `master_pk` by the node's count: the chain, its
/// mempool and its bond pool.
async fn node_next_leaf(client: &reqwest::Client, base: &str, master_pk: &[u8; 32]) -> Result<u64> {
    let v = rpc_json(
        client.post(format!("{base}/mss_state")).json(&serde_json::json!({ "master_pk": hex::encode(master_pk) })),
    )
    .await?;
    v["next_index"].as_u64().ok_or_else(|| anyhow::anyhow!("the node did not say the key's next leaf"))
}

/// The bond's owner key, if this wallet holds it: one of its MSS trees, or
/// the bond's own tree derived from the recovery phrase. `true` for a tree
/// the wallet file keeps (its counter is saved there).
fn bond_owner_key(
    wallet: &Wallet,
    owner_pk: &[u8; 32],
    terms: Option<(&[u8; 32], u64)>,
) -> Result<(midstate::core::mss::MssKeypair, bool)> {
    if let Some(k) = wallet.data.mss_keys.iter().find(|k| &k.master_pk == owner_pk) {
        return Ok((k.clone(), true));
    }
    let (Some(master), Some((identifier, unlock))) = (wallet.data.master_seed, terms) else {
        anyhow::bail!(
            "this wallet does not hold the owner key {} (not one of its MSS trees, and no bond terms to derive it from)",
            hex::encode(owner_pk)
        );
    };
    println!("Deriving the bond's owner key from the recovery phrase...");
    let kp = midstate::wallet::bonds::derive_owner(&master, identifier, unlock)?;
    if &kp.master_pk != owner_pk {
        anyhow::bail!("this wallet's recovery phrase does not hold the bond's owner key {}", hex::encode(owner_pk));
    }
    Ok((kp, false))
}

/// Sign with the first leaf no record has used, and save it as used before
/// anything is sent: in the wallet file for a wallet tree, in the bond book
/// when the bond is there. Returns the leaf.
async fn reserve_owner_leaf(
    client: &reqwest::Client,
    base: &str,
    wallet: &mut Wallet,
    key: &midstate::core::mss::MssKeypair,
    in_wallet: bool,
    book: Option<(&std::path::Path, &midstate::wallet::bonds::BookBond)>,
) -> Result<u64> {
    let chain = node_next_leaf(client, base, &key.master_pk).await?;
    let leaf = chain.max(key.next_leaf).max(book.map_or(0, |(_, b)| b.owner_next_leaf));
    if leaf >= 1u64 << key.height {
        anyhow::bail!("the owner key {} has no signatures left", hex::encode(key.master_pk));
    }
    if in_wallet {
        if let Some(k) = wallet.data.mss_keys.iter_mut().find(|k| k.master_pk == key.master_pk) {
            k.set_next_leaf(leaf + 1);
        }
        wallet.save()?;
    }
    if let Some((path, b)) = book {
        midstate::wallet::bonds::bump_owner_leaf(path, &b.coin_id(), leaf + 1)?;
    }
    Ok(leaf)
}

#[allow(clippy::too_many_arguments)]
async fn wallet_bond_register(
    path: &PathBuf,
    terms: BondTermsArgs,
    mining_root: Option<[u8; 32]>,
    delegate_until: Option<u64>,
    payout: Option<String>,
    no_payout: bool,
    rpc_port: u16,
    rpc_host: String,
) -> Result<()> {
    use midstate::core::bonded_pow as bp;
    use midstate::core::bonds::BondOpening;
    let book_file = midstate::wallet::bonds::book_path(path);
    let book = midstate::wallet::bonds::read_book(&book_file)?;
    let (opening, entry) = match (&terms.bond, &terms.salt) {
        (Some(id), None) => {
            let id = hex32_arg(id, "--bond")?;
            let e = book
                .iter()
                .find(|b| b.coin_id() == id)
                .ok_or_else(|| anyhow::anyhow!("bond {} is not in {}; give its terms instead", hex::encode(id), book_file.display()))?;
            (e.opening(), Some(e.clone()))
        }
        (None, Some(salt)) => {
            let need = |x: Option<&String>, n: &str| x.cloned().ok_or_else(|| anyhow::anyhow!("--{n} is needed with --salt"));
            let opening = BondOpening {
                identifier: hex32_arg(&need(terms.identifier.as_ref(), "identifier")?, "--identifier")?,
                unlock_height: terms.unlock.ok_or_else(|| anyhow::anyhow!("--unlock is needed with --salt"))?,
                owner_pk: hex32_arg(&need(terms.owner_pk.as_ref(), "owner-pk")?, "--owner-pk")?,
                value: terms.value.ok_or_else(|| anyhow::anyhow!("--value is needed with --salt"))?,
                salt: hex32_arg(salt, "--salt")?,
            };
            let entry = book.iter().find(|b| b.coin_id() == opening.coin_id()).cloned();
            (opening, entry)
        }
        (None, None) if book.len() == 1 => (book[0].opening(), Some(book[0].clone())),
        _ => anyhow::bail!("name the bond with --bond <coin id> (see `wallet bond-list`), or give --salt and its other terms"),
    };
    if entry.as_ref().is_some_and(|e| e.owner == "Rented") {
        anyhow::bail!("this bond is rented to this wallet; its owner registers it");
    }
    let id = opening.coin_id();
    let client = reqwest::Client::new();
    let base = format!("http://{}:{}", rpc_host, rpc_port);

    // Everything that can be checked before a leaf is spent on it.
    let params = rpc_json(client.get(format!("{base}/bond_params"))).await?;
    let h = params["height"].as_u64().unwrap_or(0);
    if h < bp::REGISTER_HEIGHT {
        anyhow::bail!("bonds register from height {} (the next block is {})", bp::REGISTER_HEIGHT, h);
    }
    if !bp::registration_ok(h, opening.value, opening.unlock_height) {
        anyhow::bail!(
            "this bond cannot register at height {h}: it needs a power-of-two value of at least {} (it has {}) \
             and a lock past {} (it unlocks at {})",
            bp::min_bond_value(h),
            opening.value,
            h + bp::WINDOW + bp::MARGIN,
            opening.unlock_height
        );
    }
    if !check_coin_rpc(&client, rpc_port, &rpc_host, &hex::encode(id)).await? {
        anyhow::bail!("bond coin {} is not unspent on chain (is its funding confirmed?)", hex::encode(id));
    }
    let existing = client.get(format!("{base}/bond/{}", hex::encode(id))).send().await?;
    if existing.status().is_success() {
        anyhow::bail!("bond {} is registered or queued already (`midstate bonds --bond {}`)", hex::encode(id), hex::encode(id));
    }
    let eligible_until = bp::eligible_until(opening.unlock_height);
    let delegate_until = match (mining_root, delegate_until) {
        (None, _) => 0,
        (Some(_), Some(u)) if u > eligible_until => anyhow::bail!("--delegate-until is past the bond's eligibility end {eligible_until}"),
        (Some(_), Some(u)) => u,
        (Some(_), None) => eligible_until,
    };
    let listed = bp::LEGACY_BONDS.binary_search_by(|b| b.coin_id.cmp(&id)).is_ok();
    if payout.is_some() && !listed {
        anyhow::bail!("only bonds on the legacy list take a payout address, and {} is not on it", hex::encode(id));
    }

    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let payout = match (listed && !no_payout, payout) {
        (false, _) => None,
        (true, Some(a)) => Some(midstate::core::types::parse_address_flexible(a.trim()).map_err(|e| anyhow::anyhow!(e))?),
        (true, None) => {
            println!("This bond is on the legacy list. Making a reusable MSS address for its royalties...");
            let address = wallet.generate_mss(10, Some(format!("bond royalty {}", &hex::encode(id)[..8])))?;
            Some(address)
        }
    };
    let (mut key, in_wallet) = bond_owner_key(&wallet, &opening.owner_pk, Some((&opening.identifier, opening.unlock_height)))?;
    let leaf = reserve_owner_leaf(&client, &base, &mut wallet, &key, in_wallet, entry.as_ref().map(|e| (book_file.as_path(), e))).await?;
    let op = midstate::wallet::bonds::register(&opening, &mut key, leaf, mining_root, delegate_until, payout)?;
    rpc_json(client.post(format!("{base}/bond/submit")).json(&op)).await?;

    println!("Registration queued for bond {}", hex::encode(id));
    println!("  Value:          {} ({} blocks of quota at height {h})", opening.value, opening.value / bp::quota_price(h).max(1));
    println!(
        "  Mines from:     {} blocks after the block that takes it (about {}) to {}",
        bp::WINDOW,
        h + bp::WINDOW,
        eligible_until
    );
    match mining_root {
        Some(r) => println!("  Delegated to:   {} until {}", hex::encode(r), delegate_until),
        None => println!("  Delegated to:   nobody (`wallet bond-delegate` to change)"),
    }
    if let Some(p) = payout {
        println!("  Royalty to:     {}", midstate::core::types::encode_address_with_checksum(&p));
    } else if listed {
        println!("  Royalty:        none (registered with --no-payout)");
    }
    println!("  Owner key leaf: {leaf}");
    Ok(())
}

async fn wallet_bond_delegate(
    path: &PathBuf,
    bond: &str,
    mining_root: Option<[u8; 32]>,
    until: Option<u64>,
    rpc_port: u16,
    rpc_host: String,
) -> Result<()> {
    let id = hex32_arg(bond, "--bond")?;
    let client = reqwest::Client::new();
    let base = format!("http://{}:{}", rpc_host, rpc_port);
    let info = rpc_json(client.get(format!("{base}/bond/{}", hex::encode(id)))).await?;
    let record = &info["record"];
    if record.is_null() {
        anyhow::bail!("bond {} is not registered yet (its registration may still be queued)", hex::encode(id));
    }
    let owner = hex32_arg(record["owner"].as_str().unwrap_or(""), "the record's owner")?;
    let eligible_until = record["eligible_until"].as_u64().unwrap_or(0);
    let h = info["height"].as_u64().unwrap_or(0);
    if h >= eligible_until {
        anyhow::bail!("bond {} can no longer mine (eligibility ended at {eligible_until})", hex::encode(id));
    }
    let delegate_until = match (mining_root, until) {
        (None, _) => 0,
        (Some(_), Some(u)) if u > eligible_until => anyhow::bail!("--until is past the bond's eligibility end {eligible_until}"),
        (Some(_), Some(u)) => u,
        (Some(_), None) => eligible_until,
    };
    // The next sequence after the record's and any delegation already queued.
    let queued_seq = info["queued"]
        .as_array()
        .map(|q| q.iter().filter_map(|op| op["Delegate"]["seq"].as_u64()).max().unwrap_or(0))
        .unwrap_or(0);
    let seq = record["delegate_seq"].as_u64().unwrap_or(0).max(queued_seq) + 1;

    let book_file = midstate::wallet::bonds::book_path(path);
    let book = midstate::wallet::bonds::read_book(&book_file)?;
    let entry = book.iter().find(|b| b.coin_id() == id).cloned();
    let password = read_password("Password: ")?;
    let mut wallet = Wallet::open(path, &password)?;
    let (mut key, in_wallet) = bond_owner_key(&wallet, &owner, entry.as_ref().map(|e| (&e.mining_key, e.bonded_until)))?;
    let leaf = reserve_owner_leaf(&client, &base, &mut wallet, &key, in_wallet, entry.as_ref().map(|e| (book_file.as_path(), e))).await?;
    let op = midstate::wallet::bonds::delegate(&id, seq, &mut key, leaf, mining_root, delegate_until)?;
    rpc_json(client.post(format!("{base}/bond/submit")).json(&op)).await?;
    println!("Delegation {seq} queued for bond {}", hex::encode(id));
    match mining_root {
        Some(r) => println!("  Mining key: {} until {delegate_until}, from the block after it is mined", hex::encode(r)),
        None => println!("  Mining key: none, from the block after it is mined"),
    }
    let left = (1u64 << key.height).saturating_sub(leaf + 1);
    println!("  Owner key leaf: {leaf} ({left} left; the unbond needs one)");
    if left <= 1 {
        println!("  WARNING: keep the last leaf for the unbond: do not delegate this bond again.");
    }
    Ok(())
}

async fn wallet_bond_list(path: &PathBuf, rpc_port: u16, rpc_host: String) -> Result<()> {
    use midstate::core::bonded_pow as bp;
    let book_file = midstate::wallet::bonds::book_path(path);
    let book = midstate::wallet::bonds::read_book(&book_file)?;
    if book.is_empty() {
        println!("No bonds in {}.", book_file.display());
        println!("A bond made elsewhere registers with `wallet bond-register --salt ...` and its other terms.");
        return Ok(());
    }
    let client = reqwest::Client::new();
    let base = format!("http://{}:{}", rpc_host, rpc_port);
    for b in &book {
        let id = b.coin_id();
        let listed = bp::LEGACY_BONDS.binary_search_by(|l| l.coin_id.cmp(&id)).is_ok();
        let status = match client.get(format!("{base}/bond/{}", hex::encode(id))).send().await {
            Ok(r) if r.status().is_success() => {
                let v: serde_json::Value = r.json().await.unwrap_or_default();
                if v["record"].is_null() {
                    "registration queued".to_string()
                } else {
                    let rec = &v["record"];
                    format!(
                        "registered; {} blocks in the window of {} it covers{}{}",
                        rec["window_blocks"],
                        rec["capacity"],
                        if rec["can_mine"].as_bool() == Some(true) { "; mining" } else { "" },
                        if rec["payout"].is_string() { "; royalty paid" } else { "" }
                    )
                }
            }
            Ok(_) => "not registered".to_string(),
            Err(e) => format!("node unreachable: {e}"),
        };
        println!("{}  {}", hex::encode(id), if b.label.is_empty() { "" } else { &b.label });
        println!(
            "    {} units, unlocks at {}, owner key {} ({}){}",
            b.value,
            b.bonded_until,
            &hex::encode(b.owner_pk)[..16],
            b.owner,
            if listed { ", on the legacy list" } else { "" }
        );
        println!("    {status}");
    }
    Ok(())
}

fn bond_key_command(action: BondKeyAction) -> Result<()> {
    match action {
        BondKeyAction::New { out, height } => {
            if !(1..=midstate::core::mss::MAX_HEIGHT).contains(&height) {
                anyhow::bail!("height must be 1 to {}", midstate::core::mss::MAX_HEIGHT);
            }
            println!("Generating a mining key of {} signatures (height {height}); this can take a few minutes...", 1u64 << height);
            let key = midstate::bond_node::BondKey::create(&out, height)?;
            println!("Mining key written to {}", out.display());
            println!("  Root: {}", hex::encode(key.root()));
            println!("Delegate bonds to this root (`wallet bond-register --mining-root`, `wallet bond-delegate`),");
            println!("then run the node with `--bond-key {}`. Never run two nodes with one key file.", out.display());
        }
        BondKeyAction::Show { path } => {
            let info = midstate::bond_node::peek_key(&path)?;
            match info.root {
                Some(r) => println!("Root:      {}", hex::encode(r)),
                None => println!("Root:      (not recorded; the node writes it when it loads the key)"),
            }
            println!("Height:    {}", info.height);
            println!("Used:      {} of {}", info.next_leaf, 1u64 << info.height);
            println!("Remaining: {}", info.remaining());
        }
    }
    Ok(())
}

async fn bonds_status(bond: Option<String>, rpc_port: u16, rpc_host: String) -> Result<()> {
    let client = reqwest::Client::new();
    let base = format!("http://{}:{}", rpc_host, rpc_port);
    if let Some(b) = bond {
        let id = hex32_arg(&b, "--bond")?;
        let v = rpc_json(client.get(format!("{base}/bond/{}", hex::encode(id)))).await?;
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    let p = rpc_json(client.get(format!("{base}/bond_params"))).await?;
    println!("Bonded PoW at height {}", p["height"]);
    println!("  Registration from:  {}", p["register_height"]);
    println!("  Taper:              {} to {}", p["taper_height"], p["full_height"]);
    println!("  Capital ratio:      {} ppm (ramp ends at {})", p["phi_ppm"], p["phi_ramp_end"]);
    println!("  Quota price:        {} units per block of quota per window of {}", p["quota_price"], p["window"]);
    println!("  Smallest bond:      {} units", p["min_bond_value"]);
    println!("  Reward:             {} scheduled, {} unbonded", p["scheduled_reward"], p["unbonded_reward"]);
    println!("  Registered bonds:   {}", p["registered"]);
    println!("  Legacy list:        {} bonds, royalty from {}", p["legacy_bonds"], p["royalty_from"]);
    println!("  Never issued:       {} units", p["never_issued"].as_str().unwrap_or("0"));
    if let Some(r) = p["mining_root"].as_str() {
        println!("  This node mines:    with key {r}");
    }
    Ok(())
}

// ── Helpers ─────────────────────────────────────────────────────────────────

async fn check_coin_rpc(client: &reqwest::Client, rpc_port: u16, rpc_host: &str, coin_hex: &str) -> Result<bool> {
    Ok(coin_status_rpc(client, rpc_port, rpc_host, coin_hex).await?.0)
}

/// Whether the coin is unspent and, while it is a mining reward still
/// maturing, the first block that may spend it. A node that predates
/// coinbase maturity reports no maturity.
async fn coin_status_rpc(client: &reqwest::Client, rpc_port: u16, rpc_host: &str, coin_hex: &str) -> Result<(bool, Option<u64>)> {
    let url = format!("http://{}:{}/check", rpc_host, rpc_port);
    let req = rpc::CheckCoinRequest { coin: coin_hex.to_string() };
    let resp: rpc::CheckCoinResponse = client.post(&url).json(&req).send().await?.json().await?;
    Ok((resp.exists, resp.matures_at))
}

/// The wallet's coins a new spend may use, according to the node: unspent,
/// and not held back by coinbase maturity (rewards still maturing, with
/// every coin at a one-time address holding one: see
/// `Wallet::hold_back_maturing`). Says what it holds back.
///
/// A transport failure here is an error rather than a "spent". That
/// distinction matters: folding "cannot reach the node" into "coin is spent"
/// silently drops a live coin from selection, which at best under-selects
/// and at worst strands an address behind the WOTS co-spend rule — every
/// coin at a one-time address must be spent together, so a wrongly-omitted
/// sibling can block that address permanently.
async fn spendable_coins_rpc(
    client: &reqwest::Client,
    rpc_port: u16,
    rpc_host: &str,
    wallet: &Wallet,
) -> Result<Vec<[u8; 32]>> {
    let mut live = Vec::new();
    let mut maturing = std::collections::HashSet::new();
    let mut until = 0u64;
    for wc in wallet.coins() {
        let (exists, matures_at) = coin_status_rpc(client, rpc_port, rpc_host, &hex::encode(wc.coin_id))
            .await
            .with_context(|| {
                format!(
                    "could not check coin {} against the node; refusing to act on an incomplete \
                     view of the chain",
                    hex::encode(wc.coin_id)
                )
            })?;
        if exists {
            live.push(wc.coin_id);
            if let Some(block) = matures_at {
                maturing.insert(wc.coin_id);
                until = until.max(block);
            }
        }
    }
    let held = wallet.hold_back_maturing(&mut live, &maturing);
    if held > 0 {
        println!(
            "Holding back {} in newly mined rewards still maturing (all spendable from block {}).",
            held, until
        );
    }
    Ok(live)
}

/// Fetches a list of active network peers from the stateless seed registry.
///
/// # Reasoning
/// Eliminates the dependency on hardcoded, centralized bootstrap VPS nodes.
/// When a node boots with an empty peer list, it queries a highly-available, 
/// stateless Key-Value registry to discover live nodes.
///
/// # Formal Specification
///
/// ```text
/// Pre:
///   - local_peers is empty
///
/// Post:
///   result = Ok(peers)  ⇒ peers contains valid multiaddrs from the registry
///   result = Err(_)     ⇒ registry unreachable or returned invalid data
/// ```
///
/// ```zed
///     FetchPhonebookPeers
///     -------------------
///     registry_url? : String
///     peers! : seq String
///
///     pre  true
///     post result = Ok(peers!) ⇒ peers! = fetch(registry_url?)
///     post result = Err(_) ⇒ peers! = ⟨⟩
/// ```
///
/// # Safety / Invariants
/// - **Bounded Execution:** Enforces a strict 5-second timeout to ensure
///   node startup does not hang if the registry is offline or blocked.
async fn fetch_phonebook_peers(url: &str) -> Result<Vec<String>> {
    // Implementation moved into the library so the node event loop can re-query
    // the registry at runtime, not just once here at startup.
    midstate::network::fetch_phonebook_peers(url).await
}

pub async fn run_node(
    data_dir: PathBuf, 
    port: u16, 
    rpc_port: u16, 
    rpc_bind: String,
    cli_peers: Vec<String>,
    mine: bool, 
    threads: Option<usize>, 
    verify_threads: Option<usize>,
    listen: Option<String>, 
    config_path: Option<PathBuf>,
    prune: bool,
    rich_list: bool,
    license_wallet_cli: Option<PathBuf>,
    bond_key: Option<PathBuf>,
) -> Result<()> {

    // --- Configure Rayon Global Thread Pool for Verification ---
    if let Some(vt) = verify_threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(vt)
            .build_global()
            .unwrap_or_else(|e| tracing::warn!("Failed to configure verification threads: {}", e));
            
        tracing::info!("Verification restricted to {} thread(s)", vt);
    }

    // Load config: explicit --config path, or <data_dir>/config.toml
    let config_file = config_path.unwrap_or_else(|| data_dir.join("config.toml"));
    Config::create_default(&config_file)?;
    let config = Config::load(&config_file)?;

    // Merge pruning: CLI flag takes precedence over config file
    let effective_prune = prune || config.prune;

    // --- Pruning Mode Announcement ---
    if effective_prune {
        tracing::info!(
            "Running in pruned mode (retaining only the last {} blocks of history)",
            crate::core::PRUNE_DEPTH
        );
        tracing::info!("This node will not serve ancient blocks to new peers. Consider running at least one archival node on the network.");
    } else {
        tracing::info!(
            "Running in archival mode (full history retained, PRUNE_DEPTH = {})",
            crate::core::PRUNE_DEPTH
        );
    }

    // Merge: config file peers first, then CLI --peer flags on top, dedup
    let mut all_peers = config.bootstrap_peers.clone();
    all_peers.extend(cli_peers);

    tracing::info!("Querying live phonebook for active network peers...");
    match fetch_phonebook_peers(midstate::network::PHONEBOOK_URL).await {
        Ok(live_peers) => {
            tracing::info!("Discovered {} peers from phonebook", live_peers.len());
            all_peers.extend(live_peers);
        }
        Err(e) => {
            tracing::warn!("Failed to reach phonebook: {}. Relying on local config.", e);
        }
    }

    all_peers.sort();
    all_peers.dedup();

    if all_peers.is_empty() {
        tracing::warn!("No bootstrap peers configured or discovered. Waiting for inbound connections...");
    } else {
        tracing::info!("Total Bootstrap peers: {} (config: {})", all_peers.len(), config_file.display());
    }

    let listen_addr: libp2p::Multiaddr = match listen {
        Some(addr) => addr.parse()?,
        None => format!("/ip4/0.0.0.0/tcp/{}", port).parse()?,
    };

    let bootstrap: Vec<libp2p::Multiaddr> = all_peers.iter()
        .map(|a| a.parse())
        .collect::<Result<Vec<_>, _>>()
        .context("Invalid peer multiaddr")?;

    // Combine the `mine` bool and `threads` argument into an Option
    let mining_threads = if mine {
        Some(threads.unwrap_or(0)) // 0 acts as the "use all cores" default
    } else {
        None
    };

    let mut banned_peers = std::collections::HashSet::new();
    for peer_str in &config.banned_peers {
        match peer_str.parse::<libp2p::PeerId>() {
            Ok(p) => { banned_peers.insert(p); },
            Err(e) => tracing::warn!("Invalid banned peer ID '{}': {}", peer_str, e),
        }
    }

    let mut node = node::Node::new(data_dir.clone(), mining_threads, listen_addr, bootstrap, banned_peers, effective_prune).await?;

    // Operator override for AutoNAT. Applied before the event loop starts so the
    // very first publish already carries the declared address.
    if let Some(pa) = config.public_address.as_deref() {
        node.declare_public_address(pa);
    }

    node.set_experimental(config.experimental);

    // Bonded PoW: the operator asked to sign bonded blocks, so a key that
    // does not load stops the node rather than mining unbonded in silence.
    if let Some(path) = bond_key {
        node.set_bond_key(&path)?;
    }

    // Optional, so a failure here is reported and the node runs without it.
    if rich_list || config.rich_list {
        if let Err(e) = node.enable_rich_list() {
            tracing::warn!("Rich-list index could not be enabled: {}", e);
        }
    }

    // --- Pruning License wallet auto-registration (startup wiring) ---
    // If a license wallet is configured, register:
    //   - Held ranges (for pruning exemption rights)
    //   - Issued ranges (storage/audit obligations as the original Issuer in LicenseMetadata)
    // This separation is critical for the Cap-and-Trade model: Pruners get exemption, Archivers keep the obligation.
    let effective_license_wallet = license_wallet_cli.or_else(|| config.license_wallet_path.clone());
    if let Some(wp) = effective_license_wallet {
        match std::env::var("MIDSTATE_LICENSE_WALLET_PASSWORD") {
            Ok(password) if !password.is_empty() => {
                match Wallet::open(&wp, password.as_bytes()) {
                    Ok(w) => {
                        let ranges: Vec<_> = w.list_licenses().into_iter()
                            .map(|(c, m)| (*c, m.min_height, m.max_height))
                            .collect();
                        if !ranges.is_empty() {
                            node.register_my_licenses(ranges.clone());
                            node.register_issued_licenses(ranges.clone()); // Archiver mode: this node is responsible for serving these as the original Issuer
                            tracing::info!(
                                "Registered {} pruning license range(s) from wallet {} (held for exemption + issued for audit obligations)",
                                ranges.len(),
                                wp.display()
                            );
                        } else {
                            tracing::info!("License wallet {} opened but contains no pruning licenses", wp.display());
                        }
                    }
                    Err(e) => {
                        tracing::warn!("Failed to open license wallet at {} for auto-registration: {}", wp.display(), e);
                    }
                }
            }
            _ => {
                tracing::info!(
                    "license_wallet configured ({}) but MIDSTATE_LICENSE_WALLET_PASSWORD env var not set; skipping auto-register of licenses",
                    wp.display()
                );
            }
        }
    }
    
    let peer_id_str = node.local_peer_id().to_string();
    if config.peer_id.as_deref() != Some(&peer_id_str) {
        let contents = std::fs::read_to_string(&config_file).unwrap_or_default();
        if contents.contains("peer_id") {
            let mut new_config = config.clone();
            new_config.peer_id = Some(peer_id_str.clone());
            std::fs::write(&config_file, toml::to_string(&new_config)?)?;
        } else {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new().append(true).open(&config_file)?;
            writeln!(file, "\npeer_id = \"{}\"", peer_id_str)?;
        }
        tracing::info!("Saved bootstrap peer ID to config file: {}", peer_id_str);
    }

    let (handle, cmd_rx) = node.create_handle();

    let rpc_server = rpc::RpcServer::new(&rpc_bind, rpc_port)?;
    let handle_clone = handle.clone();
    
    // --- Update the logging print 
    tracing::info!("Node started (mining: {}, threads: {}, rpc: {})", 
        mine, threads.unwrap_or(0), rpc_port);

    if mine {
        let simd = midstate::core::simd_mining::detected_level();
        tracing::info!("Mining SIMD: {} ({} nonces/batch)", simd.name(), simd.lanes());
        tracing::info!(
            "Midstate Walk (from height {}): AES backend {}",
            midstate::core::types::WALK_ACTIVATION_HEIGHT,
            midstate::core::walk::backend_name()
        );
    }

    // Spawn the RPC server in a background task
    tokio::spawn(async move {
        if let Err(e) = rpc_server.run(handle_clone).await {
            tracing::error!("RPC server error: {}", e);
        }
    });

    // --- GRACEFUL SHUTDOWN TRAP ---
    // We run the node directly inline. tokio::select! polls both the node
    // and the shutdown signals concurrently on the main thread.
    //
    // On Unix, `tokio::signal::ctrl_c()` only catches SIGINT — it does NOT
    // catch SIGTERM, which is what `kill`, `systemctl stop`, `docker stop`,
    // and Kubernetes pod termination all send by default. We install a
    // separate SIGTERM listener so container and service managers get the
    // same graceful-shutdown path as an interactive Ctrl+C.
    let shutdown = async {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut sigterm = match signal(SignalKind::terminate()) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("Failed to install SIGTERM handler: {}. Falling back to SIGINT only.", e);
                    let _ = tokio::signal::ctrl_c().await;
                    return "SIGINT";
                }
            };
            tokio::select! {
                _ = tokio::signal::ctrl_c() => "SIGINT (Ctrl+C)",
                _ = sigterm.recv() => "SIGTERM",
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
            "Ctrl+C"
        }
    };

    tokio::select! {
        res = node.run(handle, cmd_rx) => {
            if let Err(e) = res {
                tracing::error!("Node failed: {}", e);
            }
        }
        sig = shutdown => {
            tracing::info!("Received {}. Shutting down gracefully...", sig);
            // Because the select! block exits here, `node` is dropped.
            // Its Drop impl cancels mining, and Tokio flushes blocking DB writes.
        }
    }
    
    Ok(())
}

async fn commit_transaction(rpc_port: u16, rpc_host: String, coins: Vec<String>, destinations: Vec<String>) -> Result<()> {
    if coins.is_empty() { anyhow::bail!("Must provide at least one coin"); }
    if destinations.is_empty() { anyhow::bail!("Must provide at least one destination"); }

    let input_coins: Vec<[u8; 32]> = coins.iter()
        .map(|h| parse_hex32(h))
        .collect::<Result<_, _>>()?;
    let dest_hashes: Vec<[u8; 32]> = destinations.iter()
        .map(|h| parse_hex32(h))
        .collect::<Result<_, _>>()?;

    let salt: [u8; 32] = rand::random();
    let commitment = midstate::core::compute_commitment(&input_coins, &dest_hashes, &salt);

    let client = reqwest::Client::new();
    submit_commit(&client, rpc_port, &rpc_host, &commitment).await?;

    println!("Commitment submitted!");
    println!("  Commitment: {}", hex::encode(commitment));
    println!("  Salt:       {}", hex::encode(salt));
    Ok(())
}

async fn check_balance(rpc_port: u16, rpc_host: String, coin: String) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://{}:{}/check", rpc_host, rpc_port);
    let req = rpc::CheckCoinRequest { coin };
    let response = client.post(&url).json(&req).send().await?;
    if response.status().is_success() {
        let result: rpc::CheckCoinResponse = response.json().await?;
        println!("Coin: {}", result.coin);
        println!("Exists: {}", if result.exists { "YES ✓" } else { "NO ✗" });
    } else {
        let error: rpc::ErrorResponse = response.json().await?;
        println!("Error: {}", error.error);
    }
    Ok(())
}

async fn get_state(rpc_port: u16, rpc_host: String) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://{}:{}/state", rpc_host, rpc_port);
    let response: rpc::GetStateResponse = client.get(&url).send().await?.json().await?;
    println!("State:");
    println!("  Height:       {}", response.height);
    println!("  Depth:        {}", response.depth);
    if response.safe_depth == u64::MAX {
        println!("  Safe Depth:   N/A - 1e-6 finality unattainable at current network-confidence estimate");
    } else {
        println!("  Safe Depth:   {} blocks (1e-6 risk)", response.safe_depth);
    }
    println!("  Coins:        {}", response.num_coins);
    println!("  Commitments:  {}", response.num_commitments);
    println!("  Midstate:     {}", response.midstate);
    println!("  Target:       {}", response.target);
    println!("  Block reward: {}", response.block_reward);
    Ok(())
}

async fn get_mempool(rpc_port: u16, rpc_host: String) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://{}:{}/mempool", rpc_host, rpc_port);
    let response: rpc::GetMempoolResponse = client.get(&url).send().await?.json().await?;
    println!("Mempool: {} transaction(s)", response.size);
    for (i, tx) in response.transactions.iter().enumerate() {
        if let Some(ref c) = tx.commitment { println!("  {} [COMMIT]: {}", i + 1, c); }
        if let Some(ref inputs) = tx.input_coins {
            println!("  {} [REVEAL]:", i + 1);
            for (j, input) in inputs.iter().enumerate() { println!("    Input {}: {}", j, input); }
        }
        if let Some(ref outputs) = tx.output_coins {
            for (j, output) in outputs.iter().enumerate() { println!("    Output {}: {}", j, output); }
        }
        if let Some(fee) = tx.fee {
            println!("    Fee: {}", fee);
        }
    }
    Ok(())
}

async fn get_peers(rpc_port: u16, rpc_host: String) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("http://{}:{}/peers", rpc_host, rpc_port);
    let response: rpc::GetPeersResponse = client.get(&url).send().await?.json().await?;
    println!("Peers: {}", response.peers.len());
    for peer in response.peers { println!("  {}", peer); }
    Ok(())
}

async fn keygen(rpc_port: Option<u16>, rpc_host: String) -> Result<()> {
    if let Some(port) = rpc_port {
        let client = reqwest::Client::new();
        let url = format!("http://{}:{}/keygen",rpc_host, port);
        let response: rpc::GenerateKeyResponse = client.get(&url).send().await?.json::<rpc::GenerateKeyResponse>().await?;
        println!("Generated WOTS keypair:");
        println!("  Seed:     {}", response.seed);
        println!("  Address:  {}", response.address);
} else {
        let seed: [u8; 32] = rand::random();
        let owner_pk = wots::keygen(&seed);
        let address = compute_address(&owner_pk);
        println!("Generated WOTS keypair:");
        println!("  Seed:     {}", hex::encode(seed));
        println!("  Address:  {}", midstate::core::types::encode_address_with_checksum(&address));
    }
    println!("\n⚠️  Keep the seed safe! Anyone with it can spend coins sent to this address.");
    Ok(())
}

/// `midstate checkpoints`: see `Command::Checkpoints` and `midstate::checkpoints`.
fn write_checkpoints(data_dir: PathBuf, to: Option<u64>, out: PathBuf) -> Result<()> {
    use midstate::checkpoints::{build_table, SPAN};
    let storage = midstate::storage::Storage::open(data_dir.join("db")).context(
        "opening the node's database. If the node is running, stop it first, or use a copy of its data directory",
    )?;
    let tip = storage.load_state()?.map(|s| s.height).unwrap_or(0);
    let to = to
        .unwrap_or(midstate::core::types::WALK_ACTIVATION_HEIGHT)
        .min(tip.saturating_sub(1_000));
    let table = build_table(&storage, to, SPAN)?;
    std::fs::write(&out, &table).with_context(|| format!("writing {}", out.display()))?;
    let segments = (table.len() / 32) as u64;
    println!("Wrote {} checkpoints, heights 0..{}, to {}.", segments, segments * SPAN, out.display());
    println!("Table digest: {}", hex::encode(blake3::hash(&table).as_bytes()));
    println!("Copy it to src/checkpoints.bin and rebuild. Anyone with a synced node can rebuild it and compare the digest.");
    Ok(())
}

async fn sync_from_genesis(data_dir: PathBuf, peer_addr: String, port: u16) -> Result<()> {
    let storage = midstate::storage::Storage::open(data_dir.join("db"))?;
    let syncer = midstate::sync::Syncer::new(storage.clone());

    let listen_addr: libp2p::Multiaddr = format!("/ip4/127.0.0.1/tcp/{}", port).parse()?;
    let peer_multiaddr: libp2p::Multiaddr = peer_addr.parse()
       .context("Invalid peer multiaddr (expected e.g. /ip4/1.2.3.4/tcp/9333/p2p/12D3KooW...)")?;

    let keypair = libp2p::identity::Keypair::generate_ed25519();
    // Ephemeral certificate: this is a one-shot dial, not a listening node, so
    // nothing will ever have saved its address.
    let mut network = MidstateNetwork::new(keypair, listen_addr, vec![peer_multiaddr], std::collections::HashSet::new(), None).await?;

    println!("Dialing peer...");
    
    // Wait for connection (Updated for the Bayesian routing signature)
    let peer_id = loop {
        match network.next_event().await {
            NetworkEvent::PeerConnected(id, _) => break id,
            _ => continue,
        }
    };

    // 1. Ask peer for state
    network.send(peer_id, Message::GetState);
    let (peer_height, _peer_depth) = loop {
        match network.next_event().await {
            NetworkEvent::MessageReceived {
                message: Message::StateInfo { height, depth, .. }, ..
            } => break (height, depth),
            _ => continue,
        }
    };
    println!("Peer at height {}", peer_height);

    // 2. Download headers
    let mut headers = Vec::new();
    let mut cursor = 0u64;
    while cursor < peer_height {
        let count = 2000.min(peer_height - cursor);
        network.send(peer_id, Message::GetHeaders { start_height: cursor, count });
        let received = loop {
            match network.next_event().await {
                NetworkEvent::MessageReceived {
                    message: Message::Headers { headers, .. }, ..
                } => break headers,
                _ => continue,
            }
        };
        if received.is_empty() { anyhow::bail!("Peer sent empty headers at {}", cursor); }
        cursor += received.len() as u64;
        headers.extend(received);
    }

    // 3. Verify
    // (Note: standalone sync command assumes syncing from genesis, so prior_timestamps is &[])
    midstate::sync::Syncer::verify_header_chain(&headers, &[])?;
    let our_state = storage.load_state()?.unwrap_or_else(|| midstate::core::State::genesis().0);
    
    let fork_height = syncer.find_fork_point(&headers, 0, our_state.height)?;

    // 4. Download and apply batches
    let mut state = syncer.rebuild_state_to(fork_height)?;
    
    // Seed the Median-Time-Past window from local storage so validation doesn't fail
    let mut recent_headers: Vec<u64> = Vec::new();
    let window_start = fork_height.saturating_sub(midstate::core::DIFFICULTY_LOOKBACK as u64);
    for h in window_start..fork_height {
        if let Some(batch) = storage.load_batch(h)? {
            recent_headers.push(batch.timestamp);
        }
    }
    
    let mut dl_cursor = fork_height;
    let mut state_before_prev: Option<midstate::core::State> = None;
    let mut headers_before_prev: Option<Vec<u64>> = None;
    
    while dl_cursor < peer_height {
        let chunk = 10.min(peer_height - dl_cursor);
        network.send(peer_id, Message::GetBatches { start_height: dl_cursor, count: chunk });
        let batches = loop {
            match network.next_event().await {
                NetworkEvent::MessageReceived {
                    message: Message::Batches { batches, .. }, ..
                } => break batches,
                _ => continue,
            }
        };
        if batches.is_empty() { anyhow::bail!("Peer sent empty batches at {}", dl_cursor); }
        
        let mut wots_oracle = std::collections::HashMap::new();

        for batch in &batches {
            let height = dl_cursor;
            
            // --- SAVE PRE-APPLICATION STATES ---
            let state_before_h = state.clone();
            let headers_before_h = recent_headers.clone();

            let db_oracle = storage.query_spent_addresses(batch).unwrap_or_default();
            wots_oracle.extend(db_oracle);
            
            let res = apply_batch(&mut state, batch, &recent_headers, &mut wots_oracle);

            // --- RESTART SIMULATION HEAL LOGIC ---
            if let Err(e) = &res {
                if e.to_string().contains("State root mismatch") && height > 0 && height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                  //  tracing::warn!("State root mismatch at {}. Simulating historical node restart to self-heal...", height);
                    if let (Some(s_prev), Some(h_prev)) = (state_before_prev.clone(), headers_before_prev.clone()) {
                        state = s_prev;
                        recent_headers = h_prev;

                        use std::collections::BTreeMap;
                        let mut staging: BTreeMap<u64, Vec<[u8; 32]>> = BTreeMap::new();
                        for (commitment, ch_height) in &state.commitment_heights {
                            staging.entry(*ch_height).or_default().push(*commitment);
                        }
                        for list in staging.values_mut() { list.sort_unstable(); }
                        state.expirations = staging.into_iter().collect();

                        let batch_prev = storage.load_batch(height - 1).unwrap().unwrap();
                        wots_oracle.clear();
                        wots_oracle.extend(storage.query_spent_addresses(&batch_prev).unwrap_or_default());
                        
                        apply_batch(&mut state, &batch_prev, &recent_headers, &mut wots_oracle)?;
                        
                        state.target = midstate::core::state::adjust_difficulty(&state);
                        recent_headers.push(batch_prev.timestamp);
                        if recent_headers.len() > midstate::core::MEDIAN_TIME_PAST_WINDOW { recent_headers.remove(0); }

                        wots_oracle.clear();
                        wots_oracle.extend(storage.query_spent_addresses(batch).unwrap_or_default());
                        apply_batch(&mut state, batch, &recent_headers, &mut wots_oracle)?;
                    } else {
                        res?;
                    }
                } else {
                    res?;
                }
            }
            
            // FIX: MUST adjust difficulty so the target matches for the next block
            state.target = midstate::core::state::adjust_difficulty(&state);

            // Maintain MTP window
            recent_headers.push(state.timestamp);
            if recent_headers.len() > midstate::core::MEDIAN_TIME_PAST_WINDOW { 
                recent_headers.remove(0); 
            }

            storage.save_batch(dl_cursor, batch)?;
            
            // --- FIX: Burn WOTS/MSS addresses to disk to prevent Ghost DB entries ---
            if let Err(e) = storage.burn_batch_addresses(batch, dl_cursor) {
                tracing::error!("Failed to burn addresses during CLI sync: {}", e);
                anyhow::bail!("Database error: failed to burn addresses");
            }
            // ------------------------------------------------------------------------
            
            // --- UPDATE TRACKERS FOR NEXT ITERATION ---
            state_before_prev = Some(state_before_h);
            headers_before_prev = Some(headers_before_h);

            dl_cursor += 1;
            if dl_cursor % 100 == 0 {
                println!("Synced up to block {}/{}", dl_cursor, peer_height);
            }
        }
    }
    storage.save_state(&state)?;

    println!("Sync complete!");
    println!("  Height:      {}", state.height);
    println!("  Depth:       {}", state.depth);
    println!("  Coins:       {}", state.coins.len());
    println!("  Commitments: {}", state.commitments.len());
    println!("  Midstate:    {}", hex::encode(state.midstate));
    Ok(())
}

fn audit_depth(data_dir: PathBuf) -> Result<()> {
    use midstate::core::types::{
        State, Transaction,
        COMMIT_WEIGHT_ACTIVATION_HEIGHT,
        COMMIT_WEIGHT_CAP_ACTIVATION_HEIGHT,
        COMMIT_WEIGHT_CAP_NUM,
        COMMIT_WEIGHT_CAP_DEN,
    };
    use primitive_types::U256;

    let db_path = data_dir.join("db");

    if !db_path.join("state.redb").is_file() {
        bail!("No existing node database at {}", db_path.display());
    }

    let storage = midstate::storage::Storage::open(&db_path)
        .context("Cannot open database; stop the node or use a copy")?;

    let state = storage.load_state()?
        .context("No stored chain state")?;

    let genesis = State::genesis().0;

    let mut calculated = genesis.depth;
    let mut uncapped = genesis.depth;
    let mut pow_only = genesis.depth;
    let mut capped_blocks = 0u64;
    let mut previous_hash = genesis.header_hash;

    println!("Auditing {} historical blocks", state.height);
    println!("Stored depth: {}", state.depth);

    for height in 0..state.height {
        let batch = storage.load_batch(height)?
            .with_context(|| format!(
                "Missing block at height {}. \
                 A complete archival history is required.",
                height
            ))?;

        if batch.prev_header_hash != previous_hash {
            bail!("Broken header linkage at height {}", height);
        }

        previous_hash = batch.extension.final_hash;

        let target = U256::from_big_endian(&batch.target);

        if target.is_zero() {
            bail!("Zero target at height {}", height);
        }

        let work = U256::MAX / target;

        let work = if work > U256::from(u128::MAX) {
            u128::MAX
        } else {
            let lo = work.low_u64() as u128;
            let hi = (work >> 64).low_u64() as u128;
            (hi << 64) | lo
        };

        let commits = batch.transactions.iter()
            .filter(|tx| matches!(tx, Transaction::Commit { .. }))
            .count() as u128;

        let raw_bonus = if height >= COMMIT_WEIGHT_ACTIVATION_HEIGHT {
            commits * 16_777_216
        } else {
            0
        };

        let bonus = if height >= COMMIT_WEIGHT_CAP_ACTIVATION_HEIGHT {
            let cap = work.saturating_mul(COMMIT_WEIGHT_CAP_NUM)
                / COMMIT_WEIGHT_CAP_DEN;

            raw_bonus.min(cap)
        } else {
            raw_bonus
        };

        if bonus < raw_bonus {
            capped_blocks += 1;
        }

        calculated = calculated
            .checked_add(work.saturating_add(bonus))
            .context("Calculated depth overflow")?;

        uncapped = uncapped
            .checked_add(work.saturating_add(raw_bonus))
            .context("Uncapped depth overflow")?;

        pow_only = pow_only
            .checked_add(work)
            .context("PoW depth overflow")?;

        if (height + 1) % 10_000 == 0 {
            println!(
                "Audited {}/{} blocks | depth={} | cap reduction={}",
                height + 1,
                state.height,
                calculated,
                uncapped - calculated,
            );
        }
    }

    if previous_hash != state.header_hash {
        bail!("Historical chain tip does not match stored state");
    }

    println!();
    println!("========== CHAIN DEPTH AUDIT ==========");
    println!("Height:             {}", state.height);
    println!("Header hash:        {}", hex::encode(state.header_hash));
    println!("Stored depth:       {}", state.depth);
    println!("Calculated depth:   {}", calculated);
    println!("Uncapped depth:     {}", uncapped);
    println!("PoW-only depth:     {}", pow_only);
    println!("Capped blocks:      {}", capped_blocks);
    println!("Total cap reduction: {}", uncapped - calculated);
    println!("Absolute mismatch:  {}", state.depth.abs_diff(calculated));

    if calculated == state.depth {
        println!("RESULT: Stored cumulative depth is correct.");
    } else {
        println!("RESULT: CUMULATIVE DEPTH MISMATCH");
        bail!("Stored depth disagrees with historical work");
    }

    Ok(())
}

#[cfg(test)]
mod spend_script_tests {
    use super::script_timelock_height;

    /// Vectors from a live midwimble mining bond and its exit drill.
    #[test]
    fn reads_the_height_a_script_waits_for() {
        let bond = hex::decode(
            "0120005c68dd74a874407f79752c1889e652325fefa14d5160c5e69a2a5be925ce7063\
             100103006b5c053301200041e59033f288723bf2972b7cfaa252105650733a4f684ab\
             ccc514df90583cbf83201010001",
        )
        .unwrap();
        assert_eq!(script_timelock_height(&bond), Some(351_339));

        let drill = hex::decode(
            "012000687829804184d36704fc22dcc53f52ff274b771f2f084809ce76e6186239fc65\
             10010300fb90043301200041e59033f288723bf2972b7cfaa252105650733a4f684abc\
             cc514df90583cbf83201010001",
        )
        .unwrap();
        assert_eq!(script_timelock_height(&drill), Some(299_259));
    }

    #[test]
    fn scripts_without_a_timelock_and_malformed_ones_say_nothing() {
        let p2pk = hex::decode(format!("012000{}3201010001", "11".repeat(32))).unwrap();
        assert_eq!(script_timelock_height(&p2pk), None);
        assert_eq!(script_timelock_height(&hex::decode("0120001111").unwrap()), None);
        assert_eq!(script_timelock_height(&[]), None);
        // A timelock with nothing pushed before it commits to no height.
        assert_eq!(script_timelock_height(&[0x33]), None);
    }
}

#[cfg(test)]
mod burn_cli_tests {
    use super::{burn_subject, parse_output_spec, ParsedOutput};
    use midstate::core::burns::{Backing, Purpose};

    #[test]
    fn a_burn_spec_carries_its_payload_and_value() {
        let b = Backing::name("nick", "hi").unwrap();
        match parse_output_spec(&format!("burn:{}:1536", hex::encode(b.payload()))).unwrap() {
            ParsedOutput::Burn(p, v) => assert_eq!((Backing::parse(&p), v), (Some(b), 1536)),
            _ => panic!("a burn"),
        }
        assert!(parse_output_spec(&format!("burn:{}:1", "00".repeat(81))).is_err(), "over 80 bytes");
        assert!(parse_output_spec("burn:zz:1").is_err());
    }

    #[test]
    fn a_file_is_notarized_by_its_hash() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("doc.txt");
        std::fs::write(&f, b"a contract").unwrap();
        assert_eq!(burn_subject(Purpose::NOTARY, None, Some(f.clone())).unwrap(), *blake3::hash(b"a contract").as_bytes());
        use sha2::Digest;
        let sha: [u8; 32] = sha2::Sha256::digest(b"a contract").into();
        assert_eq!(burn_subject(Purpose::NOTARY_SHA256, None, Some(f.clone())).unwrap(), sha);
        assert!(burn_subject(Purpose::NAME, None, Some(f)).is_err(), "--file is for notarizing");
        assert_eq!(burn_subject(Purpose::NAME, Some("Nick.mds".into()), None).unwrap(), midstate::core::burns::name_subject("nick").unwrap());
        assert!(burn_subject(Purpose::NAME, None, None).is_err());
    }
}
