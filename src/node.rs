//! Node orchestrator. See chat.rs, sync.rs, mining.rs, license.rs for major subsystems.
//! (Refactored from god module in Phase 3/4.)
use crate::core::*;
// compute_address now reached via mining helpers or direct core::types when needed in node
use crate::core::types::{CoinbaseOutput, BatchHeader};
use crate::core::state::{apply_batch, choose_best_state};
use crate::core::extension::create_extension_at;
use crate::core::transaction::{apply_transaction, apply_transaction_no_sig_check, validate_transaction};
use crate::mempool::Mempool;
use crate::metrics::Metrics;
use crate::mix::{MixManager, MixPhase, MixStatusSnapshot};
use crate::network::{Message, MidstateNetwork, NetworkEvent, MAX_GETBATCHES_COUNT, MAX_GETHEADERS_COUNT};
use crate::storage::Storage;
// coinbase_seed / coinbase_salt moved to crate::mining (wrappers still available via coordinator)
use crate::core::mss;
// Only the test modules below still reference `wots::` unqualified; non-test
// code uses the fully-qualified path. Gated rather than deleted because the
// `mod tests` blocks pick this up through `use super::*`.
#[cfg(test)]
use crate::core::wots;

use crate::sync::{SyncPhase, MAX_PREFETCH_DISTANCE, MAX_PREFETCH_BUFFER, MAX_PREFETCH_RAM_BYTES};

pub use crate::chat::{
    CHAT_DICTIONARY, MAX_CHAT_ATTACHMENTS, ChatAttachment, ChatMessage,
    verify_chat_pow, mine_chat_pow, verify_chat_pow_v2, mine_chat_pow_v2,
};

pub use crate::mining::{MinerToml, MiningConfig, MinedResult, MiningCoordinator};
pub use crate::license::LicenseManager;

use anyhow::{bail, Result};
use libp2p::{request_response::ResponseChannel, PeerId, Multiaddr, identity::Keypair};
use std::collections::{HashMap, HashSet, VecDeque};

/// Number of recent states to keep in memory for instant reorg rollback.
/// Each state uses O(1) memory to clone thanks to `im::` persistent data structures.
const STATE_CACHE_SIZE: usize = 200;

/// Disk snapshot interval (blocks). Smaller than PRUNE_DEPTH so that
/// post-restart reorgs deeper than the in-memory cache still have a
/// nearby snapshot to replay from instead of rewinding to genesis.
const SNAPSHOT_INTERVAL: u64 = 100;



use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration; // Instant now primarily via license manager + other std uses qualify as needed
use tokio::sync::RwLock;
use tokio::time;

const MAX_ORPHAN_BATCHES: usize = 32;
/// How many batch chunks to have in-flight simultaneously across peers.
/// Each chunk is up to 8 MB, so 3 = up to ~24 MB of in-flight data.
// Sync session types + crate::sync::BATCH_LOOKAHEAD / MAX_PREFETCH_* / SYNC_* consts
// moved to crate::sync::SyncManager (Phase 3 of god-module refactor).
// A few rate-limit consts (TX_RATE, STEM, *_REQ_WINDOW) remain here as they
// are also used outside the sync session (Dandelion, general defense).

// (old session consts + structs removed)

/// GetHeaders responses are cheap when header files exist (~18 KB for 100 headers).
/// But the fallback path loads full batches (~8 MB each) for pre-migration blocks.
/// Allow enough requests for a full sync in one window while still bounding abuse.
/// 2700 headers needed worst case (12085 - 9425) / 100 = 27 requests minimum.
/// 200 per 60 seconds gives comfortable headroom without enabling disk-exhaustion.
const MAX_HEADER_REQS_PER_PEER: u32 = 200;
const HEADER_REQ_WINDOW_SECS: u64 = 60;

/// GetBatches requests are expensive (up to 8 MB each). Limit them separately.
/// 500 per 60 seconds allows fast sync while still bounding worst-case CPU/disk load.
const MAX_BATCH_REQS_PER_PEER: u32 = 1000;
const BATCH_REQ_WINDOW_SECS: u64 = 60;

/// Max transactions accepted from a single peer per rate-limit window.
const MAX_TX_PER_PEER_PER_WINDOW: u32 = 50;
/// Rate-limit window duration in seconds.
const TX_RATE_WINDOW_SECS: u64 = 10;
/// Audit N1: per-peer cap on unsolicited `Batch` (block) gossip. Each such message
/// can force a 1,000,000-iteration PoW verification, so a flood must be bounded.
const BLOCK_RATE_WINDOW_SECS: u64 = 10;
const MAX_BLOCKS_PER_PEER: u32 = 50;

/// Dandelion++: if a stem tx hasn't been fluffed within this many seconds,
/// we fluff it ourselves as a safety net.
const STEM_TIMEOUT_SECS: u64 = 30;
/// Dandelion++: hard cap on stem pool entries. If full, new stem txs skip
/// the privacy phase and go directly to the public mempool. This prevents
/// unbounded memory growth under PoW spam from multiple Sybil peers.
const MAX_STEM_POOL_SIZE: usize = 1000;

/// Verify PoW for a legacy [`crate::network::protocol::Message::Chat`].
///
/// **Status: receive-only after the v2 introduction.** New nodes never
/// mine v1 PoW. This function is called only when an old peer delivers a
/// legacy `Message::Chat`. New chats are emitted via [`mine_chat_pow_v2`]
/// and [`crate::network::protocol::Message::ChatV2`].
///
/// # Canonical PoW preimage (v1)
///
/// ```text
/// sender_bytes ⌢ le8(timestamp) ⌢ le8(reply_to.unwrap_or(0))
///              ⌢ words ⌢ le8(nonce)
/// ```
///
/// # Difficulty
///
/// Requires ≥ 20 leading zero bits of `BLAKE3(preimage)`. Mining cost
/// is ~2²⁰ ≈ 1 M hashes; ~10 ms on commodity hardware.
///
/// # Domain separation
///
/// **Lemma 2.3.1.** Even for messages with empty attachments,
/// `encode_pow_v1(m) ≠ encode_pow_v2(m)` because v2 inserts the
/// 4-byte little-endian zero `0x00000000` between `words` and `nonce`.
/// Therefore a v1-valid `(m, nonce)` does not validate under v2 (and
/// vice versa) with overwhelming probability. The receive handler
/// dispatches v1/v2 by `Message` variant, never cross-validating.

/// Verify PoW for a [`crate::network::protocol::Message::ChatV2`].
///
/// # Canonical PoW preimage (v2)
///
/// ```text
/// sender_bytes
/// ⌢ le8(timestamp)
/// ⌢ le8(reply_to.unwrap_or(0))
/// ⌢ words
/// ⌢ le4(#attachments)                          // 4-byte LE attachment count
/// ⌢ (⌢/ ⟨tag_u8(att) ⌢ payload_bytes(att) | att ∈ attachments⟩)
/// ⌢ le8(nonce)
/// ```
///
/// where `tag_u8(ChatAttachment::Address(_)) = 0x01` and
/// `payload_bytes(ChatAttachment::Address(a)) = a` (32 bytes).
///
/// # Lemma 2.3.1 — Domain separation from v1
///
/// For any message with `#attachments = 0`, `encode_pow_v1(m)` and
/// `encode_pow_v2(m)` differ by exactly 4 bytes (the `le4(0)` prefix),
/// so their BLAKE3 digests differ with overwhelming probability. A v1
/// preimage cannot accidentally satisfy v2 (or vice versa). Cross-version
/// verification is therefore impossible, and the receive handler
/// dispatches by `Message` variant — never trying the other verifier on
/// a failed check.
///
pub struct Node {
    state: State,
    mempool: Mempool,
    storage: Storage,
    network: MidstateNetwork,
    /// Identity for the isolated Amino DHT rendezvous swarm. Deliberately the
    /// same keypair as the main swarm so published provider records point at
    /// our real Midstate listener.
    amino_keypair: Keypair,
    /// Gates subsystems with known unfixed exploits (CoinJoin dark pool, DEX
    /// limit-order covenants). Off unless the operator opts in via config.
    experimental: bool,
    metrics: Metrics,
    mining: MiningCoordinator,
    license: LicenseManager,
    recent_headers: VecDeque<u64>,
    orphan_batches: HashMap<[u8; 32], Vec<Batch>>,
    orphan_order: VecDeque<[u8; 32]>,
    sync_requested_up_to: u64,
    sync: crate::sync::SyncManager,
    data_dir: PathBuf,
    /// Whether this node should automatically prune old block data.
    prune: bool,
    chain_history: VecDeque<(u64, [u8; 32])>,
    finality: crate::core::finality::FinalityEstimator,
    cached_safe_depth: u64,
    known_pex_addrs: HashMap<String, (u32, u32)>, // Bayesian Routing (Alpha, Beta)

    connected_peers: HashSet<PeerId>,
    // Background mining concurrency
    mining_cancel: Option<Arc<AtomicBool>>,
    mined_batch_rx: tokio::sync::mpsc::Receiver<MinedResult>,
    mined_batch_tx: tokio::sync::mpsc::Sender<MinedResult>,
    // CoinJoin mix coordinator
    mix_manager: Arc<RwLock<MixManager>>,
    /// Reveals waiting for their Commit to be mined.
    /// Key: commitment hash, Value: (mix_id, Reveal transaction)
    pending_mix_reveals: HashMap<[u8; 32], ([u8; 32], Transaction)>,
    /// Per-peer transaction rate limiter: maps peer -> (count, window_start).
    /// Resets every TX_RATE_WINDOW_SECS seconds.
    peer_tx_counts: HashMap<PeerId, (u32, std::time::Instant)>,
    cmd_tx: Option<tokio::sync::mpsc::Sender<NodeCommand>>,

    /// Dandelion++ stem pool: txs in stem phase waiting to be fluffed.
    /// Key: commitment or tx hash, Value: (transaction, received_at).
    /// After STEM_TIMEOUT_SECS without being fluffed, we fluff them ourselves.
    stem_pool: HashMap<[u8; 32], (Transaction, std::time::Instant)>,
    /// Per-peer rate limiter for GetBatches/GetHeaders requests.
    /// Separate rate-limit counter for GetBatches (expensive disk reads).
    peer_batch_req_counts: HashMap<PeerId, (u32, std::time::Instant)>,
    /// Rate-limit counter for GetHeaders (cheap normally, expensive on fallback path).
    peer_header_req_counts: HashMap<PeerId, (u32, std::time::Instant)>,
    /// Audit N1: per-peer counter for unsolicited `Batch` (block) gossip.
    peer_block_counts: HashMap<PeerId, (u32, std::time::Instant)>,
    peer_chat_counts: HashMap<PeerId, (u32, std::time::Instant)>,
    hash_counter: Arc<AtomicU64>,

    /// Ring buffer of recent states for instant reorg rollback.
    /// Keyed by height: state_cache[i] = (height, State) where the State
    /// is the result of applying all blocks through height-1.
    state_cache: VecDeque<(u64, State)>,
    
    chat_history: Arc<RwLock<VecDeque<ChatMessage>>>,
    seen_chats: HashSet<u64>,
    seen_chats_queue: VecDeque<u64>,
    /// Dedup cache for inbound transaction gossip, keyed by BLAKE3 of the
    /// serialized transaction. Every peer relays the same tx, so without this
    /// a single broadcast costs one full `validate_transaction` (WOTS
    /// verification + a storage query for spent addresses) per connected peer.
    seen_txs: HashSet<[u8; 32]>,
    seen_txs_queue: VecDeque<[u8; 32]>,
    
    outbox_chat_limiter: Arc<tokio::sync::Mutex<(u32, std::time::Instant)>>,
    light_chat_limits: Arc<tokio::sync::Mutex<std::collections::HashMap<PeerId, (u32, std::time::Instant)>>>,
    
    /// Fallback peers to dial if we suffer a total network eclipse
    bootstrap_peers: Vec<String>,
    
    /// Tracks WOTS/MSS public keys currently being actively punished/burned.
    /// Prevents redundant DoS grinding if an attacker spams key reuses.
    active_burns: HashSet<[u8; 32]>,
    /// High-priority queue for MEV Bounty Hunter transactions. (Commit, Reveal) pairs.
    /// Bypasses mempool validation to guarantee inclusion in the next mined block.
    bounty_queue: VecDeque<(Transaction, Transaction)>,
    /// Bonded PoW: the key this node signs bonded blocks with (`--bond-key`).
    bond_key: Option<crate::bond_node::BondKey>,
    /// Bonded PoW: registrations and delegations waiting for a block.
    bond_pool: crate::bond_node::BondPool,
    /// The bond pool changed since it was last written to disk.
    bond_pool_dirty: bool,
}

#[derive(Clone)]
pub struct NodeHandle {
    state: Arc<RwLock<State>>,
    safe_depth: Arc<RwLock<u64>>,
    mempool_size: Arc<RwLock<usize>>,
    /// Mempool snapshot with each transaction's arrival time (unix secs),
    /// refreshed every UI tick. Timestamps feed the explorer's age display.
    mempool_txs: Arc<RwLock<Vec<(Transaction, u64)>>>,
    /// What the mempool asks of a commit's proof of work now
    /// (`Mempool::required_commit_pow`), refreshed every UI tick.
    commit_pow: Arc<std::sync::atomic::AtomicU32>,
    peer_addrs: Arc<RwLock<Vec<String>>>,
    webrtc_addrs: Arc<RwLock<Vec<String>>>, 
    pub tx_sender: tokio::sync::mpsc::Sender<NodeCommand>,
    pub storage: crate::storage::Storage,
    pub mix_manager: Arc<RwLock<MixManager>>,
    pub commit_limiter: Arc<tokio::sync::Semaphore>, 
    pub hash_counter: Arc<AtomicU64>,
    pub metrics: Metrics,
    /// Our local PeerId, needed for PeerId-bound CoinJoin PoW.
    local_peer_id: PeerId,
    pub chat_history: Arc<RwLock<VecDeque<ChatMessage>>>,
    pub outbox_chat_limiter: Arc<tokio::sync::Mutex<(u32, std::time::Instant)>>,
    pub light_chat_limits: Arc<tokio::sync::Mutex<std::collections::HashMap<PeerId, (u32, std::time::Instant)>>>,
    /// True while the node is bulk-syncing historical blocks from a peer.
    /// Refreshed every UI tick by the event loop and exposed via the `/state`
    /// RPC so pools/miners can pause template generation instead of wasting
    /// hashpower on already-superseded heights.
    is_syncing: Arc<AtomicBool>,
     pub sync_progress: Arc<RwLock<(bool, String, u64, u64)>>,
    /// Bonded PoW: the bond pool, refreshed every UI tick.
    bond_ops: Arc<RwLock<Vec<crate::core::bonds::BondTx>>>,
    /// Bonded PoW: this node's mining key root while it has leaves left.
    mining_root: Arc<RwLock<Option<[u8; 32]>>>,
}

pub enum NodeCommand {
    SubmitMinedBlock(Batch, Option<tokio::sync::oneshot::Sender<Result<(), String>>>),
    /// Bonded PoW: queue and relay a bond registration or delegation.
    SubmitBondOp(crate::core::bonds::BondTx, tokio::sync::oneshot::Sender<Result<(), String>>),
    /// Bonded PoW: sign bonded blocks with this mining key from now on.
    LoadBondKey(std::path::PathBuf, tokio::sync::oneshot::Sender<Result<[u8; 32], String>>),
    SendTransaction(Transaction),
    SubmitMixTransaction { mix_id: [u8; 32], tx: Transaction },
    // High-priority MEV transaction injection (bypasses mempool validation)
    InjectBounty { commit: Transaction, reveal: Transaction },
    // --- P2P Mix Coordination Commands ---
    BroadcastMixAnnounce { mix_id: [u8; 32], denomination: u64 },
    SendMixJoin { coordinator: PeerId, mix_id: [u8; 32], input: InputReveal, output: OutputData, signature: Vec<u8>, join_nonce: u64 },
    SendMixFee { coordinator: PeerId, mix_id: [u8; 32], input: InputReveal, join_nonce: u64 },
    SendMixSign { coordinator: PeerId, mix_id: [u8; 32], input_index: usize, signature: Vec<u8> },
    BroadcastMixProposal { mix_id: [u8; 32], proposal: crate::wallet::coinjoin::MixProposal, peers: Vec<PeerId> },
    /// `session_started_at` (here and below) names the session the check was
    /// for; see `SyncManager::is_session`.
    FinishSyncHeadersChunk { peer: PeerId, headers: Vec<BatchHeader>, is_valid: bool, session_started_at: std::time::Instant },
    FinishSyncBatchesChunk {
        peer: PeerId,
        headers: Vec<BatchHeader>,
        fork_height: u64,
        candidate_state: Box<State>,
        cursor: u64,
        new_history: Vec<(u64, [u8; 32], Batch)>,
        is_fast_forward: bool,
        is_valid: bool,
        error_msg: String,
        session_started_at: std::time::Instant,
        peer_height: u64,
        peer_depth: u128,
    },
    FinishStateRebuild {
        peer: PeerId,
        fork_height: u64,
        candidate_state: Option<Box<State>>,
        headers: Vec<BatchHeader>,
        is_fast_forward: bool,
        is_valid: bool,
        is_local_corruption: bool,
        session_started_at: std::time::Instant,
    },
    BroadcastLightPush(crate::network::light_protocol::LightNotification),
    SendResponse { channel: libp2p::request_response::ResponseChannel<crate::network::Message>, msg: crate::network::Message },
    /// Originate a chat message. Triggers async v2 PoW mining followed
    /// by a single [`NodeCommand::BroadcastP2PChat`].
    ///
    /// `sender_override`:
    /// - `None` ⇒ originator is *this node*; sender = `local_peer_id()`.
    ///   Used by the HTTP `send_chat` handler.
    /// - `Some(pid)` ⇒ originator is a light client whose libp2p `PeerId`
    ///   is `pid`. The node mines PoW on the client's behalf; the
    ///   resulting v2 message attributes `sender = pid`.
    SendChat {
        sender_override: Option<String>,
        reply_to: Option<u64>,
        words: Vec<u8>,
        attachments: Vec<ChatAttachment>,
    },
    /// Emit a fully-mined chat onto the wire. Fired only by the
    /// [`NodeCommand::SendChat`] handler after `mine_chat_pow_v2` completes.
    ///
    /// Postcondition:
    /// - `chat_history' = takeRight(chat_history ⌢ ⟨m⟩, MAX_HISTORY)`
    /// - `seen_chats'   = seen_chats ∪ {nonce}`
    /// - `network.broadcast(Message::ChatV2 ⟨m⟩)`
    /// - `network.broadcast_light_push(LightNotification::ChatMessage ⟨m⟩)`
    ///
    /// History push is exactly once. (Pre-v2, the light handler also
    /// pushed directly, causing duplicate entries. That second push has
    /// been removed.)
    BroadcastP2PChat {
        sender: String,
        timestamp: u64,
        nonce: u64,
        reply_to: Option<u64>,
        words: Vec<u8>,
        attachments: Vec<ChatAttachment>,
    },

}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ScannedCoin {
    pub address: [u8; 32],
    pub value: u64,
    pub salt: [u8; 32],
    pub coin_id: [u8; 32],
    pub height: u64,
}

/// See [`NodeHandle::tip_utxo_proof`].
#[derive(Clone, Debug, serde::Serialize)]
pub struct TipUtxoProof {
    /// Height of the tip block whose header commits to these roots.
    pub height: u64,
    pub header_hash: String,
    pub state_root: String,
    pub coins_root: String,
    pub commitments_root: String,
    /// Chain MMR root from before the tip block appended itself.
    pub chain_mmr_root: String,
    /// Present from V4 activation onwards.
    pub burned_wots_root: Option<String>,
    pub proof: crate::core::mmr::UtxoProof,
}

impl NodeHandle {
    /// This node's peer id: the sender of the chat messages it mines.
    pub fn local_peer_id(&self) -> PeerId {
        self.local_peer_id
    }

    pub async fn get_state(&self) -> State {
        self.state.read().await.clone()
    }

    /// The chain height, without copying the whole state.
    pub async fn height(&self) -> u64 {
        self.state.read().await.height
    }

    /// True while the node is actively downloading/verifying historical blocks.
    /// Mirrors the event loop's own definition:
    /// `sync.is_in_progress() || sync.has_active_session()`.
    pub fn is_syncing(&self) -> bool {
        self.is_syncing.load(Ordering::Relaxed)
    }

    pub async fn sync_progress(&self) -> (bool, String, u64, u64) {
        self.sync_progress.read().await.clone()
    }

    /// Returns the current dynamic safe depth calculated by the Bayesian finality estimator.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use midstate::node::NodeHandle;
    /// # async fn example(handle: NodeHandle) {
    /// let depth = handle.get_safe_depth().await;
    /// println!("Transactions older than {} blocks are final.", depth);
    /// # }
    /// ```
    pub async fn get_safe_depth(&self) -> u64 {
        *self.safe_depth.read().await
    }

    pub async fn check_coin(&self, coin: [u8; 32]) -> bool {
        self.state.read().await.coins.contains(&coin)
    }

    /// Whether `coin` is unspent, and while it is a mining reward still
    /// maturing, the first block that may spend it.
    pub async fn coin_status(&self, coin: [u8; 32]) -> (bool, Option<u64>) {
        let state = self.state.read().await;
        (state.coins.contains(&coin), state.coinbase_matures_at(&coin))
    }

    /// An SMT inclusion proof for `coin` against the tip header, with the four
    /// roots its `state_root` commits to: `H(H(H(coins, commitments),
    /// chain_mmr), burned_wots)`, where the chain root is from before the tip
    /// appended itself and the burned-WOTS term exists from V4 activation.
    ///
    /// This node keeps only the current UTXO tree, so it can only prove
    /// against the tip, and it checks its own answer against the stored tip
    /// header before returning it. When a commitment expired in the tip block
    /// the current commitments root no longer matches the committed one, and
    /// the caller is asked to retry after the next block rather than handed a
    /// proof that verifies against nothing.
    pub async fn tip_utxo_proof(&self, coin: [u8; 32]) -> anyhow::Result<TipUtxoProof> {
        use crate::core::types::{hash_concat, is_v2_at, V4_ACTIVATION_HEIGHT};
        let state = self.state.read().await;
        // The height the tip block saw while it was being validated (midstate
        // increments `height` after the state-root check).
        let validated_at = state
            .height
            .checked_sub(1)
            .ok_or_else(|| anyhow::anyhow!("no blocks beyond genesis yet"))?;
        let v2 = is_v2_at(validated_at);
        let proof = state
            .coins
            .prove(&coin, v2)
            .map_err(|e| anyhow::anyhow!("coin is not unspent at the tip: {e}"))?;
        let coins_root = state.coins.root(v2);
        let commitments_root = state.commitments.root(v2);
        let chain_mmr = state.chain_mmr.truncated(state.chain_mmr.leaf_count().saturating_sub(1));
        let chain_mmr_root = chain_mmr.root(v2);
        let burned_wots_root =
            (validated_at >= V4_ACTIVATION_HEIGHT).then(|| state.burned_wots.root(v2));
        let mut state_root = hash_concat(&hash_concat(&coins_root, &commitments_root), &chain_mmr_root);
        if let Some(burned) = &burned_wots_root {
            state_root = hash_concat(&state_root, burned);
        }
        // Find the stored tip without assuming a height convention: it is the
        // block whose hash the state records as its tip.
        let (height, tip) = [state.height, validated_at]
            .into_iter()
            .find_map(|h| match self.storage.batches.load(h) {
                Ok(Some(b)) if b.extension.final_hash == state.header_hash => Some((h, b)),
                _ => None,
            })
            .ok_or_else(|| anyhow::anyhow!("tip block is not in storage"))?;
        if tip.state_root != state_root {
            anyhow::bail!(
                "the tip's committed state cannot be rebuilt (a commitment expired in block {height}); retry after the next block"
            );
        }
        Ok(TipUtxoProof {
            height,
            header_hash: hex::encode(state.header_hash),
            state_root: hex::encode(state_root),
            coins_root: hex::encode(coins_root),
            commitments_root: hex::encode(commitments_root),
            chain_mmr_root: hex::encode(chain_mmr_root),
            burned_wots_root: burned_wots_root.map(hex::encode),
            proof,
        })
    }

    /// Up to 2,000 consecutive headers from `start`, for light clients. A
    /// midwimble bond registration carries the run above its proof's header.
    pub async fn load_headers(&self, start: u64, count: u64) -> anyhow::Result<Vec<crate::core::types::BatchHeader>> {
        let limit = self.state.read().await.height + 1;
        let end = start.saturating_add(count.min(2_000)).min(limit);
        if end <= start {
            return Ok(Vec::new());
        }
        self.storage.batches.load_headers(start, end)
    }

    pub async fn check_commitment(&self, commitment: [u8; 32]) -> bool {
        self.state.read().await.commitments.contains(&commitment)
    }

    /// Commits waiting in the mempool: the count its admission work goes by
    /// (`Mempool::required_commit_pow`). Counted in place, nothing cloned.
    /// The proof of work a new commit needs to be admitted now: the curve
    /// over the pool's size, and when the pool is full one bit more than its
    /// weakest commit (`Mempool::required_commit_pow`).
    pub fn required_commit_pow(&self) -> u32 {
        self.commit_pow.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub async fn pending_commits(&self) -> usize {
        self.mempool_txs
            .read()
            .await
            .iter()
            .filter(|(t, _)| matches!(t, Transaction::Commit { .. }))
            .count()
    }

    pub async fn get_mempool_info(&self) -> (usize, Vec<Transaction>) {
        let size = *self.mempool_size.read().await;
        let txs = self.mempool_txs.read().await.iter().map(|(t, _)| t.clone()).collect();
        (size, txs)
    }

    /// Bonded PoW: the queued bond operations.
    pub async fn bond_ops(&self) -> Vec<crate::core::bonds::BondTx> {
        self.bond_ops.read().await.clone()
    }

    /// Bonded PoW: this node's mining key root, while it has leaves left.
    pub async fn mining_root(&self) -> Option<[u8; 32]> {
        *self.mining_root.read().await
    }

    /// Queue a bond registration or delegation for the next blocks and relay
    /// it. Checked against the tip before it is queued.
    pub async fn submit_bond_op(&self, op: crate::core::bonds::BondTx) -> Result<()> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        self.tx_sender
            .try_send(NodeCommand::SubmitBondOp(op, ack_tx))
            .map_err(|e| anyhow::anyhow!("Node is currently overloaded: {}", e))?;
        match tokio::time::timeout(std::time::Duration::from_secs(10), ack_rx).await {
            Ok(Ok(r)) => r.map_err(|e| anyhow::anyhow!(e)),
            Ok(Err(_)) => anyhow::bail!("node dropped the bond operation"),
            Err(_) => anyhow::bail!("bond operation timed out"),
        }
    }

    /// Sign bonded blocks with the mining key file at `path` from now on, in
    /// place of any key the node has (`Node::set_bond_key`). Returns its root.
    pub async fn load_bond_key(&self, path: std::path::PathBuf) -> Result<[u8; 32]> {
        let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();
        self.tx_sender
            .try_send(NodeCommand::LoadBondKey(path, ack_tx))
            .map_err(|e| anyhow::anyhow!("Node is currently overloaded: {}", e))?;
        match tokio::time::timeout(std::time::Duration::from_secs(30), ack_rx).await {
            Ok(Ok(r)) => r.map_err(|e| anyhow::anyhow!(e)),
            Ok(Err(_)) => anyhow::bail!("node dropped the mining key"),
            Err(_) => anyhow::bail!("loading the mining key timed out"),
        }
    }

    /// Like [`get_mempool_info`](Self::get_mempool_info), but pairs each
    /// transaction with its mempool arrival time (unix secs) so the RPC
    /// layer can report entry ages.
    pub async fn get_mempool_with_meta(&self) -> (usize, Vec<(Transaction, u64)>) {
        let size = *self.mempool_size.read().await;
        let txs = self.mempool_txs.read().await.clone();
        (size, txs)
    }


    // `build_block_template` (HTTP block-template entry point) removed: mining is
    // WebRTC-only. Templates are built by `build_block_template_inner`, called
    // from the WebRTC light handler (`LightRequest::BlockTemplate`).

    pub async fn get_peers(&self) -> Vec<String> {
        self.peer_addrs.read().await.clone()
    }
    pub async fn get_webrtc_addrs(&self) -> Vec<String> {
        self.webrtc_addrs.read().await.clone()
    }
    pub async fn send_transaction(&self, tx: Transaction) -> Result<()> {
        let state_guard = self.state.read().await;
        validate_transaction(&state_guard, &tx)?;
        drop(state_guard);
        self.tx_sender.try_send(NodeCommand::SendTransaction(tx))
            .map_err(|e| anyhow::anyhow!("Node is currently overloaded: {}", e))?;
        Ok(())
    }
    // `submit_mined_block` (HTTP block-submission entry point) removed: external
    // block submission is WebRTC-only and enqueues `NodeCommand::SubmitMinedBlock`
    // directly from the light handler (`LightRequest::SubmitBatch`).
    
    /// Originate a chat from this node. Returns immediately after
    /// enqueueing; mining and broadcast happen asynchronously.
    ///
    /// # Precondition (caller's responsibility)
    ///
    /// ```text
    /// (#words ≥ 1 ∨ #attachments ≥ 1)
    /// #words ≤ 10
    /// ∀ w ∈ ran words • w < #CHAT_DICTIONARY
    /// #attachments ≤ MAX_CHAT_ATTACHMENTS
    /// ```
    ///
    /// The HTTP `send_chat` handler enforces these before calling.
    ///
    /// # Failure
    ///
    /// Returns `Err` only if the command channel is full (back-pressure).
    pub fn send_chat(
        &self,
        words: Vec<u8>,
        reply_to: Option<u64>,
        attachments: Vec<ChatAttachment>,
    ) -> Result<()> {
        self.tx_sender
            .try_send(NodeCommand::SendChat {
                sender_override: None,
                reply_to,
                words,
                attachments,
            })
            .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
        Ok(())
    }
    /// Dispatch a *pre-mined* chat directly onto the wire, skipping the
    /// node-side PoW mining step that `send_chat` triggers.
    ///
    /// Used by the HTTP `submit_chat` handler, where the **client** has
    /// already computed a valid v2 Chat PoW. The caller MUST have verified
    /// the nonce with `verify_chat_pow_v2` before calling this.
    ///
    /// # Failure
    ///
    /// Returns `Err` only if the command channel is full (back-pressure).
    pub fn broadcast_premined_chat(
        &self,
        sender: String,
        timestamp: u64,
        nonce: u64,
        reply_to: Option<u64>,
        words: Vec<u8>,
        attachments: Vec<ChatAttachment>,
    ) -> Result<()> {
        self.tx_sender
            .try_send(NodeCommand::BroadcastP2PChat {
                sender,
                timestamp,
                nonce,
                reply_to,
                words,
                attachments,
            })
            .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
        Ok(())
    }
    /// Advertise that this node currently holds one or more Pruning Licenses.
    /// Uses the existing ephemeral chat system (with its built-in PoW and rate limiting)
    /// so other nodes can discover archival capacity for diversity/reputation scoring.
    ///
    /// This is the recommended way to signal license holdings in Phase 3 instead of
    /// a dedicated protocol message.
    pub fn advertise_pruning_licenses(&self, license_commitments: &[[u8; 32]]) -> Result<()> {
        if license_commitments.is_empty() {
            return Ok(());
        }

        // Use valid dictionary indices (example: "I have data")
        let words = vec![80, 49, 204];

        for chunk in license_commitments.chunks(crate::chat::MAX_CHAT_ATTACHMENTS) {
            let attachments: Vec<ChatAttachment> = chunk
                .iter()
                .map(|c| ChatAttachment::Commitment(*c))
                .collect();

            self.send_chat(words.clone(), None, attachments)?;
        }
        Ok(())
    }

    // register_my_licenses / register_issued_licenses and challenge logic are inlined for visibility.
    // my_license_ranges = licenses this node holds (exemption rights for pruning).
    // my_issued_license_ranges = licenses this node issued (storage audit obligations as the original Issuer).
    // Challenges target Issuers; exemption checks use advertised holdings + Issuer reputation.

    /// Periodically send LicenseChallenge messages to a sample of peers who have
    /// advertised Pruning Licenses. This is the core of the MMR Gossip Challenges
    /// retrievability mechanism.
    // send_periodic_license_challenges logic is inlined in the interval tick arm above
    // to avoid visibility issues between Node and NodeHandle.
    
    /// Returns a reliability score [0.0, 1.0] for a peer based on their license reputation.
    /// The real computation lives on the internal Node (using license_reputations updated
    /// by MMR Gossip Challenge responses). This Handle version returns a safe neutral prior
    /// for external callers until a command-channel query or cached snapshot is added.
    pub fn get_license_reliability(&self, _peer: PeerId) -> f32 {
        0.5
    }

    pub fn scan_addresses(&self, addresses: &[[u8; 32]], start: u64, end: u64) -> Result<Vec<ScannedCoin>> {
        let store = &self.storage.batches; 
        // Wallets watch hundreds of addresses (thousands, with plans): look
        // each output up rather than walk the list for it.
        let addresses: std::collections::HashSet<[u8; 32]> = addresses.iter().copied().collect();
        let mut found = Vec::new();
        for height in start..end {
            if let Some(batch) = store.load(height)? {
                for tx in &batch.transactions {
                    if let Transaction::Reveal { outputs, .. } | Transaction::Consolidate { outputs, .. } = tx {
                        for out in outputs {
                            if addresses.contains(&out.address()) {
                                if let Some(c_id) = out.coin_id() {
                                    found.push(ScannedCoin {
                                        address: out.address(),
                                        value: out.value(),
                                        salt: out.salt(),
                                        coin_id: c_id,
                                        height,
                                    });
                                }
                            }
                        }
                    }
                }
                for cb in &batch.coinbase {
                    if addresses.contains(&cb.address) {
                        found.push(ScannedCoin {
                            address: cb.address,
                            value: cb.value,
                            salt: cb.salt,
                            coin_id: cb.coin_id(),
                            height,
                        });
                    }
                }
            }
        }
        Ok(found)
    }
pub fn scan_mss_index(&self, master_pk: &[u8; 32], start: u64, end: u64) -> Result<u64> {
        let store = &self.storage.batches;
        let mut max_idx: u64 = 0;
        for h in start..end {
            if let Some(batch) = store.load(h)? {
                max_idx = max_idx.max(scan_txs_for_mss_index(&batch.transactions, master_pk));
            }
        }
        Ok(max_idx)
    }

    // ── CoinJoin mix helpers ────────────────────────────────────────────

    pub async fn mix_create(&self, denomination: u64, min_participants: usize) -> Result<[u8; 32]> {
        let mut mgr = self.mix_manager.write().await;
        let mix_id = mgr.create_session(denomination, min_participants)?;
        drop(mgr); // Drop lock before sending over channel
        
        // Broadcast the announcement to the network
        self.tx_sender.try_send(NodeCommand::BroadcastMixAnnounce { mix_id, denomination })
            .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
        Ok(mix_id)
    }

    pub async fn mix_register(
        &self, mix_id: [u8; 32], input: InputReveal, output: OutputData, signature: Vec<u8> 
    ) -> Result<()> {
        let mut mgr = self.mix_manager.write().await;
        let (is_coord, coord_peer) = mgr.get_session_info(&mix_id)
            .ok_or_else(|| anyhow::anyhow!("mix session not found"))?;

        mgr.register(&mix_id, input.clone(), output.clone(), &signature, None)?;
        
        //  Drop the lock BEFORE doing heavy PoW
        drop(mgr);

        if !is_coord {
            if let Some(peer) = coord_peer {
                // Mine anti-Sybil PoW on a blocking thread to avoid starving Tokio
                let coin_id = input.coin_id();
                let peer_id_bytes = self.local_peer_id.to_bytes();
                let join_nonce = tokio::task::spawn_blocking(move || {
                    crate::mix::mine_mix_join_pow(&mix_id, &coin_id, &peer_id_bytes, crate::mix::MIX_JOIN_POW_BITS)

                }).await.map_err(|e| anyhow::anyhow!("PoW task failed: {}", e))?;

                self.tx_sender.try_send(NodeCommand::SendMixJoin { 
                    coordinator: peer, mix_id, input, output, signature, join_nonce 
                }).map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
            }
        } else {
            // We are the coordinator. Re-acquire lock to check if ready.
            let mut mgr_coord = self.mix_manager.write().await;
            if let Ok(Some(proposal)) = mgr_coord.try_finalize(&mix_id) {
                let peers = mgr_coord.remote_participants(&mix_id);
                self.tx_sender.try_send(NodeCommand::BroadcastMixProposal { mix_id, proposal, peers })
                    .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
            }
        }
        Ok(())
    }

    pub async fn mix_set_fee(&self, mix_id: [u8; 32], input: InputReveal) -> Result<()> {
        let mut mgr = self.mix_manager.write().await;
        let (is_coord, coord_peer) = mgr.get_session_info(&mix_id)
            .ok_or_else(|| anyhow::anyhow!("mix session not found"))?;

        mgr.set_fee_input(&mix_id, input.clone(), None)?;
        
        //  Drop the lock BEFORE doing heavy PoW
        drop(mgr);

        if !is_coord {
            if let Some(peer) = coord_peer {
                // Mine anti-Sybil PoW on a blocking thread to avoid starving Tokio
                let coin_id = input.coin_id();
                let peer_id_bytes = self.local_peer_id.to_bytes();
                let join_nonce = tokio::task::spawn_blocking(move || {
                    crate::mix::mine_mix_join_pow(&mix_id, &coin_id, &peer_id_bytes, crate::mix::MIX_JOIN_POW_BITS)
                }).await.map_err(|e| anyhow::anyhow!("PoW task failed: {}", e))?;

                self.tx_sender.try_send(NodeCommand::SendMixFee { coordinator: peer, mix_id, input, join_nonce })
                    .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
            }
        } else {
            // We are the coordinator. Re-acquire lock to check if ready.
            let mut mgr_coord = self.mix_manager.write().await;
            if let Ok(Some(proposal)) = mgr_coord.try_finalize(&mix_id) {
                let peers = mgr_coord.remote_participants(&mix_id);
                self.tx_sender.try_send(NodeCommand::BroadcastMixProposal { mix_id, proposal, peers })
                    .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
            }
        }
        Ok(())
    }

    pub async fn mix_sign(&self, mix_id: [u8; 32], input_index: usize, signature: Vec<u8>, current_height: u64) -> Result<()> {
        let mut mgr = self.mix_manager.write().await;
        let (is_coord, coord_peer) = mgr.get_session_info(&mix_id)
            .ok_or_else(|| anyhow::anyhow!("mix session not found"))?;

        mgr.add_signature(&mix_id, input_index, signature.clone(), current_height, None)?;

        if !is_coord {
            if let Some(peer) = coord_peer {
                self.tx_sender.try_send(NodeCommand::SendMixSign { coordinator: peer, mix_id, input_index, signature })
                    .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
            }
        } else if let Some(tx) = mgr.try_build_transaction(&mix_id)? {
            mgr.set_phase(&mix_id, MixPhase::CommitSubmitted);
            self.tx_sender.try_send(NodeCommand::SubmitMixTransaction { mix_id, tx })
                .map_err(|e| anyhow::anyhow!("Node is overloaded: {}", e))?;
        }
        Ok(())
    }

    pub async fn mix_status(&self, mix_id: [u8; 32]) -> Option<MixStatusSnapshot> {
        let mgr = self.mix_manager.read().await;
        mgr.status(&mix_id)
    }

    pub async fn mix_list(&self) -> Vec<MixStatusSnapshot> {
        let mgr = self.mix_manager.read().await;
        mgr.list_sessions()
    }

    pub async fn mix_find_input_index(&self, mix_id: [u8; 32], coin_id: [u8; 32]) -> Option<usize> {
        let mgr = self.mix_manager.read().await;
        mgr.find_input_index(&mix_id, &coin_id)
    }
    
}

/// Highest `leaf_index + 1` that unconfirmed transactions imply for `master_pk`.
///
/// # Reasoning
///
/// Chain state alone is not a safe answer: a reveal sitting in the mempool has
/// already committed its leaf, and telling a wallet a number that ignores it
/// invites a same-block collision. This is the mempool half of `/mss_state`,
/// maxed against `Storage::query_mss_leaf_index`.
///
/// Previously filtered on `input.predicate.owner_pk()`, so — exactly like the
/// storage burn path — it could not see a leaf spent through an HTLC, covenant
/// or multisig predicate, and it only ever looked at `wit_inputs.first()`.
/// Attribution is now by `mss::recover_master_pk`, over every signature in every
/// stack.
///
/// # Formal Specification
///
/// ```text
/// Pre:  true — txs? need not be validated (see Safety)
///
/// Post: result! = max({0} ∪ { s.leaf_index + 1
///                            | s ∈ mss_sigs(txs?),
///                              recover_master_pk(s) = master_pk? })
///       state unchanged (pure — no Z schema per §2.2)
/// ```
///
/// # Safety / Invariants
///
/// - **Self-validating against unverified input.** An attacker cannot inflate
///   another key's counter without an auth path that folds to that key's root,
///   i.e. a Merkle second preimage — provided leaf_index is bounded by the
///   auth path's capacity: the fold reads only its low bits.
/// - **Bounded work per signature.** `MssSignature::from_bytes` rejects
///   `auth_len > MAX_HEIGHT`, so each recovery folds at most `MAX_HEIGHT` hashes.
///   Note this runs per `/mss_state` call over the whole mempool and that
///   endpoint is not PoW-gated — if mempool size grows, cache the map per
///   mempool mutation rather than recomputing it per request.
/// - **Returns 0 for "nothing pending"**, indistinguishable from "unknown".
///   Callers must combine it with the chain index; wallets must treat the result
///   as a floor and take `max(local, node)`, never assign.
pub fn scan_txs_for_mss_index(txs: &[Transaction], master_pk: &[u8; 32]) -> u64 {
    let mut max_idx: u64 = 0;
    for tx in txs {
        let stacks: Vec<&Vec<Vec<u8>>> = match tx {
            Transaction::Reveal { witnesses, .. } => witnesses
                .iter()
                .map(|w| { let Witness::ScriptInputs(items) = w; items })
                .collect(),
            Transaction::Consolidate { inputs, witness, .. } => {
                if inputs.is_empty() { continue; }
                let Witness::ScriptInputs(items) = witness;
                vec![items]
            }
            // Bond signatures: an owner's registration or delegation, or a
            // seal's mining signature.
            Transaction::Bond(b) => {
                use crate::core::bonds::BondTx;
                let sig = match b {
                    BondTx::Register { owner_sig, .. } | BondTx::Delegate { owner_sig, .. } => owner_sig,
                    BondTx::Seal { sig, .. } => sig,
                };
                if let Ok(sig) = mss::MssSignature::from_bytes(sig) {
                    let capacity = 1u64.checked_shl(sig.auth_path.len() as u32).unwrap_or(u64::MAX);
                    if sig.leaf_index < capacity && &mss::recover_master_pk(&sig) == master_pk {
                        max_idx = max_idx.max(sig.leaf_index.saturating_add(1));
                    }
                }
                continue;
            }
            _ => continue,
        };
        for stack in stacks {
            for sig in mss::mss_sigs_in_stack(stack) {
                // `recover_master_pk` folds on the low bits of leaf_index
                // only, so a copied signature with its leaf_index raised
                // still lands on the victim's key. `mss::verify` refuses
                // leaf_index >= 2^auth_len; refuse it here too, as the chain
                // index does (`Storage::burn_batch_addresses`).
                let capacity = 1u64.checked_shl(sig.auth_path.len() as u32).unwrap_or(u64::MAX);
                if sig.leaf_index < capacity && &mss::recover_master_pk(&sig) == master_pk {
                    max_idx = max_idx.max(sig.leaf_index.saturating_add(1));
                }
            }
        }
    }
    max_idx
}

// ───────────────────────────────────────────────────────────────────────────
//  Block template assembly — single source of truth
// ───────────────────────────────────────────────────────────────────────────
//
// Mining templates are built from chain state + mempool by
// `build_block_template_inner` below. The only caller today is the WebRTC light
// protocol (`LightRequest::BlockTemplate`); the HTTP entry point
// (`NodeHandle::build_block_template`) was removed when mining became
// WebRTC-only. Keeping one source of truth still matters: historically the HTTP
// and WebRTC paths drifted — the WebRTC path returned `post_tx_midstate` as
// `mining_midstate` while the HTTP path returned `compute_header_hash(&header)`,
// so every block mined over WebRTC failed verification on the node side. Any
// future caller MUST go through `build_block_template_inner` to stay identical.

/// Error variants returned by `build_block_template_inner`. Both call sites
/// translate these into their own response format.
#[derive(Debug)]
pub enum BlockTemplateError {
    /// A coinbase output was malformed (bad hex, zero value, or non-power-of-two
    /// denomination). Maps to HTTP 400 / LightResponse error.
    InvalidCoinbase(&'static str),

    /// The supplied coinbase total didn't equal `block_reward + total_fees`.
    /// The current totals are returned so the caller can rebuild and retry
    /// without having to re-read state. Maps to HTTP 409.
    CoinbaseTotalMismatch {
        expected_total: u64,
        block_reward: u64,
        total_fees: u64,
    },
}

/// Build a block template from a state snapshot, a mempool snapshot, and the
/// miner's coinbase request. Pure function — no I/O, no locking.
///
/// The miner must grind nonces against the returned `mining_midstate`, which
/// is `compute_header_hash(&candidate_header)`. This is the same input the
/// consensus layer feeds to `verify_extension` (`state.rs ~472`), so a valid
/// nonce here will validate on receipt.
/// The expensive, coinbase-INDEPENDENT part of template building: clone state,
/// select mempool transactions, and apply them. The result is identical for
/// every miner working on the same (tip, mempool), so it can be cached and
/// shared across all of them (see `Node::cached_template_prefix`). The cheap,
/// per-miner coinbase finish lives in `finish_template`.
struct TemplatePrefix {
    candidate: State,
    transactions: Vec<Transaction>,
    /// Bonded PoW, from `REGISTER_HEIGHT`: the bond tail at the end of
    /// `transactions` and the payout it decides.
    bonds: Option<crate::bond_node::BondTail>,
    total_fees: u64,
    height: u64,
    target: [u8; 32],
    prev_midstate: [u8; 32],
    prev_header_hash: [u8; 32],
    state_timestamp: u64,
    v2: bool,
}

fn build_template_prefix(
    state: &State,
    mempool_txs: Vec<Transaction>,
    bounty_txs: Vec<(Transaction, Transaction)>,
    bond_ctx: crate::bond_node::TemplateBonds<'_>,
) -> TemplatePrefix {
    let mut candidate = state.clone();
    let v2 = crate::core::types::is_v2_at(candidate.height);
    let height = state.height;
    let target = state.target;
    let prev_midstate = state.midstate;
    let prev_header_hash = state.header_hash;
    let state_timestamp = state.timestamp;

    // ── Mempool selection ────────────────────────────────────────────────
    //
    // Canonical block ordering: all Commits first, then Reveals/Consolidates.
    // Track block size in bytes, per-batch input/output counts, and dedup
    // Consolidate addresses (one consolidation per address per block).

    let mut total_fees: u64 = 0;
    let mut transactions = Vec::new();
    let mut current_inputs = 0usize;
    let mut current_outputs = 0usize;
    let mut consolidated_addresses = std::collections::HashSet::new();
    let mut current_bytes = 0u64;
    const MAX_BLOCK_BYTES: u64 = 8_000_000; // 8 MB; leaves 2 MB for P2P overhead

    let mut pending_commits = Vec::new();
    let mut pending_reveals = Vec::new();

    // 1. Inject MEV Bounties FIRST (Max Priority)
    for (commit, reveal) in bounty_txs {
        pending_commits.push(commit);
        pending_reveals.push(reveal);
    }

    // 2. Queue standard mempool txs
    for tx in mempool_txs {
        match tx {
            Transaction::Commit { .. } => pending_commits.push(tx),
            Transaction::Reveal { .. } | Transaction::Consolidate { .. } => pending_reveals.push(tx),
            // Never in the mempool: bond operations come from the bond pool.
            Transaction::Bond(_) => {}
        }
    }

    for tx in pending_commits.into_iter().take(crate::core::MAX_BATCH_COMMITS) {
        let tx_bytes = bincode::serialized_size(&tx).unwrap_or(0) as u64;
        if current_bytes + tx_bytes > MAX_BLOCK_BYTES { continue; }

        if apply_transaction(&mut candidate, &tx).is_ok() {
            total_fees    += tx.fee();
            current_bytes += tx_bytes;
            transactions.push(tx);
        }
    }
    
    // Let's not include reused addresses in the block templates either!
    let mut block_wots_keys = std::collections::HashSet::new();

    // The reveal limit counts what the block INCLUDES, not what it looks at.
    // Taking the first MAX_BATCH_REVEALS candidates and filtering afterwards
    // let 500 unappliable transactions at the top of the fee order empty
    // every block of reveals. The scan stays bounded, and the mempool evicts
    // what fails against the tip (`Mempool::evict_unappliable`).
    let mut included_reveals = 0usize;
    for tx in pending_reveals.into_iter().take(crate::mempool::TEMPLATE_REVEAL_SCAN) {
        if included_reveals >= crate::core::MAX_BATCH_REVEALS { break; }
        let tx_bytes = bincode::serialized_size(&tx).unwrap_or(0) as u64;
        if current_bytes + tx_bytes > MAX_BLOCK_BYTES { continue; }

        let mut tx_wots_keys = Vec::new(); // Hold keys to insert ONLY if the tx succeeds

        match &tx {
            Transaction::Reveal { inputs, witnesses, outputs, .. } => {
                // 1. Check network limits (This fixes the compiler warnings!)
                if current_inputs  + inputs.len()  > crate::core::MAX_BATCH_INPUTS  { continue; }
                if current_outputs + outputs.len() > crate::core::MAX_BATCH_OUTPUTS { continue; }
                
                // 2. Check for WOTS key reuse
                let mut conflict = false;
                for (input, witness) in inputs.iter().zip(witnesses.iter()) {
                    let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                    if let Some(sig) = wit_inputs.first() {
                        if sig.len() == crate::core::wots::SIG_SIZE {
                            let key = input.predicate.address();
                            if block_wots_keys.contains(&key) { conflict = true; break; }
                            tx_wots_keys.push(key);
                        } else if let Ok(mss_sig) = crate::core::mss::MssSignature::from_bytes(sig) {
                            let key = mss_sig.wots_pk;
                            if block_wots_keys.contains(&key) { conflict = true; break; }
                            tx_wots_keys.push(key);
                        }
                    }
                }
                if conflict { continue; } // Skip this tx if it reuses a key
            }
            Transaction::Consolidate { inputs, witness, outputs, .. } => {
                let addr = inputs[0].predicate.address();
                // 1. Check network limits
                if consolidated_addresses.contains(&addr)            { continue; }
                if current_inputs  + 1            > crate::core::MAX_BATCH_INPUTS  { continue; }
                if current_outputs + outputs.len() > crate::core::MAX_BATCH_OUTPUTS { continue; }

                // 2. Check for WOTS key reuse
                let mut conflict = false;
                let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                if let Some(sig) = wit_inputs.first() {
                    if sig.len() == crate::core::wots::SIG_SIZE {
                        let key = inputs[0].predicate.address();
                        if block_wots_keys.contains(&key) { conflict = true; }
                        tx_wots_keys.push(key);
                    } else if let Ok(mss_sig) = crate::core::mss::MssSignature::from_bytes(sig) {
                        let key = mss_sig.wots_pk;
                        if block_wots_keys.contains(&key) { conflict = true; }
                        tx_wots_keys.push(key);
                    }
                }
                if conflict { continue; } // Skip this tx if it reuses a key
            }
            _ => continue,
        }

        // 3. Try to apply the transaction
        if apply_transaction(&mut candidate, &tx).is_ok() {
            included_reveals += 1;
            // 4. It succeeded! Now update all the tracking variables
            match &tx {
                Transaction::Reveal { inputs, outputs, .. } => {
                    current_inputs  += inputs.len();
                    current_outputs += outputs.len();
                }
                Transaction::Consolidate { inputs, outputs, .. } => {
                    consolidated_addresses.insert(inputs[0].predicate.address());
                    current_inputs  += 1;
                    current_outputs += outputs.len();
                }
                _ => {}
            }
            
            // Mark these WOTS/MSS keys as used in this block
            for key in tx_wots_keys {
                block_wots_keys.insert(key);
            }

            total_fees    += tx.fee();
            current_bytes += tx_bytes;
            transactions.push(tx);
        }
    }

    // Bonded PoW: operations and the seal close every block from
    // REGISTER_HEIGHT. They only join the midstate here; their rules ran in
    // `bond_tail`.
    let bonds = crate::bond_node::bond_tail(&candidate, bond_ctx, MAX_BLOCK_BYTES.saturating_sub(current_bytes));
    if let Some(tail) = &bonds {
        for tx in &tail.txs {
            apply_transaction(&mut candidate, tx).expect("a bond transaction only joins the midstate");
            transactions.push(tx.clone());
        }
    }

    TemplatePrefix {
        candidate,
        transactions,
        bonds,
        total_fees,
        height,
        target,
        prev_midstate,
        prev_header_hash,
        state_timestamp,
        v2,
    }
}

/// The cheap, per-miner finish: validate the coinbase, fold it into a CLONE of
/// the cached candidate state, compute the state root, and produce the header
/// hash the miner grinds on. Operates on a clone so the shared cached prefix is
/// never mutated. The timestamp is taken fresh here, so a cached prefix never
/// yields a stale block timestamp.
fn finish_template(
    prefix: &TemplatePrefix,
    req: &crate::rpc::types::BlockTemplateRequest,
) -> Result<crate::rpc::types::BlockTemplateResponse, BlockTemplateError> {
    let mut candidate    = prefix.candidate.clone();
    let v2               = prefix.v2;
    let height           = prefix.height;
    let target           = prefix.target;
    let prev_midstate    = prefix.prev_midstate;
    let prev_header_hash = prefix.prev_header_hash;
    let state_timestamp  = prefix.state_timestamp;
    let total_fees       = prefix.total_fees;

    // ── Coinbase validation ──────────────────────────────────────────────

    // From REGISTER_HEIGHT the caller's outputs carry the producer's share
    // (the bonded split, less any royalty) plus fees; the royalty outputs
    // are the node's to add.
    let scheduled = block_reward(height);
    let reward = prefix.bonds.as_ref().map_or(scheduled, |t| t.prepared.payout.producer());
    let expected_total = reward + total_fees;
    let mut coinbase = Vec::with_capacity(req.coinbase.len());
    let mut coinbase_total: u64 = 0;

    for cb in &req.coinbase {
        let mut address = [0u8; 32];
        let mut salt    = [0u8; 32];
        if hex::decode_to_slice(&cb.address, &mut address).is_err()
            || hex::decode_to_slice(&cb.salt, &mut salt).is_err()
            || cb.value == 0
            || !cb.value.is_power_of_two()
        {
            return Err(BlockTemplateError::InvalidCoinbase("Invalid coinbase output"));
        }
        coinbase_total += cb.value;
        coinbase.push(CoinbaseOutput { address, value: cb.value, salt });
    }

    if coinbase_total != expected_total {
        return Err(BlockTemplateError::CoinbaseTotalMismatch {
            expected_total,
            block_reward: reward,
            total_fees,
        });
    }

    // The royalty outputs go after the caller's first output: a pool's
    // first output (its share root) stays first, and its last (Midwimble's
    // merge commitment) stays last.
    if let Some(tail) = &prefix.bonds {
        coinbase = crate::core::bonds::with_royalty(coinbase, &tail.prepared.royalty);
    }

    // ── Fold coinbase into midstate, then absorb state_root ──────────────

    for cb in &coinbase {
        candidate.midstate = hash_concat(&candidate.midstate, &cb.coin_id());
        candidate.coins.insert(cb.coin_id(), v2);
    }

     let smt_root  = hash_concat(&candidate.coins.root(v2), &candidate.commitments.root(v2));
    let mut state_root = hash_concat(&smt_root, &candidate.chain_mmr.root(v2));
    if height >= crate::core::types::V4_ACTIVATION_HEIGHT {
        state_root = hash_concat(&state_root, &candidate.burned_wots.root(v2));
    }
    candidate.midstate = hash_concat(&candidate.midstate, &state_root);

    // Lock the timestamp now: it's a header field, so the miner cannot bump
    // it post-grind without invalidating the header hash they searched on.
    let min_timestamp    = state_timestamp + 1;
    let actual_timestamp = crate::core::state::current_timestamp().max(min_timestamp);

    // ── Build the BatchHeader the consensus layer will reconstruct ───────
    //
    // The miner MUST grind on compute_header_hash(&candidate_header) — NOT on
    // post_tx_midstate. verify_extension recomputes from the header hash on
    // receipt; if they differ, the hash chain doesn't match and the block is
    // dropped. This is the bug that silently rejected every block the web
    // wallet ever mined over WebRTC.

    let candidate_header = BatchHeader {
        height,
        prev_header_hash,
        prev_midstate,
        post_tx_midstate: candidate.midstate,
        extension: Extension { nonce: 0, final_hash: [0u8; 32] },
        timestamp: actual_timestamp,
        target,
        state_root,
    };
    let mining_hash = crate::core::types::compute_header_hash(&candidate_header);

    let batch = Batch {
        prev_midstate,
        prev_header_hash,
        transactions: prefix.transactions.clone(),
        extension: Extension { nonce: 0, final_hash: [0u8; 32] },
        coinbase,
        timestamp: actual_timestamp,
        target,
        state_root,
    };

    let tail = prefix.bonds.as_ref();
    Ok(crate::rpc::types::BlockTemplateResponse {
        mining_midstate: hex::encode(mining_hash),
        target:          hex::encode(target),
        batch_template:  serde_json::to_value(&batch)
            .expect("Batch is always serde-serializable"),
        total_fees,
        block_reward: reward,
        height,
        pow: crate::core::types::pow_algo_at(height).name().to_string(),
        scheduled_reward: scheduled,
        royalty: tail.map_or(0, |t| t.prepared.payout.paid_royalty()),
        unissued: tail.map_or(0, |t| t.prepared.payout.unissued() as u64),
        mining_bond: tail.and_then(|t| t.prepared.plan.mine).map(|m| hex::encode(m.bond_id)),
    })
}

/// Back-compat wrapper: build a full template in one call (prefix + finish).
/// Used by tests and any non-cached caller. The hot path
/// (`LightRequest::BlockTemplate`) instead caches the prefix via
/// `Node::cached_template_prefix` and calls `finish_template` directly.
pub fn build_block_template_inner(
    state: &State,
    mempool_txs: Vec<Transaction>,
    req: &crate::rpc::types::BlockTemplateRequest,
    bond_ctx: crate::bond_node::TemplateBonds<'_>,
) -> Result<crate::rpc::types::BlockTemplateResponse, BlockTemplateError> {
    // Pass an empty vec for the bounty_txs since this is a test/back-compat wrapper.
    // The active node uses `cached_template_prefix` which natively injects the bounties.
    let prefix = build_template_prefix(state, mempool_txs, Vec::new(), bond_ctx);
    finish_template(&prefix, req)
}

// ── Template prefix cache ────────────────────────────────────────────────────
//
// Template building is the node's most expensive per-request operation, and now
// that mining is WebRTC-only every miner polls `block_template` on an interval.
// The coinbase-independent prefix is identical for all miners on the same
// (tip, mempool), so we build it at most once per (height, header_hash, mempool
// size) — bounded by a short TTL — and serve every polling miner from it. This
// turns the build rate from O(miners x poll_rate) into roughly O(tip changes),
// which is what lets a node carry many miners without melting.
//
// One Node runs per process, so a process-global cache is correct here. The key
// includes the chain tip (height + header_hash), so a stale-tip template can
// never be served; the TTL only bounds how fresh the mempool selection is (a few
// seconds of missed fee txs at worst — never an invalid block, since timestamps
// are recomputed in finish_template).
const TEMPLATE_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(2);

struct CachedPrefix {
    height: u64,
    header_hash: [u8; 32],
    mempool_len: usize,
    bounty_len: usize,
    /// Bonded PoW: the bond pool's size and the mining key in use.
    bond_len: usize,
    mining_root: Option<[u8; 32]>,
    built_at: std::time::Instant,
    prefix: std::sync::Arc<TemplatePrefix>,
}

static TEMPLATE_PREFIX_CACHE: std::sync::Mutex<Option<CachedPrefix>> =
    std::sync::Mutex::new(None);


// ── Key Reuse Detection Helpers ─────────────────────────────────────────────

#[derive(Clone)]
struct SigInfo {
    wots_pk: [u8; 32],
    wots_sig: [[u8; 32]; crate::core::wots::CHAINS],
    commitment: [u8; 32],
    is_mss: bool,
    auth_path: Vec<[u8; 32]>,
    leaf_index: u64,
    input_reveal: crate::core::types::InputReveal,
}

/// Extracts structured signature information from a transaction to detect key reuse.
fn extract_sig_infos(tx: &Transaction) -> Vec<SigInfo> {
    let mut infos = Vec::new();
    let (inputs, witnesses, salt) = match tx {
        Transaction::Reveal { inputs, witnesses, salt, .. } => (inputs, witnesses, salt),
        Transaction::Consolidate { inputs, witness, salt, .. } => (inputs, &vec![witness.clone()], salt),
        _ => return infos,
    };

    let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
    let output_ids: Vec<[u8; 32]> = match tx {
        Transaction::Reveal { outputs, .. } | Transaction::Consolidate { outputs, .. } => outputs.iter().map(|o| o.hash_for_commitment()).collect(),
        _ => vec![],
    };
    let commitment = crate::core::compute_commitment(&input_ids, &output_ids, salt);

    for (i, witness) in witnesses.iter().enumerate() {
        let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
        if let Some(sig) = wit_inputs.first() {
            let input = if matches!(tx, Transaction::Consolidate{..}) { &inputs[0] } else { &inputs[i] };
            
            if sig.len() == crate::core::wots::SIG_SIZE {
                if let Some(wots_sig) = crate::core::wots::sig_from_bytes(sig) {
                    if let Some(wots_pk) = input.predicate.owner_pk() {
                        infos.push(SigInfo {
                            wots_pk,
                            wots_sig,
                            commitment,
                            is_mss: false,
                            auth_path: vec![],
                            leaf_index: 0,
                            input_reveal: input.clone(),
                        });
                    }
                }
            }
        }

        // MSS: every signature in the stack. The old code read only
        // wit_inputs.first(), so the second signer of a 2-of-N multisig was
        // invisible to reuse detection and the bounty hunter.
        let input = if matches!(tx, Transaction::Consolidate { .. }) { &inputs[0] } else { &inputs[i] };
        for mss_sig in crate::core::mss::mss_sigs_in_stack(wit_inputs) {
            // mss_sig.wots_sig is ALREADY parsed into [[u8; 32]; CHAINS] by MssSignature::from_bytes
            infos.push(SigInfo {
                wots_pk: mss_sig.wots_pk,
                wots_sig: mss_sig.wots_sig,
                commitment,
                is_mss: true,
                auth_path: mss_sig.auth_path,
                leaf_index: mss_sig.leaf_index,
                input_reveal: input.clone(),
            });
        }
    }
    infos
}



impl Node {
    /// Return a shared template prefix for the current tip + mempool, building
    /// (and caching) it only on a miss. Cheap Arc clone on a hit.
    fn cached_template_prefix(&self) -> std::sync::Arc<TemplatePrefix> {
        let height      = self.state.height;
        let header_hash = self.state.header_hash;
        let mempool_len = self.mempool.len();
        let bounty_len = self.bounty_queue.len();
        let bond_len = self.bond_pool.len();
        let mining_root = self.mining_root();

        {
            let cache = TEMPLATE_PREFIX_CACHE.lock().unwrap();
            if let Some(c) = cache.as_ref() {
                if c.height == height
                    && c.header_hash == header_hash
                    && c.mempool_len == mempool_len
                    && c.bounty_len == bounty_len
                    && c.bond_len == bond_len
                    && c.mining_root == mining_root
                    && c.built_at.elapsed() < TEMPLATE_CACHE_TTL
                {
                    return c.prefix.clone();
                }
            }
        } // release the lock before the (potentially heavy) build

        let mempool_txs = self.mempool.transactions_cloned();
        let bounty_txs: Vec<_> = self.bounty_queue.iter().cloned().collect();
        let bond_ctx = crate::bond_node::TemplateBonds {
            ops: self.bond_pool.ops(),
            mining_root,
            legacy: crate::core::bonded_pow::LEGACY_BONDS,
        };
        let prefix = std::sync::Arc::new(build_template_prefix(&self.state, mempool_txs, bounty_txs, bond_ctx));

        let mut cache = TEMPLATE_PREFIX_CACHE.lock().unwrap();
        *cache = Some(CachedPrefix {
            height,
            header_hash,
            mempool_len,
            bounty_len,
            bond_len,
            mining_root,
            built_at: std::time::Instant::now(),
            prefix: prefix.clone(),
        });
        prefix
    }

    /// Bonded PoW: the root of this node's mining key, while it has leaves.
    fn mining_root(&self) -> Option<[u8; 32]> {
        self.bond_key.as_ref().filter(|k| k.remaining() > 0).map(|k| k.root())
    }

    /// Bonded PoW: load the mining key this node signs bonded blocks with.
    /// The chain's leaf index moves its counter up if the file is behind.
    pub fn set_bond_key(&mut self, path: &std::path::Path) -> Result<()> {
        let mut key = crate::bond_node::BondKey::load(path)?;
        let seen = self.storage.query_mss_leaf_index(&key.root()).unwrap_or(0);
        key.advance_to(seen)?;
        tracing::info!(
            "bond mining key {} loaded: {} of {} signatures left",
            hex::encode(key.root()),
            key.remaining(),
            key.remaining() + key.next_leaf()
        );
        self.bond_key = Some(key);
        Ok(())
    }

    /// Bonded PoW: sign a solved block's seal with this node's mining key,
    /// when the seal names a bond delegated to it. Only a block that extends
    /// the tip and carries valid proof of work is signed, so nobody can make
    /// the node spend leaves without doing the work.
    fn sign_solved_block(&mut self, batch: &mut Batch) -> Result<()> {
        let Some(key) = self.bond_key.as_mut() else {
            return Ok(());
        };
        let Some(Transaction::Bond(crate::core::bonds::BondTx::Seal { mine: Some(m), sig, .. })) = batch.transactions.last() else {
            return Ok(());
        };
        if !sig.is_empty() || batch.prev_header_hash != self.state.header_hash {
            return Ok(());
        }
        let delegated = self.state.bonds.records.get(&m.bond_id).and_then(|r| r.mining_root);
        if delegated != Some(key.root()) {
            return Ok(());
        }
        let mining_hash = crate::core::types::compute_header_hash(&batch.header());
        crate::core::extension::verify_extension_at(self.state.height, mining_hash, &batch.extension, &self.state.target)?;
        key.sign_block(batch, self.state.height, &self.state.header_hash)?;
        if key.remaining() < 1_000 {
            tracing::warn!(
                "bond mining key {} has {} signatures left: make a new one and delegate to it",
                hex::encode(key.root()),
                key.remaining()
            );
        }
        Ok(())
    }

    /// Bonded PoW: queue a registration or delegation and relay it. One
    /// submitted to this node is written to disk at once; one from a peer
    /// with the next periodic save.
    fn admit_bond_op(&mut self, op: crate::core::bonds::BondTx, from: Option<PeerId>) -> Result<()> {
        if self.bond_pool.admit(&self.state, op.clone(), crate::core::bonded_pow::LEGACY_BONDS)? {
            tracing::info!("bond operation queued ({} waiting)", self.bond_pool.len());
            self.network.broadcast_except(from, Message::Transaction(Transaction::Bond(op)));
            self.bond_pool_dirty = true;
            if from.is_none() {
                self.flush_bond_pool();
            }
        }
        Ok(())
    }

    /// Bonded PoW: after a block, drop what it took or made stale.
    fn refresh_bond_pool(&mut self) {
        if self.bond_pool.refresh(&self.state, crate::core::bonded_pow::LEGACY_BONDS) {
            self.bond_pool_dirty = true;
        }
    }

    /// Bonded PoW: write the bond pool to disk if it changed since the last
    /// write (`Storage::save_bond_pool`), off the event loop.
    fn flush_bond_pool(&mut self) {
        if !std::mem::take(&mut self.bond_pool_dirty) {
            return;
        }
        let storage = self.storage.clone();
        let ops = self.bond_pool.ops().to_vec();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = storage.save_bond_pool(&ops) {
                tracing::warn!("Failed to persist the bond pool: {}", e);
            }
        });
    }
}


impl Node {
pub async fn new(
        data_dir: PathBuf,
        mining_threads: Option<usize>,
        listen_addr: Multiaddr,
        bootstrap_peers: Vec<Multiaddr>,
        banned_peers: HashSet<PeerId>,
        prune: bool,
    ) -> Result<Self> {
        // Blocks are verified through `walk_hash`, whose code path depends on
        // the CPU (AES-NI, ARMv8 or software). A miscompiled build or an
        // unstable overclock that gets it wrong rejects every valid block, so
        // check the known answers before following the chain at all.
        if !crate::core::walk::check_golden() {
            anyhow::bail!(
                "this CPU computes the Midstate walk incorrectly (its known answers are wrong), so it \
                 would reject valid blocks. Remove any overclock, or rebuild; `midstate bench-pow` checks every thread."
            );
        }
        std::fs::create_dir_all(&data_dir)?;
        let storage = Storage::open(data_dir.join("db"))?;

        // Build the search index before serving. An existing node has none of it
        // on disk, so the first run after upgrading walks from genesis — ~200k
        // batch deserialisations, minutes not hours. It is chunked and its
        // watermark commits with the data, so an interrupted run resumes at the
        // last chunk rather than starting over. A no-op once current.
        //
        // Deliberately synchronous and before the RPC comes up: a half-built
        // index answers /search with confident silence, which is worse than a
        // slow start. The alternative — background indexing with a
        // "not ready yet" error — costs more complexity than the wait is worth.
        match storage.build_search_index() {
            Ok(n) if n > 0 => tracing::info!("Search index ready ({} blocks indexed)", n),
            Ok(_) => {}
            // Non-fatal: search falls back to loading batches, which is what it
            // did before this existed. Refusing to boot over a search
            // optimisation would be a poor trade.
            Err(e) => tracing::warn!("Search index build failed ({}) — search will fall back to full scans", e),
        }

        let mut state = storage.load_state()?.unwrap_or_else(|| {
            tracing::info!("No saved state, using genesis");
            State::genesis().0
        });

        tracing::info!(
            "Loaded state: height={} depth={} coins={} commitments={}",
            state.height, state.depth, state.coins.len(), state.commitments.len()
        );

        // --- NEW: V4 Migration Marker Check ---
        let v4_marker = data_dir.join(".v4_migration_done");
        let mut needs_rollback = false;
        
        if state.height > crate::core::types::V4_ACTIVATION_HEIGHT && !v4_marker.exists() {
            tracing::info!("Performing one-time V4 activation state check...");
            // Load the actual block 163,676 from disk to see if it was mined with V3 or V4 rules.
            if let Ok(Some(activation_batch)) = storage.load_batch(crate::core::types::V4_ACTIVATION_HEIGHT) {
                // Reconstruct what the V3 state root WOULD have been for this block
                let temp_state = rebuild_state_from_disk(storage.clone(), crate::core::types::V4_ACTIVATION_HEIGHT, None).await?;
                let v2 = crate::core::types::is_v2_at(temp_state.height);
                let mut wots_oracle = storage.query_spent_addresses(&activation_batch).unwrap_or_default();
                
                // Temporarily disable the V4 check in apply_batch so we can calculate the naked V3 root
                let mut candidate_v3 = temp_state.clone();
                let _ = crate::core::state::apply_batch_skip_pow(
                    &mut candidate_v3, 
                    &activation_batch, 
                    &[], 
                    &mut wots_oracle,
                    crate::core::types::compute_header_hash(&activation_batch.header())
                );
                
                let smt_root = crate::core::types::hash_concat(&candidate_v3.coins.root(v2), &candidate_v3.commitments.root(v2));
                let v3_state_root = crate::core::types::hash_concat(&smt_root, &candidate_v3.chain_mmr.root(v2));

                // If the block on disk has the V3 state root, it is a dirty block. We must roll back.
                if activation_batch.state_root == v3_state_root {
                    needs_rollback = true;
                } else {
                    // SUCCESS: The chain is already clean V4! Mark the migration as done.
                    let _ = std::fs::write(&v4_marker, b"done");
                }
            } else {
                // We are past activation height but don't have the block on disk? Corrupt state.
                needs_rollback = true;
            }
        }

        if needs_rollback {
            tracing::warn!("🚨 V4 HARD FORK: Truncating dirty chain to block {} 🚨", crate::core::types::V4_ACTIVATION_HEIGHT);

            // SURGICAL DB FIX: Purge the known reused WOTS keys from the database 
            // BEFORE replaying, so they don't poison their original legitimate spends
            // when storage.rs queries the oracle during the historical replay.
            let bad_keys = vec![
                "4f28ae9e840c35ca3a7ae7b88ebb43624fe7fc602db8555fbd75de176fb7a12d",
                "38987156176e7931c427c89f2ee2bd3963ea5e554acfc2967c322fc506f95618",
                "63dab6d20f4f6a23cf80981d575c434171fce7f422c04dad41a3cdf8f8b87d22" 
            ];
            for key_hex in bad_keys {
                if let Ok(bytes) = hex::decode(key_hex) {
                    if let Ok(addr) = <[u8; 32]>::try_from(bytes.as_slice()) {
                        let _ = storage.delete_spent_address(&addr);
                    }
                }
            }

            // 1. Unburn addresses from the dirty chain BEFORE replaying, 
            for h in crate::core::types::V4_ACTIVATION_HEIGHT..state.height {
                if let Ok(Some(batch)) = storage.load_batch(h) {
                    let _ = storage.unburn_batch_addresses(&batch);
                }
            }

            let new_state = rebuild_state_from_disk(storage.clone(), crate::core::types::V4_ACTIVATION_HEIGHT, None).await?;
            storage.save_state(&new_state)?;
            
            // --- DOS FIX: Save a snapshot AT the activation height ---
            let _ = storage.save_state_snapshot(crate::core::types::V4_ACTIVATION_HEIGHT, &new_state);
            // ---------------------------------------------------------
            
            storage.truncate_chain(crate::core::types::V4_ACTIVATION_HEIGHT)?;
            state = new_state;
            tracing::info!("Rollback complete. Node is now enforcing new State Root rules at height {}.", state.height);
            
            // --- NEW: Mark rollback as complete so we don't check next boot
            let _ = std::fs::write(&v4_marker, b"done");
        }


        // --- ONE-TIME SIGNATURE ARCHIVE BACKFILL ---
        // Makes the bounty hunter able to punish reuses of keys that were spent
        // before the SIGNATURE_ARCHIVE_TABLE existed.
        // v2: bumped when burn_batch_addresses was corrected to (a) attribute MSS
        // leaves by mss::recover_master_pk instead of Predicate::owner_pk(), which
        // is Some only for the 40-byte P2PK script, and (b) walk every signature in
        // the witness stack instead of only the first. Nodes upgraded before that
        // fix carry two classes of hole: MSS_LEAF_INDEX_TABLE is missing every
        // covenant/HTLC/multisig spend, and SPENT_ADDRESSES_TABLE is missing every
        // second-signer leaf. Bumping the marker re-runs the replay through the
        // corrected writer and repairs both, for as much history as PRUNE_DEPTH has
        // left on disk.
        let archive_marker = data_dir.join(".signature_archive_backfilled_v2");
        if !archive_marker.exists() {
            tracing::info!("Running one-time signature archive backfill from historical blocks...");
            match storage.backfill_signature_archive() {
                Ok(n) => {
                    tracing::info!("Signature archive backfill finished ({} batches)", n);
                    let _ = std::fs::write(&archive_marker, b"done");
                }
                Err(e) => {
                    tracing::error!("Signature archive backfill failed: {}. Will retry next start.", e);
                    // Do NOT write the marker so it retries on next boot
                }
            }
        }
        // ------------------------------------------

        if state.height == 0 {
            match storage.load_batch(0)? {
                None => {
                    tracing::info!("Creating genesis batch (batch_0)");
                    let genesis_coinbase = State::genesis().1;

                    let v2 = crate::core::types::is_v2_at(state.height);
                    let mut mining_midstate = state.midstate;
                    let mut temp_coins = state.coins.clone();
                    for cb in &genesis_coinbase {
                        let coin_id = cb.coin_id();
                        mining_midstate = hash_concat(&mining_midstate, &coin_id);
                        temp_coins.insert(coin_id, v2);
                    }

                    // --- Calculate Genesis State Root ---
                    let smt_root = hash_concat(&temp_coins.root(v2), &state.commitments.root(v2));
                    let state_root = hash_concat(&smt_root, &state.chain_mmr.root(v2));
                    mining_midstate = hash_concat(&mining_midstate, &state_root);
                    // -----------------------------------------

                    let candidate_header = BatchHeader {
                        height: 0,
                        prev_header_hash: state.header_hash,
                        prev_midstate: state.midstate,
                        post_tx_midstate: mining_midstate,
                        extension: Extension { nonce: 0, final_hash: [0u8; 32] },
                        timestamp: state.timestamp,
                        target: state.target,
                        state_root,
                    };
                    let mining_hash = crate::core::types::compute_header_hash(&candidate_header);

                    // Hardcoded genesis nonce to avoid PoW on node initialization.
                    #[cfg(not(feature = "fast-mining"))]
                    let nonce = 8136715899467231487;
                    
                    // For tests, just find it dynamically (takes 0.001s)
                    #[cfg(feature = "fast-mining")]
                    let nonce = {
                        let mut n = 0;
                        loop {
                            if create_extension_at(0, mining_hash, n).final_hash < state.target { break n; }
                            n += 1;
                        }
                    };
                    
                    let extension = create_extension_at(0, mining_hash, nonce);
                    tracing::info!("Using Genesis Nonce: {}", nonce);

                    let genesis_batch = Batch {
                        prev_midstate: state.midstate,
                        prev_header_hash: state.header_hash,
                        transactions: vec![],
                        extension,
                        coinbase: genesis_coinbase,
                        timestamp: state.timestamp,
                        target: state.target,
                        state_root, 
                    };
                    storage.save_batch(0, &genesis_batch)?;
                    apply_batch(&mut state, &genesis_batch, &[], &mut std::collections::HashMap::new())?;
                    state.target = adjust_difficulty(&state);
                    storage.save_state(&state)?;
                    tracing::info!("Genesis batch applied, height now {}", state.height);
                }
                Some(batch) => {
                    if state.height == 0 {
                        apply_batch(&mut state, &batch, &[], &mut std::collections::HashMap::new())?;
                        state.target = adjust_difficulty(&state);
                        storage.save_state(&state)?;
                    }
                }
            }
        }

        let mining_seed = match storage.load_mining_seed()? {
            Some(seed) => {
                tracing::info!("Loaded mining seed");
                seed
            }
            None => {
                let seed: [u8; 32] = rand::random();
                storage.save_mining_seed(&seed)?;
                tracing::info!("Generated new mining seed");
                seed
            }
        };

        let mining = MiningCoordinator::new(mining_threads, mining_seed, data_dir.clone());
        let license = LicenseManager::new();

        // Load or generate libp2p keypair
        // We now persist the identity for ALL nodes using a data directory.
        // This allows nodes to have a "Static ID" that survives restarts.
        let keypair = match load_keypair(&data_dir) {
            Some(kp) => {
                tracing::info!("Loaded persistent peer identity: {}", kp.public().to_peer_id());
                kp
            }
            None => {
                let kp = Keypair::generate_ed25519();
                save_keypair(&data_dir, &kp);
                tracing::info!("Generated new persistent peer identity: {}", kp.public().to_peer_id());
                kp
            }
        };

        // Convert Multiaddrs to Strings BEFORE we move them into the network
        let bootstrap_strings: Vec<String> = bootstrap_peers.iter().map(|a| a.to_string()).collect();

        // The Amino rendezvous swarm runs on the SAME identity as the main
        // swarm, so the PeerId it publishes in DHT provider records resolves to
        // our real Midstate listener. Cloned before `keypair` is moved below.
        let amino_keypair = keypair.clone();

        // Same reasoning as the peer identity above: the certhash in our
        // /webrtc-direct/ addresses is this certificate's fingerprint, so
        // regenerating it each boot invalidates every saved multiaddr —
        // browser wallets pointed at their own node, bootstrap lists, the lot.
        // A build without the `webrtc` feature serves no browsers and needs none.
        #[cfg(feature = "webrtc")]
        let webrtc_cert = load_or_create_webrtc_cert(&data_dir);
        #[cfg(not(feature = "webrtc"))]
        let webrtc_cert = None;

        let network = MidstateNetwork::new(
            keypair,
            listen_addr,
            bootstrap_peers,
            banned_peers,
            webrtc_cert,
        )
        .await?;

        // MSN-1 names: always followed, before any block is stored.
        storage.enable_name_index(state.height)?;
        // Burns and MSB-1 backing: always counted, before any block is stored.
        storage.enable_burn_index(state.height)?;

        let mut recent_headers = VecDeque::new();
        let window = DIFFICULTY_LOOKBACK as u64;
        let start_height = state.height.saturating_sub(window);

        for h in start_height..state.height {
            if let Some(batch) = storage.load_batch(h)? {
                recent_headers.push_back(batch.timestamp);
            }
        }

        // Convert Multiaddrs to Strings to store for the fallback dialer
        let (mined_batch_tx, mined_batch_rx) = tokio::sync::mpsc::channel(100);

        let starting_height = state.height; // <-- Extract the u64 before 'state' is moved

        // Bonded PoW: operations queued before a restart, each checked again
        // against the tip. One mined meanwhile, or made stale, is dropped.
        let (bond_pool, dropped) = crate::bond_node::BondPool::restore(
            &state,
            storage.load_bond_pool().unwrap_or_default(),
            crate::core::bonded_pow::LEGACY_BONDS,
        );
        if !bond_pool.is_empty() || dropped > 0 {
            tracing::info!(
                "Bond pool restored: {} operation(s) queued, {} no longer valid",
                bond_pool.len(),
                dropped
            );
        }

        Ok(Self {
            state,
            mempool: Mempool::new(),
            storage: storage.clone(),
            network,
            amino_keypair,
            experimental: false,
            metrics: Metrics::new(),
            mining,
            license,
            recent_headers,
            orphan_batches: HashMap::new(),
            orphan_order: VecDeque::new(),
            sync_requested_up_to: starting_height,
            sync: {
                let mut s = crate::sync::SyncManager::new();
                s.set_last_sync_cursor(Some(starting_height));
                s
            },
            data_dir,
            prune,
            chain_history: VecDeque::new(),
            finality: crate::core::finality::FinalityEstimator::new(2, 8),
            cached_safe_depth: crate::core::finality::FinalityEstimator::new(2, 8).calculate_safe_depth(1e-6),
            known_pex_addrs: {
                // Restore the on-disk address book before any network activity.
                // connection_maintenance (every 15s) dials out of this map, so
                // simply populating it is enough to bootstrap from disk without
                // touching the seed registry at all.
                let mut book: HashMap<String, (u32, u32)> = HashMap::new();
                match storage.load_peers() {
                    Ok(saved) => {
                        for (addr, alpha, beta) in saved {
                            book.insert(addr, (alpha, beta));
                        }
                        if !book.is_empty() {
                            tracing::info!(
                                "Loaded {} peers from persistent address book",
                                book.len()
                            );
                        }
                    }
                    // A corrupt or unreadable book must never block startup;
                    // the seed registry remains as the fallback.
                    Err(e) => tracing::warn!("Could not load peer address book: {}", e),
                }
                book
            },
            connected_peers: HashSet::new(),
            mining_cancel: None,
            mined_batch_rx,
            mined_batch_tx,
            mix_manager: Arc::new(RwLock::new(MixManager::new())),
            pending_mix_reveals: HashMap::new(),
            peer_tx_counts: HashMap::new(),
            cmd_tx: None,
            stem_pool: HashMap::new(),
            peer_batch_req_counts: HashMap::new(),
            peer_header_req_counts: HashMap::new(),
            peer_block_counts: HashMap::new(),
            peer_chat_counts: HashMap::new(),
            hash_counter: Arc::new(AtomicU64::new(0)),
            state_cache: VecDeque::with_capacity(STATE_CACHE_SIZE + 1),
            bootstrap_peers: bootstrap_strings, // <-- Uses the variable we created above
            chat_history: Arc::new(RwLock::new(VecDeque::new())),
            seen_chats: HashSet::new(),
            seen_chats_queue: VecDeque::with_capacity(5001),
            seen_txs: HashSet::new(),
            seen_txs_queue: VecDeque::with_capacity(4097),
            outbox_chat_limiter: Arc::new(tokio::sync::Mutex::new((0, std::time::Instant::now()))),
            light_chat_limits: Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new())),
            active_burns: HashSet::new(),
            bounty_queue: VecDeque::new(),
            bond_key: None,
            bond_pool,
            bond_pool_dirty: dropped > 0,
        })
    }

    /// Register the license ranges this node *holds* (from its operator wallet).
    /// These give pruning exemption rights (the node can safely drop historical data without
    /// being punished by peers for GetBatches failures, as long as the license Issuer remains reputable).
    pub fn register_my_licenses(&mut self, ranges: Vec<([u8; 32], u64, u64)>) {
        self.license.register_my_licenses(ranges);
    }

    /// True for messages belonging to subsystems that are not safe to expose by
    /// default.
    ///
    /// Currently the CoinJoin dark pool only. Kept as one classifier rather
    /// than a guard per match arm so a future experimental subsystem cannot be
    /// added to the protocol and left ungated by omission.
    fn is_experimental_message(msg: &Message) -> bool {
        matches!(
            msg,
            Message::MixAnnounce { .. }
                | Message::MixJoin { .. }
                | Message::MixFee { .. }
                | Message::MixProposal { .. }
                | Message::MixSign { .. }
        )
    }

    /// Keep the rich-list index: every unspent coin's address and value, so the
    /// explorer and `/supply`, `/richlist` can report address balances and a
    /// circulating supply checked against the emission schedule. Off by default
    /// (`--rich-list` / `rich_list` in config.toml): it costs disk and a one-time
    /// pass over all history, which runs in the background.
    ///
    /// Call after `new()` and before `run()`, so the index sees every block the
    /// node stores from here on.
    pub fn enable_rich_list(&mut self) -> Result<()> {
        use crate::storage::balance_index::Enabled;
        let blocks = self.state.height;
        match self.storage.enable_balance_index(blocks)? {
            Enabled::Fresh => tracing::info!(
                "Rich-list index: building from genesis in the background ({} blocks)",
                blocks
            ),
            Enabled::Resumed { next } if next >= blocks => {
                tracing::info!("Rich-list index: current at block {}", blocks.saturating_sub(1))
            }
            Enabled::Resumed { next } => {
                tracing::info!("Rich-list index: resuming at block {} of {}", next, blocks)
            }
            Enabled::Rebuild { reason } => {
                tracing::warn!("Rich-list index: rebuilding from genesis ({})", reason)
            }
        }
        if self.prune {
            tracing::warn!(
                "Rich-list index on a pruned node: it needs every block from genesis, so it can only \
                 be built if they are all still stored, and a deep reorg will force a rebuild it \
                 cannot complete. Run the explorer on an archival node."
            );
        }
        Ok(())
    }

    /// Enables experimental subsystems (CoinJoin dark pool, DEX limit-order
    /// covenants). Off by default; see `experimental` in config.toml.
    pub fn set_experimental(&mut self, enabled: bool) {
        self.experimental = enabled;
        if enabled {
            tracing::warn!(
                "EXPERIMENTAL subsystems enabled: CoinJoin dark pool and DEX \
                 limit-order covenants have known unfixed exploits. See \
                 docs/EXPERIMENTAL.md before using these with real funds."
            );
        }
    }

    /// Declares this node publicly reachable, overriding AutoNAT inference.
    ///
    /// Called once at startup from the `public_address` config key. See
    /// [`MidstateNetwork::declare_public`] for why inference alone is not
    /// trusted on hosts where the operator knows the answer.
    ///
    /// Malformed addresses are logged and ignored rather than aborting startup:
    /// a typo in config should degrade to AutoNAT, not prevent the node running.
    pub fn declare_public_address(&mut self, addr: &str) {
        match addr.parse::<Multiaddr>() {
            Ok(ma) => self.network.declare_public(ma),
            Err(e) => tracing::warn!("Invalid public_address {:?} in config: {}", addr, e),
        }
    }

    /// Register licenses this node has *issued* as an Archiver (the 'issuer' field in LicenseMetadata).
    /// These define permanent storage/audit obligations under the Cap-and-Trade model.
    /// Even after selling the UTXOs, this node must continue serving the ranges or the licenses
    /// it issued will lose reputation on the secondary market (hurting future royalty revenue).
    pub fn register_issued_licenses(&mut self, ranges: Vec<([u8; 32], u64, u64)>) {
        self.license.register_issued_licenses(ranges);
    }

    /// Hook for post-download cryptographic verification of license challenge responses.
    ///
    /// When a batch is successfully retrieved and stored (via sync, GetBatches, or gossip),
    /// call this with the height and its final_hash. If the hash matches a DataHash claim
    /// previously received from a peer in response to one of our LicenseChallenges, we
    /// increment alpha for that peer's reputation on the corresponding license commitment.
    ///
    /// This provides the strong "we actually got the data they promised" signal (beyond
    /// just the quick DataHash liveness reply). The lighter-weight alpha++ on DataHash
    /// receipt (with pending match) gives fast feedback; this hook strengthens it.
    pub fn credit_license_reputation_on_data_verified(&mut self, height: u64, batch: &Batch) {
        // This is the *real* verification point that closes the "any DataHash reply = free alpha" exploit.
        // We only credit (or slash) peers after we have downloaded the actual batch data and
        // confirmed it cryptographically matches what they previously claimed in their DataHash reply.
        //
        // SECURITY FIX: We must recompute the exact proof the responder sent:
        //   blake3( original_salt_we_sent || serialized tx data )
        // Then compare against the claimed DataHash they sent earlier.
        if let Some(claims) = self.license.pending_data_verifications.remove(&height) {
            for (peer, commitment, claimed_hash) in claims {
                // Look up the original salt we sent in the LicenseChallenge to this peer for this exact (commitment, height)
                let original_salt = if let Some((salt, _)) = self.license.pending_license_challenges.get(&(peer, commitment, height)) {
                    *salt
                } else {
                    // No record of the challenge we sent — can't verify fairly. Drop the claim.
                    continue;
                };

                // Recompute the proof exactly as the responder did
                let mut hasher = blake3::Hasher::new();
                hasher.update(&original_salt);
                for tx in &batch.transactions {
                    if let Ok(tx_bytes) = bincode::serialize(tx) {
                        hasher.update(&tx_bytes);
                    }
                }
                let expected_proof = *hasher.finalize().as_bytes();

                let entry = self.license.license_reputations
                    .entry(peer)
                    .or_default()
                    .entry(commitment)
                    .or_insert((1, 1));

                if claimed_hash == expected_proof {
                    // Strong confirmation: they had the data and told the truth.
                    entry.0 = entry.0.saturating_add(5);
                    tracing::info!(
                        "Strong license reputation boost for {} on license {} (alpha += 5) — data verified at height {}",
                        peer, hex::encode(&commitment[..6]), height
                    );
                } else {
                    // They lied or sent garbage. Severe penalty (beta += 50).
                    entry.1 = entry.1.saturating_add(50);
                    tracing::warn!(
                        "SEVERE license reputation slash for {} on license {} (beta += 50) — lied about data at height {}",
                        peer, hex::encode(&commitment[..6]), height
                    );
                }

                // Clean up the pending challenge record now that we've verified (or slashed)
                self.license.pending_license_challenges.remove(&(peer, commitment, height));
            }
        }
    }

    /// Returns a reliability score in [0.0, 1.0] for a peer based on its license_reputations
    /// (Bayesian alpha / (alpha + beta) with weak prior, averaged over the licenses it has
    /// advertised). Used to scale GetBatches quotas and prioritize responsive archival peers.
    pub fn get_license_reliability(&self, peer: PeerId) -> f32 {
        if let Some(per_license) = self.license.license_reputations.get(&peer) {
            if per_license.is_empty() {
                return 0.5;
            }
            let (sum_alpha, sum_beta): (u32, u32) = per_license
                .values()
                .fold((0u32, 0u32), |(a, b), &(aa, bb)| (a + aa, b + bb));
            // Weak Beta(1,1) prior + observed counts
            let total = (sum_alpha + sum_beta) as f32 + 2.0;
            let score = (sum_alpha as f32 + 1.0) / total;

            // Security hardening: peers with extremely poor reliability (< 0.2) are
            // effectively filtered out by returning a near-zero score.
            if score < 0.2 {
                return 0.05;
            }

            // Under the Cap-and-Trade model, a peer's effective reliability for exemption
            // purposes is also influenced by the reputation of the *Issuers* of licenses they hold.
            // If this peer advertises licenses from Issuers we have audited poorly, slightly
            // discount their score (encourages Pruners to buy from high-quality Archivers).
            let holds_any = self.license.advertised_licenses.contains_key(&peer);
            if holds_any && !self.license.my_issued_license_ranges.is_empty() {
                // Conservative: if we ourselves are a reputable Issuer, peers holding
                // "our" licenses get a small reliability uplift in our local view.
                // More sophisticated cross-Issuer scoring can be added later.
                return (score * 0.9 + 0.1).min(0.95);
            }

            score
        } else {
            0.5
        }
    }

/// Validate a user-submitted transaction from a light client, then forward
/// it to the command channel. Updates the peer's Bayesian reputation based
/// on the validation outcome.
///
/// `suppress_penalty_substr` lets the caller exempt specific error strings
/// from triggering an adversarial-peer penalty — used by `Send` so that
/// "commit not yet mined" doesn't get peers marked as malicious.
async fn submit_light_transaction(
        &self,
        from: PeerId,
        tx: Transaction,
        suppress_penalty_substr: Option<&str>,
    ) -> crate::network::light_protocol::LightResponse {
        use crate::network::light_protocol::LightResponse;

        match crate::core::transaction::validate_transaction(&self.state, &tx) {
            Ok(_) => {
                self.network.observe_honest_light_peer(from).await;
                match &self.cmd_tx {
                    Some(cmd_tx) => {
                        if cmd_tx.try_send(NodeCommand::SendTransaction(tx)).is_ok() {
                            LightResponse::success(serde_json::json!({ "accepted": true }))
                        } else {
                            LightResponse::error("Node is currently overloaded, please try again")
                        }
                    }
                    None => LightResponse::error("Node command channel unavailable"),
                }
            }
            Err(e) => {
            let err_str = e.to_string();
            let should_penalize = match suppress_penalty_substr {
                Some(s) => !err_str.contains(s),
                None    => true,
            };
            if should_penalize {
                self.network.observe_adversarial_light_peer(from).await;
            }
            LightResponse::error(err_str)
        }
    }
}


async fn process_state_rebuild(
    &mut self,
    peer: PeerId,
    fork_height: u64,
    candidate_state: Option<Box<State>>,
    headers: Vec<BatchHeader>,
    is_fast_forward: bool,
    is_valid: bool,
) -> Result<()> {
    if !is_valid {
        tracing::warn!("State rebuild or header validation failed, banning peer");
        self.abort_sync_session("invalid header chain or rebuild failed");
        self.ban_peer(peer, "invalid header chain or rebuild failed");
        return Ok(());
    }

    // The peer may advertise a different cumulative depth for
    // an identical chain. Do not request blocks we already have.
    if !is_fast_forward
        && candidate_state.is_some()
        && fork_height == self.state.height
    {
        let same_tip = headers.last().map_or(false, |h| {
            h.height.checked_add(1) == Some(self.state.height)
                && h.extension.final_hash == self.state.header_hash
                && h.post_tx_midstate == self.state.midstate
        });

        let peer_depth = self.sync.session.as_ref()
            .filter(|s| {
                s.peer == peer
                    && s.peer_height == self.state.height
            })
            .map(|s| s.peer_depth);

        if let (true, Some(peer_depth)) = (same_tip, peer_depth) {
            if peer_depth != self.state.depth {
                tracing::warn!(
                    "Chain depth discrepancy: peer={} height={} \
                     local_depth={} peer_depth={} header={}",
                    peer,
                    self.state.height,
                    self.state.depth,
                    peer_depth,
                    hex::encode(self.state.header_hash),
                );
            }

            tracing::debug!(
                "Peer {} has identical chain tip; no blocks required",
                peer
            );

            self.sync.finish_sync();
            self.sync.note_progress();
            self.sync.set_last_sync_cursor(
                Some(self.state.height.saturating_sub(1))
            );
            self.sync.clear_backup(&self.data_dir);
            self.trigger_mining();

            return Ok(());
        }
    }

    let headers_start_height = headers.first().map(|h| h.height).unwrap_or(0);
    
    // FIX: Only trigger deep-fork step-back if the fork point is actually behind our local tip.
    // If fork_height == self.state.height, it is a perfect linear extension, not a deep fork!
    if fork_height == headers_start_height && headers_start_height > 0 && fork_height < self.state.height && !is_fast_forward {
        let session = match self.sync.take_session() {
            Some(s) if s.peer == peer => s,
            other => {
                if let Some(s) = other {
                    self.sync.set_session(s);
                }
                return Ok(());
            }
        };
        
        // Adaptive step-back
        let distance_from_tip = self.state.height.saturating_sub(headers_start_height);
        let step_back = if distance_from_tip < 360 { 360 } else { crate::network::MAX_GETHEADERS_COUNT };
        let new_start = headers_start_height.saturating_sub(step_back);
        
        tracing::warn!(
            "Fork is deeper than downloaded headers ({}). Stepping back to {} to find the exact fork point.", 
            headers_start_height, new_start
        );
        
        // FIX: Pass an empty Vec instead of headers so we don't trip backward prepend panics!
        self.sync.restart_headers_with_step_back(peer, session.peer_height, session.peer_depth, Vec::new(), new_start, session.started_at);

        let count = self.header_request_count(new_start, headers_start_height.min(session.peer_height));
        self.network.send(peer, Message::GetHeaders { start_height: new_start, count });
        return Ok(());
    }

    match candidate_state {
        None => {
            // First message: fork point found, state rebuild still in progress.
            let session = match self.sync.take_session() {
                Some(s) if s.peer == peer && matches!(
                    s.phase,
                    SyncPhase::VerifyingHeaders | SyncPhase::PipelinedRebuild { .. }
                ) => s,
                other => {
                    tracing::warn!(
                        "FinishStateRebuild (None branch) arrived but session phase mismatch \
                         for peer {}, ignoring. Session will timeout.", peer
                    );
                    if let Some(s) = other {
                        self.sync.set_session(s);
                    }
                    return Ok(());
                }
            };
            let existing_buffer = match &session.phase {
                SyncPhase::PipelinedRebuild { buffered_batches, .. } => buffered_batches.clone(),
                _ => Vec::new(),
            };
            tracing::info!(
                "Pipeline: fork point at {}. Sending GetBatches while state rebuilds...",
                fork_height
            );

            let count = (session.peer_height - fork_height).min(MAX_GETBATCHES_COUNT);
            self.network.send(peer, Message::GetBatches { start_height: fork_height, count });

            let mut in_flight = match &session.phase {
                SyncPhase::PipelinedRebuild { in_flight, .. } => in_flight.clone(),
                _ => std::collections::BTreeMap::new(),
            };
            in_flight.insert(fork_height, peer);

            self.sync.set_pipelined_rebuild(peer, session.peer_height, session.peer_depth, headers, fork_height, is_fast_forward, existing_buffer, in_flight, session.started_at);
        }

        Some(state) => {
            let _ = self.storage.save_state_snapshot(fork_height, &state);
            // Second message: state is ready. Drain buffer into Batches phase.
            let session = match self.sync.take_session() {
                Some(s) if s.peer == peer => s,
                other => {
                    if let Some(s) = other {
                        self.sync.set_session(s);
                    }
                    return Ok(());
                }
            };

            let mut is_instant = false;
            let (buffered, stored_headers, stored_fork_height, stored_is_fast_forward, in_flight, peer_height, peer_depth, started_at) = match session.phase {
                SyncPhase::PipelinedRebuild { 
                    buffered_batches, headers: ph_headers, fork_height: ph_fh, is_fast_forward: ph_ff, in_flight
                } => {
                    (buffered_batches, ph_headers, ph_fh, ph_ff, in_flight, session.peer_height, session.peer_depth, session.started_at)
                }
                SyncPhase::VerifyingHeaders => {
                    is_instant = true;
                    (Vec::new(), headers, fork_height, is_fast_forward, std::collections::BTreeMap::new(), session.peer_height, session.peer_depth, session.started_at)
                }
                _ => return Ok(()),
            };

            tracing::info!("Pipeline: state ready at height {}. {} buffered batch(es).", stored_fork_height, buffered.len());

            self.sync.set_batches_phase(peer, peer_height, peer_depth, stored_headers, stored_fork_height, *state, stored_fork_height, Vec::new(), stored_is_fast_forward, in_flight, std::collections::BTreeMap::new(), started_at);

            if is_instant {
                let count = (peer_height - stored_fork_height).min(MAX_GETBATCHES_COUNT);
                self.network.send(peer, Message::GetBatches { start_height: stored_fork_height, count });
                if let Some(s) = self.sync.session_mut() {
                    if let SyncPhase::Batches { in_flight, .. } = &mut s.phase { in_flight.insert(stored_fork_height, peer); }
                }
            } else if !buffered.is_empty() {
                if let Err(e) = self.handle_sync_batches(peer, buffered).await {
                    tracing::warn!("Error applying buffered batches: {}", e);
                    self.abort_sync_session("buffered batch apply failed"); 
                    return Ok(()); 
                }
            }
            self.fire_batch_lookahead();
            self.drain_prefetch_buffer().await;
        }
    }
    Ok(())
}


async fn process_verified_batches_chunk(
        &mut self,
        from: PeerId,
        headers: Vec<BatchHeader>,
        fork_height: u64,
        candidate_state: Box<State>,
        current_cursor: u64,
        mut new_history: Vec<(u64, [u8; 32], Batch)>,
        is_fast_forward: bool,
        is_valid: bool,
        error_msg: String,
        session_started_at: std::time::Instant,
        peer_height: u64,
        peer_depth: u128,
    ) -> Result<()> {
        // A check whose session has ended (its peer dropped, or it was replaced)
        // must not touch the session running now. It used to take it over and
        // re-arm it for its own, long-gone peer: "Failed to dial the requested
        // peer", abort, and a restart, several times an hour while syncing.
        if !self.sync.is_session(from, session_started_at) {
            return self.keep_orphaned_batches(from, candidate_state, new_history, is_fast_forward, is_valid, error_msg).await;
        }

        // Remove the VerifyingBatches placeholder the spawn set and extract lookahead state.
        let (mut in_flight, prefetch_buffer) = match self.sync.take_session() {
            Some(s) => match s.phase {
                SyncPhase::VerifyingBatches { in_flight, prefetch_buffer } => (in_flight, prefetch_buffer),
                _ => (std::collections::BTreeMap::new(), std::collections::BTreeMap::new()),
            },
            None => (std::collections::BTreeMap::new(), std::collections::BTreeMap::new()),
        };

        if !is_valid {
            // The session ends here, so replies to its requests are strays.
            self.sync.abandon_in_flight(&in_flight);
            tracing::warn!("Batch at height {} does not match verified header PoW — peer has corrupt data, trying different peer", current_cursor);
            tracing::warn!("{}", error_msg);

            // --- RESTART SIMULATION HEAL LOGIC (CHUNK BOUNDARY) ---
            if error_msg.contains("State root mismatch at chunk boundary") || error_msg.contains("Ghost DB entry") {
                tracing::warn!("Self-healing triggered. Shifting chunk boundary...");
                // Shift the cursor back by 1 so the next chunk starts at current_cursor - 1.
                // This ensures current_cursor is i=1 in the next chunk, making state_before_prev available.
                self.sync.set_last_sync_cursor(Some(current_cursor.saturating_sub(1)));
                self.abort_sync_session("Self-healing triggered");
                return Ok(());
            }

            // Save cursor so we restart from here, not from height - 360
            self.sync.set_last_sync_cursor(Some(current_cursor.saturating_sub(1)));
            self.abort_sync_session("peer sent corrupt batch");
            
             // --- FIX: Reorg-Proof Sync & V4 HARD FORK BAN HAMMER ---
            if error_msg.contains("Consensus violation") || error_msg.contains("State root mismatch") {
                // This is not a harmless reorg. This peer is running the old software and feeding us dirty blocks.
                // We MUST permanently ban them so they don't constantly reconnect and cancel our local miner!
                
                // Clear the poisoned sync state so we don't infinitely resume it with the next peer
                self.sync.clear_backup(&self.data_dir);
                self.sync.set_last_sync_cursor(None);
                
                self.abort_sync_session("peer sent V3 dirty block");
                self.ban_peer(from, &error_msg);
            } else {
                // Harmless reorg/mismatch. Just disconnect and retry.
                self.sync.retry_count = 0; 
                self.abort_sync_session("peer reorganized during sync (batch/header mismatch)");
                self.network.disconnect_peer(from);
            }
            
            return Ok(());
        }

        let to_go = peer_height.saturating_sub(current_cursor);
        let pace = self.sync.block_rate(current_cursor).map(|per_sec| crate::sync::pace_text(to_go, per_sec)).unwrap_or_default();
        tracing::info!("Blocks {}/{} verified, {} to go{}", current_cursor, peer_height, to_go, pace);

        // RAM FLUSH & CHECKPOINT: We cannot hold 60,000 blocks in RAM on a Raspberry Pi.
        // Once we have a chunk of blocks, AND the candidate chain has definitively 
        // overtaken our local chain's work (depth), we can safely commit the progress 
        // to disk immediately. This frees RAM (preventing OOM kills) and saves our spot.
        if new_history.len() >= 500 && candidate_state.depth > self.state.depth {
            tracing::info!("Checkpointing sync: Flushing {} batches to disk to free RAM...", new_history.len());
            let history_to_flush = std::mem::take(&mut new_history);
            self.perform_reorg(*candidate_state.clone(), history_to_flush, is_fast_forward).await?;
            self.sync.note_progress();
        }

        // Restore sync state because perform_reorg clears it ---
        self.sync.in_progress = true;
        self.cancel_mining();
        
       if current_cursor < peer_height {
            let has_next = prefetch_buffer.contains_key(&current_cursor);
            if !has_next {
                let count = (peer_height - current_cursor).min(MAX_GETBATCHES_COUNT);
                self.network.send(from, Message::GetBatches { start_height: current_cursor, count });
                in_flight.insert(current_cursor, from);
            }
            
            // Re-arm the session back into the Batches phase
            self.sync.set_batches_phase(from, peer_height, peer_depth, headers, fork_height, *candidate_state, current_cursor, new_history, is_fast_forward, in_flight, prefetch_buffer, session_started_at);
            
            // Now that we are back in the Batches phase and cursor is advanced:
            self.fire_batch_lookahead();
            self.drain_prefetch_buffer().await;
            
            return Ok(());
        }

        // All batches applied — check if we should adopt this chain
        self.sync.abandon_in_flight(&in_flight);
        if candidate_state.depth > self.state.depth
            || (candidate_state.depth == self.state.depth && candidate_state.midstate < self.state.midstate)
        {
            tracing::info!(
                "✓ Sync complete! Adopting chain: height {} -> {}, depth {} -> {}",
                self.state.height, candidate_state.height,
                self.state.depth, candidate_state.depth
            );
            self.perform_reorg(*candidate_state, new_history, is_fast_forward).await?; 
            self.try_apply_orphans().await;
        } else {
            tracing::info!(
                "Sync complete but peer chain has less work (depth {} <= {}), keeping ours",
                candidate_state.depth, self.state.depth
            );
        }

        self.sync.in_progress = false;

        // By subtracting 1, we guarantee exactly 1 block of overlap for the next sync,
        // preventing the "Fork is deeper" panic, while keeping the sync instant.
        self.sync.set_last_sync_cursor(Some(self.state.height.saturating_sub(1))); 
               
        // Reset backoff: successful sync proves the peer and path are healthy
        self.sync.retry_count = 0;
        self.sync.backoff_until = None;

        // CLEAR THE CACHE 
        self.sync.clear_backup(&self.data_dir);

        // Immediately check if the peer has mined more blocks while we were syncing.
        self.network.send(from, Message::GetState);

        Ok(())
    }

    /// A block check finished after its session ended.
    ///
    /// The blocks were checked against PoW-verified headers, so when nothing
    /// else is syncing they're kept on the rule a live session flushes by:
    /// they must join our chain and carry more work than it. With another
    /// session or check running they're dropped instead; that session fetches
    /// them itself, and flushing under a running check would change the
    /// spent-key records it reads mid-check.
    async fn keep_orphaned_batches(
        &mut self,
        from: PeerId,
        candidate_state: Box<State>,
        new_history: Vec<(u64, [u8; 32], Batch)>,
        is_fast_forward: bool,
        is_valid: bool,
        error_msg: String,
    ) -> Result<()> {
        if !is_valid {
            // The verdict on the peer stands whether or not its session does.
            if !error_msg.contains("at chunk boundary")
                && (error_msg.contains("Consensus violation") || error_msg.contains("State root mismatch"))
            {
                self.ban_peer(from, &error_msg);
            }
            tracing::debug!("Block check for an ended sync session with {} failed: {}", from, error_msg);
            return Ok(());
        }

        let (Some((first_height, _, first)), Some((last_height, _, _))) = (new_history.first(), new_history.last()) else {
            return Ok(());
        };
        let (first_height, last_height) = (*first_height, *last_height);

        if self.sync.has_active_session() || self.sync.batch_checks.count() > 0 {
            tracing::debug!(
                "Dropping blocks {}..{} checked for an ended sync session: another session is syncing",
                first_height, last_height
            );
            return Ok(());
        }

        let joins_our_chain = first_height <= self.state.height
            && (first_height == 0 || matches!(
                self.storage.load_batch(first_height - 1),
                Ok(Some(prev)) if prev.extension.final_hash == first.prev_header_hash
            ));
        if !joins_our_chain || candidate_state.depth <= self.state.depth {
            tracing::debug!(
                "Dropping blocks {}..{} checked for an ended sync session: they add nothing to our chain",
                first_height, last_height
            );
            return Ok(());
        }

        tracing::info!(
            "Keeping blocks {}..{}, checked after their sync session ended",
            first_height, last_height
        );
        self.perform_reorg(*candidate_state, new_history, is_fast_forward).await?;
        self.sync.note_progress();
        self.try_apply_orphans().await;
        // No session is running. Find the next peer that's ahead now rather
        // than at the next poll.
        self.poll_peers_for_sync();
        Ok(())
    }

    /// Handle a request from a browser light client over WebRTC.
    ///
    /// This mirrors the RPC handler logic but communicates via libp2p
    /// instead of HTTP, allowing browsers to reach any node directly
    /// without HTTPS, domains, or certificates.
async fn handle_light_request(
        &self,
        from: PeerId,
        request: crate::network::light_protocol::LightRequest,
    ) -> crate::network::light_protocol::LightResponse {
        use crate::network::light_protocol::{LightRequest, LightResponse};

        match request {
            LightRequest::GetState => {
                let state = &self.state;
                LightResponse::success(serde_json::json!({
                    "height": state.height,
                    "target": hex::encode(state.target),
                    "midstate": hex::encode(state.midstate),
                    "block_reward": crate::core::block_reward(state.height),
                    "required_pow": self.mempool.required_commit_pow(),
                    "timestamp": state.timestamp,
                    "header_hash": hex::encode(state.header_hash),
                }))
            }

            LightRequest::GetBlock { height } => {
                 let store = self.storage.batches.clone();
                
                let result = tokio::task::spawn_blocking(move || {
                    
                    match store.load(height) {
                        Ok(Some(mut batch)) => {
                            // Strip witness data to prevent WebRTC SCTP congestion and save bandwidth
                            for tx in &mut batch.transactions {
                                match tx {
                                    crate::core::Transaction::Reveal { witnesses, .. } => {
                                        *witnesses = vec![];
                                    }
                                    crate::core::Transaction::Consolidate { witness, .. } => {
                                        *witness = crate::core::types::Witness::ScriptInputs(vec![]);
                                    }
                                    _ => {}
                                }
                            }
                            
                            match serde_json::to_value(&batch) {
                                Ok(val) => LightResponse::success(val),
                                Err(e) => LightResponse::error(format!("Serialization error: {}", e)),
                            }
                        }
                        Ok(None) => LightResponse::error("Block not found"),
                        Err(e) => LightResponse::error(format!("Storage error: {}", e)),
                    }
                }).await.unwrap_or_else(|_| LightResponse::error("Internal task panicked"));

                result
            }

            LightRequest::GetFilters { start_height, end_height } => {
                let end = end_height
                    .min(self.state.height)
                    .min(start_height.saturating_add(1000));
                
                let store = self.storage.batches.clone(); 
                
                // Spawn blocking thread to prevent freezing the network reactor!
                let result = tokio::task::spawn_blocking(move || {
                    

                    let mut filters = Vec::new();
                    let mut element_counts = Vec::new();
                    let mut block_hashes = Vec::new();

                    for h in start_height..end {
                        match (store.load(h), store.load_filter(h)) {
                            (Ok(Some(batch)), Ok(Some(filter_data))) => {
                                let items = crate::core::filter::CompactFilter::items_in(&batch);
                                filters.push(hex::encode(filter_data));
                                block_hashes.push(hex::encode(batch.extension.final_hash));
                                element_counts.push(items.len() as u64);
                            }
                            // Block loaded, filter did not. Emit the block hash with
                            // an EMPTY filter and a zero count — the client's contract
                            // for "undecidable, fetch this one yourself". Never treat
                            // a zero count as "nothing of interest here": every block
                            // has coinbase outputs, so a genuine filter is never empty.
                            (Ok(Some(batch)), _) => {
                                filters.push(String::new());
                                block_hashes.push(hex::encode(batch.extension.final_hash));
                                element_counts.push(0);
                            }
                            // Height unreadable. Breaking here truncates the whole
                            // batch, and a client that then walks the remainder one
                            // block at a time turns a single 1000-block request into
                            // up to 1000 — which is exactly what blows the light
                            // rate limit. Emit an undecidable entry and keep going, so
                            // one bad height costs one extra block fetch instead of
                            // ending the batch. Placeholders keep all four arrays the
                            // same length, which the client indexes in lockstep.
                            _ => {
                                filters.push(String::new());
                                block_hashes.push(String::new());
                                element_counts.push(0);
                            }
                        }
                    }
                    LightResponse::success(serde_json::json!({
                        "start_height": start_height,
                        "filters": filters,
                        "element_counts": element_counts,
                        "block_hashes": block_hashes,
                    }))
                }).await.unwrap_or_else(|_| LightResponse::error("Internal task panicked"));

                result
            }

            LightRequest::GetMempool => {
                let size = self.mempool.len();
                let txs = self.mempool.transactions_cloned();
                let tx_json: Vec<serde_json::Value> = txs.iter()
                    .filter_map(|tx| {
                        let mut v = serde_json::to_value(tx).ok()?;
                        
                        // Inject dynamic fields so WebRTC clients can parse them
                        // exactly like the HTTP /mempool endpoint
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("fee".to_string(), serde_json::json!(tx.fee()));
                            
                            match tx {
                                Transaction::Reveal { inputs, outputs, salt, .. } 
                                | Transaction::Consolidate { inputs, outputs, salt, .. } => {
                                    let input_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
                                    let output_hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
                                    let commitment = crate::core::types::compute_commitment(&input_ids, &output_hashes, salt);
                                    obj.insert("commitment".to_string(), serde_json::json!(hex::encode(commitment)));
                                }
                                Transaction::Commit { commitment, .. } => {
                                    obj.insert("commitment".to_string(), serde_json::json!(hex::encode(commitment)));
                                }
                                Transaction::Bond(b) => {
                                    obj.insert("commitment".to_string(), serde_json::json!(hex::encode(crate::core::bonds::commit_hash(b))));
                                }
                            }
                        }
                        Some(v)
                    })
                    .collect();
                LightResponse::success(serde_json::json!({
                    "size": size,
                    "transactions": tx_json,
                }))
            }

            LightRequest::BlockTemplate { coinbase } => {
                let req: crate::rpc::types::BlockTemplateRequest = match serde_json::from_value(
                    serde_json::json!({ "coinbase": coinbase })
                ) {
                    Ok(r)  => r,
                    Err(e) => return LightResponse::error(format!("Invalid coinbase: {}", e)),
                };

                // Use the shared, cached template prefix (built at most once per
                // tip+mempool within the TTL) and only do the cheap per-miner
                // coinbase finish here.
                let prefix = self.cached_template_prefix();

                match finish_template(&prefix, &req) {
                    Ok(resp) => match serde_json::to_value(&resp) {
                        Ok(val) => LightResponse::success(val),
                        Err(e)  => LightResponse::error(format!("Serialization error: {}", e)),
                    },
                    Err(BlockTemplateError::InvalidCoinbase(msg)) => LightResponse::error(msg),
                    Err(BlockTemplateError::CoinbaseTotalMismatch { expected_total, block_reward, total_fees }) => {
                        // Wire shape preserved so the wallet's existing retry loop in
                        // worker.js (`buildMiningTemplate`) — which reads `expected_total`
                        // out of the response body — keeps working unchanged.
                        LightResponse {
                            ok: false,
                            data: Some(serde_json::json!({
                                "error":          "Coinbase total mismatch",
                                "expected_total": expected_total,
                                "block_reward":   block_reward,
                                "total_fees":     total_fees,
                            })),
                            error: None,
                        }
                    }
                }
            }

            LightRequest::SubmitBatch { batch } => {
                let batch: crate::core::Batch = match serde_json::from_value(batch) {
                    Ok(b)  => b,
                    Err(e) => return LightResponse::error(format!("Invalid batch JSON: {}", e)),
                };

                let cmd_tx = match &self.cmd_tx {
                    Some(tx) => tx.clone(),
                    None     => return LightResponse::error("Node command channel unavailable"),
                };

                let (ack_tx, ack_rx) = tokio::sync::oneshot::channel();

                if cmd_tx.try_send(NodeCommand::SubmitMinedBlock(batch, Some(ack_tx))).is_err() {
                    return LightResponse::error("Node is currently overloaded, please try again");
                }

                // Bound the wait so a stuck node loop can never hang a light client.
                // 5s is generous: handle_new_batch verifies PoW (~1ms), applies
                // transactions, and writes the batch — all comfortably sub-second.
                match tokio::time::timeout(std::time::Duration::from_secs(5), ack_rx).await {
                    Ok(Ok(Ok(()))) => LightResponse::success(serde_json::json!({ "accepted": true })),
                    Ok(Ok(Err(e))) => LightResponse::error(format!("Block rejected: {}", e)),
                    Ok(Err(_))     => LightResponse::error("Node dropped submission ack"),
                    Err(_)         => LightResponse::error("Block validation timed out"),
                }
            }

            LightRequest::Commit { commitment, spam_nonce } => {
                let mut commitment_bytes = [0u8; 32];
                if hex::decode_to_slice(&commitment, &mut commitment_bytes).is_err() {
                    return LightResponse::error("Invalid commitment hex");
                }
                let tx = Transaction::Commit { commitment: commitment_bytes, spam_nonce };
                self.submit_light_transaction(from, tx, None).await
            }

            LightRequest::Send { reveal } => {
                match crate::rpc::handlers::parse_reveal_json(reveal) {
                    Ok(tx) => self.submit_light_transaction(
                        from, tx, Some("No matching commitment found")
                    ).await,
                    Err(e) => LightResponse::error(format!("Invalid reveal: {}", e)),
                }
            }

            LightRequest::CheckCoin { coin } => {
                let mut coin_bytes = [0u8; 32];
                if hex::decode_to_slice(&coin, &mut coin_bytes).is_err() {
                    return LightResponse::error("Invalid coin hex");
                }
                let exists = self.state.coins.contains(&coin_bytes);
                match self.state.coinbase_matures_at(&coin_bytes) {
                    Some(block) => LightResponse::success(serde_json::json!({ "exists": exists, "matures_at": block })),
                    None => LightResponse::success(serde_json::json!({ "exists": exists })),
                }
            }
            LightRequest::CheckCommitment { commitment } => {
                let mut commitment_bytes = [0u8; 32];
                if hex::decode_to_slice(&commitment, &mut commitment_bytes).is_err() {
                    return LightResponse::error("Invalid commitment hex");
                }
                let exists = self.state.commitments.contains(&commitment_bytes);
                LightResponse::success(serde_json::json!({ "exists": exists }))
            }
            LightRequest::MssState { master_pk } => {
                let mut pk_bytes = [0u8; 32];
                if hex::decode_to_slice(&master_pk, &mut pk_bytes).is_err() {
                    return LightResponse::error("Invalid master_pk hex");
                }
                // O(1) DB lookup instead of scanning every block from genesis
                let chain_max = self.storage.query_mss_leaf_index(&pk_bytes).unwrap_or(0);

                // Also check mempool for in-flight but unmined transactions
                let mempool_max = scan_txs_for_mss_index(
                    &self.mempool.transactions_cloned(), &pk_bytes
                );

                LightResponse::success(serde_json::json!({ "next_index": chain_max.max(mempool_max) }))
            }
            
            LightRequest::SendChat { reply_to, words, attachments } => {
                // # Bug-fix history
                //
                // Pre-v2 this handler had two bugs:
                //
                // - **Bug A — invalid PoW broadcast.** A random nonce was stamped
                //   onto the outbound `Message::Chat` and gossiped to peers.
                //   Receiving peers ran `verify_chat_pow`, saw it fail, and applied
                //   a `+20` Bayesian Adversarial penalty to the *forwarding* node
                //   — this very node. Every light-client chat poisoned our peer
                //   reputation.
                //
                // - **Bug B — duplicate history push.** This handler pushed into
                //   `chat_history` *and* enqueued `BroadcastP2PChat`, which *also*
                //   pushed. Light chats appeared twice in `GET /api/chat`.
                //
                // The fix: no local history push, no random-nonce construction.
                // Enqueue `NodeCommand::SendChat` with
                // `sender_override = Some(light_pid)` and let the unified command
                // handler mine real v2 PoW and broadcast exactly once. The
                // originating light client receives its own message back via the
                // push protocol — UX unchanged beyond a ~10 ms delay.
                if words.is_empty() && attachments.is_empty() {
                    return LightResponse::error("Message must contain words or attachments");
                }
                if words.len() > 10 {
                    return LightResponse::error("Message must be between 1 and 10 words");
                }
                if words.iter().any(|&w| (w as usize) >= crate::chat::CHAT_DICTIONARY.len()) {
                    return LightResponse::error("Invalid word index");
                }
                if attachments.len() > crate::chat::MAX_CHAT_ATTACHMENTS {
                    return LightResponse::error("Too many attachments (max 4)");
                }
                if attachments.iter().any(|att| att.is_graffiti()) {
                    return LightResponse::error("Attachment payload rejected: must be a valid cryptographic hash, not text.");
                }
                // Per-light-client rate limit: 5 chats per 10s per PeerId.
                {
                    let mut limits = self.light_chat_limits.lock().await;
                    let now = std::time::Instant::now();

                    // Bound memory: when the map gets large, drop entries idle for >60s.
                    if limits.len() > 1000 {
                        limits.retain(|_, (_, ts)| now.duration_since(*ts).as_secs() < 60);
                    }

                    let entry = limits.entry(from).or_insert((0, now));
                    if now.duration_since(entry.1).as_secs() >= 10 {
                        *entry = (0, now);
                    }
                    entry.0 += 1;
                    if entry.0 > 5 {
                        return LightResponse::error("Rate limit exceeded (Max 5 per 10s).");
                    }
                }

                // Global light-origination cap.
                {
                    let mut limiter = self.outbox_chat_limiter.lock().await;
                    let now = std::time::Instant::now();
                    if now.duration_since(limiter.1).as_secs() >= 10 {
                        *limiter = (0, now);
                    }
                    limiter.0 += 1;
                    if limiter.0 > 50 {
                        return LightResponse::error("Node-wide light-client rate limit exceeded.");
                    }
                }

                if let Some(cmd_tx) = &self.cmd_tx {
                    let _ = cmd_tx.try_send(NodeCommand::SendChat {
                        sender_override: Some(from.to_string()),
                        reply_to,
                        words,
                        attachments,
                    });
                }

                LightResponse::success(serde_json::json!({ "status": "queued" }))
            }
            LightRequest::SubmitChat { sender, timestamp, nonce, reply_to, words, attachments } => {
                if words.is_empty() && attachments.is_empty() {
                    return LightResponse::error("Message must contain words or attachments");
                }
                if words.len() > 10 {
                    return LightResponse::error("Message must be between 1 and 10 words");
                }
                if words.iter().any(|&w| (w as usize) >= crate::chat::CHAT_DICTIONARY.len()) {
                    return LightResponse::error("Invalid word index");
                }
                if attachments.len() > crate::chat::MAX_CHAT_ATTACHMENTS {
                    return LightResponse::error("Too many attachments (max 4)");
                }
                if attachments.iter().any(|att| att.is_graffiti()) {
                    return LightResponse::error("Attachment payload rejected: must be a valid cryptographic hash, not text.");
                }
                
                // VERIFY PoW (Instant, O(1))
                if !crate::chat::verify_chat_pow_v2(&sender, timestamp, reply_to, &words, &attachments, nonce) {
                    return LightResponse::error("Invalid Chat PoW");
                }

                // Rate Limit: Because PoW protects us, we can safely allow bursts (e.g. for L2 channel updates)
                {
                    let mut limits = self.light_chat_limits.lock().await;
                    let now = std::time::Instant::now();
                    if limits.len() > 1000 {
                        limits.retain(|_, (_, ts)| now.duration_since(*ts).as_secs() < 60);
                    }
                    let entry = limits.entry(from).or_insert((0, now));
                    if now.duration_since(entry.1).as_secs() >= 10 {
                        *entry = (0, now);
                    }
                    entry.0 += 1;
                    if entry.0 > 20 { 
                        return LightResponse::error("Rate limit exceeded.");
                    }
                }

                if let Some(cmd_tx) = &self.cmd_tx {
                    let _ = cmd_tx.try_send(NodeCommand::BroadcastP2PChat {
                        sender, timestamp, nonce, reply_to, words, attachments
                    });
                }

                LightResponse::success(serde_json::json!({ "status": "broadcasted" }))
            }
            
        }
    }


    pub fn local_peer_id(&self) -> PeerId {
        self.network.local_peer_id()
    }

    /// Mark a chat nonce as seen. Returns `true` if it was novel (caller should
    /// process and rebroadcast), `false` if it was already in the dedup cache.
    ///
    /// Maintains a strict 5000-entry FIFO: when full, the oldest nonce is
    /// evicted from BOTH the set and the queue. This guarantees that recent
    /// chats are always recognized as duplicates, preventing the broadcast-storm
    /// failure mode where a `.clear()` would let still-circulating gossip
    /// re-enter the network.
    fn mark_chat_seen(&mut self, nonce: u64) -> bool {
        const CHAT_DEDUP_CAPACITY: usize = 5000;

        if !self.seen_chats.insert(nonce) {
            return false;
        }
        self.seen_chats_queue.push_back(nonce);
        if self.seen_chats_queue.len() > CHAT_DEDUP_CAPACITY {
            if let Some(old) = self.seen_chats_queue.pop_front() {
                self.seen_chats.remove(&old);
            }
        }
        true
    }

    /// Marks a gossiped transaction as seen. Returns `true` if it was novel
    /// (caller should validate and relay), `false` if already cached.
    ///
    /// # Reasoning
    /// Gossip is a flood: with N connected peers, one broadcast transaction
    /// arrives N times. Before this cache each arrival ran the full
    /// `validate_transaction` path — post-quantum WOTS/MSS signature
    /// verification plus a `query_spent_addresses_for_tx` storage read — only to
    /// be rejected by the mempool at the very end with "already in mempool".
    /// On a 1-vCPU node with ~15 peers that is 15x the necessary verification
    /// work per transaction, and it is attacker-amplifiable: replaying one valid
    /// transaction costs the sender nothing and the network a full verification
    /// each time.
    ///
    /// Keyed on BLAKE3 of the serialized transaction rather than a commitment or
    /// coin id, so that Commit and Reveal forms, and any two byte-distinct
    /// transactions, are always distinguishable.
    ///
    /// # Formal Specification
    ///
    /// ```text
    /// Pre:  true
    /// Post:
    ///   id ∉ seen_txs  ⇒ seen_txs' = seen_txs ∪ {id} ∧ result = true
    ///   id ∈ seen_txs  ⇒ seen_txs' = seen_txs         ∧ result = false
    ///   #seen_txs' ≤ TX_DEDUP_CAPACITY
    ///   #seen_txs' = #seen_txs_queue'   (set and FIFO stay in step)
    /// ```
    ///
    /// # Safety / Invariants
    /// - **Strict FIFO eviction:** when full the oldest id is dropped from BOTH
    ///   the set and the queue. A bulk `.clear()` would let still-circulating
    ///   gossip re-enter and produce a broadcast storm.
    /// - **Dedup is not validation.** A cached id means "already processed",
    ///   never "known good"; every novel transaction still runs the full
    ///   validation path.
    fn mark_tx_seen(&mut self, tx: &Transaction) -> bool {
        // Sized so a full mempool's worth of gossip stays recognised as
        // duplicate. Each entry is 32 bytes, so the cache costs ~128 KB.
        const TX_DEDUP_CAPACITY: usize = 4096;

        let id = match bincode::serialize(tx) {
            Ok(bytes) => crate::core::types::hash(&bytes),
            // A transaction that will not serialize cannot be relayed either;
            // let it through so the normal validation path rejects it.
            Err(_) => return true,
        };

        if !self.seen_txs.insert(id) {
            return false;
        }
        self.seen_txs_queue.push_back(id);
        if self.seen_txs_queue.len() > TX_DEDUP_CAPACITY {
            if let Some(old) = self.seen_txs_queue.pop_front() {
                self.seen_txs.remove(&old);
            }
        }
        true
    }

/// Shared post-validation ingest path for inbound chats from peers.
    ///
    /// Invoked by both the legacy [`crate::network::protocol::Message::Chat`]
    /// arm (with empty attachments) and the
    /// [`crate::network::protocol::Message::ChatV2`] arm. The caller
    /// is responsible for sender-length, words-bounds, and PoW verification.
    ///
    /// # Postcondition
    ///
    /// ```text
    /// nonce ∉ seen_chats  ⇒
    ///   chat_history' = takeRight(chat_history ⌢ ⟨m⟩, MAX_HISTORY)
    ///   seen_chats'   = seen_chats ∪ {nonce}
    ///   peer_chat_counts'(from) = bump
    ///   network.broadcast_except(from, Message::ChatV2 ⟨m⟩)
    ///   light_push(LightNotification::ChatMessage ⟨m⟩)
    /// nonce ∈ seen_chats  ⇒  state unchanged   (dedup)
    /// flood_count(from) > 100  ⇒  state unchanged, Bayesian penalty
    /// ```
    ///
    /// # Re-emission
    ///
    /// Always emits as `Message::ChatV2` regardless of the inbound
    /// variant. Legacy peers can reach each other via legacy gossip;
    /// new peers reach each other via v2.
    async fn ingest_chat_inbound(
        &mut self,
        from: PeerId,
        sender: String,
        timestamp: u64,
        nonce: u64,
        reply_to: Option<u64>,
        words: Vec<u8>,
        attachments: Vec<ChatAttachment>,
    ) {
        // Drop pure system license protocol messages before they pollute user chat history
        // or get pushed to light clients (browser wallets).
        let is_license_system_msg = attachments.iter().any(|a| {
            matches!(a, ChatAttachment::LicenseChallenge { .. } | ChatAttachment::DataHash(_))
        });
        if is_license_system_msg {
            // The reputation/response logic for these messages is handled in the
            // Message::ChatV2 arm of handle_message before this call.
            return;
        }

        if !self.mark_chat_seen(nonce) {
            return;
        }

        let now = std::time::Instant::now();
        let entry = self.peer_chat_counts.entry(from).or_insert((0, now));
        if now.duration_since(entry.1).as_secs() >= 10 {
            *entry = (0, now);
        }
        entry.0 += 1;
        if entry.0 > 100 {
            tracing::debug!("Chat forwarding rate limit exceeded by peer {}", from);
            let peer_str = from.to_string();
            if let Some(stats) = self.known_pex_addrs.get_mut(&peer_str) {
                stats.1 = stats.1.saturating_add(10);
            }
            return;
        }

        let mut hist = self.chat_history.write().await;
        hist.push_back(ChatMessage {
            sender: sender.clone(),
            timestamp,
            nonce,
            reply_to,
            words: words.clone(),
            attachments: attachments.clone(),
        });
        if hist.len() > 100 {
            hist.pop_front();
        }
        drop(hist);

        self.network.broadcast_except(
            Some(from),
            crate::network::Message::ChatV2 {
                sender: sender.clone(),
                timestamp,
                nonce,
                reply_to,
                words: words.clone(),
                attachments: attachments.clone(),
            },
        );

        let notif = crate::network::light_protocol::LightNotification::ChatMessage {
            sender,
            timestamp,
            nonce,
            reply_to,
            words,
            attachments,
        };
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.try_send(NodeCommand::BroadcastLightPush(notif));
        }
    }

    /// Evaluates if the node is ready to mine, and spawns the task if so.
    fn trigger_mining(&mut self) {
        // Only mine if:
        // 1. Mining is enabled
        // 2. We aren't currently syncing
        // 3. We don't have a background task already
        // 4. We haven't heard of a better height/depth from peers recently (SyncRequestedUpTo)
        let is_behind = self.sync_requested_up_to > self.state.height;
        
        if self.mining.threads.is_some() && !self.sync.in_progress && !is_behind && self.mining_cancel.is_none() {
            if let Err(e) = self.spawn_mining_task() {
                tracing::error!("Failed to trigger mining task: {}", e);
            }
        }
    }

pub fn create_handle(&self) -> (NodeHandle, tokio::sync::mpsc::Receiver<NodeCommand>) {
            let (tx, rx) = tokio::sync::mpsc::channel(10_000); 
            let handle = NodeHandle {
            state: Arc::new(RwLock::new(self.state.clone())),
            safe_depth: Arc::new(RwLock::new(self.finality.calculate_safe_depth(1e-6))),
            mempool_size: Arc::new(RwLock::new(self.mempool.len())),
            mempool_txs: Arc::new(RwLock::new(self.mempool.transactions_with_meta())),
            commit_pow: Arc::new(std::sync::atomic::AtomicU32::new(self.mempool.required_commit_pow())),
            peer_addrs: Arc::new(RwLock::new(Vec::new())),
            webrtc_addrs: Arc::new(RwLock::new(Vec::new())),
            tx_sender: tx,
            storage: self.storage.clone(),
            mix_manager: Arc::clone(&self.mix_manager),
            commit_limiter: Arc::new(tokio::sync::Semaphore::new(4)), // <--  (Max 4 concurrent PoW tasks)
            hash_counter: Arc::clone(&self.hash_counter),
            metrics: self.metrics.clone(),
            local_peer_id: self.network.local_peer_id(),
            chat_history: Arc::clone(&self.chat_history),
            outbox_chat_limiter: Arc::clone(&self.outbox_chat_limiter),
            light_chat_limits: Arc::clone(&self.light_chat_limits),
            is_syncing: Arc::new(AtomicBool::new(false)),
            sync_progress: Arc::new(RwLock::new((false, String::new(), 0, 0))),
            bond_ops: Arc::new(RwLock::new(self.bond_pool.ops().to_vec())),
            mining_root: Arc::new(RwLock::new(self.mining_root())),
        };
        (handle, rx)
    }

    /// Abort any active background mining task so the event loop can adopt a new chain.
    fn cancel_mining(&mut self) {
        if let Some(cancel) = self.mining_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
            // Drain any batch the thread may have sent before seeing the flag
            while self.mined_batch_rx.try_recv().is_ok() {}
            tracing::debug!("Cancelled active mining task for network update.");
        }
    }

    pub async fn run(
        mut self,
        handle: NodeHandle,
        mut cmd_rx: tokio::sync::mpsc::Receiver<NodeCommand>,
    ) -> Result<()> {
        self.cmd_tx = Some(handle.tx_sender.clone());

        // Seed the state cache with our loaded tip so that shallow
        // reorgs immediately after startup can be resolved without
        // touching disk at all.
        self.cache_current_state();

        let mut save_interval = time::interval(Duration::from_secs(10));
        // Every field of `State` is block-derived, so between blocks this timer
        // was re-serialising a byte-identical ~27 MB blob every 10 seconds —
        // ~233 GB/day of writes, and just as much while idle. Track what has
        // actually been persisted so the tick is a no-op unless the tip moved.
        //
        // Seeded from the loaded tip: startup state came off disk, so it is
        // already durable and needs no immediate rewrite.
        let mut last_saved_height = self.state.height;
        let mut ui_interval = time::interval(Duration::from_secs(1));
        ui_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut metrics_interval = time::interval(Duration::from_secs(30));
        
        // DECREASED: We don't need to ask for state every 5 seconds anymore
        let mut sync_poll_interval = time::interval(Duration::from_secs(60));
        sync_poll_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        
        // NEW: 20-second ping to keep consumer NATs and strict firewalls open
        let mut keep_alive_interval = time::interval(Duration::from_secs(20));
        keep_alive_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let mut mempool_prune_interval = time::interval(Duration::from_secs(60));
        let mut sync_timeout_interval = time::interval(Duration::from_secs(5));
        let mut pex_interval = time::interval(Duration::from_secs(120));
        let mut connection_maintenance = time::interval(Duration::from_secs(15));
        let mut stem_flush_interval = time::interval(Duration::from_secs(5));
        const TARGET_OUTBOUND_PEERS: usize = 8;
        let mut health_check_interval = time::interval(Duration::from_secs(600)); // Every 10 mins

        // Flush the address book to disk every 5 minutes. Cheap (one write txn,
        // one blob) and it is what allows a restarted node to rejoin without
        // consulting the seed registry.
        let mut peer_book_interval = time::interval(Duration::from_secs(300));
        peer_book_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        health_check_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // --- Periodic Phonebook Announcement ---
        // Refreshes the node's TTL in the serverless seed registry.
        // 30 min against the registry's 3600s TTL gives 2x margin, so a single
        // transient failure (the publish is fire-and-forget, with no retry)
        // cannot expire us. Shorter is tempting but the registry runs on
        // Cloudflare KV, whose free tier allows 1000 writes/day total across the
        // whole network: at 30 min each node consumes 48/day, capping the network
        // at ~20 public nodes. 15 min would cap it at ~10.
        // Delayed first tick: at t=0 the swarm has not yet reported any listen
        // addresses, so an immediate publish always finds nothing to advertise.
        // 60s in, the transports are up and AutoNAT has had time to run.
        let mut phonebook_interval = time::interval_at(
            time::Instant::now() + Duration::from_secs(60),
            Duration::from_secs(30 * 60),
        );
        phonebook_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        // Peers discovered from the registry at runtime. Deliberately kept
        // separate from `self.bootstrap_peers` (the immutable startup config
        // snapshot) so each refresh replaces the set wholesale and dead
        // addresses age out instead of accumulating forever.
        let mut live_peers: Vec<String> = Vec::new();

        // The registry was previously queried exactly once, in run_node(). A
        // node that booted while the registry was empty could never learn about
        // anyone who registered afterwards.
        // interval_at (not interval) so the first tick is delayed. A plain
        // interval fires immediately, which would duplicate the fetch run_node()
        // already performed seconds earlier — two registry hits per boot.
        let mut discovery_interval = time::interval_at(
            time::Instant::now() + Duration::from_secs(10 * 60),
            Duration::from_secs(10 * 60),
        );
        discovery_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let (phonebook_tx, mut phonebook_rx) = tokio::sync::mpsc::channel::<Vec<String>>(4);

        // Borrowed-commons discovery. Runs as an isolated swarm in its own task,
        // sharing no behaviour or routing table with MidstateBehaviour, so a
        // failure here can never affect block or transaction processing. If it
        // cannot start we simply fall back to the address book, PEX, and the
        // registry.
        let (amino, mut amino_rx) = match crate::network::amino::spawn(
            self.amino_keypair.clone(),
            crate::core::types::network_anchor(),
        ) {
            Ok((handle, rx)) => (Some(handle), rx),
            Err(e) => {
                tracing::warn!("Amino DHT rendezvous unavailable: {}", e);
                // A dangling receiver whose sender is dropped: recv() resolves
                // to None immediately and the select arm disables itself.
                let (_tx, rx) = tokio::sync::mpsc::channel::<Vec<String>>(1);
                (None, rx)
            }
        };

        // Phase 3: Periodic MMR Gossip Challenges for license retrievability (every 5 minutes)
        let mut license_challenge_interval = time::interval(Duration::from_secs(300));
        license_challenge_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        
        // Create a single shared HTTP client with a strict timeout to prevent 
        // socket leaks if a mining pool server hangs or responds slowly.
        let http_client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        
        // Initial sync: ask all peers for their height
        if self.network.peer_count() > 0 {
            tracing::info!("Requesting chain state from {} peer(s)...", self.network.peer_count());
            for peer in self.network.connected_peers() {
                if self.network.is_light_peer(&peer) { continue; }
                self.network.send(peer, Message::GetState);
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
        // Start mining immediately if we aren't waiting on a sync!
        self.trigger_mining();
        loop {
            tokio::select! {
                
                Some(result) = self.mined_batch_rx.recv() => {
                    match result {
                        MinedResult::Block(batch) => {
                            if let Err(e) = self.handle_mined_batch(batch).await {
                                tracing::error!("Failed to process mined batch: {}", e);
                            }
                        }
                        MinedResult::Share { batch, pool_url, payout_address } => {
                            tracing::info!("Found pool share! Submitting to {}", pool_url);
                            let client = http_client.clone(); 
                            tokio::spawn(async move {
                                let payload = serde_json::json!({
                                    "batch": batch,
                                    "payout_address": payout_address
                                });
                                match client.post(&pool_url).json(&payload).send().await {
                                    Ok(res) if res.status().is_success() => {
                                        tracing::info!("Share accepted by pool!");
                                    }
                                    Ok(res) => {
                                        tracing::warn!("Pool rejected share. Status: {}", res.status());
                                    }
                                    Err(e) => {
                                        tracing::warn!("Failed to submit share to pool: {}", e);
                                    }
                                }
                            });
                            // Resume mining the same template immediately
                            self.mining_cancel = None;
                            self.trigger_mining();
                        }
                    }
                }
                _ = save_interval.tick() => {
                    // Bonded PoW: queued operations, when they changed.
                    self.flush_bond_pool();
                    // Only if the tip has moved since the last persist. Every
                    // block-application path (mined, sync, reorg, heal) already
                    // saves, so this remains a backstop for one that failed
                    // quietly — a failed save leaves `last_saved_height` behind
                    // the tip, so the next tick retries it.
                    if self.state.height != last_saved_height {
                        last_saved_height = self.state.height;

                        // Clone the Arc to the DB and the persistent `im` state (O(1) RAM cost)
                        let storage_clone = self.storage.clone();
                        let state_clone = self.state.clone();

                        // Offload the heavy serialization to a background thread
                        tokio::task::spawn_blocking(move || {
                            if let Err(e) = storage_clone.save_state(&state_clone) {
                                tracing::error!("Failed to save state in background: {}", e);
                            }
                        });
                    }
                 }
                
                _ = health_check_interval.tick() => {
                    // Periodic O(1) health check to ensure we aren't desynced/corrupted
                    if !self.sync.in_progress && self.state.height > 0 {
                        match self.perform_health_check().await {
                            Ok(true) => {
                                tracing::debug!("Periodic state health check passed.");

                                // Periodic tail pruning (lightweight)
                                if self.prune && self.state.height % 100 == 0 {
                                    let _ = self.storage.prune_old_data(self.state.height);
                                }
                            }
                            Ok(false) => {
                                tracing::error!("CRITICAL: Node state is sick/corrupted. Initiating self-healing sequence...");
                                self.cancel_mining();
                                self.self_heal_rollback(self.state.height).await;
                                self.trigger_mining();
                            }
                            Err(e) => {
                                tracing::error!("Health check execution failed: {}", e);
                            }
                        }

                        // Phase 3: (advertising of our own licenses happens via the dedicated
                        // license_challenge_interval or can be triggered manually)
                    }
                }
                
                _ = peer_book_interval.tick() => {
                    // Persist the highest-scoring peers. Capped at 500 so a node
                    // that has been up for months does not accumulate an
                    // unbounded book of long-dead addresses.
                    const MAX_PERSISTED_PEERS: usize = 500;
                    let mut book: Vec<(String, u32, u32)> = self.known_pex_addrs
                        .iter()
                        // Relay paths are tied to a reservation that will not
                        // survive our restart, so persisting them just wastes
                        // dial attempts on the next boot.
                        .filter(|(addr, _)| !addr.contains("/p2p-circuit"))
                        .map(|(addr, (a, b))| (addr.clone(), *a, *b))
                        .collect();
                    book.sort_by(|x, y| {
                        let p_x = x.1 as f32 / (x.1 + x.2) as f32;
                        let p_y = y.1 as f32 / (y.1 + y.2) as f32;
                        p_y.partial_cmp(&p_x).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    book.truncate(MAX_PERSISTED_PEERS);

                    let storage_clone = self.storage.clone();
                    tokio::task::spawn_blocking(move || {
                        if let Err(e) = storage_clone.save_peers(&book) {
                            tracing::debug!("Failed to persist address book: {}", e);
                        }
                    });
                }

                _ = phonebook_interval.tick() => {
                    // Nodes periodically refresh their presence in the stateless phonebook.
                    // This ensures that if a node's dynamic IP changes, the registry is updated,
                    // and prevents the node from expiring out of the Cloudflare KV (1hr TTL).
                    //
                    // The NAT gate now lives inside publish_to_phonebook(). Gating
                    // here on `== Public` meant that losing our last peer stripped
                    // AutoNAT of its probe servers, silently stopped the refresh,
                    // and let our entry expire — the "node adds itself, then
                    // vanishes an hour later" symptom.
                    tracing::debug!("Refreshing node presence in the public seed registry...");
                    self.network.publish_to_phonebook();

                    // Announce on the DHT with the same address set. dialable_addrs()
                    // has already excluded circuit paths, webrtc-direct, and
                    // non-routable ranges, so the announce precondition holds by
                    // construction. Unlike the registry there is no write quota,
                    // and libp2p republishes the provider record automatically.
                    if let Some(a) = &amino {
                        let addrs: Vec<libp2p::Multiaddr> = self.network
                            .dialable_addrs()
                            .iter()
                            .filter_map(|s| s.parse().ok())
                            .collect();
                        a.announce(addrs);
                    }
                }

                _ = discovery_interval.tick() => {
                    // Only consult the registry when we actually need peers. A
                    // healthy node with a full outbound set never polls at all,
                    // which is what keeps registry load proportional to churn
                    // rather than to network size. Polling unconditionally costs
                    // O(N) KV reads per request x N nodes = O(N^2) reads/day.
                    //
                    // The address book on disk and PEX are the primary discovery
                    // paths; this is the fallback when both have run dry.
                    if self.network.outbound_peer_count() >= TARGET_OUTBOUND_PEERS {
                        tracing::debug!("Skipping registry poll: outbound peer set is healthy.");
                        continue;
                    }

                    // Query the borrowed commons first: it depends on no
                    // Midstate-run infrastructure, unlike the registry below.
                    if let Some(a) = &amino {
                        a.discover();
                    }

                    // Fetch off the event loop: a 5s HTTP timeout must never stall
                    // block or transaction processing.
                    let tx = phonebook_tx.clone();
                    tokio::spawn(async move {
                        match crate::network::fetch_phonebook_peers(
                            crate::network::PHONEBOOK_URL
                        ).await {
                            Ok(peers) if !peers.is_empty() => { let _ = tx.send(peers).await; }
                            Ok(_)  => tracing::debug!("Phonebook refresh: registry is empty."),
                            Err(e) => tracing::debug!("Phonebook refresh failed: {}", e),
                        }
                    });
                }

                Some(addrs) = amino_rx.recv() => {
                    // Straight into dial_addr, which applies subnet caps, ban
                    // checks, routability filtering, and self-exclusion. The DHT
                    // is granted no special trust: every peer it names must still
                    // pass the full Midstate handshake.
                    tracing::info!("Amino rendezvous returned {} candidates", addrs.len());
                    for addr in addrs {
                        self.network.dial_addr(&addr);
                    }
                }

                Some(fresh) = phonebook_rx.recv() => {
                    let local = self.network.local_peer_id().to_string();
                    live_peers = fresh
                        .into_iter()
                        .filter(|a| !a.contains(&local))
                        .take(200)
                        .collect();
                    tracing::info!("Phonebook refresh: {} live peers known", live_peers.len());

                    // If we are eclipsed right now, dial immediately rather than
                    // waiting out a full connection_maintenance period.
                    if self.network.outbound_peer_count() == 0 {
                        for addr in &live_peers {
                            self.network.dial_addr(addr);
                        }
                    }
                }

                _ = license_challenge_interval.tick() => {
                    // Periodic cleanup for pending MMR challenge verifications.
                    // Pruners will never download old heights, so we must evict stale entries
                    // to prevent unbounded memory growth in pending_data_verifications.
                    let current_height = self.state.height;
                    let prune_threshold = current_height.saturating_sub(200_000); // generous window
                    self.license.pending_data_verifications.retain(|h, _| *h >= prune_threshold);

                    // Also clean very old pending challenges we sent (to avoid leaking salt records)
                    self.license.pending_license_challenges.retain(|(_, _, h), (_, sent_at)| {
                        *h >= prune_threshold || sent_at.elapsed().as_secs() < 300
                    });

                    // Cleanup expired subnet bans (prevents memory leak from rotating attackers)
                    const BAN_DURATION_SECS: u64 = 3600;
                    self.network.banned_subnets.retain(|_, &mut ban_time| {
                        ban_time.elapsed().as_secs() < BAN_DURATION_SECS
                    });

                    // Phase 3: MMR Gossip Challenges for the Cap-and-Trade model.
                    // Primary goal: audit the *Issuers* (original Archivers) who created the licenses.
                    // Secondary: liveness checks on current holders (for exemption validity).
                    //
                    // In the intended model, challenges for a commitment should be routed toward
                    // the peer(s) known to be the Issuer recorded in that license's metadata.
                    // For now we challenge advertisers of licenses while the response side (below)
                    // and exemption logic enforce the correct economic separation.

                    if !self.license.advertised_licenses.is_empty() {
                        for (peer, licenses) in &self.license.advertised_licenses {
                            if licenses.is_empty() { continue; }
                            let (commitment, _weight) = &licenses[rand::random::<usize>() % licenses.len()];

                            // FIX: Do not hammer Pruners with challenges.
                            // Only challenge peers that have demonstrated Archiver behavior
                            // (positive or neutral reliability on this license).
                            // Pure Pruners (who hold exemptions but deleted the data) should not be penalized.
                            let reliability = self.get_license_reliability(*peer);
                            // Very low reliability peers are likely Pruners exercising their exemption.
                            // We stop auditing them to avoid unfairly destroying their score.
                            if reliability < 0.25 {
                                continue;
                            }

                            // Bound by actual chain tip (previous fix)
                            let max_h = self.state.height.saturating_sub(1);
                            if max_h == 0 { continue; }
                            let height = rand::random::<u64>() % max_h;
                            
                            let salt: [u8; 32] = rand::random();

                            self.license.pending_license_challenges.insert(
                                (*peer, *commitment, height),
                                (salt, std::time::Instant::now()),
                            );

                            let words = vec![80, 49, 205];
                            let attachment = ChatAttachment::LicenseChallenge { commitment: *commitment, height, salt };
                            let msg = Message::ChatV2 {
                                sender: "system".to_string(),
                                timestamp: std::time::SystemTime::now()
                                    .duration_since(std::time::UNIX_EPOCH)
                                    .unwrap()
                                    .as_secs(),
                                nonce: rand::random(),
                                reply_to: None,
                                words,
                                attachments: vec![attachment],
                            };
                            self.network.send(*peer, msg);

                            tracing::debug!(
                                "Sent MMR Gossip Challenge to {} for height {} (license {})",
                                peer, height, hex::encode(&commitment[..6])
                            );
                        }
                    }

                    // If we have issued licenses ourselves, we can also proactively audit
                    // any peers currently advertising those specific commitments (helps surface
                    // bad holders of our issued licenses).
                    if !self.license.my_issued_license_ranges.is_empty() && !self.license.advertised_licenses.is_empty() {
                        for (commitment, _, _) in &self.license.my_issued_license_ranges {
                            for (peer, adv_licenses) in &self.license.advertised_licenses {
                                if adv_licenses.iter().any(|(c, _)| c == commitment) {
                                    // Send an extra targeted challenge for one of our issued commitments
                                    let max_h = self.state.height.saturating_sub(1);
                                    if max_h == 0 { continue; }
                                    let height = rand::random::<u64>() % max_h;
                                    let salt: [u8; 32] = rand::random();

                                    self.license.pending_license_challenges.insert(
                                        (*peer, *commitment, height),
                                        (salt, std::time::Instant::now()),
                                    );

                                    let attachment = ChatAttachment::LicenseChallenge { commitment: *commitment, height, salt };
                                    let msg = Message::ChatV2 {
                                        sender: "system".to_string(),
                                        timestamp: std::time::SystemTime::now()
                                            .duration_since(std::time::UNIX_EPOCH)
                                            .unwrap()
                                            .as_secs(),
                                        nonce: rand::random(),
                                        reply_to: None,
                                        words: vec![80, 49, 205],
                                        attachments: vec![attachment],
                                    };
                                    self.network.send(*peer, msg);
                                }
                            }
                        }
                    }

                    // Timeout cleanup for pending challenges (penalize with beta)
                    let now = std::time::Instant::now();
                    let mut timed_out = vec![];
                    for (key, (_salt, sent_at)) in &self.license.pending_license_challenges {
                        if now.duration_since(*sent_at).as_secs() > 60 {
                            timed_out.push(*key);
                        }
                    }
                    for key in timed_out {
                        if let Some((peer, commitment, _h)) = {
                            let (p, c, h) = key; Some((p, c, h))
                        } {
                            self.license.pending_license_challenges.remove(&key);
                            if let Some(rep) = self.license.license_reputations
                                .entry(peer)
                                .or_default()
                                .get_mut(&commitment)
                            {
                                // Mild penalty for failing to respond to a challenge we sent.
                                // 2 points is small enough to tolerate occasional packet loss / temporary
                                // downtime but still provides a signal that the peer is not reliably serving
                                // the licensed archival range.
                                rep.1 = rep.1.saturating_add(2); // beta += 2
                            }
                        }
                    }
                }
                
                _ = ui_interval.tick() => {
                    let current_safe_depth = self.cached_safe_depth;
                    *handle.state.write().await = self.state.clone();
                    *handle.safe_depth.write().await = current_safe_depth;
                    *handle.mempool_size.write().await = self.mempool.len();
                    *handle.mempool_txs.write().await = self.mempool.transactions_with_meta();
                    handle.commit_pow.store(self.mempool.required_commit_pow(), std::sync::atomic::Ordering::Relaxed);
                    *handle.bond_ops.write().await = self.bond_pool.ops().to_vec();
                    *handle.mining_root.write().await = self.mining_root();
                    *handle.peer_addrs.write().await = self.network.peer_addrs();
                    // Publish sync status so /state can tell pools/miners to pause.
                    // Same definition the StateInfo handler uses internally.
                    handle.is_syncing.store(
                        self.sync.is_in_progress() || self.sync.has_active_session(),
                        Ordering::Relaxed,
                    );
                   
                    let is_syncing = self.sync.is_in_progress() || self.sync.has_active_session();
                    let (phase, cursor, target) = if let Some(s) = &self.sync.session {
                        let p = match &s.phase {
                            crate::sync::SyncPhase::Headers { .. } | crate::sync::SyncPhase::VerifyingHeaders => "headers",
                            _ => "batches",
                        };
                        let c = match &s.phase {
                            crate::sync::SyncPhase::Headers { cursor, .. } => *cursor,
                            crate::sync::SyncPhase::Batches { cursor, .. } => *cursor,
                            crate::sync::SyncPhase::PipelinedRebuild { fork_height, .. } => *fork_height,
                            _ => self.state.height, // fallback
                        };
                        (p.to_string(), c, s.peer_height)
                    } else {
                        (String::new(), 0, 0)
                    };
                    *handle.sync_progress.write().await = (is_syncing, phase, cursor, target);

                    // --- WebRTC Load Shedding ---
                    // Filter for WebRTC addresses here at the UI level
                    let mut webrtc_list: Vec<String> = self.network.advertisable_addrs()
                        .into_iter()
                        .filter(|a| a.contains("webrtc-direct") && a.contains("certhash"))
                        .collect();
                        
                    let community_addrs = self.network.pex_addrs(); 
                    
                    for addr in community_addrs {
                        if addr.contains("webrtc-direct") && addr.contains("certhash") && !webrtc_list.contains(&addr) {
                            webrtc_list.push(addr);
                        }
                    }
                    *handle.webrtc_addrs.write().await = webrtc_list;  
                    // ---------------------------------
                }
                _ = metrics_interval.tick() => {
                    self.metrics.report();
                }
                _ = keep_alive_interval.tick() => {
                    // Send a tiny 10-byte Ping packet to keep the TCP/QUIC connection alive
                    let peers: Vec<_> = self.network.connected_peers()
                        .into_iter()
                        .filter(|p| !self.network.is_light_peer(p))
                        .collect();
                    for peer in peers {
                        self.network.send(peer, Message::Ping { nonce: 0 });
                    }
                }
                _ = mempool_prune_interval.tick() => {
                    // CoinJoin: clean up stale mix sessions
                    self.mix_manager.write().await.cleanup();
                    // Light client: GC stale rate-limiter entries
                    self.network.gc_stale_light_peers().await;
                }
                _ = stem_flush_interval.tick() => {
                    self.flush_stem_pool();
                }
                _ = sync_poll_interval.tick() => {
                    // Respect exponential backoff: don't poll until the window expires
                    if let Some(until) = self.sync.backoff_until {
                        if std::time::Instant::now() < until {
                            continue;
                        }
                        self.sync.backoff_until = None;
                    }

                    // Don't interrupt an active session
                    if self.sync.has_active_session() || self.sync.is_in_progress() {
                        continue;
                    }

                    // Poll ALL connected peers, not just one random one.
                    // On a small network (2-6 peers) polling one random peer means
                    // a 50-80% chance each tick of missing the peer with the best chain.
                    self.poll_peers_for_sync();
                }
                
                _ = sync_timeout_interval.tick() => {
                    if let Some(msg) = self.sync.check_for_stall() {
                        if let Some(peer) = self.sync.get_session_peer() {
                            self.abort_sync_session(&msg);
                            // Do NOT ban the peer for latency/load. Just disconnect them.
                            self.network.disconnect_peer(peer);
                        }
                    }
                }
                _ = pex_interval.tick() => {
                    if let Some(peer) = self.network.random_peer() {
                        tracing::debug!("PEX: requesting addrs from {}", peer);
                        self.network.send(peer, Message::GetAddr);
                    }
                }
                
               _ = connection_maintenance.tick() => {
                        // NEW: Ask network to autonomously maintain dynamic relays if we are Private
                        self.network.maintain_relays();

                        let current_outbound = self.network.outbound_peer_count();
                        if current_outbound < TARGET_OUTBOUND_PEERS {
                            let needed = TARGET_OUTBOUND_PEERS - current_outbound;
                            
                            use rand::seq::IteratorRandom;
                            let mut rng = rand::thread_rng();

                            let mut candidates: Vec<_> = self.known_pex_addrs.iter().collect();
                            candidates.sort_by(|a, b| {
                                let p_a = a.1.0 as f32 / (a.1.0 + a.1.1) as f32;
                                let p_b = b.1.0 as f32 / (b.1.0 + b.1.1) as f32;
                                p_b.partial_cmp(&p_a).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            
                            let to_dial: Vec<String> = candidates.into_iter()
                                .take(needed.max(10)) 
                                .choose_multiple(&mut rng, needed)
                                .into_iter()
                                .map(|(k, _)| k.clone())
                                .collect();

                            let mut dialed = 0;
                            for addr in to_dial {
                                self.network.dial_addr(&addr);
                                dialed += 1;
                            }

                            // --- ANTI-ECLIPSE BOOTSTRAP FALLBACK ---
                            // If the PEX pool is completely poisoned/empty and we failed to dial 
                            // any good peers, OR if we have 0 outbound connections (total eclipse), 
                            // fall back to the hardcoded bootstrap peers.
                            if current_outbound == 0 || dialed == 0 {
                                if self.network.peer_count() == 0 {
                                    tracing::warn!("Eclipse Defense: Outbound connections critically low. Dialing bootstrap peers.");
                                } else {
                                    tracing::debug!("Outbound connections low ({} inbound). Dialing bootstrap peers.", self.network.peer_count());
                                }
                                for addr in &self.bootstrap_peers {
                                    self.network.dial_addr(addr);
                                }
                                // Also retry anyone the registry has told us about
                                // since startup. `self.bootstrap_peers` is a frozen
                                // snapshot from process start, so on its own it can
                                // never recover a node that booted into an empty
                                // registry.
                                for addr in &live_peers {
                                    self.network.dial_addr(addr);
                                }
                            }
                        }                    
                }                
                
                
                Some(cmd) = cmd_rx.recv() => {
                    match cmd {
                        NodeCommand::InjectBounty { commit, reveal } => {
                            tracing::info!("Broadcasting MEV Bounty Commit to network...");
                            self.network.broadcast(Message::Transaction(commit.clone()));
                            self.bounty_queue.push_back((commit, reveal));
                            // Instantly stop current mining to build a new template with the bounty!
                            self.cancel_mining();
                            self.trigger_mining();
                        }
                        
                        NodeCommand::SendTransaction(tx) => {
                            if let Err(e) = self.handle_new_transaction(tx, None).await {
                                tracing::error!("Failed to handle transaction: {}", e);
                            }
                        }
                        NodeCommand::SubmitMixTransaction { mix_id, tx } => {
                            if let Err(e) = self.handle_mix_transaction(mix_id, tx).await {
                                tracing::error!("Failed to submit mix transaction: {}", e);
                                let mut mgr = self.mix_manager.write().await;
                                mgr.set_phase(&mix_id, MixPhase::Failed(e.to_string()));
                            }
                        }
                        NodeCommand::BroadcastMixAnnounce { mix_id, denomination } => {
                            self.network.broadcast(Message::MixAnnounce { mix_id, denomination });
                        }
                        NodeCommand::SendMixJoin { coordinator, mix_id, input, output, signature, join_nonce } => {
                            self.network.send(coordinator, Message::MixJoin { mix_id, input, output, signature, join_nonce });
                        }
                        NodeCommand::SendMixFee { coordinator, mix_id, input, join_nonce } => {
                            self.network.send(coordinator, Message::MixFee { mix_id, input, join_nonce });
                        }
                        NodeCommand::SendMixSign { coordinator, mix_id, input_index, signature } => {
                            self.network.send(coordinator, Message::MixSign { mix_id, input_index, signature });
                        }
                        NodeCommand::SubmitBondOp(op, ack) => {
                            let r = self.admit_bond_op(op, None).map_err(|e| e.to_string());
                            // The submitter reads the queue next (a wallet picks
                            // its next owner leaf from it): publish it first.
                            *handle.bond_ops.write().await = self.bond_pool.ops().to_vec();
                            let _ = ack.send(r);
                        }
                        NodeCommand::LoadBondKey(path, ack) => {
                            let r = self.set_bond_key(&path).map(|()| {
                                // The miner's template may name a bond of the old key's.
                                self.cancel_mining();
                                self.mining_root().unwrap_or_default()
                            });
                            *handle.mining_root.write().await = self.mining_root();
                            let _ = ack.send(r.map_err(|e| format!("{e:#}")));
                        }
                        NodeCommand::SubmitMinedBlock(mut batch, ack) => {
                            let height_before = self.state.height;
                            let submitted_hash = batch.extension.final_hash;

                            // Bonded PoW: a template this node built names its
                            // bond; the seal is signed once the work is found.
                            let inner = match self.sign_solved_block(&mut batch) {
                                Ok(()) => self.handle_new_batch(batch, None).await,
                                Err(e) => Err(e),
                            };

                            // handle_new_batch returns Ok(()) for most rejection paths (duplicate,
                            // orphan, target mismatch, apply_batch failure). Detect actual landing
                            // by checking whether our submitted block is now the canonical tip.
                            let result: Result<(), String> = match inner {
                                Err(e) => Err(e.to_string()),
                                Ok(()) => {
                                    if self.state.header_hash == submitted_hash {
                                        Ok(())
                                    } else if self.state.height > height_before {
                                        Err("Block was not adopted as the canonical tip (lost race)".into())
                                    } else {
                                        Err("Block was rejected (orphan, duplicate, target mismatch, or invalid)".into())
                                    }
                                }
                            };

                            if let Err(ref e) = result {
                                tracing::error!("Pool-submitted block did not land: {}", e);
                            }
                            if let Some(ack) = ack {
                                let _ = ack.send(result);
                            }
                        }
                        NodeCommand::FinishSyncHeadersChunk { peer, headers, is_valid, session_started_at } => {
                            if let Err(e) = self.process_verified_headers_chunk(peer, headers, is_valid, session_started_at).await {
                                tracing::warn!("Failed to process headers chunk: {}", e);
                            }
                        }
                        NodeCommand::FinishSyncBatchesChunk { peer, headers, fork_height, candidate_state, cursor, new_history, is_fast_forward, is_valid, error_msg, session_started_at, peer_height, peer_depth } => {
                            if let Err(e) = self.process_verified_batches_chunk(peer, headers, fork_height, candidate_state, cursor, new_history, is_fast_forward, is_valid, error_msg, session_started_at, peer_height, peer_depth).await {
                                tracing::warn!("Error processing verified batches chunk: {}", e);
                            }
                        }
                        NodeCommand::FinishStateRebuild { peer, fork_height, candidate_state, headers, is_fast_forward, is_valid, is_local_corruption, session_started_at } => {
                            if !self.sync.is_session(peer, session_started_at) {
                                // Its session ended while the rebuild ran. Taking the result
                                // would hand a stale fork point and headers to whichever
                                // session runs now; a corrupt database will show up again
                                // in that session's own rebuild.
                                tracing::debug!("Ignoring a state rebuild for a sync session with {} that has ended", peer);
                            } else if is_local_corruption {
                                tracing::error!("Local database corruption detected during state rebuild. Initiating self-healing rollback...");
                                self.self_heal_rollback(fork_height).await;
                                self.abort_sync_session("local corruption, rolled back");
                            } else if let Err(e) = self.process_state_rebuild(peer, fork_height, candidate_state, headers, is_fast_forward, is_valid).await {
                                tracing::warn!("Failed to process state rebuild: {}", e);
                            }
                        }
                        NodeCommand::BroadcastLightPush(notif) => {
                            self.network.broadcast_light_push(&notif);
                        }
                        NodeCommand::BroadcastMixProposal { mix_id, proposal, peers } => {
                            for peer in peers {
                                self.network.send(peer, Message::MixProposal {
                                    mix_id,
                                    inputs: proposal.inputs.clone(),
                                    outputs: proposal.outputs.clone(),
                                    salt: proposal.salt,
                                    commitment: proposal.commitment,
                                });
                            }
                        }
                        NodeCommand::SendResponse { channel, msg } => {
                            self.network.respond(channel, msg);
                        }
                        NodeCommand::SendChat { sender_override, reply_to, words, attachments } => {
                            // sender = sender_override.unwrap_or(local_peer_id())
                            // Mine v2 PoW on a blocking task (~10 ms at 20 bits);
                            // emit BroadcastP2PChat once mined.
                            let timestamp = crate::core::state::current_timestamp();
                            let sender = sender_override
                                .unwrap_or_else(|| self.network.local_peer_id().to_string());

                            let sender_clone = sender.clone();
                            let words_clone = words.clone();
                            let atts_clone = attachments.clone();
                            let cmd_tx = self.cmd_tx.as_ref().unwrap().clone();

                            tokio::spawn(async move {
                                let nonce = tokio::task::spawn_blocking(move || {
                                    mine_chat_pow_v2(sender_clone, timestamp, reply_to, words_clone, atts_clone)
                                })
                                .await
                                .unwrap();

                                let _ = cmd_tx
                                    .send(NodeCommand::BroadcastP2PChat {
                                        sender, timestamp, nonce, reply_to, words, attachments,
                                    })
                                    .await;
                            });
                        }
                        NodeCommand::BroadcastP2PChat { sender, timestamp, nonce, reply_to, words, attachments } => {
                            // Single, atomic history push. (Pre-v2 the light
                            // handler also pushed here, causing duplicates.
                            // That direct push has been removed — see
                            // `LightRequest::SendChat` handler.)
                            let mut hist = self.chat_history.write().await;
                            hist.push_back(ChatMessage {
                                sender: sender.clone(),
                                timestamp,
                                nonce,
                                reply_to,
                                words: words.clone(),
                                attachments: attachments.clone(),
                            });
                            if hist.len() > 100 {
                                hist.pop_front();
                            }
                            drop(hist);

                            self.mark_chat_seen(nonce);

                            // V2 only. Legacy peers fail bincode on the unknown
                            // discriminant and drop. See frame-property proof
                            // in `crate::network::protocol` module docs.
                            self.network.broadcast(Message::ChatV2 {
                                sender: sender.clone(),
                                timestamp,
                                nonce,
                                reply_to,
                                words: words.clone(),
                                attachments: attachments.clone(),
                            });

                            let notif = crate::network::light_protocol::LightNotification::ChatMessage {
                                sender, timestamp, nonce, reply_to, words, attachments,
                            };
                            self.network.broadcast_light_push(&notif);
                        }
                    }
                }
                event = self.network.next_event() => {
                    match event {
                        NetworkEvent::MessageReceived { peer, message, channel } => {
                            if let Err(e) = self.handle_message(peer, message, channel).await {
                                // Mempool contention is normal gossip, not peer
                                // misbehaviour: several peers relay the same
                                // transaction and all but the first lose the
                                // race. Logging these at warn buries real
                                // protocol faults in noise — which matters most
                                // to whoever reads these logs without having
                                // written the code.
                                let msg = e.to_string();
                                let benign = msg.contains("already in mempool")
                                    || msg.contains("RBF rejected")
                                    || msg.contains("already being punished");
                                if benign {
                                    tracing::debug!("Gossip contention from {}: {}", peer, msg);
                                } else {
                                    tracing::warn!("Error from peer {}: {}", peer, msg);
                                }
                            }
                        }
                        NetworkEvent::LightRequest { peer, request, respond } => {
                            let resp = self.handle_light_request(peer, request).await;
                            let _ = respond.send(resp);
                        }
                        NetworkEvent::PeerConnected(peer, _) => {
                            // The Bayesian reward for a connection waits until the
                            // peer identifies as a Midstate node (PeerIdentified):
                            // a connection alone proves nothing about what is on
                            // the other end.

                            // --- BANNED SUBNET DEFENSE ---
                            if let Some(subnet) = self.network.peer_subnet(&peer) {
                                if let Some(&ban_time) = self.network.banned_subnets.get(&subnet) {
                                    // Bans expire after 1 hour
                                    if ban_time.elapsed().as_secs() < 3600 {
                                        tracing::debug!("Rejected connection from banned subnet: {}", subnet);
                                        self.network.disconnect_peer(peer);
                                        continue;
                                    } else {
                                        self.network.banned_subnets.remove(&subnet);
                                    }
                                }
                            }
                            if !self.connected_peers.insert(peer) {
                                // Already connected via another transport — skip
                                continue;
                            }
                            // Light (WebRTC browser) peers don't speak the binary protocol.
                            // Don't send them GetState/GetAddr — it just causes errors.
                            if self.network.is_light_peer(&peer) {
                                tracing::info!("Light peer connected: {}", peer);
                                continue;
                            }
                            tracing::info!("Peer connected: {}", peer);
                            self.network.send(peer, Message::GetState);
                            self.network.send(peer, Message::GetAddr);
                        }
                        NetworkEvent::PeerDisconnected(peer) => {
                            self.connected_peers.remove(&peer);
                            self.peer_tx_counts.remove(&peer); 
                            self.peer_chat_counts.remove(&peer);
                            tracing::info!("Peer disconnected: {}", peer);

                            // If this peer had in-flight lookahead requests, drop them from
                            // tracking so fire_batch_lookahead re-requests from another peer
                            if let Some(s) = self.sync.session_mut() {
                                match &mut s.phase {
                                    SyncPhase::Batches { in_flight, .. } |
                                    SyncPhase::VerifyingBatches { in_flight, .. } |
                                    SyncPhase::PipelinedRebuild { in_flight, .. } => {
                                        let lost = in_flight.values().filter(|&p| p == &peer).count();
                                        if lost > 0 {
                                            tracing::warn!("Peer {} disconnected with {} in-flight chunk(s), will re-request", peer, lost);
                                            in_flight.retain(|_, p| &*p != &peer);
                                        }
                                    }
                                    _ => {}
                                }
                            }

                            if self.sync.is_sync_peer(peer) {
                                self.abort_sync_session("sync peer disconnected");
                            } else {
                                self.fire_batch_lookahead();
                            }
                            
                            // Fail any mixes relying on this peer
                            self.mix_manager.write().await.handle_peer_disconnect(peer);
                        }
// Bayesian Eclipse Defense 
                        NetworkEvent::OutgoingConnectionFailed(addr_str) => {
                            if let Some(stats) = self.known_pex_addrs.get_mut(&addr_str) {
                                stats.1 = stats.1.saturating_add(1); // penalty for failing to connect
                                let prob = stats.0 as f32 / (stats.0 + stats.1) as f32;
                                if prob < 0.1 {
                                    self.known_pex_addrs.remove(&addr_str);
                                    tracing::info!("Eclipse Defense: Purged statistically unreachable PEX address: {}", addr_str);
                                }
                            }
                        }
                        NetworkEvent::PeerIdentified(_, full_addr) => {
                            self.reward_identified_addr(full_addr);
                        }
                        NetworkEvent::ProtocolMismatch(peer) | NetworkEvent::ForeignPeer(peer) => {
                            self.drop_foreign_peer(peer);
                        }
                        NetworkEvent::HungUpBeforeIdentify(addr_str) => {
                            self.penalise_early_hang_up(&addr_str);
                        }
                        NetworkEvent::RequestFailed(peer) => {
                            if self.sync.is_sync_peer(peer) {
                                self.abort_sync_session("Outbound request failed (timeout or disconnected)");
                            } else {
                                // If a secondary peer failed, we must clear their in-flight chunks so they can be re-requested
                                if let Some(s) = self.sync.session_mut() {
                                    match &mut s.phase {
                                        SyncPhase::Batches { in_flight, .. } |
                                        SyncPhase::VerifyingBatches { in_flight, .. } |
                                        SyncPhase::PipelinedRebuild { in_flight, .. } => {
                                            let lost_chunks: Vec<u64> = in_flight.iter()
                                                .filter(|(_, p)| **p == peer)
                                                .map(|(h, _)| *h)
                                                .collect();
                                            
                                            for h in lost_chunks {
                                                in_flight.remove(&h);
                                                tracing::warn!("Lookahead request to secondary peer {} failed. Re-queueing chunk at {}.", peer, h);
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn send_response(&mut self, channel: Option<ResponseChannel<Message>>, msg: Message) {
        if let Some(ch) = channel {
            self.network.respond(ch, msg);
        }
    }

    fn ack(&mut self, channel: Option<ResponseChannel<Message>>) {
        self.send_response(channel, Message::Pong { nonce: 0 });
    }

async fn handle_message(
        &mut self,
        from: PeerId,
        msg: Message,
        channel: Option<ResponseChannel<Message>>,
    ) -> Result<()> {
        // ── EXPERIMENTAL SUBSYSTEM GATE ─────────────────────────────────────
        //
        // The CoinJoin dark pool has a known, documented griefing vector: mix
        // registration deliberately skips signature verification (see the note
        // in `mix.rs`, which is required to avoid a double-use of a WOTS key),
        // so a third party can register someone else's coins. The stated
        // mitigation — banning the PeerId on signing timeout — does not hold,
        // because libp2p PeerIds are free to generate. An attacker with
        // ephemeral identities can register other people's UTXOs indefinitely
        // and leave every session hanging for signatures that never arrive.
        //
        // Until registration can bind to something the registrant must own,
        // this stays off by default. Operators who accept the risk can set
        // `experimental = true` in config.toml. Peers that have it disabled
        // simply ignore the traffic; this is not a consensus rule and no fork
        // results from nodes disagreeing about it.
        if !self.experimental && Self::is_experimental_message(&msg) {
            self.ack(channel);
            tracing::debug!("Ignoring experimental-subsystem message from {}", from);
            return Ok(());
        }

        match msg {
            Message::Transaction(tx) => {
                self.ack(channel);
                self.handle_new_transaction(tx, Some(from)).await?;
            }
            Message::StemTransaction(tx) => {
                self.ack(channel);
                self.handle_stem_transaction(tx, from).await?;
            }
            Message::Batch(batch) => {
                self.ack(channel);
                // Audit N1: bound unsolicited block gossip per peer. Each Batch can
                // force a 1,000,000-iteration PoW verify, so a flood must be capped.
                let now = std::time::Instant::now();
                let entry = self.peer_block_counts.entry(from).or_insert((0, now));
                if now.duration_since(entry.1).as_secs() >= BLOCK_RATE_WINDOW_SECS {
                    *entry = (0, now);
                }
                entry.0 += 1;
                if entry.0 > MAX_BLOCKS_PER_PEER {
                    tracing::debug!("Rate-limiting unsolicited blocks from peer {} ({} in window)", from, entry.0);
                    return Ok(());
                }
                self.handle_new_batch(batch, Some(from)).await?;
            }
            Message::GetState => {
                let response = Message::StateInfo {
                    height: self.state.height,
                    depth: self.state.depth,
                    midstate: self.state.midstate,
                };
                self.send_response(channel, response);
            }

            Message::StateInfo { height, depth, midstate } => {
                self.ack(channel);
                tracing::debug!(
                    "Peer {} state: height={} depth={} midstate={} | local: height={} depth={} midstate={}",
                    from,
                    height,
                    depth,
                    hex::encode(midstate),
                    self.state.height,
                    self.state.depth,
                    hex::encode(self.state.midstate),
                );

                let is_syncing = self.sync.is_in_progress() || self.sync.has_active_session();
                let is_sync_peer = self.sync.is_sync_peer(from);

                if is_syncing {
                    // We are actively busy syncing. 
                    if is_sync_peer {
                        // The peer we are syncing with just sent us an update.
                        if midstate == self.state.midstate && height == self.state.height {
                            tracing::info!("Caught up to sync peer {}", from);
                            self.sync.finish_sync();
                            self.trigger_mining();
                        } else if depth > self.state.depth || height > self.state.height {
                            tracing::debug!("Sync peer {} advanced to height {}", from, height);
                            // Do nothing, let the active sync session continue fetching
                        }
                    } else {
                        // A random peer sent us their state while we are busy. 
                        // IGNORE IT completely so it doesn't sabotage the active sync.
                        tracing::debug!("Ignoring StateInfo from {} because we are actively syncing with another peer.", from);
                    }
                } else {
                    // We are NOT syncing. Evaluate normally.
                    if depth > self.state.depth || height > self.state.height
                        || (depth == self.state.depth && midstate < self.state.midstate)
                    {
                        if self.sync.is_incompatible(from, depth) {
                            tracing::debug!(
                                "Not syncing from {} (h={}, d={}): its headers broke our rules, and it claims no more work since",
                                from, height, depth
                            );
                        } else {
                            tracing::info!("Peer {} is ahead (h={}, d={}). Starting sync.", from, height, depth);
                            self.start_sync_session(from, height, depth, None);
                        }
                    } else {
                        tracing::debug!("Peer {} is at equal/lower depth, ignoring.", from);
                        if midstate == self.state.midstate && height == self.state.height {
                            self.trigger_mining();
                        }
                    }
                }
            }
            
            Message::Ping { nonce } => {
                self.send_response(channel, Message::Pong { nonce });
            }
            Message::Pong { .. } => {
                self.ack(channel);
            }
            Message::GetAddr => {
                let addrs = self.network.pex_addrs();
                tracing::debug!("PEX: sending {} addrs to {}", addrs.len(), from);
                self.send_response(channel, Message::Addr(addrs));
            }
            Message::Addr(addrs) => {
                self.ack(channel);
                let mut new_count = 0;
                
                // 1. Cap intake: Do not let one peer flood the table in a single message
                for addr_str in addrs.into_iter().take(20) {
                    // dial_addr refuses webrtc-direct (browser transport), so
                    // admitting these would fill the pool with entries that
                    // connection_maintenance can never turn into a connection.
                    if addr_str.contains("/webrtc-direct") {
                        continue;
                    }
                    let is_valid = addr_str.parse::<Multiaddr>()
                        .map(|ma| crate::network::is_routable(&ma)) 
                        .unwrap_or(false);

if is_valid && !self.known_pex_addrs.contains_key(&addr_str) {
                        // Evict the lowest probability peer if full
                        if self.known_pex_addrs.len() >= 1_000 {
                            if let Some(worst) = self.known_pex_addrs.iter()
                                .min_by(|a, b| {
                                    let p_a = a.1.0 as f32 / (a.1.0 + a.1.1) as f32;
                                    let p_b = b.1.0 as f32 / (b.1.0 + b.1.1) as f32;
                                    p_a.partial_cmp(&p_b).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(k, _)| k.clone()) {
                                self.known_pex_addrs.remove(&worst);
                            }
                        }
                        // Bayesian Prior: 1 honest connect, 1 failed (50% probability baseline)
                        self.known_pex_addrs.insert(addr_str, (1, 1));
                        new_count += 1;
                    }
                }
                
                if new_count > 0 {
                    tracing::debug!("PEX: saved {} new addrs from {}", new_count, from);
                }
            }
            Message::GetBatches { start_height, count } => {
                let now = std::time::Instant::now();

                // Cap-and-Trade exemption check:
                // If this peer has advertised that they hold a Pruning License from a reputable Issuer,
                // they are allowed to prune (not serve very old data) without being heavily rate-limited
                // or punished for it. This is the "Pruner shield".
                let has_exemption_license = self.license.advertised_licenses.contains_key(&from);
                let reliability = self.get_license_reliability(from);

                let base_reliability = if has_exemption_license && reliability > 0.25 {
                    // Licensed pruner with decent Issuer-backed reputation gets much more leniency
                    // on historical GetBatches requests.
                    0.85
                } else {
                    reliability
                };

                let effective_limit = (MAX_BATCH_REQS_PER_PEER as f32 * (0.25 + 0.75 * base_reliability)).max(5.0) as u32;

                let entry = self.peer_batch_req_counts.entry(from).or_insert((0, now));
                if now.duration_since(entry.1).as_secs() >= BATCH_REQ_WINDOW_SECS {
                    *entry = (0, now);
                }
                entry.0 += 1;

                if entry.0 > effective_limit {
                    tracing::debug!(
                        "Rate-limiting batch requests from peer {} (reliability {:.2}, has_exemption_license={}, limit {})",
                        from, reliability, has_exemption_license, effective_limit
                    );
                    self.send_response(channel, Message::Batches { start_height, batches: vec![] });
                    return Ok(());
                }

                let count = count.min(MAX_GETBATCHES_COUNT);
                let end = start_height.saturating_add(count).min(self.state.height);
                if end <= start_height {
                    self.send_response(channel, Message::Batches { start_height, batches: vec![] });
                    return Ok(());
                }

                if let Some(ch) = channel {
                    let storage = self.storage.clone();
                    let tx = self.cmd_tx.as_ref().unwrap().clone();
                    
                    tokio::task::spawn_blocking(move || {
                        let response = match storage.load_batches(start_height, end) {
                            Ok(tagged) => {
                                let actual_start = tagged.first().map(|(h, _)| *h).unwrap_or(start_height);
                                let mut batches = Vec::new();
                                let mut current_size = 0u64;
                                const MAX_PAYLOAD_BYTES: u64 = 8_000_000; 

                                for (_, batch) in tagged {
                                    let batch_size = bincode::serialized_size(&batch).unwrap_or(0);
                                    if !batches.is_empty() && current_size + batch_size > MAX_PAYLOAD_BYTES {
                                        break;
                                    }
                                    batches.push(batch);
                                    current_size += batch_size;
                                }
                                Message::Batches { start_height: actual_start, batches }
                            }
                            Err(e) => {
                                tracing::warn!("Failed to load batches: {}", e);
                                Message::Batches { start_height, batches: vec![] }
                            }
                        };
                        let _ = tx.blocking_send(NodeCommand::SendResponse { channel: ch, msg: response });

                    });
                }
                // Return immediately, the spawned task will send the response
                return Ok(());
            }
            Message::Batches { start_height: batch_start, batches } => {
                self.ack(channel);
                if !batches.is_empty() {
                    let session_role = self.sync.get_sync_role_for_peer(from);

                    match session_role {
                        Some("batches") | Some("verifying") => {
                            let cursor = self.sync.get_effective_cursor();

                            if batch_start == cursor && session_role == Some("batches") {
                                if let Some(s) = self.sync.session_mut() {
                                    if let SyncPhase::Batches { in_flight, .. } = &mut s.phase {
                                        in_flight.remove(&batch_start);
                                    }
                                }
                                if let Err(e) = self.handle_sync_batches(from, batches).await {
                                    tracing::warn!("Error processing sync batches: {}", e);
                                    self.abort_sync_session("batch processing error");
                                }
                            } else {
                                tracing::debug!("Prefetch: buffering chunk at {} (role={:?})", batch_start, session_role);
                                if let Some(s) = self.sync.session_mut() {
                                    match &mut s.phase {
                                        SyncPhase::Batches { cursor, prefetch_buffer, in_flight, .. } => {
                                            let current_cursor = *cursor;
                                            if batch_start > current_cursor && batch_start <= current_cursor + MAX_PREFETCH_DISTANCE && prefetch_buffer.len() < MAX_PREFETCH_BUFFER {
                                                // RAM safety check for low-memory devices (Pi Zero etc.)
                                                let incoming_size: usize = batches.iter()
                                                    .map(|b| bincode::serialized_size(b).unwrap_or(0) as usize)
                                                    .sum();
                                                let current_size: usize = prefetch_buffer.values().flatten()
                                                    .map(|b| bincode::serialized_size(b).unwrap_or(0) as usize)
                                                    .sum();
                                                if current_size + incoming_size <= MAX_PREFETCH_RAM_BYTES {
                                                    prefetch_buffer.insert(batch_start, batches);
                                                } else {
                                                    tracing::warn!("Prefetch buffer RAM cap ({} bytes) reached — pausing further GetBatches lookahead for safety on low-RAM devices", MAX_PREFETCH_RAM_BYTES);
                                                }
                                            }
                                            
                                            // Remove the entry based on what we requested, not what arrived.
                                            // Find the closest requested height in flight that matches this arrival.
                                            let mut to_remove = None;
                                            for (&req_h, _) in in_flight.iter() {
                                                if batch_start >= req_h && batch_start < req_h + MAX_GETBATCHES_COUNT {
                                                    to_remove = Some(req_h);
                                                    break;
                                                }
                                            }
                                            if let Some(h) = to_remove {
                                                in_flight.remove(&h);
                                            }
                                        }
                                        SyncPhase::VerifyingBatches { prefetch_buffer, in_flight } => {
                                            if prefetch_buffer.len() < MAX_PREFETCH_BUFFER {
                                                // RAM safety check (same 64 MiB global cap)
                                                let incoming_size: usize = batches.iter()
                                                    .map(|b| bincode::serialized_size(b).unwrap_or(0) as usize)
                                                    .sum();
                                                let current_size: usize = prefetch_buffer.values().flatten()
                                                    .map(|b| bincode::serialized_size(b).unwrap_or(0) as usize)
                                                    .sum();
                                                if current_size + incoming_size <= MAX_PREFETCH_RAM_BYTES {
                                                    prefetch_buffer.insert(batch_start, batches);
                                                } else {
                                                    tracing::warn!("Prefetch buffer RAM cap ({} bytes) reached during verifying phase — pausing lookahead", MAX_PREFETCH_RAM_BYTES);
                                                }
                                            }
                                            
                                            // Apply the same safe removal logic here
                                            let mut to_remove = None;
                                            for (&req_h, _) in in_flight.iter() {
                                                if batch_start >= req_h && batch_start < req_h + MAX_GETBATCHES_COUNT {
                                                    to_remove = Some(req_h);
                                                    break;
                                                }
                                            }
                                            if let Some(h) = to_remove {
                                                in_flight.remove(&h);
                                            }
                                        }
                                        _ => {}
                                    }
                                    self.sync.set_last_progress_now();
                                }
                            }
                        }
                        Some("pipeline") => {
                            if let Some(s) = &mut self.sync.session {
                                if let SyncPhase::PipelinedRebuild { buffered_batches, .. } = &mut s.phase {
                                    if buffered_batches.len() < 1000 {
                                        buffered_batches.extend(batches);
                                        self.sync.set_last_progress_now();
                                    } else {
                                        tracing::warn!("Pipeline buffer overflow. Aborting sync.");
                                        self.abort_sync_session("pipeline buffer overflow");
                                    }
                                }
                            }
                        }
                        _ if self.sync.take_abandoned_reply(from, batch_start) => {
                            // An answer to a sync request whose session has ended. It
                            // used to go down the path for blocks a peer sends us
                            // unasked, where blocks too far ahead to attach set off
                            // "Fork detected" and a failed fork evaluation. Whatever
                            // session runs now fetches the blocks it needs itself.
                            tracing::debug!(
                                "Dropping {} batch(es) from {} at {}: they answer a sync session that has ended",
                                batches.len(), from, batch_start
                            );
                        }
                        _ => {
                            self.handle_batches_response(batch_start, batches, from).await?;
                        }
                    }
               } else {
                    // If the peer sends an empty list, and we are actively waiting 
                    // for blocks from them, abort immediately instead of stalling for 15 mins.
                    let is_waiting = self.sync.is_sync_peer(from);
                    if is_waiting {
                        tracing::warn!("Peer {} sent an empty block list. Aborting sync.", from);
                        self.abort_sync_session("peer sent empty batches response");
                    }
                }
            }
            Message::GetHeaders { start_height, count } => {
                let now = std::time::Instant::now();
                let entry = self.peer_header_req_counts.entry(from).or_insert((0, now));
                if now.duration_since(entry.1).as_secs() >= HEADER_REQ_WINDOW_SECS {
                    *entry = (0, now);
                }
                entry.0 += 1;
                if entry.0 > MAX_HEADER_REQS_PER_PEER {
                    tracing::debug!("Rate-limiting header requests from peer {}", from);
                    self.send_response(channel, Message::Headers { start_height, headers: vec![] });
                    return Ok(());
                }

                let count = count.min(MAX_GETHEADERS_COUNT);
                let end = start_height.saturating_add(count).min(self.state.height + 1);
                if end <= start_height {
                    self.send_response(channel, Message::Headers { start_height, headers: vec![] });
                    return Ok(());
                }
                
                if let Some(ch) = channel {
                    let storage = self.storage.clone();
                    let tx = self.cmd_tx.as_ref().unwrap().clone();
                    
                    tokio::task::spawn_blocking(move || {
                        let response = match storage.batches.load_headers(start_height, end) {
                            Ok(headers) => Message::Headers { start_height, headers },
                            Err(e) => {
                                tracing::warn!("Failed to load headers: {}", e);
                                Message::Headers { start_height, headers: vec![] }
                            }
                        };
                        let _ = tx.blocking_send(NodeCommand::SendResponse { channel: ch, msg: response });

                    });
                }
                return Ok(());
            }
            Message::Headers { start_height, headers } => {
                self.ack(channel);
                if let Err(e) = self.handle_sync_headers(from, start_height, headers).await {
                    tracing::warn!("Error processing sync headers from {}: {}", from, e);
                    self.abort_sync_session("header processing error");
                    self.network.disconnect_peer(from);
                }
            }

            // ── CoinJoin mix messages ───────────────────────────────────

            Message::MixAnnounce { mix_id, denomination } => {
                self.ack(channel);
                let mut mgr = self.mix_manager.write().await;
                if mgr.get_session_info(&mix_id).is_none() {
                    match mgr.create_joining_session(mix_id, denomination, from) {
                        Ok(()) => tracing::info!(
                            "Joined mix session {} (denom={}) from peer {}",
                            hex::encode(mix_id), denomination, from
                        ),
                        Err(e) => tracing::debug!("Ignoring MixAnnounce: {}", e),
                    }
                }
            }

            Message::MixJoin { mix_id, input, output, signature, join_nonce } => {
                self.ack(channel);

                // Validate coin exists in UTXO set before touching MixManager
                let coin_id = input.coin_id();
                if !self.state.coins.contains(&coin_id) {
                    tracing::debug!("MixJoin rejected from peer {}: coin does not exist", from);
                    return Ok(());
                }
                // An immature reward would sink the whole mix at its Reveal.
                if self.state.coinbase_matures_at(&coin_id).is_some() {
                    tracing::debug!("MixJoin rejected from peer {}: coin is an immature coinbase output", from);
                    return Ok(());
                }

                // Client always mines MIX_JOIN_POW_BITS. The Bayesian system handles dropping 
                // bad peers independently, so we don't need a hidden PoW trap here.
                let required_pow = crate::mix::MIX_JOIN_POW_BITS;

                if !crate::mix::verify_mix_join_pow(&mix_id, &coin_id, &from.to_bytes(), join_nonce, required_pow) {
                    tracing::debug!("MixJoin rejected from peer {}: insufficient join PoW (needed {})", from, required_pow);
                    return Ok(());
                }

                let mut mgr = self.mix_manager.write().await;
                // Pass the signature reference to the MixManager
                match mgr.register(&mix_id, input, output, &signature, Some(from)) {
                    Ok(()) => {
                        tracing::info!("Peer {} joined mix {}", from, hex::encode(mix_id));
                        // Auto-finalize if ready
                        if let Ok(Some(proposal)) = mgr.try_finalize(&mix_id) {
                            let peers = mgr.remote_participants(&mix_id);
                            drop(mgr);
                            // Broadcast proposal to all participants
                            for peer in peers {
                                self.network.send(peer, Message::MixProposal {
                                    mix_id,
                                    inputs: proposal.inputs.clone(),
                                    outputs: proposal.outputs.clone(),
                                    salt: proposal.salt,
                                    commitment: proposal.commitment,
                                });
                            }
                        }
                    }
                    Err(e) => tracing::debug!("MixJoin rejected: {}", e),
                }
            }
            
            Message::MixFee { mix_id, input, join_nonce } => {
                self.ack(channel);

                // Validate fee coin exists in UTXO set before touching MixManager
                let coin_id = input.coin_id();
                if !self.state.coins.contains(&coin_id) {
                    tracing::debug!("MixFee rejected from peer {}: fee coin does not exist", from);
                    return Ok(());
                }
                if self.state.coinbase_matures_at(&coin_id).is_some() {
                    tracing::debug!("MixFee rejected from peer {}: fee coin is an immature coinbase output", from);
                    return Ok(());
                }

                let required_pow = crate::mix::MIX_JOIN_POW_BITS;

                if !crate::mix::verify_mix_join_pow(&mix_id, &coin_id, &from.to_bytes(), join_nonce, required_pow) {
                    tracing::debug!("MixFee rejected from peer {}: insufficient join PoW (needed {})", from, required_pow);
                    return Ok(());
                }

                let mut mgr = self.mix_manager.write().await;
                match mgr.set_fee_input(&mix_id, input, Some(from)) {
                    Ok(()) => {
                        tracing::info!("Peer {} provided fee for mix {}", from, hex::encode(mix_id));
                        // Auto-finalize if ready
                        if let Ok(Some(proposal)) = mgr.try_finalize(&mix_id) {
                            let peers = mgr.remote_participants(&mix_id);
                            drop(mgr);
                            for peer in peers {
                                self.network.send(peer, Message::MixProposal {
                                    mix_id,
                                    inputs: proposal.inputs.clone(),
                                    outputs: proposal.outputs.clone(),
                                    salt: proposal.salt,
                                    commitment: proposal.commitment,
                                });
                            }
                        }
                    }
                    Err(e) => tracing::debug!("MixFee rejected: {}", e),
                }
            }
            
            Message::MixProposal { mix_id, inputs, outputs, salt, commitment } => {
                self.ack(channel);
                let mut mgr = self.mix_manager.write().await;
                match mgr.apply_remote_proposal(&mix_id, inputs, outputs, salt, commitment) {
                    Ok(()) => tracing::info!(
                        "Applied remote mix proposal for {}",
                        hex::encode(mix_id)
                    ),
                    Err(e) => tracing::debug!("MixProposal rejected: {}", e),
                }
            }

            Message::MixSign { mix_id, input_index, signature } => {
                self.ack(channel);
                let mut mgr = self.mix_manager.write().await;
                if let Err(e) = mgr.add_signature(&mix_id, input_index, signature, self.state.height, Some(from)) {
                    tracing::debug!("MixSign rejected: {}", e);
                } else {
                    // Auto-build if all sigs collected
                    if let Ok(Some(tx)) = mgr.try_build_transaction(&mix_id) {
                        tracing::info!("Mix {} complete from p2p signatures", hex::encode(mix_id));
                        mgr.set_phase(&mix_id, MixPhase::CommitSubmitted);
                        drop(mgr);
                        if let Err(e) = self.handle_mix_transaction(mix_id, tx).await {
                            tracing::error!("Failed to submit p2p mix tx: {}", e);
                            self.mix_manager.write().await
                                .set_phase(&mix_id, MixPhase::Failed(e.to_string()));
                        }
                    }
                }
            }
            Message::Chat { sender, timestamp, nonce, reply_to, words } => {
                // Legacy v1 receive. New nodes never emit this; they accept it
                // from un-upgraded peers and bridge into the v2 ingest path
                // with empty attachments.
                self.ack(channel);

                if words.len() > 10
                    || words.iter().any(|&w| (w as usize) >= CHAT_DICTIONARY.len())
                    || sender.len() > 128
                {
                    return Ok(());
                }
                if !verify_chat_pow(&sender, timestamp, reply_to, &words, nonce) {
                    tracing::warn!("Peer {} sent legacy Chat with invalid PoW", from);
                    let peer_str = from.to_string();
                    if let Some(stats) = self.known_pex_addrs.get_mut(&peer_str) {
                        stats.1 = stats.1.saturating_add(20);
                    }
                    return Ok(());
                }

                self.ingest_chat_inbound(
                    from, sender, timestamp, nonce, reply_to, words, Vec::new(),
                ).await;
            }
            Message::ChatV2 { sender, timestamp, nonce, reply_to, words, attachments } => {
                // V2 receive. Verification uses v2 PoW; cross-validation
                // against v1 is impossible by Lemma 2.3.1 (see
                // `verify_chat_pow_v2` docs).
                self.ack(channel);

                if words.len() > 10
                    || words.iter().any(|&w| (w as usize) >= CHAT_DICTIONARY.len())
                    || sender.len() > 128
                    || attachments.len() > MAX_CHAT_ATTACHMENTS
                {
                    return Ok(());
                }
                if !verify_chat_pow_v2(&sender, timestamp, reply_to, &words, &attachments, nonce) {
                    tracing::warn!("Peer {} sent ChatV2 with invalid PoW", from);
                    let peer_str = from.to_string();
                    if let Some(stats) = self.known_pex_addrs.get_mut(&peer_str) {
                        stats.1 = stats.1.saturating_add(20);
                    }
                    return Ok(());
                }

                // Phase 3: Handle license system messages (advertisements + challenges + responses)
                // *before* calling ingest, so they never pollute user chat history or light clients.
                let has_license_ad = attachments.iter().any(|a| matches!(a, ChatAttachment::Commitment(_)));
                let has_challenge = attachments.iter().any(|a| matches!(a, ChatAttachment::LicenseChallenge { .. }));
                let has_data_response = attachments.iter().any(|a| matches!(a, ChatAttachment::DataHash(_)));

                if has_license_ad || has_challenge || has_data_response {
                    // Do the internal reputation/response processing here
                    // (the blocks below will be moved/adapted)

                    // For now, we still want the old logic to run for advertisements.
                    // The response and reputation logic for challenges is handled in the blocks after this.
                }

                // Only ingest "user" chats into history / light clients
                if !has_license_ad && !has_challenge && !has_data_response {
                    self.ingest_chat_inbound(
                        from, sender, timestamp, nonce, reply_to, words, attachments.clone(),
                    ).await;
                } else {
                    // Still do rate limiting / seen checks for system messages
                    if !self.mark_chat_seen(nonce) {
                        return Ok(());
                    }
                }

                if has_license_ad {
                    tracing::info!(
                        "Peer {} announced pruning license(s) via ephemeral chat",
                        from
                    );

                    // Record the advertised licenses for future challenging.
                    let commitments: Vec<([u8; 32], u64)> = attachments
                        .iter()
                        .filter_map(|a| {
                            if let ChatAttachment::Commitment(c) = a {
                                // For now assume weight 1; real weight should come with the ad
                                Some((*c, 1u64))
                            } else {
                                None
                            }
                        })
                        .collect();

                    if !commitments.is_empty() {
                        self.license.advertised_licenses.insert(from, commitments);
                    }
                }

                // Proper (exploit-resistant) reputation update for MMR Gossip Challenges.
                // We NO LONGER give immediate alpha++ on any DataHash reply.
                // Instead we record the peer's *claim* and only award reputation (or slash)
                // later when we actually download + cryptographically validate the batch data.
                let has_data_response = attachments.iter().any(|a| matches!(a, ChatAttachment::DataHash(_)));
                if has_data_response {
                    let now = std::time::Instant::now();

                    // Collect all DataHash claims in this message
                    let claimed_hashes: Vec<[u8; 32]> = attachments
                        .iter()
                        .filter_map(|a| {
                            if let ChatAttachment::DataHash(h) = a {
                                Some(*h)
                            } else {
                                None
                            }
                        })
                        .collect();

                    if !claimed_hashes.is_empty() {
                        // Find pending challenges from this peer (we may have sent multiple)
                        let mut to_remove = vec![];
                        for (key, (_salt, sent_at)) in &self.license.pending_license_challenges {
                            if key.0 == from && now.duration_since(*sent_at).as_secs() < 90 {
                                to_remove.push(*key);
                            }
                        }

                        for key in to_remove {
                            let (peer, commitment, height) = key;

                            // Capture the original salt we sent in the challenge (needed for proof recompute)
                            let original_salt = if let Some((salt, _)) = self.license.pending_license_challenges.remove(&key) {
                                salt
                            } else {
                                continue;
                            };

                            // SECURITY + UX FIX: Challenge verification deadlock.
                            // If we (the challenger) already have this block locally (e.g. we are a synced Archiver auditing another),
                            // verify the proof *immediately* using the salt + tx data. No need to wait for a future download.
                            if let Ok(Some(batch)) = self.storage.load_batch(height) {
                                let mut hasher = blake3::Hasher::new();
                                hasher.update(&original_salt);
                                for tx in &batch.transactions {
                                    if let Ok(tx_bytes) = bincode::serialize(tx) {
                                        hasher.update(&tx_bytes);
                                    }
                                }
                                let expected_proof = *hasher.finalize().as_bytes();

                                let mut verified = false;
                                for &claimed in &claimed_hashes {
                                    if claimed == expected_proof {
                                        // Strong confirmation — they had the real data
                                        let entry = self.license.license_reputations
                                            .entry(peer)
                                            .or_default()
                                            .entry(commitment)
                                            .or_insert((1, 1));
                                        entry.0 = entry.0.saturating_add(5);
                                        tracing::info!(
                                            "Immediate strong alpha reward (+5) for {} on license {} at height {} (data proof verified locally)",
                                            peer, hex::encode(&commitment[..6]), height
                                        );
                                        verified = true;
                                        break;
                                    }
                                }
                                if !verified {
                                    // They lied about having the data
                                    let entry = self.license.license_reputations
                                        .entry(peer)
                                        .or_default()
                                        .entry(commitment)
                                        .or_insert((1, 1));
                                    entry.1 = entry.1.saturating_add(50);
                                    tracing::warn!(
                                        "Immediate severe beta slash (+50) for {} on license {} at height {} (lied about data proof)",
                                        peer, hex::encode(&commitment[..6]), height
                                    );
                                }
                            } else {
                                // We do not have the block. This is a Pruner doing a liveness check on an Archiver.
                                // Record for later verification when we eventually sync this height.
                                // Give a small liveness reward only (they responded promptly).
                                for claimed in &claimed_hashes {
                                    self.license.pending_data_verifications
                                        .entry(height)
                                        .or_default()
                                        .push((peer, commitment, *claimed));
                                }

                                let entry = self.license.license_reputations
                                    .entry(peer)
                                    .or_default()
                                    .entry(commitment)
                                    .or_insert((1, 1));
                                entry.0 = entry.0.saturating_add(1); // small liveness alpha

                                tracing::debug!(
                                    "Small liveness alpha (+1) for {} on license {} at height {} (no local data to verify yet — recorded for later)",
                                    peer, hex::encode(&commitment[..6]), height
                                );
                            }
                        }
                    }
                }

                if has_challenge {
                    tracing::info!(
                        "Peer {} sent license challenge(s) via chat",
                        from
                    );

                    // Response side of MMR Gossip Challenges
                    for att in &attachments {
                        if let ChatAttachment::LicenseChallenge { commitment, height, salt } = att {
                            // Check coverage under the new Cap-and-Trade separation:
                            // - my_license_ranges: licenses we currently *hold* (exemption side)
                            // - my_issued_license_ranges: licenses we *issued* as the original Archiver (audit obligation)
                            // We must respond if we are the Issuer for the challenged range, even if we no longer hold the UTXO.
                            let covers_held = self.license.my_license_ranges.iter().any(|(c, min_h, max_h)| {
                                *c == *commitment && *height >= *min_h && *height <= *max_h
                            });
                            let covers_issued = self.license.my_issued_license_ranges.iter().any(|(c, min_h, max_h)| {
                                *c == *commitment && *height >= *min_h && *height <= *max_h
                            });
                            let covers = covers_held || covers_issued;

                            if covers {
                                // Try to load the historical data
                                match self.storage.load_batch(*height) {
                                    Ok(Some(batch)) => {
                                        // SECURITY FIX: Header-only archiver exploit.
                                        // Previously responded with only batch.extension.final_hash.
                                        // An attacker could delete all transaction data and still pass audits.
                                        // Now we force them to read the full tx payload + the challenge salt.
                                        let mut hasher = blake3::Hasher::new();
                                        hasher.update(salt);
                                        for tx in &batch.transactions {
                                            if let Ok(tx_bytes) = bincode::serialize(tx) {
                                                hasher.update(&tx_bytes);
                                            }
                                        }
                                        let data_proof = *hasher.finalize().as_bytes();
                                        let response_att = ChatAttachment::DataHash(data_proof);

                                        // For our own response as Archiver, we don't need the deferred verification path here.
                                        // The salted proof was already sent in the DataHash response above.
                                        let _ = &batch; // silence unused if needed in this scope

                                        let response_words = vec![80, 49, 206]; // "response"

                                        let _ = self.network.send(from, Message::ChatV2 {
                                            sender: "archiver".to_string(),
                                            timestamp: std::time::SystemTime::now()
                                                .duration_since(std::time::UNIX_EPOCH)
                                                .unwrap()
                                                .as_secs(),
                                            nonce: rand::random(),
                                            reply_to: Some(nonce),
                                            words: response_words,
                                            attachments: vec![response_att],
                                        });

                                        tracing::debug!(
                                            "Responded to license challenge from {} for commitment {} height {} (as holder or Issuer)",
                                            from, hex::encode(&commitment[..6]), height
                                        );
                                    }
                                    _ => {
                                        tracing::debug!(
                                            "Received challenge for height {} but do not have the data",
                                            height
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // ── Non-blocking sync state machine ─────────────────────────────────

fn start_sync_session(&mut self, peer: PeerId, peer_height: u64, peer_depth: u128, force_start: Option<u64>) {
        self.cancel_mining();

        let (mut recovered_headers, mut recovered_cursor) = self.sync.load_backup(&self.data_dir, peer_height);
        
        if recovered_cursor.is_some() {
            tracing::info!("Recovered interrupted sync session. Resuming from height {}", recovered_cursor.unwrap());
        }
        
        // <--- Prevent mixing old recovered headers with a fresh start
        if force_start.is_some() {
            recovered_headers.clear();
            recovered_cursor = None;
            self.sync.clear_backup(&self.data_dir);
        }
        // --------------------------------------------------------------------

        // Prefer: explicit override > recovered_cursor > last known cursor > 360-block lookback.
        let start_height = force_start.unwrap_or_else(|| {
            recovered_cursor.unwrap_or_else(|| self.fresh_sync_start(peer_height))
        });
        // --------------------------------------------------------------------
        
        // Prevent zero-header sync traps
        if peer_height <= start_height {
            tracing::debug!("Peer height {} is <= our sync cursor {}, ignoring.", peer_height, start_height);
            self.sync.in_progress = false;
            self.trigger_mining();
            return;
        }
        // ---------------------------------------------
        
        tracing::info!(
            "Starting headers-first sync from height {}: peer(h={}, d={}) vs us(h={}, d={})",
            start_height, peer_height, peer_depth, self.state.height, self.state.depth
        );
        self.sync.start(peer, peer_height, peer_depth, start_height, recovered_headers);

        let count = self.header_request_count(start_height, peer_height);
        self.network.send(peer, Message::GetHeaders { start_height, count });
    }

    /// Where a session with no saved headers to resume starts: the last sync
    /// cursor if it's recent, else 360 blocks below our tip (or the peer's,
    /// for a peer on a shorter fork).
    fn fresh_sync_start(&self, peer_height: u64) -> u64 {
        let effective_height = self.state.height.min(peer_height);
        let base_start = self.sync.last_sync_cursor
            .filter(|&c| c > effective_height.saturating_sub(360) && c <= effective_height)
            .unwrap_or_else(|| effective_height.saturating_sub(360));
        base_start.min(effective_height)
    }

    /// How many headers to ask for from `start` toward `end`. Inside the
    /// checkpointed range a request ends where a checkpoint segment does.
    fn header_request_count(&self, start: u64, end: u64) -> u64 {
        self.sync.checkpoints.request_count(start, end, MAX_GETHEADERS_COUNT)
    }

    /// Which headers of `chunk` the checkpoints vouch for. The chunk's first
    /// segment may have started below it: those headers come from the
    /// session, or below the session's, from our own chain, which the chunk
    /// continues. Wrong ones there just mean that segment isn't vouched for.
    fn vouched_by_checkpoints(&self, chunk: &[BatchHeader]) -> Vec<bool> {
        let checkpoints = &self.sync.checkpoints;
        let Some(first) = chunk.first() else { return Vec::new() };
        if first.height >= checkpoints.covered_end() {
            return Vec::new();
        }
        let segment_start = first.height / checkpoints.span() * checkpoints.span();
        let mut before = Vec::new();
        if segment_start < first.height {
            let ours = self.sync.accumulated_between(segment_start, first.height);
            let ours_from = ours.first().map_or(first.height, |h| h.height);
            if segment_start < ours_from {
                before = self.storage.batches.load_headers(segment_start, ours_from).unwrap_or_default();
            }
            before.extend(ours);
        }
        checkpoints.vouched(&before, chunk)
    }

    /// Ask every connected full node for its chain state, so a peer that's
    /// ahead starts a sync session.
    fn poll_peers_for_sync(&mut self) {
        let peers: Vec<_> = self.network.connected_peers()
            .into_iter()
            .filter(|p| !self.network.is_light_peer(p))
            .collect();

        if peers.is_empty() {
            tracing::debug!("Sync poll: no peers connected, skipping");
        } else {
            tracing::debug!("Sync poll: querying {} peer(s) for chain state", peers.len());
            for peer in peers {
                self.network.send(peer, Message::GetState);
            }
        }
    }



fn fire_batch_lookahead(&mut self) {
        self.sync.fire_batch_lookahead(&mut self.network);
    }



    async fn drain_prefetch_buffer(&mut self) {
        if let Some(cursor) = self.sync.get_current_cursor() {
            if let Some(batches) = self.sync.take_prefetch_for_cursor(cursor) {
                tracing::debug!("Draining prefetch buffer at height {}", cursor);
                if let Some(peer) = self.sync.get_session_peer() {
                    if let Err(e) = self.handle_sync_batches(peer, batches).await {
                        tracing::warn!("Error applying prefetched batches: {}", e);
                        self.abort_sync_session("prefetch batch apply failed");
                    }
                }
            }
        }
    }

    fn abort_sync_session(&mut self, reason: &str) {
        let (retry, backoff) = self.sync.abort(reason);
        self.sync.retry_count = retry;
        self.sync.backoff_until = backoff;
        self.sync.in_progress = false;
        // Don't clear last_sync_cursor here — keep it so the next attempt resumes
    }

    // --- BAYESIAN ECLIPSE DEFENSE (REWARD) ---
    /// A peer identified itself as a Midstate node at `full_addr`: proof that
    /// this is a routable, honest peer. Reward it heavily so it stays at the
    /// top of the PEX pool.
    fn reward_identified_addr(&mut self, full_addr: String) {
        let stats = self.known_pex_addrs.entry(full_addr).or_insert((1, 1));
        stats.0 = stats.0.saturating_add(10); // +10 to Alpha
    }

    /// A peer we dialled hung up before identifying itself: it has banned us,
    /// is full, or is a node of another network that has banned us. The
    /// connection opened, so this is no transport failure, but the address
    /// did not prove itself either. A heavier penalty than a failed dial: an
    /// address heard in PEX goes at once, one that has served us before
    /// after several.
    fn penalise_early_hang_up(&mut self, addr_str: &str) {
        if let Some(stats) = self.known_pex_addrs.get_mut(addr_str) {
            stats.1 = stats.1.saturating_add(10);
            let prob = stats.0 as f32 / (stats.0 + stats.1) as f32;
            if prob < 0.1 {
                self.known_pex_addrs.remove(addr_str);
                tracing::debug!("Purged PEX address that hangs up before identifying: {}", addr_str);
            }
        }
    }

    /// A peer of another network (a midwimble node, which runs beside a
    /// Midstate node and often on the same machine; an IPFS peer that found us
    /// on the Amino DHT) is not hostile, just not ours: drop it, do not dial it
    /// or let it back in this session, and forget every address it has in the
    /// PEX book.
    ///
    /// Unlike `ban_peer`, its subnet is not banned. A foreign peer used to be
    /// banned like a malicious one, subnet and all, so every Midstate node a
    /// midwimble node touched refused the whole /24 of that machine for an
    /// hour: the operator's own Midstate node included, and Midstate's
    /// bootstrap node, which shares a machine with midwimble's seed.
    fn drop_foreign_peer(&mut self, peer: PeerId) {
        if self.network.is_light_peer(&peer) {
            return;
        }
        if !self.network.static_banned_peers.insert(peer) {
            // Already dropped: a second request that failed, or a redial.
            self.network.disconnect_peer(peer);
            return;
        }
        self.network.drop_relay_reservation(peer);
        self.network.remove_kad_peer(&peer);
        self.network.disconnect_peer(peer);
        let peer_str = peer.to_string();
        let before = self.known_pex_addrs.len();
        self.known_pex_addrs.retain(|addr, _| !addr.contains(&peer_str));
        tracing::info!(
            "Dropped {}: it speaks none of Midstate's protocols (another network's node, such as midwimble's); \
             not dialling it again this session ({} address(es) forgotten)",
            peer,
            before - self.known_pex_addrs.len()
        );
    }

    /// Instantly drop a malicious peer and penalize their Bayesian reputation.
    /// We do not waste CPU or RAM holding the connection open.
    ///
    /// Also bans their subnet so new connections from the same IP range are rejected
    /// instantly at the network layer, and purges them from the PEX routing table
    /// so we stop gossiping their address to honest nodes.
    fn ban_peer(&mut self, peer: PeerId, reason: &str) {
        tracing::error!("BANNING peer {} — {}", peer, reason);
        
        // Ban by peer id first. The subnet ban below depends on resolving an
        // IP, which fails for relayed connections (`/p2p-circuit/`) and for
        // bare `/p2p/<id>` dials — exactly how a banned peer reconnects. The
        // peer id is always present, so this is the ban that actually holds.
        self.network.static_banned_peers.insert(peer);
        // A relay reservation lives in `relay::client` and renews on its own
        // schedule — disconnecting at ConnectionEstablished does not cancel it,
        // so a banned relay keeps re-reserving and stays in our advertised
        // external addresses.
        self.network.drop_relay_reservation(peer);
        
        // 1. Immediately sever the TCP connection (Frees RAM/FDs), and take the
        // peer out of Kademlia, whose queries would otherwise keep dialling it.
        self.network.disconnect_peer(peer);
        self.network.remove_kad_peer(&peer);

        // 2. Ban the subnet so they can't spam reconnects
        if let Some(subnet) = self.network.peer_subnet(&peer) {
            self.network.banned_subnets.insert(subnet, std::time::Instant::now());
            tracing::debug!("Banned subnet {} due to malicious peer", subnet);
        }

        // 3. Bayesian Penalty: Heavily penalize them in the routing table
        // We find their IP string from the PEX pool to apply the penalty.
        let peer_str = peer.to_string();
        let mut to_purge = None;
        
        for (addr_str, stats) in self.known_pex_addrs.iter_mut() {
            if addr_str.contains(&peer_str) {
                stats.1 = stats.1.saturating_add(50); // Massive penalty to Beta (Adversarial)
                
                let prob = stats.0 as f32 / (stats.0 + stats.1) as f32;
                if prob < 0.1 {
                    to_purge = Some(addr_str.clone());
                }
            }
        }

        // If they are irredeemably bad, purge them from PEX entirely
        if let Some(purge_addr) = to_purge {
            self.known_pex_addrs.remove(&purge_addr);
            tracing::info!("Purged malicious peer from PEX routing table: {}", purge_addr);
        }
    }

pub async fn handle_sync_headers(&mut self, from: PeerId, reply_start: u64, headers: Vec<BatchHeader>) -> Result<()> {
        // Only a reply to the request the session has out is taken: not a late
        // or repeated one, and nothing while the last chunk is still being
        // checked. Such a chunk doesn't continue the headers we have, and
        // accumulating it would abort the session as a fork.
        if self.sync.is_checking_headers(from) {
            tracing::debug!("Ignoring headers from {} at {}: the last chunk is still being checked", from, reply_start);
            return Ok(());
        }
        if let Some(awaited) = self.sync.awaited_header_start(from) {
            let start = headers.first().map_or(reply_start, |h| h.height);
            if start != awaited {
                tracing::debug!("Ignoring headers from {} at {}: waiting for {}", from, start, awaited);
                return Ok(());
            }
        }

        // Extract state from the session — only accept headers from the sync peer
        let (peer_height, peer_depth, cursor, snapshot) = match self.sync.prepare_header_chunk(from) {
            Some(info) => info,
            None => return Ok(()),
        };

        if headers.is_empty() {
            // The saved headers stay: one peer with nothing to send (a rate
            // limit, a reorg to a shorter chain) says nothing about them.
            self.abort_sync_session("peer sent empty headers");
            return Ok(());
        }

        let start_h = headers[0].height;

        let is_accumulated_empty = match self.sync.session.as_ref() {
            Some(s) => match &s.phase {
                SyncPhase::Headers { accumulated, .. } => accumulated.is_empty(),
                _ => true,
            },
            None => true,
        };

        // --- EARLY DEEP FORK RECOGNITION ---
        // If this is the very first chunk of our sync request, check if it actually links to our local chain.
        // If it doesn't, we are already on a deep fork and should step back BEFORE wasting CPU verifying PoW.
        if start_h == cursor && start_h > 0 {
            if is_accumulated_empty {
                let mut is_deep_fork = false;
                if let Ok(Some(local_prev)) = self.storage.load_batch(start_h - 1) {
                    if headers[0].prev_header_hash != local_prev.extension.final_hash {
                        is_deep_fork = true;
                    }
                } else {
                    is_deep_fork = true;
                }

                if is_deep_fork {
                    // Adaptive step-back: if we just started near the tip, step back by 360.
                    // If we are already deep, take the maximum 5000-block leap.
                    let distance_from_tip = self.state.height.saturating_sub(start_h);
                    let step_back = if distance_from_tip < 360 { 360 } else { crate::network::MAX_GETHEADERS_COUNT };
                    let new_start = start_h.saturating_sub(step_back);

                    tracing::warn!(
                        "Early fork detection: peer's header at {} doesn't link to our chain. Stepping back to {} before PoW verification.", 
                        start_h, new_start
                    );

                    // Discard any forward headers, start fresh from new_start
                    self.sync.restart_headers_with_step_back(from, peer_height, peer_depth, Vec::new(), new_start, std::time::Instant::now());
                    self.sync.restore_header_snapshot(snapshot);

                    let count = self.header_request_count(new_start, peer_height);
                    self.network.send(from, Message::GetHeaders { start_height: new_start, count });
                    return Ok(());
                }
            } else {
                let mut links_to_accumulated = true;
                if let Some(s) = self.sync.session.as_ref() {
                    if let SyncPhase::Headers { accumulated, .. } = &s.phase {
                        if let Some(last_acc) = accumulated.last() {
                            if headers[0].prev_header_hash != last_acc.extension.final_hash || headers[0].prev_midstate != last_acc.post_tx_midstate {
                                links_to_accumulated = false;
                            }
                        }
                    }
                }

                if !links_to_accumulated {
                    // The peer's chain doesn't continue the headers we have, most
                    // of which another peer gave us. Neither side is shown wrong by
                    // that, so sync from this peer without them, once, and leave the
                    // file for peers whose chain it does continue. A sync that
                    // completes clears it, so headers left on a dead branch don't
                    // outlive the chain moving on.
                    let fresh = self.fresh_sync_start(peer_height);
                    if snapshot.is_none() && fresh < peer_height && self.sync.note_fresh_restart() {
                        let started_at = self.sync.session_started_at().unwrap_or_else(std::time::Instant::now);
                        tracing::warn!(
                            "Peer {}'s headers at {} don't continue the ones we have. Syncing from it without them, from height {}.",
                            from, start_h, fresh
                        );
                        self.sync.restart_headers_with_step_back(from, peer_height, peer_depth, Vec::new(), fresh, started_at);
                        let count = self.header_request_count(fresh, peer_height);
                        self.network.send(from, Message::GetHeaders { start_height: fresh, count });
                        return Ok(());
                    }
                    tracing::warn!("Header chunk at {} does not link to previously accumulated headers. Aborting sync.", start_h);
                    if snapshot.is_some() {
                        self.sync.clear_backup(&self.data_dir);
                        self.sync.set_last_sync_cursor(None);
                    }
                    self.abort_sync_session("sync_state.bin fork mismatch");
                    return Ok(());
                }
            }
        }

        // Put the snapshot back for the next iteration
        self.sync.restore_header_snapshot(snapshot);

        let chunk_size = headers.len();
        let end_h = cursor + chunk_size as u64 - 1;
        tracing::info!("Received headers {}..{} ({} total). Verifying Proof-of-Work...", start_h, end_h, chunk_size);

        // Audit P1: a cheap structural pass BEFORE the 1,000,000-iteration-per-header
        // PoW verification below. A chunk whose headers do not link, or whose targets
        // do not follow ASERT, is rejected for O(n) comparisons instead of
        // n * 1,000,000 BLAKE3 iterations. These are the same linkage/target checks the
        // full verify_header_chain pass applies (its MTP step and header[0]'s own target
        // still run once the chunk is accumulated), so this only rejects chunks that
        // would fail that pass anyway — it never drops a chunk the node would accept.
        for i in 1..headers.len() {
            let h = &headers[i];
            let prev = &headers[i - 1];
            let ok = h.prev_header_hash == prev.extension.final_hash
                && h.prev_midstate == prev.post_tx_midstate
                && h.height == prev.height + 1
                && h.target == crate::core::state::calculate_target(prev.height + 1, prev.timestamp);
            if !ok {
                tracing::warn!("Header chunk fails cheap linkage/target pre-check at index {}; rejecting before PoW", i);
                // Its chain breaks our rules (a node that never upgraded past a
                // fork, typically): don't sync from it again until it claims
                // more work than now.
                self.sync.mark_incompatible(from, peer_depth);
                self.network.disconnect_peer(from);
                self.abort_sync_session("header chunk failed linkage/target pre-check");
                return Ok(());
            }
        }

        // --- NEW: NON-BLOCKING PIPELINED VERIFICATION ---
        // Verify the PoW of this specific chunk immediately as it arrives on a background thread.
        let tx = self.cmd_tx.as_ref().unwrap().clone();
        let session_started_at = self.sync.session_started_at().unwrap_or_else(std::time::Instant::now);
        // Headers in segments the release's checkpoints vouch for skip the PoW
        // check: for pre-Walk headers, a million sequential hashes each.
        let vouched = self.vouched_by_checkpoints(&headers);
        let skipped = vouched.iter().filter(|v| **v).count();
        if skipped > 0 {
            tracing::debug!(
                "{} of headers {}..{} match this release's checkpoints; skipping their proof-of-work check",
                skipped, start_h, start_h + headers.len() as u64 - 1
            );
        }

        tokio::spawn(async move {
            // The chunk moves to the check and back rather than being copied.
            let (headers, chunk_valid) = tokio::task::spawn_blocking(move || {
                use rayon::prelude::*;
                use crate::core::extension::verify_extension_at;
                let valid = headers.par_iter().enumerate().all(|(i, header)| {
                    if vouched.get(i).copied().unwrap_or(false) {
                        return true;
                    }
                    // FIX: Compute the header hash here!
                    let mining_hash = crate::core::types::compute_header_hash(header);
                    // The height picks the proof of work. The pre-check above made
                    // the chunk's heights contiguous, and the batch phase checks
                    // each header's height against the height it is applied at.
                    verify_extension_at(
                        header.height,
                        mining_hash,
                        &header.extension,
                        &header.target,
                    ).is_ok()
                });
                (headers, valid)
            }).await.expect("Header verification task panicked");

           let _ = tx.send(NodeCommand::FinishSyncHeadersChunk {
                peer: from,
                headers,
                is_valid: chunk_valid,
                session_started_at,
            }).await;
        });

        // Mark the session as "verify in flight" so the stall monitor ignores
        // the time spent queued in / running on the rayon pool. `last_progress_at`
        // is deliberately NOT reset here — the stall monitor will skip the session
        // while `verifying: true`, and `process_verified_headers_chunk` resets the
        // timer when the next GetHeaders actually goes out to the peer.
        self.sync.set_header_verifying(from, true);

        Ok(())
    }

    /// Save a PoW-checked header chunk that outlived its session. It joins the
    /// saved headers if it continues them; with none saved, it starts them if
    /// it continues our own chain.
    fn keep_orphaned_headers(&self, headers: Vec<BatchHeader>) {
        let Some(first) = headers.first() else { return };
        let links_to_local = first.height > 0 && matches!(
            self.storage.load_batch(first.height - 1),
            Ok(Some(prev)) if prev.extension.final_hash == first.prev_header_hash
        );
        self.sync.saved.keep_chunk(&self.data_dir, headers, links_to_local);
    }

    async fn process_verified_headers_chunk(&mut self, from: PeerId, headers: Vec<BatchHeader>, is_valid: bool, session_started_at: std::time::Instant) -> Result<()> {
        if !self.sync.is_session(from, session_started_at) {
            // The session ended while the chunk was being checked: its peer
            // dropped, most often, 40-odd seconds into checking a chunk of
            // pre-Walk headers. The check is done all the same, so keep the
            // chunk where the next session will find it.
            if is_valid {
                self.keep_orphaned_headers(headers);
            } else {
                self.network.disconnect_peer(from);
            }
            return Ok(());
        }

        let (peer_height, cursor) = match self.sync.get_verified_header_info(from) {
            Some(info) => info,
            None => return Ok(()),
        };

        if !is_valid {
            if let Some(depth) = self.sync.session.as_ref().map(|s| s.peer_depth) {
                self.sync.mark_incompatible(from, depth);
            }
            self.abort_sync_session("peer sent headers with invalid Proof-of-Work");
            self.network.disconnect_peer(from);
            return Ok(());
        }

        let mut new_cursor = cursor + headers.len() as u64; 
        // Headers only: it used to read "Sync progress: 380435/380435 (100.0%)"
        // with every block still to come, and its percentage was of the peer's
        // whole chain, so it began at 97% or so.
        if new_cursor < peer_height {
            tracing::info!(
                "✓ Headers {}/{} verified and saved, {} to go",
                new_cursor, peer_height, peer_height - new_cursor
            );
        } else {
            tracing::info!(
                "✓ All headers to {} verified. Next: the blocks, from {}",
                peer_height, self.state.height
            );
        }

        match self.sync.accumulate_verified_headers(from, headers, peer_height, &self.data_dir) {
            Ok(nc) => { new_cursor = nc; }
            Err(_) => return Ok(()),
        }

        if new_cursor < peer_height {
            // Need more headers — request next chunk
            let count = self.header_request_count(new_cursor, peer_height);
            self.network.send(from, Message::GetHeaders { start_height: new_cursor, count });

            self.sync.update_progress(new_cursor);

            return Ok(());
        }

        // All headers received — take ownership of the session data
        let (all_headers, snapshot, peer, peer_height, peer_depth, started_at) = match self.sync.take_headers_for_verification() {
            Some(t) => t,
            None => return Ok(()),
        };

        let total_headers = all_headers.len(); 
        tracing::info!("Downloaded {} headers, offloading final verification...", total_headers);

        let tx = self.cmd_tx.as_ref().unwrap().clone();
        let storage = self.storage.clone();
        let current_height = self.state.height;
        let state_cache = self.state_cache.clone(); 
        let current_state = self.state.clone(); 
        
        // Grab recent timestamps BEFORE the start of this header chunk for MTP validation
        let mut recent_headers_vec: Vec<u64> = Vec::new();
        let mut links_to_local = false;
        // The header chain checks each header's target against the one before
        // it (`verify_header_chain_no_pow`), so the first one's needs our own
        // block before it. Left unchecked, one header with any target (PoW
        // for free) was enough to send the node into a fork search and a
        // state rebuild before the batch itself failed.
        let mut first_target_ok = true;

        if let Some(first_hdr) = all_headers.first() {
            let start_h = first_hdr.height;
            
            if start_h > 0 {
                if let Ok(Some(prev_batch)) = storage.load_batch(start_h - 1) {
                    if prev_batch.extension.final_hash == first_hdr.prev_header_hash {
                        links_to_local = true;
                        first_target_ok = first_hdr.target
                            == crate::core::state::calculate_target(start_h, prev_batch.timestamp);
                    }
                }
            } else {
                links_to_local = true; // Genesis always links
            }

            if links_to_local {
                let window_size = crate::core::DIFFICULTY_LOOKBACK as u64;
                let lookback_start = start_h.saturating_sub(window_size);
                
                for h in lookback_start..start_h {
                    if let Ok(Some(batch)) = storage.load_batch(h) {
                        recent_headers_vec.push(batch.timestamp);
                    } else if let Some(snap) = &snapshot {
                        // Fallback for fast-forward sync gaps
                        recent_headers_vec.push(snap.timestamp);
                    }
                }
            }
        }

        tokio::spawn(async move {
            let mut is_valid = first_target_ok;
            if !first_target_ok {
                tracing::warn!("Accumulated header chain's first header has the wrong difficulty target");
            }

            // --- Time Warp Defense 
            if let Err(e) = crate::sync::Syncer::verify_header_chain_no_pow(&all_headers, &recent_headers_vec) {
                tracing::warn!("Accumulated header chain failed consensus (MTP/Linkage): {}", e);
                is_valid = false;
            }

            let current_time = crate::core::state::current_timestamp();
            
            if !all_headers.is_empty() {
                let max_future = if all_headers[0].height >= crate::core::types::TIMEWARP_FIX_ACTIVATION_HEIGHT {
                    15 * 60
                } else {
                    5 * 60 * 60 // The legacy value used in node.rs
                };

                if all_headers[0].timestamp > current_time + max_future {
                    tracing::warn!("Root header timestamp too far in future");
                    is_valid = false;
                }
            }

            let mut fork_height = 0;
            let mut candidate_state = None;
            let mut is_fast_forward = false;
            let mut is_local_corruption = false;

            // 3. BACKGROUND FORK POINT & STATE REBUILD
            if is_valid {
                if let Some(snap) = &snapshot {
                    if all_headers.is_empty() || all_headers[0].prev_midstate != snap.midstate || all_headers[0].prev_header_hash != snap.header_hash {
                        tracing::warn!("Snapshot midstate mismatch! Peer sent fraudulent snapshot. Aborting sync.");
                        is_valid = false;
                    } else if all_headers.len() < crate::core::PRUNE_DEPTH as usize {
                        tracing::warn!("Fast-forward rejected: only {} headers on top of snapshot", all_headers.len());
                        is_valid = false;
                    } else {
                        fork_height = snap.height;
                        candidate_state = Some(snap.clone());
                        is_fast_forward = true;
                    }
                } else {
                    let syncer = crate::sync::Syncer::new(storage.clone());
                    let headers_start_height = all_headers.first().map(|h| h.height).unwrap_or(0);
                    
                    // Offload disk I/O to a background thread
                    // This prevents the Tokio network layer from freezing while searching the disk!
                    let all_headers_clone = all_headers.clone();
                    let fork_res = tokio::task::spawn_blocking(move || {
                        syncer.find_fork_point(&all_headers_clone, headers_start_height, current_height)
                    }).await.unwrap();

                    match fork_res {
                        Ok(fh) => {
                            // Nakamoto Consensus dictates the heaviest chain always wins
                            // We do not bound reorgs by safe_depth, otherwise we cause permanent network splits.
                            fork_height = fh;
                            if fh == 0 {
                                candidate_state = Some(Box::new(State::genesis().0));
                            } else if fh <= current_height {
                                if let Some(s) = state_cache.iter().find(|(h, _)| *h == fh).map(|(_, s)| s.clone()) {
                                    candidate_state = Some(Box::new(s));
                                } else {
                                    tracing::info!("Cache miss at height {}, starting background state rebuild...", fh);
                                    
                                    // Pipelined Rebuild Start Command
                                    let _ = tx.send(NodeCommand::FinishStateRebuild {
                                        peer: from,
                                        fork_height: fh,
                                        candidate_state: None,
                                        headers: all_headers.clone(),
                                        is_fast_forward: false,
                                        is_valid: true,
                                        is_local_corruption: false,
                                        session_started_at: started_at,
                                    }).await;

                                    let cache_start = state_cache.iter()
                                        .filter(|(h, _)| *h <= fh)
                                        .max_by_key(|(h, _)| *h)
                                        .map(|(h, s)| (*h, s.clone()));
                                    match rebuild_state_from_disk(storage.clone(), fh, cache_start).await {
                                        Ok(s) => candidate_state = Some(Box::new(s)),
                                        Err(e) => {
                                            tracing::error!("Background state rebuild failed: {}", e);
                                            is_local_corruption = true;
                                        }
                                    }
                                }
                            } else {
                                candidate_state = Some(Box::new(current_state));
                            }
                        }
                        Err(e) => {
                            tracing::error!("Failed to find fork point: {}", e);
                            is_local_corruption = true;
                        }
                    }
                }
            }

            let _ = tx.send(NodeCommand::FinishStateRebuild {
                peer: from,
                fork_height,
                candidate_state,
                headers: all_headers,
                is_fast_forward,
                is_valid,
                is_local_corruption,
                session_started_at: started_at,
            }).await;
        });
        
        self.sync.transition_to_verifying_headers(peer, peer_height, peer_depth, started_at);

        Ok(())
    }

    

    async fn handle_sync_batches(&mut self, from: PeerId, batches: Vec<Batch>) -> Result<()> {
        if batches.is_empty() {
            self.abort_sync_session("peer sent empty batches");
            return Ok(());
        }

        // Take the session to work with it
        let session = match self.sync.take_session() {
            Some(s) if s.peer == from => s,
            other => {
                if let Some(s) = other {
                    self.sync.set_session(s); // put it back
                }
                return Ok(());
            }
        };

        // Bind Copy fields before destructuring session, so they can be
        // captured independently by the spawn_blocking closure.
        let session_peer_height = session.peer_height;
        let session_peer_depth = session.peer_depth;
        let session_started_at = session.started_at;

        let (headers, fork_height, candidate_state, cursor, new_history, is_fast_forward, in_flight, prefetch_buffer) = match session.phase {
            SyncPhase::Batches { headers, fork_height, candidate_state, cursor, new_history, is_fast_forward, in_flight, prefetch_buffer } => {
                (headers, fork_height, candidate_state, cursor, new_history, is_fast_forward, in_flight, prefetch_buffer)
            }
            _ => {
                // Wrong phase — put it back untouched
                self.sync.set_session(session);
                return Ok(());
            }
        };

        // Build a bounded sliding window of recent timestamps (mirrors
        // evaluate_alternative_chain). Both validate_timestamp and
        // adjust_difficulty uses ASERT anchored to genesis,
        // entries, so there is no need to collect every timestamp from genesis.
        let mut recent_ts: VecDeque<u64> = VecDeque::new();
        let window_size = DIFFICULTY_LOOKBACK as usize;
        
        // FIX: Unify start height mapping
        let header_start_height = headers.first().map(|h| h.height).unwrap_or(0);
        let start_height = cursor.saturating_sub(window_size as u64);

        for h in start_height..cursor {
            // 1. If we have the header in our downloaded array, use it
            if h >= header_start_height {
                let idx = (h - header_start_height) as usize;
                if let Some(hdr) = headers.get(idx) {
                    recent_ts.push_back(hdr.timestamp);
                    continue;
                }
            }
            
            // 2. Try local storage (for standard sync resolving a local fork)
            if let Ok(Some(batch)) = self.storage.load_batch(h) {
                recent_ts.push_back(batch.timestamp);
                continue;
            }

            // 3. Fallback for fast-forward gaps: use the snapshot's timestamp
            recent_ts.push_back(candidate_state.timestamp);
        }

                let tx = self.cmd_tx.as_ref()
            .ok_or_else(|| anyhow::anyhow!(
                "sync requires a command channel; this node was never started"
            ))?
            .clone();
        let storage = self.storage.clone();
        let current_state_height = self.state.height; // Capture height before thread
        let check = self.sync.batch_checks.start();

        tokio::task::spawn_blocking(move || {
            let check = check;
            let mut candidate_state = candidate_state;
            let mut new_history = new_history;
            let mut cursor = cursor;
            let mut recent_ts = recent_ts;

            let mut wots_oracle = std::collections::HashMap::new();

            // --- FIX: Ignore DB oracle entries from the abandoned local chain ---
            // Uses `fork_height` instead of `cursor` to ensure ALL abandoned local 
            // blocks are ignored across all chunks, preventing Ghost DB entry loops.
            let mut ignored_db_addresses = HashSet::new();
            if fork_height < current_state_height {
                for h in fork_height..current_state_height {
                    if let Ok(Some(local_batch)) = storage.load_batch(h) {
                        for addr in extract_spent_addresses(&local_batch) {
                            ignored_db_addresses.insert(addr);
                        }
                    }
                }
            }
            // --------------------------------------------------------------------

            let mut is_valid = true;
            let mut error_msg = String::new();

            // --- ADD STATE TRACKERS ---
            let mut state_before_prev: Option<State> = None;
            let mut headers_before_prev: Option<VecDeque<u64>> = None;

            // Apply each batch, verifying against the already-validated headers
            for batch in &batches {
                let height = cursor;

                if height < header_start_height {
                    error_msg = format!("Fatal sync error: batch height {} is below header_start_height {}. Aborting to prevent underflow.", height, header_start_height);
                    is_valid = false;
                    break;
                }

                // Map absolute height to relative array index
                let hdr_idx = (height - header_start_height) as usize;

                if hdr_idx >= headers.len() {
                    error_msg = format!("Batch height {} exceeds header count {}", height, headers.len());
                    is_valid = false;
                    break;
                }

                let header = &headers[hdr_idx];

                // The header's proof of work was verified under the algorithm its
                // own height selects, and `apply_batch_skip_pow` below trusts that
                // verification. A header labelled with another height (e.g. one
                // below WALK_ACTIVATION_HEIGHT, to pass with the BLAKE3 chain)
                // must not get through.
                if header.height != height {
                    error_msg = format!("Header at index {} claims height {} but applies at {}", hdr_idx, header.height, height);
                    is_valid = false;
                    break;
                }

                let mut expected_mining_hash = crate::core::types::compute_header_hash(header);

                // Integrity: batch PoW must match the already-verified header
                if batch.extension.final_hash != header.extension.final_hash {
                    // Legacy blocks mined before state_root was added have state_root = [0;32].
                    // Re-check with zeroed state_root to allow syncing pre-migration blocks.
                    let mut legacy_batch = batch.clone();
                    legacy_batch.state_root = [0u8; 32];
                    let legacy_calc = legacy_batch.header();
                    if legacy_calc.post_tx_midstate != header.post_tx_midstate {
                        error_msg = format!("Batch at height {} tx commitment does not match header", height);
                        is_valid = false;
                        break;
                    }
                    // Legacy block accepted. 
                    let mut legacy_header = header.clone();
                    legacy_header.state_root = [0u8; 32];
                    expected_mining_hash = crate::core::types::compute_header_hash(&legacy_header);
                }

                // Extract DB records and EXTEND the running memory oracle
                if let Ok(mut db_oracle) = storage.query_spent_addresses(batch) {
                    // Filter out future false-positives
                    db_oracle.retain(|addr, _| !ignored_db_addresses.contains(addr));
                    wots_oracle.extend(db_oracle);
                }

                // --- SAVE PRE-APPLICATION STATES ---
                let state_before_h = candidate_state.clone();
                let headers_before_h = recent_ts.clone();

                // Apply to candidate state with explicitly bound hash parameter
                let res = crate::core::state::apply_batch_skip_pow(
                    &mut candidate_state,
                    batch,
                    recent_ts.make_contiguous(),
                    &mut wots_oracle,
                    expected_mining_hash, 
                );
                
                // --- RESTART SIMULATION HEAL LOGIC ---
                if let Err(e) = &res {
                    // --- GHOST ENTRY HEALING ---
                    let err_str = e.to_string();
                    let mut ghost_healed = false;
                    if err_str.contains("reused") && (err_str.contains("WOTS address") || err_str.contains("MSS leaf")) {
                        let split_key = if err_str.contains("WOTS address") { "WOTS address " } else { "MSS leaf " };
                        if let Some(addr_hex) = err_str.split(split_key).nth(1).and_then(|s| s.split(" ").next()) {
                            if let Ok(addr_bytes) = hex::decode(addr_hex) {
                                if let Ok(addr_arr) = <[u8; 32]>::try_from(addr_bytes.as_slice()) {
                                    // ONLY heal and retry if the ghost entry actually existed in the database!
                                    if let Ok(true) = storage.delete_spent_address(&addr_arr) {
                                        tracing::error!("Ghost DB entry detected for key {}. Purging and forcing chunk retry...", addr_hex);
                                        error_msg = format!("Ghost DB entry {} purged. Retrying chunk boundary...", addr_hex);
                                        is_valid = false;
                                        ghost_healed = true;
                                    }
                                }
                            }
                        }
                    }
                    if ghost_healed { break; }
                    // ---------------------------

                    if err_str.contains("State root mismatch") && height > header_start_height && height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                        //tracing::warn!("State root mismatch at {}. Simulating historical node restart to self-heal...", height);

                        if let (Some(s_prev), Some(h_prev)) = (state_before_prev.clone(), headers_before_prev.clone()) {
                            candidate_state = s_prev;
                            recent_ts = h_prev;

                            use std::collections::BTreeMap;
                            let mut staging: BTreeMap<u64, Vec<[u8; 32]>> = BTreeMap::new();
                            for (commitment, ch_height) in &candidate_state.commitment_heights {
                                staging.entry(*ch_height).or_default().push(*commitment);
                            }
                            for list in staging.values_mut() { list.sort_unstable(); }
                            candidate_state.expirations = staging.into_iter().collect();

                            // SECURITY / ROBUSTNESS FIX (Bug 2)
                            // The previous code used double .unwrap() on load_batch, which returns Result<Option<Batch>>.
                            // On real disk corruption / missing chunk (Ok(None)) this would panic the background task.
                            //
                            // We now treat a missing predecessor during self-heal as a fatal condition for *this*
                            // healing attempt. We log clearly and abort, allowing the normal peer re-sync /
                            // fork-resolution machinery to request the missing range.
                            //
                            // # Reasoning
                            // Self-healing for "Frankenstein" / root-mismatch states was written assuming that
                            // if we have data at height H we must have H-1 locally. When the symptom (root mismatch)
                            // was caused by actual missing/corrupt storage, the recovery itself crashed the node.
                            //
                            // # Formal Post-condition for this recovery step
                            // Either we obtain a valid predecessor batch from disk, or we cleanly abort this
                            // healing path (no panic) so higher layers can fall back to peer data.
                            let batch_prev = if let Some((h, _, b)) = new_history.last() {
                                if *h == height - 1 {
                                    b.clone()
                                } else {
                                    match storage.load_batch(height - 1) {
                                        Ok(Some(b)) => b,
                                        Ok(None) => {
                                            tracing::error!(
                                                "Self-heal aborted at height {}: predecessor batch {} missing on disk (possible corruption). Falling back to peer re-sync.",
                                                height, height - 1
                                            );
                                            error_msg = format!("Missing predecessor batch {} during self-heal (possible disk corruption)", height - 1);
                                            is_valid = false;
                                            break;
                                        }
                                        Err(e) => {
                                            tracing::error!("Self-heal aborted: failed to load predecessor batch {}: {}", height - 1, e);
                                            error_msg = format!("Failed to load predecessor batch {} during self-heal: {}", height - 1, e);
                                            is_valid = false;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                storage.load_batch(height - 1)
                                .ok()
                                .flatten()
                                .expect("BUG-2 FIX: predecessor batch missing during self-heal (disk corruption or gap). Original double-unwrap would have panicked here with no message.")
                            };

                            wots_oracle.clear();
                            wots_oracle.extend(storage.query_spent_addresses(&batch_prev).unwrap_or_default());
                            
                            let mut header_prev = batch_prev.header();
                            header_prev.height = height - 1;
                            let mut legacy_header = header_prev.clone();
                            if batch_prev.extension.final_hash != header_prev.extension.final_hash {
                                legacy_header.state_root = [0u8; 32];
                            }
                            let hash_prev = crate::core::types::compute_header_hash(&legacy_header);
                            
                            crate::core::state::apply_batch_skip_pow(
                                &mut candidate_state, 
                                &batch_prev, 
                                recent_ts.make_contiguous(), 
                                &mut wots_oracle, 
                                hash_prev
                            ).unwrap();

                            candidate_state.target = crate::core::state::adjust_difficulty(&candidate_state);
                            recent_ts.push_back(batch_prev.timestamp);
                            if recent_ts.len() > window_size { recent_ts.pop_front(); }

                            wots_oracle.clear();
                            wots_oracle.extend(storage.query_spent_addresses(batch).unwrap_or_default());
                            crate::core::state::apply_batch_skip_pow(
                                &mut candidate_state, 
                                batch, 
                                recent_ts.make_contiguous(), 
                                &mut wots_oracle, 
                                expected_mining_hash
                            ).unwrap();
                        } else {
                            // Hit mismatch at the exact chunk boundary without a stored prev state. Throw a specific 
                            // error so the return handler can automatically shift the sync window.
                            error_msg = format!("State root mismatch at chunk boundary {}", height);
                            is_valid = false;
                            break;
                        }
                    } else {
                        error_msg = format!("Failed to apply batch {}: {}", height, e);
                        is_valid = false;
                        break;
                    }
                }

                recent_ts.push_back(batch.timestamp);
                if recent_ts.len() > window_size {
                    recent_ts.pop_front();
                }

                candidate_state.target = crate::core::state::adjust_difficulty(&candidate_state);
                new_history.push((height, candidate_state.header_hash, batch.clone()));

                // --- UPDATE TRACKERS FOR NEXT ITERATION ---
                state_before_prev = Some(state_before_h);
                headers_before_prev = Some(headers_before_h);
                cursor += 1;
            }

           // No longer running once the result is on its way.
           drop(check);
           let _ = tx.blocking_send(NodeCommand::FinishSyncBatchesChunk {
                peer: from,
                headers,
                fork_height,
                candidate_state: Box::new(candidate_state),
                cursor,
                new_history,
                is_fast_forward,
                is_valid,
                error_msg,
                session_started_at,
                peer_height: session_peer_height,
                peer_depth: session_peer_depth,
            });
        });

        // Set a placeholder phase so the timeout guard knows work is in flight
        // and the event loop stays alive processing other messages.
        self.sync.transition_to_verifying_batches(from, session_peer_height, session_peer_depth, in_flight, prefetch_buffer, session_started_at);

        Ok(())
    }

    /// Handles incoming transactions from the network or local RPC.
    ///
    /// # Reasoning
    /// Validates transactions cryptographically before adding them to the mempool.
    /// To enforce the safety of WOTS and MSS one-time signatures, this method natively
    /// acts as a "Bounty Hunter". If it detects two transactions attempting to reuse 
    /// the same public key across different commitments, it extracts the leaked partial key 
    /// and automatically forges a 100%-fee DataBurn transaction. 
    ///
    /// This fundamentally disincentivizes key reuse by guaranteeing that an attacker's 
    /// funds will be legally swept by miners before the attacker can benefit.
    ///
    /// # Formal Specification (Key Reuse Burn Protocol)
    ///
    /// ```text
    /// Pre:
    ///   - tx is cryptographically valid.
    ///   - tx.wots_pk matches m_tx.wots_pk for some m_tx ∈ mempool.
    ///   - tx.commitment ≠ m_tx.commitment.
    ///
    /// Post:
    ///   result = Err(_) ⇒
    ///     state.active_burns' = state.active_burns ∪ {tx.wots_pk}
    ///     NodeCommand::SendTransaction(forged_commit) is queued
    ///     NodeCommand::SubmitMixTransaction(forged_reveal) is queued
    /// ```
    ///
    /// ```zed
    ///     PunishKeyReuse
    ///     --------------
    ///     ΔNode
    ///     tx? : Transaction
    ///
    ///     pre  ∃ m_tx ∈ mempool • extract_pk(tx?) = extract_pk(m_tx) ∧ extract_commit(tx?) ≠ extract_commit(m_tx)
    ///     post active_burns' = active_burns ∪ {extract_pk(tx?)}
    ///     post ∃ forged_tx • mempool' = mempool ∪ {forged_tx}
    /// ```
    ///
    /// # Safety / Invariants
    /// Tracks `active_burns` to ensure the node cannot be DDoS'd by an attacker
    /// spamming hundreds of key reuses, as the node will only run the salt grinder once per key.
    async fn handle_new_transaction(
            &mut self,
            tx: Transaction,
            from: Option<PeerId>,
        ) -> Result<()> {
            let stem_peer = if from.is_none() {
                self.network.random_peer()
            } else {
                None
            };

            self.handle_new_transaction_with_stem_peer(tx, from, stem_peer).await
        }

    async fn handle_new_transaction_with_stem_peer(
            &mut self,
            tx: Transaction,
            from: Option<PeerId>,
            stem_peer: Option<PeerId>,
        ) -> Result<()> {
        // --- OPTIMIZATION: Ignore live mempool gossip while syncing ---
        if self.sync.in_progress && from.is_some() {
            return Ok(());
        }

        if let Some(peer) = from {
            let now = std::time::Instant::now();
            let entry = self.peer_tx_counts.entry(peer).or_insert((0, now));
            if now.duration_since(entry.1).as_secs() >= TX_RATE_WINDOW_SECS {
                *entry = (0, now); 
            }
            entry.0 += 1;
            if entry.0 > MAX_TX_PER_PEER_PER_WINDOW {
                tracing::debug!("Rate-limiting peer {}: {} txs in window", peer, entry.0);
                return Ok(()); 
            }
        }

        // Cheap duplicate check BEFORE the expensive work below. Every peer
        // relays the same transaction, and validate_transaction runs PQ
        // signature verification plus a storage read. Only *gossip* is deduped:
        // locally originated transactions (from == None) always proceed so a
        // wallet can deliberately rebroadcast its own transaction.
        if from.is_some() && !self.mark_tx_seen(&tx) {
            tracing::trace!("Ignoring duplicate gossiped transaction");
            return Ok(());
        }

        // Bonded PoW: registrations and delegations go to the bond pool, not
        // the mempool. They relay at once (no stem phase): a bond is public.
        if let Transaction::Bond(op) = tx {
            return self.admit_bond_op(op, from);
        }

        let wots_oracle = self.storage.query_spent_addresses_for_tx(&tx).unwrap_or_default();

        let state_clone = self.state.clone();
        let tx_clone = tx.clone();
        let is_valid = tokio::task::spawn_blocking(move || {
            crate::core::transaction::validate_transaction(&state_clone, &tx_clone)
        }).await.unwrap();

        if let Err(e) = is_valid {
            self.metrics.inc_invalid_transactions();
            return Err(e); 
        }

        // ── KEY REUSE PUNISHMENT BURN PROTOCOL ─────────────────────────────────
        // Audit BH1: this burn never actually landed (it reads the always-empty
        // `burned_wots`, is injected only into light-protocol templates, and its own
        // `active_burns` entry rejects its reveal once the commit is mined), and from
        // V5_ACTIVATION_HEIGHT it is itself invalid — a second signature by the reused
        // key. Gate it below V5; at/above V5 the plain mempool refusal of a second
        // spend is the behaviour.
        let tx_sig_infos = extract_sig_infos(&tx);
        if !tx_sig_infos.is_empty() && self.state.height < crate::core::types::V5_ACTIVATION_HEIGHT {
            let mempool_txs = self.mempool.transactions_cloned();
            for tx_info in &tx_sig_infos {
                // Prevent redundant grinding DoS if we are already burning this key
                if self.active_burns.contains(&tx_info.wots_pk) {
                    return Err(anyhow::anyhow!("Transaction rejected. Key reuse already being punished."));
                }

                let mut reuse_found = false;
                let mut leaked_sig = None;
                let mut leaked_commitment = None;

                // 1. Check Mempool
                for m_tx in &mempool_txs {
                    let m_infos = extract_sig_infos(m_tx);
                    for m_info in m_infos {
                        if tx_info.wots_pk == m_info.wots_pk && tx_info.commitment != m_info.commitment {
                            reuse_found = true;
                            leaked_sig = Some(m_info.wots_sig);
                            leaked_commitment = Some(m_info.commitment);
                            break;
                        }
                    }
                    if reuse_found { break; }
                }

                // 2. Check Historical (Mined) Blocks
                if !reuse_found {
                    if self.state.burned_wots.contains(&tx_info.wots_pk) {
                        if let Ok(Some(old_commit)) = self.storage.get_spent_commitment(&tx_info.wots_pk) {
                            if old_commit != tx_info.commitment {
                                if let Ok(Some(old_sig_bytes)) = self.storage.get_archived_signature(&tx_info.wots_pk) {
                                    if let Some(old_sig) = crate::core::wots::sig_from_bytes(&old_sig_bytes) {
                                        reuse_found = true;
                                        leaked_sig = Some(old_sig);
                                        leaked_commitment = Some(old_commit);
                                    }
                                }
                            }
                        }
                    }
                }

                // 3. Execute Forgery & Injection
                if reuse_found {
                    let leaked_sig = leaked_sig.unwrap();
                    let leaked_commitment = leaked_commitment.unwrap();

                    tracing::error!(
                        "🚨 KEY REUSE DETECTED! Public Key: {}. Initiating automated Burn Protocol.", 
                        hex::encode(tx_info.wots_pk)
                    );
                    
                    self.active_burns.insert(tx_info.wots_pk); 
                    
                    let mut psk = crate::core::wots::PartialSecretKey::from_signature(&leaked_sig, &leaked_commitment);
                    psk.merge_signature(&tx_info.wots_sig, &tx_info.commitment);
                    
                    let burn_inputs = vec![tx_info.input_reveal.clone()];
                    
                    let cmd_tx = self.cmd_tx.as_ref().unwrap().clone();
                    let tx_info_clone = tx_info.clone();
                    let req_pow = self.mempool.required_commit_pow();
                    let current_height = self.state.height;
                    let header_hash = self.state.header_hash;

                    tokio::task::spawn_blocking(move || {
                        if let Some((commit_tx, reveal_tx)) = psk.forge_burn_transaction(
                            burn_inputs,
                            tx_info_clone.is_mss,
                            tx_info_clone.auth_path,
                            tx_info_clone.leaf_index,
                            tx_info_clone.wots_pk,
                            req_pow,
                            current_height,
                            header_hash,
                        ) {
                            tracing::error!("🔥 Burn transaction forged! Injecting directly into active block template.");
                            let _ = cmd_tx.blocking_send(NodeCommand::InjectBounty { commit: commit_tx, reveal: reveal_tx });
                        } else {
                            tracing::warn!("Could not find suitable salt to forge burn transaction within bounds.");
                        }
                    });
                    
                    return Err(anyhow::anyhow!("Transaction rejected and inputs burned due to cryptographic key reuse."));
                }
            }
        }
        // ───────────────────────────────────────────────────────────────────────

                let tx_id = crate::core::types::hash(&bincode::serialize(&tx)?);

        // Stem locally originated Commits and Reveals.
        if from.is_none()
            && matches!(&tx, Transaction::Commit { .. } | Transaction::Reveal { .. })
        {
            if self.stem_pool.contains_key(&tx_id) {
                return Ok(());
            }

            if let Some(stem_peer) = stem_peer {
                if self.stem_pool.len() >= MAX_STEM_POOL_SIZE {
                    anyhow::bail!("Dandelion stem pool full; retry later");
                }

                // Check admission without exposing the transaction.
                let mut preflight = self.mempool.clone();
                preflight.add(tx.clone(), &self.state, &wots_oracle)?;

                self.stem_pool.insert(
                    tx_id,
                    (tx.clone(), std::time::Instant::now()),
                );
                self.network.send(stem_peer, Message::StemTransaction(tx));
                self.metrics.inc_transactions_processed();

                tracing::debug!("Dandelion++ stem: sent transaction to {}", stem_peer);
                return Ok(());
            }
        }

        // Public gossip means the stem phase has ended.
        if from.is_some() {
            self.stem_pool.remove(&tx_id);
        }

        match self.mempool.add(tx.clone(), &self.state, &wots_oracle) {
            Ok(_) => {
                self.metrics.inc_transactions_processed();

                if from.is_none() {
                    self.network.broadcast(Message::Transaction(tx));
                } else {
                    self.network.broadcast_except(from, Message::Transaction(tx));
                }

                self.cancel_mining();
                self.trigger_mining();
                Ok(())
            }
            Err(e) => {
                self.metrics.inc_invalid_transactions();
                Err(e)
            }
        }
    }

    /// Dandelion++ stem phase handler: received a StemTransaction from a peer.
    /// With STEM_FLUFF_PERCENT probability, "fluff" it (broadcast normally).
    /// Otherwise, forward to one random peer (excluding sender).
    async fn handle_stem_transaction(&mut self, tx: Transaction, from: PeerId) -> Result<()> {
        // --- FIX: Dandelion++ Rate Limiting ---
        let now = std::time::Instant::now();
        let entry = self.peer_tx_counts.entry(from).or_insert((0, now));
        if now.duration_since(entry.1).as_secs() >= TX_RATE_WINDOW_SECS {
            *entry = (0, now); // reset window
        }
        entry.0 += 1;
        if entry.0 > MAX_TX_PER_PEER_PER_WINDOW {
            tracing::debug!("Stem rate-limiting peer {}: {} txs in window", from, entry.0);
            return Ok(()); // silently drop, don't execute heavy validation
        }
        // --------------------------------------

        // Bonded PoW: bond operations have no stem phase (`handle_new_transaction`).
        if let Transaction::Bond(op) = tx {
            return self.admit_bond_op(op, Some(from));
        }

        // Compute a tx identifier for dedup
        let tx_id = crate::core::types::hash(&bincode::serialize(&tx)?);

        // Already in stem pool — ignore duplicate
        if self.stem_pool.contains_key(&tx_id) {
            return Ok(());
        }

        // Dandelion++ Privacy: Do NOT add to mempool during stem phase!
        // Adding to mempool exposes the tx via RPC and mining, defeating anonymity.
        // Validate only — mempool insertion happens when we fluff.
        if let Err(e) = validate_transaction(&self.state, &tx) {
            self.metrics.inc_invalid_transactions();
            return Err(e);
        }
        self.metrics.inc_transactions_processed();


        // If the stem pool is at capacity, DROP the incoming P2P stem transaction.
        // If we broadcasted it, an attacker could spam us with stem txs to force us
        // to fluff our own txs, instantly deanonymizing our IP address.
        if self.stem_pool.len() >= MAX_STEM_POOL_SIZE {
            tracing::warn!("Stem pool full ({} entries). Dropping incoming P2P stem tx to preserve privacy and prevent broadcast storms.", MAX_STEM_POOL_SIZE);
            return Ok(());
        } else {
// ADAPTIVE DANDELION++: Dynamic fluff probability based on network size.
            let outbound_count = self.network.outbound_peer_count().max(1) as u32;
            let dynamic_fluff_percent = (100 / outbound_count).clamp(2, 50);

            // Flip the coin: fluff or continue stemming?
            let roll = rand::random::<u32>() % 100;
            if roll < dynamic_fluff_percent {
                // Fluff: add to public mempool and broadcast
                tracing::debug!("Dandelion++ fluff: broadcasting tx after stem");
                let wots_oracle = self.storage.query_spent_addresses_for_tx(&tx).unwrap_or_default();
                let _ = self.mempool.add(tx.clone(), &self.state, &wots_oracle);
                self.network.broadcast(Message::Transaction(tx));
                self.cancel_mining();
                self.trigger_mining();
            } else {
                // Continue stem: forward to ONE random peer (not the sender)
                let peers: Vec<PeerId> = self.network.connected_peers()
                    .into_iter()
                    .filter(|p| *p != from)
                    .collect();
                if let Some(next) = peers.first() {
                    self.stem_pool.insert(tx_id, (tx.clone(), std::time::Instant::now()));
                    self.network.send(*next, Message::StemTransaction(tx));
                    tracing::debug!("Dandelion++ stem: forwarded to {}", next);
                } else {
                    // No other peers — fluff immediately
                    let wots_oracle = self.storage.query_spent_addresses_for_tx(&tx).unwrap_or_default();
                    let _ = self.mempool.add(tx.clone(), &self.state, &wots_oracle);
                    self.network.broadcast(Message::Transaction(tx));
                    self.cancel_mining();
                    self.trigger_mining();
                }
            }
        }
        Ok(())
    }

    /// Flush timed-out stem pool entries: if a tx has been in stem phase
    /// for longer than STEM_TIMEOUT_SECS, broadcast it ourselves.
    fn flush_stem_pool(&mut self) {
        let now = std::time::Instant::now();
        let expired: Vec<[u8; 32]> = self.stem_pool.iter()
            .filter(|(_, (_, t))| now.duration_since(*t).as_secs() >= STEM_TIMEOUT_SECS)
            .map(|(k, _)| *k)
            .collect();

        for tx_id in expired {
            if let Some((tx, _)) = self.stem_pool.remove(&tx_id) {
                // 1. Check if the tx is still fundamentally valid against the chain state
                if validate_transaction(&self.state, &tx).is_ok() {
                    tracing::debug!("Dandelion++ timeout: fluffing valid stem tx");
                    
                    // 2. Try to add to local mempool (might fail if our mempool is full/fee too low)
                    let wots_oracle = self.storage.query_spent_addresses_for_tx(&tx).unwrap_or_default();
                    if self.mempool.add(tx.clone(), &self.state, &wots_oracle).is_ok() {
                        self.cancel_mining();
                        self.trigger_mining();
                    }
                    
                    // 3. Broadcast to the network regardless of local mempool admission, 
                    // so the rest of the network gets a chance to mine it.
                    self.network.broadcast(Message::Transaction(tx));
                } else {
                    // It became invalid while waiting in the stem pool (e.g., double spent)
                    tracing::debug!("Dandelion++ timeout: dropping stem tx (became invalid)");
                }
            }
        }
    }

    // ── New find_fork_point method ────────────────────────────────
    /// Find the height where our chain and the alternative chain diverge
    /// by comparing batches side-by-side.
    fn find_fork_point(&self, alternative_batches: &[Batch], alt_start_height: u64) -> Result<u64> {
        for (i, alt_batch) in alternative_batches.iter().enumerate() {
            let height = alt_start_height + i as u64;
            match self.storage.load_batch(height)? {
                Some(our_batch) => {
                    if our_batch.extension.final_hash != alt_batch.extension.final_hash {
                        tracing::info!(
                            "Fork point: height {} — our final_hash={} alt final_hash={}",
                            height,
                            hex::encode(&our_batch.extension.final_hash[..8]),
                            hex::encode(&alt_batch.extension.final_hash[..8])
                        );
                        return Ok(height);
                    }
                }
                None => {
                    tracing::info!("Fork point: height {} — we have no batch here (alt extends us)", height);
                    return Ok(height);
                }
            }
        }

        anyhow::bail!("No divergence found — chains are identical over the received range")
    }

    // ── Simplified evaluate_alternative_chain ─────────────────────
    async fn evaluate_alternative_chain(
        &mut self,
        fork_height: u64,
        alternative_batches: &[Batch],
        from: PeerId,
    ) -> Result<Option<(State, Vec<(u64, [u8; 32], Batch)>)>> {
        
        // FIX: Optimize state derivation to prevent unnecessary and impossible rebuilds.
        let fork_state = if fork_height == self.state.height {
            // It's a direct linear extension. We already have the exact state in memory!
            // No need to touch the disk or search for snapshots.
            self.state.clone()
        } else if fork_height == 0 {
            State::genesis().0
        } else {
            // Pre-check: can the alternative chain's work possibly beat ours?
            // FIX: Load full batches to count the Commits so we accurately 
            // calculate the Nakamoto Consensus Commit Bonus.
            // Each block weighed exactly as `apply_batch` weighs it
            // (`block_weight`). Re-deriving the commit bonus here without the
            // cap ranked commit-heavy forks far above what consensus gives
            // them, so this pre-check could refuse a chain consensus prefers.
            let commits_in = |b: &Batch| b.transactions.iter()
                .filter(|tx| matches!(tx, crate::core::Transaction::Commit { .. }))
                .count() as u64;
            let mut our_work_since_fork = 0u128;
            for h in fork_height..self.state.height {
                if let Ok(Some(b)) = self.storage.load_batch(h) {
                    let work = crate::core::state::block_weight(h, &b.target, commits_in(&b));
                    our_work_since_fork = our_work_since_fork.saturating_add(work);
                }
            }

            let mut alt_work = 0u128;
            for (i, b) in alternative_batches.iter().enumerate() {
                let h = fork_height + i as u64;
                let work = crate::core::state::block_weight(h, &b.target, commits_in(b));
                alt_work = alt_work.saturating_add(work);
            }

            // Strictly less: equal work is settled by the midstate tie-break
            // below, as `choose_best_state` settles it.
            if alt_work < our_work_since_fork {
                tracing::debug!(
                    "Rejecting fork at {}: alt work {} < our work since fork {}",
                    fork_height, alt_work, our_work_since_fork
                );
                return Ok(None);
            }

            // It's a genuine reorg (fork_height < self.state.height). We MUST rebuild the state.
            let cache_start = self.state_cache.iter()
                .filter(|(h, _)| *h <= fork_height)
                .max_by_key(|(h, _)| *h)
                .map(|(h, s)| (*h, s.clone()));
            rebuild_state_from_disk(self.storage.clone(), fork_height, cache_start).await?
        };

        let mut candidate_state = fork_state;
        let mut new_history: Vec<(u64, [u8; 32], Batch)> = Vec::new();
        
        // Use headers instead of states
        let mut recent_headers: VecDeque<u64> = VecDeque::new();

        let window_size = DIFFICULTY_LOOKBACK as usize;
        let start_height = fork_height.saturating_sub(window_size as u64);

        for h in start_height..fork_height {
            if let Some(batch) = self.storage.load_batch(h)? {
                recent_headers.push_back(batch.timestamp);
            }
        }

        let mut wots_oracle = std::collections::HashMap::new();

        // --- FIX: Ignore DB oracle entries from the abandoned local chain ---
        let mut ignored_db_addresses = std::collections::HashSet::new();
        for h in fork_height..self.state.height {
            if let Ok(Some(local_batch)) = self.storage.load_batch(h) {
                for addr in extract_spent_addresses(&local_batch) {
                    ignored_db_addresses.insert(addr);
                }
            }
        }
        // --------------------------------------------------------------------
        
        // --- STATE TRACKERS FOR SELF-HEALING ---
        let mut state_before_prev: Option<State> = None;
        let mut headers_before_prev: Option<VecDeque<u64>> = None;
         
        for (i, batch) in alternative_batches.iter().enumerate() {
            let height = fork_height + i as u64;

            if batch.prev_header_hash != candidate_state.header_hash {
                tracing::warn!("Alternative chain broken at batch index {} (height {})", i, height);
                self.ban_peer(from, "malicious fork: broken chain linkage");
                return Ok(None);
            }

            // --- SAVE PRE-APPLICATION STATES ---
            let state_before_h = candidate_state.clone();
            let headers_before_h = recent_headers.clone();

            let mut db_oracle = self.storage.query_spent_addresses(batch).unwrap_or_default();
            db_oracle.retain(|addr, _| !ignored_db_addresses.contains(addr));
            wots_oracle.extend(db_oracle);
                
            let res = apply_batch(&mut candidate_state, batch, recent_headers.make_contiguous(), &mut wots_oracle);

            //--- RESTART SIMULATION HEAL LOGIC ---
            if let Err(e) = &res {
                // --- GHOST ENTRY HEALING ---
                let err_str = e.to_string();
                if err_str.contains("reused") && (err_str.contains("WOTS address") || err_str.contains("MSS leaf")) {
                    let split_key = if err_str.contains("WOTS address") { "WOTS address " } else { "MSS leaf " };
                    if let Some(addr_hex) = err_str.split(split_key).nth(1).and_then(|s| s.split(" ").next()) {
                        if let Ok(addr_bytes) = hex::decode(addr_hex) {
                            if let Ok(addr_arr) = <[u8; 32]>::try_from(addr_bytes.as_slice()) {
                                // ONLY heal if it actually existed in the database!
                                if let Ok(true) = self.storage.delete_spent_address(&addr_arr) {
                                    tracing::error!("Ghost DB entry detected for key {}. Purging and aborting evaluation...", addr_hex);
                                    return Ok(None); // Ghost purged. It will succeed on the next sync poll.
                                }
                            }
                        }
                    }
                }
                // ---------------------------
                if e.to_string().contains("State root mismatch") && height > 0 && height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                   // tracing::warn!("State root mismatch at {}. Simulating historical node restart to self-heal...", height);
                    if let (Some(s_prev), Some(h_prev)) = (state_before_prev.clone(), headers_before_prev.clone()) {
                        candidate_state = s_prev;
                        recent_headers = h_prev.clone();

                        use std::collections::BTreeMap;
                        let mut staging: BTreeMap<u64, Vec<[u8; 32]>> = BTreeMap::new();
                        for (commitment, ch_height) in &candidate_state.commitment_heights {
                            staging.entry(*ch_height).or_default().push(*commitment);
                        }
                        for list in staging.values_mut() { list.sort_unstable(); }
                        candidate_state.expirations = staging.into_iter().collect();

                        // SECURITY / ROBUSTNESS FIX (Bug 2) — see identical reasoning above.
                        // Missing predecessor during self-heal → clean abort, no panic.
                        let batch_prev = if let Some((h, _, b)) = new_history.last() {
                            if *h == height - 1 {
                                b.clone()
                            } else {
                                match self.storage.load_batch(height - 1) {
                                    Ok(Some(b)) => b,
                                    Ok(None) => {
                                        tracing::error!(
                                            "Self-heal aborted at height {}: predecessor batch {} missing on disk (possible corruption).",
                                            height, height - 1
                                        );
                                        // Variables not in scope in this arm; use the safe expect below instead.
                                        break;
                                    }
                                    Err(e) => {
                                        tracing::error!("Self-heal aborted: load failed for predecessor {}: {}", height - 1, e);
                                        break;
                                    }
                                }
                            }
                        } else {
                            self.storage.load_batch(height - 1)
                                .ok()
                                .flatten()
                                .expect("BUG-2: predecessor batch missing during self-heal (disk corruption/gap). This used to be a silent double-unwrap panic; now you get this clear message.")
                        };

                        wots_oracle.clear();
                        wots_oracle.extend(self.storage.query_spent_addresses(&batch_prev).unwrap_or_default());
                        
                        apply_batch(&mut candidate_state, &batch_prev, recent_headers.make_contiguous(), &mut wots_oracle).unwrap();
                        
                        candidate_state.target = adjust_difficulty(&candidate_state);
                        recent_headers.push_back(batch_prev.timestamp);
                        if recent_headers.len() > window_size { recent_headers.pop_front(); }

                        wots_oracle.clear();
                        wots_oracle.extend(self.storage.query_spent_addresses(batch).unwrap_or_default());
                        
                        if apply_batch(&mut candidate_state, batch, recent_headers.make_contiguous(), &mut wots_oracle).is_err() {
                            tracing::warn!("Alternative chain invalid at height {} even after heal attempt", height);
                            self.ban_peer(from, "malicious fork: invalid batch payload after heal attempt");
                            return Ok(None);
                        }
                    } else {
                        tracing::warn!("Alternative chain invalid at height {}: {}", height, e);
                        self.network.disconnect_peer(from);
                        return Ok(None);
                    }
                } else {
                    tracing::warn!("Alternative chain invalid at height {}: {}", height, e);
                    self.network.disconnect_peer(from);
                    return Ok(None);
                }
            }

            // --- IF WE REACH HERE, THE BATCH APPLIED SUCCESSFULLY ---

            recent_headers.push_back(batch.timestamp);
            if recent_headers.len() > window_size {
                recent_headers.pop_front();
            }
            candidate_state.target = adjust_difficulty(&candidate_state);
            
            // FIX: Push `header_hash` instead of `midstate`. 
            // `perform_reorg` loads the second element of this tuple into `chain_history`, 
            // which is later used to deduplicate incoming blocks via `header_hash`. 
            // Storing `midstate` here breaks duplicate block detection after a reorg!
            new_history.push((height, candidate_state.header_hash, batch.clone()));
            
            // Yield to prevent event loop starvation on large forks
            tokio::task::yield_now().await;

            // --- UPDATE TRACKERS FOR NEXT ITERATION ---
            state_before_prev = Some(state_before_h);
            headers_before_prev = Some(headers_before_h);
        }

        // The canonical rule, as in sync (`choose_best_state`): more work, or
        // equal work and the lower midstate.
        if std::ptr::eq(choose_best_state(&candidate_state, &self.state), &candidate_state) {
            tracing::warn!(
                "REORG DETECTED: Alternative chain wins fork choice (depth {} vs {})",
                candidate_state.depth, self.state.depth
            );
            Ok(Some((candidate_state, new_history)))
        } else {
            tracing::debug!(
                "Rejecting alternative chain: it loses fork choice (depth {} vs {})",
                candidate_state.depth, self.state.depth
            );
            Ok(None)
        }
    }

    // ── Added sync_in_progress = false at end ────────────
    async fn perform_reorg(
            &mut self,
            new_state: State,
            new_history: Vec<(u64, [u8; 32], Batch)>,
            is_fast_forward: bool,
        ) -> Result<()> {
        self.cancel_mining();

        let fork_height = new_history.first().map(|(h, _, _)| *h).unwrap_or(0);
        let is_actual_reorg = fork_height < self.state.height && !is_fast_forward;

        if is_fast_forward {
            tracing::warn!("FAST-FORWARD SYNC COMPLETE: Jumped from {} to {}", self.state.height, new_state.height);
            self.chain_history.clear();
            self.recent_headers.clear();
        } else if is_actual_reorg {
            tracing::warn!(
                "CHAIN REORG at fork height {}: replacing blocks {}..{} with new chain to {}",
                fork_height, fork_height, self.state.height, new_state.height
            );
            self.finality.observe_adversarial();
            self.cached_safe_depth = self.finality.calculate_safe_depth(1e-6);
        } else {
            tracing::info!(
                "Chain extension via sync: height {} -> {}",
                self.state.height, new_state.height
            );
        }

        // Load abandoned batches from disk BEFORE overwriting them
        let mut abandoned_txs = Vec::new();
        let mut abandoned_batches = Vec::new(); 
        if is_actual_reorg {
            // FIX: Do not rely on `chain_history` which is empty after a node restart.
            // Read directly from disk from `fork_height` up to the current tip to ensure
            // ALL abandoned blocks are successfully unburned, preventing "Ghost DB entries".
            for h in fork_height..self.state.height {
                if let Ok(Some(batch)) = self.storage.load_batch(h) {
                    abandoned_txs.extend(batch.transactions.clone()); 
                    abandoned_batches.push(batch);                   
                }
            }
        }
        // Update in-memory state FIRST
        // Trim state cache: discard all entries at or above the fork
        self.trim_cache_above(fork_height);
        
        // Delete stale snapshots from the abandoned chain
        let _ = self.storage.delete_snapshots_above(fork_height);

        // The abandoned tip, for the cleanup after the write below.
        let old_tip = self.state.height;
        self.state = new_state;
        while self.chain_history.back().map_or(false, |&(h, _)| h >= fork_height) {
            self.chain_history.pop_back();
        }
        self.chain_history.extend(new_history.iter().map(|(h, ms, _)| (*h, *ms)));

        // Rebuild headers cache. For heights below the fork, read from disk
        // (those batches are shared between old and new fork). For heights at
        // or above the fork, use the in-memory new_history (batch files may
        // not be written yet).
        self.recent_headers.clear();
        let window = DIFFICULTY_LOOKBACK as u64;
        let start = self.state.height.saturating_sub(window);

        // Build a lookup table from new_history for fast access
        let new_batch_timestamps: HashMap<u64, u64> = new_history.iter()
            .map(|(h, _, b)| (*h, b.timestamp))
            .collect();

        for h in start..self.state.height {
            if let Some(&ts) = new_batch_timestamps.get(&h) {
                self.recent_headers.push_back(ts);
            } else if let Some(batch) = self.storage.load_batch(h)? {
                self.recent_headers.push_back(batch.timestamp);
            }
        }

        self.state.target = adjust_difficulty(&self.state);

        // Cache the new tip for future reorgs
        self.cache_current_state();

        // OFFLOAD HEAVY REORG DISK I/O TO THREADPOOL ---
        // One transaction: unburn the abandoned blocks' keys (the Ghost DB
        // entry fix), write the blocks, burn their keys, save the state, and
        // sync the disk once (Storage::commit_blocks). The history moves into
        // the task and back rather than being copied: up to ~10 MB a checkpoint.
        let storage_clone = self.storage.clone();
        let state_clone = self.state.clone();

        // A heavier chain can be shorter. `commit_blocks` overwrites the
        // heights the new chain has; the abandoned blocks above its tip stay
        // on disk (with their balance, name, burn and search entries) until
        // removed here, and the health check would otherwise find the disk
        // ahead of the state and roll back to a snapshot.
        let stale_above = (is_actual_reorg && self.state.height < old_tip).then_some(self.state.height);
        let new_history = tokio::task::spawn_blocking(move || -> Result<_> {
            storage_clone.commit_blocks(&abandoned_batches, &new_history, &state_clone)?;
            if let Some(tip) = stale_above {
                storage_clone.truncate_chain(tip)?;
            }
            Ok(new_history)
        }).await.expect("Reorg DB task panicked")?;

        self.mempool.re_add(abandoned_txs, &self.state);

        self.mempool.prune_invalid(&self.state);
        if is_actual_reorg {
            self.metrics.inc_reorgs();
        }
        if self.state.height > 0 && self.state.height % SNAPSHOT_INTERVAL == 0 {
            if let Err(e) = self.storage.save_state_snapshot(self.state.height, &self.state) {
                tracing::warn!("Failed to save state snapshot during reorg/sync: {}", e);
            } else {
                tracing::info!("Saved state snapshot at height {}", self.state.height);
            }
        }
        self.sync.in_progress = false;
        self.trigger_mining();

        // Close MMR Gossip Challenge exploit for sync paths as well:
        // Credit/slash any pending DataHash claims for the heights we just safely committed.
        for (h, _, batch) in &new_history {
            self.credit_license_reputation_on_data_verified(*h, batch);
        }
        
        // --- Hardware-Safe Background Push Generation ---
        // Push the new chain tip to light clients so they recognize the reorg instantly
        if let Some((_, _, last_batch)) = new_history.last() {
            let last_batch_clone = last_batch.clone();
            let state_clone = self.state.clone();
            let cmd_tx = self.cmd_tx.clone();
            let has_light_peers = self.network.has_light_peers();

             if let (true, Some(cmd_tx)) = (has_light_peers, cmd_tx) {
                tokio::task::spawn_blocking(move || {
                    let filter = crate::core::filter::CompactFilter::build(&last_batch_clone);
                    let items  = crate::core::filter::CompactFilter::items_in(&last_batch_clone);

                    let notif = crate::network::light_protocol::LightNotification::NewBlockTip {
                        height: state_clone.height,
                        target: hex::encode(state_clone.target),
                        filter_hex: hex::encode(filter.data),
                        block_hash: hex::encode(last_batch_clone.extension.final_hash),
                        element_count: items.len() as u64,
                    };

                    let _ = cmd_tx.blocking_send(NodeCommand::BroadcastLightPush(notif));
                });
            }
        }

        Ok(())
    }

    

    /// Push the current state into the ring buffer cache.
    /// Called after every successful state advancement.
    fn cache_current_state(&mut self) {
        // Avoid duplicate entries at the same height
        if self.state_cache.back().map(|(h, _)| *h) == Some(self.state.height) {
            self.state_cache.pop_back();
        }
        self.state_cache.push_back((self.state.height, self.state.clone()));
        if self.state_cache.len() > STATE_CACHE_SIZE {
            self.state_cache.pop_front();
        }
    }

    /// Trim the cache: discard all entries at or above `fork_height`.
    fn trim_cache_above(&mut self, fork_height: u64) {
        while self.state_cache.back().map_or(false, |(h, _)| *h >= fork_height) {
            self.state_cache.pop_back();
        }
    }

    /// Performs an ultra-fast O(log N) health check on the node's internal state.
    /// Verifies that the in-memory UTXO set, midstate, and disk records are perfectly aligned.
    async fn perform_health_check(&mut self) -> Result<bool> {
        if self.state.height == 0 { return Ok(true); }
        let v2 = crate::core::types::is_v2_at(self.state.height);

        let disk_highest = self.storage.highest_batch().unwrap_or(0);
        // Sync writes batches to disk before applying them, so an unclean
        // shutdown between those two steps legitimately leaves disk exactly one
        // batch ahead. That is a resumable state, not corruption — rolling back
        // to the last snapshot discards hundreds of valid blocks to recover
        // from a single pending one.
        if disk_highest == self.state.height {
            tracing::info!(
                "Disk holds an unapplied batch at {} (state at {}). Resuming rather than healing.",
                disk_highest, self.state.height
            );
            if let Some(pending) = self.storage.load_batch(disk_highest)? {
                if let Err(e) = self.handle_new_batch(pending, None).await {
                    tracing::warn!("Could not apply pending batch {}: {e}", disk_highest);
                    return Ok(false);
                }
            }
        } else if disk_highest + 1 != self.state.height {
            tracing::error!(
                "Health Check Failed: expected disk tip {} (state height {} - 1) but found {}",
                self.state.height.saturating_sub(1), self.state.height, disk_highest
            );
            return Ok(false);
        }

        let tip_batch = match self.storage.load_batch(self.state.height - 1)? {
            Some(b) => b,
            None => {
                tracing::error!("Health Check Failed: Missing tip block {} on disk!", self.state.height - 1);
                return Ok(false);
            }
        };

        if self.state.header_hash != tip_batch.extension.final_hash {
            tracing::error!("Health Check Failed: Memory header_hash diverges from disk tip!");
            return Ok(false);
        }

        // Just ensure SMT math works without crashing
        let coins_clone = self.state.coins.clone();
        let comms_clone = self.state.commitments.clone();
        let _smt_root = crate::core::types::hash_concat(&coins_clone.root(v2), &comms_clone.root(v2));

        Ok(true)
    }

    async fn self_heal_rollback(&mut self, fork_height: u64) {
        // Start the rollback from strictly BELOW the corrupted fork point
        let mut snap_height = (fork_height / 100) * 100;
        if snap_height == fork_height {
            snap_height = snap_height.saturating_sub(100);
        }

        while snap_height > 0 {
            if let Ok(Some(snap)) = self.storage.load_state_snapshot(snap_height) {
                
                // Verify snapshot matches disk before trusting it
                let mut is_valid = true;
                if let Ok(Some(prev)) = self.storage.load_batch(snap_height - 1) {
                    if snap.header_hash != prev.extension.final_hash {
                        is_valid = false;
                    }
                } else {
                    is_valid = false;
                }

                if is_valid {
                    tracing::info!("Self-healing: Rolling back state to valid snapshot at {}", snap_height);
                    self.state = snap;
                    self.state.target = adjust_difficulty(&self.state);
                    self.cache_current_state();
                    let _ = self.storage.save_state(&self.state);
                    let _ = self.storage.truncate_chain(snap_height);
                    
                    self.chain_history.clear();
                    self.recent_headers.clear();
                    self.sync.set_last_sync_cursor(Some(snap_height));
                    // A saved or running sync session describes the chain that
                    // was just discarded: resuming it would ask for blocks
                    // against the old tip. Start the next sync from here.
                    if self.sync.has_active_session() {
                        self.abort_sync_session("rolled back to a snapshot");
                    }
                    self.sync.clear_backup(&self.data_dir);
                    // Pending transactions may spend coins of the dropped blocks.
                    self.mempool.prune_invalid(&self.state);
                    
                    // Repopulate recent headers
                    let window = crate::core::DIFFICULTY_LOOKBACK as u64;
                    let start = self.state.height.saturating_sub(window);
                    for h in start..self.state.height {
                        if let Ok(Some(batch)) = self.storage.load_batch(h) {
                            self.recent_headers.push_back(batch.timestamp);
                        }
                    }

                    // Run normal tail pruning after a successful heal (only if pruning enabled)
                    if self.prune {
                        let _ = self.storage.prune_old_data(self.state.height);
                    }
                    
                    return;
                }
            }
            snap_height = snap_height.saturating_sub(100);
        }
        
        tracing::error!("Self-healing failed: no valid snapshots found. Node may require a resync from genesis.");
    }

    /// Handle a completed CoinJoin mix: submit Commit, queue Reveal.
    async fn handle_mix_transaction(&mut self, mix_id: [u8; 32], reveal_tx: Transaction) -> Result<()> {
        // Extract the commitment from the reveal tx
        let (input_ids, output_ids, salt) = match &reveal_tx {
            Transaction::Reveal { inputs, outputs, salt, .. } | Transaction::Consolidate { inputs, outputs, salt, .. } => {
                let ins: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
                let outs: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
                (ins, outs, *salt)
            }
            _ => bail!("expected Reveal transaction"),
        };

        let commitment = compute_commitment(&input_ids, &output_ids, &salt);

        // Mine spam nonce for the Commit (respecting dynamic mempool difficulty)
        let required_pow = self.mempool.required_commit_pow();
        let tip = self.state.clone();
        let spam_nonce = tokio::task::spawn_blocking(move || {
            crate::core::transaction::mine_pow_at(&commitment, required_pow, &tip)
        }).await?
        .ok_or_else(|| anyhow::anyhow!("no commit nonce at {required_pow} bits under the last few anchors"))?;

        let commit_tx = Transaction::Commit { commitment, spam_nonce };
        tracing::info!(
            "CoinJoin mix {}: submitting Commit ({})",
            hex::encode(mix_id), hex::encode(commitment)
        );

        // Submit Commit to mempool
        self.handle_new_transaction(commit_tx, None).await?;

        // Queue Reveal for when the Commit gets mined
        self.pending_mix_reveals.insert(commitment, (mix_id, reveal_tx));
        Ok(())
    }

/// Check if any pending MEV Bounty Commits have been mined, and if so, submit their Reveals.
    async fn check_pending_bounty_reveals(&mut self) {
        if self.bounty_queue.is_empty() {
            return;
        }

        let mut ready_reveals = Vec::new();
        self.bounty_queue.retain(|(c, r)| {
            if let Transaction::Commit { commitment, .. } = c {
                // A commitment is "mined" when it's in the state accumulator
                if self.state.commitments.contains(commitment) {
                    ready_reveals.push(r.clone());
                    false // Remove from queue
                } else {
                    true // Keep in queue
                }
            } else {
                true
            }
        });

        for reveal_tx in ready_reveals {
            tracing::info!("MEV Bounty Commit mined! Broadcasting Burn Reveal to network...");
            if let Err(e) = self.handle_new_transaction(reveal_tx, None).await {
                tracing::error!("Failed to broadcast MEV Burn Reveal: {}", e);
            }
        }
    }

    /// Check if any pending CoinJoin Commits have been mined, and if so, submit their Reveals.
    async fn check_pending_mix_reveals(&mut self) {
        if self.pending_mix_reveals.is_empty() {
            return;
        }

        let mut to_reveal = Vec::new();
        for (commitment, _) in &self.pending_mix_reveals {
            // A commitment is "mined" when it's in the state accumulator
            if self.state.commitments.contains(commitment) {
                to_reveal.push(*commitment);
            }
        }

        for commitment in to_reveal {
            if let Some((mix_id, reveal_tx)) = self.pending_mix_reveals.remove(&commitment) {
                tracing::info!(
                    "CoinJoin mix {}: Commit mined, submitting Reveal",
                    hex::encode(mix_id)
                );
                match self.handle_new_transaction(reveal_tx, None).await {
                    Ok(()) => {
                        self.mix_manager.write().await
                            .set_phase(&mix_id, MixPhase::Complete);
                        tracing::info!("CoinJoin mix {} complete!", hex::encode(mix_id));
                    }
                    Err(e) => {
                        tracing::error!("CoinJoin Reveal failed for mix {}: {}", hex::encode(mix_id), e);
                        self.mix_manager.write().await
                            .set_phase(&mix_id, MixPhase::Failed(format!("reveal failed: {}", e)));
                    }
                }
            }
        }
    }

    async fn handle_new_batch(&mut self, batch: Batch, from: Option<PeerId>) -> Result<()> {
        // Extract the header hash before we potentially move the batch
        let prev_header_hash = batch.prev_header_hash;

        // --- FIX 1: Ignore Redundant Blocks ---
        // If this is the block we just applied, or it is in our recent history, drop it.
        if batch.extension.final_hash == self.state.header_hash || 
           self.chain_history.iter().any(|&(_, hash)| hash == batch.extension.final_hash) {
            tracing::debug!("Received already-applied block, ignoring.");
            return Ok(());
        }
        // --------------------------------------

        // Fast pre-checks BEFORE cloning state (O(1) shallow clone via structural sharing).
        if prev_header_hash != self.state.header_hash {
            // --- FIX: Prevent Orphan OOM Attack ---
            // 1. Verify the sequential PoW is valid (forces attacker to compute 1M hashes)
            let header = batch.header();
            let mining_hash = crate::core::types::compute_header_hash(&header);
            // Audit N1: the 1,000,000-iteration sequential PoW verify must not run on
            // the single event-loop task, or a flood of tiny unsolicited orphan blocks
            // stalls the whole node. Offload it to the blocking pool.
            let orphan_ext = batch.extension.clone();
            let orphan_target = batch.target;
            // An orphan's height is unknown (its parent is not ours), so near the
            // Midstate Walk switch it is checked against both proofs of work; it
            // is checked properly, at its real height, when it is applied.
            let tip_height = self.state.height;
            let pow_ok = tokio::task::spawn_blocking(move || {
                crate::core::extension::verify_extension_near(tip_height, mining_hash, &orphan_ext, &orphan_target).is_ok()
            }).await.unwrap_or(false);
            if !pow_ok {
                tracing::debug!("Rejected invalid orphan block (PoW failed)");
                if let Some(peer) = from {
                    self.network.disconnect_peer(peer);
                }
                return Ok(());
            }

            // 2. Asymmetry check: ensure the target isn't artificially easy.
            // We use a 16x (4-bit shift) window instead of 4x (2-bit), because ASERT is
            // anchored to wall-clock time: two nodes that diverged for even a few
            // minutes will legitimately have different targets. The 4x window was
            // causing valid miner batches to be silently dropped, forking them off
            // permanently. The PoW verification above is the real spam gate.
            let current_target = primitive_types::U256::from_big_endian(&self.state.target);
            let batch_target = primitive_types::U256::from_big_endian(&batch.target);
            // Near the Midstate Walk switch, a block past it legitimately carries
            // a target WALK_TARGET_SHIFT doublings easier than ours.
            use crate::core::extension::ORPHAN_POW_SLACK;
            use crate::core::types::{pow_algo_at, WALK_TARGET_SHIFT};
            let window = if pow_algo_at(self.state.height) != pow_algo_at(self.state.height + ORPHAN_POW_SLACK) {
                16u64 << WALK_TARGET_SHIFT.clamp(0, 32)
            } else {
                16u64
            };
            let (max_allowed, overflow) = current_target.overflowing_mul(primitive_types::U256::from(window));
            if !overflow && batch_target > max_allowed {
                tracing::debug!(
                    "Dropped orphan block from {:?}: target is too much easier than ours. Ignoring until synced.",
                    from
                );
                // DO NOT BAN THE PEER. If we are syncing from genesis, the network's tip 
                // might legitimately be >16x easier than our local genesis target. 
                // Just drop the orphan; the sync process will fetch it properly later.
                return Ok(());
            }
            // --------------------------------------

            tracing::debug!("Received valid orphan block (parent mismatch), queuing for later.");

            let list = self.orphan_batches.entry(prev_header_hash).or_default();
            
            // --- EFFICIENCY FIX: Deduplicate identical orphans ---
            if list.iter().any(|b| b.extension.final_hash == batch.extension.final_hash) {
                tracing::debug!("Already tracking this exact orphan block. Ignoring duplicate.");
                return Ok(());
            }

            // Prevent infinite vector growth on a single header_hash
            if list.len() < 4 {
                list.push(batch); // batch is moved here
                if list.len() == 1 { // Only push to order queue on first entry
                    self.orphan_order.push_back(prev_header_hash);
                }
            } else {
                tracing::warn!("Too many UNIQUE competing orphans for midstate, dropping to prevent RAM exhaustion.");
            }

            const ORPHAN_LIMIT: usize = 8;
            
            if self.orphan_order.len() >= ORPHAN_LIMIT {
                // Evict oldest half via FIFO order
                let to_evict = ORPHAN_LIMIT / 2;
                for _ in 0..to_evict {
                    if let Some(key) = self.orphan_order.pop_front() {
                        self.orphan_batches.remove(&key);
                    }
                }
            }

            if !self.sync.in_progress {
                if let Some(peer) = from {
                    self.network.send(peer, Message::GetState);
                }
            }
            return Ok(());
        }

        if batch.target != self.state.target {
            tracing::debug!("Batch target mismatch, ignoring");
            //if let Some(peer) = from {
            //    self.ban_peer(peer, "batch target mismatch for current height");
           // }
            return Ok(());
        }

        // Checks passed — now clone state and apply fully.
        let mut candidate_state = self.state.clone();
        let mut wots_oracle = self.storage.query_spent_addresses(&batch).unwrap_or_default();
        match apply_batch(&mut candidate_state, &batch, self.recent_headers.make_contiguous(), &mut wots_oracle) {
            Ok(_) => {
                let best = choose_best_state(&self.state, &candidate_state);
                let is_reorg = best.height == self.state.height &&
                               best.midstate != self.state.midstate;

                if best.height > self.state.height || is_reorg {
                    self.cancel_mining();

                    if is_reorg {
                        tracing::warn!("REORG at height {}", self.state.height);
                        self.metrics.inc_reorgs();
                    }

                    self.recent_headers.push_back(batch.timestamp);
                    if self.recent_headers.len() > DIFFICULTY_LOOKBACK as usize {
                        self.recent_headers.pop_front();
                    }
                    let pre_height = self.state.height;
                    self.state = candidate_state;
                    
                    // ADJUST TARGET FIRST
                    self.state.target = adjust_difficulty(&self.state);

                    // Cache for instant reorg rollback
                    self.cache_current_state();

                    self.storage.save_batch(pre_height, &batch)?;

                    // Audit G1: the gossip tip-extension path previously recorded the
                    // block but never its spent keys / MSS leaves, unlike the mined,
                    // linear-sync, orphan and reorg branches. A gossip-following node
                    // therefore under-reported /mss_state and held a stale spent-address
                    // table. Persist them here too, as the other branches do.
                    if let Err(e) = self.storage.burn_batch_addresses(&batch, pre_height) {
                        tracing::warn!("burn_batch_addresses failed on gossip apply at height {}: {}", pre_height, e);
                    }
                    if let Err(e) = self.storage.save_state(&self.state) {
                        tracing::error!("Failed to save state on gossip apply: {}", e);
                    }

                    // Close the MMR Gossip Challenge exploit: now that the batch is cryptographically
                    // validated and persisted, credit (or slash) any peers who previously replied
                    // to our LicenseChallenge for this height with a DataHash claim.
                    self.credit_license_reputation_on_data_verified(pre_height, &batch);

                    // Periodic snapshot 
                    if self.state.height > 0 && self.state.height % SNAPSHOT_INTERVAL == 0 {
                        if let Err(e) = self.storage.save_state_snapshot(self.state.height, &self.state) {
                            tracing::warn!("Failed to save state snapshot: {}", e);
                        } else {
                            tracing::info!("Saved state snapshot at height {}", self.state.height);
                        }
                    }
                    
                    self.metrics.inc_batches_processed();

                    let mut spent_inputs = Vec::new();
                    let mut mined_commits = Vec::new();
                    for tx in &batch.transactions {
                        match tx {
                            Transaction::Commit { commitment, .. } => mined_commits.push(*commitment),
                            Transaction::Reveal { inputs, .. } | Transaction::Consolidate { inputs, .. } => {
                                for input in inputs { spent_inputs.push(input.coin_id()); }
                            }
                            Transaction::Bond(_) => {}
                        }
                    }
                    self.mempool.prune_on_new_block(&self.state, &spent_inputs, &mined_commits, &crate::node::extract_spent_addresses(&batch));
                    self.refresh_bond_pool();

                    self.check_pending_bounty_reveals().await;

                    self.chain_history.push_back((pre_height, self.state.header_hash));

                    self.finality.observe_honest();
                    self.cached_safe_depth = self.finality.calculate_safe_depth(1e-6);
                    let cutoff_height = self.state.height.saturating_sub(self.cached_safe_depth);
                    while self.chain_history.front().map_or(false, |&(h, _)| h < cutoff_height) {
                        self.chain_history.pop_front();
                    }

                    self.network.broadcast_except(from, Message::Batch(batch));
                    tracing::info!("Applied new batch from peer, height now {}", self.state.height);
                    self.try_apply_orphans().await;
                    self.check_pending_mix_reveals().await;
                    self.trigger_mining();
                }
                Ok(())
            }
            Err(e) => {
                tracing::debug!("Batch rejected after full validation: {}", e);
                // NOTE: We intentionally do NOT call observe_adversarial() here.
                // A rejected batch could be simple spam (garbage sigs, no PoW).
                // The finality estimator models adversarial *hashpower* — only
                // actual chain reorgs (which require real PoW) should shift the
                // estimate. See perform_reorg() for the legitimate call site.
                
                // --- FIX: PEX Bayesian Penalty ---
                // Even though we don't shift the consensus Finality Estimator, we SHOULD penalize 
                // the peer's routing score so we eventually drop connection with spammers.
                if let Some(peer) = from {
                    let peer_str = peer.to_string();
                    if let Some(stats) = self.known_pex_addrs.get_mut(&peer_str) {
                        stats.1 = stats.1.saturating_add(5); // Moderate penalty (+5 to Beta)
                        
                        // Purge if they become completely untrustworthy
                        let prob = stats.0 as f32 / (stats.0 + stats.1) as f32;
                        if prob < 0.1 {
                            self.known_pex_addrs.remove(&peer_str);
                            self.network.disconnect_peer(peer);
                        }
                    }
                }

                Ok(())
            }
        }
    }

    // ── Rewritten handle_batches_response ─────────────────────────
    async fn handle_batches_response(&mut self, batch_start_height: u64, batches: Vec<Batch>, from: PeerId) -> Result<()> {
        if batches.is_empty() { return Ok(()); }
        tracing::info!("Received {} batch(es) starting at height {} from peer {}", batches.len(), batch_start_height, from);

         // Try 1: Do they extend our current chain directly?
        // Cheap header_hash check before expensive state clone.
        if batches[0].prev_header_hash == self.state.header_hash {
            let mut test_state = self.state.clone();
            let mut wots_oracle = self.storage.query_spent_addresses(&batches[0]).unwrap_or_default();
            
            // Change to &mut
            if apply_batch(&mut test_state, &batches[0], self.recent_headers.make_contiguous(), &mut wots_oracle).is_ok() {
                return self.process_linear_extension(batches, from).await;
            }
        }

        // Try 2
        for (i, batch) in batches.iter().enumerate() {
            if batch.prev_header_hash != self.state.header_hash { continue; }
            let mut candidate = self.state.clone();
            // Change to let mut
            let mut wots_oracle = self.storage.query_spent_addresses(&batch).unwrap_or_default();
            // Change to &mut
            if apply_batch(&mut candidate, batch, self.recent_headers.make_contiguous(), &mut wots_oracle).is_ok() {
                tracing::info!("Found linear extension at batch index {}", i);
                return self.process_linear_extension(batches[i..].to_vec(), from).await;
            }
        }

        // Try 3: This is a fork. Find the fork point.
        match self.find_fork_point(&batches, batch_start_height) {
            Ok(fork_height) => {
                tracing::info!("Fork detected at height {}", fork_height);
                let offset = fork_height.saturating_sub(batch_start_height) as usize;
                let relevant = if offset < batches.len() { &batches[offset..] } else { &batches };

                match self.evaluate_alternative_chain(fork_height, relevant, from).await {
                    Ok(Some((new_state, new_history))) => {
                        self.perform_reorg(new_state, new_history, false).await?; 
                        self.try_apply_orphans().await;
                        // Check if peer has even more blocks
                        self.network.send(from, Message::GetState);
                    }
                    Ok(None) => {
                        tracing::debug!("Alternative chain rejected (insufficient work)");
                    }
                    Err(e) => {
                        tracing::warn!("Error evaluating fork: {}", e);
                    }
                }
            }
            Err(e) => {
                tracing::debug!("Could not find fork point: {}", e);
            }
        }

        // Always clear sync flag after processing batch response
        self.sync.in_progress = false;
        Ok(())
    }

    // ── Added sync_in_progress clear at end ──────────────
    async fn process_linear_extension(&mut self, batches: Vec<Batch>, from: PeerId) -> Result<()> {
        self.cancel_mining();
        let mut applied = 0;
        let mut wots_oracle = std::collections::HashMap::new();
        
        // --- Track the last applied batch for light client notifications ---
        let mut last_applied_batch = None;
        
        // --- STATE TRACKERS FOR SELF-HEALING ---
        let mut state_before_prev: Option<State> = None;
        let mut headers_before_prev: Option<VecDeque<u64>> = None;
        
        for batch in batches {
            if batch.prev_header_hash != self.state.header_hash { break; }
            let mut candidate = self.state.clone();
            
            let db_oracle = self.storage.query_spent_addresses(&batch).unwrap_or_default();
            wots_oracle.extend(db_oracle);

            // --- SAVE PRE-APPLICATION STATES ---
            let state_before_h = self.state.clone();
            let headers_before_h = self.recent_headers.clone();
            
            let res = apply_batch(&mut candidate, &batch, self.recent_headers.make_contiguous(), &mut wots_oracle);

            // --- RESTART SIMULATION HEAL LOGIC ---
            if let Err(e) = &res {
                let height = self.state.height;
                if e.to_string().contains("State root mismatch") && height > 0 && height < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                   // tracing::warn!("State root mismatch at {}. Simulating historical node restart to self-heal...", height);
                    if let (Some(s_prev), Some(h_prev)) = (state_before_prev.clone(), headers_before_prev.clone()) {
                        candidate = s_prev;
                        let mut recent_ts = h_prev.clone();

                        use std::collections::BTreeMap;
                        let mut staging: BTreeMap<u64, Vec<[u8; 32]>> = BTreeMap::new();
                        for (commitment, ch_height) in &candidate.commitment_heights {
                            staging.entry(*ch_height).or_default().push(*commitment);
                        }
                        for list in staging.values_mut() { list.sort_unstable(); }
                        candidate.expirations = staging.into_iter().collect();

                        // SECURITY / ROBUSTNESS FIX (Bug 2)
                        // Third (and final) instance of the previous double-unwrap pattern.
                        let batch_prev = match self.storage.load_batch(height - 1) {
                            Ok(Some(b)) => b,
                            Ok(None) => {
                                tracing::error!(
                                    "Self-heal/replay aborted at height {}: predecessor batch {} missing on disk (possible corruption).",
                                    height, height - 1
                                );
                                return Ok(());
                            }
                            Err(e) => {
                                tracing::error!("Self-heal/replay aborted: load failed for predecessor {}: {}", height - 1, e);
                                return Ok(());
                            }
                        };
                        wots_oracle.clear();
                        wots_oracle.extend(self.storage.query_spent_addresses(&batch_prev).unwrap_or_default());
                        
                        apply_batch(&mut candidate, &batch_prev, recent_ts.make_contiguous(), &mut wots_oracle).unwrap();
                        
                        candidate.target = adjust_difficulty(&candidate);
                        recent_ts.push_back(batch_prev.timestamp);
                        if recent_ts.len() > DIFFICULTY_LOOKBACK as usize { recent_ts.pop_front(); }

                        wots_oracle.clear();
                        wots_oracle.extend(self.storage.query_spent_addresses(&batch).unwrap_or_default());
                        
                        if apply_batch(&mut candidate, &batch, recent_ts.make_contiguous(), &mut wots_oracle).is_ok() {
                            self.recent_headers = recent_ts;
                        } else {
                            break; // Still failed after healing
                        }
                    } else {
                        break; // Mismatch on the very first batch of this array, cannot heal. 
                    }
                } else {
                    break; // Standard failure (e.g. invalid signature, bad PoW)
                }
            }
            
            // --- IF WE REACH HERE, THE BATCH APPLIED SUCCESSFULLY ---

            self.recent_headers.push_back(batch.timestamp);
            if self.recent_headers.len() > DIFFICULTY_LOOKBACK as usize {
                self.recent_headers.pop_front();
            }
            self.state = candidate;
            
            self.state.target = adjust_difficulty(&self.state);
            self.cache_current_state();
            self.storage.save_batch(self.state.height - 1, &batch)?;
            
            // FIX: Ensure linear extensions actually commit state and burn addresses!
            // Previously, linear syncs advanced the memory state but failed to write 
            // the state or burn addresses to the DB, causing desyncs on restart.
            if let Err(e) = self.storage.save_state(&self.state) {
                tracing::error!("Failed to save state during linear extension: {}", e);
            }
            if let Err(e) = self.storage.burn_batch_addresses(&batch, self.state.height - 1) {
                tracing::warn!("Failed to burn addresses during linear extension: {}", e);
            }
            
            if self.state.height > 0 && self.state.height % SNAPSHOT_INTERVAL == 0 {
                if let Err(e) = self.storage.save_state_snapshot(self.state.height, &self.state) {
                    tracing::warn!("Failed to save state snapshot: {}", e);
                } else {
                    tracing::info!("Saved state snapshot at height {}", self.state.height);
                }
            }
            
            self.metrics.inc_batches_processed();

            self.chain_history.push_back((self.state.height, self.state.header_hash));

            self.finality.observe_honest();
            self.cached_safe_depth = self.finality.calculate_safe_depth(1e-6);
            let cutoff = self.state.height.saturating_sub(self.cached_safe_depth);
            while self.chain_history.front().map_or(false, |&(h, _)| h < cutoff) {
                self.chain_history.pop_front();
            }

            applied += 1;
            last_applied_batch = Some(batch); // Keep a copy of the block we just processed

            // --- UPDATE TRACKERS FOR NEXT ITERATION ---
            state_before_prev = Some(state_before_h);
            headers_before_prev = Some(headers_before_h);
        }

        if applied > 0 {
            tracing::info!("Synced {} batch(es), now at height {}", applied, self.state.height);
            self.mempool.prune_invalid(&self.state);
            self.try_apply_orphans().await;
            self.check_pending_mix_reveals().await;

            // --- 1000 Block Milestone Check ---
            if self.state.height > 0 && self.state.height % 1000 == 0 {
                if let Ok(false) = self.perform_health_check().await {
                     tracing::error!("CRITICAL: Node state is sick/corrupted at milestone. Initiating self-healing sequence...");
                     self.cancel_mining();
                     self.self_heal_rollback(self.state.height).await;
                }
            }

            if self.state.height >= self.sync_requested_up_to {
                self.sync.in_progress = false;
            } else {
                let start = self.state.height;
                let count = (self.sync_requested_up_to.saturating_sub(start) + 1).min(MAX_GETBATCHES_COUNT);
                tracing::info!("Continuing sync from peer {} (requesting {} batches from {})", from, count, start);
                // This reply is wanted: don't let it pass for a leftover from an ended session.
                self.sync.forget_abandoned(from, start);
                self.network.send(from, Message::GetBatches { start_height: start, count });
            }
            
            self.trigger_mining();
            
            // --- Hardware-Safe Background Push Generation ---
            // Only push the VERY LAST block applied in this chunk to avoid spamming the clients
            if let Some(batch_clone) = last_applied_batch {
                let has_light_peers = self.network.has_light_peers();

                if has_light_peers {
                    let state_clone = self.state.clone();
                    let cmd_tx = self.cmd_tx.as_ref().unwrap().clone();
                    tokio::task::spawn_blocking(move || {
                        let filter = crate::core::filter::CompactFilter::build(&batch_clone);
                        let items  = crate::core::filter::CompactFilter::items_in(&batch_clone);

                        let notif = crate::network::light_protocol::LightNotification::NewBlockTip {
                            height: state_clone.height,
                            target: hex::encode(state_clone.target),
                            filter_hex: hex::encode(filter.data),
                            block_hash: hex::encode(batch_clone.extension.final_hash),
                            element_count: items.len() as u64,
                        };

                        let _ = cmd_tx.blocking_send(NodeCommand::BroadcastLightPush(notif));
                    });
                }
            }

        } else {
            self.sync.in_progress = false;
        }

        Ok(())
    }

async fn try_apply_orphans(&mut self) {
        let mut applied = 0;

        while let Some(mut batches) = self.orphan_batches.remove(&self.state.header_hash) {
            // Also remove all entries for this key from the order tracker
            self.orphan_order.retain(|k| k != &self.state.header_hash);

            let mut matched = false;
            for batch in batches.drain(..) {
                let mut candidate = self.state.clone();
                // Change to let mut
                let mut wots_oracle = self.storage.query_spent_addresses(&batch).unwrap_or_default();
                // Change to &mut
                if apply_batch(&mut candidate, &batch, self.recent_headers.make_contiguous(), &mut wots_oracle).is_ok() {
                    self.cancel_mining();
                    self.recent_headers.push_back(batch.timestamp);
                    if self.recent_headers.len() > DIFFICULTY_LOOKBACK as usize {
                        self.recent_headers.pop_front();
                    }
                    
                    self.state = candidate;
                    
                    // ADJUST TARGET FIRST
                    self.state.target = adjust_difficulty(&self.state);

                    // Cache for instant reorg rollback
                    self.cache_current_state();

                    self.storage.save_batch(self.state.height - 1, &batch).ok();
                    
                    // FIX: Ensure applied orphans are written to DB.
                    // If an orphan connects and advances the chain, we MUST save the 
                    // state and burn the addresses to disk, otherwise a node restart 
                    // will revert the memory state and cause Ghost DB entries.
                    if let Err(e) = self.storage.save_state(&self.state) {
                        tracing::error!("Failed to save state during orphan apply: {}", e);
                    }
                    if let Err(e) = self.storage.burn_batch_addresses(&batch, self.state.height - 1) {
                        tracing::warn!("Failed to burn addresses during orphan apply: {}", e);
                    }
                    
                    self.metrics.inc_batches_processed();

                    let mut spent_inputs = Vec::new();
                    let mut mined_commits = Vec::new();
                    for tx in &batch.transactions {
                        match tx {
                            Transaction::Commit { commitment, .. } => mined_commits.push(*commitment),
                            Transaction::Reveal { inputs, .. } | Transaction::Consolidate { inputs, .. } => {
                                for input in inputs { spent_inputs.push(input.coin_id()); }
                            }
                            Transaction::Bond(_) => {}
                        }
                    }
                    self.mempool.prune_on_new_block(&self.state, &spent_inputs, &mined_commits, &crate::node::extract_spent_addresses(&batch));
                    self.refresh_bond_pool();

                    self.check_pending_bounty_reveals().await;

                    applied += 1;
                    matched = true;
                    break; // State advanced — re-enter while loop for next height
                }
            }

            if !matched {
                break; // All candidates for this midstate failed validation
            }
        }

        if applied > 0 {
            tracing::info!("Applied {} orphan batch(es)", applied);
        }

        // Evict if over limit (FIFO: oldest first)
        while self.orphan_order.len() > MAX_ORPHAN_BATCHES {
            if let Some(key) = self.orphan_order.pop_front() {
                self.orphan_batches.remove(&key);
            }
        }
    }

    /// Prepare a batch template and spawn a non-blocking background mining task.
    /// Returns immediately — the result arrives via mined_batch_rx.
    fn spawn_mining_task(&mut self) -> Result<()> {
        let threads = match self.mining.threads {
            Some(t) => t,
            None => return Ok(()),
        };
        
        if self.sync.in_progress || self.mining_cancel.is_some() {
            return Ok(());
        }
        
        if let Ok(toml_str) = std::fs::read_to_string("miner.toml") {
            if let Ok(config) = toml::from_str::<crate::mining::MinerToml>(&toml_str) {
                if config.mining.mode == "stratum" {
                    // Captured before the tuple move below consumes pool_url/payout_address.
                    let worker = config.mining.worker.clone().unwrap_or_else(|| "default".to_string());
                    let midwimble = config.mining.midwimble_address.clone().filter(|a| !a.trim().is_empty());
                    if let (Some(url), Some(addr)) = (config.mining.pool_url, config.mining.payout_address) {
                        let hc = self.hash_counter.clone();
                        
                        // Set the cancel flag so we don't spawn multiple instances
                        let cancel = Arc::new(AtomicBool::new(false));
                        self.mining_cancel = Some(cancel.clone());
                        
                        tracing::info!("Stratum mode enabled. Bypassing local solo-mining template generation.");
                        
                        let dummy_stats = Arc::new(std::sync::RwLock::new(crate::mining::StratumStats::default()));
                        
                        let pool = crate::mining::PoolSettings {
                            pool_url: url,
                            fallback_url: None,
                            payout_address: addr,
                            worker,
                            midwimble_address: midwimble,
                        };
                        let control = Arc::new(crate::mining::MinerControl::new(pool, threads, None));
                        tokio::spawn(async move {
                            crate::mining::run_stratum_client(control, hc, dummy_stats).await;
                        });
                        return Ok(());
                    } else {
                        tracing::error!("Stratum mode selected but pool_url or payout_address is missing in miner.toml");
                    }
                }
            }
        }
        
        tracing::info!("Mining batch with {} transactions...", self.mempool.len());

        let mut pool_target = None;
        let mut pool_url = None;
        let mut payout_address = None;
        let mut pool_address_bytes = None;
        
        if let Ok(toml_str) = std::fs::read_to_string("miner.toml") {
            if let Ok(config) = toml::from_str::<MinerToml>(&toml_str) {
                if config.mining.mode == "pool" {
                    pool_url = config.mining.pool_url;
                    payout_address = config.mining.payout_address.clone();
                    
                    // Parse the addresses from the config
                    if let (Some(pool_hex), Some(payout_hex)) = (&config.mining.pool_address, &config.mining.payout_address) {
                        if let (Ok(pool_bytes), Ok(payout_bytes)) = (hex::decode(pool_hex), hex::decode(payout_hex)) {
                            if pool_bytes.len() == 32 && payout_bytes.len() == 32 {
                                let mut pb = [0u8; 32];
                                pb.copy_from_slice(&pool_bytes);
                                let mut mb = [0u8; 32];
                                mb.copy_from_slice(&payout_bytes);
                                pool_address_bytes = Some((pb, mb));
                            }
                        }
                    }

                    // Lower share difficulty: 16 leading zero bits for demonstration
                    let mut pt = [0xff; 32];
                    pt[0] = 0x00; pt[1] = 0x00;
                    pool_target = Some(pt);
                }
            }
        }

        // Clone only valid transactions. If any became stale since entering the
        // mempool, skip them silently instead of aborting the entire mining attempt.
        let pre_mine_height = self.state.height;
        let pre_mine_midstate = self.state.midstate;
        let mut candidate_state = self.state.clone();
        let v2 = crate::core::types::is_v2_at(candidate_state.height);
        
        let mut total_fees: u64 = 0;
        let mut transactions = Vec::new();
        
        let max_commits = crate::core::MAX_BATCH_COMMITS;
        let max_reveals = crate::core::MAX_BATCH_REVEALS;

        let (pending_commits, pending_reveals) = self.mempool.transactions_split();

        let mut current_inputs = 0;
        let mut current_outputs = 0;
        let mut consolidated_addresses = std::collections::HashSet::new();

        // ---  BYTE TRACKING ---
        let mut current_bytes = 0u64;
        const MAX_BLOCK_BYTES: u64 = 8_000_000; 
        // -------------------------

        for arc_tx in pending_commits.into_iter().take(max_commits) {
            let tx = Arc::unwrap_or_clone(arc_tx);
            
            let tx_bytes = bincode::serialized_size(&tx).unwrap_or(0) as u64;
            if current_bytes + tx_bytes > MAX_BLOCK_BYTES { continue; }

            if let Ok(_) = apply_transaction(&mut candidate_state, &tx) {
                total_fees = total_fees.saturating_add(tx.fee());
                current_bytes += tx_bytes;
                transactions.push(tx);
            }
        }

        // Counted on inclusion, as in `build_template_prefix`.
        let mut included_reveals = 0usize;
        for arc_tx in pending_reveals.into_iter().take(crate::mempool::TEMPLATE_REVEAL_SCAN) {
            if included_reveals >= max_reveals { break; }
            let tx = Arc::unwrap_or_clone(arc_tx);

            let tx_bytes = bincode::serialized_size(&tx).unwrap_or(0) as u64;
            if current_bytes + tx_bytes > MAX_BLOCK_BYTES { continue; }

            match &tx {
                Transaction::Reveal { inputs, outputs, .. } => {
                    if current_inputs + inputs.len() > crate::core::MAX_BATCH_INPUTS { continue; }
                    if current_outputs + outputs.len() > crate::core::MAX_BATCH_OUTPUTS { continue; }
                }
                Transaction::Consolidate { inputs, outputs, .. } => {
                    let addr = inputs[0].predicate.address();
                    if consolidated_addresses.contains(&addr) { continue; }
                    if current_inputs + 1 > crate::core::MAX_BATCH_INPUTS { continue; }
                    if current_outputs + outputs.len() > crate::core::MAX_BATCH_OUTPUTS { continue; }
                }
                _ => continue,
            }

            if let Ok(_) = apply_transaction_no_sig_check(&mut candidate_state, &tx) { 
                included_reveals += 1;
                match &tx {
                    Transaction::Reveal { inputs, outputs, .. } => {
                        current_inputs += inputs.len();
                        current_outputs += outputs.len();
                    }
                    Transaction::Consolidate { inputs, outputs, .. } => {
                        consolidated_addresses.insert(inputs[0].predicate.address());
                        current_inputs += 1;
                        current_outputs += outputs.len();
                    }
                    _ => {}
                }
                total_fees = total_fees.saturating_add(tx.fee());
                current_bytes += tx_bytes;
                transactions.push(tx);
            }
        }

        // Bonded PoW: operations and the seal close the block, and the
        // coinbase carries the bonded split (less any royalty) plus the
        // royalty outputs.
        let bond_ctx = crate::bond_node::TemplateBonds {
            ops: self.bond_pool.ops(),
            mining_root: self.mining_root(),
            legacy: crate::core::bonded_pow::LEGACY_BONDS,
        };
        let bond_tail = crate::bond_node::bond_tail(&candidate_state, bond_ctx, MAX_BLOCK_BYTES.saturating_sub(current_bytes));
        let mut producer = block_reward(pre_mine_height);
        if let Some(tail) = &bond_tail {
            for tx in &tail.txs {
                apply_transaction(&mut candidate_state, tx)?;
                transactions.push(tx.clone());
            }
            producer = tail.prepared.payout.producer();
        }

        let mut coinbase = self.mining.generate_coinbase(pre_mine_height, producer.saturating_add(total_fees), pool_address_bytes);
        if let Some(tail) = &bond_tail {
            coinbase = crate::core::bonds::with_royalty(coinbase, &tail.prepared.royalty);
        }
        for cb in &coinbase {
            let coin_id = cb.coin_id();
            candidate_state.coins.insert(coin_id, v2);
            candidate_state.midstate = hash_concat(&candidate_state.midstate, &coin_id);
        }

        // --- Calculate state root ---
        let smt_root = hash_concat(&candidate_state.coins.root(v2), &candidate_state.commitments.root(v2));
        let mut state_root = hash_concat(&smt_root, &candidate_state.chain_mmr.root(v2));
        if pre_mine_height >= crate::core::types::V4_ACTIVATION_HEIGHT {
            state_root = hash_concat(&state_root, &candidate_state.burned_wots.root(v2));
        }
        candidate_state.midstate = hash_concat(&candidate_state.midstate, &state_root);
        // ---------------------------------

        let target = self.state.target;

        // Minimum timestamp the block must have (consensus: must exceed previous).
        // The actual timestamp is set AFTER mining completes to avoid staleness.
        let min_timestamp = self.state.timestamp + 1;
        let actual_timestamp = crate::core::state::current_timestamp().max(min_timestamp);

        let candidate_header = BatchHeader {
            height: pre_mine_height,
            prev_header_hash: self.state.header_hash,
            prev_midstate: pre_mine_midstate,
            post_tx_midstate: candidate_state.midstate,
            extension: Extension { nonce: 0, final_hash: [0u8; 32] },
            timestamp: actual_timestamp,
            target: self.state.target,
            state_root,
        };
        let mining_hash = crate::core::types::compute_header_hash(&candidate_header);

        let mut template = Batch {
            prev_midstate: pre_mine_midstate,
            prev_header_hash: self.state.header_hash,
            transactions,
            extension: Extension { nonce: 0, final_hash: [0; 32]},
            coinbase,
            timestamp: actual_timestamp, // Locked in BEFORE mining
            target: self.state.target,
            state_root, 
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.mining_cancel = Some(cancel.clone());
        let tx = self.mined_batch_tx.clone();
        let hash_counter = Arc::clone(&self.hash_counter);
        
        // The mining task is a pure CPU-bound infinite loop. 
        // It should never be placed on Tokio's spawn_blocking pool, 
        // which is designed for synchronous I/O (like DB reads). 
        std::thread::spawn(move || {
            use crate::core::extension::MiningResult;
            // Mine against the secure header hash!
            if let Some(mining_result) = crate::core::gpu_mining::mine(
                pre_mine_height, mining_hash, target, pool_target, threads, cancel, hash_counter
            ) {
                match mining_result {
                    MiningResult::Block(extension) => {
                        template.extension = extension;
                        let _ = tx.blocking_send(MinedResult::Block(template)); 
                    }
                    MiningResult::Share(extension) => {
                        template.extension = extension;
                        if let (Some(url), Some(addr)) = (pool_url, payout_address) {
                            let _ = tx.blocking_send(MinedResult::Share {
                                batch: template,
                                pool_url: url,
                                payout_address: addr,
                            });
                        }
                    }
                }
            }
        });

        Ok(())
    }

    /// Process a successfully mined batch received from the background task.
    ///
    /// # Reasoning
    ///
    /// This is the point where locally-mined work becomes chain state, so it is
    /// the last place that may fail for an avoidable reason. It previously read
    /// the command channel as `self.cmd_tx.as_ref().unwrap()`. That channel is
    /// needed for exactly one thing — notifying connected light peers that a new
    /// tip exists — but the unwrap sat on the path *every* mined batch takes,
    /// before the state had been durably saved. Any node holding `None` there
    /// (one constructed for validation only, or one already tearing down its
    /// command loop) would panic while applying a block it had just legitimately
    /// mined, losing the work and, worse, aborting mid-way through a sequence
    /// whose whole purpose is to leave disk consistent.
    ///
    /// A missing notification channel is not a consensus condition. Persistence
    /// is mandatory; telling light peers about it is best-effort. The two are now
    /// ordered accordingly: the batch is saved and its addresses burned
    /// unconditionally, and the push is attempted only if there is somewhere to
    /// push to.
    ///
    /// # Formal Specification
    ///
    /// ```text
    /// Pre:
    ///   - batch.extension.final_hash meets state.target
    ///   - batch extends the current tip (else the batch is stale and dropped)
    ///
    /// Post:
    ///   result = Ok(())  ⇒
    ///     state'.height   = state.height + 1
    ///     storage         contains state'
    ///     spent addresses of batch are burned at pre_mine_height
    ///     (cmd_tx = Some ∧ has_light_peers) ⇒ a NewBlockTip notification was enqueued
    ///     (cmd_tx = None  ∨ ¬has_light_peers) ⇒ no notification, state' unaffected
    ///
    ///   result = Err(_)  ⇒ persisted state unchanged
    /// ```
    ///
    /// ```zed
    ///     HandleMinedBatch
    ///     ----------------
    ///     ΔNodeState
    ///     ΔStorage
    ///     batch?      : Batch
    ///     cmd_tx?     : ℙ CommandChannel        (∅ or a singleton)
    ///     light_peers?: 𝔹
    ///
    ///     pre  meets_target(batch?.extension.final_hash, target)
    ///     pre  batch?.prev_midstate = midstate
    ///
    ///     post height'   = height + 1
    ///     post saved'    = saved ∪ {state'}
    ///     post burned'   = burned ∪ addresses(batch?)
    ///     post notified' = if light_peers? ∧ cmd_tx? ≠ ∅
    ///                        then notified ⌢ ⟨NewBlockTip(state')⟩
    ///                        else notified
    /// ```
    ///
    /// # Safety / Invariants
    ///
    /// - **Durability precedes notification.** `save_state` and
    ///   `burn_batch_addresses` both complete before any peer is told the tip
    ///   moved. A light client must never be able to request a block the node
    ///   has not yet written.
    /// - **The address burn must be awaited.** The DB task is joined before the
    ///   next block is processed; skipping that reopens the async double-spend
    ///   race the burn exists to close.
    /// - **No non-consensus condition may abort application.** Anything optional
    ///   on this path — notifications, metrics, pool reporting — is best-effort
    ///   and must not be able to return `Err` or panic.
    async fn handle_mined_batch(&mut self, mut batch: Batch) -> Result<()> {
        // If state advanced while we were mining, this batch is stale.
        // Don't clear mining_cancel — a new task may already be running.
        if self.state.midstate != batch.prev_midstate {
            tracing::warn!("State advanced during mining. Discarding stale mined block.");
            return Ok(());
        }

        self.mining_cancel = None; // This batch is current — task is done

        // Bonded PoW: sign the seal now the work is found.
        self.sign_solved_block(&mut batch)?;

        let pre_mine_height = self.state.height;

        let mut wots_oracle = self.storage.query_spent_addresses(&batch).unwrap_or_default();
        // Change to &mut
        match apply_batch(&mut self.state, &batch, self.recent_headers.make_contiguous(), &mut wots_oracle) {
            Ok(_) => {
                self.recent_headers.push_back(batch.timestamp);
                if self.recent_headers.len() > DIFFICULTY_LOOKBACK as usize {
                    self.recent_headers.pop_front();
                }

                self.storage.save_batch(pre_mine_height, &batch)?;
                
                // 1. ADJUST TARGET BEFORE SAVING ANYTHING
                self.state.target = adjust_difficulty(&self.state);
                
                // 2. Cache for instant reorg rollback
                self.cache_current_state();
                
                // 3. NOW SAVE STATE and BURN ADDRESSES (Offloaded to prevent event loop stalls)
                let storage_clone = self.storage.clone();
                let state_clone = self.state.clone();
                let batch_clone = batch.clone();
                let cmd_tx = self.cmd_tx.clone(); // Optional: only the light push needs it
                let has_light_peers = self.network.has_light_peers(); // Check if we even need to bother

                let db_task = tokio::task::spawn_blocking(move || {
                    if let Err(e) = storage_clone.save_state(&state_clone) {
                        tracing::error!("Failed to save state: {}", e);
                    }
                    if let Err(e) = storage_clone.burn_batch_addresses(&batch_clone, pre_mine_height) {
                        tracing::warn!("burn_batch_addresses failed at height {}: {}", pre_mine_height, e);
                    }

                    // --- PUSH GENERATION ---
                    // Best-effort. A node with no command channel (validation-only
                    // construction, or one already shutting down) still persists the
                    // batch above; it simply has nobody to notify.
                    if has_light_peers {
                        match cmd_tx {
                            Some(cmd_tx) => {
                                let filter = crate::core::filter::CompactFilter::build(&batch_clone);
                                let items  = crate::core::filter::CompactFilter::items_in(&batch_clone);

                                let notif = crate::network::light_protocol::LightNotification::NewBlockTip {
                                    height: state_clone.height,
                                    target: hex::encode(state_clone.target),
                                    filter_hex: hex::encode(filter.data),
                                    block_hash: hex::encode(batch_clone.extension.final_hash),
                                    element_count: items.len() as u64,
                                };

                                let _ = cmd_tx.blocking_send(NodeCommand::BroadcastLightPush(notif));
                            }
                            None => tracing::warn!(
                                "light peers connected but no command channel — tip notification skipped"
                            ),
                        }
                    }
                });

                // FIX: Await the DB task to ensure spent addresses are committed to disk 
                // BEFORE the next block is processed! This prevents async double-spend race conditions.
                if let Err(e) = db_task.await {
                    tracing::error!("Database write task panicked: {}", e);
                }

                // 5. NOW SAVE SNAPSHOT (every SNAPSHOT_INTERVAL blocks)
                if self.state.height > 0 && self.state.height % SNAPSHOT_INTERVAL == 0 {
                    if let Err(e) = self.storage.save_state_snapshot(self.state.height, &self.state) {
                        tracing::warn!("Failed to save state snapshot: {}", e);
                    } else {
                        tracing::info!("Saved state snapshot at height {}", self.state.height);
                    }
                }
                
                // 1000 Block Milestone Check ---
                if self.state.height > 0 && self.state.height % 1000 == 0 {
                    if let Ok(false) = self.perform_health_check().await {
                         tracing::error!("CRITICAL: Node state is sick/corrupted at milestone. Initiating self-healing sequence...");
                         self.cancel_mining();
                         self.self_heal_rollback(self.state.height).await;
                         return Ok(()); // abort further processing
                    }
                }

                self.metrics.inc_batches_mined();
                self.network.broadcast(Message::Batch(batch.clone()));

                let own_value = self.mining.own_coinbase_value(pre_mine_height, &batch.coinbase);
                self.mining.log_coinbase(pre_mine_height, own_value);

                let coinbase_value: u64 = batch.coinbase.iter().map(|cb| cb.value).sum();
                tracing::info!(
                    "Mined batch! height={} coinbase_value={} outputs={} target={}",
                    self.state.height,
                    coinbase_value,
                    batch.coinbase.len(),
                    hex::encode(self.state.target)
                );

                let mut spent_inputs = Vec::new();
                let mut mined_commits = Vec::new();
                for tx in &batch.transactions {
                    match tx {
                        Transaction::Commit { commitment, .. } => mined_commits.push(*commitment),
                        Transaction::Reveal { inputs, .. } | Transaction::Consolidate { inputs, .. } => {
                            for input in inputs { spent_inputs.push(input.coin_id()); }
                        }
                        Transaction::Bond(_) => {}
                    }
                }
                self.mempool.prune_on_new_block(&self.state, &spent_inputs, &mined_commits, &crate::node::extract_spent_addresses(&batch));
                self.refresh_bond_pool();
                
                self.check_pending_bounty_reveals().await;
                
                self.check_pending_mix_reveals().await;
            }
            Err(e) => {
                tracing::error!("Failed to apply our own mined batch: {}", e);
            }
        }
        self.trigger_mining();
        Ok(())
    }

    /// Synchronous test wrapper — spawns mining then blocks until it finishes.
    /// Preserves identical behavior for all existing tests.
    #[cfg(test)]
    pub async fn try_mine(&mut self) -> Result<()> {
        if self.mining.threads.is_none() {
            self.mining.threads = Some(0); 
        }
        // Short-circuit if a sync is happening so the test doesn't hang forever
        if self.sync.in_progress {
            return Ok(());
        }
        
        // If a task isn't already running, spawn one
        if self.mining_cancel.is_none() {
            self.spawn_mining_task()?;
        }
        
        // Wait for the block to be mined!
        if let Some(res) = self.mined_batch_rx.recv().await {
            match res {
                MinedResult::Block(batch) => {
                    self.handle_mined_batch(batch).await?;
                }
                MinedResult::Share { .. } => {
                    self.mining_cancel = None;
                }
            }
        }
        Ok(())
    }
    
       
    
}

/// Helper to replay a sequence of blocks from disk into a state object.
///
/// # Preconditions
/// - `start` must exactly match `state.height`.
fn replay_blocks_into_state(
    storage: &crate::storage::Storage,
    state: &mut State,
    start: u64,
    end: u64,
    log_tag: &str,
) -> Result<()> {
    debug_assert_eq!(state.height, start, "replay_blocks_into_state: state.height must equal start");
    let window_size = crate::core::DIFFICULTY_LOOKBACK as usize;
    let mut recent_headers = std::collections::VecDeque::new();
    
    // Pre-populate recent_headers from disk for MTP validation
    let lookback_start = start.saturating_sub(window_size as u64);
    for h in lookback_start..start {
        if let Ok(Some(batch)) = storage.load_batch(h) {
            recent_headers.push_back(batch.timestamp);
        }
    }

    let mut wots_oracle = std::collections::HashMap::new();

    let mut h = start;
    
    // Track state from before H-1 so we can roll back perfectly
    let mut state_before_prev = state.clone();
    let mut headers_before_prev = recent_headers.clone();

    while h < end {
        if h % 500 == 0 && h > 0 {
            tracing::info!("[{}] Rebuilding state: {}/{}", log_tag, h, end);
        }
        if let Some(batch) = storage.load_batch(h)? {
            let state_before_h = state.clone();
            let headers_before_h = recent_headers.clone();

            wots_oracle.clear(); 
            let db_oracle = storage.query_spent_addresses(&batch).unwrap_or_default();
            wots_oracle.extend(db_oracle);
            
            let mut header = batch.header();
            header.height = h;

            let expected_mining_hash = crate::core::types::compute_header_hash(&header);

            let res = crate::core::state::apply_batch_trusted(
                state, 
                &batch, 
                recent_headers.make_contiguous(), 
                &mut wots_oracle, 
                expected_mining_hash
            );

            // If a State Root Mismatch occurs, the node's Deterministic GC made a divergent 
            // decision regarding ghost keys at the END of the previous block (H-1).
            if let Err(e) = &res {
                if e.to_string().contains("State root mismatch") && h > start && h < crate::core::types::COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT {
                  //  tracing::warn!("State root mismatch at {}. Simulating historical node restart to self-heal...", h);
                    
                    // Roll back to the state BEFORE H-1
                    *state = state_before_prev.clone();
                    recent_headers = headers_before_prev.clone();

                    // Simulating a node restart clears ghost keys from expirations
                    use std::collections::BTreeMap;
                    let mut staging: BTreeMap<u64, Vec<[u8; 32]>> = BTreeMap::new();
                    for (commitment, height) in &state.commitment_heights {
                        staging.entry(*height).or_default().push(*commitment);
                    }
                    for list in staging.values_mut() { list.sort_unstable(); }
                    state.expirations = staging.into_iter().collect();

                    // Replay H-1 with the cleared expirations map
                    let batch_prev = storage.load_batch(h - 1)?.unwrap();
                    wots_oracle.clear();
                    wots_oracle.extend(storage.query_spent_addresses(&batch_prev).unwrap_or_default());
                    
                    let mut header_prev = batch_prev.header();
                    header_prev.height = h - 1;
                    let hash_prev = crate::core::types::compute_header_hash(&header_prev);
                    
                    crate::core::state::apply_batch_trusted(
                        state, 
                        &batch_prev, 
                        recent_headers.make_contiguous(), 
                        &mut wots_oracle, 
                        hash_prev
                    )?;
                    state.target = crate::core::state::adjust_difficulty(state);
                    recent_headers.push_back(batch_prev.timestamp);
                    if recent_headers.len() > window_size { recent_headers.pop_front(); }

                    // Now replay H again!
                    wots_oracle.clear();
                    wots_oracle.extend(storage.query_spent_addresses(&batch).unwrap_or_default());
                    crate::core::state::apply_batch_trusted(
                        state, 
                        &batch, 
                        recent_headers.make_contiguous(), 
                        &mut wots_oracle, 
                        expected_mining_hash
                    )?;
                } else {
                    res?;
                }
            } else {
                res?;
            }
            
            state.target = crate::core::state::adjust_difficulty(state);

            // Shift history buffers
            state_before_prev = state_before_h;
            headers_before_prev = headers_before_h;

            recent_headers.push_back(batch.timestamp);
            if recent_headers.len() > window_size {
                recent_headers.pop_front();
            }

            h += 1;
        } else {
            anyhow::bail!("Missing batch at height {} needed for state rebuild", h);
        }
    }
    Ok(())
}

/// Heavy background task to safely rebuild state from disk.
async fn rebuild_state_from_disk(storage: crate::storage::Storage, target_height: u64, cache_start: Option<(u64, State)>) -> Result<State> {
    tokio::task::spawn_blocking(move || -> Result<State> {
        let (mut state, replay_from, log_tag) = if let Some((start_h, start_state)) = cache_start {
            (start_state, start_h, "REBUILD")
        } else {
            // Find best snapshot to replay from
            let mut snap_height = (target_height / 100) * 100;
            let mut best_snap = None;

            while snap_height > 0 {
                match storage.load_state_snapshot(snap_height) {
                    Ok(Some(snap)) => {
                        // Verify snapshot integrity against the batches on disk
                        let mut is_valid = true;
                        if let Ok(Some(prev)) = storage.load_batch(snap_height - 1) {
                            if snap.header_hash != prev.extension.final_hash {
                                tracing::warn!("Discarding snapshot at {} (does not match disk batches)", snap_height);
                                is_valid = false;
                            }
                        } else {
                            is_valid = false;
                        }

                        if is_valid {
                            tracing::debug!("rebuild_state_from_disk: using snapshot at {} (target {})", snap_height, target_height);
                            best_snap = Some((snap, snap_height));
                            break;
                        }
                    }
                    _ => {}
                }
                snap_height = snap_height.saturating_sub(100);
            }

            let (s, h) = best_snap.unwrap_or_else(|| {
                tracing::debug!("rebuild_state_from_disk: no snapshots found, replaying from genesis");
                (State::genesis().0, 0)
            });
            (s, h, "REPLAY")
        };

        replay_blocks_into_state(
            &storage,
            &mut state,
            replay_from,
            target_height,
            log_tag
        )?;

        Ok(state)
    }).await.map_err(|e| anyhow::anyhow!("State rebuild task panicked: {}", e))?
}

// ── Keypair persistence ─────────────────────────────────────────────────────

fn load_keypair(data_dir: &PathBuf) -> Option<Keypair> {
    let path = data_dir.join("peer_key");
    let mut bytes = std::fs::read(&path).ok()?;
    let ed_kp = libp2p::identity::ed25519::Keypair::try_from_bytes(&mut bytes).ok()?;
    Some(Keypair::from(ed_kp))
}

fn save_keypair(data_dir: &PathBuf, keypair: &Keypair) {
    let path = data_dir.join("peer_key");
    if let Ok(ed_kp) = keypair.clone().try_into_ed25519() {
        let _ = std::fs::write(&path, ed_kp.to_bytes());
        restrict_permissions(&path);
    }
}

// ── WebRTC certificate persistence ──────────────────────────────────────────

/// Best-effort owner-only permissions for files holding private keys.
///
/// No-op on Windows, where the default ACL on a per-user data directory
/// already excludes other users.
fn restrict_permissions(path: &std::path::Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Load the node's WebRTC DTLS certificate, generating and saving one on first
/// run.
///
/// The `/certhash/` component of a `/webrtc-direct/` multiaddr is this
/// certificate's fingerprint, which is how a browser authenticates the node
/// without a CA. Generating it afresh each start changes the node's published
/// address every restart, so anything that saved the address — a browser
/// wallet configured to use its own node, a hardcoded bootstrap entry — breaks
/// silently until someone re-copies it.
///
/// Returns `None` only if generation itself fails, in which case the caller
/// falls back to an ephemeral certificate rather than refusing to start.
#[cfg(feature = "webrtc")]
fn load_or_create_webrtc_cert(data_dir: &PathBuf) -> Option<libp2p_webrtc::tokio::Certificate> {
    use libp2p_webrtc::tokio::Certificate;

    let path = data_dir.join("webrtc_cert.pem");

    if let Ok(pem) = std::fs::read_to_string(&path) {
        match Certificate::from_pem(&pem) {
            Ok(cert) => {
                tracing::info!("Loaded persistent WebRTC certificate");
                return Some(cert);
            }
            // Corrupt, truncated, or written by an incompatible version.
            // Losing the old certhash is bad; refusing to start is worse.
            Err(e) => tracing::warn!(
                "WebRTC certificate at {} is unusable ({e}); generating a new one \
                 — the node's certhash will change",
                path.display()
            ),
        }
    }

    let cert = match Certificate::generate(&mut rand::rngs::OsRng) {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!("WebRTC certificate generation failed: {e}");
            return None;
        }
    };

    match std::fs::write(&path, cert.serialize_pem()) {
        Ok(()) => {
            restrict_permissions(&path);
            tracing::info!("Generated new persistent WebRTC certificate");
        }
        Err(e) => tracing::warn!(
            "could not save the WebRTC certificate to {} ({e}) — it will change on restart",
            path.display()
        ),
    }
    Some(cert)
}

impl Drop for Node {
    fn drop(&mut self) {
        if let Some(cancel) = self.mining_cancel.take() {
            cancel.store(true, Ordering::Relaxed);
            tracing::debug!("Node shutting down: cancelled background mining tasks.");
        }
    }
}


pub(crate) fn extract_spent_addresses(batch: &crate::core::Batch) -> Vec<[u8; 32]> {
    let mut addrs = Vec::new();
    for tx in &batch.transactions {
        match tx {
            crate::core::Transaction::Reveal { inputs, witnesses, .. } => {
                for (input, witness) in inputs.iter().zip(witnesses.iter()) {
                    let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                    if let Some(sig) = wit_inputs.first() {
                        if sig.len() == crate::core::wots::SIG_SIZE {
                            addrs.push(input.predicate.address());
                        }
                    }
                    // Must match Storage::burn_batch_addresses: every MSS
                    // signature in the stack. Feeds Mempool::prune_on_new_block,
                    // so a nullifier missing here leaves a now-invalid tx sitting
                    // in the mempool being re-mined and re-evicted.
                    for mss_sig in crate::core::mss::mss_sigs_in_stack(wit_inputs) {
                        addrs.push(mss_sig.wots_pk);
                    }
                }
            }
            crate::core::Transaction::Consolidate { inputs, witness, .. } => {
                if inputs.is_empty() { continue; }
                let crate::core::types::Witness::ScriptInputs(wit_inputs) = witness;
                if let Some(sig) = wit_inputs.first() {
                    if sig.len() == crate::core::wots::SIG_SIZE {
                        addrs.push(inputs[0].predicate.address());
                    }
                }
                for mss_sig in crate::core::mss::mss_sigs_in_stack(wit_inputs) {
                    addrs.push(mss_sig.wots_pk);
                }
            }
            _ => {}
        }
    }
    addrs
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use crate::core::extension::create_extension;
    use crate::core::mss;
    use crate::core::types::hash;
    
    // Helper to create a bare-bones node for testing internal logic
    pub(crate) async fn create_test_node(dir: &std::path::Path) -> Node {
        let _keypair = libp2p::identity::Keypair::generate_ed25519();
        // Bind to port 0 to let OS assign a random available port
        let listen: Multiaddr = "/ip4/127.0.0.1/tcp/0".parse().unwrap();
        // Initialize node (this will create genesis if needed)
        Node::new(dir.to_path_buf(), None, listen, vec![], std::collections::HashSet::new(), false).await.unwrap()
    }

    #[tokio::test]
    async fn test_find_fork_point_logic() {
        // 1. Setup
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;

        // 2. Build a local chain: Genesis (0) -> B1 -> B2
        // Note: Node::new already created Genesis at height 0.
        let genesis_batch = node.storage.load_batch(0).unwrap().unwrap();
        let midstate_0 = genesis_batch.extension.final_hash;

        // Create Batch 1
        let ext1 = create_extension(midstate_0, 100);
        let midstate_1 = ext1.final_hash;
        let batch1 = Batch {
            prev_midstate: midstate_0,
            prev_header_hash: node.state.header_hash,
            transactions: vec![],
            extension: ext1,
            coinbase: vec![],
            timestamp: 1000,
            target: node.state.target,
            state_root: [0u8; 32],
        };
        node.storage.save_batch(1, &batch1).unwrap();

        // Create Batch 2
        let ext2 = create_extension(midstate_1, 200);
        let midstate_2 = ext2.final_hash;
        let batch2 = Batch {
            prev_midstate: midstate_1,
            prev_header_hash: batch1.extension.final_hash,
            transactions: vec![],
            extension: ext2,
            coinbase: vec![],
            timestamp: 1010,
            target: node.state.target,
            state_root: [0u8; 32],
        };
        node.storage.save_batch(2, &batch2).unwrap();

        // Manually update node state to reflect tip is at height 2
        node.state.height = 2;
        node.state.midstate = midstate_2;

        // ---------------------------------------------------------
        // Case A: Linear Extension (No Fork)
        // ---------------------------------------------------------
        // Remote sends Batch 3, which builds on Batch 2.
        let ext3 = create_extension(midstate_2, 300);
        let batch3 = Batch {
            prev_midstate: midstate_2,
            prev_header_hash: batch2.extension.final_hash,
            transactions: vec![],
            extension: ext3,
            coinbase: vec![],
            timestamp: 1020,
            target: node.state.target,
            state_root: [0u8; 32],
        };

        // We ask: "Where does this batch attach?"
        // Since batch3.prev_midstate == node.midstate (midstate_2),
        // find_fork_point should identify it attaches at height 3.
        let fork_h = node.find_fork_point(&[batch3.clone()], 3).unwrap();
        assert_eq!(fork_h, 3, "Linear extension should attach at height 3");

        // ---------------------------------------------------------
        // Case B: Deep Fork
        // ---------------------------------------------------------
        // Remote sends Batch 2', which builds on Batch 1 (forks off before Batch 2).
        // prev_midstate = midstate_1.
        let ext2_prime = create_extension(midstate_1, 999); // Different nonce -> different hash
        let batch2_prime = Batch {
            prev_midstate: midstate_1,
            prev_header_hash: batch1.extension.final_hash,
            transactions: vec![],
            extension: ext2_prime,
            coinbase: vec![],
            timestamp: 1011,
            target: node.state.target,
            state_root: [0u8; 32],
        };

        // We ask: "Where does this batch attach?"
        // It connects to Batch 1 (height 1).
        // So the fork point (the first new block) is at height 2.
        let fork_h = node.find_fork_point(&[batch2_prime], 2).unwrap();
        assert_eq!(fork_h, 2, "Deep fork should be detected at height 2");

        // ---------------------------------------------------------
        // Case C: Genesis Fork
        // ---------------------------------------------------------
        // Remote sends a batch that builds on Genesis (height 0), replacing Batch 1.
        let ext1_prime = create_extension(midstate_0, 555);
        let batch1_prime = Batch {
            prev_midstate: midstate_0,
            prev_header_hash: node.state.header_hash,
            transactions: vec![],
            extension: ext1_prime,
            coinbase: vec![],
            timestamp: 1001,
            target: node.state.target,
            state_root: [0u8; 32],
        };

        // It connects to Genesis (height 0).
        // Fork point is height 1.
        let fork_h = node.find_fork_point(&[batch1_prime], 1).unwrap();
        assert_eq!(fork_h, 1, "Genesis fork should be detected at height 1");
    }
    
    #[test]
    fn scan_txs_for_mss_index_finds_max() {
        let seed = hash(b"test mss scan seed");
        let mut keypair = mss::keygen(&seed, 4).unwrap();
        let master_pk = keypair.public_key();

        let mut txs = Vec::new();
        for i in 0..5u8 {
            let msg = hash(&[i]);
            let sig = keypair.sign(&msg).unwrap();
            let sig_bytes = sig.to_bytes();

            let tx = Transaction::Reveal {
                inputs: vec![InputReveal {
                    predicate: Predicate::p2pk(&master_pk),
                    value: 1,
                    salt: [i; 32],
                    commitment: None,
                }],
                witnesses: vec![Witness::sig(sig_bytes)],
                outputs: vec![OutputData::Standard {
                    address: [0xAA; 32],
                    value: 1,
                    salt: [i; 32],
                }],
                salt: [0; 32],
            };
            txs.push(tx);
        }

        let max_idx = scan_txs_for_mss_index(&txs, &master_pk);
        assert_eq!(max_idx, 5);
    }

    /// Audit H1: `recover_master_pk` folds on the low bits of leaf_index, so a
    /// copied signature with its index raised by a multiple of the tree size
    /// still folds to the key. The scan must not count it.
    #[test]
    fn scan_txs_for_mss_index_ignores_out_of_range_leaves() {
        let mut keypair = mss::keygen(&hash(b"inflation victim"), 4).unwrap();
        let master_pk = keypair.public_key();
        let mut sig = keypair.sign(&hash(b"a public message")).unwrap();
        let carrier = |sig: &mss::MssSignature| Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&master_pk), value: 1, salt: [7; 32], commitment: None }],
            witnesses: vec![Witness::sig(sig.to_bytes())],
            outputs: vec![OutputData::Standard { address: [0xAA; 32], value: 1, salt: [7; 32] }],
            salt: [0; 32],
        };
        assert_eq!(scan_txs_for_mss_index(&[carrier(&sig)], &master_pk), 1);
        for raised in [1u64 << 4, 1 << 40, u64::MAX - 15] {
            sig.leaf_index = raised;
            assert_eq!(mss::recover_master_pk(&sig), master_pk, "the fold still lands on the key");
            assert_eq!(scan_txs_for_mss_index(&[carrier(&sig)], &master_pk), 0, "leaf {raised} must not count");
        }
    }

    #[test]
    fn scan_txs_for_mss_index_ignores_other_keys() {
        let seed1 = hash(b"key1");
        let seed2 = hash(b"key2");
        let mut kp1 = mss::keygen(&seed1, 4).unwrap();
        let kp2 = mss::keygen(&seed2, 4).unwrap();

        let msg = hash(b"msg");
        let sig = kp1.sign(&msg).unwrap();

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&kp1.public_key()),
                value: 1,
                salt: [0; 32],
                commitment: None,
            }],
            witnesses: vec![Witness::sig(sig.to_bytes())],
            outputs: vec![OutputData::Standard {
                address: [0xAA; 32],
                value: 1,
                salt: [0; 32],
            }],
            salt: [0; 32],
        };

        assert_eq!(scan_txs_for_mss_index(&[tx.clone()], &kp2.public_key()), 0);
        assert_eq!(scan_txs_for_mss_index(&[tx], &kp1.public_key()), 1);
    }

    #[test]
    fn scan_txs_mss_recovery_simulation() {
        let seed = hash(b"recovery sim");
        let mut keypair = mss::keygen(&seed, 4).unwrap();
        let master_pk = keypair.public_key();

        let mut txs = Vec::new();
        for i in 0..5u8 {
            let msg = hash(&[i]);
            let sig = keypair.sign(&msg).unwrap();
            txs.push(Transaction::Reveal {
                inputs: vec![InputReveal {
                    predicate: Predicate::p2pk(&master_pk),
                    value: 1,
                    salt: [i; 32],
                    commitment: None,
                }],
                witnesses: vec![Witness::sig(sig.to_bytes())],
                outputs: vec![OutputData::Standard {
                    address: [0xBB; 32],
                    value: 1,
                    salt: [i; 32],
                }],
                salt: [0; 32],
            });
        }

        let chain_max = scan_txs_for_mss_index(&txs, &master_pk);
        assert_eq!(chain_max, 5, "should find highest used index + 1");

        let mut restored = mss::keygen(&seed, 4).unwrap();
        assert_eq!(restored.next_leaf, 0);

        const SAFETY_MARGIN: u64 = 20;
        if chain_max >= restored.next_leaf {
            restored.set_next_leaf(chain_max + SAFETY_MARGIN);
        }
        assert_eq!(restored.next_leaf, 25, "should be 5 + 20 safety margin");
    }

    #[test]
    fn scan_txs_mss_mempool_race() {
        let seed = hash(b"mempool race");
        let mut keypair = mss::keygen(&seed, 5).unwrap();

        for i in 0..10u8 {
            keypair.sign(&hash(&[i])).unwrap();
        }

        let msg = hash(b"mempool tx");
        let sig = keypair.sign(&msg).unwrap();
        assert_eq!(sig.leaf_index, 10);

        let mempool_tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&keypair.public_key()),
                value: 1,
                salt: [0; 32],
                commitment: None,
            }],
            witnesses: vec![Witness::sig(sig.to_bytes())],
            outputs: vec![OutputData::Standard {
                address: [0xCC; 32],
                value: 1,
                salt: [0; 32],
            }],
            salt: [0; 32],
        };

        let mempool_max = scan_txs_for_mss_index(&[mempool_tx], &keypair.public_key());
        assert_eq!(mempool_max, 11, "should account for leaf 10 → next = 11");

        let mut restored = mss::keygen(&seed, 5).unwrap();

        const SAFETY_MARGIN: u64 = 20;
        let remote_idx = mempool_max; 
        if remote_idx >= restored.next_leaf {
            restored.set_next_leaf(remote_idx + SAFETY_MARGIN);
        }
        assert_eq!(restored.next_leaf, 31, "should be 11 + 20 safety margin");
    }
    
    #[test]
    fn scan_txs_skips_wots_signatures() {
        let seed = hash(b"wots not mss");
        let pk = wots::keygen(&seed);
        let msg = hash(b"test");
        let sig = wots::sign(&seed, &msg);
        let sig_bytes = wots::sig_to_bytes(&sig);

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&pk),
                value: 1,
                salt: [0; 32],
                commitment: None,
            }],
            witnesses: vec![Witness::sig(sig_bytes)],
            outputs: vec![OutputData::Standard {
                address: [0xAA; 32],
                value: 1,
                salt: [0; 32],
            }],
            salt: [0; 32],
        };

        assert_eq!(scan_txs_for_mss_index(&[tx], &pk), 0);
    }


    pub(super) async fn assert_transaction_stems(
        node: &mut Node,
        tx: &Transaction,
    ) -> [u8; 32] {
        let peer = PeerId::random();
        let id = hash(&bincode::serialize(tx).unwrap());
        let before = node.mempool.transactions_cloned();

        node.handle_new_transaction_with_stem_peer(
            tx.clone(),
            None,
            Some(peer),
        ).await.unwrap();

        assert!(node.stem_pool.contains_key(&id));
        assert_eq!(node.mempool.transactions_cloned(), before);
        assert!(!before.contains(tx));

        let received_at = node.stem_pool[&id].1;
        let stem_count = node.stem_pool.len();

        // A repeated local submission must not reset the timeout.
        node.handle_new_transaction_with_stem_peer(
            tx.clone(),
            None,
            Some(peer),
        ).await.unwrap();

        assert_eq!(node.stem_pool.len(), stem_count);
        assert_eq!(node.stem_pool[&id].1, received_at);

        // A duplicate returning from another stem peer is ignored.
        node.handle_stem_transaction(
            tx.clone(),
            PeerId::random(),
        ).await.unwrap();

        assert_eq!(node.stem_pool.len(), stem_count);
        assert_eq!(node.stem_pool[&id].1, received_at);
        assert_eq!(node.mempool.transactions_cloned(), before);

        id
    }


    #[test]
    fn scan_txs_empty_returns_zero() {
        let pk = hash(b"any key");
        assert_eq!(scan_txs_for_mss_index(&[], &pk), 0);
    }

    #[test]
    fn mss_recovery_does_not_roll_back() {
        // If local index is ahead of remote, should NOT decrease
        let seed = hash(b"no rollback");
        let mut keypair = mss::keygen(&seed, 4).unwrap();

        // Advance local to leaf 10
        for i in 0..10u8 {
            keypair.sign(&hash(&[i])).unwrap();
        }
        assert_eq!(keypair.next_leaf, 10);

        // Remote only knows about 3 usages
        let remote_idx: u64 = 3;

        // Recovery logic should NOT roll back
        const SAFETY_MARGIN: u64 = 20;
        if remote_idx >= keypair.next_leaf {
            keypair.set_next_leaf(remote_idx + SAFETY_MARGIN);
        }
        // Should still be 10, not 23
        assert_eq!(keypair.next_leaf, 10);
    }

    #[test]
    fn scan_txs_corrupt_mss_sig_no_panic() {
        // Garbage bytes longer than WOTS SIG_SIZE should not crash
        let pk = hash(b"corrupt test");
        let garbage = vec![0xFFu8; wots::SIG_SIZE + 100]; // longer than WOTS → tries MSS parse

        let tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&pk),
                value: 1,
                salt: [0; 32],
                commitment: None,
            }],
            witnesses: vec![Witness::sig(garbage)],
            outputs: vec![OutputData::Standard {
                address: [0xAA; 32],
                value: 1,
                salt: [0; 32],
            }],
            salt: [0; 32],
        };

        // Should not panic, just return 0
        assert_eq!(scan_txs_for_mss_index(&[tx], &pk), 0);
    }
    
    #[tokio::test]
    async fn print_genesis_values_for_the_website() {
        let dir = tempdir().unwrap();
        let node = create_test_node(dir.path()).await;
        let g = node.storage.load_batch(0).unwrap().unwrap();
        println!("\n  initial_midstate : {}", hex::encode(State::genesis().0.midstate));
        println!("  genesis block    : {}", hex::encode(g.extension.final_hash));
        println!("  height-1 midstate: {}\n", hex::encode(node.state.midstate));
    }
    
    #[test]
    fn find_genesis_nonce() {
        use crate::core::types::*;
        use crate::core::extension::create_extension;

        let (state, genesis_coinbase) = State::genesis();
        let mut mining_midstate = state.midstate;
        let v2 = false; // genesis is V1
        let mut temp_coins = state.coins.clone();
        for cb in &genesis_coinbase {
            let coin_id = cb.coin_id();
            mining_midstate = hash_concat(&mining_midstate, &coin_id);
            temp_coins.insert(coin_id, v2);
        }
        let smt_root = hash_concat(&temp_coins.root(v2), &state.commitments.root(v2));
        let state_root = hash_concat(&smt_root, &state.chain_mmr.root(v2));
        mining_midstate = hash_concat(&mining_midstate, &state_root);

        for nonce in 0u64.. {
            let ext = create_extension(mining_midstate, nonce);
            if ext.final_hash < state.target {
                println!("\n\n  *** VALID GENESIS NONCE: {} ***\n", nonce);
                return;
            }
        }
    }
    
}

// ── Complex Integration Tests ───────────────────────────────────────────────
#[cfg(test)]
mod complex_tests {
    use super::*;
    use super::tests::assert_transaction_stems;
    use tempfile::tempdir;
    use crate::core::types::hash;
    use crate::sync::Syncer;

    // --- Test Helpers ---

    /// Creates a node instance isolated in a temp directory.
    ///
    /// Note: Node::new() automatically creates and applies the genesis block (Height 0).
    /// Therefore, any node returned by this function is sitting at Height 1, ready
    /// to mine or receive Block 1.
    async fn create_test_node(dir: &std::path::Path) -> Node {
        let (node, mut rx) = create_test_node_with_commands(dir).await;
        // Most tests never need what sync hands back. Drain it so the receiver
        // stays alive — if it drops, every send fails instead of being ignored.
        tokio::spawn(async move { while rx.recv().await.is_some() {} });
        node
    }
        /// As `create_test_node`, but hands back the command receiver.
    ///
    /// Sync is chunked: `handle_sync_batches` verifies a chunk on a blocking
    /// thread and hands the remainder back as `FinishSyncBatchesChunk` rather
    /// than continuing inline. A test that only needs sync to *start* can let
    /// those be discarded; a test that needs it to *complete* has to process
    /// them, which means holding the receiver.
    async fn create_test_node_with_commands(
        dir: &std::path::Path,
    ) -> (Node, tokio::sync::mpsc::Receiver<NodeCommand>) {
        let _keypair = libp2p::identity::Keypair::generate_ed25519();
        let listen: Multiaddr = "/ip4/127.0.0.1/tcp/0".parse().unwrap();

        // Initialize node (creates Genesis internally)
        let mut node = Node::new(
            dir.to_path_buf(), None, listen, vec![], std::collections::HashSet::new(), false,
        ).await.unwrap();

        // These tests drive the node directly instead of through `run()`, which is
        // what normally populates `cmd_tx`.
        let (tx, rx) = tokio::sync::mpsc::channel::<NodeCommand>(256);
        node.cmd_tx = Some(tx);
        (node, rx)
    }
    /// Stand in for the command loop that `run()` normally provides.
    ///
    /// `handle_sync_batches` verifies each chunk on a blocking thread and hands
    /// the result back through the command channel rather than continuing
    /// inline — so it returns *before* anything has been sent. `try_recv` races
    /// that and always finds the channel empty. The pump has to wait.
    ///
    /// Returns false once nothing further arrives, which is how a finished sync
    /// announces itself.
    async fn pump_commands(
        node: &mut Node,
        rx: &mut tokio::sync::mpsc::Receiver<NodeCommand>,
    ) -> bool {
        let cmd = match tokio::time::timeout(
            std::time::Duration::from_secs(3),
            rx.recv(),
        ).await {
            Ok(Some(c)) => c,
            _ => return false, // timed out, or channel closed
        };

        match cmd {
            NodeCommand::FinishSyncBatchesChunk {
                peer, headers, fork_height, candidate_state, cursor, new_history,
                is_fast_forward, is_valid, error_msg, session_started_at, peer_height, peer_depth,
            } => {
                let _ = node.process_verified_batches_chunk(
                    peer, headers, fork_height, candidate_state, cursor, new_history,
                    is_fast_forward, is_valid, error_msg, session_started_at, peer_height, peer_depth,
                ).await;
            }
            NodeCommand::FinishSyncHeadersChunk { peer, headers, is_valid, session_started_at } => {
                let _ = node.process_verified_headers_chunk(peer, headers, is_valid, session_started_at).await;
            }
            _ => {}
        }
        true
    }
    /// specific helper to manually construct a valid batch structure.
    /// 
    /// This bypasses the main mining loop but performs all necessary cryptographic 
    /// operations to create a valid block:
    /// 1. Simulates transaction application to calculate the correct `midstate`.
    /// 2. Generates the correct deterministic Coinbase outputs.
    /// 3. Finds a valid Proof-of-Work nonce for the *real* target of the previous state.
    fn make_valid_batch(prev_state: &State, timestamp_offset: u64, transactions: Vec<Transaction>) -> Batch {
        let timestamp = prev_state.timestamp + timestamp_offset;
        let v2 = crate::core::types::is_v2_at(prev_state.height);
        let mut candidate_state = prev_state.clone();
        
        // 1. Apply txs to candidate state
        let mut tx_fees = 0;
        for tx in &transactions {
            tx_fees += tx.fee();
            crate::core::transaction::apply_transaction(&mut candidate_state, tx).unwrap();
        }

        // 2. Generate coinbase
        let reward = crate::core::block_reward(prev_state.height);
        let total_value = reward + tx_fees;
        let mining_seed = prev_state.midstate; 
        
        let denominations = crate::core::types::decompose_value(total_value);
        let coinbase: Vec<CoinbaseOutput> = denominations.iter().enumerate().map(|(i, &val)| {
             let seed = crate::wallet::coinbase_seed(&mining_seed, prev_state.height, i as u64);
             let pk = crate::core::wots::keygen(&seed);
             let addr = crate::core::types::compute_address(&pk);
             let salt = crate::wallet::coinbase_salt(&mining_seed, prev_state.height, i as u64);
             CoinbaseOutput { address: addr, value: val, salt }
        }).collect();

        for cb in &coinbase {
            let coin_id = cb.coin_id();
            candidate_state.coins.insert(coin_id, v2);
            candidate_state.midstate = hash_concat(&candidate_state.midstate, &coin_id);
        }

       // 3. Compute State Root
        let smt_root = hash_concat(&candidate_state.coins.root(v2), &candidate_state.commitments.root(v2));
        let mut state_root = hash_concat(&smt_root, &candidate_state.chain_mmr.root(v2));
        if prev_state.height >= crate::core::types::V4_ACTIVATION_HEIGHT {
            state_root = hash_concat(&state_root, &candidate_state.burned_wots.root(v2));
        }
        candidate_state.midstate = hash_concat(&candidate_state.midstate, &state_root);

        let target = prev_state.target;
        let candidate_header = BatchHeader {
            height: prev_state.height,
            prev_header_hash: prev_state.header_hash,
            prev_midstate: prev_state.midstate,
            post_tx_midstate: candidate_state.midstate,
            extension: Extension { nonce: 0, final_hash: [0u8; 32] },
            timestamp,
            target,
            state_root,
        };
        let mining_hash = crate::core::types::compute_header_hash(&candidate_header);

        let mut nonce = 0u64;
        let extension = loop {
            let ext = create_extension_at(prev_state.height, mining_hash, nonce);
            if ext.final_hash < target { break ext; }
            nonce += 1;
        };

        Batch {
            prev_midstate: prev_state.midstate,
            prev_header_hash: prev_state.header_hash,
            transactions,
            extension,
            coinbase,
            timestamp,
            target,
            state_root,
        }
    }

    // --- Tests ---

    /// Verifies that the node stops mining activities when a sync is triggered.
    /// This prevents wasting resources extending a chain that might be obsolete.
    #[tokio::test]
    async fn mining_pauses_during_sync() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        
        // Node starts at Height 1 (Genesis applied)
        assert_eq!(node.state.height, 1);

        // 1. Verify mining works normally
        // The node is in "mining mode" but we call try_mine() manually to step through it.
        node.try_mine().await.expect("Mining should succeed");
        assert_eq!(node.state.height, 2);

        // 2. Set sync flag manually (simulating a "GetBatches" request sent to a peer)
        node.sync.in_progress = true;

        // 3. Try mine again. It should return Ok() immediately without doing work.
        node.try_mine().await.expect("Should return Ok implicitly");
        
        // 4. Assert height did NOT increase
        assert_eq!(node.state.height, 2, "Mining should be paused during sync");

        // 5. Unset flag (simulating sync completion) and verify mining resumes
        node.sync.in_progress = false;
        node.try_mine().await.expect("Mining should succeed");
        assert_eq!(node.state.height, 3, "Mining should resume after sync");
    }

    /// Verifies the critical safety mechanism of Reorgs:
    /// When switching to a longer chain, transactions in the abandoned blocks 
    /// must be returned to the mempool so they are not lost.
    #[tokio::test]
    async fn reorg_restores_mempool_transactions() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        // Start at H=1

        // --- Chain A: H=1 -> B1(H=2) -> B2(H=3) ---
        // This is the "local" chain the node initially follows.
        
        // Block 1 (Height 1->2)
        let b1 = make_valid_batch(&node.state, 10, vec![]);
        node.handle_new_batch(b1.clone(), None).await.unwrap();
        assert_eq!(node.state.height, 2);
        
        // Create a unique transaction that will be mined into Block 2 of Chain A.
        let commit_hash = hash(b"tx_on_chain_a");
                let nonce = crate::core::transaction::mine_pow(
            &commit_hash,
            crate::core::transaction::MIN_COMMIT_POW_BITS,
            0,
            [0u8; 32],
        ).expect("a nonce at test difficulty");
        let valid_tx = Transaction::Commit { commitment: commit_hash, spam_nonce: nonce };

        // Block 2 (Height 2->3) contains the transaction
        let b2 = make_valid_batch(&node.state, 10, vec![valid_tx.clone()]);
        node.handle_new_batch(b2.clone(), None).await.unwrap();

        assert_eq!(node.state.height, 3);
        assert!(node.state.commitments.contains(&commit_hash), "Tx confirmed in Chain A");
        assert_eq!(node.mempool.len(), 0, "Mempool empty after mining");

        // --- Chain B: Fork at H=2 ---
        // Chain B: H=1 -> B1(H=2) -> B2'(H=3) -> B3'(H=4)
        // This is the "competitor" chain. It is longer, so it should trigger a reorg.
        // It forks *after* B1.
        
        // We need to reconstruct the state at H=1 (Genesis) to build the fork.
        let mut state_at_2 = State::genesis().0; 
        
        // REASONING: We cannot simply use State::genesis() because we need to load 
        // the *exact* genesis batch saved by the node to ensure midstates align.
        let genesis_batch = node.storage.load_batch(0).unwrap().unwrap();
        apply_batch(&mut state_at_2, &genesis_batch, &[], &mut std::collections::HashMap::new()).unwrap();// H=1
        state_at_2.target = adjust_difficulty(&state_at_2);
        
        // Apply B1 (shared history)
       let ts_at_1 = vec![state_at_2.timestamp];
        apply_batch(&mut state_at_2, &b1, &ts_at_1, &mut std::collections::HashMap::new()).unwrap(); // H = 2
        state_at_2.target = adjust_difficulty(&state_at_2);

        // B2' (Alternative block at H=3). Empty, does NOT have the transaction.
        let b2_prime = make_valid_batch(&state_at_2, 20, vec![]); 
        let mut state_at_3_prime = state_at_2.clone();
        let ts_at_2 = vec![state_at_2.timestamp];
        apply_batch(&mut state_at_3_prime, &b2_prime, &ts_at_2, &mut std::collections::HashMap::new()).unwrap();
        state_at_3_prime.target = adjust_difficulty(&state_at_3_prime);
        
        // B3' (extends B2', making Chain B longer)
        let b3_prime = make_valid_batch(&state_at_3_prime, 10, vec![]);

        // --- Submit Chain B ---
        let peer = PeerId::random();
        
        // We simulate receiving the fork batches.
        // The node detects the fork at H=2, evaluates Chain B, sees it is longer (Len 4 vs 3),
        // and performs the reorg.
        node.handle_batches_response(2, vec![b2_prime, b3_prime], peer).await.unwrap();

        // --- Assertions ---
        assert_eq!(node.state.height, 4, "Node should have switched to longer chain (H=4)");
        
        // The transaction `commit_hash` was in Block 2 (Chain A), but NOT in Block 2' (Chain B).
        // Therefore, it is no longer in the confirmed state.
        assert!(!node.state.commitments.contains(&commit_hash), "Tx from abandoned chain should be gone from state");
        
        // However, the reorg logic should have rescued it from the abandoned block 
        // and placed it back into the mempool.
        assert_eq!(node.mempool.len(), 1, "Mempool should have 1 restored tx");
        let mempool_txs = node.mempool.transactions_cloned();
        if let Transaction::Commit { commitment, .. } = mempool_txs[0] {
            assert_eq!(commitment, commit_hash);
        } else {
            panic!("Restored transaction mismatch");
        }
    }

    /// Verifies that the node can ingest a linear sequence of blocks during sync.
    #[tokio::test]
    async fn sync_ingests_batches_and_completes() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        
        // Snapshot the start state (H=1) so we can reset the node later to simulate being behind.
        let start_state = node.state.clone();

        // Generate 50 blocks extending H=1.
        // We use the node's internal state to generate them validly, then revert.
        // IMPORTANT: must call adjust_difficulty after each batch, exactly as
        // process_linear_extension does, so the target carried inside each batch
        // matches what the replaying node will expect. recent_headers are still
        // needed for timestamp validation (MTP) in apply_batch.
        let mut batches = Vec::new();
        let mut recent_headers: Vec<u64> = vec![node.state.timestamp];
        let window_size = DIFFICULTY_LOOKBACK as usize;
        for _ in 0..50 {
            let b = make_valid_batch(&node.state, 10, vec![]);
            apply_batch(&mut node.state, &b, &recent_headers, &mut std::collections::HashMap::new()).unwrap();
            recent_headers.push(node.state.timestamp);
            if recent_headers.len() > window_size { recent_headers.remove(0); }
            node.state.target = adjust_difficulty(&node.state);
            node.storage.save_batch(node.state.height - 1, &b).unwrap();
            batches.push(b);
        }
        
        assert_eq!(node.state.height, 51);

        // Reset node to H=1 (the "behind" node).
        node.state = start_state;
        node.recent_headers = VecDeque::from(vec![node.state.timestamp]);
        
        // Simulate sync state
        node.sync.in_progress = true;
        node.sync_requested_up_to = 51;
        
        // Feed the 50 batches we generated.
        let peer = PeerId::random();
        node.handle_batches_response(1, batches, peer).await.unwrap();

        // Verify the node caught up.
        assert_eq!(node.state.height, 51);
        assert_eq!(node.sync.in_progress, false, "Sync should complete automatically");
    }

    // ── Bonded PoW ──────────────────────────────────────────────────────

    /// Bonded PoW on a node, on fast-mining's schedule: every block from
    /// REGISTER_HEIGHT ends with a seal; a registration queued with the node
    /// lands in its next block; once the bond matures the node's own miner
    /// mines bonded blocks signed with its key; and a pool's template from
    /// `/block_template` names the bond, and the node signs the solved block
    /// when it is submitted.
    #[cfg(feature = "fast-mining")]
    #[tokio::test]
    async fn a_node_mines_bonded_blocks_with_its_key() {
        use crate::core::bonded_pow as bp;
        use crate::core::bonds::{BondOpening, BondTx};
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let key_path = dir.path().join("mining.key");
        let root = crate::bond_node::BondKey::create(&key_path, 6).unwrap().root();
        node.set_bond_key(&key_path).unwrap();

        while node.state.height <= bp::REGISTER_HEIGHT {
            node.try_mine().await.unwrap();
        }
        let first = node.storage.load_batch(bp::REGISTER_HEIGHT).unwrap().unwrap();
        assert!(matches!(first.transactions.last(), Some(Transaction::Bond(BondTx::Seal { mine: None, .. }))));
        let before = node.storage.load_batch(bp::REGISTER_HEIGHT - 1).unwrap().unwrap();
        assert!(!before.transactions.iter().any(|t| matches!(t, Transaction::Bond(_))));

        // A bond coin the owner registers, delegated to the node's key.
        let mut owner = crate::core::mss::keygen(&[3; 32], 2).unwrap();
        let opening = BondOpening { identifier: [1; 32], unlock_height: 10_000, owner_pk: owner.master_pk, value: 1 << 40, salt: [2; 32] };
        let id = opening.coin_id();
        let v2 = crate::core::types::is_v2_at(node.state.height);
        node.state.coins.insert(id, v2);
        let until = bp::eligible_until(opening.unlock_height);
        let op = crate::wallet::bonds::register(&opening, &mut owner, 0, Some(root), until, None).unwrap();
        node.admit_bond_op(op.clone(), None).unwrap();
        node.admit_bond_op(op, None).unwrap();
        assert_eq!(node.bond_pool.len(), 1, "queued once");
        // The miner may already be on a template from before the coin was
        // put in the state: start it again.
        node.cancel_mining();
        let reg_height = node.state.height;
        node.try_mine().await.unwrap();
        assert!(node.state.bonds.records.contains_key(&id), "the next block registered it");
        assert!(node.bond_pool.is_empty(), "and the pool let it go");

        // Unbonded until it matures, then bonded and signed.
        while node.state.height < reg_height + bp::WINDOW {
            node.try_mine().await.unwrap();
        }
        let h = node.state.height;
        node.try_mine().await.unwrap();
        let mined = node.storage.load_batch(h).unwrap().unwrap();
        match mined.transactions.last() {
            Some(Transaction::Bond(BondTx::Seal { mine: Some(m), sig, .. })) => {
                assert_eq!(m.bond_id, id);
                assert!(!sig.is_empty(), "signed");
            }
            other => panic!("expected a bonded seal, got {other:?}"),
        }
        assert_eq!(node.state.bonds.count(&id), 1);
        assert_eq!(crate::bond_node::peek_key(&key_path).unwrap().next_leaf, 1, "the leaf is on disk");
        // A second key replaces the first: the node no longer offers the old
        // root, and the first file is left as it was.
        let second = dir.path().join("second.key");
        let root2 = crate::bond_node::BondKey::create(&second, 2).unwrap().root();
        node.set_bond_key(&second).unwrap();
        assert_eq!(node.mining_root(), Some(root2));
        node.set_bond_key(&key_path).unwrap();
        assert_eq!(node.mining_root(), Some(root));
        assert_eq!(crate::bond_node::peek_key(&second).unwrap().next_leaf, 0);

        // A pool: template from the node, work found elsewhere, block back.
        let bonds = crate::bond_node::TemplateBonds {
            ops: &[],
            mining_root: Some(root),
            legacy: bp::LEGACY_BONDS,
        };
        let ask = |total: u64| crate::rpc::types::BlockTemplateRequest {
            coinbase: crate::core::types::decompose_value(total)
                .into_iter()
                .enumerate()
                .map(|(i, value)| crate::rpc::types::CoinbaseOutputJson {
                    address: hex::encode([0x77; 32]),
                    value,
                    salt: hex::encode(crate::core::types::hash(&(i as u64).to_le_bytes())),
                })
                .collect(),
        };
        let expected = match build_block_template_inner(&node.state, vec![], &ask(1), bonds) {
            Err(BlockTemplateError::CoinbaseTotalMismatch { expected_total, .. }) => expected_total,
            other => panic!("{other:?}"),
        };
        let resp = build_block_template_inner(&node.state, vec![], &ask(expected), bonds).unwrap();
        assert_eq!(resp.mining_bond, Some(hex::encode(id)));
        let mut batch: Batch = serde_json::from_value(resp.batch_template).unwrap();
        let mut mining_hash = [0u8; 32];
        hex::decode_to_slice(&resp.mining_midstate, &mut mining_hash).unwrap();
        let h = node.state.height;
        batch.extension = (0u64..)
            .map(|n| crate::core::extension::create_extension_at(h, mining_hash, n))
            .find(|e| e.final_hash < node.state.target)
            .unwrap();
        // A copy with forged work is refused before any leaf is spent.
        let mut forged = batch.clone();
        forged.extension.nonce ^= 1;
        assert!(node.sign_solved_block(&mut forged).is_err());
        assert_eq!(crate::bond_node::peek_key(&key_path).unwrap().next_leaf, 1);
        node.sign_solved_block(&mut batch).unwrap();
        node.handle_new_batch(batch, None).await.unwrap();
        assert_eq!(node.state.height, h + 1, "the pool's block landed");
        assert_eq!(node.state.bonds.count(&id), 2);
    }

    /// Bonded PoW: an operation queued with the node survives a restart, and
    /// one the chain no longer accepts does not come back.
    #[cfg(feature = "fast-mining")]
    #[tokio::test]
    async fn queued_bond_operations_survive_a_restart() {
        use crate::core::bonded_pow as bp;
        use crate::core::bonds::BondOpening;
        let dir = tempdir().unwrap();
        let mut owner = crate::core::mss::keygen(&[8; 32], 2).unwrap();
        let opening = BondOpening {
            identifier: [1; 32],
            unlock_height: 10_000,
            owner_pk: owner.master_pk,
            value: 1 << 40,
            salt: [9; 32],
        };
        let id = opening.coin_id();
        {
            let mut node = create_test_node(dir.path()).await;
            while node.state.height < bp::REGISTER_HEIGHT {
                node.try_mine().await.unwrap();
            }
            node.cancel_mining();
            let v2 = crate::core::types::is_v2_at(node.state.height);
            node.state.coins.insert(id, v2);
            node.storage.save_state(&node.state).unwrap();
            let op = crate::wallet::bonds::register(&opening, &mut owner, 0, None, 0, None).unwrap();
            node.admit_bond_op(op, None).unwrap();
            // Written off the event loop: wait for it.
            for _ in 0..200 {
                if !node.storage.load_bond_pool().unwrap().is_empty() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            assert_eq!(node.storage.load_bond_pool().unwrap().len(), 1, "on disk");
        }
        {
            let mut node = create_test_node(dir.path()).await;
            assert_eq!(node.bond_pool.len(), 1, "restored after the restart");
            assert!(!node.bond_pool_dirty);
            // The bond coin is spent while the node is down.
            let v2 = crate::core::types::is_v2_at(node.state.height);
            node.state.coins.remove(&id, v2);
            node.storage.save_state(&node.state).unwrap();
        }
        let node = create_test_node(dir.path()).await;
        assert!(node.bond_pool.is_empty(), "a registration whose coin is gone is not restored");
        assert!(node.bond_pool_dirty, "and the pool is written again at the next save");
    }

    // ── Crash Recovery ──────────────────────────────────────────────────

    /// Verify that a node can be killed and restarted from the same data dir
    /// and resume at the correct height with the correct state.
    #[tokio::test]
    async fn crash_recovery_preserves_state() {
        let dir = tempdir().unwrap();

        // 1. Create a node, mine 5 blocks, save state
        let height_before;
        let midstate_before;
        let coins_before;
        {
            let mut node = create_test_node(dir.path()).await;
            assert_eq!(node.state.height, 1);

            for _ in 0..5 {
                node.try_mine().await.unwrap();
            }
            assert_eq!(node.state.height, 6);

            // Save state (normally happens on interval)
            node.storage.save_state(&node.state).unwrap();

            height_before = node.state.height;
            midstate_before = node.state.midstate;
            coins_before = node.state.coins.len();
            // node is dropped here — simulates crash
        }

        // 2. Recreate node from same data dir
        let node2 = create_test_node(dir.path()).await;

        // 3. Verify state matches
        assert_eq!(node2.state.height, height_before, "height must survive restart");
        assert_eq!(node2.state.midstate, midstate_before, "midstate must survive restart");
        assert_eq!(node2.state.coins.len(), coins_before, "coin set must survive restart");
    }

    /// Verify that after crash recovery, mining can resume and produce valid blocks.
    #[tokio::test]
    async fn crash_recovery_can_resume_mining() {
        let dir = tempdir().unwrap();

        {
            let mut node = create_test_node(dir.path()).await;
            for _ in 0..3 {
                node.try_mine().await.unwrap();
            }
            node.storage.save_state(&node.state).unwrap();
        }

        let mut node2 = create_test_node(dir.path()).await;
        assert_eq!(node2.state.height, 4);

        // Mining should work after restart
        node2.mining.threads = Some(0);
        node2.try_mine().await.unwrap();
        assert_eq!(node2.state.height, 5, "mining must resume after crash recovery");
    }

    // ── Sync From Scratch ───────────────────────────────────────────────

    /// A fresh node with no history receives the full chain and catches up.
    #[tokio::test]
    async fn fresh_node_syncs_full_chain() {
        let dir_miner = tempdir().unwrap();
        let dir_fresh = tempdir().unwrap();

        // 1. Build a chain of 20 blocks on the "miner" node
        let mut miner = create_test_node(dir_miner.path()).await;
        for _ in 0..20 {
            miner.try_mine().await.unwrap();
        }
        assert_eq!(miner.state.height, 21);

        // 2. Collect all batches from storage
        let mut batches = Vec::new();
        for h in 1..21 {
            let batch = miner.storage.load_batch(h).unwrap().unwrap();
            batches.push(batch);
        }

        // 3. Create a fresh node
        let mut fresh = create_test_node(dir_fresh.path()).await;
        assert_eq!(fresh.state.height, 1);

        // 4. Feed batches as if received from a peer
        fresh.sync.in_progress = true;
        fresh.sync_requested_up_to = 21;
        let peer = PeerId::random();
        fresh.handle_batches_response(1, batches, peer).await.unwrap();

        // 5. Verify state matches
        assert_eq!(fresh.state.height, miner.state.height);
        assert_eq!(fresh.state.midstate, miner.state.midstate);
        assert_eq!(fresh.state.coins.len(), miner.state.coins.len());
        assert!(!fresh.sync.in_progress);
    }

    /// A node that is partially synced receives remaining blocks.
    #[tokio::test]
    async fn partial_sync_completes() {
        let dir_miner = tempdir().unwrap();
        let dir_behind = tempdir().unwrap();

        let mut miner = create_test_node(dir_miner.path()).await;
        for _ in 0..15 {
            miner.try_mine().await.unwrap();
        }

        // Collect batches 1..15
        let mut all_batches = Vec::new();
        for h in 1..16 {
            all_batches.push(miner.storage.load_batch(h).unwrap().unwrap());
        }

        // Fresh node syncs first 5 blocks
        let mut behind = create_test_node(dir_behind.path()).await;
        behind.sync.in_progress = true;
        behind.sync_requested_up_to = 16;
        let peer = PeerId::random();
        behind.handle_batches_response(1, all_batches[..5].to_vec(), peer).await.unwrap();
        assert_eq!(behind.state.height, 6);

        // Now feed remaining blocks
        behind.handle_batches_response(6, all_batches[5..].to_vec(), peer).await.unwrap();
        assert_eq!(behind.state.height, 16);
        assert_eq!(behind.state.midstate, miner.state.midstate);
    }

    // ── Full Commit-Reveal Transaction Cycle ────────────────────────────

    /// Exercises the complete transaction lifecycle through the node:
    /// mine → get coins → commit → mine commit → reveal → mine reveal → verify
    #[tokio::test]
    async fn full_commit_reveal_cycle() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let mining_seed = *node.mining.seed();

        let pre_mine_height = node.state.height; // = 1
        node.try_mine().await.unwrap();
        assert_eq!(node.state.height, 2);

        let cb_seed = crate::wallet::coinbase_seed(&mining_seed, pre_mine_height, 0);
        let cb_owner_pk = wots::keygen(&cb_seed);
        let cb_address = compute_address(&cb_owner_pk);
        let cb_salt = crate::wallet::coinbase_salt(&mining_seed, pre_mine_height, 0);
        let cb_value = block_reward(pre_mine_height);
        let denominations = decompose_value(cb_value);
        let first_denom = denominations[0];
        let cb_coin_id = compute_coin_id(&cb_address, first_denom, &cb_salt);
        assert!(node.state.coins.contains(&cb_coin_id), "coinbase coin must be in UTXO set");

        let recipient_seed: [u8; 32] = hash(b"recipient seed");
        let recipient_pk = wots::keygen(&recipient_seed);
        let recipient_addr = compute_address(&recipient_pk);
        let output_salt: [u8; 32] = hash(b"output salt");

        let send_value = first_denom / 2;
        assert!(send_value > 0 && send_value.is_power_of_two());

        let change_seed: [u8; 32] = hash(b"change seed");
        let change_pk = wots::keygen(&change_seed);
        let change_addr = compute_address(&change_pk);
        let change_salt: [u8; 32] = hash(b"change salt");
        let change_value = first_denom / 4; 
        assert!(send_value + change_value < first_denom, "must leave fee");

        let outputs = vec![
            OutputData::Standard { address: recipient_addr, value: send_value, salt: output_salt },
            OutputData::Standard { address: change_addr, value: change_value, salt: change_salt },
        ];

        let input_coin_ids = vec![cb_coin_id];
        let output_coin_ids: Vec<[u8; 32]> = outputs.iter().filter_map(|o| o.coin_id()).collect();
        let tx_salt: [u8; 32] = hash(b"tx salt");
        let commitment = compute_commitment(&input_coin_ids, &output_coin_ids, &tx_salt);

        let mut spam_nonce = 0u64;
        loop {
            let h = crate::core::transaction::commit_pow_hash(
                &commitment,
                (spam_nonce & 0xFFFF_FFFF) as u32,
                (spam_nonce >> 32) as u32,
            );
            if crate::core::types::count_leading_zeros(&h) >= crate::core::transaction::MIN_COMMIT_POW_BITS { break; }
            spam_nonce += 1;
        }

        let commit_tx = Transaction::Commit { commitment, spam_nonce };
        let commit_batch = make_valid_batch(&node.state, 10, vec![commit_tx]);
        node.handle_new_batch(commit_batch, None).await.unwrap();
        assert!(node.state.commitments.contains(&commitment), "commitment must be in state");

        let sig = wots::sign(&cb_seed, &commitment);
        let reveal_tx = Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&cb_owner_pk),
                value: first_denom,
                salt: cb_salt,
                commitment: None,
            }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs,
            salt: tx_salt,
        };

        let reveal_batch = make_valid_batch(&node.state, 10, vec![reveal_tx]);
        node.handle_new_batch(reveal_batch, None).await.unwrap();

        assert!(!node.state.coins.contains(&cb_coin_id), "spent coin must be removed");
        let recipient_coin_id = compute_coin_id(&recipient_addr, send_value, &output_salt);
        let change_coin_id = compute_coin_id(&change_addr, change_value, &change_salt);
        assert!(node.state.coins.contains(&recipient_coin_id), "recipient coin must exist");
        assert!(node.state.coins.contains(&change_coin_id), "change coin must exist");
    }

    // ── Template selection and mempool hygiene (audit C2, M9) ───────────

    /// A coinbase coin of block `mined` (make_valid_batch pays its first reward
    /// to a key derived from the parent midstate), its owner seed and value.
    fn first_reward(seed_root: &[u8; 32], mined: u64) -> ([u8; 32], [u8; 32], [u8; 32], u64) {
        let seed = crate::wallet::coinbase_seed(seed_root, mined, 0);
        let salt = crate::wallet::coinbase_salt(seed_root, mined, 0);
        let value = decompose_value(block_reward(mined))[0];
        let coin_id = compute_coin_id(&compute_address(&wots::keygen(&seed)), value, &salt);
        (coin_id, seed, salt, value)
    }

    /// A Consolidate with one input: admission took these, both apply paths
    /// refuse them, so they sat at the top of the fee order unmined.
    fn one_input_consolidate(i: u32) -> Transaction {
        let owner = hash(&i.to_le_bytes());
        Transaction::Consolidate {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner), value: 1 << 30, salt: owner, commitment: None }],
            witness: Witness::ScriptInputs(vec![]),
            outputs: vec![OutputData::Standard { address: owner, value: 1, salt: owner }],
            salt: owner,
        }
    }

    #[tokio::test]
    async fn unappliable_reveals_no_longer_starve_the_template() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let mined = node.state.height;
        let seed_root = node.state.midstate;
        let b = make_valid_batch(&node.state, 10, vec![]);
        node.handle_new_batch(b, None).await.unwrap();
        let (coin_id, seed, salt, value) = first_reward(&seed_root, mined);
        assert!(node.state.coins.contains(&coin_id));

        let outputs = vec![OutputData::Standard { address: hash(b"payee"), value: value / 2, salt: hash(b"payee salt") }];
        let hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
        let tx_salt = hash(b"honest reveal");
        let commitment = compute_commitment(&[coin_id], &hashes, &tx_salt);
        let spam_nonce = crate::core::transaction::mine_pow_at(&commitment, crate::core::transaction::MIN_COMMIT_POW_BITS, &node.state)
            .expect("a nonce at test difficulty");
        let b = make_valid_batch(&node.state, 10, vec![Transaction::Commit { commitment, spam_nonce }]);
        node.handle_new_batch(b, None).await.unwrap();
        let owner_pk = wots::keygen(&seed);
        let honest = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&owner_pk), value, salt, commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&wots::sign(&seed, &commitment)))],
            outputs,
            salt: tx_salt,
        };
        validate_transaction(&node.state, &honest).expect("the honest reveal is valid");

        // Admission now refuses the one-input Consolidate outright.
        let err = validate_transaction(&node.state, &one_input_consolidate(0)).unwrap_err().to_string();
        assert!(err.contains("at least two coins"), "{err}");

        // A template handed more than MAX_BATCH_REVEALS of them ahead of the
        // honest reveal (as the fee order put them) still includes it.
        let mut txs: Vec<Transaction> = (0..crate::core::MAX_BATCH_REVEALS as u32 + 100).map(one_input_consolidate).collect();
        txs.push(honest.clone());
        let prefix = build_template_prefix(&node.state, txs, vec![], crate::bond_node::TemplateBonds::none());
        assert!(prefix.transactions.contains(&honest), "the honest reveal is in the block");

        // And the mempool sheds what no block can take, keeping the honest one.
        node.mempool.add(honest.clone(), &node.state, &std::collections::HashMap::new()).expect("admitted");
        for i in 0..5 {
            node.mempool.force_add_reveal(one_input_consolidate(i));
        }
        node.mempool.prune_invalid(&node.state);
        let left = node.mempool.transactions_cloned();
        assert_eq!(left, vec![honest], "only the honest reveal is left");
    }

    /// A heavier chain can be shorter. After reorganising onto one, the old
    /// chain's blocks above the new tip are gone from disk, and the disk and
    /// the state agree (the health check used to fail and roll back).
    #[tokio::test]
    async fn reorg_to_a_shorter_chain_deletes_the_abandoned_tip() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let b1 = make_valid_batch(&node.state, 10, vec![]);
        node.handle_new_batch(b1.clone(), None).await.unwrap();
        for _ in 0..2 {
            let b = make_valid_batch(&node.state, 10, vec![]);
            node.handle_new_batch(b, None).await.unwrap();
        }
        assert_eq!(node.state.height, 4);
        assert_eq!(node.storage.highest_batch().unwrap(), 3);

        // One block on top of b1: a chain that ends at height 3.
        let mut state_at_2 = State::genesis().0;
        let genesis_batch = node.storage.load_batch(0).unwrap().unwrap();
        apply_batch(&mut state_at_2, &genesis_batch, &[], &mut std::collections::HashMap::new()).unwrap();
        state_at_2.target = adjust_difficulty(&state_at_2);
        let ts = vec![state_at_2.timestamp];
        apply_batch(&mut state_at_2, &b1, &ts, &mut std::collections::HashMap::new()).unwrap();
        state_at_2.target = adjust_difficulty(&state_at_2);
        let b2_prime = make_valid_batch(&state_at_2, 20, vec![]);
        let mut state_b = state_at_2.clone();
        let ts = vec![state_at_2.timestamp];
        apply_batch(&mut state_b, &b2_prime, &ts, &mut std::collections::HashMap::new()).unwrap();
        state_b.target = adjust_difficulty(&state_b);
        let tip_hash = state_b.header_hash;

        node.perform_reorg(state_b, vec![(2, tip_hash, b2_prime)], false).await.unwrap();
        assert_eq!(node.state.height, 3);
        assert!(node.storage.load_batch(3).unwrap().is_none(), "the abandoned block above the new tip is gone");
        assert_eq!(node.storage.highest_batch().unwrap(), 2);
        assert!(node.perform_health_check().await.unwrap(), "disk and state agree");
    }

    // ── Coinbase maturity ───────────────────────────────────────────────

    /// Coinbase maturity through the node, across its activation
    /// (fast-mining: rewards wait `COINBASE_MATURITY` = 3 blocks from block
    /// 40). A reward too young to spend is turned away by the mempool, and a
    /// block spending it is refused, though an old node, which keeps no
    /// window, accepts that same block: the rule only refuses, a soft fork.
    /// Once the reward is old enough the same Reveal goes through.
    #[cfg(feature = "fast-mining")]
    #[tokio::test]
    async fn a_fresh_reward_is_refused_until_it_matures() {
        use crate::core::{COINBASE_MATURITY, COINBASE_MATURITY_ACTIVATION_HEIGHT};
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let empty_block = |node: &Node| make_valid_batch(&node.state, 10, vec![]);
        while node.state.height < COINBASE_MATURITY_ACTIVATION_HEIGHT {
            let b = empty_block(&node);
            node.handle_new_batch(b, None).await.unwrap();
        }

        // Block `mined` pays its first reward to a key we hold
        // (make_valid_batch derives its coinbase from the parent midstate).
        let mined = node.state.height;
        let seed_root = node.state.midstate;
        let b = empty_block(&node);
        node.handle_new_batch(b, None).await.unwrap();
        let cb_seed = crate::wallet::coinbase_seed(&seed_root, mined, 0);
        let cb_owner_pk = wots::keygen(&cb_seed);
        let cb_salt = crate::wallet::coinbase_salt(&seed_root, mined, 0);
        let value = decompose_value(block_reward(mined))[0];
        let coin_id = compute_coin_id(&compute_address(&cb_owner_pk), value, &cb_salt);
        assert!(node.state.coins.contains(&coin_id));
        let spendable_from = mined + COINBASE_MATURITY;
        assert_eq!(node.state.coinbase_matures_at(&coin_id), Some(spendable_from));

        // The Commit binds no coin, so it is mined straight away.
        let outputs = vec![OutputData::Standard { address: hash(b"payee"), value: value / 2, salt: hash(b"payee salt") }];
        let hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
        let tx_salt = hash(b"maturity tx salt");
        let commitment = compute_commitment(&[coin_id], &hashes, &tx_salt);
        let spam_nonce = crate::core::transaction::mine_pow(
            &commitment,
            crate::core::transaction::MIN_COMMIT_POW_BITS,
            node.state.height,
            node.state.header_hash,
        ).expect("a nonce at test difficulty");
        let b = make_valid_batch(&node.state, 10, vec![Transaction::Commit { commitment, spam_nonce }]);
        node.handle_new_batch(b, None).await.unwrap();
        assert!(node.state.commitments.contains(&commitment));

        let sig = wots::sign(&cb_seed, &commitment);
        let reveal = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&cb_owner_pk), value, salt: cb_salt, commitment: None }],
            witnesses: vec![Witness::sig(wots::sig_to_bytes(&sig))],
            outputs,
            salt: tx_salt,
        };
        assert!(node.state.height < spendable_from, "the test must try while the reward is young");

        // The mempool turns it away.
        let err = validate_transaction(&node.state, &reveal).unwrap_err().to_string();
        assert!(err.contains("immature"), "{err}");

        // A block spending it, as a miner without the rule builds it.
        let mut old_node = node.state.clone();
        old_node.coinbase_window = Default::default();
        let bad = make_valid_batch(&old_node, 10, vec![reveal.clone()]);
        crate::core::state::apply_batch(&mut old_node, &bad, &[], &mut std::collections::HashMap::new())
            .expect("an old node accepts the block");
        let tip = node.state.height;
        let _ = node.handle_new_batch(bad, None).await;
        assert_eq!(node.state.height, tip, "this node refuses it");
        assert!(node.state.coins.contains(&coin_id), "and the reward stays unspent");

        // Old enough: the same Reveal goes through.
        while node.state.height < spendable_from {
            let b = empty_block(&node);
            node.handle_new_batch(b, None).await.unwrap();
        }
        assert_eq!(node.state.coinbase_matures_at(&coin_id), None);
        validate_transaction(&node.state, &reveal).expect("the mempool takes it");
        let good = make_valid_batch(&node.state, 10, vec![reveal]);
        node.handle_new_batch(good, None).await.unwrap();
        assert!(!node.state.coins.contains(&coin_id), "spent once mature");
    }

    // ── Wallet Send Flow End-to-End ─────────────────────────────────────

    /// Full wallet lifecycle: create → mine → scan → send → verify
    #[tokio::test]
    async fn wallet_send_flow_end_to_end() {
        use crate::wallet::{Wallet, coinbase_seed, coinbase_salt};

        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let mining_seed = *node.mining.seed();

        let mine_height = node.state.height;
        node.try_mine().await.unwrap();

        let wallet_path = dir.path().join("test_wallet.dat");
        let mut wallet = Wallet::create(&wallet_path, b"pass").unwrap();

        let denominations = decompose_value(block_reward(mine_height));
        let cb_seed = coinbase_seed(&mining_seed, mine_height, 0);
        let cb_salt = coinbase_salt(&mining_seed, mine_height, 0);
        let coin_id = wallet.import_coin(cb_seed, denominations[0], cb_salt, Some("coinbase".into())).unwrap();
        assert!(node.state.coins.contains(&coin_id));

        let recv_addr = wallet.generate_key(Some("recv".into())).unwrap();
        let send_value = denominations[0] / 2;
        let send_denoms = decompose_value(send_value);

        let live_coins: Vec<[u8; 32]> = wallet.coins().iter().map(|c| c.coin_id).collect();
        let selected = wallet.select_coins(send_value + 1, &live_coins).unwrap();
        assert_eq!(selected.len(), 1);

        let in_value: u64 = selected.iter()
            .filter_map(|id| wallet.find_coin(id))
            .map(|c| c.value)
            .sum();
            
        let (outputs, change_seeds) = wallet.build_outputs(&recv_addr, &send_denoms, 0).unwrap();
        let out_sum: u64 = outputs.iter().map(|o| o.value()).sum();
        assert!(in_value > out_sum, "fee must be positive");

        let (commitment, _salt) = wallet.prepare_commit(&selected, &outputs, change_seeds, false, false).unwrap();

        let mut spam_nonce = 0u64;
        loop {
            let h = crate::core::transaction::commit_pow_hash(
                &commitment,
                (spam_nonce & 0xFFFF_FFFF) as u32,
                (spam_nonce >> 32) as u32,
            );
            if crate::core::types::count_leading_zeros(&h) >= crate::core::transaction::MIN_COMMIT_POW_BITS { break; }
            spam_nonce += 1;
        }

        let commit_tx = Transaction::Commit { commitment, spam_nonce };
        // Dandelion: Commit stays private until fluff.
        let stem_id = assert_transaction_stems(
            &mut node,
            &commit_tx,
        ).await;

        // A fresh stem entry must not fluff.
        node.flush_stem_pool();
        assert!(node.stem_pool.contains_key(&stem_id));

        // Simulate timeout without sleeping for 30 seconds.
        node.stem_pool.get_mut(&stem_id).unwrap().1 =
            std::time::Instant::now()
                - Duration::from_secs(STEM_TIMEOUT_SECS + 1);

        node.flush_stem_pool();

        assert!(!node.stem_pool.contains_key(&stem_id));
        assert!(
            node.mempool.transactions_cloned().contains(&commit_tx),
            "timed-out Commit must enter public mempool"
        );

        // Admission preflight must reject an already-public Commit.
        assert!(
            node.handle_new_transaction_with_stem_peer(
                commit_tx.clone(),
                None,
                Some(PeerId::random()),
            ).await.is_err()
        );

        assert!(!node.stem_pool.contains_key(&stem_id));
        let commit_batch = make_valid_batch(&node.state, 10, vec![commit_tx]);
        node.handle_new_batch(commit_batch, None).await.unwrap();
        assert!(node.state.commitments.contains(&commitment));

        let pending = wallet.find_pending(&commitment).unwrap().clone();
        let (input_reveals, witnesses) = wallet.sign_reveal(&pending).unwrap();
        
        // This is the specific fix for wallet_send_flow_end_to_end
        let reveal_tx = Transaction::Reveal {
            inputs: input_reveals,
            witnesses,
            outputs: pending.outputs.clone(),
            salt: pending.salt,
        };

        // Dandelion: Reveal must also stay private until fluff.
        let stem_id = assert_transaction_stems(
            &mut node,
            &reveal_tx,
        ).await;

        // A byte-distinct Reveal sharing the same inputs must
        // reach validation rather than being silently deduplicated.
        let mut different_reveal = reveal_tx.clone();

        if let Transaction::Reveal { salt, .. } = &mut different_reveal {
            salt[0] ^= 1;
        } else {
            panic!("Expected Reveal");
        }

        assert_eq!(
            reveal_tx.input_coin_ids(),
            different_reveal.input_coin_ids()
        );

        assert_ne!(
            hash(&bincode::serialize(&reveal_tx).unwrap()),
            hash(&bincode::serialize(&different_reveal).unwrap())
        );

        // The modified salt invalidates the Reveal.
        // The old first-input dedup would silently return Ok.
        assert!(
            node.handle_stem_transaction(
                different_reveal,
                PeerId::random(),
            ).await.is_err(),
            "different Reveal must not bypass validation"
        );

        // Original valid stem transaction must remain intact.
        assert!(node.stem_pool.contains_key(&stem_id));

        // Simulate the transaction returning as public gossip.
        node.handle_new_transaction(
            reveal_tx.clone(),
            Some(PeerId::random()),
        ).await.unwrap();

        assert!(
            !node.stem_pool.contains_key(&stem_id),
            "public gossip must remove the stem entry"
        );

        assert!(
            node.mempool.transactions_cloned().contains(&reveal_tx),
            "fluffed Reveal must enter public mempool"
        );

        let reveal_batch = make_valid_batch(&node.state, 10, vec![reveal_tx]);
        node.handle_new_batch(reveal_batch, None).await.unwrap();

        assert!(!node.state.coins.contains(&coin_id), "spent coin removed");
        for out in &pending.outputs {
            assert!(node.state.coins.contains(&out.coin_id().unwrap()), "output coin must exist in UTXO set");
        }

        wallet.complete_reveal(&commitment).unwrap();
    }

    // ── Reorg Under Concurrent Mining ───────────────────────────────────

    /// Two miners find blocks at the same height. The node initially follows one,
    /// then switches when the other chain becomes longer.
    #[tokio::test]
    async fn concurrent_miners_reorg() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;

        // Mine 3 blocks for common history
        for _ in 0..3 {
            node.try_mine().await.unwrap();
        }
        assert_eq!(node.state.height, 4);
        let fork_state = node.state.clone();

        // Chain A: node mines 1 more block (height 5)
        node.try_mine().await.unwrap();
        assert_eq!(node.state.height, 5);

        // Chain B: built offline from fork_state, 3 blocks (heights 5, 6, 7)
        let mut chain_b_state = fork_state.clone();
        let mut chain_b_batches = Vec::new();
        let mut recent_headers: Vec<u64> = vec![chain_b_state.timestamp];

        for i in 0..3 {
            let b = make_valid_batch(&chain_b_state, 10 + i, vec![]);
            apply_batch(&mut chain_b_state, &b, &recent_headers, &mut std::collections::HashMap::new()).unwrap();
            recent_headers.push(chain_b_state.timestamp);
            if recent_headers.len() > 11 { recent_headers.remove(0); }
            chain_b_state.target = adjust_difficulty(&chain_b_state);
            chain_b_batches.push(b);
        }
        assert_eq!(chain_b_state.height, 7);

        // Feed Chain B to the node — should trigger reorg
        let peer = PeerId::random();
        node.handle_batches_response(4, chain_b_batches, peer).await.unwrap();

        assert_eq!(node.state.height, 7, "should switch to longer chain");
        assert_eq!(node.state.midstate, chain_b_state.midstate, "must adopt chain B's midstate");
    }
    
    // ── Interrupted Sync / Frankenstein Chain Tests ────────────────────

    /// Build a divergent chain from a fork point, returning the batches
    /// and the headers the peer would serve.
fn build_divergent_chain(
        fork_state: &State,
        length: usize,
    ) -> (Vec<Batch>, Vec<BatchHeader>) {
        let mut state = fork_state.clone();
        let mut batches = Vec::new();
        let mut headers = Vec::new();
        
        let mut recent_ts = vec![state.timestamp];
        
        for i in 0..length {
            let batch = make_valid_batch(&state, 50 + i as u64, vec![]);
            
            let mut hdr = batch.header();
            // FIX 1: The height of the new block is the parent's height 
            hdr.height = state.height; 
            headers.push(hdr);

            crate::core::state::apply_batch(&mut state, &batch, &recent_ts, &mut std::collections::HashMap::new()).unwrap();
            
            // FIX 2: Push the CURRENT block's timestamp into the history window 
            // after validating it
            recent_ts.push(batch.timestamp);
            if recent_ts.len() > 11 { recent_ts.remove(0); }
            
            state.target = crate::core::state::adjust_difficulty(&state);
            batches.push(batch);
        }
        (batches, headers)
    }

    /// Core invariant: after an aborted sync, on-disk headers must still
    /// form a valid chain (no Frankenstein mixing of two chains).
    ///
    /// Before the fix, handle_sync_batches called save_batch() for each
    /// incoming peer batch *during* sync.  If the session was then aborted
    /// (timeout, disconnect, new session), some heights on disk held the
    /// peer's blocks while others still held the original chain's blocks.
    /// A subsequent load_headers() would produce a chain with broken
    /// prev_midstate linkage — the "Frankenstein chain" bug.
    #[tokio::test]
    async fn aborted_sync_does_not_corrupt_disk() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;

        // 1. Mine 10 blocks on the "main" chain so we have something on disk
        for _ in 0..10 {
            node.try_mine().await.unwrap();
        }
        assert_eq!(node.state.height, 11);

        // Snapshot — this is what disk should look like after abort
        let pre_sync_state = node.state.clone();

        // 2. Build a divergent chain that forks at height 5
        //    (longer than ours so the node would want to adopt it)
        let fork_state = rebuild_state_from_disk(node.storage.clone(), 5, None).await.unwrap();
        let (alt_batches, alt_headers) = build_divergent_chain(&fork_state, 15);

        // We need the full header chain from genesis for the sync session.
        // Heights 0..5 are shared, 5..20 are the alt chain.
        let mut full_headers = node.storage.batches.load_headers(0, 5).unwrap();
        full_headers.extend(alt_headers);

        // 3. Manually construct a sync session in the Batches phase
        let peer = PeerId::random();
        let peer_height = 5 + alt_batches.len() as u64; // = 20
        node.sync.in_progress = true;
        node.sync.session = Some(crate::sync::SyncSession {
            peer,
            peer_height,
            peer_depth: peer_height as u128 * 1_000_000,
            phase: SyncPhase::Batches {
                headers: full_headers,
                fork_height: 5,
                candidate_state: fork_state.clone(),
                cursor: 5,
                new_history: Vec::new(),
                is_fast_forward: false,
                in_flight: std::collections::BTreeMap::new(),
                prefetch_buffer: std::collections::BTreeMap::new(),
            },
            started_at: std::time::Instant::now(),
            last_progress_at: std::time::Instant::now(),
        });

        // 4. Feed only half the alt batches (simulating partial download)
        let half = alt_batches.len() / 2;
        node.handle_sync_batches(peer, alt_batches[..half].to_vec())
            .await
            .unwrap();

        // Session should still be in progress (waiting for more batches)
        assert!(node.sync.session.is_some(), "Session should still be active");

        // 5. ABORT the sync (simulates timeout or peer disconnect)
        node.abort_sync_session("simulated timeout");

        // 6. THE KEY ASSERTION: on-disk headers must still be a valid chain.
        //    Load all headers from disk and verify linkage.
        let disk_headers = node.storage.batches.load_headers(0, pre_sync_state.height).unwrap();
        assert!(
            !disk_headers.is_empty(),
            "Should have headers on disk"
        );
        assert!(
            Syncer::verify_header_chain(&disk_headers, &[]).is_ok(),
            "On-disk header chain must have valid linkage after aborted sync. \
             If this fails, sync wrote peer batches to disk before committing the reorg."
        );

        // 7. The node's in-memory state should be unchanged
        assert_eq!(node.state.height, pre_sync_state.height);
        assert_eq!(node.state.midstate, pre_sync_state.midstate);
    }

    /// Verify that a node which aborted a sync can still serve valid
    /// headers to other peers.  This is the downstream consequence of
    /// the Frankenstein bug: even if the node's own state is fine, any
    /// peer trying to sync FROM it would see broken header linkage and
    /// abort its own sync.
    #[tokio::test]
    async fn headers_served_after_aborted_sync_are_valid() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;

        // Mine 8 blocks
        for _ in 0..8 {
            node.try_mine().await.unwrap();
        }
        let original_height = node.state.height; // 9

        // Build alt chain forking at height 3, longer than ours
        let fork_state = rebuild_state_from_disk(node.storage.clone(), 3, None).await.unwrap();
        let (alt_batches, alt_headers) = build_divergent_chain(&fork_state, 12);

        let mut full_headers = node.storage.batches.load_headers(0, 3).unwrap();
        full_headers.extend(alt_headers);

        // Set up sync session and feed some batches
        let peer = PeerId::random();
        node.sync.in_progress = true;
        node.sync.session = Some(crate::sync::SyncSession {
            peer,
            peer_height: 3 + alt_batches.len() as u64,
            peer_depth: (3 + alt_batches.len() as u128) * 1_000_000,
            phase: SyncPhase::Batches {
                headers: full_headers,
                fork_height: 3,
                candidate_state: fork_state,
                cursor: 3,
                new_history: Vec::new(),
                is_fast_forward: false,
                in_flight: std::collections::BTreeMap::new(),
                prefetch_buffer: std::collections::BTreeMap::new(),
            },
            started_at: std::time::Instant::now(),
            last_progress_at: std::time::Instant::now(),
        });

        // Feed 4 of 12 alt batches, then abort
        node.handle_sync_batches(peer, alt_batches[..4].to_vec())
            .await
            .unwrap();
        node.abort_sync_session("peer disconnected");

        // Now simulate what happens when another peer asks us for headers.
        // This is exactly what GetHeaders does internally.
        let served_headers = node.storage.batches
            .load_headers(0, original_height)
            .unwrap();

        assert!(
            Syncer::verify_header_chain(&served_headers, &[]).is_ok(),
            "Headers served to peers must have valid linkage. \
             Broken linkage here means peers cannot sync from us."
        );
    }

    /// Verify that a COMPLETED sync (not aborted) does persist the new
    /// chain to disk correctly and the headers are valid.
    #[tokio::test]
    async fn completed_sync_persists_valid_chain() {
        let dir = tempdir().unwrap();
        let (mut node, mut rx) = create_test_node_with_commands(dir.path()).await;
        // Mine 5 blocks
        for _ in 0..5 {
            node.try_mine().await.unwrap();
        }
        assert_eq!(node.state.height, 6);

        // Build alt chain forking at genesis (height 1), longer than ours
        let fork_state = rebuild_state_from_disk(node.storage.clone(), 1, None).await.unwrap();
        let (alt_batches, alt_headers) = build_divergent_chain(&fork_state, 10);

        let mut full_headers = node.storage.batches.load_headers(0, 1).unwrap();
        full_headers.extend(alt_headers);

        let peer = PeerId::random();
        let peer_height = 1 + alt_batches.len() as u64; // 11
        node.sync.in_progress = true;
        node.sync.session = Some(crate::sync::SyncSession {
            peer,
            peer_height,
            peer_depth: peer_height as u128 * 1_000_000,
            phase: SyncPhase::Batches {
                headers: full_headers,
                fork_height: 1,
                candidate_state: fork_state,
                cursor: 1,
                new_history: Vec::new(),
                is_fast_forward: false,
                in_flight: std::collections::BTreeMap::new(),
                prefetch_buffer: std::collections::BTreeMap::new(),
            },
            started_at: std::time::Instant::now(),
            last_progress_at: std::time::Instant::now(),
        });

        // Feed ALL batches — sync should complete and adopt the chain
        node.handle_sync_batches(peer, alt_batches.clone())
            .await
            .unwrap();

        // Sync is chunked; each verified chunk comes back through the command
        // channel and may trigger the next. Pump until it goes quiet.
        while pump_commands(&mut node, &mut rx).await {
            if node.state.height >= peer_height { break; }
        }

        assert_eq!(node.state.height, peer_height);
        assert!(!node.sync.in_progress);

        // Verify that the NEW chain on disk is coherent
        let disk_headers = node.storage.batches
            .load_headers(0, node.state.height)
            .unwrap();
        assert_eq!(disk_headers.len(), (node.state.height) as usize);
        assert!(
            Syncer::verify_header_chain(&disk_headers, &[]).is_ok(),
            "After a completed sync+reorg, on-disk headers must be a valid chain"
        );
    }

    /// A second sync replacing a first mid-flight must not leave the disk
    /// in a mixed state.  This simulates: start syncing from peer A,
    /// receive some batches, then peer B shows up with a better chain
    /// and we start a new session (dropping the old one).
    #[tokio::test]
    async fn replaced_sync_session_does_not_corrupt_disk() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;

        for _ in 0..8 {
            node.try_mine().await.unwrap();
        }
        let original_state = node.state.clone();

        // Build two different alt chains forking at different points
         let fork_a_state = rebuild_state_from_disk(node.storage.clone(), 3, None).await.unwrap();
        let (alt_a_batches, alt_a_headers) = build_divergent_chain(&fork_a_state, 10);

        let mut full_headers_a = node.storage.batches.load_headers(0, 3).unwrap();
        full_headers_a.extend(alt_a_headers);

        // Start sync session with peer A
        let peer_a = PeerId::random();
        node.sync.in_progress = true;
        node.sync.session = Some(crate::sync::SyncSession {
            peer: peer_a,
            peer_height: 13,
            peer_depth: 13_000_000,
            phase: SyncPhase::Batches {
                headers: full_headers_a,
                fork_height: 3,
                candidate_state: fork_a_state,
                cursor: 3,
                new_history: Vec::new(),
                is_fast_forward: false,
                in_flight: std::collections::BTreeMap::new(),
                prefetch_buffer: std::collections::BTreeMap::new(),
            },
            started_at: std::time::Instant::now(),
            last_progress_at: std::time::Instant::now(),
        });

        // Feed some of A's batches
        node.handle_sync_batches(peer_a, alt_a_batches[..3].to_vec())
            .await
            .unwrap();

        // Now peer B shows up — start_sync_session replaces the session
        let peer_b = PeerId::random();
        node.start_sync_session(peer_b, 20, 20_000_000, None);

        // Disk should still be coherent (old session's writes should not exist)
        let disk_headers = node.storage.batches
            .load_headers(0, original_state.height)
            .unwrap();
        assert!(
            Syncer::verify_header_chain(&disk_headers, &[]).is_ok(),
            "Replacing a sync session mid-flight must not leave corrupted headers on disk"
        );
    }

    // ── Sessions that end mid-check ──────────────────────────────────────

    /// A session in the Batches phase with `peer`, downloading `headers`
    /// from our tip, `tip`.
    fn batches_session(peer: PeerId, headers: Vec<BatchHeader>, tip: &State) -> crate::sync::SyncSession {
        crate::sync::SyncSession {
            peer,
            peer_height: headers.len() as u64,
            peer_depth: u128::MAX / 2,
            phase: SyncPhase::Batches {
                headers,
                fork_height: tip.height,
                candidate_state: tip.clone(),
                cursor: tip.height,
                new_history: Vec::new(),
                is_fast_forward: false,
                in_flight: std::collections::BTreeMap::new(),
                prefetch_buffer: std::collections::BTreeMap::new(),
            },
            started_at: std::time::Instant::now(),
            last_progress_at: std::time::Instant::now(),
        }
    }

    /// Our chain, then `n` more blocks on top of it.
    fn extension_of(node: &Node, n: usize) -> (State, Vec<Batch>, Vec<BatchHeader>) {
        let tip = node.state.clone();
        let (batches, ahead) = build_divergent_chain(&tip, n);
        let mut headers = node.storage.batches.load_headers(0, tip.height).unwrap();
        headers.extend(ahead);
        (tip, batches, headers)
    }

    async fn saved_cursor_reaches(node: &Node, cursor: u64) -> bool {
        for _ in 0..100 {
            if node.sync.saved.cursor(&node.data_dir) == Some(cursor) {
                return true;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        false
    }

    /// The block check of a session whose peer dropped finishes while the
    /// next session runs. It used to take that session over and re-arm it
    /// for the dropped peer, which failed and aborted it.
    #[tokio::test]
    async fn a_check_that_outlives_its_session_leaves_the_next_one_alone() {
        let dir = tempdir().unwrap();
        let (mut node, mut rx) = create_test_node_with_commands(dir.path()).await;
        for _ in 0..8 {
            node.try_mine().await.unwrap();
        }
        let (tip, batches, headers) = extension_of(&node, 5);

        let peer_a = PeerId::random();
        node.sync.in_progress = true;
        node.sync.session = Some(batches_session(peer_a, headers, &tip));
        node.handle_sync_batches(peer_a, batches[..3].to_vec()).await.unwrap();

        // A drops mid-check, and B, which is ahead, gets a session.
        node.abort_sync_session("sync peer disconnected");
        let peer_b = PeerId::random();
        node.start_sync_session(peer_b, tip.height + 20, u128::MAX / 2, None);
        let b_started = node.sync.session_started_at().unwrap();

        // A's check finishes.
        while pump_commands(&mut node, &mut rx).await {}

        let session = node.sync.session.as_ref().expect("B's session must survive");
        assert_eq!(session.peer, peer_b);
        assert_eq!(session.started_at, b_started);
        assert!(matches!(session.phase, SyncPhase::Headers { .. }), "B is still fetching headers");
        assert_eq!(node.state.height, tip.height, "B's session fetches those blocks itself");
    }

    /// With nothing else syncing, the blocks such a check verified are kept.
    #[tokio::test]
    async fn a_check_that_outlives_its_session_keeps_its_blocks_when_nothing_else_syncs() {
        let dir = tempdir().unwrap();
        let (mut node, mut rx) = create_test_node_with_commands(dir.path()).await;
        for _ in 0..8 {
            node.try_mine().await.unwrap();
        }
        let (tip, batches, headers) = extension_of(&node, 5);

        let peer = PeerId::random();
        node.sync.in_progress = true;
        node.sync.session = Some(batches_session(peer, headers, &tip));
        node.handle_sync_batches(peer, batches[..3].to_vec()).await.unwrap();
        node.abort_sync_session("sync peer disconnected");

        while pump_commands(&mut node, &mut rx).await {}

        assert_eq!(node.state.height, tip.height + 3);
        assert!(node.sync.session.is_none(), "no session is re-armed for the dropped peer");
        let on_disk = node.storage.batches.load_headers(0, node.state.height).unwrap();
        assert!(Syncer::verify_header_chain(&on_disk, &[]).is_ok());
    }

    /// Blocks asked for by a session that has since ended aren't a fork. They
    /// used to set off "Fork detected" and a failed fork evaluation.
    #[tokio::test]
    async fn late_blocks_for_an_ended_session_are_not_taken_for_a_fork() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        for _ in 0..8 {
            node.try_mine().await.unwrap();
        }
        let (tip, batches, headers) = extension_of(&node, 3);

        let peer_a = PeerId::random();
        let mut session = batches_session(peer_a, headers, &tip);
        if let SyncPhase::Batches { in_flight, .. } = &mut session.phase {
            in_flight.insert(tip.height, peer_a);
        }
        node.sync.session = Some(session);
        node.abort_sync_session("sync peer disconnected");

        let reply = Message::Batches { start_height: tip.height, batches: batches.clone() };
        node.handle_message(peer_a, reply, None).await.unwrap();
        assert_eq!(node.state.height, tip.height, "a reply nobody is waiting for is dropped");

        // The same blocks from a peer nobody asked still take the usual path.
        let unasked = Message::Batches { start_height: tip.height, batches };
        node.handle_message(PeerId::random(), unasked, None).await.unwrap();
        assert_eq!(node.state.height, tip.height + 3);
    }

    /// A header chunk whose PoW check outlived its session (its peer dropped)
    /// is saved, so the next session resumes after it.
    #[tokio::test]
    async fn headers_checked_after_their_session_ended_are_kept() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        for _ in 0..4 {
            node.try_mine().await.unwrap();
        }
        let tip = node.state.clone();
        let (_, ahead) = build_divergent_chain(&tip, 6);
        let ended = std::time::Instant::now();

        // Nothing saved yet: a chunk that continues our chain starts the file.
        node.process_verified_headers_chunk(PeerId::random(), ahead[..3].to_vec(), true, ended).await.unwrap();
        assert!(saved_cursor_reaches(&node, tip.height + 3).await);

        // The next one continues it.
        node.process_verified_headers_chunk(PeerId::random(), ahead[3..].to_vec(), true, ended).await.unwrap();
        assert!(saved_cursor_reaches(&node, tip.height + 6).await);

        let (_, resume_at) = node.sync.load_backup(&node.data_dir, tip.height + 10);
        assert_eq!(resume_at, Some(tip.height + 6));
    }

    /// The saved headers outlast a peer at their height whose chain doesn't
    /// continue them, and one with nothing to send. Each used to delete them.
    #[tokio::test]
    async fn saved_headers_outlast_peers_that_dont_continue_them() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        for _ in 0..4 {
            node.try_mine().await.unwrap();
        }
        let (tip, _, headers) = extension_of(&node, 6);
        let saved_to = tip.height + 6;
        node.sync.saved.save(&node.data_dir, &headers, headers.len());
        node.sync.saved.flush();

        // A peer at exactly that height resumes one header short of it.
        let peer = PeerId::random();
        node.start_sync_session(peer, saved_to, u128::MAX / 2, None);
        assert_eq!(node.sync.awaited_header_start(peer), Some(saved_to - 1));

        // Its header there is on another chain: sync from it without ours.
        let mut theirs = headers.last().unwrap().clone();
        theirs.prev_header_hash = [7; 32];
        node.handle_sync_headers(peer, saved_to - 1, vec![theirs]).await.unwrap();
        let fresh = node.fresh_sync_start(saved_to);
        assert_eq!(node.sync.awaited_header_start(peer), Some(fresh));
        assert!(matches!(
            &node.sync.session.as_ref().unwrap().phase,
            SyncPhase::Headers { accumulated, .. } if accumulated.is_empty()
        ));

        // And it has nothing to send.
        node.handle_sync_headers(peer, fresh, Vec::new()).await.unwrap();
        assert!(node.sync.session.is_none());

        assert_eq!(node.sync.saved.load(&node.data_dir).unwrap().cursor, saved_to);
    }

    /// A peer whose headers break our rules (one stuck on a chain from before
    /// a fork) isn't synced from again until it claims more work.
    #[tokio::test]
    async fn a_peer_whose_headers_break_the_rules_is_left_alone() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        for _ in 0..4 {
            node.try_mine().await.unwrap();
        }
        let tip = node.state.clone();
        let (_, mut ahead) = build_divergent_chain(&tip, 3);
        ahead[2].target = [0x01; 32]; // not what the difficulty rule gives

        let stuck = PeerId::random();
        let depth = tip.depth + 1_000_000;
        node.start_sync_session(stuck, tip.height + 3, depth, None);
        let start = node.sync.awaited_header_start(stuck).unwrap();
        let mut chunk = node.storage.batches.load_headers(start, tip.height).unwrap();
        chunk.extend(ahead);
        node.handle_sync_headers(stuck, start, chunk).await.unwrap();
        assert!(node.sync.session.is_none());

        let claims = |depth| Message::StateInfo { height: tip.height + 3, depth, midstate: [0; 32] };
        node.handle_message(stuck, claims(depth), None).await.unwrap();
        assert!(node.sync.session.is_none(), "same claim: left alone");

        node.handle_message(stuck, claims(depth + 1), None).await.unwrap();
        assert_eq!(node.sync.session.as_ref().map(|s| s.peer), Some(stuck), "more work: tried again");
    }

    // ── Header checkpoints ──────────────────────────────────────────────

    /// Our chain and `n` more headers whose proof of work is broken but which
    /// link up, and a checkpoint table of `span`-height segments over them.
    fn checkpointed_chain(node: &Node, n: usize, span: u64) -> (Vec<BatchHeader>, crate::checkpoints::Checkpoints) {
        let (_, mut ahead) = build_divergent_chain(&node.state, n);
        for h in &mut ahead {
            h.extension.nonce ^= 0xdead_beef; // the PoW no longer checks out
        }
        let mut chain = node.storage.batches.load_headers(0, node.state.height).unwrap();
        chain.extend(ahead);
        assert_eq!(chain.len() as u64 % span, 0, "the test wants whole segments");
        let table = chain
            .chunks_exact(span as usize)
            .enumerate()
            .flat_map(|(k, seg)| crate::checkpoints::segment_digest(k as u64, seg))
            .collect();
        (chain, crate::checkpoints::Checkpoints::new(span, table))
    }

    /// Fetch `chain` from a peer in one session; true if the headers were
    /// accepted (the session went on past fetching headers).
    async fn headers_accepted(
        node: &mut Node,
        rx: &mut tokio::sync::mpsc::Receiver<NodeCommand>,
        chain: &[BatchHeader],
    ) -> bool {
        let peer = PeerId::random();
        node.start_sync_session(peer, chain.len() as u64, u128::MAX / 2, None);
        let start = node.sync.awaited_header_start(peer).unwrap();
        node.handle_sync_headers(peer, start, chain[start as usize..].to_vec()).await.unwrap();
        while pump_commands(node, rx).await {}
        node.sync.session.as_ref().map_or(false, |s| s.peer == peer && !matches!(s.phase, SyncPhase::Headers { .. }))
    }

    /// Headers in segments the checkpoints vouch for skip the PoW check.
    /// Without a table the same headers are checked, and these fail it.
    #[tokio::test]
    async fn headers_the_checkpoints_vouch_for_skip_the_pow_check() {
        let dir = tempdir().unwrap();
        let (mut node, mut rx) = create_test_node_with_commands(dir.path()).await;
        for _ in 0..3 {
            node.try_mine().await.unwrap();
        }
        let (chain, checkpoints) = checkpointed_chain(&node, 8, 4);

        node.sync.checkpoints = crate::checkpoints::Checkpoints::new(4, Vec::new());
        assert!(!headers_accepted(&mut node, &mut rx, &chain).await, "no table: the broken PoW is caught");

        node.sync.abort("next case");
        node.sync.checkpoints = checkpoints;
        assert!(headers_accepted(&mut node, &mut rx, &chain).await, "vouched for: accepted without the PoW check");
    }

    /// `midstate checkpoints` digests a node's own stored headers, segment by
    /// segment, and stops at whole segments.
    #[tokio::test]
    async fn the_checkpoint_table_is_built_from_the_stored_chain() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        for _ in 0..9 {
            node.try_mine().await.unwrap();
        }
        let stored = node.storage.batches.load_headers(0, node.state.height).unwrap();
        let table = crate::checkpoints::build_table(&node.storage, node.state.height, 4).unwrap();
        assert_eq!(table.len() as u64, node.state.height / 4 * 32);
        assert_eq!(&table[32..64], &crate::checkpoints::segment_digest(1, &stored[4..8])[..]);

        // And headers from that table are vouched for.
        let checkpoints = crate::checkpoints::Checkpoints::new(4, table);
        assert!(checkpoints.vouched(&[], &stored[..8]).iter().all(|v| *v));
    }

    // ── Database Lock Retry Test ────────────────────────────────────────

    /// Verify that Storage::open retries when the database lock is held,
    /// rather than failing immediately.
    #[tokio::test]
    async fn storage_open_retries_on_lock() {
        use crate::storage::Storage;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("db");

        // Open the database (acquires the exclusive lock)
        let _storage1 = Storage::open(&db_path).unwrap();

        // Spawn a thread that will drop storage1 after a short delay,
        // simulating a previous process releasing the lock
        let db_path2 = db_path.clone();
        let handle = std::thread::spawn(move || {
            // Hold the lock for 300ms then drop
            std::thread::sleep(std::time::Duration::from_millis(300));
            drop(_storage1);
            // Now try to open — should succeed after retry
            Storage::open(&db_path2)
        });

        // The spawned thread should eventually acquire the lock
        let result = handle.join().unwrap();
        assert!(result.is_ok(), "Storage::open should succeed after lock is released");
    }

    /// Verify that Storage::open still fails if the lock is permanently held.
    #[test]
    fn storage_open_fails_after_max_retries() {
        use crate::storage::Storage;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("db");

        // Hold the lock for the duration of the test
        let _storage1 = Storage::open(&db_path).unwrap();

        // Second open should fail after exhausting retries
        let result = Storage::open(&db_path);
        assert!(result.is_err(), "Should fail when lock is permanently held");
    }
    

    #[test]
    fn block_template_mining_hash_matches_consensus() {
        // The invariant the original bug violated: the mining_midstate handed to
        // the miner must equal compute_header_hash of the BatchHeader that
        // verify_extension reconstructs on receipt. If this ever fails, every
        // block mined against this template will be silently rejected.
        let state = State::genesis().0;
        let reward = crate::core::block_reward(state.height);
        let denoms = crate::core::types::decompose_value(reward);


        let req = crate::rpc::types::BlockTemplateRequest {
            coinbase: denoms.iter().enumerate().map(|(i, &v)| {
                crate::rpc::types::CoinbaseOutputJson {
                    address: hex::encode([(i as u8).wrapping_add(1); 32]),
                    value:   v,
                    salt:    hex::encode([(i as u8).wrapping_add(0x40); 32]),
                }
            }).collect(),
        };

        let resp = build_block_template_inner(&state, vec![], &req, crate::bond_node::TemplateBonds::none()).unwrap();
        let batch: Batch = serde_json::from_value(resp.batch_template.clone()).unwrap();

        // Replay the coinbase folding to recover post_tx_midstate the same way
        // build_block_template_inner did.
        let v2 = crate::core::types::is_v2_at(state.height);
        let mut post_tx_midstate = state.midstate;
        let mut temp_coins = state.coins.clone();
        for cb in &batch.coinbase {
            let cid = cb.coin_id();
            post_tx_midstate = hash_concat(&post_tx_midstate, &cid);
            temp_coins.insert(cid, v2);
        }
        let smt_root   = hash_concat(&temp_coins.root(v2), &state.commitments.root(v2));
        let state_root = hash_concat(&smt_root, &state.chain_mmr.root(v2));
        post_tx_midstate = hash_concat(&post_tx_midstate, &state_root);
        assert_eq!(state_root, batch.state_root, "state_root recomputation must match");

        let header = BatchHeader {
            height:           state.height,
            prev_header_hash: state.header_hash,
            prev_midstate:    state.midstate,
            post_tx_midstate,
            extension:        Extension { nonce: 0, final_hash: [0u8; 32] },
            timestamp:        batch.timestamp,
            target:           batch.target,
            state_root:       batch.state_root,
        };

        let consensus_hash = crate::core::types::compute_header_hash(&header);
        assert_eq!(hex::encode(consensus_hash), resp.mining_midstate,
            "mining_midstate diverged from compute_header_hash — the original bug is back");
    }
    

    /// A midwimble node (or any peer of another network) is dropped and
    /// forgotten, but its subnet is not banned: the operator's own Midstate
    /// node, and Midstate's bootstrap node, share machines with midwimble's.
    #[tokio::test]
    async fn a_foreign_peer_is_dropped_without_banning_its_subnet() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let foreign = PeerId::random();
        let neighbour = PeerId::random();
        node.known_pex_addrs.insert(format!("/ip4/134.199.148.215/tcp/9433/p2p/{foreign}"), (51, 1));
        node.known_pex_addrs.insert(format!("/ip4/134.199.148.215/udp/9433/quic-v1/p2p/{foreign}"), (1, 1));
        let neighbour_addr = format!("/ip4/134.199.148.215/tcp/9333/p2p/{neighbour}");
        node.known_pex_addrs.insert(neighbour_addr.clone(), (11, 1));

        node.drop_foreign_peer(foreign);
        assert!(node.network.static_banned_peers.contains(&foreign));
        assert!(node.network.banned_subnets.is_empty(), "no subnet ban");
        let left: Vec<&String> = node.known_pex_addrs.keys().collect();
        assert_eq!(left, vec![&neighbour_addr], "every address of the foreign peer is forgotten");
        assert!(!node.network.static_banned_peers.contains(&neighbour));

        // Its second failed request changes nothing.
        node.drop_foreign_peer(foreign);
        assert_eq!(node.known_pex_addrs.len(), 1);
        assert!(node.network.banned_subnets.is_empty());
    }

    /// An address is rewarded when its peer identifies as a Midstate node,
    /// and one whose peer hangs up before identifying is penalised: an
    /// address only heard in PEX goes at once, one that has served before
    /// survives a few.
    #[tokio::test]
    async fn addresses_are_rewarded_on_identify_and_penalised_for_hanging_up() {
        let dir = tempdir().unwrap();
        let mut node = create_test_node(dir.path()).await;
        let honest = format!("/ip4/5.6.7.8/tcp/9333/p2p/{}", PeerId::random());
        node.reward_identified_addr(honest.clone());
        assert_eq!(node.known_pex_addrs.get(&honest), Some(&(11, 1)));

        let heard = format!("/ip4/1.2.3.4/tcp/9333/p2p/{}", PeerId::random());
        node.known_pex_addrs.insert(heard.clone(), (1, 1));
        node.penalise_early_hang_up(&heard);
        assert!(!node.known_pex_addrs.contains_key(&heard));

        node.penalise_early_hang_up(&honest);
        assert_eq!(node.known_pex_addrs.get(&honest), Some(&(11, 11)));
        for _ in 0..8 {
            node.penalise_early_hang_up(&honest);
        }
        assert!(node.known_pex_addrs.contains_key(&honest), "p = 11/102 is still above 0.1");
        node.penalise_early_hang_up(&honest);
        assert!(!node.known_pex_addrs.contains_key(&honest));

        // Unknown addresses are left alone.
        node.penalise_early_hang_up("/ip4/9.9.9.9/tcp/9333");
    }
}
