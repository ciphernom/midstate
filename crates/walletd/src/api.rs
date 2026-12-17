//! Serializable types crossing the walletd ↔ UI boundary.
//!
//! Everything here is presentation-ready: addresses are checksummed hex,
//! ids are hex, amounts are u64 units. No key material ever crosses this
//! boundary except the one-time mnemonic reveal at wallet creation.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WalletStatus {
    /// A wallet file exists at the managed path.
    pub exists: bool,
    /// A wallet is currently open in memory.
    pub unlocked: bool,
    pub is_hd: bool,
    pub wallet_path: String,
    /// The MSB-1 backing (blocks) a sealed message's sender needs to reach
    /// the inbox; `None`: every message does.
    #[serde(default)]
    pub inbox_bar: Option<f64>,
    /// Names whose sealed messages are dropped unread (`nick.mds`).
    #[serde(default)]
    pub blocked: Vec<String>,
    /// Anonymous senders' sealed messages are dropped unread.
    #[serde(default)]
    pub drop_anonymous: bool,
    /// What a stranger's sealed message must pay to reach this wallet.
    #[serde(default)]
    pub postage: PostageView,
}

/// What strangers pay to write to this wallet: the stamp a sealed message
/// must carry until its user answers or accepts the conversation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PostageView {
    /// In bits of stamp work: the lowest price among this wallet's names
    /// that take sealed messages (`POSTAGE_STANDARD` where they say none).
    pub bits: u32,
    /// The price once the record changes on their way land, if it differs.
    #[serde(default)]
    pub pending: Option<u32>,
    /// The names that take this wallet's sealed messages (`nick.mds`).
    #[serde(default)]
    pub names: Vec<String>,
    /// Those whose price can be changed now: held (not rented), and not
    /// changing already.
    #[serde(default)]
    pub settable: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Balance {
    /// Sum of coins currently live in the UTXO set.
    pub confirmed: u64,
    /// Sum of wallet coins the chain does not (yet) know about — freshly
    /// received and still unconfirmed, or stranded by a reorg.
    pub unconfirmed: u64,
    /// Value locked as inputs of live pending commits (in-flight sends).
    pub in_flight: u64,
    pub coin_count: usize,
    /// Mining rewards on chain but still maturing (not in `confirmed`), with
    /// any coin sharing a one-time address with one: spendable from
    /// `matures_at`.
    #[serde(default)]
    pub immature: u64,
    /// The block from which everything in `immature` is spendable.
    #[serde(default)]
    pub matures_at: Option<u64>,
}

/// What the PQ half of this wallet holds.
///
/// Separate from [`Balance`] rather than summed into it: a PQ coin is not a
/// legacy coin, it is spendable only by an ML-DSA key, and a UI that added the
/// two would tell someone they can send value the legacy send path cannot move.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PqBalance {
    /// The wallet's `mwpq1…` receive address.
    pub address: String,
    /// Sum of PQ coins the chain's set still holds.
    pub confirmed: u64,
    pub coin_count: usize,
    /// How high the wallet has scanned.
    pub scanned_height: u64,
    /// The chain height the set describes.
    pub tip: u64,
    /// Transactions waiting in the PQ pool, this wallet's and everyone's.
    pub mempool_txs: usize,
    /// Of those, how many this wallet submitted and has not seen settle.
    #[serde(default)]
    pub pending_txs: usize,
    /// Value this wallet sent that no block has taken yet.
    #[serde(default)]
    pub pending_out: u64,
    /// Legacy value queued for migration that has not been minted yet.
    #[serde(default)]
    pub migrating: u64,
    /// The most one transaction can pay, fee included: the sum of the two
    /// largest spendable coins. A LACT+ transaction has two input slots, so a
    /// balance spread over more coins than that has to be consolidated before a
    /// larger payment fits.
    #[serde(default)]
    pub max_single_send: u64,
    /// Set when the node reports its PQ set out of step with the chain; PQ work
    /// is refused while it is set.
    pub error: Option<String>,
}

/// What a PQ consolidation round submitted.
///
/// Each entry merges two coins into one at `fee = 0`, paying the merged coin to
/// this wallet's own `mwpq1…` address. A round is at most four transactions —
/// 381,284 bytes — so it fits one block's PQ budget.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ConsolidationReport {
    /// The transaction id of each merge, in submission order.
    pub txs: Vec<[u8; 32]>,
    /// What the merged coins hold in all.
    #[serde(default)]
    pub merged: u64,
    /// Coins the round spent.
    #[serde(default)]
    pub coins_in: usize,
    /// Coins it will create once the block lands: one per merge.
    #[serde(default)]
    pub coins_out: usize,
    /// Spendable coins left for the next round.
    #[serde(default)]
    pub remaining: usize,
}

impl ConsolidationReport {
    /// How many merge transactions went out.
    pub fn txs_count(&self) -> usize {
        self.txs.len()
    }
}

/// What a legacy → PQ migration submitted.
///
/// One entry per bundle: a block may burn at most [`crate::migration_cap`] of its
/// own height (100 MDW below block 105,000, 1,000 MDW from it), so a larger sweep
/// goes out as several independent burn-and-mint pairs, each in its own block.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MigrationReport {
    /// The mint id of each bundle, in submission order. Its burn is the legacy
    /// half of the same pair.
    pub mints: Vec<[u8; 32]>,
    /// What the bundles move in all.
    pub total: u64,
    /// Coins left behind because no block can burn them at any height: over the
    /// 1,000 MDW cap the raise brings.
    #[serde(default)]
    pub skipped_coins: usize,
    /// What those coins hold, in all.
    #[serde(default)]
    pub skipped: u64,
    /// Coins left behind because they are over the cap *now* and inside the one
    /// the raise at [`crate::H_BURN_CAP_RAISE`] brings. Nothing is wrong with
    /// them: they migrate once the cap moves.
    #[serde(default)]
    pub waiting_coins: usize,
    /// What those coins hold, in all.
    #[serde(default)]
    pub waiting: u64,
    /// The per-block cap this migration was shaped by, in base units, so a notice
    /// can name the rule it was refused under instead of assuming 100 MDW.
    #[serde(default)]
    pub cap: u64,
}

impl MigrationReport {
    /// How many bundles the migration went out as.
    pub fn bundles(&self) -> usize {
        self.mints.len()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoinView {
    pub coin_id: String,
    /// 72-char checksummed hex address.
    pub address: String,
    pub value: u64,
    /// "wots" | "mss"
    pub kind: String,
    pub label: Option<String>,
    pub live: bool,
    /// True when this coin's one-time key has already produced a signature.
    pub wots_signed: bool,
    /// True when the coin is an input of a live pending commit.
    pub in_flight: bool,
    /// Set while the coin is a mining reward still maturing: the first
    /// block that may spend it.
    #[serde(default)]
    pub matures_at: Option<u64>,
}

/// A name this wallet holds or is getting (MSN-1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NameView {
    /// `nick.mds`.
    pub name: String,
    /// registering, registered, updating, taken, lost or failed.
    pub status: String,
    pub note: String,
    /// Where an MDS payment to it goes now.
    pub pays: Option<String>,
    /// The last height it is held at.
    pub expires: u64,
    /// platinum, gold, silver or bronze: what a year of it burns.
    pub tier: String,
    /// What it is offered as, or whom it is rented to; empty if nothing.
    pub deal: String,
    /// This wallet rents it, rather than holding it.
    pub renter: bool,
    /// Renew a year at a time when 60 days are left, burning the year's price.
    pub auto_renew: bool,
    pub records: Vec<NameRecordView>,
    /// What kind of address `pays` is, when the records say: "single key",
    /// "2-of-3 multisig", "vault (time-locked)", "inheritance plan (2 heirs)"…
    /// or "script (kind not published)".
    #[serde(default)]
    pub pays_kind: String,
    /// It takes sealed messages (a `kem` record).
    #[serde(default)]
    pub sealed: bool,
    /// What has been burned to back it (MSB-1), if anything.
    #[serde(default)]
    pub backing: Option<BackingView>,
    /// What the records editor starts from.
    pub mdw: bool,
    /// The PQ (`mwpq1…`) MDW address record: a `mdw-pq` commitment. A name may
    /// carry both, so a pre-fork wallet still finds the legacy address and a PQ
    /// wallet finds the committed one.
    #[serde(default)]
    pub mdw_pq: bool,
    /// That commitment, hex, when the name publishes one: an `mwpq1…`
    /// address's text hashes to it.
    #[serde(default)]
    pub mdw_pq_commitment: String,
    pub identity: bool,
    pub evm: bool,
    pub text: String,
    /// The address it points at instead of this wallet's own key, if any.
    #[serde(default)]
    pub pay_to: String,
}

/// What a PQ send's destination resolved to.
///
/// A `.mds` name cannot carry an `mwpq1…` address (6,287 bytes of text against
/// a 255-byte record value), so it publishes a 32-byte commitment and the payer
/// checks what it was given against that. `commitment` is empty for an address
/// typed directly.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PqTarget {
    /// The `mwpq1…` address to pay.
    pub address: String,
    /// The `.mds` name it came from, if any.
    #[serde(default)]
    pub name: String,
    /// The name's `mdw-pq` commitment, hex: `address` hashes to it.
    #[serde(default)]
    pub commitment: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NameRecordView {
    /// mds-key, mds-address, mdw, mdw-pq, evm, identity, text, kem, script or
    /// other.
    pub kind: String,
    pub value: String,
}

/// What a name is now, and what this wallet could do with it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NameCard {
    pub name: String,
    pub tier: String,
    /// Burned per year of holding, in units.
    pub rate: u64,
    /// available, unclaimed (a premium name), lapsed, held, for sale,
    /// for rent, rented or yours.
    pub state: String,
    /// The years the burn is for.
    pub years: u64,
    /// Burned to register or claim it for `years`; 0 if it cannot be.
    pub burn: u64,
    /// Paid to its holder: to buy it, or for one rental.
    pub price: u64,
    pub rent_days: u64,
    /// A rental taken now lasts until this height.
    pub rent_until: u64,
    /// The last height it is held at (or would be, if registered now).
    pub expires: u64,
    pub since: u64,
    /// About what the network fee comes to, in units.
    pub fee: u64,
    pub tip: u64,
    pub records: Vec<NameRecordView>,
    /// Where an MDS payment to it goes now, and what kind of address that is.
    #[serde(default)]
    pub pays: Option<String>,
    #[serde(default)]
    pub pays_kind: String,
    /// Its wallet can be asked for a fresh address (an `identity` record).
    #[serde(default)]
    pub identity: bool,
    /// It takes sealed messages (a `kem` record).
    #[serde(default)]
    pub sealed: bool,
    /// What a stranger's sealed message to it must pay, in stamp bits (its
    /// `postage` record, or the standard).
    #[serde(default)]
    pub postage: u32,
    /// What has been burned to back it (MSB-1), if anything.
    #[serde(default)]
    pub backing: Option<BackingView>,
}

/// A sale or rental that landed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SoldView {
    pub name: String,
    /// sale or rent.
    pub kind: String,
    pub price: u64,
    pub height: u64,
}

/// A name offered on the market.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MarketView {
    pub name: String,
    pub tier: String,
    /// sale or rent.
    pub kind: String,
    /// Paid to its holder, in units: the whole price, or per rental.
    pub price: u64,
    /// Blocks a rental lasts.
    pub span: u64,
    pub expires: u64,
    /// This wallet's own offer.
    pub mine: bool,
    /// Blocks of MSB-1 backing burned for it since its registration began:
    /// it goes to the buyer.
    #[serde(default)]
    pub backing: f64,
}

/// A sealed conversation with a name.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConversationView {
    /// The session's id (hex); empty while the first messages wait for the
    /// recipient's key (they are `pending`).
    pub id: String,
    /// `nick.mds`, or empty for an anonymous opener.
    pub peer: String,
    /// The other side is who `peer` says: this wallet sealed to the key the
    /// name publishes, or the opener's signed claim matched the registry.
    pub verified: bool,
    pub opened_by_me: bool,
    pub lines: Vec<MessageLineView>,
    /// Blocks of backing burned for `peer` (MSB-1), when verified.
    #[serde(default)]
    pub backing: f64,
    /// Below the inbox's bar, and not accepted: a message request, not the
    /// inbox.
    #[serde(default)]
    pub request: bool,
    /// The other side's messages not seen yet (`sealed_read` sees them).
    #[serde(default)]
    pub unread: usize,
    /// The conversation's timer, in seconds: what is sent is deleted from
    /// both wallets this long after. 0 for none.
    #[serde(default)]
    pub ttl: u32,
    /// What this wallet sends here is stamped (proof of work for the
    /// recipient), as until the other side has written.
    #[serde(default)]
    pub stamping: bool,
    /// The bits of stamp this wallet's next message here needs: what the
    /// other side's name asks, until they write; 0 after.
    #[serde(default)]
    pub stamp_bits: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MessageLineView {
    pub mine: bool,
    pub text: String,
    /// Unix seconds.
    pub at: u64,
    /// Not sent yet: waiting for the recipient's wallet to hand over its key.
    #[serde(default)]
    pub pending: bool,
    /// When its timer deletes it (unix seconds); 0 for never.
    #[serde(default)]
    pub expires: u64,
    /// Not a message: a side set the conversation's timer to this (seconds;
    /// 0 for none). `mine` says which side.
    #[serde(default)]
    pub timer: Option<u32>,
    /// Not sent yet: its stamp is being worked (see `ConversationView::stamp_bits`).
    #[serde(default)]
    pub stamping: bool,
}

/// Something of this wallet's a name can point its payments at.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PayTargetView {
    pub label: String,
    /// Checksummed.
    pub address: String,
    /// Its script (hex), published with the name so others see its kind.
    pub script: String,
    pub kind: String,
}

/// A change to a name this wallet holds.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum NameAction {
    Edit(NameEdit),
    /// Offer it to whoever pays `price` (units).
    Sell { price: u64 },
    /// Offer its records for `days` at a time, for `price` (units) each time.
    RentOut { price: u64, days: u64 },
    /// Take an offer down.
    Unlist,
    Renew { years: u64 },
    AutoRenew(bool),
    /// Hand it to another wallet: a control key (64 hex), or the holder of a name.
    Give { to: String },
    /// Ask `bits` of strangers' sealed messages to it (its `postage`
    /// record; the standard publishes none). Nothing else changes.
    Postage { bits: u32 },
}

/// The records a held name should carry besides its payment keys.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NameEdit {
    /// This wallet's MDW address.
    pub mdw: bool,
    /// This wallet's PQ MDW address, published as a commitment to its text.
    #[serde(default)]
    pub mdw_pq: bool,
    /// Its identity key: people can ask it for a fresh address, an invoice, a channel.
    pub identity: bool,
    /// Its Base account.
    pub evm: bool,
    pub text: String,
    /// Pay this address instead of this wallet's own key: a vault, a
    /// multisig, a plan, a project's shared wallet. Empty: this wallet's key.
    #[serde(default)]
    pub pay_to: String,
    /// The script behind `pay_to` (hex), published so anyone can see what
    /// kind of address it is. Optional; it must hash to `pay_to`.
    #[serde(default)]
    pub script: String,
    /// Take sealed messages: publish this wallet's KEM key hash.
    #[serde(default)]
    pub sealed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AddressInfo {
    /// 72-char checksummed hex.
    pub address: String,
    /// "wots" (single-use) | "mss" (reusable, bounded).
    pub kind: String,
    pub label: Option<String>,
    /// For MSS: signatures remaining on this key. None for WOTS.
    pub remaining_sigs: Option<u64>,
    /// A coin has already arrived at this address (WOTS: stop sharing it).
    pub used: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HistoryView {
    /// "sent" | "received" | "mixed" | "coinbase" | "consolidate"
    pub kind: String,
    pub fee: u64,
    pub timestamp: u64,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// Value that arrived in this wallet (receives, mining, sweeps). Priced
    /// from the ledger, so it does not change when those coins are later spent.
    pub amount: u64,
    /// What actually left the wallet on a send, recorded at the time. `None`
    /// for sends made before this was tracked — the chain stores no amounts,
    /// so it cannot be reconstructed afterwards.
    pub sent: Option<u64>,
    /// Destination of a recorded send.
    pub to: Option<String>,
    /// Change that came back to this wallet on a send.
    pub change: u64,
    pub n_in: usize,
    pub n_out: usize,
    /// How many of the outputs are ours. For a send, `n_out - ours_out` is
    /// the number that left the wallet.
    pub ours_out: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SyncStatus {
    pub height: u64,
    pub is_syncing: bool,
    pub peer_count: usize,
    pub mempool: usize,
    pub safe_depth: u64,
    pub num_coins: usize,
    pub num_commitments: usize,
    /// Chain tip midstate hash (hex) — ambient identity, shown on the Node screen.
    pub midstate: String,
    /// Expected current chain height, estimated from the tip timestamp and
    /// the 60-second block target. Denominator for sync progress; equals
    /// `height` once synced.
    pub est_target_height: u64,
    pub timestamp: u64,
    #[serde(default)]
    pub sync_phase: String,
    #[serde(default)]
    pub sync_cursor: u64,
    #[serde(default)]
    pub sync_target: u64,
    /// Non-zero while a restore scan is finding this recovery phrase's earlier
    /// coins: the pass number. Signing is paused until it returns to zero.
    #[serde(default)]
    pub restore_pass: u32,
    /// Height the restore pass has scanned up to (0 when not restoring).
    #[serde(default)]
    pub restore_scan_pos: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NodeInfo {
    pub peers: Vec<String>,
    pub data_dir: String,
    pub rpc_url: Option<String>,
    pub block_reward: u64,
    // ── Chain tip ──────────────────────────────────────────────────────
    pub height: u64,
    /// Unix time of the tip block.
    pub tip_timestamp: u64,
    pub header_hash: String,
    pub midstate: String,
    /// Cumulative chain work (u128, rendered as a decimal string).
    pub depth: String,
    /// Leading zero bits required by the current target.
    pub difficulty_bits: u32,
    // ── Accumulator sizes ──────────────────────────────────────────────
    /// Live coins in the whole chain's UTXO set.
    pub utxo_count: usize,
    /// Commitments awaiting their reveal.
    pub commitment_count: usize,
    /// One-time keys retired chain-wide.
    pub burned_count: usize,
    // ── Local ──────────────────────────────────────────────────────────
    pub mempool: usize,
    pub safe_depth: u64,
}

/// What the hasher hashes on: `midstate miner --backend`.
///
/// Mining on a desktop shares the machine with whoever is using it. Auto
/// takes every NVIDIA GPU (through CUDA, where the driver is installed) as
/// well as the CPU threads; someone gaming or rendering wants the graphics
/// card left alone (Cpu), someone working wants the cores left alone (Gpu).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MinerBackend {
    /// GPUs where there are usable ones, beside the CPU threads.
    #[default]
    Auto,
    /// GPUs only; the CPU threads mine only if no GPU is usable.
    Gpu,
    /// CPU threads only; the GPUs stay free.
    Cpu,
}

impl MinerBackend {
    pub const ALL: [MinerBackend; 3] = [MinerBackend::Auto, MinerBackend::Gpu, MinerBackend::Cpu];

    /// The `--backend` value, which is also how the UI names it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Local mining status. The desktop supervises child processes — optionally a
/// loopback Stratum pool, always a hasher — rather than mining in-process; see
/// `walletd::mining` for why.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MiningView {
    /// "idle" | "starting" | "running" | "stopping" | "error".
    ///
    /// Deliberately not a bool: the UI must distinguish "not mining" from
    /// "starting, please wait" from "failed, here is why", and startup can take
    /// several seconds while the pool binds.
    pub phase: String,
    /// Progress detail while starting or stopping, e.g. "waiting for the pool
    /// to accept connections…".
    pub message: Option<String>,
    /// Whether the `midstate` binary needed to mine could be located.
    pub available: bool,
    /// Checksummed hex address coinbase rewards are paid to.
    pub payout_address: String,
    /// Stratum URL in effect. Empty when idle.
    pub pool_url: String,
    /// Default to prefill the pool field with (this machine's own pool).
    pub default_pool_url: String,
    /// True when this process is also running the pool.
    pub local_pool: bool,
    /// Hasher threads; 0 means every core.
    pub threads: usize,
    /// What the hasher hashes on.
    #[serde(default)]
    pub backend: MinerBackend,
    /// Cores available, for bounding the thread control.
    pub max_threads: usize,
    /// Estimated hashes per second. Local pool only.
    pub hashrate: f64,
    /// Whole-network hash rate, from the pool's live block target.
    pub network_hashrate: f64,
    /// This wallet's estimated share of network hashrate, 0.0..=1.0.
    pub network_share: f64,
    /// Shares accepted / rejected this round. Local pool only.
    pub shares: u64,
    pub rejected: u64,
    /// Round score, and the pool's total, for the payout split.
    pub score: u64,
    pub total_score: u64,
    /// Blocks this wallet has found, and the pool's recent total.
    pub blocks_found: u64,
    pub pool_blocks: u64,
    pub active_miners: u64,
    /// Chain height and reward as the pool sees them.
    pub network_height: u64,
    pub block_reward: u64,
    /// Per-rig accepted-share tallies.
    pub workers: Vec<(String, u64)>,
    pub uptime_secs: u64,
    /// Set when a child process exited unexpectedly or startup failed.
    pub last_error: Option<String>,
    /// The MDW address the hasher names to its pool (empty without an MDW
    /// account): a pool that merge-mines midwimble pays it.
    #[serde(default)]
    pub mdw_address: String,
    /// The local pool is merge-mining MDW, signed with this wallet's bond.
    #[serde(default)]
    pub mdw_merge: bool,
    /// That bond's id (hex), while it is.
    #[serde(default)]
    pub mdw_bond: String,
    /// What the running (or next) mining does for MDW, in a sentence.
    #[serde(default)]
    pub mdw_note: String,
    /// A pool known to merge-mine midwimble, to offer.
    #[serde(default)]
    pub merge_pool: String,
}

/// Stages of the two-phase send. Persisted implicitly via the wallet's
/// PendingCommit records; walletd re-derives the stage on resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SendStage {
    /// Grinding commit PoW / broadcasting the commitment.
    Committing,
    /// Commitment broadcast; waiting for it to enter chain state.
    CommitPending,
    /// Commitment mined; waiting out the reveal delay (privacy or safety).
    WaitingReveal,
    /// Reveal signed and broadcast; waiting for inputs to leave the UTXO set.
    RevealPending,
    /// Inputs spent on-chain — the send is confirmed and recorded.
    Confirmed,
    /// Commit was not mined within the patience window; reveal later or abandon.
    Stalled,
    /// Signing or broadcast failed; coins remain unspent. Detail says why.
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SendProgress {
    /// Commitment hash (hex) — the send's identity end to end.
    pub id: String,
    pub stage: SendStage,
    pub detail: String,
    pub amount: u64,
    pub fee: u64,
    pub to: String,
    pub updated_at: u64,
}

/// Push events emitted over the broadcast channel and forwarded to the UI.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WalletEvent {
    /// Once per poll tick (~2 s): current chain/network status.
    NodeTick { status: SyncStatus },
    /// Wallet contents changed (balance / coins / history are dirty).
    WalletChanged,
    /// A send advanced to a new stage.
    SendUpdate { progress: SendProgress },
    /// New coins detected for our addresses during scanning.
    Incoming { total_value: u64, count: usize, height: u64 },
    /// A payment-channel lifecycle event worth surfacing (open, payment
    /// received, close settled, refund, warnings).
    ChannelNotice { text: String },
    /// Something the person needs to know about that is not an error in any
    /// action they took — e.g. funds arriving at an unusable address.
    Warning { text: String },
    /// A peer answered an address request with a fresh, signature-verified
    /// destination.
    PeerAddress { peer: String, address: String },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatView {
    /// Sender peer id (base58) — the node identity that mined the message.
    pub sender: String,
    /// Decoded dictionary words joined with spaces.
    pub text: String,
    pub timestamp: u64,
    pub nonce: u64,
    pub reply_to: Option<u64>,
    /// Attachment count (payloads are protocol-level; qbolt channel messages
    /// will ride here later).
    pub attachments: usize,
    /// It carries a sealed message: ciphertext for someone's wallet.
    #[serde(default)]
    pub sealed: bool,
    /// This node sent it.
    #[serde(default)]
    pub mine: bool,
}

/// Secret material for moving one coin between wallets. Anyone holding these
/// values controls the coin.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoinExport {
    pub coin_id: String,
    pub address: String,
    pub value: u64,
    pub seed: String,
    pub salt: String,
}

/// One midwimble mining bond (see walletd `bond`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BondView {
    /// The bond coin's id (hex). Midwimble uses it as the bond's id too.
    pub id: String,
    pub label: String,
    pub value: u64,
    pub mining_key: String,
    /// The bond's owner key (hex): what `midwimble bond register` calls
    /// `--owner-pk`. Only this wallet's phrase can sign for it.
    pub owner_pk: String,
    pub bonded_until: u64,
    /// The address the coin is locked at, and the script behind it (hex).
    pub address: String,
    pub script: String,
    pub salt: String,
    /// One of "locking", "locked", "unlocked", "unbonding", "unbonded",
    /// "not_funded".
    pub status: String,
    /// The status in a sentence, including what midwimble makes of it.
    pub status_text: String,
    /// Blocks until it can be unbonded (0 once it can).
    pub blocks_left: u64,
    /// Unix time until which midwimble counts the bond for mining, if it
    /// ever does (0 if it never does).
    pub counts_until: u64,
    /// Below midwimble's minimum bond: never counts (a rehearsal).
    pub below_min: bool,
    /// `midwimble bond register …` with this bond's values filled in.
    pub register_cmd: String,
    /// `<script> <value> <salt>`, for importing into another wallet with the
    /// same recovery phrase.
    pub export_line: String,
    pub can_unbond: bool,
    pub can_remove: bool,
    /// Locked on this wallet's own mining key, so it mines from here.
    #[serde(default)]
    pub wallet_key: bool,
    /// Its registration with midwimble: "" (not asked) | "waiting" |
    /// "burying" | "ready" | "on_chain" | "failed".
    #[serde(default)]
    pub reg_phase: String,
    /// Burial progress, percent.
    #[serde(default)]
    pub reg_progress: u32,
    /// Where the registration stands, in a sentence.
    #[serde(default)]
    pub reg_note: String,
    /// The wallet can register it (locked, large enough, lock long enough).
    #[serde(default)]
    pub can_register: bool,
    /// "" | "rented" (someone else's coin, mining for this wallet) |
    /// "rented_out" (this wallet's coin, mining for someone else).
    #[serde(default)]
    pub rental: String,
    /// The pool a co-bond was handed to, by its address; empty for none.
    #[serde(default)]
    pub pool: String,
    /// Its registration with Midstate's bonded proof of work, which is apart
    /// from midwimble's.
    #[serde(default)]
    pub midstate: BondMidstateView,
}

/// One bond under Midstate's bonded proof of work (`midstate::core::bonds`):
/// registered with the chain, it lets the mining key it is delegated to keep
/// a block's full subsidy, within its quota.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BondMidstateView {
    /// "" (nothing to do with Midstate: bonds do not register yet, the coin
    /// is gone, or the bond is rented) | "unregistered" | "queued" |
    /// "registered" | "ended".
    pub status: String,
    /// Where it stands, in a sentence.
    pub note: String,
    pub can_register: bool,
    pub can_delegate: bool,
    /// The mining key it is delegated to (hex), or "" for none.
    pub mining_root: String,
    /// That key is this app's node's.
    pub mines_here: bool,
    pub delegate_until: u64,
    pub delegate_seq: u64,
    /// It can authorize blocks from `eligible_from` to before `eligible_until`.
    pub eligible_from: u64,
    pub eligible_until: u64,
    /// It can authorize the next block.
    pub can_mine: bool,
    /// Blocks it authorized in the last window, against the blocks its value
    /// covers at full subsidy.
    pub window_blocks: u64,
    pub capacity: u64,
    /// On the legacy list (Midwimble's bonders when bonded proof of work was
    /// proposed): owed a share of the royalty.
    pub legacy: bool,
    /// Where its royalties go (checksummed), or "".
    pub payout: String,
    /// The coins this wallet holds at that address, and their value.
    pub royalty_coins: u64,
    pub royalty_value: u64,
    /// Signatures its owner key has left. The last one is kept for the unbond.
    pub owner_left: u64,
}

/// Who a bond's registration or delegation lets mine with it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DelegateTarget {
    /// This app's node's mining key.
    ThisNode,
    /// A mining key's root (hex): a pool's, or another node's.
    Root(String),
    /// Nobody: the bond does not mine.
    Nobody,
}

/// Bonded proof of work on this app's node (`midstate::core::bonded_pow`),
/// and the node's mining key.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BondedPowView {
    /// The next block's height.
    pub height: u64,
    pub register_height: u64,
    pub taper_height: u64,
    pub full_height: u64,
    pub window: u64,
    pub margin: u64,
    /// Bond value per block of quota, per window.
    pub quota_price: u64,
    /// The smallest bond that can register now.
    pub min_bond_value: u64,
    /// The next block's subsidy with a bond within its quota, and without.
    pub scheduled_reward: u64,
    pub unbonded_reward: u64,
    /// "none" | "making" | "ready" | "spent" | "failed".
    pub key_status: String,
    /// Why making or loading the key failed.
    pub key_note: String,
    pub key_root: String,
    pub key_left: u64,
    pub key_total: u64,
    /// This wallet's bonds registered with Midstate, and how many of them
    /// are delegated to the node's key.
    pub registered: u64,
    pub delegated_here: u64,
}

/// Bonds for rent (see walletd `rental`): the market, this wallet's offers,
/// and the bonds it rented.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RentalsView {
    /// Offers on the market whose coin is still there, cheapest a day first.
    pub listings: Vec<RentalListingView>,
    pub offers: Vec<RentalOfferView>,
    pub rentals: Vec<RentedBondView>,
    /// How much of the market's window the wallet has read, in blocks.
    pub scanned: u64,
    pub window: u64,
    /// What an offer posted now locks: the bond midwimble registers now.
    pub bond: u64,
    /// The rental terms the wallet offers, in days of mining.
    pub min_days: u64,
    pub max_days: u64,
    /// This wallet's mining key, which a rented bond names.
    pub mining_key: String,
}

/// An offer on the market.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RentalListingView {
    /// The offer coin's id (hex).
    pub id: String,
    pub bond: u64,
    /// For the whole rental, in base units.
    pub rent: u64,
    pub bonded_until: u64,
    /// Days it would mine for a renter taking it now.
    pub mining_days: u64,
    /// Days the owner's coin stays locked.
    pub locked_days: u64,
    pub rent_per_day: u64,
    /// Where it was announced.
    pub height: u64,
    /// One of this wallet's own offers.
    pub yours: bool,
    pub takeable: bool,
    /// Why it cannot be taken, when it cannot.
    pub why_not: String,
}

/// An offer this wallet made.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RentalOfferView {
    /// The offer coin's id (hex).
    pub id: String,
    /// "funding" | "listed" | "taken" | "cancelling" | "cancelled" | "failed"
    pub status: String,
    pub note: String,
    pub bond: u64,
    pub rent: u64,
    pub bonded_until: u64,
    /// Days it would mine for a renter taking it now.
    pub mining_days: u64,
    /// The renter's mining key (hex), once taken.
    pub taken_by: String,
    pub rent_paid: u64,
    pub can_cancel: bool,
}

/// A bond this wallet rented.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RentedBondView {
    /// The bond coin's id (hex), as in the bond list.
    pub id: String,
    /// "taking" | "rented" | "lost"
    pub status: String,
    pub note: String,
    pub bond: u64,
    pub rent: u64,
    pub bonded_until: u64,
    /// Days of mining left, counting registration's day.
    pub mining_days: u64,
    /// Its registration with midwimble (as `BondView::reg_phase`).
    pub reg_phase: String,
    pub reg_note: String,
}

/// Inheritance plans and payment streams (`crate::plans`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PlansView {
    /// Why plans cannot be used yet; empty when they can.
    pub blocked: String,
    pub tip: u64,
    pub owned: Vec<OwnedPlanView>,
    pub held: Vec<HeldPlanView>,
    pub sent: Vec<SentStreamView>,
    pub received: Vec<HeldStreamView>,
    /// Whether this wallet has made a payee code yet, and how many sweeps
    /// its newest payee key has left.
    pub payee_ready: bool,
    pub payee_left: u64,
    /// Payouts to this wallet waiting to be swept into ordinary coins, and
    /// those being swept now.
    pub payouts_waiting: u64,
    pub payouts_sweeping: u64,
}

/// A plan this wallet owns.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OwnedPlanView {
    pub id: String,
    pub label: String,
    /// Each heir's name and share in hundredths of a percent.
    pub heirs: Vec<(String, u32)>,
    pub balance: u64,
    pub period_days: u64,
    /// The earliest deadline any of its coins has (a midstate height), and
    /// the same in words.
    pub deadline: u64,
    pub deadline_text: String,
    /// Past the deadline: the heirs may claim now, until you check in.
    pub overdue: bool,
    /// Within a tenth of a period of the deadline.
    pub due_soon: bool,
    /// "active" | "moving" | "empty" | "closed"
    pub status: String,
    pub note: String,
    /// The code to give each heir (and to keep: it restores the plan).
    pub code: String,
    pub can_check_in: bool,
    pub can_close: bool,
    pub owner_signatures_left: u64,
}

/// A plan naming this wallet as an heir.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HeldPlanView {
    pub id: String,
    pub label: String,
    /// Each heir's name, and whether it is this wallet.
    pub heirs: Vec<(String, bool)>,
    pub my_share_bps: u32,
    pub balance: u64,
    pub deadline: u64,
    pub deadline_text: String,
    /// Coins past their deadline: anyone may pay the heirs now.
    pub claimable: bool,
    pub period_days: u64,
    pub note: String,
}

/// A stream this wallet pays.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SentStreamView {
    pub id: String,
    pub label: String,
    pub recipient: String,
    pub amount: u64,
    pub count: u32,
    pub period_days: f64,
    pub cancellable: bool,
    /// Payments still on chain, and how many of them are not yet due.
    pub waiting: u32,
    pub not_yet_due: u32,
    pub next_due_text: String,
    pub last_due_text: String,
    /// "funding" | "active" | "ended"
    pub status: String,
    pub note: String,
    /// The code to give the recipient.
    pub code: String,
    pub can_cancel: bool,
}

/// A stream paying this wallet.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HeldStreamView {
    pub id: String,
    pub label: String,
    pub amount: u64,
    pub count: u32,
    pub period_days: f64,
    pub cancellable: bool,
    pub waiting: u32,
    /// Due and not yet collected.
    pub due_now: u32,
    pub next_due_text: String,
    pub last_due_text: String,
    pub auto_collect: bool,
    pub note: String,
}

/// Midwimble's bond rules as they stand, and this wallet's mining key.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BondRulesView {
    /// This wallet's mining key (hex): bonds on it mine from this wallet.
    pub mining_key: String,
    /// The smallest bond midwimble counts now.
    pub min_bond: u64,
    /// What a new bond must hold at midwimble's difficulty now (the minimum
    /// until the price starts following the chain's work).
    pub registration_min: u64,
    pub max_bond: u64,
    /// Midstate blocks of its lock a bond must keep to count.
    pub min_lock_blocks: u64,
    /// The highest lock height midwimble registers now.
    pub horizon: u64,
    /// Midwimble's estimate of midstate's height now.
    pub est_midstate_height: u64,
    /// Registration reads midstate through this app's node RPC.
    pub rpc_on: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdentityView {
    /// This wallet's channel identity: an MSS master public key (hex).
    pub pk: String,
    /// One-time signatures left on the identity key (each off-chain state
    /// costs one; the wallet reserves 8 for closes).
    pub remaining_sigs: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelView {
    pub id: String,
    /// "sender" | "receiver"
    pub role: String,
    /// Counterparty MSS pk (hex).
    pub peer: String,
    pub capacity: u64,
    pub sender_amt: u64,
    pub receiver_amt: u64,
    /// What this wallet could spend/claim from the latest state.
    pub my_balance: u64,
    pub nonce: u32,
    /// Sender-side: latest state acknowledged by the peer.
    pub acked: bool,
    /// In-flight hash-locked payments riding this channel.
    pub htlcs: Vec<HtlcView>,
    pub expiry: u64,
    pub blocks_left: i64,
    pub status: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HtlcView {
    pub hash: String,
    pub amount: u64,
    /// Block height after which the sender can reclaim it.
    pub timeout: u64,
    /// We revealed the preimage and are waiting to be credited.
    pub claiming: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InvoiceView {
    /// Shareable invoice string (`l2inv1:pk:hash:amount:expiry:hints`).
    pub text: String,
    pub hash: String,
    pub amount: u64,
    pub expiry: u64,
    pub hints: Vec<String>,
    /// Amount actually received, once an inbound HTLC was claimed.
    pub paid: Option<u64>,
}

/// Routing-hub settings. A unidirectional channel's capacity is CONSUMED by
/// forwarding — it never refills from return traffic — so a hub is a capacity
/// vendor that must re-fund lanes as they drain.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HubView {
    pub auto_accept: bool,
    pub forward: bool,
    pub jit_open: bool,
    pub jit_capacity: u64,
    pub min_leaves: u64,
    /// Fund a channel when a peer asks over the bus. Sellers need this for
    /// buyers to trade with them instantly.
    pub auto_open_on_request: bool,
    pub max_auto_capacity: u64,
    pub auto_capacity_budget: u64,
}

/// The wallet's Base account, derived from the same recovery phrase at the
/// standard BIP44 path so it also restores in MetaMask.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvmAccountView {
    /// EIP-55 checksummed address.
    pub address: String,
    /// Balance in wei; `None` if the RPC could not be reached.
    pub balance_wei: Option<String>,
    pub chain_id: u64,
    pub rpc_url: String,
    pub contract: String,
    /// Set when the wallet predates EVM key derivation.
    pub missing_key: bool,
    /// USDC can be traded: a `MidstateTokenSwap` is set.
    #[serde(default)]
    pub usdc_ready: bool,
    /// That contract, when set.
    #[serde(default)]
    pub usdc_contract: String,
    /// USDC held, in millionths of a dollar; `None` if it could not be read.
    #[serde(default)]
    pub usdc_balance: Option<String>,
}

/// A resting buy order: ETH escrowed in the contract, waiting for MDS.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BidView {
    pub bid_id: String,
    pub maker: String,
    pub wei: String,
    pub mds_amount: u64,
    /// Wei per MDS unit — the comparable figure across order sizes.
    pub price: f64,
    pub fill_bond: String,
    pub expiry: u64,
    pub reserved: bool,
    pub takeable: bool,
    pub mine: bool,
    /// "ETH" or "USDC": what the Base side pays in. Amounts here are in its
    /// smallest unit (wei, or millionths of a dollar).
    #[serde(default = "eth_symbol")]
    pub asset: String,
}

/// One independently-takeable unit of an ask.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AskUnitView {
    /// Index into the ask's live units, which is what `take_ask` expects.
    pub index: usize,
    pub mds: u64,
    pub wei: String,
}

/// A maker's sell order, announced on midstate.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AskView {
    pub group_id: String,
    pub maker_evm: String,
    pub height: u64,
    pub timeout_height: u64,
    /// Units still unspent on-chain.
    pub live_units: usize,
    pub total_units: usize,
    pub mds_value: u64,
    pub wei: String,
    pub price: f64,
    pub mine: bool,
    /// The still-unsold units, each takeable on its own.
    pub units: Vec<AskUnitView>,
    /// Maker's channel identity, needed to ask them for a lane.
    pub maker_mds_pk: String,
    /// How MDS could reach you from this maker: "direct", "hub", or "none".
    ///
    /// A Spilman channel carries value one way only, so instant settlement
    /// needs a lane pointing FROM the maker TO you. You cannot open that
    /// yourself — hence "none" is answered with a request, not an action.
    pub route: String,
    /// Inbound capacity on the direct lane, when there is one.
    pub route_capacity: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrderBookView {
    pub bids: Vec<BidView>,
    pub asks: Vec<AskView>,
    /// Highest Base block folded into the book.
    pub base_cursor: u64,
    /// Base blocks the book has still to read before it is current.
    #[serde(default)]
    pub behind: u64,
    pub mds_cursor: u64,
    pub last_error: Option<String>,
    /// What the last scan decoded. An empty book with zero events means the
    /// range held no activity; an empty book with events means they were all
    /// closed, and undecoded logs would mean a signature mismatch.
    pub bids_created: usize,
    pub bids_closed: usize,
    pub locks: usize,
    pub claims: usize,
    pub undecoded_logs: usize,
    pub announcements: usize,
    /// Recently completed trades, newest first.
    pub trades: Vec<TradeView>,
}

/// A trade that settled, reconstructed from contract events.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TradeView {
    pub block: u64,
    pub wei: String,
    /// `None` when the MDS side cannot be resolved from what has been scanned.
    pub mds: Option<u64>,
    pub price: Option<f64>,
    /// "sell" — an ask was taken; "buy" — a bid was filled.
    pub kind: String,
    /// "ETH" or "USDC": what the Base side pays in. Amounts here are in its
    /// smallest unit (wei, or millionths of a dollar).
    #[serde(default = "eth_symbol")]
    pub asset: String,
}

/// Where the EVM leg points. Editable so the same build can follow a contract
/// redeploy or a different endpoint without a rebuild.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DexConfigView {
    pub rpc_url: String,
    pub chain_id: u64,
    pub contract: String,
    pub confirmations: u64,
    /// How many Base blocks back to scan on a cold start.
    pub scan_window: u64,
    /// Scan from this exact block instead of the window. 0 = use the window.
    pub start_block: u64,
    /// `MidstateTokenSwap` for USDC; empty: USDC trading off.
    #[serde(default)]
    pub usdc_contract: String,
    /// The token it was deployed for: USDC on Base.
    #[serde(default)]
    pub usdc_token: String,
}

/// One prerequisite for a swap, phrased so it can be acted on.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckView {
    pub label: String,
    pub ok: bool,
    pub detail: String,
    /// What to do about it. Present only when the check fails.
    pub fix: Option<String>,
}

/// Deadlines for both legs of a swap, already reconciled against each other.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimingView {
    pub eth_refund_secs: u64,
    pub eth_deadline: u64,
    pub mds_timeout_height: u64,
    pub mds_deadline_est: u64,
    /// Slack between the two legs after allowing for block-time drift.
    pub margin_secs: u64,
}

/// Everything the guided flow needs to show before anything is signed.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwapQuoteView {
    /// "buy" | "sell"
    pub side: String,
    /// "submarine" | "onchain"
    pub rail: String,
    pub mds_amount: u64,
    pub wei_amount: String,
    /// Estimated gas the Base leg needs, on top of any value sent.
    pub gas_estimate_wei: String,
    pub checks: Vec<CheckView>,
    pub ready: bool,
    /// `None` when the requested timing cannot be made safe.
    pub timings: Option<TimingView>,
    pub timing_error: Option<String>,
    /// Plain-language walkthrough of what will happen, in order. The desktop
    /// client renders its own copy so the explanation is visible before any
    /// terms are entered; this is here for other consumers of the API.
    pub steps: Vec<String>,
}

/// A sell order this wallet published.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MyOrderView {
    pub group_id: String,
    pub mds_amount: u64,
    pub wei_amount: String,
    pub timeout_height: u64,
    pub created_height: u64,
    pub units: usize,
    /// Where the publishing transaction has got to. An order is only real once
    /// its reveal is mined — the covenant outputs and the announcement burns
    /// are both in that reveal, so before it lands there is nothing on-chain
    /// for anyone (including this wallet) to find.
    pub stage: String,
    pub detail: String,
    /// True once the announcement has actually been read back off the chain.
    pub on_chain: bool,
}

/// A live or finished cross-chain swap.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SwapView {
    pub id: String,
    /// "taker" | "maker"
    pub role: String,
    /// Plain-language stage.
    pub phase: String,
    pub detail: String,
    pub mds_value: u64,
    pub wei: String,
    pub counterparty: String,
    pub eth_deadline: u64,
    pub settled: bool,
    /// Base transaction hash for the current step, when there is one.
    pub tx: Option<String>,
}

/// A buy order this wallet has escrowed on Base.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MyBidView {
    pub bid_id: String,
    pub tx: String,
    pub mds_amount: u64,
    pub wei: String,
    pub fill_bond: String,
    pub expiry: u64,
    /// "confirming" until the contract assigns an id, then "open".
    pub status: String,
    pub cancelled: bool,
    /// "ETH" or "USDC": what the Base side pays in. Amounts here are in its
    /// smallest unit (wei, or millionths of a dollar).
    #[serde(default = "eth_symbol")]
    pub asset: String,
}

/// A hub heard advertising itself on the chat bus.
///
/// Everything except `connected` is the hub's own claim about itself. Treat it
/// as a lead worth trying, not a measurement.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HubAdView {
    pub pk: String,
    pub outbound: u64,
    pub min_capacity: u64,
    pub hop_fee: u64,
    /// Midstate height it was last heard at.
    pub heard: u64,
    /// Whether we already have a channel to it — this part we know.
    pub connected: bool,
    /// Blocks of backing burned for the hub's key (MSB-1): what its claims
    /// cost it. Hubs are listed most-backed first.
    #[serde(default)]
    pub backing: f64,
}

// ── MDS <-> MDW ─────────────────────────────────────────────────────────────

/// The embedded midwimble node, in brief (the ribbon, the Dashboard).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbNodeView {
    pub height: u64,
    pub peers: usize,
    /// Downloading a heavier chain: its tip is about to change.
    pub syncing: bool,
    /// The node's block explorer on this machine (`http://127.0.0.1:…/`),
    /// when it is being served.
    #[serde(default)]
    pub explorer: Option<String>,
}

/// The embedded midwimble node in full, for the Node tab.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbNodeInfo {
    pub height: u64,
    /// Unix time of the tip block.
    pub tip_timestamp: u64,
    pub header_hash: String,
    /// Running hash over every applied block.
    pub midstate: String,
    /// Cumulative work (u128, as a decimal string).
    pub depth: String,
    /// Leading zero bits of the next block's target.
    pub difficulty_bits: u32,
    /// The next block's reward, in midwimble units.
    pub block_reward: u64,
    /// MDW minted so far, in midwimble units.
    pub supply: u64,
    pub utxo_count: usize,
    /// Mining bonds registered and still able to sign.
    pub bonds: usize,
    pub mempool: usize,
    pub syncing: bool,
    pub peer_id: String,
    pub peers: Vec<MwbPeerView>,
    pub data_dir: String,
    pub p2p_port: u16,
    pub explorer: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbPeerView {
    pub id: String,
    pub addr: String,
    /// This node dialled it (rather than it dialling us).
    pub outbound: bool,
}

/// The MDW account. Amounts are midwimble units (10^-8 MDW).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MwbAccountView {
    /// Whether this wallet has an MDW account (wallets made before it
    /// existed get one by re-entering their recovery phrase).
    pub enabled: bool,
    /// Stealth address, as midwimble's wallets print it.
    pub address: Option<String>,
    pub spendable: u64,
    pub immature: u64,
    /// Set aside for a payment waiting for a block, or locked in a swap.
    pub reserved: u64,
    /// Next midwimble height the account will scan.
    pub scanned: u64,
    /// `None` when no midwimble node is running.
    pub node: Option<MwbNodeView>,
    /// Unspent coins, whatever holds them.
    #[serde(default)]
    pub coins: usize,
    /// Values of the coins a payment may spend now, largest first: what
    /// `mwb_account::send_fee` and `max_send` price a send from.
    #[serde(default)]
    pub spendable_coins: Vec<u64>,
    /// How many bundles a migration of the eligible coins would take: one
    /// burn-and-mint pair each, one block each. `0` when nothing is eligible.
    #[serde(default)]
    pub migrate_bundles: usize,
    /// What those bundles move in all.
    #[serde(default)]
    pub migrate_total: u64,
    /// Spendable coins over every cap the schedule reaches, and what they hold. A
    /// legacy output is burned whole and, from `H_PQ`, no legacy change is
    /// allowed, so these cannot be migrated at any height.
    #[serde(default)]
    pub stuck_coins: usize,
    #[serde(default)]
    pub stuck: u64,
    /// Spendable coins that are over the cap today and inside the one the raise
    /// brings, and what they hold: not stuck, just early.
    #[serde(default)]
    pub waiting_coins: usize,
    #[serde(default)]
    pub waiting: u64,
    /// The burn cap of the next block, in base units, so the UI never hardcodes
    /// 100 MDW.
    #[serde(default)]
    pub migration_cap: u64,
    /// The cap the raise brings, or `0` once it has passed. With
    /// [`crate::H_BURN_CAP_RAISE`] it lets the UI say when a waiting coin moves.
    #[serde(default)]
    pub migration_cap_next: u64,
}

/// One entry of the MDW account's history.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbHistoryView {
    /// Incoming: "received" | "mined" | "swap" (bought in a swap) |
    /// "refund" (a swap lock of ours, back). Outgoing: "sent" |
    /// "swap lock" (put into a swap).
    pub kind: String,
    /// What arrived, or what was paid (the fee apart).
    pub amount: u64,
    pub fee: u64,
    pub incoming: bool,
    /// Its block, once it has one (for a failed payment, the block that
    /// spent its coins some other way).
    pub height: Option<u64>,
    /// Unix seconds: the block's time for a coin, when it was made for a
    /// payment (0 when not known).
    pub time: u64,
    /// "pending" | "confirmed" | "failed" | "maturing"
    pub status: String,
    /// In a block: how many blocks from its own to the tip counted in full
    /// in midwimble's fork choice, its own included. Only those take bonds
    /// to undo: an over-cap block adds next to nothing, and a run of them is
    /// replaced by one full-weight block. `None` before it has a block, and
    /// for one deeper than any reorganisation the node makes.
    #[serde(default)]
    pub full_weight_confirmations: Option<u64>,
    /// Who a send paid.
    pub to: Option<String>,
    /// An incoming coin's commitment: its page in the explorer.
    pub output: Option<String>,
    /// A payment's kernel excess: its page in the explorer.
    pub kernel: Option<String>,
    pub swap: Option<String>,
}

/// An unspent coin of the MDW account.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbCoinView {
    pub commitment: String,
    pub value: u64,
    pub height: u64,
    /// Unix seconds (0 when not known).
    pub time: u64,
    pub coinbase: bool,
    /// "spendable" | "maturing" | "payment" (a payment waiting for a block
    /// spends it) | "swap" (set aside for a swap's lock)
    pub status: String,
    /// Where a mined coin becomes spendable.
    pub matures_at: Option<u64>,
}

/// An order heard on the chat bus (or one of ours).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbBookEntryView {
    pub order_id: String,
    /// "sell_mds": the maker sells MDS for MDW; "sell_mdw": the reverse.
    pub side: String,
    pub mds_amount: u64,
    pub mdw_amount: u64,
    /// Midstate height after which it no longer stands.
    pub expires: u64,
    /// Midstate height it was last heard at.
    pub heard: u64,
    pub mine: bool,
    /// The maker's name: shown only when the claim was signed by the spend
    /// key of the MDW address the name's `mdw` record gives.
    #[serde(default)]
    pub seller_name: String,
    /// Blocks of MSB-1 backing behind that name.
    #[serde(default)]
    pub seller_backing: f64,
}

/// An order this wallet made.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbOrderView {
    pub order_id: String,
    pub side: String,
    pub mds_amount: u64,
    pub mdw_amount: u64,
    pub expires: u64,
    /// "open" | "taken" | "filled" | "cancelled" | "expired"
    pub status: String,
    pub swap: Option<String>,
}

/// A swap this wallet is in, or was.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MwbSwapView {
    pub id: String,
    /// "maker" | "taker"
    pub role: String,
    pub side: String,
    pub mds_amount: u64,
    pub mdw_amount: u64,
    /// "negotiating" | "waiting" | "locking" | "locked" | "claiming" |
    /// "refunding" | "done" | "refunded" | "failed"
    pub phase: String,
    /// Where it stands, in a sentence.
    pub note: String,
    pub settled: bool,
    /// "MDS" or "MDW": what this side gives, and gets.
    pub gives: String,
    pub gets: String,
    /// Refund heights: the reveal leg's and the follow leg's, each on its
    /// own chain ("midwimble" or "midstate").
    pub reveal_height: u64,
    pub reveal_chain: String,
    pub follow_height: u64,
    pub follow_chain: String,
    /// Unix seconds.
    pub created: u64,
    pub updated: u64,
}

// ── MDS <-> ETH on Base ─────────────────────────────────────────────────────

/// A sell order heard on the bus (or one of ours).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EthAdvertView {
    pub order_id: String,
    /// The seller's Base account, checksummed.
    pub seller: String,
    /// MDS (units) for sale now.
    pub mds: u64,
    pub min: u64,
    /// Wei per 2^30 units.
    pub wei_per_gmds: String,
    pub expires: u64,
    pub mine: bool,
    /// The seller's name, shown only when the seller's account signed the
    /// claim and the name's `evm` record is that account. Empty otherwise.
    #[serde(default)]
    pub seller_name: String,
    /// Blocks of backing (MSB-1) burned for the seller's account and its
    /// verified name, together.
    #[serde(default)]
    pub seller_backing: f64,
    /// "ETH" or "USDC": what the Base side pays in. Amounts here are in its
    /// smallest unit (wei, or millionths of a dollar).
    #[serde(default = "eth_symbol")]
    pub asset: String,
}

fn eth_symbol() -> String {
    "ETH".into()
}

/// One of our sell orders.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EthOrderView {
    pub id: String,
    /// Still for sale.
    pub mds: u64,
    pub sold: u64,
    pub min: u64,
    pub wei_per_gmds: String,
    pub expires: u64,
    /// "open", "cancelled", "filled" or "expired".
    pub status: String,
    /// Sales of this order still under way.
    pub running: usize,
    /// "ETH" or "USDC": what the Base side pays in. Amounts here are in its
    /// smallest unit (wei, or millionths of a dollar).
    #[serde(default = "eth_symbol")]
    pub asset: String,
}

/// A trade this wallet is in, or was.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EthSwapView {
    pub id: String,
    /// "buy" (we buy MDS from a sell order), "sell" (our sell order was
    /// taken), "fill" (we sell into a buy order), "bid" (our buy order was
    /// filled).
    pub kind: String,
    pub phase: String,
    /// MDS we get or give.
    pub mds: u64,
    pub wei: String,
    /// Plain-language state, or why it ended.
    pub note: String,
    pub settled: bool,
    /// Who we trade with on Base, when known.
    pub counterparty: String,
    /// Their name, when their account signed the claim and the name's `evm`
    /// record is that account.
    #[serde(default)]
    pub counterparty_name: String,
    /// Unix time our ETH may be refunded (buys), or the reservation ends (fills).
    pub eth_deadline: u64,
    /// Midstate height the MDS lock may be taken back from.
    pub timeout: u64,
    /// Our latest Base transaction, for Basescan.
    pub base_tx: Option<String>,
    pub created: u64,
    pub updated: u64,
    /// "ETH" or "USDC": what the Base side pays in. Amounts here are in its
    /// smallest unit (wei, or millionths of a dollar).
    #[serde(default = "eth_symbol")]
    pub asset: String,
}

/// The ETH market as this wallet sees it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EthMarketView {
    /// Sell orders on the bus, cheapest first.
    pub sells: Vec<EthAdvertView>,
    pub orders: Vec<EthOrderView>,
    pub swaps: Vec<EthSwapView>,
    /// Midstate's tip, for expiries.
    pub tip: u64,
    /// The last time Base could not be read, and why.
    pub base_error: Option<String>,
}


// ── Burns (MSB-1) ───────────────────────────────────────────────────────────

/// What something has had burned to back it (MSB-1), now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BackingView {
    /// name, key, evm, pool, hub, notary or notary-sha256.
    pub purpose: String,
    /// The name, the 0x account, or hex.
    pub subject: String,
    /// Blocks of backing now: each burn weighs what it cost in block rewards,
    /// halving every year since.
    pub blocks: f64,
    /// "1.5 days of issuance".
    pub text: String,
    /// "backed", "well backed" or "strongly backed"; empty below an hour of
    /// issuance.
    pub tier: String,
    /// Units burned for it, all told, and in how many burns.
    pub total: u64,
    pub count: u64,
    pub first: u64,
    pub last: u64,
    pub label: String,
}

/// A burn to make.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BurnRequest {
    pub purpose: String,
    /// The name, key, address, 0x account or document hash.
    pub subject: String,
    /// Up to 43 bytes, kept on chain with the burn.
    pub label: String,
    /// Units to burn. Zero only for a notarization: the fee alone.
    pub units: u64,
}

/// A recent MSB-1 burn on the chain.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RecentBurnView {
    pub height: u64,
    pub time: u64,
    pub purpose: String,
    pub subject: String,
    pub value: u64,
    /// Blocks it weighed when made.
    pub blocks: f64,
    pub label: String,
}

/// The Burns page: what this wallet's names and account have behind them,
/// and what the chain burns against what it issues.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BurnsView {
    pub tip: u64,
    /// One block's reward now: what a block of backing costs, in units.
    pub reward: u64,
    /// The node's burn index is current.
    pub ready: bool,
    /// Why not, when it is not.
    pub note: String,
    /// This wallet's names and Base account, with what backs each.
    pub mine: Vec<BackingView>,
    /// The last 365 days: issued, and burned (names, backing, the rest).
    pub issued: u64,
    pub burned: u64,
    pub names_burned: u64,
    pub backing_burned: u64,
    pub other_burned: u64,
    /// The halving year under way (1 from genesis), so far.
    pub year: u64,
    pub year_issued: u64,
    pub year_burned: u64,
    /// All the backing anyone holds, in blocks, and the share of each year's
    /// issuance keeping it up burns.
    pub held: f64,
    pub upkeep_share: f64,
    /// The most-backed names, pools and hubs.
    pub top_names: Vec<BackingView>,
    pub top_pools: Vec<BackingView>,
    pub top_hubs: Vec<BackingView>,
    pub recent: Vec<RecentBurnView>,
}

/// A document's notarizations: every burn made for its hash.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NotaryView {
    /// The hash looked up (hex).
    pub hash: String,
    /// Oldest first: the first is when the document is known to have existed.
    pub marks: Vec<NotaryMark>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NotaryMark {
    /// notary (BLAKE3) or notary-sha256.
    pub purpose: String,
    pub height: u64,
    pub time: u64,
    pub value: u64,
    pub label: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The PQ balance view crosses the bridge as JSON, and a client built before
    /// `pending_txs` existed still reads it.
    #[test]
    fn the_pq_balance_view_round_trips_and_stays_compatible() {
        let view = PqBalance {
            address: "mwpq1abc".into(),
            confirmed: 500_000,
            coin_count: 2,
            scanned_height: 41,
            tip: 40,
            mempool_txs: 3,
            pending_txs: 1,
            pending_out: 250_000,
            migrating: 75_000,
            max_single_send: 500_000,
            error: None,
        };
        let json = serde_json::to_string(&view).expect("serialize");
        let back: PqBalance = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.address, view.address);
        assert_eq!(back.confirmed, view.confirmed);
        assert_eq!(back.pending_txs, 1);
        assert_eq!(back.pending_out, 250_000);
        assert_eq!(back.migrating, 75_000);
        assert_eq!(back.error, None);

        // A payload from a build without the field.
        let older = serde_json::json!({
            "address": "mwpq1abc",
            "confirmed": 500_000,
            "coin_count": 2,
            "scanned_height": 41,
            "tip": 40,
            "mempool_txs": 3,
            "error": null
        });
        let back: PqBalance = serde_json::from_value(older).expect("an older client's view loads");
        assert_eq!(back.pending_txs, 0, "absent means none");
        assert_eq!(back.pending_out, 0);
        assert_eq!(back.migrating, 0);
    }
}
