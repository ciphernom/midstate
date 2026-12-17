//! The walletd actor. One task owns the open `Wallet`; everything else —
//! Tauri commands, monitors, the scan tick — talks to it via messages.

use crate::api::*;
use crate::base::{BaseClient, ChainConfig};
use crate::channels::{self, ChanStatus, ChannelBook, ChannelRecord, PendingOpen, Role};
use crate::dex::OrderBook;
use crate::ledger::{Ledger, SendRecord};
use crate::bond::{self, BondBook, BondRecord, OwnerKind};
use crate::restore::{self, PassEnd, RestoreScan};
use crate::swap::{self, Rail, Side};
use crate::swapbook::{Phase, Swap, SwapBook};
use crate::sendplan::{self, SendPlan};
use midstate::core::channel as qb;
use anyhow::{anyhow, bail, ensure, Context, Result};
use midstate::core::encode_address_with_checksum;
use midstate::node::NodeHandle;
use midstate::wallet::Wallet;
use midstate::core::Transaction;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, mpsc, oneshot};

#[path = "service_mwb.rs"]
mod mwb_glue;
#[path = "service_eth.rs"]
mod eth_glue;
use mwb_glue::MwbLive;
#[path = "service_mining.rs"]
mod mining_glue;
#[path = "service_rental.rs"]
mod rental_glue;
#[path = "service_plans.rs"]
mod plans_glue;
#[path = "service_co_bond.rs"]
mod co_bond_glue;
#[path = "service_names.rs"]
mod names_glue;
#[path = "service_identity.rs"]
mod ident_glue;
#[path = "service_burns.rs"]
mod burns_glue;
#[path = "service_bonded.rs"]
mod bonded_glue;

const TICK: Duration = Duration::from_secs(2);

/// How long one step of the actor may take before the log says so.
const SLOW_STEP: Duration = Duration::from_secs(2);

/// Log a step that held the actor past [`SLOW_STEP`]: everything else waited
/// behind it, the interface's requests included. A user who says the wallet
/// froze can then send a log that says where.
fn note_slow(step: &str, since: Instant) {
    let took = since.elapsed();
    if took >= SLOW_STEP {
        tracing::warn!("walletd: {step} took {:.1}s; requests waited behind it", took.as_secs_f64());
    }
}

/// Log a request that waited ten seconds or more for its answer, at most one
/// line every ten seconds.
fn note_slow_reply(what: &str, asked: Instant) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let waited = asked.elapsed();
    if waited < Duration::from_secs(10) {
        return;
    }
    let now = now_secs();
    let last = LAST.load(Relaxed);
    if now >= last + 10 && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok() {
        tracing::warn!("walletd: a {what} request waited {:.0}s for its answer", waited.as_secs_f64());
    }
}

/// How long a commit monitor waits for the commitment to enter chain state
/// before declaring the send stalled (user can retry; pending is preserved).
const COMMIT_PATIENCE: Duration = Duration::from_secs(15 * 60);
/// Blocks scanned per tick during catch-up rescans (keeps the actor responsive).
const SCAN_CHUNK: u64 = 2_000;
/// MSS leaf fast-forward margin when the chain has seen more signatures than
/// the local wallet (mirrors the CLI's STRICT SAFETY check).
const MSS_SAFETY_MARGIN: u64 = 20;
/// MSS tree height for new receive addresses: 2^10 = 1024 signatures.
const DEFAULT_MSS_HEIGHT: u32 = 10;

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

// ── Commands ────────────────────────────────────────────────────────────────

enum Cmd {
    Status(oneshot::Sender<WalletStatus>),
    Create { password: String, phrase: String, resp: oneshot::Sender<Result<()>> },
    NewPhrase(oneshot::Sender<Result<String>>),
    CheckPhrase { phrase: String, resp: oneshot::Sender<Result<String>> },
    VerifyPhrase { phrase: String, resp: oneshot::Sender<Result<bool>> },
    Restore { password: String, phrase: String, resp: oneshot::Sender<Result<()>> },
    Unlock { password: String, resp: oneshot::Sender<Result<()>> },
    Lock(oneshot::Sender<Result<()>>),
    NewAddress { mss: bool, label: Option<String>, resp: oneshot::Sender<Result<AddressInfo>> },
    Addresses(oneshot::Sender<Result<Vec<AddressInfo>>>),
    Balance(oneshot::Sender<Result<Balance>>),
    PqAddress(oneshot::Sender<Result<String>>),
    PqBalance(oneshot::Sender<Result<crate::api::PqBalance>>),
    PqSend {
        to: String,
        amount: u64,
        fee: u64,
        resp: oneshot::Sender<Result<[u8; 32]>>,
    },
    PqMigrate(oneshot::Sender<Result<MigrationReport>>),
    /// Merge this wallet's PQ coins pairwise so a single transaction can spend
    /// more than two of them.
    PqConsolidate(oneshot::Sender<Result<ConsolidationReport>>),
    /// Resolve a PQ destination: an `mwpq1…` address, or a `.mds` name checked
    /// against the address text a payer was handed.
    PqResolve {
        to: String,
        address: String,
        resp: oneshot::Sender<Result<crate::api::PqTarget>>,
    },
    Coins(oneshot::Sender<Result<Vec<CoinView>>>),
    History(oneshot::Sender<Result<Vec<HistoryView>>>),
    Sends(oneshot::Sender<Vec<SendProgress>>),
    Send { to: String, amount: u64, private: bool, resp: oneshot::Sender<Result<String>> },
    RetrySend { id: String, resp: oneshot::Sender<Result<()>> },
    /// `Some(address)` when `addr` is a name.
    ValidateAddress { addr: String, resp: oneshot::Sender<Result<Option<String>>> },
    RegisterName { name: String, years: u64, resp: oneshot::Sender<Result<String>> },
    NameAct { name: String, act: NameAction, resp: oneshot::Sender<Result<()>> },
    TakeName { name: String, rent: bool, resp: oneshot::Sender<Result<String>> },
    FindName { name: String, years: u64, resp: oneshot::Sender<Result<NameCard>> },
    Burn { req: BurnRequest, resp: oneshot::Sender<Result<String>> },
    Burns { resp: oneshot::Sender<Result<BurnsView>> },
    Backing { purpose: String, subject: String, resp: oneshot::Sender<Result<Option<BackingView>>> },
    Notary { hash: String, resp: oneshot::Sender<Result<NotaryView>> },
    SetInboxBar { bar: Option<f64>, resp: oneshot::Sender<Result<()>> },
    NameMarket { resp: oneshot::Sender<Result<Vec<MarketView>>> },
    NameDeals { resp: oneshot::Sender<Result<Vec<SoldView>>> },
    WatchName { name: String, years: u64, max_price: Option<u64>, resp: oneshot::Sender<Result<()>> },
    UnwatchName { name: String, resp: oneshot::Sender<Result<()>> },
    Names(oneshot::Sender<Vec<NameView>>),
    SyncStatus(oneshot::Sender<SyncStatus>),
    NodeInfo(oneshot::Sender<NodeInfo>),
    MiningStatus(oneshot::Sender<MiningView>),
    StartMining { threads: usize, backend: MinerBackend, pool_url: String, resp: oneshot::Sender<Result<()>> },
    StopMining { resp: oneshot::Sender<Result<()>> },
    RescanFrom { height: u64, resp: oneshot::Sender<Result<()>> },
    Consolidate { address: String, resp: oneshot::Sender<Result<String>> },
    Defrag { max_inputs: usize, resp: oneshot::Sender<Result<String>> },
    AbandonSend { id: String, resp: oneshot::Sender<Result<()>> },
    AbandonAddress { address: String, resp: oneshot::Sender<Result<usize>> },
    ImportCoin { seed: String, value: u64, salt: String, label: Option<String>, resp: oneshot::Sender<Result<String>> },
    ExportCoin { id: String, resp: oneshot::Sender<Result<CoinExport>> },
    ChatSend { text: String, resp: oneshot::Sender<Result<()>> },
    ChatHistory(oneshot::Sender<Vec<ChatView>>),
    /// A sealed message to a name (`service_identity`).
    SealedSend { to: String, text: String, resp: oneshot::Sender<Result<()>> },
    /// A reply within a sealed conversation, by its session id.
    SealedReply { id: String, text: String, resp: oneshot::Sender<Result<()>> },
    SealedRead { id: String, resp: oneshot::Sender<Result<()>> },
    SealedAccept { id: String, resp: oneshot::Sender<Result<()>> },
    SealedDelete { id: String, resp: oneshot::Sender<Result<()>> },
    /// Block whoever is on the other side; the name blocked, if any.
    SealedBlock { id: String, resp: oneshot::Sender<Result<Option<String>>> },
    SealedUnblock { name: String, resp: oneshot::Sender<Result<()>> },
    SetDropAnonymous { on: bool, resp: oneshot::Sender<Result<()>> },
    /// A conversation's timer, in seconds (0: none).
    SealedTimer { id: String, ttl: u32, resp: oneshot::Sender<Result<()>> },
    /// Drop what waits for a name's key.
    SealedCancel { to: String, resp: oneshot::Sender<Result<()>> },
    /// Drop what in a conversation still waits on its stamp.
    SealedUnsend { id: String, resp: oneshot::Sender<Result<()>> },
    /// What strangers' sealed messages must pay, in stamp bits; the names
    /// whose records change.
    SetPostage { bits: u32, resp: oneshot::Sender<Result<Vec<String>>> },
    Conversations(oneshot::Sender<Vec<ConversationView>>),
    NameTargets(oneshot::Sender<Vec<PayTargetView>>),
    ChatDict(oneshot::Sender<Vec<String>>),
    ChannelIdentity(oneshot::Sender<Result<IdentityView>>),
    Channels(oneshot::Sender<Vec<ChannelView>>),
    ChannelOpen { peer: String, amount: u64, lifetime: u64, resp: oneshot::Sender<Result<String>> },
    ChannelPay { id: String, amount: u64, resp: oneshot::Sender<Result<()>> },
    ChannelClose { id: String, resp: oneshot::Sender<Result<()>> },
    ChannelRefund { id: String, resp: oneshot::Sender<Result<()>> },
    CreateInvoice { amount: u64, resp: oneshot::Sender<Result<InvoiceView>> },
    PayInvoice { text: String, resp: oneshot::Sender<Result<()>> },
    RequestInvoice { payee: String, amount: u64, resp: oneshot::Sender<Result<()>> },
    Invoices(oneshot::Sender<Vec<InvoiceView>>),
    GetHub(oneshot::Sender<HubView>),
    SetHub { cfg: HubView, resp: oneshot::Sender<Result<()>> },
    RotateIdentity(oneshot::Sender<Result<String>>),
    RequestAddress { peer: String, resp: oneshot::Sender<Result<()>> },
    RepairHistory(oneshot::Sender<Result<String>>),
    RequestChannel { peer: String, capacity: u64, resp: oneshot::Sender<Result<()>> },
    Hubs(oneshot::Sender<Vec<HubAdView>>),
    /// `asset`: "ETH" or "USDC"; the price is in its smallest unit.
    EthSell { asset: String, mds: u64, wei_per_gmds: String, min: u64, life: u64, resp: oneshot::Sender<Result<String>> },
    EthCancelSell { id: String, resp: oneshot::Sender<Result<()>> },
    EthBuy { order_id: String, mds: u64, resp: oneshot::Sender<Result<String>> },
    EthFillBid { bid_id: String, resp: oneshot::Sender<Result<String>> },
    EthMarket(oneshot::Sender<EthMarketView>),
    MyOrders(oneshot::Sender<Vec<MyOrderView>>),
    ReclaimOrder { group_id: String, resp: oneshot::Sender<Result<String>> },
    PlaceBid {
        asset: String,
        mds_amount: u64,
        wei: String,
        ttl_secs: u64,
        fill_bond: String,
        resp: oneshot::Sender<Result<String>>,
    },
    CancelBid { bid_id: String, resp: oneshot::Sender<Result<String>> },
    MyBids(oneshot::Sender<Vec<MyBidView>>),
    Swaps(oneshot::Sender<Vec<SwapView>>),
    SwapQuote {
        side: String,
        rail: String,
        mds_amount: u64,
        wei_amount: String,
        peer_mds_pk: String,
        eth_refund_secs: u64,
        resp: oneshot::Sender<Result<SwapQuoteView>>,
    },
    EvmAccount(oneshot::Sender<EvmAccountView>),
    OrderBook(oneshot::Sender<OrderBookView>),
    SyncOrderBook(oneshot::Sender<Result<()>>),
    GetDexConfig(oneshot::Sender<DexConfigView>),
    SetDexConfig { cfg: DexConfigView, resp: oneshot::Sender<Result<()>> },
    Bonds(oneshot::Sender<Result<Vec<BondView>>>),
    CreateBond {
        mining_key: String,
        value: u64,
        until: u64,
        label: String,
        pool: Option<String>,
        resp: oneshot::Sender<Result<String>>,
    },
    Unbond { id: String, resp: oneshot::Sender<Result<String>> },
    ImportBond { text: String, label: String, resp: oneshot::Sender<Result<String>> },
    RemoveBond { id: String, resp: oneshot::Sender<Result<()>> },
    MwbAccount(oneshot::Sender<MwbAccountView>),
    MwbEnable { phrase: String, resp: oneshot::Sender<Result<()>> },
    MwbSend { to: String, amount: u64, resp: oneshot::Sender<Result<String>> },
    MwbBook(oneshot::Sender<Vec<MwbBookEntryView>>),
    MwbPlaceOrder { side: String, mds_amount: u64, mdw_amount: u64, lifetime_blocks: u64, resp: oneshot::Sender<Result<String>> },
    MwbCancelOrder { id: String, resp: oneshot::Sender<Result<()>> },
    MwbOrders(oneshot::Sender<Vec<MwbOrderView>>),
    MwbTake { order_id: String, resp: oneshot::Sender<Result<String>> },
    MwbSwaps(oneshot::Sender<Vec<MwbSwapView>>),
    MwbNodeInfo(oneshot::Sender<Option<MwbNodeInfo>>),
    MwbHistory(oneshot::Sender<Vec<MwbHistoryView>>),
    MwbCoins(oneshot::Sender<Vec<MwbCoinView>>),
    MwbRescan { from: u64, resp: oneshot::Sender<Result<()>> },
    RegisterBond { id: String, resp: oneshot::Sender<Result<String>> },
    BondRules(oneshot::Sender<BondRulesView>),
    /// Bonded proof of work on Midstate (`service_bonded`).
    BondedPow(oneshot::Sender<Result<BondedPowView>>),
    CreateMiningKey(oneshot::Sender<Result<()>>),
    MidstateRegister { id: String, target: DelegateTarget, resp: oneshot::Sender<Result<String>> },
    MidstateDelegate { id: String, target: DelegateTarget, resp: oneshot::Sender<Result<String>> },
    CoBondFile { id: String, resp: oneshot::Sender<Result<String>> },
    Rentals(oneshot::Sender<Result<RentalsView>>),
    PostOffer { days: u64, rent: u64, resp: oneshot::Sender<Result<String>> },
    CancelOffer { id: String, resp: oneshot::Sender<Result<String>> },
    TakeOffer { id: String, resp: oneshot::Sender<Result<String>> },
    Plans(oneshot::Sender<Result<crate::api::PlansView>>),
    PayeeCode { name: String, resp: oneshot::Sender<Result<String>> },
    CreatePlan { label: String, heirs: Vec<(String, u32)>, period_days: u64, amount: u64, resp: oneshot::Sender<Result<String>> },
    CheckIn { id: String, resp: oneshot::Sender<Result<String>> },
    ClosePlan { id: String, resp: oneshot::Sender<Result<String>> },
    ClaimPlan { id: String, resp: oneshot::Sender<Result<String>> },
    ImportPlanCode { code: String, label: String, resp: oneshot::Sender<Result<String>> },
    CreateStream { label: String, payee: String, amount: u64, period_blocks: u64, count: u32, delay_blocks: u64, cancellable: bool, resp: oneshot::Sender<Result<String>> },
    CancelStream { id: String, resp: oneshot::Sender<Result<String>> },
    CollectStream { id: String, resp: oneshot::Sender<Result<String>> },
    AutoCollect { id: String, on: bool, resp: oneshot::Sender<Result<()>> },
    SweepPayouts(oneshot::Sender<Result<String>>),
    Internal(Internal),
}

/// Messages from background monitors back into the actor.
enum Internal {
    TryReveal([u8; 32]),
    CommitStalled([u8; 32]),
    RevealConfirmed([u8; 32]),
    Tick,
    /// A pool answered about a co-bond (`co_bond_glue`).
    PoolReply { id: [u8; 32], reply: co_bond_glue::PoolReply },
    /// Payments made to a plan's addresses before this wallet took the plan
    /// in, found by a look back over the chain (`plans_glue`).
    PlanGifts { id: String, coins: Vec<midstate::node::ScannedCoin> },
    /// A sealed message's stamp is done (`ident_glue`, `crate::stamper`).
    Stamped { job: u64, bits: u32, nonce: u64 },
}

impl Cmd {
    /// For the log, when handling it is slow. Requests are named where they
    /// are asked (`ask!`), so they are only "a request" here.
    fn label(&self) -> &'static str {
        match self {
            Cmd::Internal(Internal::TryReveal(_)) => "revealing a send",
            Cmd::Internal(Internal::CommitStalled(_)) => "a stalled commit",
            Cmd::Internal(Internal::RevealConfirmed(_)) => "a confirmed send",
            Cmd::Internal(Internal::Tick) => "the tick",
            Cmd::Internal(Internal::PoolReply { .. }) => "a pool's reply",
            Cmd::Internal(Internal::PlanGifts { .. }) => "payments to a plan",
            Cmd::Internal(Internal::Stamped { .. }) => "a stamped message",
            _ => "a request",
        }
    }
}

// ── Public handle ───────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct WalletdHandle {
    tx: mpsc::Sender<Cmd>,
    events: broadcast::Sender<WalletEvent>,
}

macro_rules! ask {
    ($self:ident, $variant:ident { $($f:ident : $v:expr),* }) => {{
        let (resp, rx) = oneshot::channel();
        let asked = Instant::now();
        $self.tx.send(Cmd::$variant { $($f: $v,)* resp }).await
            .map_err(|_| anyhow!("wallet service is not running"))?;
        let answer = rx.await.map_err(|_| anyhow!("wallet service dropped the request"))?;
        note_slow_reply(stringify!($variant), asked);
        answer
    }};
    ($self:ident, $variant:ident) => {{
        let (resp, rx) = oneshot::channel();
        let asked = Instant::now();
        $self.tx.send(Cmd::$variant(resp)).await
            .map_err(|_| anyhow!("wallet service is not running"))?;
        let answer = rx.await.map_err(|_| anyhow!("wallet service dropped the request"))?;
        note_slow_reply(stringify!($variant), asked);
        answer
    }};
}

impl WalletdHandle {
    pub fn subscribe(&self) -> broadcast::Receiver<WalletEvent> {
        self.events.subscribe()
    }
    pub async fn status(&self) -> Result<WalletStatus> {
        Ok(ask!(self, Status))
    }
    pub async fn create(&self, password: String, phrase: String) -> Result<()> {
        ask!(self, Create { password: password, phrase: phrase })
    }
    /// Mint a fresh BIP39 phrase. Nothing is written to disk — the wallet is
    /// only created once the user has confirmed the phrase and set a password.
    pub async fn new_phrase(&self) -> Result<String> {
        ask!(self, NewPhrase)
    }
    /// Validate a user-supplied phrase, echoing it back on success.
    pub async fn check_phrase(&self, phrase: String) -> Result<String> {
        ask!(self, CheckPhrase { phrase: phrase })
    }
    /// Does this phrase actually belong to the open wallet? Lets someone
    /// prove their written backup is correct without the wallet ever being
    /// able to reveal the words.
    pub async fn verify_phrase(&self, phrase: String) -> Result<bool> {
        ask!(self, VerifyPhrase { phrase: phrase })
    }
    pub async fn restore(&self, password: String, phrase: String) -> Result<()> {
        ask!(self, Restore { password: password, phrase: phrase })
    }
    pub async fn unlock(&self, password: String) -> Result<()> {
        ask!(self, Unlock { password: password })
    }
    pub async fn lock(&self) -> Result<()> {
        ask!(self, Lock)
    }
    pub async fn new_address(&self, mss: bool, label: Option<String>) -> Result<AddressInfo> {
        ask!(self, NewAddress { mss: mss, label: label })
    }
    pub async fn addresses(&self) -> Result<Vec<AddressInfo>> {
        ask!(self, Addresses)
    }
    pub async fn balance(&self) -> Result<Balance> {
        ask!(self, Balance)
    }
    /// The wallet's post-quantum receive address (`mwpq1…`).
    pub async fn pq_address(&self) -> Result<String> {
        ask!(self, PqAddress)
    }
    /// What the PQ half of this wallet holds, and how far it has synced.
    pub async fn pq_balance(&self) -> Result<crate::api::PqBalance> {
        ask!(self, PqBalance)
    }
    /// Sends PQ value: builds a `LactTx` transfer from this wallet's own PQ
    /// coins and hands it to the node.
    pub async fn pq_send(&self, to: String, amount: u64, fee: u64) -> Result<[u8; 32]> {
        ask!(self, PqSend { to: to, amount: amount, fee: fee })
    }
    /// Resolves a PQ destination without sending: an `mwpq1…` address typed as
    /// it is, or a `.mds` name, whose records carry a commitment to its PQ
    /// address rather than the address itself. `address` is the text the payer
    /// has from the holder; it must hash to the name's commitment.
    pub async fn pq_resolve(&self, to: String, address: String) -> Result<crate::api::PqTarget> {
        ask!(self, PqResolve { to: to, address: address })
    }
    /// Migrates this wallet's spendable legacy coins into its own PQ address.
    ///
    /// Sweeps whole coins with no legacy change, so the same call works before
    /// and after `H_PQ`. A block may burn at most [`crate::migration_cap`] of its
    /// own height, so the coins are packed into bundles of at most that and each
    /// bundle goes out as its own burn-and-mint pair. Resolves with the mint id
    /// of every bundle, which is what the PQ pending list then tracks.
    pub async fn pq_migrate(&self) -> Result<MigrationReport> {
        ask!(self, PqMigrate)
    }
    /// Merges this wallet's PQ coins pairwise, four merges per round, so a
    /// balance spread over many coins can be spent by one transaction.
    ///
    /// Each merge is a `2-in / 1-out` transfer at `fee = 0` paying the merged
    /// coin back to this wallet's own `mwpq1…` address. Coins a pending
    /// transaction already spends are skipped, so a second round cannot build a
    /// conflicting spend. Resolves with the transaction id of every merge.
    pub async fn pq_consolidate(&self) -> Result<ConsolidationReport> {
        ask!(self, PqConsolidate)
    }
    pub async fn coins(&self) -> Result<Vec<CoinView>> {
        ask!(self, Coins)
    }
    pub async fn history(&self) -> Result<Vec<HistoryView>> {
        ask!(self, History)
    }
    pub async fn sends(&self) -> Result<Vec<SendProgress>> {
        Ok(ask!(self, Sends))
    }
    pub async fn send(&self, to: String, amount: u64, private: bool) -> Result<String> {
        ask!(self, Send { to: to, amount: amount, private: private })
    }
    pub async fn retry_send(&self, id: String) -> Result<()> {
        ask!(self, RetrySend { id: id })
    }
    /// `Some(address)` when `addr` is a name: the address it pays now.
    pub async fn validate_address(&self, addr: String) -> Result<Option<String>> {
        ask!(self, ValidateAddress { addr: addr })
    }
    /// Register a name (`nick` or `nick.mds`) for this wallet, for `years`.
    pub async fn register_name(&self, name: String, years: u64) -> Result<String> {
        ask!(self, RegisterName { name: name, years: years })
    }
    /// Change a name this wallet holds.
    pub async fn name_action(&self, name: String, act: NameAction) -> Result<()> {
        ask!(self, NameAct { name: name, act: act })
    }
    /// Buy a name offered for sale, or rent one offered for rent.
    pub async fn take_name(&self, name: String, rent: bool) -> Result<String> {
        ask!(self, TakeName { name: name, rent: rent })
    }
    /// What a name is now and what it would cost, for `years` of holding.
    pub async fn find_name(&self, name: String, years: u64) -> Result<NameCard> {
        ask!(self, FindName { name: name, years: years })
    }
    /// Burn to back something, or to notarize a document (MSB-1).
    pub async fn burn(&self, req: BurnRequest) -> Result<String> {
        ask!(self, Burn { req: req })
    }
    /// The Burns page: this wallet's backing, and the chain's burn against
    /// its issuance.
    pub async fn burns(&self) -> Result<BurnsView> {
        ask!(self, Burns {})
    }
    /// What `subject` has had burned for it as `purpose`.
    pub async fn backing(&self, purpose: String, subject: String) -> Result<Option<BackingView>> {
        ask!(self, Backing { purpose: purpose, subject: subject })
    }
    /// A document hash's notarizations.
    pub async fn notary(&self, hash: String) -> Result<NotaryView> {
        ask!(self, Notary { hash: hash })
    }
    /// The backing (blocks) a sealed message's sender needs to reach the
    /// inbox; `None` lets every message in.
    pub async fn set_inbox_bar(&self, bar: Option<f64>) -> Result<()> {
        ask!(self, SetInboxBar { bar: bar })
    }
    pub async fn name_market(&self) -> Result<Vec<MarketView>> {
        ask!(self, NameMarket {})
    }
    pub async fn name_deals(&self) -> Result<Vec<SoldView>> {
        ask!(self, NameDeals {})
    }
    /// Claim a name for `years` the block it is free; buy it if offered for at most `max_price`.
    pub async fn watch_name(&self, name: String, years: u64, max_price: Option<u64>) -> Result<()> {
        ask!(self, WatchName { name: name, years: years, max_price: max_price })
    }
    pub async fn unwatch_name(&self, name: String) -> Result<()> {
        ask!(self, UnwatchName { name: name })
    }
    pub async fn names(&self) -> Result<Vec<NameView>> {
        let (resp, rx) = oneshot::channel();
        self.tx.send(Cmd::Names(resp)).await.map_err(|_| anyhow!("wallet service is not running"))?;
        rx.await.map_err(|_| anyhow!("wallet service dropped the request"))
    }
    pub async fn sync_status(&self) -> Result<SyncStatus> {
        Ok(ask!(self, SyncStatus))
    }
    pub async fn node_info(&self) -> Result<NodeInfo> {
        Ok(ask!(self, NodeInfo))
    }
    pub async fn mining_status(&self) -> Result<MiningView> {
        Ok(ask!(self, MiningStatus))
    }
    /// `threads = 0` means every core, matching the CLI's `--threads` default.
    /// `backend` is what hashes: GPUs and CPU (auto), GPUs only, or CPU only.
    /// `pool_url` may be blank or a loopback address to use this machine's own
    /// pool; anything else points the hasher at a remote pool.
    ///
    /// Returns as soon as startup is *scheduled* — poll `mining_status` for
    /// progress. Bringing a pool up takes seconds and must never block the actor.
    pub async fn start_mining(&self, threads: usize, backend: MinerBackend, pool_url: String) -> Result<()> {
        ask!(self, StartMining { threads: threads, backend: backend, pool_url: pool_url })
    }
    pub async fn stop_mining(&self) -> Result<()> {
        ask!(self, StopMining {})
    }
    pub async fn rescan_from(&self, height: u64) -> Result<()> {
        ask!(self, RescanFrom { height: height })
    }
    pub async fn consolidate(&self, address: String) -> Result<String> {
        ask!(self, Consolidate { address: address })
    }
    pub async fn defrag(&self, max_inputs: usize) -> Result<String> {
        ask!(self, Defrag { max_inputs: max_inputs })
    }
    pub async fn abandon_send(&self, id: String) -> Result<()> {
        ask!(self, AbandonSend { id: id })
    }
    pub async fn abandon_address(&self, address: String) -> Result<usize> {
        ask!(self, AbandonAddress { address: address })
    }
    pub async fn import_coin(&self, seed: String, value: u64, salt: String, label: Option<String>) -> Result<String> {
        ask!(self, ImportCoin { seed: seed, value: value, salt: salt, label: label })
    }
    pub async fn export_coin(&self, id: String) -> Result<CoinExport> {
        ask!(self, ExportCoin { id: id })
    }
    pub async fn chat_send(&self, text: String) -> Result<()> {
        ask!(self, ChatSend { text: text })
    }
    pub async fn chat_history(&self) -> Result<Vec<ChatView>> {
        Ok(ask!(self, ChatHistory))
    }
    /// Send `text` to a name, sealed so only its wallet reads it.
    pub async fn sealed_send(&self, to: String, text: String) -> Result<()> {
        ask!(self, SealedSend { to: to, text: text })
    }
    /// Reply in a sealed conversation (its `id`), to whoever is on the other
    /// side of it.
    pub async fn sealed_reply(&self, id: String, text: String) -> Result<()> {
        ask!(self, SealedReply { id: id, text: text })
    }
    /// The user has seen a sealed conversation up to now.
    pub async fn sealed_read(&self, id: String) -> Result<()> {
        ask!(self, SealedRead { id: id })
    }
    /// Take a sealed conversation out of Requests.
    pub async fn sealed_accept(&self, id: String) -> Result<()> {
        ask!(self, SealedAccept { id: id })
    }
    /// Forget a sealed conversation, and its session.
    pub async fn sealed_delete(&self, id: String) -> Result<()> {
        ask!(self, SealedDelete { id: id })
    }
    /// Block whoever is on the other side of a sealed conversation: a
    /// verified name by name, anyone else by forgetting the conversation.
    /// Returns the name blocked, if one was.
    pub async fn sealed_block(&self, id: String) -> Result<Option<String>> {
        ask!(self, SealedBlock { id: id })
    }
    pub async fn sealed_unblock(&self, name: String) -> Result<()> {
        ask!(self, SealedUnblock { name: name })
    }
    /// Drop anonymous senders' sealed messages unread, or show them as
    /// requests.
    pub async fn set_drop_anonymous(&self, on: bool) -> Result<()> {
        ask!(self, SetDropAnonymous { on: on })
    }
    /// Set a sealed conversation's timer (seconds; 0: none).
    pub async fn sealed_timer(&self, id: String, ttl: u32) -> Result<()> {
        ask!(self, SealedTimer { id: id, ttl: ttl })
    }
    /// Stop trying to send what waits for a name's key, or on the stamp
    /// of the opening to it.
    pub async fn sealed_cancel(&self, to: String) -> Result<()> {
        ask!(self, SealedCancel { to: to })
    }
    /// Stop sending what in a sealed conversation still waits on its stamp.
    pub async fn sealed_unsend(&self, id: String) -> Result<()> {
        ask!(self, SealedUnsend { id: id })
    }
    /// Ask `bits` of strangers' sealed messages (16 to 40; 24 is the
    /// standard): every name of this wallet's that takes them publishes the
    /// price. Returns the names whose records change.
    pub async fn set_postage(&self, bits: u32) -> Result<Vec<String>> {
        ask!(self, SetPostage { bits: bits })
    }
    /// Sealed conversations, newest first.
    pub async fn conversations(&self) -> Result<Vec<ConversationView>> {
        Ok(ask!(self, Conversations))
    }
    /// What of this wallet's a name can point its payments at (its plans).
    pub async fn name_targets(&self) -> Result<Vec<PayTargetView>> {
        Ok(ask!(self, NameTargets))
    }
    pub async fn chat_dictionary(&self) -> Result<Vec<String>> {
        Ok(ask!(self, ChatDict))
    }
    pub async fn channel_identity(&self) -> Result<IdentityView> {
        ask!(self, ChannelIdentity)
    }
    pub async fn channels(&self) -> Result<Vec<ChannelView>> {
        Ok(ask!(self, Channels))
    }
    pub async fn channel_open(&self, peer: String, amount: u64, lifetime: u64) -> Result<String> {
        ask!(self, ChannelOpen { peer: peer, amount: amount, lifetime: lifetime })
    }
    pub async fn channel_pay(&self, id: String, amount: u64) -> Result<()> {
        ask!(self, ChannelPay { id: id, amount: amount })
    }
    pub async fn channel_close(&self, id: String) -> Result<()> {
        ask!(self, ChannelClose { id: id })
    }
    pub async fn channel_refund(&self, id: String) -> Result<()> {
        ask!(self, ChannelRefund { id: id })
    }
    pub async fn create_invoice(&self, amount: u64) -> Result<InvoiceView> {
        ask!(self, CreateInvoice { amount: amount })
    }
    pub async fn pay_invoice(&self, text: String) -> Result<()> {
        ask!(self, PayInvoice { text: text })
    }
    pub async fn request_invoice(&self, payee: String, amount: u64) -> Result<()> {
        ask!(self, RequestInvoice { payee: payee, amount: amount })
    }
    pub async fn invoices(&self) -> Result<Vec<InvoiceView>> {
        Ok(ask!(self, Invoices))
    }
    pub async fn get_hub(&self) -> Result<HubView> {
        Ok(ask!(self, GetHub))
    }
    pub async fn set_hub(&self, cfg: HubView) -> Result<()> {
        ask!(self, SetHub { cfg: cfg })
    }
    pub async fn rotate_identity(&self) -> Result<String> {
        ask!(self, RotateIdentity)
    }
    /// Ask a peer over the chat bus for a fresh receiving address.
    pub async fn request_address(&self, peer: String) -> Result<()> {
        ask!(self, RequestAddress { peer: peer })
    }
    /// Publish a sell order: lock MDS behind limit-order covenants and
    /// announce them on-chain, in a single transaction.
    /// Puts MDS up for sale for ETH or USDC (`asset`) on Base, priced in
    /// the asset's smallest unit per 2^30 units. Nothing is locked until a
    /// buyer asks; each buyer then gets a lock only it can claim.
    pub async fn eth_sell(&self, asset: String, mds: u64, wei_per_gmds: String, min: u64, life: u64) -> Result<String> {
        ask!(self, EthSell { asset: asset, mds: mds, wei_per_gmds: wei_per_gmds, min: min, life: life })
    }
    pub async fn eth_cancel_sell(&self, id: String) -> Result<()> {
        ask!(self, EthCancelSell { id: id })
    }
    /// Buys `mds` units from a sell order heard on the bus.
    pub async fn eth_buy(&self, order_id: String, mds: u64) -> Result<String> {
        ask!(self, EthBuy { order_id: order_id, mds: mds })
    }
    /// Sells into a resting buy order on Base.
    pub async fn eth_fill_bid(&self, bid_id: String) -> Result<String> {
        ask!(self, EthFillBid { bid_id: bid_id })
    }
    pub async fn eth_market(&self) -> Result<EthMarketView> {
        Ok(ask!(self, EthMarket))
    }
    pub async fn my_orders(&self) -> Result<Vec<MyOrderView>> {
        Ok(ask!(self, MyOrders))
    }
    /// Escrow ETH or USDC (`asset`) as a resting buy order for MDS: `wei`
    /// and `fill_bond` in the asset's smallest unit.
    pub async fn place_bid(
        &self,
        asset: String,
        mds_amount: u64,
        wei: String,
        ttl_secs: u64,
        fill_bond: String,
    ) -> Result<String> {
        ask!(self, PlaceBid {
            asset: asset,
            mds_amount: mds_amount,
            wei: wei,
            ttl_secs: ttl_secs,
            fill_bond: fill_bond
        })
    }
    pub async fn cancel_bid(&self, bid_id: String) -> Result<String> {
        ask!(self, CancelBid { bid_id: bid_id })
    }
    pub async fn my_bids(&self) -> Result<Vec<MyBidView>> {
        Ok(ask!(self, MyBids))
    }
    pub async fn swaps(&self) -> Result<Vec<SwapView>> {
        Ok(ask!(self, Swaps))
    }
    /// Sweep an expired order's unsold coins back into the wallet.
    pub async fn reclaim_order(&self, group_id: String) -> Result<String> {
        ask!(self, ReclaimOrder { group_id: group_id })
    }
    /// Dry-run a swap: prerequisites, deadlines, and what will happen. Signs
    /// nothing and moves nothing.
    #[allow(clippy::too_many_arguments)]
    pub async fn swap_quote(
        &self,
        side: String,
        rail: String,
        mds_amount: u64,
        wei_amount: String,
        peer_mds_pk: String,
        eth_refund_secs: u64,
    ) -> Result<SwapQuoteView> {
        ask!(self, SwapQuote {
            side: side,
            rail: rail,
            mds_amount: mds_amount,
            wei_amount: wei_amount,
            peer_mds_pk: peer_mds_pk,
            eth_refund_secs: eth_refund_secs
        })
    }
    /// Rebuild missing history amounts by rereading the block store.
    pub async fn repair_history(&self) -> Result<String> {
        ask!(self, RepairHistory)
    }
    /// Ask a peer to open a payment channel toward us.
    pub async fn request_channel(&self, peer: String, capacity: u64) -> Result<()> {
        ask!(self, RequestChannel { peer: peer, capacity: capacity })
    }
    /// Hubs heard advertising on the chat bus.
    pub async fn hubs(&self) -> Result<Vec<HubAdView>> {
        Ok(ask!(self, Hubs))
    }
    pub async fn evm_account(&self) -> Result<EvmAccountView> {
        Ok(ask!(self, EvmAccount))
    }
    pub async fn order_book(&self) -> Result<OrderBookView> {
        Ok(ask!(self, OrderBook))
    }
    pub async fn sync_order_book(&self) -> Result<()> {
        ask!(self, SyncOrderBook)
    }
    pub async fn dex_config(&self) -> Result<DexConfigView> {
        Ok(ask!(self, GetDexConfig))
    }
    pub async fn set_dex_config(&self, cfg: DexConfigView) -> Result<()> {
        ask!(self, SetDexConfig { cfg: cfg })
    }
    /// Every mining bond this wallet made or imported.
    pub async fn bonds(&self) -> Result<Vec<BondView>> {
        ask!(self, Bonds)
    }
    /// Lock one coin of `value` (a power of two) as a midwimble mining bond on
    /// `mining_key` until block `until`. Returns the bond's id. With `pool`
    /// (a pool's address, whose mining key `mining_key` is), the wallet hands
    /// the bond in to that pool once its lock confirms (`co_bond`).
    pub async fn create_bond(
        &self,
        mining_key: String,
        value: u64,
        until: u64,
        label: String,
        pool: Option<String>,
    ) -> Result<String> {
        ask!(self, CreateBond { mining_key: mining_key, value: value, until: until, label: label, pool: pool })
    }
    /// What co-bonding with the pool at `address` takes and gives, as the
    /// pool says (`co_bond::terms`). Asks the pool directly, not the actor.
    pub async fn pool_terms(&self, address: String) -> Result<crate::co_bond::PoolTerms> {
        crate::co_bond::terms(&crate::co_bond::pool_base(&address)?).await
    }
    /// Spend an unlocked bond back to this wallet. Returns the send's id.
    pub async fn unbond(&self, id: String) -> Result<String> {
        ask!(self, Unbond { id: id })
    }
    /// Add a bond made elsewhere: midwimble's bond.json, or
    /// `<script> <value> <salt>`.
    pub async fn import_bond(&self, text: String, label: String) -> Result<String> {
        ask!(self, ImportBond { text: text, label: label })
    }
    /// Forget a bond whose coin is gone (unbonded, or never locked).
    pub async fn remove_bond(&self, id: String) -> Result<()> {
        ask!(self, RemoveBond { id: id })
    }

    // ── MDS <-> MDW ─────────────────────────────────────────────────────

    /// The MDW account and the embedded midwimble node.
    pub async fn mwb_account(&self) -> Result<MwbAccountView> {
        Ok(ask!(self, MwbAccount))
    }
    /// Adds the MDW account to a wallet made before it existed, from the
    /// wallet's own recovery phrase.
    pub async fn mwb_enable(&self, phrase: String) -> Result<()> {
        ask!(self, MwbEnable { phrase: phrase })
    }
    /// Pays MDW to a midwimble address; returns the payment's kernel id.
    pub async fn mwb_send(&self, to: String, amount: u64) -> Result<String> {
        ask!(self, MwbSend { to: to, amount: amount })
    }
    /// Orders heard on the chat bus, and ours.
    pub async fn mwb_book(&self) -> Result<Vec<MwbBookEntryView>> {
        Ok(ask!(self, MwbBook))
    }
    /// Publishes an order; `side` is "sell_mds" or "sell_mdw".
    pub async fn mwb_place_order(&self, side: String, mds_amount: u64, mdw_amount: u64, lifetime_blocks: u64) -> Result<String> {
        ask!(self, MwbPlaceOrder { side: side, mds_amount: mds_amount, mdw_amount: mdw_amount, lifetime_blocks: lifetime_blocks })
    }
    pub async fn mwb_cancel_order(&self, id: String) -> Result<()> {
        ask!(self, MwbCancelOrder { id: id })
    }
    pub async fn mwb_orders(&self) -> Result<Vec<MwbOrderView>> {
        Ok(ask!(self, MwbOrders))
    }
    /// Takes an order heard on the bus; returns the swap id.
    pub async fn mwb_take(&self, order_id: String) -> Result<String> {
        ask!(self, MwbTake { order_id: order_id })
    }
    pub async fn mwb_swaps(&self) -> Result<Vec<MwbSwapView>> {
        Ok(ask!(self, MwbSwaps))
    }
    /// The embedded midwimble node in full (`None` if it did not start).
    pub async fn mwb_node_info(&self) -> Result<Option<MwbNodeInfo>> {
        Ok(ask!(self, MwbNodeInfo))
    }
    /// The MDW account's history, newest first.
    pub async fn mwb_history(&self) -> Result<Vec<MwbHistoryView>> {
        Ok(ask!(self, MwbHistory))
    }
    /// The MDW account's unspent coins, largest first.
    pub async fn mwb_coins(&self) -> Result<Vec<MwbCoinView>> {
        Ok(ask!(self, MwbCoins))
    }
    /// Scans midwimble for the account again, from `from`.
    pub async fn mwb_rescan(&self, from: u64) -> Result<()> {
        ask!(self, MwbRescan { from: from })
    }
    /// Registers bond `id` with midwimble: the wallet keeps at it until the
    /// bond is ready, and says where it stands.
    pub async fn register_bond(&self, id: String) -> Result<String> {
        ask!(self, RegisterBond { id: id })
    }
    /// Midwimble's bond rules now, and this wallet's mining key.
    pub async fn bond_rules(&self) -> Result<BondRulesView> {
        Ok(ask!(self, BondRules))
    }
    /// Midstate's bonded proof of work on this app's node, and the node's
    /// mining key.
    pub async fn bonded_pow(&self) -> Result<BondedPowView> {
        ask!(self, BondedPow)
    }
    /// Make a mining key for this app's node, in the background (minutes),
    /// and have the node sign bonded blocks with it.
    pub async fn create_mining_key(&self) -> Result<()> {
        ask!(self, CreateMiningKey)
    }
    /// Register bond `id` with Midstate's bonded proof of work, delegated to
    /// `target`. Returns what happened, in words.
    pub async fn midstate_register(&self, id: String, target: DelegateTarget) -> Result<String> {
        ask!(self, MidstateRegister { id: id, target: target })
    }
    /// Change who mines with registered bond `id`, from the next block.
    pub async fn midstate_delegate(&self, id: String, target: DelegateTarget) -> Result<String> {
        ask!(self, MidstateDelegate { id: id, target: target })
    }
    /// A registered bond as a co-bond file (no secret), for a pool operator.
    pub async fn co_bond_file(&self, id: String) -> Result<String> {
        ask!(self, CoBondFile { id: id })
    }

    // ── Bonds for rent ──────────────────────────────────────────────────

    /// The bond rental market, this wallet's offers and its rented bonds.
    pub async fn rentals(&self) -> Result<RentalsView> {
        ask!(self, Rentals)
    }
    /// Offers one coin as a mining bond for `days` of mining, for `rent`
    /// base units. Returns the offer's id.
    pub async fn post_offer(&self, days: u64, rent: u64) -> Result<String> {
        ask!(self, PostOffer { days: days, rent: rent })
    }
    /// Cancels a listed offer, bringing its coin back. Returns the send's id.
    pub async fn cancel_offer(&self, id: String) -> Result<String> {
        ask!(self, CancelOffer { id: id })
    }
    /// Rents an offer for this wallet's miner. Returns the bond's id.
    pub async fn take_offer(&self, id: String) -> Result<String> {
        ask!(self, TakeOffer { id: id })
    }

    // ── Inheritance plans and payment streams ───────────────────────────

    pub async fn plans(&self) -> Result<crate::api::PlansView> {
        ask!(self, Plans)
    }
    /// A code naming a new key of this wallet's, for an owner to name it as
    /// an heir or a payer to pay it.
    pub async fn payee_code(&self, name: String) -> Result<String> {
        ask!(self, PayeeCode { name: name })
    }
    /// Locks `amount` in a plan for heirs given as (payee code, share in
    /// hundredths of a percent). Returns the plan's id.
    pub async fn create_plan(&self, label: String, heirs: Vec<(String, u32)>, period_days: u64, amount: u64) -> Result<String> {
        ask!(self, CreatePlan { label: label, heirs: heirs, period_days: period_days, amount: amount })
    }
    pub async fn check_in(&self, id: String) -> Result<String> {
        ask!(self, CheckIn { id: id })
    }
    pub async fn close_plan(&self, id: String) -> Result<String> {
        ask!(self, ClosePlan { id: id })
    }
    pub async fn claim_plan(&self, id: String) -> Result<String> {
        ask!(self, ClaimPlan { id: id })
    }
    /// Takes in a plan or stream code naming one of this wallet's keys.
    pub async fn import_plan_code(&self, code: String, label: String) -> Result<String> {
        ask!(self, ImportPlanCode { code: code, label: label })
    }
    /// Starts a stream. Returns the code to give the recipient.
    #[allow(clippy::too_many_arguments)]
    pub async fn create_stream(&self, label: String, payee: String, amount: u64, period_blocks: u64, count: u32, delay_blocks: u64, cancellable: bool) -> Result<String> {
        ask!(self, CreateStream { label: label, payee: payee, amount: amount, period_blocks: period_blocks, count: count, delay_blocks: delay_blocks, cancellable: cancellable })
    }
    pub async fn cancel_stream(&self, id: String) -> Result<String> {
        ask!(self, CancelStream { id: id })
    }
    pub async fn collect_stream(&self, id: String) -> Result<String> {
        ask!(self, CollectStream { id: id })
    }
    pub async fn set_auto_collect(&self, id: String, on: bool) -> Result<()> {
        ask!(self, AutoCollect { id: id, on: on })
    }
    pub async fn sweep_payouts(&self) -> Result<String> {
        ask!(self, SweepPayouts)
    }
}

/// Spawn the actor. `wallet_path` is the single managed wallet file
/// (multi-wallet is a v1.x item). `data_dir`/`rpc_url` are informational.
pub fn spawn(
    node: NodeHandle,
    mwb_node: Option<crate::mwb_node::MwbNode>,
    wallet_path: PathBuf,
    data_dir: PathBuf,
    rpc_url: Option<String>,
) -> WalletdHandle {
    let (tx, rx) = mpsc::channel(64);
    let (events, _) = broadcast::channel(256);
    let handle = WalletdHandle { tx: tx.clone(), events: events.clone() };

    // The pool reads block templates from the embedded node's loopback RPC.
    // Parse the port back out of rpc_url rather than threading a second
    // parameter through; node_host always formats it as http://host:port.
    let node_rpc_port = rpc_url
        .as_deref()
        .and_then(|u| u.rsplit(':').next())
        .and_then(|p| p.trim_end_matches('/').parse::<u16>().ok())
        .unwrap_or(8545);
    let mining = crate::mining::MiningSupervisor::new(
        crate::mining::work_dir_for(&data_dir),
        node_rpc_port,
    );

    let svc = Service {
        node,
        wallet_path,
        data_dir,
        rpc_url,
        wallet: None,
        scan_pos: 0,
        restore: None,
        mss_checked: 0,
        sends: HashMap::new(),
        book: ChannelBook::default(),
        dex: OrderBook::new(),
        dex_cfg: ChainConfig::default(),
        // ~200k Base blocks at 2s each is a bit under five days of history,
        // enough to populate the book without hammering a public endpoint.
        dex_window: 200_000,
        dex_start_block: 0,
        dex_error: None,
        dex_head: 0,
        ledger: Ledger::default(),
        swaps: SwapBook::default(),
        bonds: BondBook::default(),
        rentals: Default::default(),
        names: Default::default(),
        ident: Default::default(),
        market: Default::default(),
        plans: Default::default(),
        co_bond_call: None,
        mining,
        events,
        self_tx: tx,
        mwb_place: mwb_node.as_ref().map(|n| mwb_glue::MwbPlace {
            explorer: n.explorer.clone(),
            data_dir: n.data_dir.display().to_string(),
            p2p_port: n.p2p_port,
        }),
        mwb_node: mwb_node.map(|n| n.handle),
        merge: None,
        mwb: MwbLive::default(),
        pq_pending: Default::default(),
        eth: Default::default(),
        mwb_last_mds_tip: 0,
        key_job: Default::default(),
    };
    tokio::spawn(svc.run(rx));
    handle
}

/// Solve a commit's proof of work, at the work the node's mempool asks now,
/// on every core but one and off the actor's thread.
///
/// # Reasoning
/// The actor waits on this, and every request behind it waits on the actor:
/// on one core the floor of 2^24 hashes holds the wallet for seconds on a
/// laptop, and more under load. The mempool admits a commit by the commits
/// waiting in it (`Mempool::required_commit_pow`); asking more, by counting
/// every commitment the chain holds, only made the wait longer.
async fn solve_commit_pow(node: &NodeHandle, commitment: [u8; 32]) -> Result<u64> {
    let state = node.get_state().await;
    let required = node.required_commit_pow();
    let (height, header_hash) = (state.height, state.header_hash);
    let threads = midstate::core::transaction::commit_pow_threads();
    let started = Instant::now();
    let nonce = tokio::task::spawn_blocking(move || {
        midstate::core::transaction::mine_pow_parallel(&commitment, required, height, header_hash, threads)
    })
    .await
    .context("commit PoW task panicked")?
    .ok_or_else(|| anyhow!("no proof-of-work nonce solves this commit at this block; it is tried again after the next"))?;
    tracing::info!(
        "commit proof of work: {required} bits in {:.1}s on {threads} thread(s)",
        started.elapsed().as_secs_f64()
    );
    Ok(nonce)
}

// ── The actor ───────────────────────────────────────────────────────────────

struct SendMeta {
    stage: SendStage,
    detail: String,
    amount: u64,
    fee: u64,
    to: String,
    updated_at: u64,
}

struct Service {
    node: NodeHandle,
    wallet_path: PathBuf,
    data_dir: PathBuf,
    rpc_url: Option<String>,
    wallet: Option<Wallet>,
    /// Highest block height already scanned for incoming coins.
    scan_pos: u64,
    /// Set while a from-genesis restore scan has not converged (see
    /// `crate::restore`). Persisted beside the wallet; signing is refused
    /// until it clears.
    restore: Option<RestoreScan>,
    /// MSS trees below this index have been checked for history that predates
    /// this wallet (see `check_new_mss_trees`).
    mss_checked: u64,
    sends: HashMap<[u8; 32], SendMeta>,
    book: ChannelBook,
    /// Cross-chain order book. Read-only: it never signs or moves value.
    dex: OrderBook,
    dex_cfg: ChainConfig,
    dex_window: u64,
    dex_start_block: u64,
    dex_error: Option<String>,
    /// Base's safe head at the last book sync.
    dex_head: u64,
    /// Remembers what coins were worth, so history stays truthful after they move.
    ledger: Ledger,
    /// Live cross-chain swaps. Persisted, because the gap between the two legs
    /// is exactly where losing state loses money.
    swaps: SwapBook,
    /// Mining bonds (see `crate::bond`). Persisted: a bond's salt exists
    /// nowhere else once its locking send completes.
    bonds: BondBook,
    /// Bonds offered for rent and rented (see `crate::rental`). Persisted.
    rentals: crate::rental::RentalBook,
    /// Names this wallet registered (see `service_names`). Persisted.
    names: names_glue::NameBook,
    /// Payments waiting on a name's fresh address, and sealed messages (see
    /// `service_identity`). The messages are persisted.
    ident: ident_glue::IdentityLive,
    /// The bond rental market as read off the chain; rebuilt every run.
    market: crate::rental::Market,
    /// Inheritance plans and payment streams (see `crate::plans`). Persisted:
    /// a plan's parameters may exist nowhere else.
    plans: crate::plans::PlanBook,
    /// The co-bond a pool is being asked about now, if one is.
    co_bond_call: Option<[u8; 32]>,
    /// Supervises the local Stratum pool and hasher child processes. Mining is
    /// deliberately out-of-process; see `crate::mining` for the payout and
    /// working-directory reasons.
    mining: crate::mining::MiningSupervisor,
    events: broadcast::Sender<WalletEvent>,
    self_tx: mpsc::Sender<Cmd>,
    /// The embedded midwimble node, for the MDW account and swaps; `None`
    /// if it could not start (everything else works without it).
    mwb_node: Option<midwimble::node::NodeHandle>,
    /// Where that node keeps its chain, listens, and serves its explorer.
    mwb_place: Option<mwb_glue::MwbPlace>,
    /// The merged-mining endpoint the local pool signs MDW blocks through
    /// (`mwb_mining::MergeServer`), while mining runs on it.
    merge: Option<crate::mwb_mining::MergeServer>,
    /// Midwimble state: the journal (mirrored in wallet.dat while unlocked)
    /// and what is never journalled (negotiations, the heard book).
    mwb: MwbLive,
    /// PQ transaction ids this wallet submitted and has not yet seen settle.
    /// Cleared against the pool each tick: an id the pool no longer holds is
    /// mined or evicted, and either way it is no longer pending.
    pq_pending: std::collections::HashSet<[u8; 32]>,
    /// Midstate's tip at the last tick, for views that need no await.
    mwb_last_mds_tip: u64,
    /// MDS <-> ETH trading: the journal (mirrored in wallet.dat while
    /// unlocked), the heard book, and what has been read off Base.
    eth: eth_glue::EthLive,
    /// The node's mining key being made, or why that failed.
    key_job: std::sync::Arc<std::sync::Mutex<bonded_glue::KeyJob>>,
}

impl Service {
    async fn run(mut self, mut rx: mpsc::Receiver<Cmd>) {
        let mut ticker = tokio::time::interval(TICK);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                cmd = rx.recv() => match cmd {
                    Some(cmd) => {
                        let (what, started) = (cmd.label(), Instant::now());
                        self.handle(cmd).await;
                        note_slow(what, started);
                    }
                    None => break,
                },
                _ = ticker.tick() => {
                    let started = Instant::now();
                    self.handle(Cmd::Internal(Internal::Tick)).await;
                    note_slow("the tick", started);
                }
            }
        }
    }

    async fn handle(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Status(resp) => {
                let _ = resp.send(WalletStatus {
                    exists: self.wallet_path.exists(),
                    unlocked: self.wallet.is_some(),
                    is_hd: self.wallet.as_ref().map(|w| w.is_hd()).unwrap_or(false),
                    wallet_path: self.wallet_path.display().to_string(),
                    inbox_bar: self.inbox_bar(),
                    blocked: self.blocked_names(),
                    drop_anonymous: self.drop_anonymous(),
                    postage: if self.wallet.is_some() { self.postage_view() } else { Default::default() },
                });
            }
            Cmd::Create { password, phrase, resp } => {
                let _ = resp.send(self.create(&password, &phrase).await);
            }
            Cmd::NewPhrase(resp) => {
                let _ = resp.send(
                    midstate::wallet::hd::generate_mnemonic().map(|(_, phrase)| phrase),
                );
            }
            Cmd::CheckPhrase { phrase, resp } => {
                let p = phrase.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
                let _ = resp.send(
                    midstate::wallet::hd::master_seed_from_mnemonic(&p).map(|_| p),
                );
            }
            Cmd::VerifyPhrase { phrase, resp } => {
                let _ = resp.send(self.verify_phrase(&phrase));
            }
            Cmd::Restore { password, phrase, resp } => {
                let _ = resp.send(self.restore(&password, &phrase).await);
            }
            Cmd::Unlock { password, resp } => {
                let _ = resp.send(self.unlock(&password).await);
            }
            Cmd::Lock(resp) => {
                let r = self.save_wallet();
                // Dropping the wallet clears keys from the actor. Zeroizing the
                // underlying buffers is the plan §8 upstream change (zeroize on
                // WalletKey/MssKeypair) — tracked, not yet in the vendored crate.
                self.wallet = None;
                // Reloaded from the sidecars on unlock.
                self.restore = None;
                self.bonds = BondBook::default();
                self.plans_unload();
                self.mwb_unload();
                self.eth_unload();
                // The KEM secret and anything waiting on the wallet go too.
                self.identity_unload();
                // The bond's secret leaves with the wallet: the local pool
                // mines midstate alone until it is unlocked again.
                self.refresh_merge_bond();
                let _ = resp.send(r);
            }
            Cmd::NewAddress { mss, label, resp } => {
                let _ = resp.send(self.new_address(mss, label));
            }
            Cmd::Addresses(resp) => {
                let _ = resp.send(self.addresses());
            }
            Cmd::Balance(resp) => {
                let _ = resp.send(self.balance().await);
            }
            Cmd::PqAddress(resp) => {
                let _ = resp.send(self.pq_address());
            }
            Cmd::PqBalance(resp) => {
                let _ = resp.send(self.pq_balance());
            }
            Cmd::PqSend { to, amount, fee, resp } => {
                let _ = resp.send(self.pq_send(&to, amount, fee).await);
            }
            Cmd::PqMigrate(resp) => {
                let _ = resp.send(self.pq_migrate().await);
            }
            Cmd::PqConsolidate(resp) => {
                let _ = resp.send(self.pq_consolidate().await);
            }
            Cmd::PqResolve { to, address, resp } => {
                let _ = resp.send(self.pq_resolve(&to, &address));
            }
            Cmd::Coins(resp) => {
                let _ = resp.send(self.coins().await);
            }
            Cmd::History(resp) => {
                let _ = resp.send(self.history());
            }
            Cmd::Sends(resp) => {
                let _ = resp.send(self.send_progress_list());
            }
            Cmd::Send { to, amount, private, resp } => {
                // A name's wallet is asked for a fresh address first; the
                // reply comes when it answers or the wait runs out.
                self.send_or_ask(to, amount, private, resp).await;
            }
            Cmd::RetrySend { id, resp } => {
                let _ = resp.send(self.retry_send(&id).await);
            }
            Cmd::ValidateAddress { addr, resp } => {
                let _ = resp.send(self.validate_address(&addr).await);
            }
            Cmd::RegisterName { name, years, resp } => {
                let _ = resp.send(self.register_name(&name, years).await);
            }
            Cmd::NameAct { name, act, resp } => {
                let _ = resp.send(self.name_action(&name, act).await);
            }
            Cmd::TakeName { name, rent, resp } => {
                let _ = resp.send(self.take_name(&name, rent).await);
            }
            Cmd::FindName { name, years, resp } => {
                let _ = resp.send(self.find_name(&name, years));
            }
            Cmd::Burn { req, resp } => {
                let _ = resp.send(self.burn(req).await);
            }
            Cmd::Burns { resp } => {
                let _ = resp.send(self.burns_view());
            }
            Cmd::Backing { purpose, subject, resp } => {
                let r = midstate::core::burns::Purpose::parse(&purpose)
                    .ok_or_else(|| anyhow!("no purpose {purpose:?}"))
                    .and_then(|p| Ok((p, midstate::core::burns::parse_subject(p, &subject)?)))
                    .map(|(p, s)| self.backing_of(p, &s));
                let _ = resp.send(r);
            }
            Cmd::Notary { hash, resp } => {
                let _ = resp.send(self.notary(&hash));
            }
            Cmd::SetInboxBar { bar, resp } => {
                self.set_inbox_bar(bar);
                let _ = resp.send(Ok(()));
            }
            Cmd::NameMarket { resp } => {
                let _ = resp.send(self.name_market());
            }
            Cmd::NameDeals { resp } => {
                let _ = resp.send(self.name_deals());
            }
            Cmd::WatchName { name, years, max_price, resp } => {
                let _ = resp.send(self.watch_name(&name, years, max_price));
            }
            Cmd::UnwatchName { name, resp } => {
                let _ = resp.send(self.unwatch_name(&name));
            }
            Cmd::Names(resp) => {
                let _ = resp.send(self.name_views());
            }
            Cmd::SyncStatus(resp) => {
                let _ = resp.send(self.sync_status().await);
            }
            Cmd::MiningStatus(resp) => {
                let _ = resp.send(self.mining_status_cmd().await);
            }
            Cmd::StartMining { threads, backend, pool_url, resp } => {
                let _ = resp.send(self.start_mining_cmd(threads, backend, pool_url).await);
            }
            Cmd::StopMining { resp } => {
                self.mining.stop().await;
                self.merge = None;
                let _ = resp.send(Ok(()));
            }
            Cmd::NodeInfo(resp) => {
                let peers = self.node.get_peers().await;
                let state = self.node.get_state().await;
                let (mempool, _) = self.node.get_mempool_info().await;
                let safe_depth = self.node.get_safe_depth().await;
                // Target is a 256-bit threshold; the count of leading zero bits
                // is the human-readable "difficulty" the miner logs report.
                let difficulty_bits = state
                    .target
                    .iter()
                    .map(|b| b.leading_zeros())
                    .take_while(|z| *z == 8)
                    .count() as u32
                    + state
                        .target
                        .iter()
                        .find(|b| **b != 0)
                        .map(|b| b.leading_zeros())
                        .unwrap_or(0);
                let _ = resp.send(NodeInfo {
                    peers,
                    data_dir: self.data_dir.display().to_string(),
                    rpc_url: self.rpc_url.clone(),
                    block_reward: midstate::core::block_reward(state.height),
                    height: state.height,
                    tip_timestamp: state.timestamp,
                    header_hash: hex::encode(state.header_hash),
                    midstate: hex::encode(state.midstate),
                    depth: state.depth.to_string(),
                    difficulty_bits,
                    utxo_count: state.coins.len(),
                    commitment_count: state.commitments.len(),
                    burned_count: state.burned_wots.len(),
                    mempool,
                    safe_depth,
                });
            }
            Cmd::RescanFrom { height, resp } => {
                let r = if self.wallet.is_some() {
                    self.scan_pos = height;
                    self.persist_scan_pos();
                    Ok(())
                } else {
                    Err(anyhow!("unlock the wallet first"))
                };
                let _ = resp.send(r);
            }
            Cmd::Consolidate { address, resp } => {
                let _ = resp.send(self.consolidate(&address).await);
            }
            Cmd::Defrag { max_inputs, resp } => {
                let _ = resp.send(self.defrag(max_inputs).await);
            }
            Cmd::AbandonSend { id, resp } => {
                let _ = resp.send(self.abandon_send(&id).await);
            }
            Cmd::AbandonAddress { address, resp } => {
                let _ = resp.send(self.abandon_address(&address));
            }
            Cmd::ImportCoin { seed, value, salt, label, resp } => {
                let _ = resp.send(self.import_coin_cmd(&seed, value, &salt, label));
            }
            Cmd::ExportCoin { id, resp } => {
                let _ = resp.send(self.export_coin(&id));
            }
            Cmd::ChatSend { text, resp } => {
                let _ = resp.send(self.chat_send(&text));
            }
            Cmd::ChatHistory(resp) => {
                let _ = resp.send(self.chat_history().await);
            }
            Cmd::SealedSend { to, text, resp } => {
                let _ = resp.send(self.send_sealed(&to, &text).await);
            }
            Cmd::SealedReply { id, text, resp } => {
                let _ = resp.send(self.reply_sealed(&id, &text));
            }
            Cmd::SealedRead { id, resp } => {
                self.read_sealed(&id);
                let _ = resp.send(Ok(()));
            }
            Cmd::SealedAccept { id, resp } => {
                let _ = resp.send(self.accept_sealed(&id));
            }
            Cmd::SealedDelete { id, resp } => {
                let _ = resp.send(self.delete_sealed(&id));
            }
            Cmd::SealedBlock { id, resp } => {
                let _ = resp.send(self.block_sealed(&id));
            }
            Cmd::SealedUnblock { name, resp } => {
                let _ = resp.send(self.unblock_sealed(&name));
            }
            Cmd::SetDropAnonymous { on, resp } => {
                self.set_drop_anonymous(on);
                let _ = resp.send(Ok(()));
            }
            Cmd::SealedTimer { id, ttl, resp } => {
                let _ = resp.send(self.set_timer(&id, ttl));
            }
            Cmd::SealedCancel { to, resp } => {
                let _ = resp.send(self.cancel_sealed(&to));
            }
            Cmd::SealedUnsend { id, resp } => {
                let _ = resp.send(self.unsend_sealed(&id));
            }
            Cmd::SetPostage { bits, resp } => {
                let _ = resp.send(self.set_postage(bits).await);
            }
            Cmd::Conversations(resp) => {
                let _ = resp.send(self.conversations());
            }
            Cmd::NameTargets(resp) => {
                let v = self
                    .plan_targets()
                    .into_iter()
                    .map(|(label, a, script)| PayTargetView {
                        label: format!("plan: {label}"),
                        address: encode_address_with_checksum(&a),
                        kind: midstate::core::address_kind::classify(&script).label(),
                        script: hex::encode(script),
                    })
                    .collect();
                let _ = resp.send(v);
            }
            Cmd::ChatDict(resp) => {
                let _ = resp.send(chat_dictionary_vec());
            }
            Cmd::ChannelIdentity(resp) => {
                let _ = resp.send(self.identity_view());
            }
            Cmd::Channels(resp) => {
                let _ = resp.send(self.channels_list());
            }
            Cmd::ChannelOpen { peer, amount, lifetime, resp } => {
                let _ = resp.send(self.channel_open(&peer, amount, lifetime).await);
            }
            Cmd::ChannelPay { id, amount, resp } => {
                let _ = resp.send(self.channel_pay(&id, amount).await);
            }
            Cmd::ChannelClose { id, resp } => {
                let _ = resp.send(self.channel_close_cmd(&id).await);
            }
            Cmd::ChannelRefund { id, resp } => {
                let _ = resp.send(self.channel_refund_cmd(&id).await);
            }
            Cmd::CreateInvoice { amount, resp } => {
                let _ = resp.send(self.create_invoice(amount).await);
            }
            Cmd::PayInvoice { text, resp } => {
                let _ = resp.send(self.pay_invoice(&text).await);
            }
            Cmd::RequestInvoice { payee, amount, resp } => {
                let _ = resp.send(self.request_invoice(&payee, amount).await);
            }
            Cmd::Invoices(resp) => {
                let _ = resp.send(self.invoice_list());
            }
            Cmd::GetHub(resp) => {
                let h = &self.book.hub;
                let _ = resp.send(HubView {
                    auto_accept: h.auto_accept,
                    forward: h.forward,
                    jit_open: h.jit_open,
                    jit_capacity: h.jit_capacity,
                    min_leaves: h.min_leaves,
                    auto_open_on_request: h.auto_open_on_request,
                    max_auto_capacity: h.max_auto_capacity,
                    auto_capacity_budget: h.auto_capacity_budget,
                });
            }
            Cmd::SetHub { cfg, resp } => {
                self.book.hub = channels::HubConfig {
                    auto_accept: cfg.auto_accept,
                    forward: cfg.forward,
                    jit_open: cfg.jit_open,
                    jit_capacity: cfg.jit_capacity.max(channels::MIN_CAPACITY),
                    min_leaves: cfg.min_leaves,
                    auto_open_on_request: cfg.auto_open_on_request,
                    max_auto_capacity: cfg.max_auto_capacity.max(channels::MIN_CAPACITY),
                    auto_capacity_budget: cfg.auto_capacity_budget,
                };
                self.book.save(&self.wallet_path);
                let _ = resp.send(Ok(()));
            }
            Cmd::RotateIdentity(resp) => {
                let _ = resp.send(self.rotate_identity());
            }
            Cmd::RequestAddress { peer, resp } => {
                let _ = resp.send(self.request_address_for_form(&peer).await);
            }
            Cmd::EthSell { asset, mds, wei_per_gmds, min, life, resp } => {
                let r = match crate::eth_trade::Asset::parse(&asset) {
                    Ok(a) => self.eth_sell(a, mds, &wei_per_gmds, min, life).await,
                    Err(e) => Err(e),
                };
                let _ = resp.send(r);
            }
            Cmd::EthCancelSell { id, resp } => {
                let _ = resp.send(self.eth_cancel_sell(&id));
            }
            Cmd::EthBuy { order_id, mds, resp } => {
                let _ = resp.send(self.eth_buy(&order_id, mds).await);
            }
            Cmd::EthFillBid { bid_id, resp } => {
                let _ = resp.send(self.eth_fill_bid(&bid_id).await);
            }
            Cmd::EthMarket(resp) => {
                let _ = resp.send(self.eth_market().await);
            }
            Cmd::MyOrders(resp) => {
                let _ = resp.send(self.my_orders());
            }
            Cmd::PlaceBid { asset, mds_amount, wei, ttl_secs, fill_bond, resp } => {
                let r = match crate::eth_trade::Asset::parse(&asset) {
                    Ok(a) => self.place_bid(a, mds_amount, &wei, ttl_secs, &fill_bond).await,
                    Err(e) => Err(e),
                };
                let _ = resp.send(r);
            }
            Cmd::CancelBid { bid_id, resp } => {
                let _ = resp.send(self.cancel_bid(&bid_id).await);
            }
            Cmd::MyBids(resp) => {
                let _ = resp.send(self.my_bids_view());
            }
            Cmd::Swaps(resp) => {
                let _ = resp.send(self.swaps_view());
            }
            Cmd::ReclaimOrder { group_id, resp } => {
                let _ = resp.send(self.reclaim_order(&group_id).await);
            }
            Cmd::SwapQuote { side, rail, mds_amount, wei_amount, peer_mds_pk, eth_refund_secs, resp } => {
                let r = self
                    .swap_quote(&side, &rail, mds_amount, &wei_amount, &peer_mds_pk, eth_refund_secs)
                    .await;
                let _ = resp.send(r);
            }
            Cmd::RepairHistory(resp) => {
                let _ = resp.send(self.repair_history().await);
            }
            Cmd::RequestChannel { peer, capacity, resp } => {
                let _ = resp.send(self.request_channel(&peer, capacity).await);
            }
            Cmd::Hubs(resp) => {
                let mut v: Vec<HubAdView> = self
                    .book
                    .hubs
                    .iter()
                    .map(|(pk, h)| HubAdView {
                        pk: pk.clone(),
                        outbound: h.outbound,
                        min_capacity: h.min_capacity,
                        hop_fee: h.hop_fee,
                        heard: h.heard,
                        connected: self.book.channels.iter().any(|c| {
                            c.status == ChanStatus::Active && hex::encode(c.receiver_pk) == *pk
                        }),
                        backing: hex::decode(pk)
                            .ok()
                            .and_then(|b| <[u8; 32]>::try_from(b).ok())
                            .map_or(0.0, |k| self.blocks_for(midstate::core::burns::Purpose::HUB, &k)),
                    })
                    .collect();
                // A hub's own claims cost it nothing; its backing did. Most
                // backed first, then the most capacity.
                v.sort_by(|a, b| b.backing.total_cmp(&a.backing).then(b.outbound.cmp(&a.outbound)));
                let _ = resp.send(v);
            }
            Cmd::EvmAccount(resp) => {
                let _ = resp.send(self.evm_account().await);
            }
            Cmd::OrderBook(resp) => {
                let _ = resp.send(self.order_book_view());
            }
            Cmd::SyncOrderBook(resp) => {
                let r = self.sync_order_book().await;
                self.dex_error = r.as_ref().err().map(|e| format!("{e:#}"));
                let _ = resp.send(r);
            }
            Cmd::GetDexConfig(resp) => {
                let c = &self.dex_cfg;
                let _ = resp.send(DexConfigView {
                    rpc_url: c.rpc_url.clone(),
                    chain_id: c.chain_id,
                    contract: c.contract.clone(),
                    confirmations: c.confirmations,
                    scan_window: self.dex_window,
                    start_block: self.dex_start_block,
                    usdc_contract: c.usdc_contract.clone(),
                    usdc_token: c.usdc_token.clone(),
                });
            }
            Cmd::SetDexConfig { cfg, resp } => {
                let r = (|| -> Result<()> {
                    crate::evm::parse_address(&cfg.contract)?;
                    if !cfg.rpc_url.starts_with("http") {
                        bail!("the RPC endpoint must be an http(s) URL");
                    }
                    if !cfg.usdc_contract.trim().is_empty() {
                        crate::evm::parse_address(&cfg.usdc_contract).context("the USDC swap contract")?;
                        if cfg.usdc_contract.trim().eq_ignore_ascii_case(cfg.contract.trim()) {
                            bail!("the USDC swap contract is a contract of its own (MidstateTokenSwap), not the ETH one");
                        }
                    }
                    crate::evm::parse_address(if cfg.usdc_token.trim().is_empty() { crate::evm::BASE_USDC } else { &cfg.usdc_token }).context("the USDC token")?;
                    Ok(())
                })();
                if r.is_ok() {
                    self.dex_cfg = ChainConfig {
                        rpc_url: cfg.rpc_url,
                        chain_id: cfg.chain_id,
                        contract: cfg.contract,
                        confirmations: cfg.confirmations,
                        usdc_contract: cfg.usdc_contract.trim().to_string(),
                        usdc_token: if cfg.usdc_token.trim().is_empty() { crate::evm::BASE_USDC.into() } else { cfg.usdc_token.trim().to_string() },
                    };
                    self.dex_window = cfg.scan_window.clamp(1_000, 20_000_000);
                    self.dex_start_block = cfg.start_block;
                    // Pointing somewhere new invalidates everything gathered.
                    self.dex = OrderBook::new();
                    self.dex_error = None;
                }
                let _ = resp.send(r);
            }
            Cmd::Bonds(resp) => {
                let _ = resp.send(self.bonds_view().await);
            }
            Cmd::CreateBond { mining_key, value, until, label, pool, resp } => {
                let _ = resp.send(self.create_bond(&mining_key, value, until, label, pool).await);
            }
            Cmd::Unbond { id, resp } => {
                let _ = resp.send(self.unbond(&id).await);
            }
            Cmd::ImportBond { text, label, resp } => {
                let _ = resp.send(self.import_bond(&text, label).await);
            }
            Cmd::RemoveBond { id, resp } => {
                let _ = resp.send(self.remove_bond(&id).await);
            }
            Cmd::MwbAccount(resp) => {
                let _ = resp.send(self.mwb_account_view());
            }
            Cmd::MwbEnable { phrase, resp } => {
                let _ = resp.send(self.mwb_enable(&phrase).await);
            }
            Cmd::MwbSend { to, amount, resp } => {
                let _ = resp.send(self.mwb_send(&to, amount).await);
            }
            Cmd::MwbBook(resp) => {
                let _ = resp.send(self.mwb_book_view());
            }
            Cmd::MwbPlaceOrder { side, mds_amount, mdw_amount, lifetime_blocks, resp } => {
                let _ = resp.send(self.mwb_place_order(&side, mds_amount, mdw_amount, lifetime_blocks).await);
            }
            Cmd::MwbCancelOrder { id, resp } => {
                let _ = resp.send(self.mwb_cancel_order(&id));
            }
            Cmd::MwbOrders(resp) => {
                let _ = resp.send(self.mwb_orders_view());
            }
            Cmd::MwbTake { order_id, resp } => {
                let _ = resp.send(self.mwb_take(&order_id).await);
            }
            Cmd::MwbSwaps(resp) => {
                let _ = resp.send(self.mwb_swaps_view());
            }
            Cmd::MwbNodeInfo(resp) => {
                let _ = resp.send(self.mwb_node_info());
            }
            Cmd::MwbHistory(resp) => {
                let _ = resp.send(self.mwb_history_view());
            }
            Cmd::MwbCoins(resp) => {
                let _ = resp.send(self.mwb_coins_view());
            }
            Cmd::MwbRescan { from, resp } => {
                let _ = resp.send(self.mwb_rescan(from));
            }
            Cmd::RegisterBond { id, resp } => {
                let _ = resp.send(self.register_bond(&id).await);
            }
            Cmd::BondRules(resp) => {
                let _ = resp.send(self.bond_rules());
            }
            Cmd::BondedPow(resp) => {
                let _ = resp.send(self.bonded_pow_view().await);
            }
            Cmd::CreateMiningKey(resp) => {
                let _ = resp.send(self.create_mining_key());
            }
            Cmd::MidstateRegister { id, target, resp } => {
                let _ = resp.send(self.midstate_register(&id, target).await);
            }
            Cmd::MidstateDelegate { id, target, resp } => {
                let _ = resp.send(self.midstate_delegate(&id, target).await);
            }
            Cmd::Rentals(resp) => {
                let _ = resp.send(self.rentals_view().await);
            }
            Cmd::PostOffer { days, rent, resp } => {
                let _ = resp.send(self.post_offer(days, rent).await);
            }
            Cmd::CancelOffer { id, resp } => {
                let _ = resp.send(self.cancel_offer(&id).await);
            }
            Cmd::TakeOffer { id, resp } => {
                let _ = resp.send(self.take_offer(&id).await);
            }
            Cmd::Plans(resp) => {
                let _ = resp.send(self.plans_view().await);
            }
            Cmd::PayeeCode { name, resp } => {
                let _ = resp.send(self.payee_code(&name));
            }
            Cmd::CreatePlan { label, heirs, period_days, amount, resp } => {
                let _ = resp.send(self.create_plan(label, heirs, period_days, amount).await);
            }
            Cmd::CheckIn { id, resp } => {
                let _ = resp.send(self.check_in(&id).await);
            }
            Cmd::ClosePlan { id, resp } => {
                let _ = resp.send(self.close_plan(&id).await);
            }
            Cmd::ClaimPlan { id, resp } => {
                let _ = resp.send(self.claim_plan(&id).await);
            }
            Cmd::ImportPlanCode { code, label, resp } => {
                let _ = resp.send(self.import_code(&code, &label).await);
            }
            Cmd::CreateStream { label, payee, amount, period_blocks, count, delay_blocks, cancellable, resp } => {
                let _ = resp.send(self.create_stream(label, payee, amount, period_blocks, count, delay_blocks, cancellable).await);
            }
            Cmd::CancelStream { id, resp } => {
                let _ = resp.send(self.cancel_stream(&id).await);
            }
            Cmd::CollectStream { id, resp } => {
                let _ = resp.send(self.collect_stream(&id).await);
            }
            Cmd::AutoCollect { id, on, resp } => {
                let _ = resp.send(self.set_auto_collect(&id, on));
            }
            Cmd::SweepPayouts(resp) => {
                let _ = resp.send(self.sweep_payouts().await);
            }
            Cmd::CoBondFile { id, resp } => {
                let r = crate::mwb_mining::parse_bond_id(&id).and_then(|raw| {
                    let b = self.bonds.find(&raw).ok_or_else(|| anyhow!("no such bond"))?;
                    crate::mwb_mining::co_bond_file(b)
                });
                let _ = resp.send(r);
            }
            Cmd::Internal(i) => self.internal(i).await,
        }
    }

    // ── Lifecycle ───────────────────────────────────────────────────────

    async fn create(&mut self, password: &str, phrase: &str) -> Result<()> {
        if self.wallet_path.exists() {
            bail!("a wallet already exists at {}", self.wallet_path.display());
        }
        if let Some(parent) = self.wallet_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // The phrase was minted and confirmed before we got here, so the
        // wallet is built FROM it rather than generating one internally —
        // that is what lets the UI show and verify it before anything is
        // written to disk.
        let mut wallet =
            Wallet::restore_from_mnemonic(&self.wallet_path, password.as_bytes(), phrase.trim())?;
        // Derive the Base account now, while the phrase is in hand. It is
        // never available again, and the standard BIP44 path is what makes
        // this account reachable from MetaMask with the same words.
        if let Ok(k) = crate::evm::EvmKey::from_mnemonic(phrase) {
            wallet.data.evm_secret = Some(k.secret_bytes());
        }
        // The midwimble account likewise, derived as midwimble's own wallets
        // derive it, so the same words restore it there. One MSS tree of work.
        if let Ok(k) = crate::mwb::keys_from_mnemonic(phrase) {
            wallet.data.mwb_keys = Some(k.to_bytes());
            // A fresh phrase has nothing on midwimble either.
            wallet.data.mwb_state = self.mwb_birth_state();
        }
        wallet.save()?;
        // A fresh phrase has no history to find: no restore scan, and nothing
        // left over from a wallet that used to live at this path.
        RestoreScan::clear(&self.wallet_path);
        RestoreScan::mark_done(&self.wallet_path);
        self.restore = None;
        self.mss_checked = wallet.mss_keys().len() as u64;
        // Bond records left by a wallet that used to live here belong to
        // another phrase. Keep them (they may hold a salt nothing else has),
        // but out of this wallet's way.
        let old_bonds = BondBook::path(&self.wallet_path);
        if old_bonds.exists() {
            let _ = std::fs::rename(&old_bonds, old_bonds.with_extension(format!("bonds.previous-{}", now_secs())));
        }
        let old_plans = crate::plans::PlanBook::path(&self.wallet_path);
        if old_plans.exists() {
            let _ = std::fs::rename(&old_plans, old_plans.with_extension(format!("plans.previous-{}", now_secs())));
        }
        self.bonds = BondBook::default();
        self.plans_unload();
        self.wallet = Some(wallet);
        self.mwb_load();
        self.eth_load();
        // Fresh wallet: nothing historical can belong to it — start scanning
        // from the current tip instead of genesis.
        self.scan_pos = self.node.get_state().await.height;
        self.persist_scan_pos();
        Ok(())
    }

    /// Compare the seed derived from `phrase` against the open wallet's own
    /// master seed. Nothing is stored and the words never leave this call —
    /// the comparison is one-way in both directions.
    fn verify_phrase(&self, phrase: &str) -> Result<bool> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let mine = w
            .data
            .master_seed
            .ok_or_else(|| anyhow!("this wallet predates recovery phrases and has no seed"))?;
        let p = phrase.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
        let theirs = midstate::wallet::hd::master_seed_from_mnemonic(&p)?;
        Ok(theirs == mine)
    }

    async fn restore(&mut self, password: &str, phrase: &str) -> Result<()> {
        // Same derivation as `create`, so restoring reproduces the very same
        // Base address rather than a fresh one.
        if self.wallet_path.exists() {
            bail!(
                "a wallet already exists at {} — move it aside before restoring",
                self.wallet_path.display()
            );
        }
        if let Some(parent) = self.wallet_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Record the restore BEFORE the wallet file exists, so no state of the
        // disk has a restored wallet that is allowed to sign before its scan
        // has converged.
        let rs = RestoreScan::new();
        rs.save(&self.wallet_path).context("could not record the restore scan")?;
        let built = (|| -> Result<Wallet> {
            let mut wallet = Wallet::restore_from_mnemonic(
                &self.wallet_path,
                password.as_bytes(),
                phrase.trim(),
            )?;
            // Derive the floors, then let the scan tick walk the chain from
            // genesis under crate::restore's gap limit, repeating passes until
            // the key window holds still (audit W6). The old restore stopped at
            // 1,000 WOTS keys and derived no MSS tree at all, so a wallet that
            // had used more keys, or mined, consolidated or defragged, came back
            // missing coins and handed out change on keys it had already signed.
            wallet.restore_generate_keys(restore::WOTS_FLOOR)?;
            for _ in 0..restore::MSS_FLOOR {
                wallet.generate_mss(DEFAULT_MSS_HEIGHT, Some("Recovered MSS".into()))?;
            }
            if let Ok(k) = crate::evm::EvmKey::from_mnemonic(phrase) {
                wallet.data.evm_secret = Some(k.secret_bytes());
            }
            if let Ok(k) = crate::mwb::keys_from_mnemonic(phrase) {
                wallet.data.mwb_keys = Some(k.to_bytes());
            }
            wallet.save()?;
            Ok(wallet)
        })();
        let wallet = match built {
            Ok(w) => w,
            Err(e) => {
                if !self.wallet_path.exists() {
                    RestoreScan::clear(&self.wallet_path);
                }
                return Err(e);
            }
        };
        self.mss_checked = wallet.mss_keys().len() as u64;
        self.wallet = Some(wallet);
        self.mwb_load();
        self.eth_load();
        self.restore = Some(rs);
        self.sync_wots_hold();
        self.bonds = BondBook::load(&self.wallet_path).0;
        self.rentals_load();
        self.names_load();
        self.identity_load();
        self.plans_load();
        self.scan_pos = 0;
        self.persist_scan_pos();
        Ok(())
    }

    async fn unlock(&mut self, password: &str) -> Result<()> {
        if self.wallet.is_some() {
            return Ok(());
        }
        let wallet = Wallet::open(&self.wallet_path, password.as_bytes())?;
        self.wallet = Some(wallet);
        self.scan_pos = self.load_scan_pos();
        self.restore = RestoreScan::load(&self.wallet_path);
        if self.restore.is_some() {
            // A restore interrupted while deriving its floors finishes them.
            self.ensure_restore_floors();
        } else if !RestoreScan::is_done(&self.wallet_path) {
            self.check_wallet_from_old_restore();
        }
        self.sync_wots_hold();
        // Trees that exist now are covered by the restore scan or predate it.
        self.mss_checked = self.wallet.as_ref().map_or(0, |w| w.mss_keys().len() as u64);
        // Keys this wallet holds coins on may have signed elsewhere (a restored
        // copy, or this one before an upgrade that added the check).
        self.quarantine_signed_keys().await;
        self.book = ChannelBook::load(&self.wallet_path);
        self.ledger = Ledger::load(&self.wallet_path);
        self.swaps = SwapBook::load(&self.wallet_path);
        let (bonds, warning) = BondBook::load(&self.wallet_path);
        self.bonds = bonds;
        if let Some(text) = warning {
            let _ = self.events.send(WalletEvent::Warning { text });
        }
        self.rentals_load();
        self.names_load();
        self.identity_load();
        self.plans_load();
        self.mwb_load();
        self.eth_load();
        // Mining that ran through the lock signs MDW blocks again.
        self.refresh_merge_bond();
        self.resume_pendings().await;
        let _ = self.events.send(WalletEvent::WalletChanged);
        Ok(())
    }

    /// A wallet saved before restore discovery existed. If it is large enough
    /// to have come from that code's restore (which always derived exactly
    /// 1,000 WOTS keys and no MSS tree, so it missed coins and could hand out
    /// change on keys the original device had used), derive the MSS trees it
    /// skipped and run the discovery scan once. Smaller wallets cannot have
    /// come from it and are just marked done.
    fn check_wallet_from_old_restore(&mut self) {
        let Some(w) = self.wallet.as_ref() else { return };
        if !(w.is_hd() && w.wots_index() >= restore::WOTS_FLOOR) {
            RestoreScan::mark_done(&self.wallet_path);
            return;
        }
        // Recorded first, so a crash while deriving the trees still resumes
        // the scan on the next unlock.
        self.start_restore_scan(
            "Wallet updated: scanning the chain once for coins an earlier restore of this \
             recovery phrase may have missed. Sending is paused until it finishes.",
        );
        self.ensure_restore_floors();
    }

    /// Derive the restore floors ([`restore::WOTS_FLOOR`] keys and
    /// [`restore::MSS_FLOOR`] trees) where they are missing. Only while a
    /// restore is under way: its counters only grow until it settles.
    fn ensure_restore_floors(&mut self) {
        if self.restore.is_none() {
            return;
        }
        let Some(w) = self.wallet.as_mut().filter(|w| w.is_hd()) else { return };
        match restore::fill_mss_holes(w, DEFAULT_MSS_HEIGHT) {
            Ok(0) => {}
            Ok(n) => tracing::info!("restore: derived {n} MSS tree(s) an interrupted keygen left out"),
            Err(e) => tracing::error!("restore: could not derive a missing MSS tree: {e:#}"),
        }
        if w.wots_index() < restore::WOTS_FLOOR {
            let missing = restore::WOTS_FLOOR - w.wots_index();
            if let Err(e) = w.restore_generate_keys(missing) {
                tracing::error!("could not derive the WOTS restore floor: {e:#}");
            }
        }
        while w.mss_index() < restore::MSS_FLOOR {
            if let Err(e) = w.generate_mss(DEFAULT_MSS_HEIGHT, Some("Recovered MSS".into())) {
                // Scan anyway: the trees that exist still get checked.
                tracing::error!("could not derive the MSS restore floor: {e:#}");
                break;
            }
        }
    }

    fn save_wallet(&mut self) -> Result<()> {
        if let Some(w) = self.wallet.as_ref() {
            w.save()?;
        }
        Ok(())
    }

    // ── Addresses ───────────────────────────────────────────────────────

    fn new_address(&mut self, mss: bool, label: Option<String>) -> Result<AddressInfo> {
        if !mss && self.restore.is_some() {
            // The next one-time key may be one the original device used; it is
            // only known to be fresh once the restore scan has converged.
            bail!(
                "new one-time addresses are available once the restore scan finishes; \
                 receive to a reusable address meanwhile"
            );
        }
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        let (addr, kind, remaining) = if mss {
            let a = w.generate_mss(DEFAULT_MSS_HEIGHT, label.clone())?;
            (a, "mss", Some(1u64 << DEFAULT_MSS_HEIGHT))
        } else {
            let a = w.generate_key(label.clone())?;
            (a, "wots", None)
        };
        Ok(AddressInfo {
            address: encode_address_with_checksum(&addr),
            kind: kind.into(),
            label,
            remaining_sigs: remaining,
            used: false,
        })
    }

    fn addresses(&self) -> Result<Vec<AddressInfo>> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let coin_addrs: HashSet<[u8; 32]> = w.coins().iter().map(|c| c.address).collect();
        // A one-time address is unsafe to reuse only once its WOTS signature
        // has actually been consumed (a coin at it was spent). Receiving to it
        // without spending leaves the key intact.
        let signed_addrs: HashSet<[u8; 32]> =
            w.coins().iter().filter(|c| c.wots_signed).map(|c| c.address).collect();
        let mut out = Vec::new();
        for k in w.keys() {
            out.push(AddressInfo {
                address: encode_address_with_checksum(&k.address),
                kind: "wots".into(),
                label: k.label.clone(),
                remaining_sigs: None,
                used: signed_addrs.contains(&k.address),
            });
        }
        for m in w.mss_keys() {
            let addr = midstate::core::compute_address(&m.master_pk);
            out.push(AddressInfo {
                address: encode_address_with_checksum(&addr),
                kind: "mss".into(),
                label: None,
                remaining_sigs: Some(m.remaining()),
                used: coin_addrs.contains(&addr),
            });
        }
        Ok(out)
    }

    // ── Views ───────────────────────────────────────────────────────────

    fn in_flight_inputs(&self) -> HashSet<[u8; 32]> {
        self.wallet
            .as_ref()
            .map(|w| {
                w.pending()
                    .iter()
                    .flat_map(|p| p.input_coin_ids.iter().copied())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// One PQ sync pass: scan what the node holds beyond our watermark, prune
    /// what it no longer holds, and save if anything moved.
    ///
    /// Bounded per tick (`MAX_LACT_BLOCKS_PER_QUERY` heights) and a no-op once
    /// caught up, so it costs nothing on a quiet chain and cannot monopolise the
    /// actor on a busy one.
    async fn tick_pq(&mut self) -> Result<()> {
        let Some(mwb) = self.mwb_node.clone() else {
            return Ok(());
        };
        let identity = self.pq_identity()?;
        let Some(w) = self.wallet.as_mut() else {
            return Ok(());
        };
        let mut state = crate::pq::PqState::load(&w.data)?;
        let view = mwb.lact_view();
        let live: Vec<[u8; 32]> = view.mempool.iter().map(|t| t.id).collect();
        // Fetch before the scan because the call is async and the scan is not.
        // The count is the same one `tick_once` derives: its start is
        // `scan_start(state.scanned_height)`, which is where `from` comes from.
        let from = crate::pq::scan_start(state.scanned_height);
        let mut blocks = Vec::new();
        if from < view.tip {
            let count = (view.tip - from).min(midwimble::node::MAX_LACT_BLOCKS_PER_QUERY as u64) as u32;
            blocks = mwb.lact_blocks(from, count).await?;
        }
        let mut pending: Vec<[u8; 32]> = self.pq_pending.iter().copied().collect();
        let report = crate::pq::tick_once(
            &identity,
            &mut state,
            view.tip,
            &view.utxos,
            &live,
            &mut pending,
            |_, _| Ok(blocks),
        )?;
        self.pq_pending = pending.into_iter().collect();
        // Save whenever anything moved, which includes a pass that advanced the
        // watermark over empty heights: persisting only on `found || pruned` is
        // what pinned a fresh wallet to height 0 forever, because the empty
        // range it kept rescanning never found anything to save.
        if report.changed {
            state.save(&mut w.data);
            w.save()?;
        }
        Ok(())
    }

    /// The wallet's PQ identity, or why it has none.
    ///
    /// Derived, never stored: the seed is in the wallet file and the identity is
    /// a hash of it, so there is nothing to keep in step and nothing to leak.
    fn pq_identity(&self) -> Result<crate::pq::PqIdentity> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        crate::pq::PqIdentity::from_master_seed(w.data.master_seed)
    }

    pub(super) fn pq_address(&self) -> Result<String> {
        Ok(self.pq_identity()?.address_text())
    }

    fn pq_balance(&self) -> Result<crate::api::PqBalance> {
        let identity = self.pq_identity()?;
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let state = crate::pq::PqState::load(&w.data)?;
        let mwb = self
            .mwb_node
            .as_ref()
            .ok_or_else(|| anyhow!("the midwimble node is not running"))?;
        let view = mwb.lact_view();
        // What the chain still holds is what can be spent; the wallet's list is
        // a cache of what it found, so the answer comes from the set.
        let confirmed: Vec<&crate::pq::PqCoin> = state
            .coins
            .iter()
            .filter(|c| view.utxos.iter().any(|(outpoint, _)| *outpoint == c.outpoint))
            .collect();
        // A coin a pending transaction already spends is still in the set until
        // a block takes it, but it must not be offered again. `max_single_send`
        // answers what one transaction can pay, so it counts only the rest.
        let pinned = state.pinned();
        let free: Vec<&crate::pq::PqCoin> = confirmed
            .iter()
            .copied()
            .filter(|c| !pinned.contains(&c.outpoint))
            .collect();
        let live_ids: Vec<[u8; 32]> = view.mempool.iter().map(|t| t.id).collect();
        let own: Vec<[u8; 32]> = self.pq_pending.iter().copied().collect();
        let pending = crate::pq::retain_pending(&own, &live_ids);
        Ok(crate::api::PqBalance {
            address: identity.address_text(),
            confirmed: confirmed.iter().map(|c| c.value).sum(),
            coin_count: confirmed.len(),
            max_single_send: crate::pq::max_single_send(&free),
            scanned_height: state.scanned_height,
            tip: view.tip,
            mempool_txs: view.mempool.len(),
            pending_txs: pending.len(),
            pending_out: state.pending_out(),
            migrating: state.migrating(),
            error: view.error.clone(),
        })
    }

    /// Builds and submits a PQ transfer, choosing its coins and paying change.
    ///
    /// One transaction, because midwimble's pool admits only spends of confirmed
    /// outputs: a second transaction spending the first one's change is refused
    /// until a block takes the first. So the shape is:
    ///
    /// - `fee == 0`: up to two coins, the payment and (when they total more than
    ///   it) a change output back to this wallet's address.
    /// - `fee > 0`: an exact one- or two-coin match — the fee coin takes the
    ///   second output slot, so change has no slot of its own.
    /// - Nothing fits: [`crate::pq::plan`] says which number is too large and
    ///   points at `pq_consolidate`.
    async fn pq_send(&mut self, to: &str, amount: u64, fee: u64) -> Result<[u8; 32]> {
        // A name is not an address: its records commit to one, they do not carry
        // it. The UI resolves and checks the text first (`pq_resolve`), and this
        // refuses a name so nothing is ever signed for an unverified address.
        ensure!(
            !midstate::core::names::is_name(to),
            "{} is a name, not an address: check it first so its PQ address is verified against \
             the name before anything is signed",
            to.trim()
        );
        let identity = self.pq_identity()?;
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let state = crate::pq::PqState::load(&w.data)?;
        let mwb = self
            .mwb_node
            .as_ref()
            .ok_or_else(|| anyhow!("the midwimble node is not running"))?;
        let view = mwb.lact_view();
        if let Some(e) = &view.error {
            bail!("the node's PQ set is out of step with the chain: {e}");
        }
        let pinned = state.pinned();
        let available = crate::pq::available(&state.coins, &view.utxos, &pinned);
        let planned = crate::pq::plan(&available, amount, fee)?;
        let to_addr = midwimble::core::lact::stealth::PqAddress::decode(to.trim())
            .map_err(|e| anyhow!("not a PQ address: {e}"))?;
        let mut rng = crate::pq::os_rng();
        let tx = crate::pq::transfer_planned(&identity, &planned, &to_addr, &mut rng)?;
        let id = mwb.submit_lact_tx(tx).await?;
        self.pq_pending.insert(id);
        // The coins it spends are pruned as soon as a block takes it, so the
        // payment is recorded here or it is lost from the wallet's history. Its
        // inputs are recorded too: the pool has claimed them, and a second send
        // must not offer them again.
        if let Some(w) = self.wallet.as_mut() {
            let mut state = crate::pq::PqState::load(&w.data)?;
            state.record(crate::pq::PqEvent::pending_send(
                id,
                amount,
                fee,
                to.trim().to_string(),
                planned.coins.iter().map(|c| c.outpoint).collect(),
                now_secs(),
            ));
            state.save(&mut w.data);
            w.save()?;
        }
        Ok(id)
    }

    /// Merges this wallet's PQ coins pairwise so one transaction can spend more
    /// than two of them.
    ///
    /// A LACT+ transaction has two input slots, so a balance spread over 140
    /// mined coins can pay at most its two largest in one send. Each merge is a
    /// `2-in / 1-out` transfer at `fee = 0` paying the merged coin to this
    /// wallet's own address: 95,321 bytes, four per round — 381,284 bytes,
    /// inside both midwimble's block byte budget and its four-transaction cap.
    /// The merged coins arrive in the block that takes the round and are
    /// spendable like any other.
    ///
    /// Coins a pending send or merge already spends are skipped, so a second
    /// round cannot build a transaction the pool would refuse; the same holds
    /// for a send while a round is in the pool.
    async fn pq_consolidate(&mut self) -> Result<ConsolidationReport> {
        let identity = self.pq_identity()?;
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let state = crate::pq::PqState::load(&w.data)?;
        let mwb = self
            .mwb_node
            .as_ref()
            .ok_or_else(|| anyhow!("the midwimble node is not running"))?;
        let view = mwb.lact_view();
        if let Some(e) = &view.error {
            bail!("the node's PQ set is out of step with the chain: {e}");
        }
        let pinned = state.pinned();
        let available = crate::pq::available(&state.coins, &view.utxos, &pinned);
        if available.len() < 2 {
            bail!(
                "consolidation needs at least two spendable PQ coins, and you have {}{}",
                available.len(),
                if pinned.is_empty() {
                    String::new()
                } else {
                    format!(
                        " ({} coin(s) are already in a pending transaction and cannot be merged \
                         again)",
                        pinned.len()
                    )
                }
            );
        }
        let pairs = crate::pq::consolidation_pairs(&available);
        let mut rng = crate::pq::os_rng();
        let mut report = ConsolidationReport {
            remaining: available.len(),
            ..Default::default()
        };
        for pair in &pairs {
            let merged = pair
                .iter()
                .try_fold(0u64, |acc, c| acc.checked_add(c.value))
                .ok_or_else(|| anyhow!("merged total overflows"))?;
            let tx = crate::pq::merge(&identity, pair, &mut rng)?;
            let id = tx
                .id()
                .map_err(|e| anyhow!("the merge does not encode: {e}"))?;
            // One merge at a time: a failure part-way leaves the earlier ones
            // submitted and recorded, which is what the wallet must report.
            mwb.submit_lact_tx(tx).await?;
            self.pq_pending.insert(id);
            report.txs.push(id);
            report.merged = report
                .merged
                .checked_add(merged)
                .ok_or_else(|| anyhow!("merged total overflows"))?;
            report.coins_in += pair.len();
            report.coins_out += 1;
            report.remaining = report.remaining.saturating_sub(pair.len());
            if let Some(w) = self.wallet.as_mut() {
                let mut state = crate::pq::PqState::load(&w.data)?;
                state.record(crate::pq::PqEvent::pending_consolidation(
                    id,
                    merged,
                    pair.iter().map(|c| c.outpoint).collect(),
                    now_secs(),
                ));
                state.save(&mut w.data);
                w.save()?;
            }
        }
        Ok(report)
    }

    /// Migrates every spendable legacy coin into this wallet's PQ address.
    ///
    /// Whole coins, no change: a migration that needed a legacy change output
    /// would be refused the moment the pool is exit-only, so the sweep is shaped
    /// to work in both phases. The pair goes to the node as one object — it
    /// validates and queues both halves or neither.
    async fn pq_migrate(&mut self) -> Result<MigrationReport> {
        let mwb = self
            .mwb_node
            .clone()
            .ok_or_else(|| anyhow!("the midwimble node is not running"))?;
        let identity = self.pq_identity()?;
        let tip = mwb.lact_view().tip;
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let coins: Vec<_> = self
            .mwb
            .store
            .account
            .coins
            .iter()
            .filter(|c| c.spendable_at(tip))
            .map(|c| c.to_spendable())
            .collect::<Result<Vec<_>>>()?;
        if coins.is_empty() {
            bail!("no spendable legacy coins to migrate");
        }
        let _ = w;
        // A block burns at most the cap of its own height and a burn keeps no
        // change, so a coin over that cap cannot move in that block — and past
        // `H_PQ` it cannot be split either, because every legacy output must be
        // a burn. Such coins are left behind rather than blocking the sweep:
        // `migration_bundles` refuses the whole set for one of them, which would
        // strand every coin that could have moved.
        let cap = crate::migration_cap(tip);
        let part = crate::pq::split_migration(coins, tip);
        let skipped_total: u64 = part.skipped.iter().map(|c| c.value).sum();
        let waiting_total: u64 = part.waiting.iter().map(|c| c.value).sum();
        if part.eligible.is_empty() {
            let over = midwimble::core::types::format_amount(cap);
            if part.skipped.is_empty() {
                bail!(
                    "every spendable legacy coin is over one block's burn cap of {} at block {}: \
                     {} coin(s), {} in all, are waiting for block {} \u{2014} the cap rises to {} \
                     there and the migration moves them. A legacy output is burned whole and keeps \
                     no change, so none of them can be split in the meantime",
                    over,
                    tip,
                    part.waiting.len(),
                    midwimble::core::types::format_amount(waiting_total),
                    crate::H_BURN_CAP_RAISE,
                    midwimble::core::types::format_amount(crate::MAX_TURNSTILE_BURN_PER_BLOCK_V2)
                );
            }
            bail!(
                "every spendable legacy coin is over one block's burn cap of {} at block {}: {} \
                 coin(s), {} in all. A legacy output is burned whole and keeps no change, so none \
                 of them can be migrated{}",
                over,
                tip,
                part.skipped.len(),
                midwimble::core::types::format_amount(skipped_total),
                if part.waiting.is_empty() {
                    String::new()
                } else {
                    format!(
                        " \u{2014} {} coin(s) holding {} are inside the {} cap the raise brings at \
                         block {} and move then",
                        part.waiting.len(),
                        midwimble::core::types::format_amount(waiting_total),
                        midwimble::core::types::format_amount(
                            crate::MAX_TURNSTILE_BURN_PER_BLOCK_V2
                        ),
                        crate::H_BURN_CAP_RAISE
                    )
                }
            );
        }
        let bundles = crate::pq::migration_bundles(&part.eligible, tip)?;
        let mut rng = crate::pq::os_rng();
        let mut report = MigrationReport {
            mints: Vec::with_capacity(bundles.len()),
            total: 0,
            skipped_coins: part.skipped.len(),
            skipped: skipped_total,
            waiting_coins: part.waiting.len(),
            waiting: waiting_total,
            cap,
        };
        for bundle in &bundles {
            let migration = crate::pq::migrate(&identity, bundle, &mut rng)?;
            let mint_id = migration
                .mint
                .id()
                .map_err(|e| anyhow!("the mint does not encode: {e}"))?;
            report.total = report
                .total
                .checked_add(bundle.iter().map(|c| c.value).sum::<u64>())
                .ok_or_else(|| anyhow!("migration total overflows"))?;
            // One bundle at a time: each is a separate pair the node queues,
            // and a failure part-way leaves the earlier ones submitted and
            // accounted for.
            mwb.submit_migration(migration.burn_tx, migration.mint)
                .await?;
            self.pq_pending.insert(mint_id);
            report.mints.push(mint_id);
            // Record the bundle as pending: its legacy coins are spent by the
            // burn, so once the mint lands there is no other trace of where the
            // PQ coin came from. One save per bundle, because an earlier bundle
            // is already submitted when a later one fails.
            if let Some(w) = self.wallet.as_mut() {
                let mut state = crate::pq::PqState::load(&w.data)?;
                state.record(crate::pq::PqEvent::pending_migration(
                    mint_id,
                    bundle.iter().map(|c| c.value).sum(),
                    now_secs(),
                ));
                state.save(&mut w.data);
                w.save()?;
            }
        }
        Ok(report)
    }

    async fn balance(&self) -> Result<Balance> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let state = self.node.get_state().await;
        let in_flight_ids = self.in_flight_inputs();
        let mut b = Balance { coin_count: w.coins().len(), ..Default::default() };
        let mss_addrs: HashSet<[u8; 32]> = w
            .mss_keys()
            .iter()
            .map(|m| midstate::core::compute_address(&m.master_pk))
            .collect();
        // Coins a spend may not use yet: rewards still maturing, and what
        // shares a one-time address with one (see Wallet::hold_back_maturing).
        let live_ids: Vec<[u8; 32]> =
            w.coins().iter().map(|c| c.coin_id).filter(|id| state.coins.contains(id)).collect();
        let maturing = midstate::wallet::maturing_in(&state, &live_ids);
        let mut ready = live_ids.clone();
        w.hold_back_maturing(&mut ready, &maturing);
        let ready: HashSet<[u8; 32]> = ready.into_iter().collect();
        b.matures_at = maturing.iter().filter_map(|id| state.coinbase_matures_at(id)).max();
        for c in w.coins() {
            let live = state.coins.contains(&c.coin_id);
            if in_flight_ids.contains(&c.coin_id) {
                b.in_flight += c.value;
            } else if c.wots_signed && !mss_addrs.contains(&c.address) {
                // On a one-time key that has already signed. Still unspent, it
                // is real but cannot be spent without signing with that key
                // again (see Coins); gone, that signature spent it. Neither is
                // money on its way in.
            } else if live && !ready.contains(&c.coin_id) {
                b.immature += c.value;
            } else if live {
                b.confirmed += c.value;
            } else {
                b.unconfirmed += c.value;
            }
        }
        Ok(b)
    }

    async fn coins(&self) -> Result<Vec<CoinView>> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let state = self.node.get_state().await;
        let in_flight_ids = self.in_flight_inputs();
        let mss_addrs: HashSet<[u8; 32]> = w
            .mss_keys()
            .iter()
            .map(|m| midstate::core::compute_address(&m.master_pk))
            .collect();
        Ok(w.coins()
            .iter()
            .map(|c| CoinView {
                coin_id: hex::encode(c.coin_id),
                address: encode_address_with_checksum(&c.address),
                value: c.value,
                kind: if mss_addrs.contains(&c.address) { "mss" } else { "wots" }.into(),
                label: c.label.clone(),
                live: state.coins.contains(&c.coin_id),
                wots_signed: c.wots_signed,
                in_flight: in_flight_ids.contains(&c.coin_id),
                matures_at: state.coinbase_matures_at(&c.coin_id),
            })
            .collect())
    }

    fn history(&mut self) -> Result<Vec<HistoryView>> {
        // Learn the value of everything currently held first: a coin seen even
        // once stays priced here after the wallet itself forgets it.
        let snapshot: Vec<([u8; 32], u64)> = {
            let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
            w.coins().iter().map(|c| (c.coin_id, c.value)).collect()
        };
        self.ledger.observe(&snapshot);
        self.ledger.save(&self.wallet_path);

        let w = self.wallet.as_ref().unwrap();
        Ok(w.history()
            .iter()
            .rev()
            .map(|h| {
                let (ours_value, ours_out) = self.ledger.value_of(&h.outputs);
                let rec = self.ledger.send_for(&h.inputs);
                let outgoing = h.kind == "sent";
                HistoryView {
                    kind: h.kind.clone(),
                    fee: h.fee,
                    timestamp: h.timestamp,
                    inputs: h.inputs.iter().map(hex::encode).collect(),
                    outputs: h.outputs.iter().map(hex::encode).collect(),
                    // Incoming value only. A send brings nothing in; its change
                    // is reported separately so the two are never conflated.
                    amount: if outgoing { 0 } else { ours_value },
                    sent: rec.map(|r| r.amount),
                    to: rec.map(|r| r.to.clone()),
                    change: if outgoing { ours_value } else { 0 },
                    n_in: h.inputs.len(),
                    n_out: h.outputs.len(),
                    ours_out,
                }
            })
            .collect())
    }

    async fn sync_status(&self) -> SyncStatus {
        let state = self.node.get_state().await;
        let peers = self.node.get_peers().await;
        let (mempool, _) = self.node.get_mempool_info().await;
        let (is_syncing, phase, cursor, target) = self.node.sync_progress().await;
        // 60-second block target ⇒ expected height ≈ tip height + elapsed/60.
        let now = now_secs();
        let est_target_height = if target > 0 {
                target
            } else if state.timestamp > 0 && now > state.timestamp {
            state.height + (now - state.timestamp) / 60
        } else {
            state.height
        };
        SyncStatus {
            height: state.height,
            is_syncing,
            peer_count: peers.len(),
            mempool,
            safe_depth: self.node.get_safe_depth().await,
            num_coins: state.coins.len(),
            num_commitments: state.commitments.len(),
            midstate: hex::encode(state.midstate),
            est_target_height,
            timestamp: state.timestamp,
                sync_phase: phase,
                sync_cursor: cursor,
                sync_target: target,
                restore_pass: self.restore.as_ref().map(|r| r.pass).unwrap_or(0),
                restore_scan_pos: if self.restore.is_some() { self.scan_pos } else { 0 },
        }
    }

    fn send_progress_list(&self) -> Vec<SendProgress> {
        let mut v: Vec<SendProgress> = self
            .sends
            .iter()
            .map(|(id, m)| SendProgress {
                id: hex::encode(id),
                stage: m.stage,
                detail: m.detail.clone(),
                amount: m.amount,
                fee: m.fee,
                to: m.to.clone(),
                updated_at: m.updated_at,
            })
            .collect();
        v.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        v
    }

    fn set_stage(&mut self, id: [u8; 32], stage: SendStage, detail: impl Into<String>) {
        let m = self.sends.entry(id).or_insert_with(|| SendMeta {
            stage,
            detail: String::new(),
            amount: 0,
            fee: 0,
            to: String::new(),
            updated_at: now_secs(),
        });
        m.stage = stage;
        m.detail = detail.into();
        m.updated_at = now_secs();
        let progress = SendProgress {
            id: hex::encode(id),
            stage: m.stage,
            detail: m.detail.clone(),
            amount: m.amount,
            fee: m.fee,
            to: m.to.clone(),
            updated_at: m.updated_at,
        };
        let _ = self.events.send(WalletEvent::SendUpdate { progress });
    }

    // ── Restore discovery and one-time-key safety (audit W6) ────────────

    /// Refuse to sign while a restore scan is still finding this phrase's
    /// history (see `crate::restore`). Until it converges the wallet does not
    /// know which of its keys the original device used.
    fn ensure_restore_done(&self) -> Result<()> {
        if let Some(rs) = &self.restore {
            bail!(
                "still scanning the chain for coins this recovery phrase received before \
                 (pass {}). Sending is paused until that finishes, because signing before \
                 then could reuse a one-time key the original wallet already used.",
                rs.pass
            );
        }
        Ok(())
    }

    /// Has this WOTS address's one-time key signed on chain? The in-process
    /// node records every WOTS signature it applies, keyed by address
    /// (`SPENT_ADDRESSES_TABLE`). This replaces `state.burned_wots`, which
    /// nothing writes, so every check that read it passed.
    fn key_signed_on_chain(&self, address: &[u8; 32]) -> bool {
        matches!(self.node.storage.get_spent_commitment(address), Ok(Some(_)))
    }

    fn save_restore(&self) {
        if let Some(rs) = &self.restore {
            if let Err(e) = rs.save(&self.wallet_path) {
                tracing::error!("could not persist restore scan progress: {e:#}");
            }
        }
    }

    /// Begin a from-genesis restore scan on an already-open wallet.
    fn start_restore_scan(&mut self, why: &str) {
        self.restore = Some(RestoreScan {
            counters_before: self.wallet.as_ref().map(restore::window),
            ..RestoreScan::new()
        });
        self.save_restore();
        self.sync_wots_hold();
        self.scan_pos = 0;
        self.persist_scan_pos();
        let _ = self.events.send(WalletEvent::Warning { text: why.to_string() });
    }

    /// Mirror `self.restore` into the wallet: while a restore scan is still
    /// finding the keys the phrase used before, no one-time key is handed out
    /// at all (a receive address, change, a peer's address request), because
    /// the next index may be one the original device already used.
    fn sync_wots_hold(&mut self) {
        let hold = self.restore.as_ref().map(|_| {
            "one-time addresses are handed out again once the restore scan has finished".to_string()
        });
        if let Some(w) = self.wallet.as_mut() {
            w.hold_wots_allocation(hold);
        }
    }

    /// Mark coins whose WOTS key has already signed on chain as signed, so
    /// coin selection never offers them. A restored wallet has no record of
    /// the original device's signatures; this takes them from the chain. Live
    /// coins it quarantines are reported: they are real money that cannot be
    /// spent without a second signature from that key.
    async fn quarantine_signed_keys(&mut self) -> usize {
        let candidates: HashSet<[u8; 32]> = {
            let Some(w) = self.wallet.as_ref() else { return 0 };
            let mss_addrs: HashSet<[u8; 32]> = w
                .mss_keys()
                .iter()
                .map(|m| midstate::core::compute_address(&m.master_pk))
                .collect();
            w.coins()
                .iter()
                .filter(|c| !c.wots_signed && !mss_addrs.contains(&c.address))
                .map(|c| c.address)
                .collect()
        };
        let signed: HashSet<[u8; 32]> =
            candidates.into_iter().filter(|a| self.key_signed_on_chain(a)).collect();
        if signed.is_empty() {
            return 0;
        }
        let state = self.node.get_state().await;
        let in_flight = self.in_flight_inputs();
        let Some(w) = self.wallet.as_mut() else { return 0 };
        let mut stranded: Vec<(u64, [u8; 32])> = Vec::new();
        for c in w.data.coins.iter_mut() {
            if signed.contains(&c.address) && !c.wots_signed {
                c.wots_signed = true;
                if state.coins.contains(&c.coin_id) && !in_flight.contains(&c.coin_id) {
                    stranded.push((c.value, c.address));
                }
            }
        }
        if let Err(e) = w.save() {
            tracing::error!("saving quarantined coins failed: {e:#}");
        }
        for (value, addr) in &stranded {
            let _ = self.events.send(WalletEvent::Warning {
                text: format!(
                    "{} units at {} sit on a one-time key that has already signed on chain, \
                     probably from another copy of this wallet. They cannot be spent without \
                     signing with that key a second time, so they are no longer counted as \
                     spendable.",
                    value,
                    &midstate::core::encode_address_with_checksum(addr)[..12]
                ),
            });
        }
        if !stranded.is_empty() {
            let _ = self.events.send(WalletEvent::WalletChanged);
        }
        signed.len()
    }

    /// Called when a restore pass has scanned up to the tip.
    async fn finish_restore_pass(&mut self) {
        // A restore replays a phrase whose names may have been made on another
        // device, carrying keys this wallet has not derived. Fold their
        // addresses into the HD high-water marks so the pass that follows
        // watches them. A failure is logged, not fatal: a pass that cannot end
        // keeps signing blocked for good, which is worse than missing a name.
        let used = {
            let Some(w) = self.wallet.as_ref() else { return };
            match self.name_addresses() {
                Ok(addrs) if !addrs.is_empty() => restore::highest_used(w, &addrs),
                Ok(_) => (None, None),
                Err(e) => {
                    tracing::warn!("restore: name discovery failed: {e:#}; finishing the pass without it");
                    (None, None)
                }
            }
        };

        let Some(rs) = self.restore.as_mut() else { return };
        rs.note_used(used);
        let target = (rs.highest_wots, rs.highest_mss);
        let grew = match self.wallet.as_mut() {
            Some(w) => restore::extend(w, target, DEFAULT_MSS_HEIGHT),
            None => Ok(false),
        };
        self.save_restore();
        match grew {
            // The window grew, so this pass is not finished: leaving `start`
            // in place lets the next tick's end() see the growth and restart
            // the scan from genesis.
            Ok(true) => return,
            Ok(false) => {}
            Err(e) => tracing::warn!(
                "restore: extending the watched window failed: {e:#}; finishing the pass without it"
            ),
        }
        let Some(win) = self.wallet.as_ref().map(restore::window) else { return };
        let Some(rs) = self.restore.as_mut() else { return };
        match rs.end(win) {
            PassEnd::Again => {
                let pass = rs.pass;
                self.save_restore();
                self.scan_pos = 0;
                self.persist_scan_pos();
                tracing::info!(
                    "restore: watch window grew to {:?}; scanning from genesis again (pass {pass})",
                    win
                );
            }
            end @ (PassEnd::Done | PassEnd::GaveUp) => {
                let rs = self.restore.take().unwrap();
                self.sync_wots_hold();
                if let Some(w) = self.wallet.as_mut() {
                    if let Err(e) = restore::settle_counters(w, &rs) {
                        tracing::error!("restore: could not settle HD counters: {e:#}");
                    }
                    self.mss_checked = w.mss_keys().len() as u64;
                }
                RestoreScan::clear(&self.wallet_path);
                RestoreScan::mark_done(&self.wallet_path);
                self.quarantine_signed_keys().await;
                let text = if end == PassEnd::Done {
                    format!(
                        "Restore scan complete after {} pass(es): every coin this recovery \
                         phrase holds has been found. Sending is enabled.",
                        rs.pass
                    )
                } else {
                    format!(
                        "Restore scan stopped after {} passes while still finding keys. \
                         Sending is enabled; rescan later if the balance looks short.",
                        rs.pass
                    )
                };
                let _ = self.events.send(WalletEvent::Warning { text });
                let _ = self.events.send(WalletEvent::WalletChanged);
            }
        }
    }

    /// The addresses carried by names this wallet's MSS keys own: each master
    /// key's own address, plus every key or address a record names. Empty when
    /// the wallet holds no names — which also keeps `highest_used`, and the HD
    /// index rebuild inside it, off the tick path for most wallets.
    fn name_addresses(&self) -> Result<Vec<[u8; 32]>> {
        use midstate::core::{compute_address, names::Rec};
        use midstate::storage::name_index;

        let Some(w) = self.wallet.as_ref() else { return Ok(Vec::new()) };
        let db = self.node.storage.db();
        let mut addrs = Vec::new();
        for m in w.mss_keys() {
            let names = name_index::names_of(db, &m.master_pk)?;
            if names.is_empty() {
                continue;
            }
            addrs.push(compute_address(&m.master_pk));   // once per master, not per name
            for r in names {
                for rec in r.records {
                    match rec {
                        Rec::MdsKey { key, .. } | Rec::Identity(key) => addrs.push(compute_address(&key)),
                        Rec::MdsAddress(addr) => addrs.push(addr),
                        _ => {}
                    }
                }
            }
        }
        Ok(addrs)
    }

    /// A tree generated after a restore is the phrase's next index, which the
    /// original device may already have used: a mining payout, a receive
    /// address, a sweep destination. If the chain shows it signed before this
    /// wallet made it, it has history the scan never looked for, so rescan.
    /// Runs from the tick: a tree made since the last tick cannot carry a
    /// signature of ours on chain yet.
    fn check_new_mss_trees(&mut self) {
        let Some(w) = self.wallet.as_ref() else { return };
        let n = w.mss_keys().len() as u64;
        if n <= self.mss_checked {
            self.mss_checked = n;
            return;
        }
        let used_before = w.mss_keys()[self.mss_checked as usize..].iter().any(|m| {
            self.node.storage.query_mss_leaf_index(&m.master_pk).unwrap_or(0) > 0
        });
        self.mss_checked = n;
        if used_before && self.restore.is_none() {
            self.start_restore_scan(
                "A new reusable address turned out to have been used before by this recovery \
                 phrase. Rescanning the chain for its coins; sending is paused until it finishes.",
            );
        }
    }

    // ── Mining bonds (see `crate::bond`) ───────────────────────────────

    /// `host:port` of this node's RPC, for `midwimble bond register`.
    fn midstate_rpc_addr(&self) -> String {
        self.rpc_url
            .as_deref()
            .map(|u| u.trim_start_matches("http://").trim_start_matches("https://").trim_end_matches('/').to_string())
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| "127.0.0.1:8545".to_string())
    }

    /// Mark bonds whose coin is on chain, so a coin that later leaves the
    /// chain reads as spent rather than as never locked.
    async fn refresh_bonds_live(&mut self) {
        if self.bonds.bonds.iter().all(|b| b.seen_live) {
            return;
        }
        let state = self.node.get_state().await;
        let mut changed = false;
        for b in self.bonds.bonds.iter_mut().filter(|b| !b.seen_live) {
            if state.coins.contains(&b.coin_id()) {
                b.seen_live = true;
                changed = true;
            }
        }
        if changed {
            if let Err(e) = self.bonds.save(&self.wallet_path) {
                tracing::warn!("saving bond records: {e:#}");
            }
        }
    }

    async fn bonds_view(&mut self) -> Result<Vec<BondView>> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        self.refresh_bonds_live().await;
        let mut midstate = self.midstate_views().await;
        let state = self.node.get_state().await;
        let now = now_secs();
        let rpc = self.midstate_rpc_addr();
        let wallet_key = self.mining_key().ok();
        let w = self.wallet.as_ref().unwrap();
        let pending = |c: &Option<[u8; 32]>| c.is_some_and(|c| w.find_pending(&c).is_some());
        let rented_out: HashSet<[u8; 32]> = self.rentals.offers.iter().map(|o| o.offer.owner_pk).collect();
        Ok(self
            .bonds
            .bonds
            .iter()
            .rev()
            .map(|b| {
                let id = b.coin_id();
                let live = state.coins.contains(&id);
                let blocks_left = b.bonded_until.saturating_sub(state.height);
                let status = if pending(&b.unbond_commitment) {
                    "unbonding"
                } else if live && blocks_left == 0 {
                    "unlocked"
                } else if live {
                    "locked"
                } else if pending(&b.fund_commitment) {
                    "locking"
                } else if b.seen_live {
                    "unbonded"
                } else {
                    "not_funded"
                };
                let min = bond::midwimble::min_bond(now);
                let below_min = b.value < min;
                let counts_until = if below_min { None } else { bond::midwimble::counts_until(b.bonded_until, now) };
                let midwimble = match counts_until {
                    _ if below_min => format!(
                        " Below the {} midwimble counts now, so it never mines (fine for a rehearsal).",
                        bond::gmds(min)
                    ),
                    Some(t) => format!(
                        " Midwimble counts it for mining for about {} more{}.",
                        bond::secs_human(t.saturating_sub(now)),
                        if b.reg.phase == "on_chain" { "" } else { ", once registered" }
                    ),
                    None => format!(
                        " Midwimble no longer counts it: a bond needs more than {} days of its lock left, \
                         by a clock that runs a week ahead.",
                        bond::midwimble::min_remaining_lock(now) / 1440
                    ),
                };
                let rented = b.owner == OwnerKind::Rented;
                let status_text = match status {
                    "locking" if rented => "Renting: the send is on its way (see the Send tab). The wallet \
                                            registers the bond once it confirms."
                        .to_string(),
                    "unlocked" if rented => "Its lock is over: the bond no longer mines, and its owner takes the \
                                             coin back."
                        .to_string(),
                    "unbonded" if rented => "Its owner has taken the coin back.".to_string(),
                    "locking" => "Locking: the send is on its way (see the Send tab). Midwimble can register \
                                  it once it confirms."
                        .to_string(),
                    "locked" => format!(
                        "Locked until block {} (about {}).{}",
                        b.bonded_until,
                        bond::blocks_human(blocks_left),
                        midwimble
                    ),
                    "unlocked" => "Unlocked: unbond it to bring the coin back to this wallet.".to_string(),
                    "unbonding" => "Unbonding: the spend is on its way (see the Send tab).".to_string(),
                    "unbonded" => "Spent: the bond's coin has left the chain (unbonded).".to_string(),
                    _ => "Not on chain: the send that locks it never confirmed, or it was spent before \
                          this wallet saw it."
                        .to_string(),
                };
                BondView {
                    id: hex::encode(id),
                    label: b.label.clone(),
                    value: b.value,
                    mining_key: hex::encode(b.mining_key),
                    owner_pk: hex::encode(b.owner_pk),
                    bonded_until: b.bonded_until,
                    address: hex::encode(b.address()),
                    script: hex::encode(b.script()),
                    salt: hex::encode(b.salt),
                    status: status.to_string(),
                    status_text,
                    blocks_left,
                    counts_until: counts_until.unwrap_or(0),
                    below_min,
                    register_cmd: b.register_command(&rpc),
                    export_line: b.export_line(),
                    can_unbond: status == "unlocked" && !rented,
                    can_remove: matches!(status, "unbonded" | "not_funded"),
                    wallet_key: wallet_key == Some(b.mining_key),
                    reg_phase: b.reg.phase.clone(),
                    reg_progress: b.reg.progress,
                    reg_note: b.reg.note.clone(),
                    // A bond rented out is the renter's to register.
                    // A co-bond handed to a pool is the pool's to register.
                    can_register: matches!(status, "locked" | "locking")
                        && counts_until.is_some()
                        && b.reg.phase != "on_chain"
                        && b.pool.is_none()
                        && !rented_out.contains(&b.owner_pk),
                    pool: b.pool.clone().unwrap_or_default(),
                    rental: if rented {
                        "rented".into()
                    } else if rented_out.contains(&b.owner_pk) {
                        "rented_out".into()
                    } else {
                        String::new()
                    },
                    midstate: midstate.remove(&id).unwrap_or_default(),
                }
            })
            .collect())
    }

    /// Lock one coin as a mining bond. The send runs through the ordinary
    /// send machine; the bond's record (with the salt nothing else keeps) is
    /// written before its commit is broadcast.
    async fn create_bond(
        &mut self,
        mining_key: &str,
        value: u64,
        until: u64,
        label: String,
        pool: Option<String>,
    ) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        let pool = pool.as_deref().map(crate::co_bond::pool_base).transpose()?;
        if self.node.is_syncing() {
            bail!("node is still syncing — locking a bond against a stale coin set would fail");
        }
        self.ensure_restore_done()?;
        let mining_key = bond::parse_mining_key(mining_key)?;
        if value == 0 || !value.is_power_of_two() {
            bail!("a bond is one coin, and every coin is a power of two: choose one of the listed amounts");
        }
        let state = self.node.get_state().await;
        if until <= state.height {
            bail!("the unlock height must be above the current height ({})", state.height);
        }
        let horizon = bond::midwimble::horizon(now_secs());
        if until > horizon {
            bail!(
                "block {until} is more than a year ahead by midwimble's clock (the most it accepts is \
                 {horizon}). Midwimble would refuse to register the bond, and the coin would stay \
                 locked all that time"
            );
        }
        let master = self
            .wallet
            .as_ref()
            .unwrap()
            .data
            .master_seed
            .ok_or_else(|| anyhow!("bonds need a wallet with a recovery phrase, and this one predates them"))?;
        self.verify_mss_indices().await?;

        // The bond's own owner key, from the recovery phrase.
        let owner = tokio::task::spawn_blocking(move || bond::derive_owner(&master, &mining_key, until))
            .await
            .context("owner key task panicked")??;
        let terms = bond::BondTerms { mining_key, bonded_until: until, owner_pk: owner.master_pk };
        let address = terms.address();

        let in_flight_ids = self.in_flight_inputs();
        let w = self.wallet.as_mut().unwrap();
        let live = w.spendable_now(&state, &in_flight_ids);
        let SendPlan { input_coin_ids, outputs, change_seeds, fee, .. } =
            sendplan::plan_send(w, &live, address, value)?;
        let salt = outputs
            .iter()
            .find_map(|o| match o {
                midstate::core::OutputData::Standard { address: a, value: v, salt } if *a == address && *v == value => {
                    Some(*salt)
                }
                _ => None,
            })
            .ok_or_else(|| anyhow!("internal error: the send plan has no bond output"))?;
        let (commitment, _) = w.prepare_commit(&input_coin_ids, &outputs, change_seeds, false, false)?;
        w.save()?;

        let rec = BondRecord {
            mining_key,
            bonded_until: until,
            owner_pk: owner.master_pk,
            owner: OwnerKind::Derived,
            value,
            salt,
            label: label.trim().to_string(),
            created_at: now_secs(),
            fund_commitment: Some(commitment),
            unbond_commitment: None,
            unbond_sig: None,
            owner_next_leaf: 0,
            seen_live: false,
            bond_file: None,
            reg: match &pool {
                Some(base) => bond::RegStatus {
                    phase: "to_pool".into(),
                    note: format!(
                        "The wallet hands it in to {} once the lock confirms.",
                        crate::co_bond::pool_host(base)
                    ),
                    ..bond::RegStatus::default()
                },
                None => Default::default(),
            },
            pool,
        };
        let id = rec.coin_id();
        self.bonds.bonds.push(rec);
        if let Err(e) = self.bonds.save(&self.wallet_path) {
            // Nothing is broadcast yet: undo, rather than lock a coin whose
            // salt would be lost.
            self.bonds.bonds.retain(|b| b.coin_id() != id);
            let w = self.wallet.as_mut().unwrap();
            w.data.pending.retain(|p| p.commitment != commitment);
            let _ = w.save();
            return Err(e.context("could not record the bond, so nothing was sent"));
        }

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "locking a mining bond — solving commit proof-of-work".into(),
                amount: value,
                fee,
                to: "mining bond".into(),
                updated_at: now_secs(),
            },
        );
        self.set_stage(commitment, SendStage::Committing, "locking a mining bond");
        self.broadcast_commit(commitment).await?;
        let _ = self.events.send(WalletEvent::WalletChanged);
        Ok(hex::encode(id))
    }

    /// Spend an unlocked bond back to fresh one-time keys of this wallet, the
    /// fee coming out of the bond. Committed here; `reveal_unbond` signs it
    /// once the commit is mined.
    async fn unbond(&mut self, id: &str) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing");
        }
        self.ensure_restore_done()?;
        let coin_id = parse_hex32(id)?;
        let rec = self.bonds.find(&coin_id).cloned().ok_or_else(|| anyhow!("no such bond in this wallet"))?;
        if rec.unbond_commitment.is_some_and(|c| self.wallet.as_ref().unwrap().find_pending(&c).is_some()) {
            bail!("this bond is already being unbonded: its progress is on the Send tab");
        }
        let state = self.node.get_state().await;
        if !state.coins.contains(&coin_id) {
            bail!("the bond's coin is not on chain: it is still being locked, or it has been spent");
        }
        if state.height < rec.bonded_until {
            let left = rec.bonded_until - state.height;
            bail!(
                "locked until block {}: {left} blocks to go (about {})",
                rec.bonded_until,
                bond::blocks_human(left)
            );
        }
        let sig_len = match rec.owner {
            OwnerKind::Rented => bail!("this bond is rented: its owner takes the coin back when the lock ends"),
            OwnerKind::Derived => bond::mss_sig_len(bond::OWNER_HEIGHT),
            OwnerKind::WalletTree => {
                self.verify_mss_indices().await?;
                let w = self.wallet.as_ref().unwrap();
                let kp = w
                    .mss_keys()
                    .iter()
                    .find(|k| k.master_pk == rec.owner_pk)
                    .ok_or_else(|| anyhow!("the bond's owner key is no longer in this wallet"))?;
                bond::mss_sig_len(kp.height)
            }
        };
        let script = rec.script();
        let (fee, denoms) = bond::resolve_unbond_fee(script.len(), sig_len, rec.value)
            .ok_or_else(|| anyhow!("this bond is too small to pay the fee to unbond it"))?;

        let w = self.wallet.as_mut().unwrap();
        let seeds = w.allocate_next_wots_seeds(denoms.len())?;
        let mut outputs = Vec::with_capacity(denoms.len());
        let mut change_seeds = Vec::with_capacity(denoms.len());
        for (i, (denom, seed)) in denoms.iter().zip(seeds).enumerate() {
            let address = midstate::core::compute_address(&midstate::core::wots::keygen(&seed));
            outputs.push(midstate::core::OutputData::Standard { address, value: *denom, salt: rand::random() });
            change_seeds.push((i, seed));
        }
        let salt: [u8; 32] = rand::random();
        let hashes: Vec<[u8; 32]> = outputs.iter().map(|o| o.hash_for_commitment()).collect();
        let commitment = midstate::core::compute_commitment(&[coin_id], &hashes, &salt);
        let now = now_secs();
        w.data.pending.push(midstate::wallet::PendingCommit {
            commitment,
            salt,
            input_coin_ids: vec![coin_id],
            outputs,
            change_seeds,
            created_at: now,
            reveal_not_before: now + 5 + rand::random::<u64>() % 11,
            is_consolidate: false,
        });
        w.save()?;

        if let Some(r) = self.bonds.find_mut(&coin_id) {
            r.unbond_commitment = Some(commitment);
            r.unbond_sig = None;
        }
        if let Err(e) = self.bonds.save(&self.wallet_path) {
            let w = self.wallet.as_mut().unwrap();
            w.data.pending.retain(|p| p.commitment != commitment);
            let _ = w.save();
            return Err(e.context("could not record the unbond, so nothing was sent"));
        }

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "unbonding — solving commit proof-of-work".into(),
                amount: rec.value - fee,
                fee,
                to: "this wallet (unbonded)".into(),
                updated_at: now,
            },
        );
        self.set_stage(commitment, SendStage::Committing, "unbonding");
        self.broadcast_commit(commitment).await?;
        Ok(hex::encode(commitment))
    }

    /// The owner's signature over an unbond's commitment. A derived owner
    /// key starts at the higher of this wallet's record and the chain's, and
    /// the leaf it used is saved before the signature goes anywhere.
    async fn sign_bond_owner(&mut self, commitment: &[u8; 32]) -> Result<Vec<u8>> {
        let rec = self.bonds.by_unbond(commitment).cloned().ok_or_else(|| anyhow!("no bond for this unbond"))?;
        let (sig, next_leaf) = match rec.owner {
            OwnerKind::Rented => bail!("this bond is rented: its owner unbonds it"),
            OwnerKind::Derived => {
                let master = self
                    .wallet
                    .as_ref()
                    .and_then(|w| w.data.master_seed)
                    .ok_or_else(|| anyhow!("this wallet has no recovery phrase"))?;
                let (mk, until) = (rec.mining_key, rec.bonded_until);
                let mut kp = tokio::task::spawn_blocking(move || bond::derive_owner(&master, &mk, until))
                    .await
                    .context("owner key task panicked")??;
                if kp.master_pk != rec.owner_pk {
                    bail!("this wallet's recovery phrase does not hold the bond's owner key");
                }
                let chain_next = self.node.storage.query_mss_leaf_index(&rec.owner_pk).unwrap_or(0);
                let leaf = chain_next.max(rec.owner_next_leaf);
                if leaf >= 1u64 << bond::OWNER_HEIGHT {
                    bail!("the bond's owner key has no signatures left");
                }
                kp.set_next_leaf(leaf);
                (kp.sign(commitment)?.to_bytes(), leaf + 1)
            }
            OwnerKind::WalletTree => {
                self.verify_mss_indices().await?;
                let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
                (w.auto_sign(&rec.owner_pk, commitment)?, rec.owner_next_leaf)
            }
        };
        let r = self.bonds.by_unbond_mut(commitment).expect("bond record present");
        r.owner_next_leaf = r.owner_next_leaf.max(next_leaf);
        r.unbond_sig = Some(hex::encode(&sig));
        self.bonds
            .save(&self.wallet_path)
            .context("could not record the owner key's signature, so it was not broadcast")?;
        Ok(sig)
    }

    /// `try_reveal` for an unbond: the bond input is a script coin, which
    /// `Wallet::sign_reveal` cannot sign, so build the reveal here.
    async fn reveal_unbond(&mut self, commitment: [u8; 32], pending: midstate::wallet::PendingCommit) {
        let Some(rec) = self.bonds.by_unbond(&commitment).cloned() else { return };
        let coin_id = rec.coin_id();
        let hashes: Vec<[u8; 32]> = pending.outputs.iter().map(|o| o.hash_for_commitment()).collect();
        if pending.input_coin_ids != [coin_id]
            || midstate::core::compute_commitment(&pending.input_coin_ids, &hashes, &pending.salt) != commitment
        {
            self.set_stage(commitment, SendStage::Failed, "the unbond's commit does not match its bond");
            return;
        }
        // A retry reuses the signature already made for this commitment.
        let sig = match rec.unbond_sig.as_deref().and_then(|h| hex::decode(h).ok()) {
            Some(sig) => sig,
            None => match self.sign_bond_owner(&commitment).await {
                Ok(sig) => sig,
                Err(e) => {
                    self.set_stage(
                        commitment,
                        SendStage::Failed,
                        format!("could not sign the unbond: {e:#}. Nothing was spent."),
                    );
                    return;
                }
            },
        };
        let tx = bond::unbond_reveal(&rec, sig, pending.outputs.clone(), pending.salt);
        match self.node.send_transaction(tx).await {
            Ok(()) => {
                self.set_stage(commitment, SendStage::RevealPending, "unbond broadcast — waiting for confirmation");
                self.spawn_reveal_monitor(commitment, coin_id);
            }
            Err(e) => {
                self.set_stage(
                    commitment,
                    SendStage::Failed,
                    format!("unbond broadcast failed: {e}. The signed unbond is kept; retry when the node recovers."),
                );
            }
        }
    }

    /// Add a bond made elsewhere, if this wallet can sign for it.
    async fn import_bond(&mut self, text: &str, label: String) -> Result<String> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let imp = bond::parse_import(text)?;
        let master = w.data.master_seed;
        let in_wallet = w.mss_keys().iter().any(|k| k.master_pk == imp.terms.owner_pk);
        let derived = match master {
            Some(master) => {
                let (mk, until) = (imp.terms.mining_key, imp.terms.bonded_until);
                let kp = tokio::task::spawn_blocking(move || bond::derive_owner(&master, &mk, until))
                    .await
                    .context("owner key task panicked")??;
                kp.master_pk == imp.terms.owner_pk
            }
            None => false,
        };
        let owner = if derived {
            OwnerKind::Derived
        } else if in_wallet {
            OwnerKind::WalletTree
        } else {
            bail!(
                "this wallet cannot sign for that bond: its owner key is neither derived from this \
                 recovery phrase nor one of this wallet's reusable keys"
            );
        };
        let mut rec = BondRecord {
            mining_key: imp.terms.mining_key,
            bonded_until: imp.terms.bonded_until,
            owner_pk: imp.terms.owner_pk,
            owner,
            value: imp.value,
            salt: imp.salt,
            label: label.trim().to_string(),
            created_at: now_secs(),
            fund_commitment: None,
            unbond_commitment: None,
            unbond_sig: None,
            owner_next_leaf: 0,
            seen_live: false,
            bond_file: None,
            pool: None,
            reg: Default::default(),
        };
        let id = rec.coin_id();
        if self.bonds.find(&id).is_some() {
            bail!("this wallet already has that bond");
        }
        let live = self.node.get_state().await.coins.contains(&id);
        rec.seen_live = live;
        let until = rec.bonded_until;
        self.bonds.bonds.push(rec);
        self.bonds.save(&self.wallet_path)?;
        Ok(if live {
            format!("Imported: the bond is on chain, locked until block {until}.")
        } else {
            "Imported, but its coin is not on chain: it is not confirmed yet, or it has been spent.".into()
        })
    }

    /// Forget a bond whose coin is gone. A bond still on chain is refused:
    /// its record is the only place this wallet keeps its salt.
    async fn remove_bond(&mut self, id: &str) -> Result<()> {
        let coin_id = parse_hex32(id)?;
        let rec = self.bonds.find(&coin_id).cloned().ok_or_else(|| anyhow!("no such bond in this wallet"))?;
        if self.node.get_state().await.coins.contains(&coin_id) {
            bail!("this bond's coin is still on chain: unbond it once it unlocks, rather than forget it");
        }
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let busy = [rec.fund_commitment, rec.unbond_commitment]
            .iter()
            .any(|c| c.is_some_and(|c| w.find_pending(&c).is_some()));
        if busy {
            bail!("its send is still in progress");
        }
        // A lock abandoned from the Send tab may still be in a mempool, and
        // would then confirm with this record its only copy of the salt.
        if !rec.seen_live && now_secs().saturating_sub(rec.created_at) < 3600 {
            bail!("its locking transaction may still confirm: forget it once an hour has passed without it appearing");
        }
        self.bonds.bonds.retain(|b| b.coin_id() != coin_id);
        self.bonds.save(&self.wallet_path)
    }

    // ── Send machine ────────────────────────────────────────────────────

    /// STRICT SAFETY (ported from the CLI): before any signing session,
    /// reconcile every MSS key's leaf counter with chain + mempool state and
    /// fast-forward with a margin if the network has seen more signatures.
    async fn verify_mss_indices(&mut self) -> Result<()> {
        let Some(w) = self.wallet.as_mut() else { return Ok(()) };
        if w.data.mss_keys.is_empty() {
            return Ok(());
        }
        let (_, mempool_txs) = self.node.get_mempool_info().await;
        let mut dirty = false;
        for i in 0..w.data.mss_keys.len() {
            let master_pk = w.data.mss_keys[i].master_pk;
            let local = w.data.mss_keys[i].next_leaf;
            let chain_max = self.node.storage.query_mss_leaf_index(&master_pk).unwrap_or(0);
            let mempool_max = midstate::node::scan_txs_for_mss_index(&mempool_txs, &master_pk);
            let seen = chain_max.max(mempool_max);
            // Both sources bound leaf indices by the auth path now, so a value
            // past capacity means something is wrong. Adopting it, even
            // clamped, leaves the key nothing to sign with: refuse to sign.
            let capacity = 1u64.checked_shl(w.data.mss_keys[i].height).unwrap_or(u64::MAX);
            if seen > capacity {
                bail!(
                    "the network index reports leaf {seen} for MSS key {}, which has only {capacity} \
                     leaves; refusing to sign",
                    hex::encode(master_pk)
                );
            }
            if seen > local {
                let new_leaf = seen.saturating_add(MSS_SAFETY_MARGIN).min(capacity);
                tracing::warn!(
                    "MSS key {}: stale local index (network {seen}, local {local}) — fast-forwarding to {new_leaf}",
                    hex::encode(master_pk)
                );
                w.data.mss_keys[i].set_next_leaf(new_leaf);
                dirty = true;
            }
        }
        if dirty {
            // If this save fails we must not sign — surface the error.
            w.save().context("failed to persist MSS fast-forward; aborting before signing")?;
        }
        Ok(())
    }

    /// Decode a destination and reject it if its one-time key has already
    /// signed. Same consensus lookup as the send gate, run while typing so the
    /// problem surfaces before any value moves.
    async fn validate_address(&self, addr: &str) -> Result<Option<String>> {
        let dests = self.resolve_destinations(addr)?;
        for dest in &dests {
            if self.key_signed_on_chain(dest) {
                bail!(
                    "this address has already spent its one-time key — anything sent to it \
                     cannot be recovered"
                );
            }
        }
        Ok(midstate::core::names::is_name(addr)
            .then(|| midstate::core::encode_address_with_checksum(&dests[0])))
    }

    async fn start_send(&mut self, to: &str, amount: u64, private: bool) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing — sending against a stale coin set would fail");
        }
        let dests = self.resolve_destinations(to)?;
        self.start_send_to_many(to, &dests, amount, private).await
    }

    /// A send to one or more `dests`, shown as going to `to` (an address, a
    /// comma-separated list, or the name they were resolved from).
    /// When `dests.len() > 1`, routes denominations across distinct addresses
    /// via `plan_send_multi` (full self-PayJoin ambiguity).
    pub(super) async fn start_send_to_many(
        &mut self,
        to: &str,
        dests: &[[u8; 32]],
        amount: u64,
        private: bool,
    ) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing — sending against a stale coin set would fail");
        }
        if dests.is_empty() {
            bail!("at least one destination address is required");
        }
        self.ensure_restore_done()?;
        self.verify_mss_indices().await?;

        let state = self.node.get_state().await;

        for dest in dests {
            if self.key_signed_on_chain(dest) {
                bail!(
                    "that address has already spent its one-time key — anything sent there \
                     cannot be recovered. Ask the recipient for a fresh address."
                );
            }
        }

        let in_flight_ids = self.in_flight_inputs();
        let w = self.wallet.as_mut().unwrap();
        let live = w.spendable_now(&state, &in_flight_ids);

        let SendPlan { input_coin_ids, outputs, change_seeds, in_sum: _, fee, amount } =
            sendplan::plan_send_multi(w, &live, dests, amount)?;

        let (commitment, _salt) =
            w.prepare_commit(&input_coin_ids, &outputs, change_seeds, private, false)?;
        w.save()?; // pending commit + allocated change indices are now durable

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "solving commit proof-of-work".into(),
                amount,
                fee,
                to: to.trim().to_string(),
                updated_at: now_secs(),
            },
        );
        self.set_stage(commitment, SendStage::Committing, "solving commit proof-of-work");
        // Committed to paying `dests`: none of them is handed to another payment.
        self.forget_paid_addresses(dests);

        self.broadcast_commit(commitment).await?;
        Ok(hex::encode(commitment))
    }

    /// Grind the commit anti-spam PoW against current chain parameters and
    /// broadcast `Transaction::Commit`, then start the mined-watch monitor.
    async fn broadcast_commit(&mut self, commitment: [u8; 32]) -> Result<()> {
        let spam_nonce = solve_commit_pow(&self.node, commitment).await?;

        self.node
            .send_transaction(Transaction::Commit { commitment, spam_nonce })
            .await
            .context("commit broadcast failed")?;

        let reveal_not_before = self
            .wallet
            .as_ref()
            .and_then(|w| w.find_pending(&commitment))
            .map(|p| p.reveal_not_before)
            .unwrap_or(0);

        self.set_stage(commitment, SendStage::CommitPending, "waiting for commitment to be mined");
        self.spawn_commit_monitor(commitment, reveal_not_before);
        Ok(())
    }

    fn spawn_commit_monitor(&self, commitment: [u8; 32], reveal_not_before: u64) {
        let node = self.node.clone();
        let tx = self.self_tx.clone();
        tokio::spawn(async move {
            let deadline = tokio::time::Instant::now() + COMMIT_PATIENCE;
            loop {
                if tokio::time::Instant::now() >= deadline {
                    let _ = tx.send(Cmd::Internal(Internal::CommitStalled(commitment))).await;
                    return;
                }
                if node.check_commitment(commitment).await {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
            // Commitment is in chain state (not merely in the mempool — a
            // commit can be evicted or reorged out; state is what makes the
            // reveal spendable). Honor the privacy delay, then hand back.
            let wait = reveal_not_before.saturating_sub(now_secs());
            if wait > 0 {
                tokio::time::sleep(Duration::from_secs(wait)).await;
            }
            let _ = tx.send(Cmd::Internal(Internal::TryReveal(commitment))).await;
        });
    }

    fn spawn_reveal_monitor(&self, commitment: [u8; 32], first_input: [u8; 32]) {
        let node = self.node.clone();
        let tx = self.self_tx.clone();
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                // The send is on-chain when its first input has left the UTXO
                // set (same signal the CLI uses).
                if !node.check_coin(first_input).await {
                    let _ = tx.send(Cmd::Internal(Internal::RevealConfirmed(commitment))).await;
                    return;
                }
            }
        });
    }

    async fn retry_send(&mut self, id: &str) -> Result<()> {
        let commitment = parse_hex32(id)?;
        let Some(w) = self.wallet.as_ref() else { bail!("wallet is locked") };
        if w.find_pending(&commitment).is_none() {
            bail!("no pending send with that id");
        }
        if self.node.check_commitment(commitment).await {
            // Already mined — go straight to reveal.
            self.internal(Internal::TryReveal(commitment)).await;
        } else {
            self.set_stage(commitment, SendStage::Committing, "re-solving commit proof-of-work");
            self.broadcast_commit(commitment).await?;
        }
        Ok(())
    }

    /// On unlock: every persisted pending commit resumes at the right stage.
    async fn resume_pendings(&mut self) {
        let pendings: Vec<_> = self
            .wallet
            .as_ref()
            .map(|w| {
                w.pending()
                    .iter()
                    .map(|p| (p.commitment, p.reveal_not_before, p.input_coin_ids.clone(), p.outputs.clone()))
                    .collect()
            })
            .unwrap_or_default();

        for (commitment, reveal_not_before, inputs, outputs) in pendings {
            // Reconstruct meta for the UI: recipient amount = outputs minus
            // change; fee = input values minus output values (best effort).
            let (amount, fee) = match self.bonds.by_unbond(&commitment) {
                // The bond is not a wallet coin, so price it from its record.
                Some(b) => {
                    let out: u64 = outputs.iter().map(|o| o.value()).sum();
                    (out, b.value.saturating_sub(out))
                }
                None if self.rentals.by_cancel(&commitment).is_some() => {
                    let out: u64 = outputs.iter().map(|o| o.value()).sum();
                    let bond = self.rentals.by_cancel(&commitment).map_or(0, |o| o.offer.bond);
                    (out, bond.saturating_sub(out))
                }
                None if self.rentals.by_take(&commitment).is_some() => {
                    (self.rentals.by_take(&commitment).map_or(0, |r| r.offer.rent), 0)
                }
                None if self.is_plan_send(&commitment) => self.plans_meta(&commitment).unwrap_or((0, 0)),
                None => self
                    .wallet
                    .as_ref()
                    .map(|w| reconstruct_meta(w, &inputs, &outputs, &commitment))
                    .unwrap_or((0, 0)),
            };
            self.sends.insert(
                commitment,
                SendMeta {
                    stage: SendStage::CommitPending,
                    detail: "resumed after restart".into(),
                    amount,
                    fee,
                    to: String::new(),
                    updated_at: now_secs(),
                },
            );
            if self.node.check_commitment(commitment).await {
                let wait = reveal_not_before.saturating_sub(now_secs());
                if wait == 0 {
                    self.internal(Internal::TryReveal(commitment)).await;
                } else {
                    self.set_stage(commitment, SendStage::WaitingReveal, "resumed — waiting out reveal delay");
                    self.spawn_commit_monitor(commitment, reveal_not_before);
                }
            } else {
                self.set_stage(
                    commitment,
                    SendStage::Stalled,
                    "commitment not found on-chain after restart — retry to re-broadcast",
                );
            }
        }
    }

    async fn internal(&mut self, msg: Internal) {
        match msg {
            Internal::Tick => self.tick().await,
            Internal::PoolReply { id, reply } => self.pool_reply(id, reply),
            Internal::PlanGifts { id, coins } => self.plan_gifts_found(id, coins).await,
            Internal::Stamped { job, bits, nonce } => self.on_stamped(job, bits, nonce),
            Internal::CommitStalled(c) => {
                self.set_stage(
                    c,
                    SendStage::Stalled,
                    "commitment not mined yet — retry to re-broadcast, funds remain yours",
                );
            }
            Internal::TryReveal(c) => self.try_reveal(c).await,
            Internal::RevealConfirmed(c) => {
                // A cancelled offer's coin comes back as an unbond's does.
                let unbonded = self
                    .bonds
                    .by_unbond(&c)
                    .map(|b| b.value)
                    .or_else(|| self.rentals.by_cancel(&c).map(|o| o.offer.bond))
                    .or_else(|| self.plans_returned(&c));
                if let Some(w) = self.wallet.as_mut() {
                    let spent: Vec<[u8; 32]> = w
                        .find_pending(&c)
                        .map(|p| p.input_coin_ids.clone())
                        .unwrap_or_default();
                    match w.complete_reveal(&c) {
                        Ok(()) => {
                            if let Some(value) = unbonded {
                                // Coins coming back, not going out: the bond was
                                // never a wallet coin, so complete_reveal saw no
                                // inputs and recorded a send of nothing.
                                if let Some(h) = w.data.history.last_mut() {
                                    let out: u64 = h
                                        .outputs
                                        .iter()
                                        .filter_map(|id| w.data.coins.iter().find(|c| &c.coin_id == id))
                                        .map(|c| c.value)
                                        .sum();
                                    h.kind = "received".into();
                                    h.fee = value.saturating_sub(out);
                                }
                            }
                            let _ = w.save();
                            // The recipient's outputs were never ours to price,
                            // so this is the only moment the real amount exists.
                            if let Some(m) = self.sends.get(&c).filter(|_| unbonded.is_none()) {
                                if !spent.is_empty() {
                                    self.ledger.record_send(
                                        &spent,
                                        SendRecord {
                                            amount: m.amount,
                                            fee: m.fee,
                                            to: m.to.clone(),
                                            at: now_secs(),
                                        },
                                    );
                                    self.ledger.save(&self.wallet_path);
                                }
                            }
                            self.set_stage(c, SendStage::Confirmed, "spend confirmed on-chain");
                            self.rental_confirmed(c);
                            self.plans_confirmed(c);
                            let _ = self.events.send(WalletEvent::WalletChanged);
                        }
                        Err(e) => {
                            self.set_stage(c, SendStage::Failed, format!("bookkeeping failed: {e}"));
                        }
                    }
                }
            }
        }
    }

    async fn try_reveal(&mut self, commitment: [u8; 32]) {
        let Some(w) = self.wallet.as_mut() else { return };
        let Some(pending) = w.find_pending(&commitment).cloned() else { return };

        self.set_stage(commitment, SendStage::WaitingReveal, "signing reveal");

        if self.bonds.by_unbond(&commitment).is_some() {
            self.reveal_unbond(commitment, pending).await;
            return;
        }
        if self.rentals.by_take(&commitment).is_some() {
            self.reveal_take(commitment, pending).await;
            return;
        }
        if self.names.by_commit(&commitment).is_some() {
            self.reveal_name(commitment, pending).await;
            return;
        }
        if self.rentals.by_cancel(&commitment).is_some() {
            self.reveal_cancel(commitment, pending).await;
            return;
        }
        if self.is_plan_send(&commitment) {
            self.reveal_plan(commitment, pending).await;
            return;
        }

        // Last line of defence against one-time-key reuse (audit W6): never
        // sign for a WOTS input whose key the chain has already seen sign a
        // different commitment. A restored wallet has no record of the original
        // device's signatures, and coin selection only knows what this wallet
        // recorded. Re-signing the SAME commitment is safe (WOTS is
        // deterministic), so a resumed reveal still goes through.
        let reused: Vec<[u8; 32]> = {
            let w = self.wallet.as_ref().unwrap();
            let mss_addrs: HashSet<[u8; 32]> = w
                .mss_keys()
                .iter()
                .map(|m| midstate::core::compute_address(&m.master_pk))
                .collect();
            let mut v: Vec<[u8; 32]> = pending
                .input_coin_ids
                .iter()
                .filter_map(|id| w.find_coin(id))
                .filter(|c| !mss_addrs.contains(&c.address))
                .map(|c| c.address)
                .filter(|a| {
                    matches!(
                        self.node.storage.get_spent_commitment(a),
                        Ok(Some(prev)) if prev != commitment
                    )
                })
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        if !reused.is_empty() {
            let w = self.wallet.as_mut().unwrap();
            for c in w.data.coins.iter_mut() {
                if reused.contains(&c.address) {
                    c.wots_signed = true;
                }
            }
            // Nothing is signed, so dropping the commit loses nothing: the
            // other inputs stay spendable and the commitment simply expires.
            w.data.pending.retain(|p| p.commitment != commitment);
            let _ = w.save();
            let which = reused
                .iter()
                .map(|a| midstate::core::encode_address_with_checksum(a)[..12].to_string())
                .collect::<Vec<_>>()
                .join(", ");
            self.set_stage(
                commitment,
                SendStage::Failed,
                format!(
                    "refused to sign: the one-time key at {which} has already signed a different \
                     transaction on chain (most likely from another copy of this wallet). Signing \
                     again would expose it. Its coins are set aside; nothing was spent — send \
                     again to use your other coins."
                ),
            );
            let _ = self.events.send(WalletEvent::WalletChanged);
            return;
        }

        let w = self.wallet.as_mut().unwrap();
        let (input_reveals, witnesses) = match w.sign_reveal(&pending) {
            Ok(r) => r,
            Err(e) => {
                // Inputs are gone (stale commit) — drop it, as the CLI does.
                w.data.pending.retain(|p| p.commitment != commitment);
                let _ = w.save();
                self.set_stage(
                    commitment,
                    SendStage::Failed,
                    format!("could not build reveal: {e}. Stale commit removed; coins were not spent."),
                );
                return;
            }
        };

        // Persist signature side-effects (wots_signed flags, MSS leaf
        // advance) BEFORE broadcasting — a crash between broadcast and save
        // must never leave a signed key looking unsigned.
        if let Err(e) = w.save() {
            self.set_stage(commitment, SendStage::Failed, format!("could not persist wallet after signing: {e}"));
            return;
        }

        let first_input = pending.input_coin_ids[0];
        let tx = if pending.is_consolidate {
            let witness = witnesses.into_iter().next().expect("consolidate has one witness");
            Transaction::Consolidate {
                inputs: input_reveals,
                witness,
                outputs: pending.outputs.clone(),
                salt: pending.salt,
            }
        } else {
            Transaction::Reveal {
                inputs: input_reveals,
                witnesses,
                outputs: pending.outputs.clone(),
                salt: pending.salt,
            }
        };

        match self.node.send_transaction(tx).await {
            Ok(()) => {
                self.set_stage(commitment, SendStage::RevealPending, "reveal broadcast — waiting for confirmation");
                self.spawn_reveal_monitor(commitment, first_input);
            }
            Err(e) => {
                self.set_stage(
                    commitment,
                    SendStage::Failed,
                    format!("reveal broadcast failed: {e}. The signed reveal is preserved; retry when the node recovers."),
                );
            }
        }
    }


    // ── Consolidate / defrag / coin management ──────────────────────────

    /// Targeted full-range scan for specific addresses, importing anything
    /// the wallet was missing. This is the destructive-operation guard from
    /// the CLI: consolidation spends EVERY live coin at an address in one
    /// reveal (burning the one-time key), so unknown siblings must be found
    /// first or they are stranded forever.
    async fn scan_import_range(&mut self, addrs: Vec<[u8; 32]>, end: u64) -> Result<usize> {
        if addrs.is_empty() {
            return Ok(0);
        }
        let node = self.node.clone();
        let found = tokio::task::spawn_blocking(move || node.scan_addresses(&addrs, 0, end))
            .await
            .context("scan task panicked")??;
        // Unspent coins only: a long-spent coin is not a sibling that needs
        // co-spending, and imported it would sit in the balance forever.
        let state = self.node.get_state().await;
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        let mut imported = 0usize;
        for sc in found.iter().filter(|sc| state.coins.contains(&sc.coin_id)) {
            if let Ok(Some(_)) = w.import_scanned(sc.address, sc.value, sc.salt, None) {
                imported += 1;
            }
        }
        if imported > 0 {
            w.save()?;
            let _ = self.events.send(WalletEvent::WalletChanged);
        }
        Ok(imported)
    }

    /// Sweep every live coin at one address into a fresh reusable (MSS)
    /// address, as a consensus-level Consolidate transaction (one witness).
    /// Mirrors CLI `wallet consolidate` with the completeness guard always on.
    async fn consolidate(&mut self, address: &str) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing — consolidating against a stale coin set could burn coins");
        }
        let addr = midstate::core::types::parse_address_flexible(address).map_err(|e| anyhow!(e))?;
        self.ensure_restore_done()?;
        self.verify_mss_indices().await?;

        let state = self.node.get_state().await;
        let imported = self.scan_import_range(vec![addr], state.height).await?;
        if imported > 0 {
            tracing::info!("consolidate guard imported {imported} previously-unknown sibling coin(s)");
        }

        let is_mss_addr = self
            .wallet
            .as_ref()
            .unwrap()
            .mss_keys()
            .iter()
            .any(|m| midstate::core::compute_address(&m.master_pk) == addr);
        if !is_mss_addr && self.key_signed_on_chain(&addr) {
            bail!(
                "the one-time key at that address has already signed on chain; consolidating \
                 would sign with it a second time"
            );
        }
        let w = self.wallet.as_mut().unwrap();
        let mut live: Vec<[u8; 32]> = Vec::new();
        let mut total = 0u64;
        for c in w.coins() {
            if c.address == addr
                && state.coins.contains(&c.coin_id)
                && (is_mss_addr || !c.wots_signed)
            {
                live.push(c.coin_id);
                total += c.value;
            }
        }
        let maturing = midstate::wallet::maturing_in(&state, &live);
        if !maturing.is_empty() {
            if !is_mss_addr {
                // Its key signs once, and every coin there goes in that one
                // signature: the address waits for its youngest reward.
                let until = maturing.iter().filter_map(|id| state.coinbase_matures_at(id)).max().unwrap_or(0);
                bail!(
                    "a mining reward at that address is still maturing; its one-time key signs \
                     once, for every coin there, so consolidate it from block {until}"
                );
            }
            total -= w.hold_back_maturing(&mut live, &maturing);
        }
        if live.len() < 2 {
            bail!(
                "that address has {} live coin(s) — consolidation is for grouped sibling coins (2 or more)",
                live.len()
            );
        }
        if live.len() > midstate::core::types::MAX_CONSOLIDATE_INPUTS {
            bail!(
                "too many coins to consolidate in one transaction ({} > {})",
                live.len(),
                midstate::core::types::MAX_CONSOLIDATE_INPUTS
            );
        }

        let dest = w.generate_mss(DEFAULT_MSS_HEIGHT, Some("Consolidated sweep".into()))?;
        // The consolidate fee every wallet uses (`plan::consolidate_fee`).
        let fee = midstate::wallet::plan::consolidate_fee(live.len());
        if total <= fee {
            bail!("total value {total} at that address cannot cover the network fee of {fee}");
        }
        let out_val = total - fee;
        let mut outputs = Vec::new();
        for denom in midstate::core::decompose_value(out_val) {
            let salt: [u8; 32] = rand::random();
            outputs.push(midstate::core::OutputData::Standard { address: dest, value: denom, salt });
        }

        let (commitment, _salt) = w.prepare_commit(&live, &outputs, vec![], false, true)?;
        w.save()?;

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "consolidating — solving commit proof-of-work".into(),
                amount: out_val,
                fee,
                to: midstate::core::encode_address_with_checksum(&dest),
                updated_at: now_secs(),
            },
        );
        self.set_stage(commitment, SendStage::Committing, "consolidating — solving commit proof-of-work");
        self.broadcast_commit(commitment).await?;
        Ok(hex::encode(commitment))
    }

    /// Sweep one batch of fragmented single-use coins (across addresses)
    /// into a fresh reusable address. Mirrors CLI `wallet defrag`: the
    /// wallet's own planner picks an economical batch; run again for more.
    async fn defrag(&mut self, max_inputs: usize) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing — defragmenting against a stale coin set could burn coins");
        }
        self.ensure_restore_done()?;
        self.verify_mss_indices().await?;
        let state = self.node.get_state().await;

        let live_of = |w: &Wallet| -> Vec<[u8; 32]> {
            let mut live: Vec<[u8; 32]> = w
                .coins()
                .iter()
                .filter(|c| state.coins.contains(&c.coin_id))
                .map(|c| c.coin_id)
                .collect();
            // Rewards still maturing wait, with their one-time addresses.
            let maturing = midstate::wallet::maturing_in(&state, &live);
            w.hold_back_maturing(&mut live, &maturing);
            live
        };

        let (targets, live) = {
            let w = self.wallet.as_ref().unwrap();
            let live = live_of(w);
            let live_set: HashSet<[u8; 32]> = live.iter().copied().collect();
            let bundles = w.spendable_bundles(&live_set, false);
            if bundles.len() < 2 {
                return Ok(format!(
                    "No defragmentation needed — found {} fragmented bundle(s).",
                    bundles.len()
                ));
            }
            let mut t: Vec<[u8; 32]> = bundles.iter().map(|b| b.address).collect();
            t.sort_unstable();
            t.dedup();
            (t, live)
        };

        // Completeness guard across every address in play.
        let imported = self.scan_import_range(targets, state.height).await?;
        let live = if imported > 0 {
            tracing::info!("defrag guard imported {imported} previously-unknown sibling coin(s)");
            live_of(self.wallet.as_ref().unwrap())
        } else {
            live
        };

        let w = self.wallet.as_mut().unwrap();
        let policy = midstate::wallet::FeePolicy::STANDARD;
        let dest = w.generate_mss(DEFAULT_MSS_HEIGHT, Some("Defrag sweep".into()))?;
        let plan = match w.plan_defrag_batch(&live, dest, &policy, max_inputs)? {
            Some(p) => p,
            None => {
                return Ok(
                    "No economical batch: the remaining fragments are too small to cover their own signature fees."
                        .into(),
                )
            }
        };

        let out_val = plan.total_in.saturating_sub(plan.fee);
        let n_inputs = plan.input_coin_ids.len();
        let (commitment, _salt) =
            w.prepare_commit(&plan.input_coin_ids, &plan.outputs, vec![], false, false)?;
        w.save()?;

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "defragmenting — solving commit proof-of-work".into(),
                amount: out_val,
                fee: plan.fee,
                to: midstate::core::encode_address_with_checksum(&dest),
                updated_at: now_secs(),
            },
        );
        self.set_stage(commitment, SendStage::Committing, "defragmenting — solving commit proof-of-work");
        let remaining = plan.remaining_fragmented_coins;
        self.broadcast_commit(commitment).await?;

        Ok(if remaining > 1 {
            format!(
                "Defrag batch started: {} coins sweeping into a fresh reusable address (fee {}). ~{} fragmented coin(s) will remain — run defrag again once this confirms.",
                n_inputs, plan.fee, remaining
            )
        } else {
            format!(
                "Defrag batch started: sweeping into a fresh reusable address (fee {}). This should be the last batch.",
                plan.fee
            )
        })
    }

    /// Drop a stalled pending commit. Only allowed before anything is
    /// signed (stage Stalled = the commitment never entered chain state),
    /// so the coins are untouched and the one-time keys unsigned.
    async fn abandon_send(&mut self, id: &str) -> Result<()> {
        let commitment = parse_hex32(id)?;
        let stage = self.sends.get(&commitment).map(|m| m.stage);
        if stage != Some(SendStage::Stalled) {
            bail!("only stalled sends (commit never mined) can be abandoned safely");
        }
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        w.data.pending.retain(|p| p.commitment != commitment);
        w.save()?;
        self.set_stage(commitment, SendStage::Failed, "abandoned — coins remain unspent and selectable");
        let _ = self.events.send(WalletEvent::WalletChanged);
        Ok(())
    }

    /// Remove all wallet records for coins at an address (wallet-local only;
    /// the chain is unaffected). Mirrors CLI `wallet abandon`.
    fn abandon_address(&mut self, address: &str) -> Result<usize> {
        let addr = midstate::core::types::parse_address_flexible(address).map_err(|e| anyhow!(e))?;
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        let removed = w.abandon_coins_at_address(&addr)?;
        if removed > 0 {
            let _ = self.events.send(WalletEvent::WalletChanged);
        }
        Ok(removed)
    }

    /// Resolves (creating if needed) the address mining rewards are paid to.
    ///
    /// # Reasoning
    /// **This must be an MSS address, never WOTS.** A WOTS key signs exactly
    /// once. Mining accumulates many coinbase outputs at the payout address, and
    /// each input carries its own witness — so spending two coins that share a
    /// WOTS address means signing twice with the same key. That is key reuse,
    /// and the node's punishment-burn protocol confiscates the funds. MSS at
    /// `DEFAULT_MSS_HEIGHT` provides 2^h signatures, which is what makes an
    /// address safe to receive at repeatedly.
    ///
    /// The choice is persisted to a file rather than to a wallet label, because
    /// `Wallet::generate_mss` takes a `_label` and discards it — MSS keypairs
    /// carry no label field, so there is nothing in the wallet to search on.
    /// The stored address is re-validated against the wallet's own MSS keys on
    /// every load, so a restored or replaced wallet regenerates instead of
    /// silently mining to an address it cannot spend from.
    ///
    /// # Formal Specification
    /// ```text
    /// Pre:  wallet is unlocked
    /// Post: Ok(a) ⇒ a is an MSS address owned by this wallet
    ///               ∧ a was persisted, so later calls return the same a
    ///       stored address ∉ wallet ⇒ a fresh address is generated
    /// ```
    ///
    /// # Safety / Invariants
    /// - **Ownership is checked, not assumed.** An address read from disk is
    ///   only reused if it corresponds to a live MSS key in the open wallet.
    fn mining_payout_address(&mut self) -> Result<String> {
        let path = crate::mining::work_dir_for(&self.data_dir).join("payout_address");

        // Scoped so the immutable wallet borrow ends before new_address().
        let stored = {
            let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
            let owned: Vec<[u8; 32]> = w
                .mss_keys()
                .iter()
                .map(|m| midstate::core::compute_address(&m.master_pk))
                .collect();

            std::fs::read_to_string(&path).ok().and_then(|raw| {
                let addr = raw.trim().to_string();
                match midstate::core::types::parse_address_flexible(&addr) {
                    Ok(bytes) if owned.contains(&bytes) => Some(addr),
                    Ok(_) => {
                        tracing::warn!(
                            "stored mining payout address is not in this wallet; \
                             generating a new one"
                        );
                        None
                    }
                    Err(_) => None,
                }
            })
        };

        if let Some(addr) = stored {
            return Ok(addr);
        }

        // Label is passed as None deliberately: generate_mss discards it, and a
        // label that silently vanishes is worse than no label at all.
        let info = self.new_address(true, None)?;

        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Err(e) = std::fs::write(&path, &info.address) {
            // Non-fatal: mining still works, the address just won't be stable
            // across restarts.
            tracing::warn!("could not persist mining payout address: {e}");
        }

        let _ = self.events.send(WalletEvent::WalletChanged);
        Ok(info.address)
    }

    /// Schedules mining startup. Returns as soon as the request is accepted —
    /// the supervisor publishes progress through `mining_status`, because
    /// bringing a pool up and waiting for it to answer takes seconds and must
    /// not freeze every other wallet query while it happens.
    async fn start_mining_cmd(&mut self, threads: usize, backend: MinerBackend, pool_url: String) -> Result<()> {
        if self.wallet.is_none() {
            bail!("unlock the wallet before mining — rewards need somewhere to go");
        }
        let payout = self.mining_payout_address()?;
        let mdw = self.mdw_mining_args(&pool_url).await;
        if mdw.merge_rpc.is_none() {
            self.merge = None;
        }
        self.mining.start(payout, threads, backend, pool_url, mdw).await;
        Ok(())
    }

    /// Builds the status view, folding in live figures from the local pool's
    /// audit API. Child liveness is reaped here so a crashed hasher surfaces in
    /// the UI instead of showing "running" indefinitely.
    async fn mining_status_cmd(&mut self) -> MiningView {
        self.mining.poll().await;
        let st = self.mining.state().await;

        let last_error = match &st.phase {
            crate::mining::MiningPhase::Error(e) => Some(e.clone()),
            _ => None,
        };

        let mut view = MiningView {
            phase: st.phase.as_str().to_string(),
            message: st.message.clone(),
            available: crate::mining::MiningSupervisor::find_binary().is_ok(),
            payout_address: st.payout_address.clone(),
            pool_url: st.pool_url.clone(),
            default_pool_url: crate::mining::MiningSupervisor::default_pool_url(),
            local_pool: st.local_pool,
            threads: st.threads,
            backend: st.backend,
            max_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            uptime_secs: st.started_at.map(|t| t.elapsed().as_secs()).unwrap_or(0),
            last_error,
            ..Default::default()
        };

        if let Some(ps) = self.mining.audit_stats().await {
            view.hashrate = ps.hashrate;
            view.network_hashrate = ps.network_hashrate;
            view.network_share = ps.network_share;
            view.shares = ps.accepted;
            view.rejected = ps.rejected;
            view.score = ps.score;
            view.total_score = ps.total_score;
            view.blocks_found = ps.blocks_found;
            view.pool_blocks = ps.pool_blocks;
            view.active_miners = ps.active_miners;
            view.network_height = ps.network_height;
            view.block_reward = ps.block_reward;
            view.workers = ps.workers;
        }
        self.fill_mdw_view(&mut view, &st.mdw);
        view
    }

    fn import_coin_cmd(
        &mut self,
        seed_hex: &str,
        value: u64,
        salt_hex: &str,
        label: Option<String>,
    ) -> Result<String> {
        let seed = parse_hex32(seed_hex).context("seed must be 64 hex characters")?;
        let salt = parse_hex32(salt_hex).context("salt must be 64 hex characters")?;
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        let coin_id = w.import_coin(seed, value, salt, label)?;
        w.save()?;
        let _ = self.events.send(WalletEvent::WalletChanged);
        Ok(hex::encode(coin_id))
    }

    fn export_coin(&self, id: &str) -> Result<CoinExport> {
        let coin_id = parse_hex32(id)?;
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;
        let c = w.find_coin(&coin_id).ok_or_else(|| anyhow!("no such coin in this wallet"))?;
        Ok(CoinExport {
            coin_id: hex::encode(c.coin_id),
            address: midstate::core::encode_address_with_checksum(&c.address),
            value: c.value,
            seed: hex::encode(c.seed),
            salt: hex::encode(c.salt),
        })
    }

    // ── Chat ────────────────────────────────────────────────────────────
    // Chat is dictionary-coded: up to ten words, each an index into the
    // node's fixed CHAT_DICTIONARY, with per-message PoW mined BY THE NODE
    // (NodeHandle::send_chat triggers node-side mining). Attachments are the
    // future qbolt channel-message transport; walletd sends none yet.

    fn chat_send(&self, text: &str) -> Result<()> {
        let mut words: Vec<u8> = Vec::new();
        for raw in text.split_whitespace() {
            let idx = midstate::chat::CHAT_DICTIONARY
                .iter()
                .position(|w| {
                    let w: &str = w.as_ref();
                    w.eq_ignore_ascii_case(raw)
                })
                .ok_or_else(|| {
                    anyhow!("\u{201c}{raw}\u{201d} is not in the chat dictionary")
                })?;
            words.push(idx as u8);
        }
        if words.is_empty() {
            bail!("message is empty");
        }
        if words.len() > 10 {
            bail!("messages are at most ten words ({} given)", words.len());
        }
        self.node.send_chat(words, None, vec![])
    }

    async fn chat_history(&self) -> Vec<ChatView> {
        let me = self.node.local_peer_id().to_string();
        let hist = self.node.chat_history.read().await;
        hist.iter()
            // Swap adverts and negotiations ride the bus but are not
            // conversation; the Trade view shows what they carry.
            .filter(|m| crate::mwb_wire::parse(m).is_none())
            .map(|m| ChatView {
                sender: m.sender.clone(),
                text: m
                    .words
                    .iter()
                    .map(|&i| {
                        midstate::chat::CHAT_DICTIONARY
                            .get(i as usize)
                            .map(|w| -> &str { w.as_ref() })
                            .unwrap_or("?")
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
                timestamp: m.timestamp,
                nonce: m.nonce,
                reply_to: m.reply_to,
                attachments: m.attachments.len(),
                sealed: m.attachments.iter().any(|a| matches!(a, midstate::chat::ChatAttachment::EncryptedMessage(_))),
                mine: m.sender == me,
            })
            .collect()
    }


    // ── Q-Bolt channels ─────────────────────────────────────────────────

    fn ch_notice(&self, text: String) {
        let _ = self.events.send(WalletEvent::ChannelNotice { text });
    }

    /// This wallet's channel identity: the first MSS key (created on demand,
    /// mirroring the web wallet's "primary MSS pk").
    fn ensure_identity(&mut self) -> Result<[u8; 32]> {
        if let Some(pk) = self.book.identity_pk {
            let still_here = self
                .wallet
                .as_ref()
                .map(|w| w.mss_keys().iter().any(|m| m.master_pk == pk))
                .unwrap_or(false);
            if still_here {
                return Ok(pk);
            }
        }
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        let pk = if let Some(m) = w.mss_keys().first() {
            m.master_pk
        } else {
            w.generate_mss(DEFAULT_MSS_HEIGHT, Some("qbolt identity".into()))?;
            w.mss_keys().last().expect("just generated").master_pk
        };
        self.book.identity_pk = Some(pk);
        self.book.save(&self.wallet_path);
        Ok(pk)
    }

    fn identity_view(&mut self) -> Result<IdentityView> {
        let pk = self.ensure_identity()?;
        let remaining = self
            .wallet
            .as_ref()
            .and_then(|w| w.mss_keys().iter().find(|m| m.master_pk == pk))
            .map(|m| m.remaining())
            .unwrap_or(0);
        Ok(IdentityView { pk: hex::encode(pk), remaining_sigs: remaining })
    }

    /// Sign a 32-byte commitment with the identity MSS key. The leaf advance
    /// is persisted BEFORE the signature leaves this function — releasing a
    /// signature whose leaf could be reused after a crash breaks the scheme.
    fn sign_commitment(&mut self, msg: &[u8; 32]) -> Result<Vec<u8>> {
        let pk = self.ensure_identity()?;
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        let i = w
            .data
            .mss_keys
            .iter()
            .position(|m| m.master_pk == pk)
            .ok_or_else(|| anyhow!("channel identity key missing from wallet"))?;
        if w.data.mss_keys[i].remaining() <= channels::LEAF_RESERVE {
            bail!(
                "channel identity key is nearly exhausted ({} signatures left, {} reserved for closes) — settle channels before opening new activity",
                w.data.mss_keys[i].remaining(),
                channels::LEAF_RESERVE
            );
        }
        let sig = w.data.mss_keys[i].sign(msg)?;
        w.save().context("failed to persist MSS leaf advance; refusing to release signature")?;
        Ok(sig.to_bytes())
    }

    async fn channel_open(&mut self, peer_hex: &str, amount: u64, lifetime: u64) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing");
        }
        let peer = parse_hex32(peer_hex).context("peer pk must be 64 hex characters")?;
        let me = self.ensure_identity()?;
        if peer == me {
            bail!("cannot open a channel to your own identity");
        }
        if amount < channels::MIN_CAPACITY {
            bail!("channel capacity must be at least {} units", channels::MIN_CAPACITY);
        }
        let lifetime = lifetime.clamp(channels::MIN_LIFETIME, channels::MAX_LIFETIME);
        self.ensure_restore_done()?;
        self.verify_mss_indices().await?;
        let state = self.node.get_state().await;
        let expiry = state.height + lifetime;
        let chan_addr = qb::channel_address(&me, &peer, expiry);

        // Funding outputs with recorded salts — the whole point of the
        // fixed-output planner.
        let mut funding: Vec<qb::FundingCoin> = Vec::new();
        let mut recipient: Vec<midstate::core::OutputData> = Vec::new();
        for denom in midstate::core::decompose_value(amount) {
            let salt: [u8; 32] = rand::random();
            funding.push(qb::FundingCoin { value: denom, salt });
            recipient.push(midstate::core::OutputData::Standard {
                address: chan_addr,
                value: denom,
                salt,
            });
        }
        let id = qb::channel_id(&funding, &chan_addr)?;

        let in_flight = self.in_flight_inputs();
        let w = self.wallet.as_mut().unwrap();
        let live = w.spendable_now(&state, &in_flight);
        let plan = sendplan::plan_fixed_outputs(w, &live, recipient)?;
        let (commitment, _salt) =
            w.prepare_commit(&plan.input_coin_ids, &plan.outputs, plan.change_seeds, false, false)?;
        w.save()?;

        // Sign state 0 (everything-minus-fee to the sender) up front — it is
        // what the receiver holds so they can always settle honestly.
        let st0 = qb::build_state(&id, &me, &peer, expiry, &funding, amount - qb::CLOSE_FEE, 0, 0, &[], 0)?;
        let sig0 = self.sign_commitment(&st0.commitment)?;

        self.book.channels.push(ChannelRecord {
            id,
            role: Role::Sender,
            sender_pk: me,
            receiver_pk: peer,
            expiry,
            funding,
            capacity: amount,
            nonce: 0,
            sender_amt: amount - qb::CLOSE_FEE,
            receiver_amt: 0,
            htlcs: Vec::new(),
            sender_sig: sig0,
            pending_claims: Default::default(),
            failed_htlcs: Default::default(),
            acked: false,
            last_broadcast: 0,
            rebroadcasts: 0,
            opened_height: state.height,
            refund_attempt: 0,
            status: ChanStatus::Opening,
        });
        self.book.save(&self.wallet_path);

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "funding payment channel — solving commit proof-of-work".into(),
                amount,
                fee: plan.fee,
                to: hex::encode(chan_addr),
                updated_at: now_secs(),
            },
        );
        self.set_stage(commitment, SendStage::Committing, "funding payment channel — solving commit proof-of-work");
        self.broadcast_commit(commitment).await?;
        self.ch_notice(format!(
            "Opening channel {} — funding {} units on-chain, then announcing to the peer.",
            &hex::encode(id)[..12],
            amount
        ));
        Ok(hex::encode(id))
    }

    async fn channel_pay(&mut self, id_hex: &str, amount: u64) -> Result<()> {
        let id = parse_hex32(id_hex)?;
        let tip = self.node.get_state().await.height;
        let (sender_pk, receiver_pk, expiry, funding, nonce, sender_amt, receiver_amt) = {
            let rec = self.book.find(&id).ok_or_else(|| anyhow!("no such channel"))?;
            if rec.role != Role::Sender {
                bail!("only the channel sender can pay");
            }
            if rec.status != ChanStatus::Active {
                bail!("channel is not active");
            }
            if tip + channels::PAY_CUTOFF >= rec.expiry {
                bail!("too close to expiry to pay safely ({} blocks left)", rec.expiry.saturating_sub(tip));
            }
            if amount == 0 || amount > rec.sender_amt {
                bail!("amount must be between 1 and your channel balance ({})", rec.sender_amt);
            }
            (rec.sender_pk, rec.receiver_pk, rec.expiry, rec.funding.clone(), rec.nonce, rec.sender_amt, rec.receiver_amt)
        };
        let _ = (sender_pk, receiver_pk, expiry, funding, nonce);
        let draft = Draft {
            sender_amt: sender_amt - amount,
            receiver_amt: receiver_amt + amount,
            htlcs: self.book.find(&id).map(|r| r.htlcs.clone()).unwrap_or_default(),
        };
        self.sender_advance(id, draft, qb::wire::CMD_UPDATE, &[], tip).await?;
        self.ch_notice(format!("Paid {} units on channel {}.", amount, &id_hex[..12.min(id_hex.len())]));
        Ok(())
    }

    /// Build, sign, persist and transmit the next state on a channel we send
    /// on. Every off-chain balance change funnels through here so the nonce,
    /// signature, saved record and wire frame can never diverge.
    async fn sender_advance(
        &mut self,
        id: [u8; 32],
        draft: Draft,
        cmd: u8,
        route: &[[u8; 32]],
        tip: u64,
    ) -> Result<()> {
        let (sp, rp, expiry, funding, nonce) = {
            let r = self.book.find(&id).ok_or_else(|| anyhow!("no such channel"))?;
            if r.role != Role::Sender {
                bail!("not the sender on this channel");
            }
            (r.sender_pk, r.receiver_pk, r.expiry, r.funding.clone(), r.nonce)
        };
        if draft.htlcs.len() > qb::MAX_HTLCS {
            bail!("too many concurrent HTLCs on this channel");
        }
        let new_nonce = nonce + 1;
        let st = qb::build_state(
            &id, &sp, &rp, expiry, &funding,
            draft.sender_amt, draft.receiver_amt, new_nonce, &draft.htlcs, 0,
        )?;
        let sig = self.sign_commitment(&st.commitment)?;
        if let Some(r) = self.book.find_mut(&id) {
            r.nonce = new_nonce;
            r.sender_amt = draft.sender_amt;
            r.receiver_amt = draft.receiver_amt;
            r.htlcs = draft.htlcs.clone();
            r.sender_sig = sig.clone();
            r.acked = false;
            r.last_broadcast = tip;
            r.rebroadcasts = 0;
        }
        self.book.save(&self.wallet_path);

        // Route hints ride as extra Address attachments; the bus caps a frame
        // at 4 attachments and we already use two.
        let payload = qb::wire::pack_state(&qb::wire::StateWire {
            nonce: new_nonce,
            sender_amt: draft.sender_amt,
            receiver_amt: draft.receiver_amt,
            htlcs: draft.htlcs,
            sig,
        });
        let mut atts = channels::frame_attachments(id, payload, None);
        for pk in route.iter().take(2) {
            atts.push(midstate::chat::ChatAttachment::Address(*pk));
        }
        self.node.send_chat(vec![qb::wire::MARKER, cmd], None, atts)
    }

    async fn channel_close_cmd(&mut self, id_hex: &str) -> Result<()> {
        let id = parse_hex32(id_hex)?;
        let ok = matches!(
            self.book.find(&id).map(|r| (r.role, r.status.clone())),
            Some((Role::Receiver, ChanStatus::Active))
        );
        if !ok {
            bail!("only the receiver of an active channel can close it");
        }
        self.start_close(id).await
    }

    async fn channel_refund_cmd(&mut self, id_hex: &str) -> Result<()> {
        let id = parse_hex32(id_hex)?;
        let tip = self.node.get_state().await.height;
        {
            let rec = self.book.find(&id).ok_or_else(|| anyhow!("no such channel"))?;
            if rec.role != Role::Sender {
                bail!("only the channel sender can refund");
            }
            if tip < rec.expiry {
                bail!("refund unlocks at expiry — {} blocks to go", rec.expiry - tip);
            }
        }
        self.start_refund(id).await
    }

    /// Grind PoW for an externally-built commitment and broadcast the Commit.
    async fn commit_external(&self, commitment: [u8; 32]) -> Result<()> {
        let spam_nonce = solve_commit_pow(&self.node, commitment).await?;
        self.node
            .send_transaction(Transaction::Commit { commitment, spam_nonce })
            .await
            .context("commit broadcast failed")
    }

    async fn start_close(&mut self, id: [u8; 32]) -> Result<()> {
        let tip = self.node.get_state().await.height;
        let (sender_pk, receiver_pk, expiry, funding, nonce, sa, ra, ssig, htlcs) = {
            let rec = self.book.find(&id).ok_or_else(|| anyhow!("no such channel"))?;
            (rec.sender_pk, rec.receiver_pk, rec.expiry, rec.funding.clone(), rec.nonce, rec.sender_amt, rec.receiver_amt, rec.sender_sig.clone(), rec.htlcs.clone())
        };
        if ssig.is_empty() {
            bail!("no sender-signed state to close with");
        }
        let st = qb::build_state(&id, &sender_pk, &receiver_pk, expiry, &funding, sa, ra, nonce, &htlcs, 0)?;
        let receiver_sig = self.sign_commitment(&st.commitment)?;
        self.commit_external(st.commitment).await?;
        if let Some(rec) = self.book.find_mut(&id) {
            rec.status = ChanStatus::Closing {
                commitment: st.commitment,
                receiver_sig,
                revealed: false,
                started: tip,
            };
        }
        self.book.save(&self.wallet_path);
        self.ch_notice(format!(
            "Closing channel {} at state {} — commit broadcast, reveal follows once mined.",
            &hex::encode(id)[..12],
            nonce
        ));
        Ok(())
    }

    async fn start_refund(&mut self, id: [u8; 32]) -> Result<()> {
        let tip = self.node.get_state().await.height;
        let (sender_pk, receiver_pk, expiry, funding, attempt) = {
            let rec = self.book.find_mut(&id).ok_or_else(|| anyhow!("no such channel"))?;
            let a = rec.refund_attempt;
            rec.refund_attempt += 1; // persisted before signing: retries must be fresh
            (rec.sender_pk, rec.receiver_pk, rec.expiry, rec.funding.clone(), a)
        };
        self.book.save(&self.wallet_path);
        let st = qb::build_refund_state(&id, &sender_pk, &receiver_pk, expiry, &funding, attempt)?;
        let sender_sig = self.sign_commitment(&st.commitment)?;
        self.commit_external(st.commitment).await?;
        if let Some(rec) = self.book.find_mut(&id) {
            rec.status = ChanStatus::Refunding {
                commitment: st.commitment,
                sender_sig,
                revealed: false,
                started: tip,
            };
        }
        self.book.save(&self.wallet_path);
        self.ch_notice(format!(
            "Refunding expired channel {} — commit broadcast.",
            &hex::encode(id)[..12]
        ));
        Ok(())
    }

    fn channels_list(&self) -> Vec<ChannelView> {
        let tip = self.book.channels.iter().map(|c| c.opened_height).max().unwrap_or(0);
        let _ = tip; // tip comes from sync status on the UI side; blocks_left uses expiry only when sync known
        self.book
            .channels
            .iter()
            .map(|c| {
                let status = match &c.status {
                    ChanStatus::Opening => "opening — funding / awaiting peer ACK".to_string(),
                    ChanStatus::Active => "active".to_string(),
                    ChanStatus::Closing { revealed: false, .. } => "closing — commit pending".into(),
                    ChanStatus::Closing { revealed: true, .. } => "closing — reveal broadcast".into(),
                    ChanStatus::Closed => "closed".into(),
                    ChanStatus::Refunding { revealed: false, .. } => "refunding — commit pending".into(),
                    ChanStatus::Refunding { revealed: true, .. } => "refunding — reveal broadcast".into(),
                    ChanStatus::Refunded => "refunded".into(),
                    ChanStatus::Rejected(r) => format!("rejected: {r}"),
                };
                ChannelView {
                    id: hex::encode(c.id),
                    role: match c.role { Role::Sender => "sender", Role::Receiver => "receiver" }.into(),
                    peer: hex::encode(c.peer_pk(&self.book.identity_pk.unwrap_or([0; 32]))),
                    capacity: c.capacity,
                    sender_amt: c.sender_amt,
                    receiver_amt: c.receiver_amt,
                    my_balance: match c.role { Role::Sender => c.sender_amt, Role::Receiver => c.receiver_amt },
                    nonce: c.nonce,
                    acked: c.acked,
                    htlcs: c
                        .htlcs
                        .iter()
                        .map(|h| HtlcView {
                            hash: hex::encode(h.secret_hash),
                            amount: h.amount,
                            timeout: h.timeout,
                            claiming: c.pending_claims.contains_key(&hex::encode(h.secret_hash)),
                        })
                        .collect(),
                    expiry: c.expiry,
                    blocks_left: c.expiry as i64, // UI subtracts current height
                    status,
                }
            })
            .collect()
    }


    /// Per-tick channel work: process inbound wire frames, verify pending
    /// opens against the chain, drive rebroadcasts and the close/refund
    /// commit→reveal machines, and enforce the expiry autopilot.
    async fn tick_channels(&mut self, tip: u64) -> Result<()> {
        if self.wallet.is_none() {
            return Ok(());
        }
        let hist = self.node.chat_history.read().await.clone();
        let mut dirty = false;

        // ── Inbound frames ──────────────────────────────────────────────
        let frames: Vec<channels::Frame> = hist.iter().filter_map(channels::parse_frame).collect();
        for f in frames {
            if !self.book.mark_seen(f.ts, f.pow_nonce, &f.sender) {
                continue;
            }
            dirty = true;
            if let Err(e) = self.handle_frame(f, tip).await {
                tracing::debug!("channel frame ignored: {e:#}");
            }
        }

        let state = self.node.get_state().await;
        let me = self.book.identity_pk;

        // ── Pending inbound opens: promote once funding is on-chain ────
        let mut promote: Vec<usize> = Vec::new();
        let mut drop_idx: Vec<usize> = Vec::new();
        for (i, p) in self.book.pending_opens.iter().enumerate() {
            let addr = match me {
                Some(m) => qb::channel_address(&p.sender_pk, &m, p.expiry),
                None => continue,
            };
            let all_live = p
                .funding
                .iter()
                .all(|f| state.coins.contains(&midstate::core::compute_coin_id(&addr, f.value, &f.salt)));
            if all_live {
                promote.push(i);
            } else if tip.saturating_sub(p.first_seen) > channels::OPEN_VERIFY_BLOCKS {
                drop_idx.push(i);
            }
        }
        for i in promote.into_iter().rev() {
            let p = self.book.pending_opens.remove(i);
            dirty = true;
            if let Err(e) = self.accept_open(p, tip) {
                tracing::warn!("rejecting inbound channel open: {e:#}");
            }
        }
        for i in drop_idx.into_iter().rev() {
            let p = self.book.pending_opens.remove(i);
            dirty = true;
            self.ch_notice(format!(
                "Ignored a channel open from {} — its funding never appeared on-chain.",
                &hex::encode(p.sender_pk)[..12]
            ));
        }

        // ── Lifecycle decisions (immutable pass), then actions ─────────
        enum Act {
            SendOpen([u8; 32]),
            SendUpdate([u8; 32]),
            AutoClose([u8; 32]),
            AutoRefund([u8; 32]),
            Warn([u8; 32], u64),
            Reveal([u8; 32]),
            Settled([u8; 32]),
            RefundReveal([u8; 32]),
            RefundSettled([u8; 32]),
        }
        let mut acts: Vec<Act> = Vec::new();
        for c in &self.book.channels {
            let first_id = qb::channel_id(&c.funding, &qb::channel_address(&c.sender_pk, &c.receiver_pk, c.expiry));
            match &c.status {
                ChanStatus::Opening if c.role == Role::Sender => {
                    let addr = qb::channel_address(&c.sender_pk, &c.receiver_pk, c.expiry);
                    let live = c.funding.iter().all(|f| {
                        state.coins.contains(&midstate::core::compute_coin_id(&addr, f.value, &f.salt))
                    });
                    if tip >= c.expiry && live {
                        acts.push(Act::AutoRefund(c.id));
                    } else if live
                        && tip.saturating_sub(c.last_broadcast) >= channels::OPEN_REBROADCAST_EVERY
                        && c.rebroadcasts < channels::REBROADCAST_MAX
                    {
                        acts.push(Act::SendOpen(c.id));
                    }
                }
                ChanStatus::Active => {
                    if c.role == Role::Sender {
                        if tip >= c.expiry {
                            acts.push(Act::AutoRefund(c.id));
                        } else if !c.acked
                            && tip.saturating_sub(c.last_broadcast) >= channels::UPDATE_REBROADCAST_EVERY
                            && c.rebroadcasts < channels::REBROADCAST_MAX
                        {
                            acts.push(Act::SendUpdate(c.id));
                        }
                    } else {
                        if tip + channels::CLOSE_MARGIN >= c.expiry {
                            acts.push(Act::AutoClose(c.id));
                        } else if tip + channels::WARN_MARGIN >= c.expiry && !c.acked {
                            // `acked` is repurposed receiver-side as "warned".
                            acts.push(Act::Warn(c.id, c.expiry - tip));
                        }
                    }
                }
                ChanStatus::Closing { commitment, revealed, .. } => {
                    if !*revealed {
                        if self.node.check_commitment(*commitment).await {
                            acts.push(Act::Reveal(c.id));
                        }
                    } else if let Ok(fid) = first_id {
                        if !state.coins.contains(&fid) {
                            acts.push(Act::Settled(c.id));
                        }
                    }
                }
                ChanStatus::Refunding { commitment, revealed, .. } => {
                    if !*revealed {
                        if self.node.check_commitment(*commitment).await {
                            acts.push(Act::RefundReveal(c.id));
                        }
                    } else if let Ok(fid) = first_id {
                        if !state.coins.contains(&fid) {
                            acts.push(Act::RefundSettled(c.id));
                        }
                    }
                }
                _ => {}
            }
        }

        for act in acts {
            dirty = true;
            match act {
                Act::SendOpen(id) => {
                    let (expiry, funding, sig0, me_pk) = {
                        let r = self.book.find(&id).unwrap();
                        (r.expiry, r.funding.clone(), r.sender_sig.clone(), r.sender_pk)
                    };
                    let _ = channels::send_frame(
                        &self.node,
                        qb::wire::CMD_OPEN,
                        id,
                        qb::wire::pack_open(expiry, &funding, &sig0),
                        Some(me_pk),
                    );
                    if let Some(r) = self.book.find_mut(&id) {
                        r.last_broadcast = tip;
                        r.rebroadcasts += 1;
                    }
                }
                Act::SendUpdate(id) => {
                    let (nonce, sa, ra, sig) = {
                        let r = self.book.find(&id).unwrap();
                        (r.nonce, r.sender_amt, r.receiver_amt, r.sender_sig.clone())
                    };
                    let _ = channels::send_frame(
                        &self.node,
                        qb::wire::CMD_UPDATE,
                        id,
                        qb::wire::pack_state(&qb::wire::StateWire {
                            nonce, sender_amt: sa, receiver_amt: ra, htlcs: vec![], sig,
                        }),
                        None,
                    );
                    if let Some(r) = self.book.find_mut(&id) {
                        r.last_broadcast = tip;
                        r.rebroadcasts += 1;
                    }
                }
                Act::AutoClose(id) => {
                    if let Err(e) = self.start_close(id).await {
                        tracing::warn!("auto-close failed: {e:#}");
                    }
                }
                Act::AutoRefund(id) => {
                    if let Err(e) = self.start_refund(id).await {
                        tracing::warn!("auto-refund failed: {e:#}");
                    }
                }
                Act::Warn(id, left) => {
                    self.ch_notice(format!(
                        "Channel {} expires in {} blocks — it will auto-close {} blocks before expiry.",
                        &hex::encode(id)[..12], left, channels::CLOSE_MARGIN
                    ));
                    if let Some(r) = self.book.find_mut(&id) {
                        r.acked = true; // receiver-side: warned once
                    }
                }
                Act::Reveal(id) => {
                    let (sp, rp, expiry, funding, nonce, sa, ra, ssig, rsig, hl) = {
                        let r = self.book.find(&id).unwrap();
                        let rsig = match &r.status {
                            ChanStatus::Closing { receiver_sig, .. } => receiver_sig.clone(),
                            _ => continue,
                        };
                        (r.sender_pk, r.receiver_pk, r.expiry, r.funding.clone(), r.nonce, r.sender_amt, r.receiver_amt, r.sender_sig.clone(), rsig, r.htlcs.clone())
                    };
                    match (|| -> Result<Transaction> {
                        let st = qb::build_state(&id, &sp, &rp, expiry, &funding, sa, ra, nonce, &hl, 0)?;
                        let (inputs, witnesses) = qb::close_reveal(&sp, &rp, expiry, &funding, &st, &ssig, &rsig)?;
                        Ok(Transaction::Reveal { inputs, witnesses, outputs: st.outputs, salt: st.salt })
                    })() {
                        Ok(tx) => {
                            if self.node.send_transaction(tx).await.is_ok() {
                                if let Some(r) = self.book.find_mut(&id) {
                                    if let ChanStatus::Closing { revealed, .. } = &mut r.status {
                                        *revealed = true;
                                    }
                                }
                                self.ch_notice(format!("Channel {} close reveal broadcast.", &hex::encode(id)[..12]));
                            }
                        }
                        Err(e) => tracing::warn!("close reveal build failed: {e:#}"),
                    }
                }
                Act::RefundReveal(id) => {
                    let (sp, rp, expiry, funding, attempt, sig) = {
                        let r = self.book.find(&id).unwrap();
                        let sig = match &r.status {
                            ChanStatus::Refunding { sender_sig, .. } => sender_sig.clone(),
                            _ => continue,
                        };
                        (r.sender_pk, r.receiver_pk, r.expiry, r.funding.clone(), r.refund_attempt.saturating_sub(1), sig)
                    };
                    match (|| -> Result<Transaction> {
                        let st = qb::build_refund_state(&id, &sp, &rp, expiry, &funding, attempt)?;
                        let (inputs, witnesses) = qb::refund_reveal(&sp, &rp, expiry, &funding, &st, &sig)?;
                        Ok(Transaction::Reveal { inputs, witnesses, outputs: st.outputs, salt: st.salt })
                    })() {
                        Ok(tx) => {
                            if self.node.send_transaction(tx).await.is_ok() {
                                if let Some(r) = self.book.find_mut(&id) {
                                    if let ChanStatus::Refunding { revealed, .. } = &mut r.status {
                                        *revealed = true;
                                    }
                                }
                                self.ch_notice(format!("Channel {} refund reveal broadcast.", &hex::encode(id)[..12]));
                            }
                        }
                        Err(e) => tracing::warn!("refund reveal build failed: {e:#}"),
                    }
                }
                Act::Settled(id) => {
                    let nonce = self.book.find(&id).map(|r| r.nonce).unwrap_or(0);
                    if let Some(r) = self.book.find_mut(&id) {
                        r.status = ChanStatus::Closed;
                    }
                    let _ = channels::send_frame(&self.node, qb::wire::CMD_CLOSED, id, qb::wire::pack_u32(nonce, &[]), None);
                    self.ch_notice(format!(
                        "Channel {} settled on-chain — your share arrives via the normal wallet scan.",
                        &hex::encode(id)[..12]
                    ));
                    let _ = self.events.send(WalletEvent::WalletChanged);
                }
                Act::RefundSettled(id) => {
                    if let Some(r) = self.book.find_mut(&id) {
                        r.status = ChanStatus::Refunded;
                    }
                    self.ch_notice(format!(
                        "Channel {} refunded — the full balance (minus fee) returns to your wallet.",
                        &hex::encode(id)[..12]
                    ));
                    let _ = self.events.send(WalletEvent::WalletChanged);
                }
            }
        }

        // Advertise, if we route for others. Roughly every 500 blocks — often
        // enough to be discoverable, rare enough that the per-message
        // proof-of-work is not a burden.
        if self.book.hub.forward && tip.saturating_sub(self.book.last_hub_ad) >= 500 {
            let outbound: u64 = self
                .book
                .channels
                .iter()
                .filter(|c| c.role == Role::Sender && c.status == ChanStatus::Active)
                .map(|c| c.sender_amt)
                .sum();
            if outbound > 0 {
                let me_pk = self.ensure_identity()?;
                let mut atts = channels::frame_attachments(
                    rand::random(),
                    qb::wire::pack_hub(outbound, channels::MIN_CAPACITY, qb::HOP_FEE),
                    None,
                );
                atts.push(midstate::chat::ChatAttachment::Address(me_pk));
                if self
                    .node
                    .send_chat(vec![qb::wire::MARKER, qb::wire::CMD_HUB], None, atts)
                    .is_ok()
                {
                    self.book.last_hub_ad = tip;
                    dirty = true;
                }
            }
        }

        if dirty {
            self.book.save(&self.wallet_path);
        }
        Ok(())
    }

    async fn handle_frame(&mut self, f: channels::Frame, tip: u64) -> Result<()> {
        use qb::wire as w;
        let me = self.ensure_identity()?;
        let Some(id) = f.channel_id else { return Ok(()) };
        match f.cmd {
            w::CMD_OPEN => {
                let sender_pk = f.address.ok_or_else(|| anyhow!("OPEN without sender pk"))?;
                if sender_pk == me {
                    return Ok(()); // our own broadcast echo
                }
                if let Some(rec) = self.book.find(&id) {
                    if rec.role == Role::Receiver {
                        let _ = channels::send_frame(&self.node, w::CMD_ACK, id, w::pack_u32(rec.nonce, &[]), None);
                    }
                    return Ok(());
                }
                if self.book.pending_opens.iter().any(|p| p.id == id) {
                    return Ok(());
                }
                let payload = f.payload.ok_or_else(|| anyhow!("OPEN without payload"))?;
                let (expiry, funding, sig0) =
                    qb::wire::unpack_open(&payload).ok_or_else(|| anyhow!("unreadable OPEN (version mismatch?)"))?;
                if expiry <= tip + channels::MIN_LIFE_AT_ACCEPT {
                    bail!("open rejected: expires too soon");
                }
                if expiry > tip + channels::MAX_LIFETIME + 1440 {
                    bail!("open rejected: expiry too far out");
                }
                let addr = qb::channel_address(&sender_pk, &me, expiry);
                if qb::channel_id(&funding, &addr)? != id {
                    bail!("open rejected: channel id does not match funding");
                }
                if !self.book.hub.auto_accept {
                    bail!("inbound channel opens are turned off in settings");
                }
                self.book.pending_opens.push(PendingOpen {
                    id, sender_pk, expiry, funding, sig0, first_seen: tip,
                });
                self.ch_notice(format!(
                    "Incoming channel open from {} — verifying its funding on-chain…",
                    &hex::encode(sender_pk)[..12]
                ));
            }
            w::CMD_UPDATE | w::CMD_HTLC_ADD => {
                let payload = f.payload.clone().ok_or_else(|| anyhow!("UPDATE without payload"))?;
                let st = qb::wire::unpack_state(&payload).ok_or_else(|| anyhow!("unreadable state"))?;
                let Some(rec) = self.book.find(&id) else {
                    let _ = channels::send_frame(
                        &self.node, w::CMD_REJECT, id,
                        w::pack_u32(0, &[qb::fail::UNKNOWN_CHANNEL]), None,
                    );
                    return Ok(());
                };
                if rec.role != Role::Receiver || rec.status != ChanStatus::Active {
                    return Ok(());
                }
                if st.nonce <= rec.nonce {
                    // Stale or replayed — re-ACK so a sender waiting on us stops resending.
                    let _ = channels::send_frame(&self.node, w::CMD_ACK, id, w::pack_u32(rec.nonce, &[]), None);
                    return Ok(());
                }
                // Spilman monotonicity: our claimable balance may never shrink.
                // (HTLC adds leave receiver_amt untouched and only reduce the
                // sender's side, so this holds across every legitimate change.)
                if st.receiver_amt < rec.receiver_amt {
                    bail!("state pays the receiver LESS — refusing");
                }
                if st.htlcs.len() > qb::MAX_HTLCS {
                    let _ = channels::send_frame(
                        &self.node, w::CMD_REJECT, id,
                        w::pack_u32(st.nonce, &[qb::fail::NO_ROUTE]), None,
                    );
                    return Ok(());
                }
                let (sp, expiry, funding, prev_recv, prev_htlcs) = (
                    rec.sender_pk, rec.expiry, rec.funding.clone(), rec.receiver_amt, rec.htlcs.clone(),
                );
                let rebuilt = qb::build_state(
                    &id, &sp, &me, expiry, &funding,
                    st.sender_amt, st.receiver_amt, st.nonce, &st.htlcs, 0,
                )?;
                let sig = midstate::core::mss::MssSignature::from_bytes(&st.sig)
                    .map_err(|_| anyhow!("undecodable sender signature"))?;
                if !midstate::core::mss::verify(&sig, &rebuilt.commitment, &sp) {
                    bail!("sender signature does not verify");
                }

                let delta = st.receiver_amt - prev_recv;
                let added: Vec<qb::Htlc> = st
                    .htlcs
                    .iter()
                    .filter(|h| !prev_htlcs.iter().any(|p| p.secret_hash == h.secret_hash))
                    .cloned()
                    .collect();
                let live: Vec<String> =
                    st.htlcs.iter().map(|h| hex::encode(h.secret_hash)).collect();
                if let Some(r) = self.book.find_mut(&id) {
                    r.nonce = st.nonce;
                    r.sender_amt = st.sender_amt;
                    r.receiver_amt = st.receiver_amt;
                    r.htlcs = st.htlcs.clone();
                    r.sender_sig = st.sig;
                    // Anything that left the state is settled: stop tracking it.
                    r.pending_claims.retain(|h, _| live.contains(h));
                    r.failed_htlcs.retain(|h, _| live.contains(h));
                }
                self.book.save(&self.wallet_path); // persist BEFORE the ACK leaves
                let _ = channels::send_frame(&self.node, w::CMD_ACK, id, w::pack_u32(st.nonce, &[]), None);

                if delta > 0 {
                    self.ch_notice(format!(
                        "Received {} units over channel {}.",
                        delta, &hex::encode(id)[..12]
                    ));
                }
                let route: Vec<[u8; 32]> = f.addresses.clone();
                for h in added {
                    if let Err(e) = self.on_htlc_added(id, h, &route, me, tip).await {
                        tracing::warn!("htlc handling failed: {e:#}");
                    }
                }
            }
            w::CMD_HTLC_CLAIM => {
                let payload = f.payload.ok_or_else(|| anyhow!("CLAIM without payload"))?;
                let (_, extra) = qb::wire::unpack_u32(&payload).ok_or_else(|| anyhow!("unreadable CLAIM"))?;
                if extra.len() < 32 {
                    bail!("CLAIM without a hash");
                }
                let hash: [u8; 32] = extra[..32].try_into().unwrap();
                let secret = f.secret.ok_or_else(|| anyhow!("CLAIM without a preimage"))?;
                if qb::hash_bytes(&secret) != hash {
                    bail!("preimage does not match the hash");
                }
                self.on_claim(id, hash, secret, tip).await?;
            }
            w::CMD_HTLC_FAIL => {
                let payload = f.payload.ok_or_else(|| anyhow!("FAIL without payload"))?;
                let (_, extra) = qb::wire::unpack_u32(&payload).ok_or_else(|| anyhow!("unreadable FAIL"))?;
                if extra.len() < 33 {
                    bail!("malformed FAIL");
                }
                let hash: [u8; 32] = extra[..32].try_into().unwrap();
                self.on_fail(id, hash, extra[32], tip).await?;
            }
            w::CMD_INVOICE_REQ => {
                // `id` is an opaque request id minted by the requester, not a channel.
                let target = f.address.ok_or_else(|| anyhow!("invoice request without a target"))?;
                if target != me {
                    return Ok(());
                }
                let payload = f.payload.ok_or_else(|| anyhow!("invoice request without payload"))?;
                let (_, extra) = qb::wire::unpack_u32(&payload).ok_or_else(|| anyhow!("unreadable request"))?;
                if extra.len() < 8 {
                    bail!("invoice request without an amount");
                }
                let amount = u64::from_le_bytes(extra[..8].try_into().unwrap());
                self.answer_invoice_request(id, amount, tip).await?;
            }
            w::CMD_INVOICE => {
                let Some((payee, want)) = self.book.inv_reqs.get(&hex::encode(id)).copied() else {
                    return Ok(());
                };
                let payload = f.payload.ok_or_else(|| anyhow!("invoice without payload"))?;
                let inv = qb::wire::unpack_invoice(&payload).ok_or_else(|| anyhow!("unreadable invoice"))?;
                if inv.amount != want {
                    bail!("invoice amount does not match the request");
                }
                // The bus is public: without this check anyone could race a
                // forged invoice (their hash, their hints) at our request.
                let commit = qb::invoice_commit(&payee, &inv.hash, inv.amount, inv.expiry, &inv.hints);
                let sig = midstate::core::mss::MssSignature::from_bytes(&inv.sig)
                    .map_err(|_| anyhow!("undecodable invoice signature"))?;
                if !midstate::core::mss::verify(&sig, &commit, &payee) {
                    bail!("invoice signature does not verify — refusing to pay");
                }
                self.book.inv_reqs.remove(&hex::encode(id));
                self.book.save(&self.wallet_path);
                if let Err(e) = self
                    .pay_resolved(payee, inv.hash, inv.amount, inv.expiry, inv.hints, tip)
                    .await
                {
                    self.ch_notice(format!("Payment failed: {e}"));
                }
            }
            w::CMD_ACK => {
                let payload = f.payload.ok_or_else(|| anyhow!("ACK without payload"))?;
                let (n, _) = qb::wire::unpack_u32(&payload).ok_or_else(|| anyhow!("unreadable ACK"))?;
                let mut confirmed = false;
                if let Some(r) = self.book.find_mut(&id) {
                    if r.role == Role::Sender && n >= r.nonce {
                        r.acked = true;
                        if r.status == ChanStatus::Opening {
                            r.status = ChanStatus::Active;
                            confirmed = true;
                        }
                    }
                }
                if confirmed {
                    self.ch_notice(format!(
                        "Channel {} confirmed by the peer — ready to pay.",
                        &hex::encode(id)[..12]
                    ));
                    let peer = self.book.find(&id).map(|r| r.receiver_pk);
                    if let Some(pk) = peer {
                        if let Err(e) = self.deliver_parked(pk, tip).await {
                            tracing::warn!("parked delivery: {e:#}");
                        }
                    }
                }
            }
            w::CMD_CLOSE_REQ => {
                let is_recv_active = matches!(
                    self.book.find(&id).map(|r| (r.role, r.status.clone())),
                    Some((Role::Receiver, ChanStatus::Active))
                );
                if is_recv_active {
                    self.ch_notice(format!("Peer asked to close channel {} — closing.", &hex::encode(id)[..12]));
                    let _ = self.start_close(id).await;
                }
            }
            w::CMD_CLOSED => {
                let mut changed = false;
                if let Some(r) = self.book.find_mut(&id) {
                    if !matches!(r.status, ChanStatus::Closed | ChanStatus::Refunded) {
                        r.status = ChanStatus::Closed;
                        changed = true;
                    }
                }
                if changed {
                    self.ch_notice(format!(
                        "Peer settled channel {} on-chain — your balance returns via the wallet scan.",
                        &hex::encode(id)[..12]
                    ));
                    let _ = self.events.send(WalletEvent::WalletChanged);
                }
            }
            w::CMD_REJECT => {
                let mut note = None;
                if let Some(r) = self.book.find_mut(&id) {
                    if r.status == ChanStatus::Opening {
                        r.status = ChanStatus::Rejected("peer rejected the open".into());
                        note = Some(format!("Channel {} was rejected by the peer.", &hex::encode(id)[..12]));
                    }
                }
                if let Some(n) = note {
                    self.ch_notice(n);
                }
            }
            w::CMD_ADDR_REQ => {
                let target = f.address.ok_or_else(|| anyhow!("address request without a target"))?;
                if target != me {
                    return Ok(());
                }
                let want = f
                    .payload
                    .as_deref()
                    .and_then(qb::wire::unpack_u32)
                    .map(|(n, _)| n as usize)
                    .unwrap_or(1);
                self.answer_address_request(id, tip, want, None).await?;
            }
            w::CMD_ADDR_REQ_SEALED => {
                // Sealed to a KEM key and naming no one: every wallet sees it,
                // only the one it is sealed to opens it.
                let payload = f.payload.ok_or_else(|| anyhow!("sealed address request without payload"))?;
                let opened = qb::open_address_request(self.kem_keys()?, &id, &payload);
                let Some((want, exchange)) = opened else { return Ok(()) };
                self.answer_address_request(id, tip, want as usize, Some(exchange)).await?;
            }
            w::CMD_ADDR_SEALED => {
                let key = hex::encode(id);
                let Some((peer, exchange, _)) = self.ident.sealed_reqs.get(&key) else {
                    return Ok(());
                };
                let payload = f.payload.ok_or_else(|| anyhow!("sealed address reply without payload"))?;
                // Only the holder of the key the request was sealed to (the
                // name's `kem` record) could seal this: no signature needed.
                let (addrs, expiry) = qb::open_address_reply(exchange, &payload)
                    .ok_or_else(|| anyhow!("sealed address reply does not open — ignoring"))?;
                let peer = *peer;
                if expiry <= tip {
                    bail!("sealed address reply has already expired");
                }
                self.ident.sealed_reqs.remove(&key);
                self.note_sealed_answerer(&peer);
                let encoded = addrs
                    .iter()
                    .map(midstate::core::encode_address_with_checksum)
                    .collect::<Vec<_>>()
                    .join(",");
                self.book.peer_addrs.insert(hex::encode(peer), (encoded.clone(), expiry));
                self.book.save(&self.wallet_path);
                if self.ident.ui_addr_reqs.remove(&key) {
                    let _ = self.events.send(WalletEvent::PeerAddress { peer: hex::encode(peer), address: encoded });
                }
            }
            w::CMD_CHAN_REQ => {
                // A peer wants a lane from us. Only the sender can pay in a
                // unidirectional channel, so this is the only way a buyer can
                // get instant settlement from a seller they have not met.
                let requester = f.address.ok_or_else(|| anyhow!("channel request without a key"))?;
                if requester == me {
                    return Ok(());
                }
                let payload = f.payload.ok_or_else(|| anyhow!("channel request without payload"))?;
                let (want, _) = qb::wire::unpack_u32(&payload)
                    .ok_or_else(|| anyhow!("unreadable channel request"))?;
                let want = (want as u64).max(channels::MIN_CAPACITY);

                let decline = |code: u8| qb::wire::pack_u32(code as u32, &[]);
                if !self.book.hub.auto_open_on_request {
                    let _ = channels::send_frame(&self.node, w::CMD_CHAN_DECLINE, id, decline(1), None);
                    self.ch_notice(format!(
                        "{} asked for a payment channel. Turn on \"open channels on request\" \
                         under Channels to accept automatically.",
                        &hex::encode(requester)[..12]
                    ));
                    return Ok(());
                }
                if want > self.book.hub.max_auto_capacity {
                    let _ = channels::send_frame(&self.node, w::CMD_CHAN_DECLINE, id, decline(2), None);
                    return Ok(());
                }
                // Budget guard: a stream of individually-acceptable requests
                // must not be able to drain the wallet.
                let committed: u64 = self
                    .book
                    .channels
                    .iter()
                    .filter(|c| {
                        c.role == Role::Sender
                            && matches!(c.status, ChanStatus::Opening | ChanStatus::Active)
                    })
                    .map(|c| c.capacity)
                    .sum();
                if committed + want > self.book.hub.auto_capacity_budget {
                    let _ = channels::send_frame(&self.node, w::CMD_CHAN_DECLINE, id, decline(3), None);
                    self.ch_notice(
                        "Declined a channel request — it would exceed your automatic capacity \
                         budget."
                            .into(),
                    );
                    return Ok(());
                }
                if self.book.channels.iter().any(|c| {
                    c.role == Role::Sender
                        && c.receiver_pk == requester
                        && matches!(c.status, ChanStatus::Opening | ChanStatus::Active)
                }) {
                    return Ok(()); // already have a lane to them
                }
                match self
                    .channel_open(&hex::encode(requester), want, channels::DEFAULT_LIFETIME)
                    .await
                {
                    Ok(_) => self.ch_notice(format!(
                        "Opening a {} unit channel to {} on request — they can be paid instantly \
                         once it confirms.",
                        want,
                        &hex::encode(requester)[..12]
                    )),
                    Err(e) => {
                        tracing::warn!("auto channel open failed: {e:#}");
                        let _ = channels::send_frame(&self.node, w::CMD_CHAN_DECLINE, id, decline(4), None);
                    }
                }
            }
            w::CMD_HUB => {
                let who = f.address.ok_or_else(|| anyhow!("hub advert without a key"))?;
                if who == me {
                    return Ok(()); // our own broadcast
                }
                let payload = f.payload.ok_or_else(|| anyhow!("hub advert without payload"))?;
                let (outbound, min_capacity, hop_fee) = qb::wire::unpack_hub(&payload)
                    .ok_or_else(|| anyhow!("unreadable hub advert"))?;
                // Recorded as a claim, never as a fact — nothing here is
                // verifiable until a channel is actually opened.
                self.book.hubs.insert(
                    hex::encode(who),
                    channels::HubAd { outbound, min_capacity, hop_fee, heard: tip },
                );
                if self.book.hubs.len() > 200 {
                    // Keep only what was heard recently.
                    let cutoff = tip.saturating_sub(20_000);
                    self.book.hubs.retain(|_, h| h.heard >= cutoff);
                }
            }
            w::CMD_CHAN_DECLINE => {
                let payload = f.payload.unwrap_or_default();
                let code = qb::wire::unpack_u32(&payload).map(|(c, _)| c).unwrap_or(0);
                self.ch_notice(format!(
                    "Your channel request was declined: {}.",
                    match code {
                        1 => "the peer does not open channels on request",
                        2 => "the amount was above what they will open automatically",
                        3 => "they have reached their automatic capacity limit",
                        _ => "they could not open one right now",
                    }
                ));
            }
            w::CMD_ADDR => {
                // `id` is the request id we minted, so an unsolicited reply is
                // ignored outright.
                let Some(peer) = self.book.addr_reqs.get(&hex::encode(id)).copied() else {
                    return Ok(());
                };
                let payload = f.payload.ok_or_else(|| anyhow!("address reply without payload"))?;
                let (addr, expiry, sig_bytes) = qb::wire::unpack_address(&payload)
                    .ok_or_else(|| anyhow!("unreadable address reply"))?;
                if expiry <= tip {
                    bail!("address reply has already expired");
                }
                let commit = qb::address_commit(&peer, &id, &addr, expiry);
                let sig = midstate::core::mss::MssSignature::from_bytes(&sig_bytes)
                    .map_err(|_| anyhow!("undecodable signature on address reply"))?;
                // The bus is public: without this, anyone could answer our
                // request with an address of their own and collect the payment.
                if !midstate::core::mss::verify(&sig, &commit, &peer) {
                    bail!("address reply signature does not verify — ignoring");
                }
                let encoded = midstate::core::encode_address_with_checksum(&addr);
                self.book.addr_reqs.remove(&hex::encode(id));
                if self.clear_reply_may_cache(&peer, tip) {
                    self.book
                        .peer_addrs
                        .insert(hex::encode(peer), (encoded.clone(), expiry));
                }
                self.book.save(&self.wallet_path);
                // Into the Send form only when the user asked: a name
                // payment's reply is about to be paid, and paying it again
                // from the form would reuse it.
                if self.ident.ui_addr_reqs.remove(&hex::encode(id)) {
                    let _ = self.events.send(WalletEvent::PeerAddress {
                        peer: hex::encode(peer),
                        address: encoded,
                    });
                }
            }
            w::CMD_ADDR_BATCH => {
                let Some(peer) = self.book.addr_reqs.get(&hex::encode(id)).copied() else {
                    return Ok(());
                };
                let payload = f.payload.ok_or_else(|| anyhow!("address batch reply without payload"))?;
                let (addrs, expiry, sig_bytes) = qb::wire::unpack_address_batch(&payload)
                    .ok_or_else(|| anyhow!("unreadable address batch reply"))?;
                if expiry <= tip {
                    bail!("address batch reply has already expired");
                }
                let commit = qb::address_batch_commit(&peer, &id, &addrs, expiry);
                let sig = midstate::core::mss::MssSignature::from_bytes(&sig_bytes)
                    .map_err(|_| anyhow!("undecodable signature on address batch reply"))?;
                if !midstate::core::mss::verify(&sig, &commit, &peer) {
                    bail!("address batch reply signature does not verify — ignoring");
                }
                let encoded = addrs
                    .iter()
                    .map(midstate::core::encode_address_with_checksum)
                    .collect::<Vec<_>>()
                    .join(",");
                self.book.addr_reqs.remove(&hex::encode(id));
                if self.clear_reply_may_cache(&peer, tip) {
                    self.book
                        .peer_addrs
                        .insert(hex::encode(peer), (encoded.clone(), expiry));
                }
                self.book.save(&self.wallet_path);
                if self.ident.ui_addr_reqs.remove(&hex::encode(id)) {
                    let _ = self.events.send(WalletEvent::PeerAddress {
                        peer: hex::encode(peer),
                        address: encoded,
                    });
                }
            }
            w::CMD_KEM_REQ => {
                let target = f.address.ok_or_else(|| anyhow!("KEM request without a target"))?;
                if target != me {
                    return Ok(());
                }
                self.answer_kem_request(id, tip)?;
            }
            w::CMD_KEM => {
                let payload = f.payload.ok_or_else(|| anyhow!("KEM reply without the key"))?;
                self.on_kem_reply(id, payload).await?;
            }
            _ => {} // HTLC / resign / legacy traffic: not handled in this build
        }
        Ok(())
    }

    /// Verify a pending inbound open's sig0 and promote it to an active
    /// receiver-side channel record.
    fn accept_open(&mut self, p: PendingOpen, tip: u64) -> Result<()> {
        let me = self.book.identity_pk.ok_or_else(|| anyhow!("no channel identity"))?;
        let capacity: u64 = p.funding.iter().map(|f| f.value).sum();
        let st0 = qb::build_state(
            &p.id, &p.sender_pk, &me, p.expiry, &p.funding,
            capacity.saturating_sub(qb::CLOSE_FEE), 0, 0, &[], 0,
        )?;
        let sig = midstate::core::mss::MssSignature::from_bytes(&p.sig0)
            .map_err(|_| anyhow!("undecodable open signature"))?;
        if !midstate::core::mss::verify(&sig, &st0.commitment, &p.sender_pk) {
            bail!("open signature does not verify");
        }
        self.book.channels.push(ChannelRecord {
            id: p.id,
            role: Role::Receiver,
            sender_pk: p.sender_pk,
            receiver_pk: me,
            expiry: p.expiry,
            funding: p.funding,
            capacity,
            nonce: 0,
            sender_amt: capacity.saturating_sub(qb::CLOSE_FEE),
            receiver_amt: 0,
            htlcs: Vec::new(),
            sender_sig: p.sig0,
            pending_claims: Default::default(),
            failed_htlcs: Default::default(),
            acked: false, // receiver-side: reused as the expiry-warning latch
            last_broadcast: tip,
            rebroadcasts: 0,
            opened_height: tip,
            refund_attempt: 0,
            status: ChanStatus::Active,
        });
        let _ = channels::send_frame(&self.node, qb::wire::CMD_ACK, p.id, qb::wire::pack_u32(0, &[]), None);
        self.ch_notice(format!(
            "Channel opened to you by {}: {} units of inbound capacity.",
            &hex::encode(self.book.channels.last().unwrap().sender_pk)[..12],
            capacity.saturating_sub(qb::CLOSE_FEE)
        ));
        Ok(())
    }


    // ── HTLC routing ────────────────────────────────────────────────────

    /// Consent to removing an HTLC uncredited, and tell the sender why.
    async fn fail_htlc(&mut self, id: [u8; 32], hash: [u8; 32], code: u8) -> Result<()> {
        let hh = hex::encode(hash);
        if let Some(r) = self.book.find_mut(&id) {
            r.failed_htlcs.insert(hh.clone(), 0);
        }
        self.book.save(&self.wallet_path);
        let mut extra = hash.to_vec();
        extra.push(code);
        channels::send_frame(&self.node, qb::wire::CMD_HTLC_FAIL, id, qb::wire::pack_u32(0, &extra), None)?;
        tracing::info!("HTLC {} failed: {}", &hh[..12], qb::fail::describe(code));
        Ok(())
    }

    /// A new HTLC landed on a channel where we are the receiver. Either it is
    /// for us (reveal the preimage to claim it) or we are a hub (forward the
    /// remainder onward, keeping HOP_FEE).
    async fn on_htlc_added(
        &mut self,
        id: [u8; 32],
        htlc: qb::Htlc,
        route: &[[u8; 32]],
        me: [u8; 32],
        tip: u64,
    ) -> Result<()> {
        let hh = hex::encode(htlc.secret_hash);
        let i_am_dest = route.is_empty() || (route.len() == 1 && route[0] == me);

        if i_am_dest {
            let Some(secret_hex) = self.book.secrets.get(&hh).cloned() else {
                // Not ours — never FAIL here: another device may hold the
                // preimage, and a FAIL would cancel a payment we could claim.
                return Ok(());
            };
            let secret = parse_hex32(&secret_hex)?;
            if let Some(inv) = self.book.invoices.get(&hh) {
                if htlc.amount < inv.amount {
                    // NEVER reveal a preimage below the invoiced amount: a hub
                    // could underpay us and use it to collect the full HTLC
                    // it is holding upstream.
                    let want = inv.amount;
                    self.fail_htlc(id, htlc.secret_hash, qb::fail::UNDERPAID).await?;
                    self.ch_notice(format!(
                        "Refused an underpaid invoice: {} units offered, {} invoiced.",
                        htlc.amount, want
                    ));
                    return Ok(());
                }
            }
            if let Some(r) = self.book.find_mut(&id) {
                r.pending_claims.insert(hh.clone(), tip);
            }
            if let Some(inv) = self.book.invoices.get_mut(&hh) {
                inv.paid = Some(htlc.amount);
            }
            self.book.save(&self.wallet_path);
            let nonce = self.book.find(&id).map(|r| r.nonce).unwrap_or(0);
            let extra = htlc.secret_hash.to_vec();
            let atts = {
                let mut a = channels::frame_attachments(id, qb::wire::pack_u32(nonce, &extra), None);
                a.push(midstate::chat::ChatAttachment::Midstate(secret));
                a
            };
            self.node.send_chat(vec![qb::wire::MARKER, qb::wire::CMD_HTLC_CLAIM], None, atts)?;
            self.ch_notice(format!("Payment of {} units received — claiming.", htlc.amount));
            return Ok(());
        }

        // ── Hub: forward toward the next hop ────────────────────────────
        if !self.book.hub.forward {
            return self.fail_htlc(id, htlc.secret_hash, qb::fail::NO_ROUTE).await;
        }
        let skip_self = route[0] == me && route.len() > 1;
        let next_pk = if skip_self { route[1] } else { route[0] };
        let remaining: Vec<[u8; 32]> =
            route.iter().skip(if skip_self { 2 } else { 1 }).copied().collect();

        let out_amt = match htlc.amount.checked_sub(qb::HOP_FEE) {
            Some(v) if v > 0 => v,
            _ => return self.fail_htlc(id, htlc.secret_hash, qb::fail::FEE_EXCEEDS_AMOUNT).await,
        };
        let down_timeout = match htlc.timeout.checked_sub(qb::HTLC_HOP_DELTA) {
            Some(t) if t >= tip + qb::HTLC_MIN_HEADROOM => t,
            _ => return self.fail_htlc(id, htlc.secret_hash, qb::fail::TIMEOUT_TOO_TIGHT).await,
        };
        // Forwarding burns two one-time signatures and permanently consumes
        // outbound capacity; protect the identity key's remaining budget.
        if self.identity_remaining() <= self.book.hub.min_leaves {
            self.ch_notice(
                "Declined to forward a payment — the channel identity key is running low on signatures.".into(),
            );
            return self.fail_htlc(id, htlc.secret_hash, qb::fail::NO_ROUTE).await;
        }

        let fwd = self.book.channels.iter().find(|c| {
            c.role == Role::Sender
                && c.status == ChanStatus::Active
                && c.acked
                && c.receiver_pk == next_pk
                && c.sender_amt >= out_amt
                && tip + channels::PAY_CUTOFF < c.expiry
                && down_timeout <= c.expiry + qb::HTLC_MAX_PAST_EXPIRY
        }).map(|c| (c.id, c.sender_amt, c.receiver_amt, c.htlcs.clone()));

        if let Some((fid, sa, ra, mut hl)) = fwd {
            hl.push(qb::Htlc { amount: out_amt, timeout: down_timeout, secret_hash: htlc.secret_hash });
            let draft = Draft { sender_amt: sa - out_amt, receiver_amt: ra, htlcs: hl };
            match self.sender_advance(fid, draft, qb::wire::CMD_HTLC_ADD, &remaining, tip).await {
                Ok(()) => {
                    self.book.routes.insert(
                        hh,
                        channels::Route { upstream: id, in_amount: htlc.amount, created: tip },
                    );
                    self.book.save(&self.wallet_path);
                    self.ch_notice(format!(
                        "Forwarded {} units toward {} (fee {}).",
                        out_amt, &hex::encode(next_pk)[..12], qb::HOP_FEE
                    ));
                }
                Err(e) => {
                    tracing::warn!("forward failed: {e:#}");
                    self.fail_htlc(id, htlc.secret_hash, qb::fail::FORWARD_FAILED).await?;
                }
            }
            return Ok(());
        }

        // ── Just-in-time open: the last mile has no channel ─────────────
        let already = self.book.channels.iter().any(|c| {
            c.role == Role::Sender && c.receiver_pk == next_pk
                && matches!(c.status, ChanStatus::Opening | ChanStatus::Active)
        });
        let can_jit = self.book.hub.jit_open
            && !already
            && remaining.is_empty()
            && !self.book.parked.contains_key(&hh)
            && htlc.timeout.saturating_sub(tip)
                >= qb::HTLC_MIN_HEADROOM + qb::HTLC_HOP_DELTA + channels::JIT_MARGIN;
        if !can_jit {
            let code = if already { qb::fail::FORWARD_FAILED } else { qb::fail::NO_ROUTE };
            return self.fail_htlc(id, htlc.secret_hash, code).await;
        }

        self.book.parked.insert(
            hh.clone(),
            channels::Parked {
                next_pk,
                amount: out_amt,
                timeout: down_timeout,
                upstream: id,
                in_amount: htlc.amount,
                created: tip,
                remaining: remaining.clone(),
            },
        );
        self.book.save(&self.wallet_path);
        let capacity = (out_amt + qb::CLOSE_FEE)
            .max(channels::MIN_CAPACITY)
            .max(self.book.hub.jit_capacity);
        self.ch_notice(format!(
            "No channel to {} — funding one just-in-time to route {} units.",
            &hex::encode(next_pk)[..12], out_amt
        ));
        if let Err(e) = self
            .channel_open(&hex::encode(next_pk), capacity, channels::DEFAULT_LIFETIME)
            .await
        {
            tracing::warn!("JIT open failed: {e:#}");
            self.book.parked.remove(&hh);
            self.book.save(&self.wallet_path);
            self.fail_htlc(id, htlc.secret_hash, qb::fail::FORWARD_FAILED).await?;
        }
        Ok(())
    }

    /// A preimage arrived. Credit it downstream if we sent that HTLC, and
    /// pull it upstream if we are a hub that forwarded it.
    async fn on_claim(
        &mut self,
        id: [u8; 32],
        hash: [u8; 32],
        secret: [u8; 32],
        tip: u64,
    ) -> Result<()> {
        let hh = hex::encode(hash);
        // Persist the preimage: a hub that gets force-closed still needs it to
        // sweep its upstream HTLC coin on-chain.
        self.book.secrets.entry(hh.clone()).or_insert_with(|| hex::encode(secret));

        // Downstream credit: we are the sender holding this HTLC.
        let mine = self.book.find(&id).and_then(|r| {
            if r.role != Role::Sender {
                return None;
            }
            r.htlcs.iter().find(|h| h.secret_hash == hash).map(|h| {
                (h.amount, r.sender_amt, r.receiver_amt, r.htlcs.clone())
            })
        });
        if let Some((amt, sa, ra, hl)) = mine {
            let htlcs: Vec<qb::Htlc> = hl.into_iter().filter(|h| h.secret_hash != hash).collect();
            let draft = Draft { sender_amt: sa, receiver_amt: ra + amt, htlcs };
            if let Err(e) = self.sender_advance(id, draft, qb::wire::CMD_UPDATE, &[], tip).await {
                tracing::warn!("claim credit failed: {e:#}");
            }
            if let Some(p) = self.book.pay_pending.remove(&hh) {
                self.ch_notice(format!(
                    "Payment of {} units to {} completed — preimage {} is your receipt.",
                    p.amount, &hex::encode(p.dest)[..12], &hex::encode(secret)[..12]
                ));
            }
        }

        // Upstream pull: we forwarded this, so collect from whoever sent it.
        if let Some(route) = self.book.routes.remove(&hh) {
            if route.upstream != id {
                let up = self.book.find(&route.upstream).map(|r| (r.role, r.status.clone(), r.nonce));
                if let Some((Role::Receiver, ChanStatus::Active, nonce)) = up {
                    if let Some(r) = self.book.find_mut(&route.upstream) {
                        r.pending_claims.insert(hh.clone(), tip);
                    }
                    let mut atts = channels::frame_attachments(
                        route.upstream,
                        qb::wire::pack_u32(nonce, &hash),
                        None,
                    );
                    atts.push(midstate::chat::ChatAttachment::Midstate(secret));
                    let _ = self
                        .node
                        .send_chat(vec![qb::wire::MARKER, qb::wire::CMD_HTLC_CLAIM], None, atts);
                }
            }
        }
        self.book.save(&self.wallet_path);
        Ok(())
    }

    /// An HTLC we sent was refused: cancel it (the peer consented to the
    /// uncredited removal), then propagate the failure to whoever sent it to us.
    async fn on_fail(&mut self, id: [u8; 32], hash: [u8; 32], code: u8, tip: u64) -> Result<()> {
        let hh = hex::encode(hash);
        let mine = self.book.find(&id).and_then(|r| {
            if r.role != Role::Sender {
                return None;
            }
            r.htlcs.iter().find(|h| h.secret_hash == hash).map(|h| {
                (h.amount, r.sender_amt, r.receiver_amt, r.htlcs.clone())
            })
        });
        if let Some((amt, sa, ra, hl)) = mine {
            let htlcs: Vec<qb::Htlc> = hl.into_iter().filter(|h| h.secret_hash != hash).collect();
            let draft = Draft { sender_amt: sa + amt, receiver_amt: ra, htlcs };
            if let Err(e) = self.sender_advance(id, draft, qb::wire::CMD_UPDATE, &[], tip).await {
                tracing::warn!("fail cancel deferred: {e:#}");
            }
        }
        self.book.parked.remove(&hh);
        if let Some(route) = self.book.routes.remove(&hh) {
            if route.upstream != id {
                let active = matches!(
                    self.book.find(&route.upstream).map(|r| (r.role, r.status.clone())),
                    Some((Role::Receiver, ChanStatus::Active))
                );
                if active {
                    self.fail_htlc(route.upstream, hash, qb::fail::DOWNSTREAM_FAILED).await?;
                }
            }
        }
        if let Some(p) = self.book.pay_pending.remove(&hh) {
            self.ch_notice(format!(
                "Payment of {} units failed ({}) — the balance was returned.",
                p.amount,
                qb::fail::describe(code)
            ));
        }
        self.book.save(&self.wallet_path);
        Ok(())
    }


    // ── Invoices & paying ───────────────────────────────────────────────

    fn identity_remaining(&self) -> u64 {
        self.book
            .identity_pk
            .and_then(|pk| {
                self.wallet
                    .as_ref()
                    .and_then(|w| w.mss_keys().iter().find(|m| m.master_pk == pk))
                    .map(|m| m.remaining())
            })
            .unwrap_or(0)
    }

    /// Retire the current identity key and start a fresh one. Existing
    /// channels keep working — they are bound to the old key and settle with
    /// it (which is why the reserve exists) — but new channels and invoices
    /// use the new identity.
    fn rotate_identity(&mut self) -> Result<String> {
        let open = self
            .book
            .channels
            .iter()
            .filter(|c| matches!(c.status, ChanStatus::Opening | ChanStatus::Active))
            .count();
        let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
        w.generate_mss(DEFAULT_MSS_HEIGHT, Some("qbolt identity".into()))?;
        let pk = w.mss_keys().last().expect("just generated").master_pk;
        w.save()?;
        self.book.identity_pk = Some(pk);
        self.book.save(&self.wallet_path);
        self.ch_notice(format!(
            "New channel identity in use. {} existing channel(s) keep settling with the old key.",
            open
        ));
        Ok(hex::encode(pk))
    }

    /// Mint an invoice: fresh preimage, recorded expected amount (the
    /// underpay guard), and route hints naming hubs that hold outbound
    /// capacity toward us, best-funded first.
    fn mint_invoice(&mut self, amount: u64, tip: u64) -> Result<(([u8; 32], u64), Vec<[u8; 32]>)> {
        if amount == 0 {
            bail!("invoice amount must be positive");
        }
        self.book.invoices.retain(|_, i| i.expiry == 0 || i.expiry > tip);
        if self.book.invoices.len() > channels::MAX_OUTSTANDING_INVOICES {
            bail!("too many outstanding invoices");
        }
        let secret: [u8; 32] = rand::random();
        let hash = qb::hash_bytes(&secret);
        let expiry = tip + channels::INVOICE_TTL;

        let mut hints: Vec<(u64, [u8; 32])> = self
            .book
            .channels
            .iter()
            .filter(|c| {
                c.role == Role::Receiver
                    && c.status == ChanStatus::Active
                    && c.sender_amt >= amount
                    && tip + channels::PAY_CUTOFF + qb::HTLC_MIN_HEADROOM < c.expiry
            })
            .map(|c| (c.sender_amt, c.sender_pk))
            .collect();
        hints.sort_by(|a, b| b.0.cmp(&a.0));
        let hints: Vec<[u8; 32]> = hints.into_iter().take(2).map(|(_, pk)| pk).collect();

        self.book.secrets.insert(hex::encode(hash), hex::encode(secret));
        self.book.invoices.insert(
            hex::encode(hash),
            channels::Invoice { amount, expiry, hints: hints.clone(), paid: None },
        );
        self.book.save(&self.wallet_path);
        Ok(((hash, expiry), hints))
    }

    async fn create_invoice(&mut self, amount: u64) -> Result<InvoiceView> {
        let tip = self.node.get_state().await.height;
        let me = self.ensure_identity()?;
        let ((hash, expiry), hints) = self.mint_invoice(amount, tip)?;
        Ok(InvoiceView {
            text: format!(
                "l2inv1:{}:{}:{}:{}:{}",
                hex::encode(me),
                hex::encode(hash),
                amount,
                expiry,
                hints.iter().map(hex::encode).collect::<Vec<_>>().join(",")
            ),
            hash: hex::encode(hash),
            amount,
            expiry,
            hints: hints.iter().map(hex::encode).collect(),
            paid: None,
        })
    }

    /// Someone asked us for an invoice over the bus. Answering costs one
    /// one-time signature, so the replay guard has to be durable.
    async fn answer_invoice_request(&mut self, req_id: [u8; 32], amount: u64, tip: u64) -> Result<()> {
        let key = hex::encode(req_id);
        if self.book.answered_reqs.contains_key(&key) {
            return Ok(());
        }
        if self.identity_remaining() <= channels::LEAF_RESERVE + 1 {
            bail!("identity key nearly exhausted — not answering invoice requests");
        }
        if self.book.answered_reqs.len() > 200 {
            self.book.answered_reqs.clear();
        }
        self.book.answered_reqs.insert(key, tip);
        let me = self.ensure_identity()?;
        let ((hash, expiry), hints) = self.mint_invoice(amount, tip)?;
        let commit = qb::invoice_commit(&me, &hash, amount, expiry, &hints);
        let sig = self.sign_commitment(&commit)?;
        channels::send_frame(
            &self.node,
            qb::wire::CMD_INVOICE,
            req_id,
            qb::wire::pack_invoice(&hash, amount, expiry, &hints, &sig),
            None,
        )?;
        self.ch_notice(format!("Issued an invoice for {amount} units on request."));
        Ok(())
    }

    /// Ask a peer for an invoice, to be paid automatically when it arrives.
    async fn request_invoice(&mut self, payee_hex: &str, amount: u64) -> Result<()> {
        let payee = self.peer_key(payee_hex)?;
        let _ = self.ensure_identity()?;
        let req_id: [u8; 32] = rand::random();
        self.book.inv_reqs.insert(hex::encode(req_id), (payee, amount));
        self.book.save(&self.wallet_path);
        let atts = {
            let mut a = channels::frame_attachments(
                req_id,
                qb::wire::pack_u32(0, &amount.to_le_bytes()),
                None,
            );
            a.push(midstate::chat::ChatAttachment::Address(payee));
            a
        };
        self.node.send_chat(vec![qb::wire::MARKER, qb::wire::CMD_INVOICE_REQ], None, atts)?;
        self.ch_notice(format!(
            "Asked {} for an invoice for {} units.",
            &payee_hex[..12.min(payee_hex.len())],
            amount
        ));
        Ok(())
    }

    /// Pay an invoice string of the form `l2inv1:<pk>:<hash>:<amt>:<exp>:<hints>`.
    async fn pay_invoice(&mut self, text: &str) -> Result<()> {
        let p: Vec<&str> = text.trim().split(':').collect();
        let (dest, hash, amount, expiry, hints) = match p.as_slice() {
            ["l2inv", d, h, a] => (*d, *h, a.parse::<u64>().unwrap_or(0), 0u64, Vec::new()),
            ["l2inv1", d, h, a, e, rest @ ..] => {
                let hints = rest
                    .first()
                    .map(|s| s.split(',').filter(|x| x.len() == 64).map(|x| x.to_string()).collect())
                    .unwrap_or_default();
                (*d, *h, a.parse::<u64>().unwrap_or(0), e.parse::<u64>().unwrap_or(0), hints)
            }
            _ => bail!("that does not look like an invoice"),
        };
        let dest = parse_hex32(dest).context("invoice destination is malformed")?;
        let hash = parse_hex32(hash).context("invoice hash is malformed")?;
        if amount == 0 {
            bail!("invoice amount is missing");
        }
        let mut hint_pks = Vec::new();
        for h in hints {
            hint_pks.push(parse_hex32(&h)?);
        }
        let tip = self.node.get_state().await.height;
        if expiry > 0 && tip >= expiry {
            bail!("that invoice has expired — ask for a fresh one");
        }
        if self.book.invoices.contains_key(&hex::encode(hash)) {
            bail!("that is this wallet's own invoice");
        }
        self.pay_resolved(dest, hash, amount, expiry, hint_pks, tip).await
    }

    /// Choose the cheapest viable path and launch the HTLC. Direct channel
    /// first, then via a hinted hub, then via our best hub into a hinted hub.
    async fn pay_resolved(
        &mut self,
        dest: [u8; 32],
        hash: [u8; 32],
        amount: u64,
        _expiry: u64,
        hints: Vec<[u8; 32]>,
        tip: u64,
    ) -> Result<()> {
        let usable: Vec<(([u8; 32], [u8; 32]), u64, u64)> = self
            .book
            .channels
            .iter()
            .filter(|c| {
                c.role == Role::Sender
                    && c.status == ChanStatus::Active
                    && tip + channels::PAY_CUTOFF < c.expiry
            })
            .map(|c| ((c.id, c.receiver_pk), c.sender_amt, c.expiry))
            .collect();

        let mut chosen: Option<([u8; 32], Vec<[u8; 32]>, u64)> = None; // (channel, route, hops)
        if let Some((idpk, _, _)) =
            usable.iter().find(|((_, pk), bal, _)| *pk == dest && *bal >= amount)
        {
            chosen = Some((idpk.0, Vec::new(), 0));
        }
        if chosen.is_none() {
            for h in &hints {
                if let Some((idpk, _, _)) = usable
                    .iter()
                    .find(|((_, pk), bal, _)| pk == h && *bal >= amount + qb::HOP_FEE)
                {
                    chosen = Some((idpk.0, vec![dest], 1));
                    break;
                }
            }
        }
        if chosen.is_none() && !hints.is_empty() {
            let mut cands: Vec<_> = usable
                .iter()
                .filter(|((_, pk), bal, _)| {
                    *pk != dest && !hints.contains(pk) && *bal >= amount + 2 * qb::HOP_FEE
                })
                .collect();
            cands.sort_by(|a, b| b.1.cmp(&a.1));
            if let Some((idpk, _, _)) = cands.first() {
                chosen = Some((idpk.0, vec![hints[0], dest], 2));
            }
        }
        if chosen.is_none() && hints.is_empty() {
            let mut cands: Vec<_> = usable
                .iter()
                .filter(|((_, pk), bal, _)| *pk != dest && *bal >= amount + qb::HOP_FEE)
                .collect();
            cands.sort_by(|a, b| b.1.cmp(&a.1));
            if let Some((idpk, _, _)) = cands.first() {
                chosen = Some((idpk.0, vec![dest], 1));
            }
        }

        let (cid, route, hops) = chosen.ok_or_else(|| {
            anyhow!(
                "no outbound channel can reach that payee — open one to them directly{}",
                if hints.is_empty() {
                    String::new()
                } else {
                    format!(" or to one of their hubs ({})", &hex::encode(hints[0])[..12])
                }
            )
        })?;

        let total = amount + hops * qb::HOP_FEE;
        let timeout = tip + qb::HTLC_MIN_HEADROOM + (hops + 1) * qb::HTLC_HOP_DELTA;
        let (sa, ra, mut hl, cexp) = {
            let c = self.book.find(&cid).ok_or_else(|| anyhow!("channel vanished"))?;
            (c.sender_amt, c.receiver_amt, c.htlcs.clone(), c.expiry)
        };
        if timeout > cexp + qb::HTLC_MAX_PAST_EXPIRY {
            bail!("that channel is too close to expiry to route this payment — open a fresh one");
        }
        if sa < total {
            bail!("insufficient channel balance ({sa} spendable, need {total} including routing fees)");
        }
        hl.push(qb::Htlc { amount: total, timeout, secret_hash: hash });
        let draft = Draft { sender_amt: sa - total, receiver_amt: ra, htlcs: hl };

        self.book.pay_pending.insert(
            hex::encode(hash),
            channels::PayPending { total, amount, dest, timeout, at: tip, channel: cid },
        );
        self.book.save(&self.wallet_path);
        if let Err(e) = self.sender_advance(cid, draft, qb::wire::CMD_HTLC_ADD, &route, tip).await {
            self.book.pay_pending.remove(&hex::encode(hash));
            self.book.save(&self.wallet_path);
            return Err(e);
        }
        self.ch_notice(format!(
            "Paying {} units to {} ({} hop{}, fee {}).",
            amount,
            &hex::encode(dest)[..12],
            hops,
            if hops == 1 { "" } else { "s" },
            hops * qb::HOP_FEE
        ));
        Ok(())
    }

    /// A just-in-time channel came up: deliver any forward parked on it.
    async fn deliver_parked(&mut self, peer: [u8; 32], tip: u64) -> Result<()> {
        let ready: Vec<(String, channels::Parked)> = self
            .book
            .parked
            .iter()
            .filter(|(_, p)| p.next_pk == peer)
            .map(|(h, p)| (h.clone(), p.clone()))
            .collect();
        for (hh, p) in ready {
            let hash = parse_hex32(&hh)?;
            let target = self.book.channels.iter().find(|c| {
                c.role == Role::Sender
                    && c.status == ChanStatus::Active
                    && c.acked
                    && c.receiver_pk == peer
                    && c.sender_amt >= p.amount
            }).map(|c| (c.id, c.sender_amt, c.receiver_amt, c.htlcs.clone()));
            let Some((cid, sa, ra, mut hl)) = target else { continue };
            if p.timeout < tip + qb::HTLC_MIN_HEADROOM {
                self.book.parked.remove(&hh);
                self.fail_htlc(p.upstream, hash, qb::fail::TIMEOUT_TOO_TIGHT).await?;
                continue;
            }
            hl.push(qb::Htlc { amount: p.amount, timeout: p.timeout, secret_hash: hash });
            let draft = Draft { sender_amt: sa - p.amount, receiver_amt: ra, htlcs: hl };
            match self.sender_advance(cid, draft, qb::wire::CMD_HTLC_ADD, &p.remaining, tip).await {
                Ok(()) => {
                    self.book.parked.remove(&hh);
                    self.book.routes.insert(
                        hh,
                        channels::Route { upstream: p.upstream, in_amount: p.in_amount, created: tip },
                    );
                    self.book.save(&self.wallet_path);
                    self.ch_notice(format!(
                        "Just-in-time channel is live — forwarded {} units.",
                        p.amount
                    ));
                }
                Err(e) => {
                    tracing::warn!("parked forward failed: {e:#}");
                    self.book.parked.remove(&hh);
                    self.fail_htlc(p.upstream, hash, qb::fail::FORWARD_FAILED).await?;
                }
            }
        }
        Ok(())
    }

    fn invoice_list(&self) -> Vec<InvoiceView> {
        let me = self.book.identity_pk.unwrap_or([0; 32]);
        let mut v: Vec<InvoiceView> = self
            .book
            .invoices
            .iter()
            .map(|(h, i)| InvoiceView {
                text: format!(
                    "l2inv1:{}:{}:{}:{}:{}",
                    hex::encode(me),
                    h,
                    i.amount,
                    i.expiry,
                    i.hints.iter().map(hex::encode).collect::<Vec<_>>().join(",")
                ),
                hash: h.clone(),
                amount: i.amount,
                expiry: i.expiry,
                hints: i.hints.iter().map(hex::encode).collect(),
                paid: i.paid,
            })
            .collect();
        v.sort_by(|a, b| b.expiry.cmp(&a.expiry));
        v
    }


    /// Ask a peer to fund a channel toward us, so they can pay us instantly.
    async fn request_channel(&mut self, peer_hex: &str, capacity: u64) -> Result<()> {
        let peer = self.peer_key(peer_hex)?;
        let me = self.ensure_identity()?;
        if peer == me {
            bail!("that is this wallet's own identity key");
        }
        if self.book.channels.iter().any(|c| {
            c.role == Role::Receiver
                && c.sender_pk == peer
                && matches!(c.status, ChanStatus::Opening | ChanStatus::Active)
        }) {
            bail!("that peer already has a channel open toward you");
        }
        let req_id: [u8; 32] = rand::random();
        let mut atts = channels::frame_attachments(
            req_id,
            qb::wire::pack_u32(capacity.min(u32::MAX as u64) as u32, &[]),
            None,
        );
        atts.push(midstate::chat::ChatAttachment::Address(me));
        self.node
            .send_chat(vec![qb::wire::MARKER, qb::wire::CMD_CHAN_REQ], None, atts)?;
        self.ch_notice(format!(
            "Asked {} to open a {} unit channel. They fund it, since only the sender can pay.",
            &peer_hex[..12.min(peer_hex.len())],
            capacity
        ));
        Ok(())
    }

    // ── Address rotation ────────────────────────────────────────────────
    // A one-time address dies when it signs, so payers need a way to get a
    // fresh one without an out-of-band round trip. The chat bus carries the
    // request; an MSS signature over `address_commit` is what makes a reply
    // trustworthy on a public medium.

    /// Ask `peer_hex` for `count` fresh addresses (one per payment
    /// denomination); returns the request id the reply will carry. A batch
    /// costs the peer one key per address, so ask for no more than will be paid.
    pub(super) async fn request_address(&mut self, peer_hex: &str, count: usize) -> Result<[u8; 32]> {
        let peer = self.peer_key(peer_hex)?;
        let me = self.ensure_identity()?;
        if peer == me {
            bail!("that is this wallet's own identity key");
        }
        let count = count.clamp(1, qb::wire::MAX_ADDR_BATCH);
        let req_id: [u8; 32] = rand::random();
        self.book.addr_reqs.insert(hex::encode(req_id), peer);
        self.book.save(&self.wallet_path);
        let mut atts = channels::frame_attachments(
            req_id,
            qb::wire::pack_u32(count as u32, &[]),
            None,
        );
        atts.push(midstate::chat::ChatAttachment::Address(peer));
        self.node
            .send_chat(vec![qb::wire::MARKER, qb::wire::CMD_ADDR_REQ], None, atts)?;
        let what = if count == 1 { "a fresh receiving address".to_string() } else { format!("{count} fresh receiving addresses") };
        self.ch_notice(format!("Asked {} for {what}.", &peer_hex[..12.min(peer_hex.len())]));
        Ok(req_id)
    }

    /// Ask `identity` for `count` fresh addresses, sealed to the KEM key its
    /// name lists (`public`, whose hash is `kem_hash`): the bus sees neither
    /// whom this asks nor the addresses that come back. Returns the request id.
    pub(super) fn request_address_sealed(
        &mut self,
        identity: [u8; 32],
        public: &[u8],
        kem_hash: &[u8; 32],
        count: usize,
    ) -> Result<[u8; 32]> {
        let count = count.clamp(1, qb::wire::MAX_ADDR_BATCH);
        let req_id: [u8; 32] = rand::random();
        let (payload, exchange) = qb::seal_address_request(public, kem_hash, &req_id, count as u32)?;
        self.ident
            .sealed_reqs
            .insert(hex::encode(req_id), (identity, exchange, std::time::Instant::now()));
        self.node.send_chat(
            vec![qb::wire::MARKER, qb::wire::CMD_ADDR_REQ_SEALED],
            None,
            channels::frame_attachments(req_id, payload, None),
        )?;
        Ok(req_id)
    }

    /// "Ask a peer for an address" from the Send form: one address, sealed
    /// when the peer is a name whose KEM key this wallet has and whose wallet
    /// answers sealed requests, in the clear otherwise. Its reply fills the form.
    async fn request_address_for_form(&mut self, peer: &str) -> Result<()> {
        let identity = self.peer_key(peer)?;
        let req = match self.payee_kem(peer) {
            Some((_, hash, Some(public))) if self.answers_sealed(&identity) => {
                let req = self.request_address_sealed(identity, &public, &hash, 1)?;
                self.ch_notice(format!("Asked {} for a fresh receiving address (sealed).", peer.trim()));
                req
            }
            _ => self.request_address(peer, 1).await?,
        };
        self.ident.ui_addr_reqs.insert(hex::encode(req));
        Ok(())
    }

    /// Answer a peer's request with brand-new one-time addresses: sealed
    /// under the request's exchange when it came sealed (so only the payer
    /// reads them, and no identity signature is spent), signed by the
    /// identity otherwise, so the payer can prove they came from us.
    async fn answer_address_request(
        &mut self,
        req_id: [u8; 32],
        tip: u64,
        want: usize,
        sealed: Option<midstate::sealed::Exchange>,
    ) -> Result<()> {
        let key = hex::encode(req_id);
        if self.book.answered_addr_reqs.contains_key(&key) {
            return Ok(()); // already answered; replies are idempotent
        }
        if sealed.is_none() && self.identity_remaining() <= channels::LEAF_RESERVE + 1 {
            bail!("identity key nearly exhausted — not answering address requests");
        }
        if self.book.answered_addr_reqs.len() > 200 {
            self.book.answered_addr_reqs.clear();
        }
        // Every address handed out is a key the restore scan must step over
        // if it is never paid, and a one-time key made on this actor: so all
        // requesters together get at most ADDRESSES_PER_BLOCK per block.
        if self.ident.addrs_given.0 != tip {
            self.ident.addrs_given = (tip, 0);
        }
        let budget = ident_glue::ADDRESSES_PER_BLOCK.saturating_sub(self.ident.addrs_given.1);
        if budget == 0 {
            bail!("handed out enough fresh addresses this block — not answering until the next");
        }
        let expiry = tip + channels::ADDRESS_TTL;

        if let Some(exchange) = sealed {
            // `want` 0 is never sent sealed, but one address is the least.
            let count = want.max(1).min(qb::wire::MAX_ADDR_BATCH).min(budget);
            let addrs = {
                let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
                w.generate_keys(count, Some("given out on request".into()))?
            };
            self.ident.addrs_given.1 += count;
            let payload = qb::seal_address_reply(&exchange, &addrs, expiry)?;
            self.book.answered_addr_reqs.insert(key, tip);
            self.book.save(&self.wallet_path);
            channels::send_frame(&self.node, qb::wire::CMD_ADDR_SEALED, req_id, payload, None)?;
            let _ = self.events.send(WalletEvent::WalletChanged);
            let what = if count == 1 { "a fresh one-time address".to_string() } else { format!("{count} fresh one-time addresses") };
            self.ch_notice(format!("Gave a payer {what} on request, sealed."));
            return Ok(());
        }

        let me = self.ensure_identity()?;

        // Keep packed payload + MSS signature within MAX_SIGNATURE_SIZE (1536 B).
        let id_height = self
            .wallet
            .as_ref()
            .and_then(|w| w.mss_keys().iter().find(|m| m.master_pk == me))
            .map(|m| m.height as usize)
            .unwrap_or(16);
        let sig_est = 620 + id_height * 32;
        let max_fit = 1536usize.saturating_sub(10 + sig_est) / 32;
        // `want` 0 is a requester from before batches: one address.
        let count = want.max(1).min(qb::wire::MAX_ADDR_BATCH).min(max_fit).min(budget);

        if count <= 1 {
            let addr = {
                let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
                w.generate_key(Some("given out on request".into()))?
            };
            self.ident.addrs_given.1 += 1;
            let sig = self.sign_commitment(&qb::address_commit(&me, &req_id, &addr, expiry))?;
            self.book.answered_addr_reqs.insert(key, tip);
            self.book.save(&self.wallet_path);
            channels::send_frame(
                &self.node,
                qb::wire::CMD_ADDR,
                req_id,
                qb::wire::pack_address(&addr, expiry, &sig),
                None,
            )?;
            let _ = self.events.send(WalletEvent::WalletChanged);
            self.ch_notice("Gave a peer a fresh one-time address on request.".into());
        } else {
            let addrs = {
                let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
                w.generate_keys(count, Some("given out on request".into()))?
            };
            self.ident.addrs_given.1 += count;
            let sig = self.sign_commitment(&qb::address_batch_commit(&me, &req_id, &addrs, expiry))?;
            self.book.answered_addr_reqs.insert(key, tip);
            self.book.save(&self.wallet_path);
            channels::send_frame(
                &self.node,
                qb::wire::CMD_ADDR_BATCH,
                req_id,
                qb::wire::pack_address_batch(&addrs, expiry, &sig),
                None,
            )?;
            let _ = self.events.send(WalletEvent::WalletChanged);
            self.ch_notice(format!("Gave a peer {count} fresh one-time addresses on request."));
        }
        Ok(())
    }


    // ── Cross-chain DEX (read-only) ─────────────────────────────────────

    /// The Base account derived from this wallet's recovery phrase.
    async fn evm_account(&self) -> EvmAccountView {
        let secret = self.wallet.as_ref().and_then(|w| w.data.evm_secret);
        let (address, missing_key) = match secret.and_then(|s| crate::evm::EvmKey::from_secret(&s).ok()) {
            Some(k) => (k.checksum_address(), false),
            // Wallets created before the field existed have no EVM key. It
            // cannot be recovered without the phrase, which is deliberate.
            None => ("—".to_string(), true),
        };
        let balance_wei = match (secret, BaseClient::new(self.dex_cfg.clone())) {
            (Some(s), Ok(c)) => {
                if let Ok(k) = crate::evm::EvmKey::from_secret(&s) {
                    c.balance(&k.address).await.ok().map(|b| b.to_string())
                } else {
                    None
                }
            }
            _ => None,
        };
        let usdc_balance = match (secret, BaseClient::for_asset(self.dex_cfg.clone(), crate::eth_trade::Asset::Usdc)) {
            (Some(s), Ok(c)) => match crate::evm::EvmKey::from_secret(&s) {
                Ok(k) => c.token_balance(&k.address).await.ok().map(|b| b.to_string()),
                Err(_) => None,
            },
            _ => None,
        };
        EvmAccountView {
            address,
            balance_wei,
            chain_id: self.dex_cfg.chain_id,
            rpc_url: self.dex_cfg.rpc_url.clone(),
            contract: self.dex_cfg.contract.clone(),
            missing_key,
            usdc_ready: self.dex_cfg.usdc_ready(),
            usdc_contract: self.dex_cfg.usdc_contract.clone(),
            usdc_balance,
        }
    }

    /// Fold both chains into the book. Nothing here signs or spends.
    async fn sync_order_book(&mut self) -> Result<()> {
        let client = BaseClient::new(self.dex_cfg.clone())?;
        // Background scans yield during endpoint cooldown; never sleep in the actor.
        client.order_book_ready()?;
        let tip = client.block_number().await?;
        // Stay `confirmations` back: a bid read out of a block that later
        // reorgs away would show as liquidity that does not exist.
        let safe = tip.saturating_sub(self.dex_cfg.confirmations);
        if self.dex.base_cursor == 0 {
            self.dex.base_cursor = if self.dex_start_block > 0 {
                self.dex_start_block.saturating_sub(1)
            } else {
                safe.saturating_sub(self.dex_window)
            };
        }
        // At most 40,000 blocks (20 reads) per call, so the actor answers
        // other requests between them; the view asks again until caught up.
        self.dex_head = safe;
        self.dex.sync_base(&client, safe.min(self.dex.base_cursor + 40_000)).await?;
        // The USDC contract's bids and trades, from the same start.
        if self.dex_cfg.usdc_ready() {
            let usdc = BaseClient::for_asset(self.dex_cfg.clone(), crate::eth_trade::Asset::Usdc)?;
            if self.dex.usdc_cursor == 0 {
                self.dex.usdc_cursor = if self.dex_start_block > 0 { self.dex_start_block.saturating_sub(1) } else { safe.saturating_sub(self.dex_window) };
            }
            self.dex.sync_base(&usdc, safe.min(self.dex.usdc_cursor + 40_000)).await?;
        }

        let height = self.node.get_state().await.height;
        if self.dex.mds_cursor == 0 {
            // Announcements are only useful while their orders can still be
            // filled, so there is no value in walking the whole chain.
            self.dex.mds_cursor = height.saturating_sub(50_000);
        }
        self.dex.sync_midstate(&self.node, height).await?;
        self.dex.refresh_ask_liveness(&self.node).await?;
        Ok(())
    }

    fn order_book_view(&self) -> OrderBookView {
        let now = now_secs();
        let my_evm = self
            .wallet
            .as_ref()
            .and_then(|w| w.data.evm_secret)
            .and_then(|s| crate::evm::EvmKey::from_secret(&s).ok())
            .map(|k| k.address);

        let bids = self
            .dex
            .sorted_bids(now)
            .into_iter()
            .map(|b| BidView {
                bid_id: hex::encode(b.bid_id),
                maker: crate::evm::to_checksum_address(&b.maker),
                wei: b.amount.to_string(),
                mds_amount: b.mds_amount,
                price: b.wei_per_unit(),
                fill_bond: b.fill_bond.to_string(),
                expiry: b.expiry,
                reserved: b.reserved_by.is_some(),
                takeable: b.is_takeable(now),
                mine: my_evm == Some(b.maker),
                asset: b.asset.symbol().into(),
            })
            .collect();

        // Inbound lanes: channels where someone else is the sender, so they
        // can push value to us. Anything else is irrelevant to receiving MDS.
        let inbound: Vec<(&[u8; 32], u64)> = self
            .book
            .channels
            .iter()
            .filter(|c| c.role == Role::Receiver && c.status == ChanStatus::Active)
            .map(|c| (&c.sender_pk, c.sender_amt))
            .collect();
        let any_inbound = inbound.iter().any(|(_, cap)| *cap > 0);

        let asks = self
            .dex
            .sorted_asks()
            .into_iter()
            .map(|a| {
                let direct_cap = inbound
                    .iter()
                    .find(|(pk, _)| **pk == a.announcement.maker_mds_pk)
                    .map(|(_, c)| *c)
                    .unwrap_or(0);
                let route = if direct_cap > 0 {
                    "direct"
                } else if any_inbound {
                    // A hub with a lane to us might also have one to the maker.
                    // We cannot see its far side, so this is a possibility, not
                    // a promise.
                    "hub"
                } else {
                    "none"
                }
                .to_string();
                AskView {
                group_id: hex::encode(a.announcement.group_id),
                maker_evm: crate::evm::to_checksum_address(&a.announcement.maker_evm_addr),
                height: a.height,
                timeout_height: a.announcement.timeout_height,
                live_units: a.live_units.len(),
                total_units: a.announcement.units.len(),
                mds_value: a.live_value(),
                wei: a.live_wei().to_string(),
                price: a.wei_per_unit(),
                mine: my_evm == Some(a.announcement.maker_evm_addr),
                units: a
                    .live_units
                    .iter()
                    .enumerate()
                    .filter_map(|(i, u)| {
                        a.announcement.units.get(*u).map(|unit| AskUnitView {
                            index: i,
                            mds: unit.value,
                            wei: unit.wei_amount.to_string(),
                        })
                    })
                    .collect(),
                maker_mds_pk: hex::encode(a.announcement.maker_mds_pk),
                route: route.clone(),
                route_capacity: direct_cap,
            }})
            .collect();

        let st = self.dex.stats;
        OrderBookView {
            bids,
            asks,
            base_cursor: self.dex.base_cursor,
            behind: self.dex_head.saturating_sub(if self.dex_cfg.usdc_ready() { self.dex.base_cursor.min(self.dex.usdc_cursor) } else { self.dex.base_cursor }),
            mds_cursor: self.dex.mds_cursor,
            last_error: self.dex_error.clone(),
            bids_created: st.bids_created,
            bids_closed: st.bids_closed,
            locks: st.locks,
            claims: st.claims,
            undecoded_logs: st.undecoded,
            announcements: st.announcements,
            trades: self
                .dex
                .recent_trades(40)
                .into_iter()
                .map(|t| TradeView {
                    block: t.block,
                    wei: t.wei.to_string(),
                    mds: t.mds,
                    price: t.price(),
                    kind: t.kind.to_string(),
                    asset: t.asset.symbol().into(),
                })
                .collect(),
        }
    }


    /// Rebuild history amounts from the chain.
    ///
    /// A `Reveal` publishes `value` on every input and output — consensus
    /// needs it to check conservation — so nothing about a past transaction is
    /// actually lost. It simply is not in `HistoryEntry`, which records only
    /// coin ids. This walks the local block store, matches transactions to
    /// history entries by their spent-input set, and writes the real figures
    /// into the ledger.
    async fn repair_history(&mut self) -> Result<String> {
        let w = self.wallet.as_ref().ok_or_else(|| anyhow!("wallet is locked"))?;

        // Every address this wallet controls, so an output can be classified
        // as change (ours) or payment (theirs).
        let mut mine: HashSet<[u8; 32]> = w.coins().iter().map(|c| c.address).collect();
        mine.extend(w.keys().iter().map(|k| k.address));
        mine.extend(
            w.mss_keys().iter().map(|m| midstate::core::compute_address(&m.master_pk)),
        );
        mine.extend(w.watched_addresses());

        // Sends still missing an amount, keyed by their input set.
        let mut wanted: HashMap<String, (Vec<[u8; 32]>, u64)> = HashMap::new();
        let mut earliest = u64::MAX;
        for h in w.history() {
            if h.kind == "sent" && !self.ledger.has_send(&h.inputs) {
                wanted.insert(
                    crate::ledger::input_key(&h.inputs),
                    (h.inputs.clone(), h.fee),
                );
                earliest = earliest.min(h.timestamp);
            } else if h.timestamp > 0 {
                // Received entries may also be unpriced if their coins were
                // spent before the ledger existed.
                let (_, priced) = self.ledger.value_of(&h.outputs);
                if priced < h.outputs.len() {
                    earliest = earliest.min(h.timestamp);
                }
            }
        }
        if earliest == u64::MAX {
            return Ok("Nothing to repair — every transaction already has its amounts.".into());
        }

        let state = self.node.get_state().await;
        let tip = state.height;
        // Blocks target 60s, so convert the oldest gap into a height and add a
        // wide margin rather than walking the whole chain.
        let now = now_secs();
        let age_blocks = now.saturating_sub(earliest) / 60;
        let start = tip.saturating_sub(age_blocks + 2_000);

        let mut fixed_sends = 0usize;
        let mut priced_coins = 0usize;
        let mut mismatched = 0usize;

        for height in start..=tip {
            let Some(batch) = self.node.storage.batches.load(height)? else {
                continue;
            };
            for tx in &batch.transactions {
                let (inputs, outputs) = match tx {
                    Transaction::Reveal { inputs, outputs, .. } => (inputs, outputs),
                    Transaction::Consolidate { inputs, outputs, .. } => (inputs, outputs),
                    _ => continue,
                };

                // Price every output that belongs to us, which repairs
                // receives as well as sends.
                for o in outputs {
                    if let (Some(id), midstate::core::OutputData::Standard { address, value, .. }) =
                        (o.coin_id(), o)
                    {
                        if mine.contains(address) {
                            self.ledger.learn(&id, *value);
                            priced_coins += 1;
                        }
                    }
                }

                let in_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
                let key = crate::ledger::input_key(&in_ids);
                let Some((_, recorded_fee)) = wanted.get(&key).cloned() else {
                    continue;
                };

                let in_sum: u64 = inputs.iter().map(|i| i.value).sum();
                let mut out_sum = 0u64;
                let mut change = 0u64;
                // Outputs that are not ours are the payment. Their `address`
                // IS the address — the same 32 bytes the typed string encodes —
                // so the destination is recoverable, not merely inferable.
                let mut payees: Vec<[u8; 32]> = Vec::new();
                for o in outputs {
                    if let midstate::core::OutputData::Standard { address, value, .. } = o {
                        out_sum += *value;
                        if mine.contains(address) {
                            change += *value;
                        } else if !payees.contains(address) {
                            payees.push(*address);
                        }
                    }
                }

                // Conservation is the proof we matched the right transaction.
                // If the arithmetic disagrees with the fee the wallet recorded,
                // this is not that spend and guessing would be worse than
                // leaving the row blank.
                if in_sum.saturating_sub(out_sum) != recorded_fee {
                    mismatched += 1;
                    continue;
                }

                // A normal send splits into power-of-two denominations all at
                // one address, so this is usually exactly one payee.
                let to = payees
                    .iter()
                    .map(midstate::core::encode_address_with_checksum)
                    .collect::<Vec<_>>()
                    .join(", ");
                self.ledger.record_send(
                    &in_ids,
                    crate::ledger::SendRecord {
                        amount: out_sum.saturating_sub(change),
                        fee: recorded_fee,
                        to,
                        at: batch.timestamp,
                    },
                );
                wanted.remove(&key);
                fixed_sends += 1;
            }

            if height % 5_000 == 0 && height > start {
                self.ledger.save(&self.wallet_path);
            }
        }

        self.ledger.save(&self.wallet_path);
        let _ = self.events.send(WalletEvent::WalletChanged);

        let mut msg = format!(
            "Scanned blocks {}–{}. Recovered {} send amount(s) and priced {} coin(s).",
            start, tip, fixed_sends, priced_coins
        );
        if !wanted.is_empty() {
            msg.push_str(&format!(
                " {} send(s) were not found in that range — they may be older than the scan window.",
                wanted.len()
            ));
        }
        if mismatched > 0 {
            msg.push_str(&format!(
                " {mismatched} candidate(s) failed the conservation check and were skipped."
            ));
        }
        Ok(msg)
    }


    // ── Guided swaps ────────────────────────────────────────────────────

    /// Everything the wallet can tell someone *before* value moves: whether
    /// they are able to do this at all, what the deadlines would be, and what
    /// is going to happen in what order.
    async fn swap_quote(
        &self,
        side_s: &str,
        rail_s: &str,
        mds_amount: u64,
        wei_s: &str,
        peer_mds_pk: &str,
        eth_refund_secs: u64,
    ) -> Result<SwapQuoteView> {
        let side = match side_s {
            "sell" => Side::SellMds,
            _ => Side::BuyMds,
        };
        let rail = match rail_s {
            "onchain" => Rail::OnChain,
            _ => Rail::Submarine,
        };
        let wei: u128 = wei_s.parse().unwrap_or(0);

        let status = self.sync_status().await;
        let tip = status.height;
        let now = now_secs();

        // Deadlines first: if they cannot be made safe there is nothing to
        // quote, and the reason should be the headline.
        let timings = swap::plan_timings(now, tip, eth_refund_secs);
        let (timing_view, timing_error, mds_timeout_height) = match &timings {
            Ok(t) => (
                Some(TimingView {
                    eth_refund_secs: t.eth_refund_secs,
                    eth_deadline: t.eth_deadline,
                    mds_timeout_height: t.mds_timeout_height,
                    mds_deadline_est: t.mds_deadline_est,
                    margin_secs: t.margin_secs,
                }),
                None,
                t.mds_timeout_height,
            ),
            Err(e) => (None, Some(format!("{e:#}")), tip),
        };

        // Gas: buying pays the escrow plus gas, selling only pays gas to claim.
        let gas_estimate: u128 = 300_000 * 50_000_000; // ~0.000015 ETH at 50 gwei
        let wei_needed = match side {
            Side::BuyMds => wei + gas_estimate,
            Side::SellMds => gas_estimate,
        };

        let evm = self.evm_account().await;
        let eth_balance_wei = evm.balance_wei.as_ref().and_then(|b| b.parse::<u128>().ok());

        let mds_spendable = self
            .wallet
            .as_ref()
            .map(|w| {
                w.coins()
                    .iter()
                    .filter(|c| !c.wots_signed)
                    .map(|c| c.value)
                    .sum::<u64>()
            })
            .unwrap_or(0);

        // Channel toward this counterparty, if we have one.
        // Direction matters, and getting it backwards makes every check fail.
        // A channel carries value one way: buying MDS needs an INBOUND lane —
        // the seller pushing to us, so we look at channels where they are the
        // sender and read THEIR spendable balance. Selling needs the opposite.
        let peer = parse_hex32(peer_mds_pk).ok();
        let chan = peer.and_then(|p| {
            self.book
                .channels
                .iter()
                .find(|c| {
                    c.status == ChanStatus::Active
                        && match side {
                            Side::BuyMds => c.role == Role::Receiver && c.sender_pk == p,
                            Side::SellMds => c.role == Role::Sender && c.receiver_pk == p,
                        }
                })
                .map(|c| (c.sender_amt, c.expiry))
        });

        let prereqs = swap::Prereqs {
            side,
            rail,
            synced: !status.is_syncing,
            has_evm_key: !evm.missing_key,
            eth_balance_wei,
            wei_needed,
            mds_spendable,
            mds_needed: mds_amount,
            channel_capacity: chan.map(|c| c.0),
            channel_expiry: chan.map(|c| c.1),
            tip_height: tip,
            mds_timeout_height,
        };
        let checks: Vec<CheckView> = prereqs
            .evaluate()
            .into_iter()
            .map(|c| CheckView { label: c.label, ok: c.ok, detail: c.detail, fix: c.fix })
            .collect();
        let ready = checks.iter().all(|c| c.ok) && timings.is_ok();

        Ok(SwapQuoteView {
            side: side_s.to_string(),
            rail: rail_s.to_string(),
            mds_amount,
            wei_amount: wei.to_string(),
            gas_estimate_wei: gas_estimate.to_string(),
            checks,
            ready,
            timings: timing_view,
            timing_error,
            steps: swap_steps(side, rail),
        })
    }


    // ── Placing orders ──────────────────────────────────────────────────

    fn my_orders(&self) -> Vec<MyOrderView> {
        self.book
            .orders
            .iter()
            .map(|o| {
                // Two independent facts: how far the publishing transaction
                // got, and whether the announcement has actually been seen on
                // the chain. They can disagree — the reveal can be mined a
                // moment before the next scan picks it up.
                let commitment = parse_hex32(&o.commitment).ok();
                let meta = commitment.and_then(|c| self.sends.get(&c));
                let (stage, detail) = match meta {
                    Some(m) => (format!("{:?}", m.stage).to_lowercase(), m.detail.clone()),
                    None => ("unknown".into(), "No record of the publishing transaction.".into()),
                };
                let on_chain = self
                    .dex
                    .asks
                    .iter()
                    .any(|a| hex::encode(a.announcement.group_id) == o.group_id);
                MyOrderView {
                    group_id: o.group_id.clone(),
                    mds_amount: o.mds_amount,
                    wei_amount: o.wei_amount.clone(),
                    timeout_height: o.timeout_height,
                    created_height: o.created_height,
                    units: o.secrets.len(),
                    stage,
                    detail,
                    on_chain,
                }
            })
            .collect()
    }


    /// Reclaim the unsold units of an expired order.
    ///
    /// Without this, publishing an order is a one-way door: the coins sit
    /// behind a covenant whose only other exit is a buyer's preimage. The
    /// script's ELSE branch opens after `timeout_height` against the maker's
    /// signature, and this is the path that walks it.
    async fn reclaim_order(&mut self, group_id: &str) -> Result<String> {
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        if self.node.is_syncing() {
            bail!("node is still syncing");
        }
        let order = self
            .book
            .orders
            .iter()
            .find(|o| o.group_id == group_id)
            .cloned()
            .ok_or_else(|| anyhow!("no such order in this wallet"))?;

        let state = self.node.get_state().await;
        if state.height < order.timeout_height {
            bail!(
                "this order does not expire until height {} — {} blocks away. Until then a \
                 buyer can still take it.",
                order.timeout_height,
                order.timeout_height - state.height
            );
        }

        let refund_pk = self.ensure_identity()?;
        let denoms = midstate::core::decompose_value(order.mds_amount);

        // Rebuild each unit's address and keep only those still unspent —
        // anything sold is gone, and asking the chain is the only way to know.
        let mut live: Vec<(usize, [u8; 32], u64, [u8; 32])> = Vec::new();
        let mut recovered = 0u64;
        for (i, (hash_hex, _)) in order.secrets.iter().enumerate() {
            let Some(value) = denoms.get(i).copied() else { continue };
            let secret_hash = parse_hex32(hash_hex)?;
            let addr = midstate::core::dex::limit_order_address(
                &secret_hash,
                value,
                order.timeout_height,
                &refund_pk,
            );
            // Salts were derived per unit at publish time and live in the
            // announcement; recover this unit's from the wallet's own coins.
            let salt = self
                .wallet
                .as_ref()
                .and_then(|w| w.coins().iter().find(|c| c.address == addr).map(|c| c.salt));
            let Some(salt) = salt else { continue };
            let coin = midstate::core::compute_coin_id(&addr, value, &salt);
            if state.coins.contains(&coin) {
                recovered += value;
                live.push((i, secret_hash, value, salt));
            }
        }
        if live.is_empty() {
            bail!("nothing left to reclaim — every unit of this order was sold or already swept");
        }

        // Pay it all back to a fresh reusable address.
        let dest = {
            let w = self.wallet.as_mut().unwrap();
            w.generate_mss(DEFAULT_MSS_HEIGHT, Some("reclaimed order".into()))?
        };
        let fee = (600 + 3000 + 100 + live.len() as u64 * 200) * 10 / 1024 + 20;
        if recovered <= fee {
            bail!("the remaining {recovered} units would not cover the {fee} unit fee to move them");
        }
        let mut outputs = Vec::new();
        for denom in midstate::core::decompose_value(recovered - fee) {
            let salt: [u8; 32] = rand::random();
            outputs.push(midstate::core::OutputData::Standard { address: dest, value: denom, salt });
        }

        let coin_ids: Vec<[u8; 32]> = live
            .iter()
            .map(|(_, h, v, s)| {
                let addr = midstate::core::dex::limit_order_address(h, *v, order.timeout_height, &refund_pk);
                midstate::core::compute_coin_id(&addr, *v, s)
            })
            .collect();

        let w = self.wallet.as_mut().unwrap();
        let (commitment, _salt) = w.prepare_commit(&coin_ids, &outputs, vec![], false, false)?;
        w.save()?;

        self.sends.insert(
            commitment,
            SendMeta {
                stage: SendStage::Committing,
                detail: "reclaiming expired order — solving commit proof-of-work".into(),
                amount: recovered - fee,
                fee,
                to: "reclaimed".into(),
                updated_at: now_secs(),
            },
        );
        self.set_stage(commitment, SendStage::Committing, "reclaiming expired order");
        self.broadcast_commit(commitment).await?;
        Ok(format!(
            "Reclaiming {} unit(s) worth {} from order {}.",
            live.len(),
            recovered - fee,
            &group_id[..8.min(group_id.len())]
        ))
    }


    // ── Taking an order ─────────────────────────────────────────────────

    fn evm_key(&self) -> Result<crate::evm::EvmKey> {
        let secret = self
            .wallet
            .as_ref()
            .and_then(|w| w.data.evm_secret)
            .ok_or_else(|| anyhow!("this wallet has no Base account"))?;
        crate::evm::EvmKey::from_secret(&secret)
    }

    fn swaps_view(&self) -> Vec<SwapView> {
        self.swaps
            .swaps
            .iter()
            .rev()
            .map(|s| SwapView {
                id: s.id.clone(),
                role: match s.role {
                    crate::swapbook::Role::Taker => "taker",
                    crate::swapbook::Role::Maker => "maker",
                }
                .into(),
                phase: s.phase.label().into(),
                detail: match &s.phase {
                    Phase::Failed { reason } => reason.clone(),
                    Phase::Done { note } => note.clone(),
                    Phase::EthLocked { .. } => {
                        "Your ETH is escrowed. If the seller never claims it, it refunds itself \
                         after the deadline."
                            .into()
                    }
                    Phase::SweepingMds { .. } => {
                        "The secret is out and your MDS is being collected on-chain.".into()
                    }
                    Phase::ConfirmingMds { .. } => {
                        "The collecting transaction is broadcast. Your MDS arrives once it is \
                         mined — usually a block or two."
                            .into()
                    }
                    _ => String::new(),
                },
                mds_value: s.mds_value,
                wei: s.wei.clone(),
                counterparty: s.counterparty_evm.clone(),
                eth_deadline: s.eth_deadline,
                settled: s.phase.settled(),
                tx: match &s.phase {
                    Phase::LockingEth { tx } | Phase::ClaimingEth { tx, .. } | Phase::RefundingEth { tx, .. } => {
                        Some(tx.clone())
                    }
                    _ => None,
                },
            })
            .collect()
    }


    // ── The swap watcher ────────────────────────────────────────────────

    /// Advance every live swap.
    ///
    /// This is the component that makes a swap safe to walk away from. Each
    /// leg has a deadline, and the loss cases are all "nobody acted in time"
    /// rather than "someone cheated" — so the job is simply never to be the
    /// side that failed to act.
    async fn tick_swaps(&mut self, tip: u64) -> Result<()> {
        if self.wallet.is_none() {
            return Ok(());
        }
        // A maker with live orders MUST scan even with no swaps yet — that is
        // precisely how an incoming lock is discovered. Gating on "already
        // watching something" made the maker side unreachable: it could never
        // acquire the first swap it was waiting for.
        let watching = self.swaps.swaps.iter().any(|s| s.active());
        let selling = !self.book.orders.is_empty();
        // Buy orders need it as much: a new bid learns its id here, and a
        // fill of one is found and claimed here.
        let bidding = self.book.bids.iter().any(|b| !b.cancelled);
        if !watching && !selling && !bidding {
            return Ok(());
        }
        let now = now_secs();
        let client = match BaseClient::new(self.dex_cfg.clone()) {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!("swap watcher cannot reach Base: {e:#}");
                return Ok(());
            }
        };
        let key = self.evm_key()?;

        // 1. Turn pending Base transactions into confirmed state. Swap ids
        //    fold in the mining timestamp, so they only exist post-receipt.
        let pending: Vec<(String, String)> = self
            .swaps
            .swaps
            .iter()
            .filter_map(|s| match &s.phase {
                Phase::LockingEth { tx } if !tx.is_empty() => Some((s.id.clone(), tx.clone())),
                _ => None,
            })
            .collect();
        for (id, tx_hex) in pending {
            let Ok(tx) = parse_hex32(&tx_hex) else { continue };
            match client.receipt(&tx).await {
                Ok(Some(r)) if r.success => {
                    if let Some(swap_id) = crate::base::locked_swap_id(&r.logs, &client.contract()) {
                        if let Some(s) = self.swaps.find_mut(&id) {
                            s.phase = Phase::EthLocked { swap_id: hex::encode(swap_id) };
                            s.updated = now;
                        }
                        self.swaps.touch();
                    }
                }
                Ok(Some(_)) => {
                    if let Some(s) = self.swaps.find_mut(&id) {
                        s.phase = Phase::Failed { reason: "the escrow transaction reverted".into() };
                    }
                    self.swaps.touch();
                }
                _ => {}
            }
        }

        // 1b. A freshly created bid has no id until its receipt lands, read
        //     from the logs of the contract it was made on.
        let pending_bids: Vec<(String, String, crate::eth_trade::Asset)> = self
            .book
            .bids
            .iter()
            .filter(|b| b.bid_id.is_empty() && !b.tx.is_empty())
            .map(|b| (b.tx.clone(), b.secret_hash.clone(), b.asset))
            .collect();
        for (tx_hex, hash_hex, asset) in pending_bids {
            let Ok(tx) = parse_hex32(&tx_hex) else { continue };
            let Ok(on) = BaseClient::for_asset(self.dex_cfg.clone(), asset) else { continue };
            if let Ok(Some(r)) = client.receipt(&tx).await {
                if !r.success {
                    // Reverted: nothing was escrowed, and the order never was.
                    if let Some(b) = self.book.bids.iter_mut().find(|b| b.secret_hash == hash_hex) {
                        b.cancelled = true;
                    }
                    self.book.save(&self.wallet_path);
                    self.ch_notice(format!("A {} buy order did not go through; nothing was escrowed.", asset.symbol()));
                } else {
                    if let Some(id) = crate::base::created_bid_id(&r.logs, &on.contract()) {
                        if let Some(b) =
                            self.book.bids.iter_mut().find(|b| b.secret_hash == hash_hex)
                        {
                            b.bid_id = hex::encode(id);
                        }
                        self.book.save(&self.wallet_path);
                    }
                }
            }
        }

        // 1c. Fill our resting bids (ETH: version-1 fills come from wallets
        //     that predate USDC).
        //
        // A seller who takes a bid locks MDS in a covenant paying our address
        // and announces it on midstate (MDXT) — which exists precisely because
        // the covenant address cannot be derived from the hashlock alone: it
        // also commits to the seller's timeout and refund key, which only they
        // know. Claiming that covenant is what publishes our secret and lets
        // them collect the ETH, so this step is the whole fill.
        let open_bids: Vec<crate::channels::MyBid> = self
            .book
            .bids
            .iter()
            .filter(|b| !b.cancelled && !b.bid_id.is_empty() && b.asset == crate::eth_trade::Asset::Eth)
            .cloned()
            .collect();
        if !open_bids.is_empty() {
            let height = self.node.get_state().await.height;
            let _ = self.dex.sync_midstate(&self.node, height).await;
            let state = self.node.get_state().await;
            let locks = self.dex.taker_locks.clone();
            for (_, t) in &locks {
                let hh = hex::encode(t.secret_hash);
                let Some(bid) = open_bids.iter().find(|b| b.secret_hash == hh) else { continue };
                if self.swaps.swaps.iter().any(|s| s.secret_hash == hh) {
                    continue; // already filling
                }
                // The covenant must pay US, and pay enough.
                if hex::encode(t.receiver_addr) != bid.mds_addr {
                    continue;
                }
                if t.value < bid.mds_amount {
                    self.ch_notice(format!(
                        "Ignored a partial fill of your buy order: {} MDS offered against {} asked.",
                        t.value, bid.mds_amount
                    ));
                    continue;
                }

                // `min_payout` is not carried in the announcement, so try the
                // sensible candidates and let the chain say which is real —
                // only the true address holds a live coin.
                let mut found = None;
                for min_payout in [t.value, bid.mds_amount] {
                    let script = midstate::core::script::compile_covenant_htlc(
                        &t.secret_hash,
                        &t.receiver_addr,
                        min_payout,
                        t.timeout_height,
                        &t.taker_mds_pk,
                    );
                    let addr = midstate::core::types::hash(&script);
                    let coin = midstate::core::compute_coin_id(&addr, t.value, &t.salt);
                    if state.coins.contains(&coin) {
                        found = Some(script);
                        break;
                    }
                }
                let Some(script) = found else { continue };

                // A fill we cannot claim is not a fill. Say so rather than
                // booking a swap the watcher will retry against forever.
                if !swap::unit_is_tradeable(t.value) {
                    self.ch_notice(format!(
                        "Ignored a fill of {} MDS against your buy order — below the {} unit \
                         minimum, so the claim would cost more than it collects.",
                        t.value,
                        swap::MIN_SWAP_UNIT
                    ));
                    continue;
                }

                // Claiming publishes our secret. Do it only while a seller holds
                // the reservation with time to collect: otherwise a stranger
                // could reserve and collect with it, and the seller who locked
                // would be left with nothing.
                match client.get_bid(parse_hex32(&bid.bid_id)?).await {
                    Ok(Some(b)) if b.filler != [0; 20] && b.fill_deadline >= now + swap::SETTLE_MARGIN_SECS / 2 => {}
                    Ok(_) => continue,
                    Err(e) => {
                        tracing::warn!("reading a buy order before claiming its fill: {e:#}");
                        continue;
                    }
                }
                // Enough time to claim before the seller can reclaim?
                if t.timeout_height <= height + 3 {
                    self.ch_notice(
                        "A fill for your buy order arrived too close to its timeout to claim \
                         safely."
                            .into(),
                    );
                    continue;
                }

                self.swaps.swaps.push(Swap {
                    id: hex::encode(&rand::random::<[u8; 8]>()),
                    role: crate::swapbook::Role::Maker,
                    secret_hash: hh.clone(),
                    preimage: Some(bid.secret.clone()),
                    mds_value: t.value,
                    wei: bid.wei.clone(),
                    group_id: bid.bid_id.clone(),
                    max_claim: t.value,
                    mds_timeout_height: t.timeout_height,
                    refund_pk: hex::encode(t.taker_mds_pk),
                    salt: hex::encode(t.salt),
                    counterparty_evm: String::new(),
                    eth_deadline: bid.expiry,
                    // The covenant only releases if we pay ourselves, so the
                    // destination is fixed by the script.
                    sweep_dest: Some(bid.mds_addr.clone()),
                    covenant_hex: Some(hex::encode(script)),
                    phase: Phase::SweepingMds {
                        preimage: bid.secret.clone(),
                        commitment: String::new(),
                    },
                    created: now,
                    updated: now,
                    sweep_retry_at: 0,
                    sweep_attempts: 0,
                });
                self.swaps.save(&self.wallet_path);
                self.ch_notice(format!(
                    "Your buy order is being filled — collecting {} MDS, which releases the \
                     secret the seller needs.",
                    t.value
                ));
            }
        }

        // 2. Read new contract events once, and let both roles use them.
        let head = client.block_number().await.unwrap_or(0);
        let safe = head.saturating_sub(self.dex_cfg.confirmations);
        if self.swaps.base_cursor == 0 {
            self.swaps.base_cursor = safe.saturating_sub(5_000);
        }
        // The cursor moves only as far as the read got: a range Base would
        // not serve is read again next tick, never skipped. Skipping one is
        // how a buyer misses the claim that carries its secret.
        let events = if safe > self.swaps.base_cursor {
            let from = self.swaps.base_cursor + 1;
            let part = client.scan(from, safe.min(from + 20_000)).await;
            if let Some(e) = &part.error {
                tracing::warn!("swap watcher stopped reading Base at block {}: {e:#}", part.reached + 1);
            }
            if part.reached > self.swaps.base_cursor {
                self.swaps.base_cursor = part.reached;
                self.swaps.touch();
            }
            part.events
        } else {
            Vec::new()
        };

        for (_, ev) in &events {
            match ev {
                // Maker: someone escrowed ETH against one of our order hashes.
                crate::base::Event::Locked { beneficiary, amount, hashlock, timeout, .. } => {
                    let hh = hex::encode(hashlock);
                    let mine = self.book.orders.iter().find_map(|o| {
                        o.secrets
                            .iter()
                            .position(|(h, _)| *h == hh)
                            .map(|i| (o.clone(), o.secrets[i].1.clone(), i))
                    });
                    let Some((order, _secret, _unit_ix)) = mine else { continue };
                    if *beneficiary != key.address {
                        continue; // escrowed to someone else
                    }
                    // Sell orders of this kind are no longer filled. Their lock
                    // pays whoever shows the secret, so once a claim here made
                    // it public, anyone could beat the buyer to the MDS. Left
                    // unclaimed, the buyer's ETH simply refunds.
                    if self.swaps.by_hash_mut(&hh).is_none() {
                        self.ch_notice(format!(
                            "Someone paid {amount} wei toward your old sell order {}. Old sell orders can no longer \
                             be filled safely, so their ETH is left to refund to them. Reclaim the order when it \
                             expires at height {}, and post a new one.",
                            &order.group_id[..8.min(order.group_id.len())],
                            order.timeout_height
                        ));
                        self.swaps.swaps.push(Swap {
                            id: hex::encode(&rand::random::<[u8; 8]>()),
                            role: crate::swapbook::Role::Maker,
                            secret_hash: hh.clone(),
                            preimage: None,
                            mds_value: 0,
                            wei: amount.to_string(),
                            group_id: order.group_id.clone(),
                            max_claim: 0,
                            mds_timeout_height: order.timeout_height,
                            refund_pk: String::new(),
                            salt: String::new(),
                            counterparty_evm: String::new(),
                            eth_deadline: *timeout,
                            sweep_dest: None,
                            covenant_hex: None,
                            phase: Phase::Failed { reason: "old sell orders are not filled; the buyer's ETH refunds to them".into() },
                            created: now,
                            updated: now,
                            sweep_retry_at: 0,
                            sweep_attempts: 0,
                        });
                        self.swaps.touch();
                    }
                    continue;
                }
                // Taker: the maker claimed, which published the preimage.
                crate::base::Event::Claimed { swap_id, preimage, .. } => {
                    let sid = hex::encode(swap_id);
                    let found = self.swaps.swaps.iter_mut().find(|s| {
                        matches!(&s.phase, Phase::EthLocked { swap_id } if *swap_id == sid)
                    });
                    if let Some(s) = found {
                        s.preimage = Some(hex::encode(preimage));
                        s.phase = Phase::SweepingMds {
                            preimage: hex::encode(preimage),
                            commitment: String::new(),
                        };
                        s.updated = now;
                        self.swaps.touch();
                    }
                }
                _ => {}
            }
        }

        // 3. Maker: send the claim that releases the preimage.
        let to_claim: Vec<(String, String, String)> = self
            .swaps
            .swaps
            .iter()
            .filter_map(|s| match (&s.phase, &s.preimage) {
                (Phase::ClaimingEth { swap_id, tx }, Some(p)) if tx.is_empty() => {
                    Some((s.id.clone(), swap_id.clone(), p.clone()))
                }
                _ => None,
            })
            .collect();
        for (id, swap_id, preimage) in to_claim {
            let (Ok(sid), Ok(pre)) = (parse_hex32(&swap_id), parse_hex32(&preimage)) else {
                continue;
            };
            match client.claim(&key, sid, pre).await {
                Ok(h) => {
                    if let Some(s) = self.swaps.find_mut(&id) {
                        s.phase = Phase::Done {
                            note: format!("ETH claimed in {}", hex::encode(h)),
                        };
                        s.updated = now;
                    }
                    self.swaps.touch();
                    self.ch_notice("Claimed the ETH — the trade is complete on your side.".into());
                }
                Err(e) => tracing::warn!("swap claim failed, will retry: {e:#}"),
            }
        }

        // 4. Taker: collect the MDS now that the preimage is public. Like any
        //    spend this is commit-then-reveal, so it takes two passes.
        let sweeping: Vec<Swap> = self
            .swaps
            .swaps
            .iter()
            .filter(|s| matches!(&s.phase, Phase::SweepingMds { .. }))
            .cloned()
            .collect();
        for sw in sweeping {
            let Phase::SweepingMds { preimage, commitment } = sw.phase.clone() else { continue };

            // Some failures are not worth retrying, and retrying them anyway
            // is how a wallet ends up logging the same line every two seconds
            // until someone edits the swap file by hand. Settle them instead,
            // with a reason that will render in the Trade view.
            if let Some(reason) = sweep_dead_end(&sw, tip) {
                tracing::error!(
                    swap = %sw.id,
                    value = sw.mds_value,
                    "sweep abandoned: {reason}"
                );
                if let Some(s) = self.swaps.find_mut(&sw.id) {
                    s.phase = Phase::Failed { reason: reason.clone() };
                    s.updated = now;
                }
                self.swaps.touch();
                self.ch_notice(format!(
                    "Swap {} cannot be completed: {reason}",
                    &sw.id[..8.min(sw.id.len())]
                ));
                continue;
            }

            // Transient failure already recorded — wait out the backoff.
            if !sw.sweep_due(now) {
                continue;
            }

            if commitment.is_empty() {
                match self.begin_sweep(&sw).await {
                    Ok(c) => {
                        if let Some(s) = self.swaps.find_mut(&sw.id) {
                            s.phase = Phase::SweepingMds { preimage, commitment: c };
                            s.updated = now;
                            s.sweep_ok();
                        }
                        self.swaps.touch();
                    }
                    Err(e) => {
                        let attempts = sw.sweep_attempts + 1;
                        tracing::warn!(
                            swap = %sw.id,
                            value = sw.mds_value,
                            attempts,
                            "sweep commit deferred: {e:#}"
                        );
                        if let Some(s) = self.swaps.find_mut(&sw.id) {
                            s.defer_sweep(now);
                        }
                        self.swaps.touch();
                    }
                }
            } else if let Ok(c) = parse_hex32(&commitment) {
                // Only reveal once the commitment is actually in chain state,
                // exactly as the ordinary send machine does.
                if self.node.check_commitment(c).await {
                    let mut fixed = sw.clone();
                    fixed.phase = Phase::SweepingMds { preimage, commitment: commitment.clone() };
                    match self.finish_sweep(&fixed).await {
                        Ok(()) => {
                            // Broadcast, not banked. The coins are only really
                            // ours once the reveal is mined and they appear in
                            // the UTXO set, so say "confirming" until then.
                            if let Some(s) = self.swaps.find_mut(&sw.id) {
                                s.phase = Phase::ConfirmingMds {
                                    commitment: commitment.clone(),
                                    sent_height: tip,
                                };
                                s.updated = now;
                                s.sweep_ok();
                            }
                            self.swaps.touch();
                            self.ch_notice(format!(
                                "Collecting {} MDS — the reveal is broadcast and will confirm \
                                 in a block or two.",
                                sw.mds_value
                            ));
                        }
                        Err(e) => {
                            let attempts = sw.sweep_attempts + 1;
                            tracing::warn!(
                                swap = %sw.id,
                                value = sw.mds_value,
                                attempts,
                                "sweep reveal deferred: {e:#}"
                            );
                            if let Some(s) = self.swaps.find_mut(&sw.id) {
                                s.defer_sweep(now);
                            }
                            self.swaps.touch();
                        }
                    }
                }
            }
        }

        // 4b. The reveal is out; wait for the coins to actually exist. A
        //     transaction in a mempool is not a transaction in a block.
        let confirming: Vec<Swap> = self
            .swaps
            .swaps
            .iter()
            .filter(|s| matches!(&s.phase, Phase::ConfirmingMds { .. }))
            .cloned()
            .collect();
        if !confirming.is_empty() {
            let state = self.node.get_state().await;
            for sw in confirming {
                let Phase::ConfirmingMds { commitment, sent_height } = sw.phase.clone() else {
                    continue;
                };
                let Ok((_, _, outputs, _)) = self.build_sweep(&sw) else { continue };
                let landed = outputs
                    .iter()
                    .filter_map(|o| o.coin_id())
                    .all(|id| state.coins.contains(&id));
                if landed {
                    if let Some(s) = self.swaps.find_mut(&sw.id) {
                        s.phase = Phase::Done {
                            note: format!("{} MDS collected", sw.mds_value),
                        };
                        s.updated = now;
                    }
                    self.swaps.touch();
                    let _ = self.events.send(WalletEvent::WalletChanged);
                    self.ch_notice(format!("Swap complete — {} MDS collected.", sw.mds_value));
                } else if tip.saturating_sub(sent_height) >= 3
                    && self.build_sweep(&sw).is_ok_and(|(ins, _, _, _)| ins.iter().any(|i| !state.coins.contains(&i.coin_id())))
                {
                    // The coin is gone and our outputs never came: someone else
                    // spent it first. Retrying cannot help; say so.
                    if let Some(s) = self.swaps.find_mut(&sw.id) {
                        s.phase = Phase::Failed { reason: "the MDS was taken by someone else before our claim landed".into() };
                        s.updated = now;
                    }
                    self.swaps.touch();
                    self.ch_notice(format!("A swap's {} MDS was taken by someone else before our claim landed.", sw.mds_value));
                } else if tip.saturating_sub(sent_height) >= 3 {
                    // Still nothing after a few blocks: rebroadcast rather than
                    // wait indefinitely on a transaction that may have been
                    // dropped. Re-sending an identical reveal is harmless.
                    if self.finish_sweep(&sw).await.is_ok() {
                        if let Some(s) = self.swaps.find_mut(&sw.id) {
                            s.phase = Phase::ConfirmingMds { commitment, sent_height: tip };
                        }
                        self.swaps.touch();
                    }
                }
            }
        }

        // 5. Taker: the maker never claimed, so take the ETH back.
        let to_refund: Vec<(String, String)> = self
            .swaps
            .swaps
            .iter()
            .filter(|s| s.should_refund(now))
            .filter_map(|s| match &s.phase {
                Phase::EthLocked { swap_id } => Some((s.id.clone(), swap_id.clone())),
                _ => None,
            })
            .collect();
        for (id, swap_id) in to_refund {
            let Ok(sid) = parse_hex32(&swap_id) else { continue };
            // A swap the watcher already recovered this way waits for its sweep.
            if self.swaps.swaps.iter().any(|s| s.id == id && s.preimage.is_some()) {
                continue;
            }
            match client.refund(&key, sid).await {
                Ok(h) => {
                    if let Some(s) = self.swaps.find_mut(&id) {
                        s.phase = Phase::RefundingEth { swap_id, tx: hex::encode(h) };
                        s.updated = now;
                    }
                    self.swaps.touch();
                    self.ch_notice(
                        "The seller did not claim in time — your ETH has been refunded.".into(),
                    );
                }
                Err(e) if format!("{e:#}").contains("settled") => {
                    // Claimed after all, and the event never reached us (the
                    // claim is where the secret is), or refunded by an
                    // earlier attempt of ours. Only the swap's own events
                    // say which, read from when the swap began; silence
                    // proves nothing, so it is asked again later.
                    if !self.eth.lookup_due(sid, now) {
                        continue;
                    }
                    let created = self.swaps.swaps.iter().find(|s| s.id == id).map_or(now, |s| s.created);
                    // Base makes a block every 2 seconds; a day's slack.
                    let from = head.saturating_sub(now.saturating_sub(created) / 2 + 43_200);
                    match client.find_settlement(sid, from, head).await {
                        Ok(Some(crate::base::Settlement::Claimed(pre))) => {
                            if let Some(s) = self.swaps.find_mut(&id) {
                                s.preimage = Some(hex::encode(pre));
                                s.phase = Phase::SweepingMds { preimage: hex::encode(pre), commitment: String::new() };
                                s.updated = now;
                            }
                            self.swaps.touch();
                            self.ch_notice("The seller did claim your ETH; collecting your MDS now.".into());
                        }
                        Ok(Some(crate::base::Settlement::Refunded)) => {
                            if let Some(s) = self.swaps.find_mut(&id) {
                                s.phase = Phase::Done { note: "the escrow was refunded".into() };
                            }
                            self.swaps.touch();
                        }
                        Ok(None) => tracing::warn!("swap {id} is settled on Base, but neither its claim nor its refund was found yet"),
                        Err(e) => tracing::warn!("looking up how a settled swap ended: {e:#}"),
                    }
                }
                Err(e) => tracing::warn!("refund failed, will retry: {e:#}"),
            }
        }

        if self.swaps.is_dirty() {
            self.swaps.save(&self.wallet_path);
        }
        Ok(())
    }

    /// Rebuild the sweep transaction exactly.
    ///
    /// See `sweep_dead_end` for which failures here are permanent.
    ///
    /// Every value here is derived from the swap record, never randomised: the
    /// commitment made in the first phase covers this precise transaction, so
    /// a reveal that regenerated its salts would hash differently and be
    /// rejected — after the commit has already been paid for.
    fn build_sweep(
        &self,
        sw: &Swap,
    ) -> Result<(
        Vec<midstate::core::types::InputReveal>,
        Vec<midstate::core::types::Witness>,
        Vec<midstate::core::OutputData>,
        [u8; 32],
    )> {
        let preimage = parse_hex32(sw.preimage.as_deref().unwrap_or(""))?;
        let secret_hash = parse_hex32(&sw.secret_hash)?;
        let refund_pk = parse_hex32(&sw.refund_pk)?;
        let salt = parse_hex32(&sw.salt)?;
        let dest = parse_hex32(
            sw.sweep_dest
                .as_deref()
                .ok_or_else(|| anyhow!("sweep destination not chosen yet"))?,
        )?;

        let (input, witness) = match &sw.covenant_hex {
            // A covenant HTLC from a seller filling our bid. Same claim
            // witness — preimage plus branch selector, no signature — but the
            // script is not a limit order, so use the bytecode as stored.
            Some(hexs) => {
                let bytecode = hex::decode(hexs).context("stored covenant is not hex")?;
                if midstate::core::types::hash(&preimage) != secret_hash {
                    bail!("stored preimage does not open this covenant");
                }
                (
                    midstate::core::types::InputReveal {
                        predicate: midstate::core::types::Predicate::Script { bytecode },
                        value: sw.mds_value,
                        salt,
                        commitment: None,
                    },
                    midstate::core::types::Witness::ScriptInputs(vec![
                        preimage.to_vec(),
                        vec![0x01],
                    ]),
                )
            }
            None => midstate::core::dex::limit_claim_input(
                &secret_hash,
                sw.max_claim,
                sw.mds_timeout_height,
                &refund_pk,
                sw.mds_value,
                salt,
                &preimage,
            )?,
        };

        // Fee covers a single-input reveal carrying this covenant's bytecode
        // and however many outputs the remainder decomposes into.
        //
        // Both arguments are derived from the swap record — the script is
        // either stored verbatim or rebuilt from stored parameters, and the
        // value never changes — so this is reproducible between the commit and
        // the reveal. That is a hard requirement, not an incidental property:
        // see `swap::resolve_sweep_fee`.
        // Exhaustive on purpose. `Predicate` has a single variant today
        // (every address is pay-to-script-hash), and if that ever changes this
        // should stop compiling rather than quietly fall back to a zero-length
        // script and under-estimate the fee.
        let script_bytes = match &input.predicate {
            midstate::core::types::Predicate::Script { bytecode } => bytecode.len(),
        };
        // Order matters: check the minimum first so an undersized unit reports
        // the threshold it failed rather than an arithmetic detail about fees.
        // Clearing the fee is necessary but not sufficient — a unit that nets a
        // trivial remainder is not a trade worth completing, and letting one
        // through here would mean advertising a threshold the rest of the code
        // does not honour.
        if !swap::unit_is_tradeable(sw.mds_value) {
            bail!(
                "unit of {} is below the {}-unit minimum and should never have been swapped",
                sw.mds_value,
                swap::MIN_SWAP_UNIT
            );
        }
        let (fee, denoms) = swap::resolve_sweep_fee(script_bytes, sw.mds_value).ok_or_else(|| {
            anyhow!(
                "unit of {} cannot cover the {}-unit fee for its own claim transaction",
                sw.mds_value,
                swap::sweep_fee(script_bytes, 1)
            )
        })?;
        // The fee is implicit — it is whatever the inputs exceed the outputs by
        // — so it is never written into the transaction. Check it anyway: this
        // is the one place the commitment's arithmetic can silently drift from
        // the reveal's, and a mismatch here is only discovered after the commit
        // has been paid for.
        debug_assert_eq!(
            denoms.iter().sum::<u64>() + fee,
            sw.mds_value,
            "sweep outputs plus fee must account for the whole unit"
        );
        tracing::debug!(
            swap = %sw.id,
            value = sw.mds_value,
            script_bytes,
            outputs = denoms.len(),
            fee,
            "built sweep"
        );
        let mut outputs = Vec::new();
        for (i, denom) in denoms.into_iter().enumerate() {
            let mut h = Vec::with_capacity(48);
            h.extend_from_slice(b"mds_swap_out_v1");
            h.extend_from_slice(&preimage);
            h.extend_from_slice(&(i as u32).to_le_bytes());
            let out_salt = midstate::core::types::hash(&h);
            outputs.push(midstate::core::OutputData::Standard {
                address: dest,
                value: denom,
                salt: out_salt,
            });
        }

        let mut h = Vec::with_capacity(48);
        h.extend_from_slice(b"mds_swap_sweep_v1");
        h.extend_from_slice(&preimage);
        let tx_salt = midstate::core::types::hash(&h);

        Ok((vec![input], vec![witness], outputs, tx_salt))
    }

    fn sweep_commitment(&self, sw: &Swap) -> Result<[u8; 32]> {
        let (inputs, _, outputs, tx_salt) = self.build_sweep(sw)?;
        let in_ids: Vec<[u8; 32]> = inputs.iter().map(|i| i.coin_id()).collect();
        let out_ids: Vec<[u8; 32]> = outputs.iter().filter_map(|o| o.coin_id()).collect();
        Ok(midstate::core::types::compute_commitment(&in_ids, &out_ids, &tx_salt))
    }

    /// Phase one of collecting the MDS: choose a destination, commit.
    async fn begin_sweep(&mut self, sw: &Swap) -> Result<String> {
        // A covenant HTLC only releases if the spend pays its receiver address,
        // so the destination is dictated by the script rather than chosen. A
        // limit order has no such rule and can go anywhere.
        let dest = match &sw.sweep_dest {
            Some(fixed) => parse_hex32(fixed)?,
            None => {
                let w = self.wallet.as_mut().ok_or_else(|| anyhow!("wallet is locked"))?;
                w.generate_mss(DEFAULT_MSS_HEIGHT, Some("swap proceeds".into()))?
            }
        };
        // Persist the destination before committing to it.
        if let Some(rec) = self.swaps.find_mut(&sw.id) {
            rec.sweep_dest = Some(hex::encode(dest));
        }
        self.swaps.save(&self.wallet_path);

        let mut fixed = sw.clone();
        fixed.sweep_dest = Some(hex::encode(dest));
        let commitment = self.sweep_commitment(&fixed)?;
        self.commit_external(commitment).await?;
        Ok(hex::encode(commitment))
    }

    /// Phase two: the commitment is on-chain, so publish the reveal that
    /// actually moves the coins.
    async fn finish_sweep(&mut self, sw: &Swap) -> Result<()> {
        let (inputs, witnesses, outputs, salt) = self.build_sweep(sw)?;
        self.node
            .send_transaction(Transaction::Reveal { inputs, witnesses, outputs, salt })
            .await
            .context("sweep reveal rejected")?;
        Ok(())
    }


    // ── Placing a buy order ─────────────────────────────────────────────

    /// Escrow ETH or USDC in its contract as a resting bid for MDS.
    ///
    /// The direction is inverted from a sell order, and it matters: here WE
    /// generate the secret. A seller who wants the bid locks MDS on midstate
    /// against our hash, we claim that covenant — which publishes the secret —
    /// and the seller then uses it to collect the escrow. So the escrow is
    /// only ever paid out against a secret we chose to release.
    ///
    /// USDC is paid in with a permit signed for exactly the escrow, in the
    /// same transaction: no standing approval is left behind.
    async fn place_bid(
        &mut self,
        asset: crate::eth_trade::Asset,
        mds_amount: u64,
        wei_s: &str,
        ttl_secs: u64,
        bond_s: &str,
    ) -> Result<String> {
        use crate::eth_trade::Asset;
        if self.wallet.is_none() {
            bail!("wallet is locked");
        }
        let wei: u128 = wei_s.parse().unwrap_or(0);
        let bond: u128 = bond_s.parse().unwrap_or(0);
        if mds_amount == 0 || wei == 0 {
            bail!("both the MDS amount and the {} you are offering must be greater than zero", asset.symbol());
        }
        if !(3_600..=7_776_000).contains(&ttl_secs) {
            bail!("the contract requires a bid lifetime between 1 hour and 90 days");
        }

        let key = self.evm_key()?;
        let client = BaseClient::for_asset(self.dex_cfg.clone(), asset)?;
        if asset == Asset::Usdc {
            let have = client.token_balance(&key.address).await.context("could not read your USDC balance")?;
            anyhow::ensure!(have >= wei, "this escrows {}; your Base account holds {}", asset.format(wei, 6), asset.format(have, 6));
            // A permit takes the token's next nonce: one USDC payment at a time.
            anyhow::ensure!(!self.token_payment_in_flight(), "another USDC payment of yours is still confirming; post this once it has");
        }

        // Somewhere for the seller to pay. A fresh reusable address, because a
        // one-time key that gets used elsewhere would strand the fill.
        let mds_addr = {
            let w = self.wallet.as_mut().unwrap();
            w.generate_mss(DEFAULT_MSS_HEIGHT, Some("buy order".into()))?
        };

        // The contract rejects a reused hashlock outright, and reuse would let
        // a stranger collect with an already-public preimage.
        let secret: [u8; 32] = rand::random();
        let secret_hash = qb::hash_bytes(&secret);
        let now = now_secs();

        // Record before broadcasting: the secret is the only irreplaceable
        // part, and ETH must never be escrowed against a hash we cannot open.
        self.book.bids.push(channels::MyBid {
            bid_id: String::new(),
            tx: String::new(),
            secret_hash: hex::encode(secret_hash),
            secret: hex::encode(secret),
            mds_amount,
            wei: wei.to_string(),
            fill_bond: bond.to_string(),
            mds_addr: hex::encode(mds_addr),
            expiry: now + ttl_secs,
            created: now,
            cancelled: false,
            asset,
        });
        self.book.save(&self.wallet_path);

        let tx = match asset {
            Asset::Eth => client.create_bid(&key, secret_hash, mds_amount, mds_addr, ttl_secs, bond, wei).await?,
            Asset::Usdc => {
                let (_, base_now) = client.head().await?;
                let permit = client.permit(&key, wei, base_now).await?;
                let data = crate::base::token_bid_call(secret_hash, wei, mds_amount, mds_addr, ttl_secs, bond, Some(&permit))?;
                client.send(&key, 0, data).await?
            }
        };
        if let Some(b) = self.book.bids.last_mut() {
            b.tx = hex::encode(tx);
        }
        self.book.save(&self.wallet_path);
        self.ch_notice(format!(
            "Buy order escrowed: {} for {} MDS units. Sellers can now fill it.",
            asset.format(wei, if asset == Asset::Eth { 8 } else { 6 }),
            mds_amount
        ));
        Ok(hex::encode(tx))
    }

    async fn cancel_bid(&mut self, bid_id: &str) -> Result<String> {
        let bid = self
            .book
            .bids
            .iter()
            .find(|b| b.bid_id == bid_id)
            .cloned()
            .ok_or_else(|| anyhow!("no such buy order in this wallet"))?;
        let id = parse_hex32(&bid.bid_id)?;
        let key = self.evm_key()?;
        let client = BaseClient::for_asset(self.dex_cfg.clone(), bid.asset)?;
        let tx = client.cancel_bid(&key, id).await?;
        if let Some(b) = self.book.bids.iter_mut().find(|b| b.bid_id == bid_id) {
            b.cancelled = true;
        }
        self.book.save(&self.wallet_path);
        Ok(format!("Cancelling — your {} returns in {}", bid.asset.symbol(), hex::encode(tx)))
    }

    fn my_bids_view(&self) -> Vec<MyBidView> {
        self.book
            .bids
            .iter()
            .rev()
            .map(|b| MyBidView {
                bid_id: b.bid_id.clone(),
                tx: b.tx.clone(),
                mds_amount: b.mds_amount,
                wei: b.wei.clone(),
                fill_bond: b.fill_bond.clone(),
                expiry: b.expiry,
                status: if b.cancelled {
                    "cancelled".into()
                } else if b.bid_id.is_empty() {
                    // The contract folds the mining timestamp into the id, so
                    // it does not exist until the transaction is mined.
                    "confirming".into()
                } else {
                    "open".into()
                },
                cancelled: b.cancelled,
                asset: b.asset.symbol().into(),
            })
            .collect()
    }

    // ── Incoming scan ───────────────────────────────────────────────────

    async fn tick(&mut self) {
        let status = self.sync_status().await;
        let _ = self.events.send(WalletEvent::NodeTick { status: status.clone() });
        // First, so a payment waiting on a name's wallet is answered (sent,
        // or refused) even while the wallet is locked or the node syncs.
        self.tick_name_sends(status.height).await;

        if self.wallet.is_none() {
            return;
        }
        // Midwimble runs on its own node, so the MDW account scans whether or
        // not midstate has caught up; what needs midstate's tip waits for it
        // inside (adverts, takes, swap steps).
        let t = Instant::now();
        self.tick_mwb(status.height).await;
        note_slow("the midwimble tick", t);
        // The PQ half of the same tick: scan the payloads since the last pass
        // and persist what was found. Runs beside the legacy scan rather than
        // inside it, because the two ledgers advance independently.
        let t = Instant::now();
        if let Err(e) = self.tick_pq().await {
            tracing::warn!("PQ tick: {e:#}");
        }
        note_slow("the PQ tick", t);
        if status.is_syncing {
            return;
        }
        let t = Instant::now();
        if let Err(e) = self.tick_channels(status.height).await {
            tracing::warn!("channel tick: {e:#}");
        }
        self.tick_sealed(status.height).await;
        note_slow("the channel tick", t);
        let t = Instant::now();
        if let Err(e) = self.tick_swaps(status.height).await {
            tracing::warn!("swap tick: {e:#}");
        }
        self.tick_eth(status.height).await;
        note_slow("the ETH swap tick", t);
        let tip = status.height;
        let t = Instant::now();
        self.check_new_mss_trees();
        self.refresh_bonds_live().await;
        self.advance_registrations().await;
        self.tick_co_bonds().await;
        note_slow("the bond tick", t);
        let t = Instant::now();
        self.tick_rentals(tip).await;
        self.tick_plans(tip).await;
        self.tick_names(tip).await;
        note_slow("the rental and plan tick", t);

        // A restore pass records the window it starts with at height 0; one
        // whose start was never recorded (interrupted between passes) restarts.
        if self.restore.as_ref().is_some_and(|rs| rs.start.is_none()) {
            if self.scan_pos != 0 {
                self.scan_pos = 0;
                self.persist_scan_pos();
            }
            let win = restore::window(self.wallet.as_ref().unwrap());
            if let Some(rs) = self.restore.as_mut() {
                rs.begin(win);
            }
            self.save_restore();
        }
        if tip <= self.scan_pos {
            if self.restore.is_some() && restore::tip_is_current(status.timestamp, now_secs()) {
                self.finish_restore_pass().await;
            }
            return;
        }
        // `scan_pos` is the first height NOT yet scanned (it is assigned `end`,
        // which is an exclusive bound). Start there — adding 1 would skip it.
        // Valid batch indices are 0..tip, so `end = tip` covers the tip block.
        let start = self.scan_pos;
        let end = tip.min(self.scan_pos + SCAN_CHUNK);

        // Watch targets: HD-derived watch list ∪ every address we already
        // hold coins or MSS keys on (covers sibling sends to used addresses)
        // ∪ the addresses of our plans, for payments made to them.
        let plan_watch = self.plan_watch(end);
        let addrs: Vec<[u8; 32]> = {
            let w = self.wallet.as_ref().unwrap();
            let mut set: HashSet<[u8; 32]> = w.watched_addresses().into_iter().collect();
            set.extend(w.coins().iter().map(|c| c.address));
            set.extend(w.mss_keys().iter().map(|m| midstate::core::compute_address(&m.master_pk)));
            set.extend(plan_watch.keys().copied());
            set.into_iter().collect()
        };

        // Storage-backed scan is synchronous — keep it off the actor thread.
        let node = self.node.clone();
        let t = Instant::now();
        let scan = tokio::task::spawn_blocking(move || node.scan_addresses(&addrs, start, end)).await;
        note_slow("the coin scan", t);

        let found = match scan {
            Ok(Ok(coins)) => coins,
            Ok(Err(e)) => {
                tracing::warn!("scan [{start},{end}] failed: {e:#}");
                return;
            }
            Err(e) => {
                tracing::warn!("scan task panicked: {e}");
                return;
            }
        };

        // During a restore, every output ever paid to one of our keys (spent
        // or not) shows how far the phrase's history reaches: keep WOTS_GAP
        // keys and MSS_GAP trees watched past the highest one. If that grew
        // the window, scan this chunk again before moving on: keys added now
        // were not watched for its later blocks.
        let mut rescan_chunk = false;
        if self.restore.is_some() && !found.is_empty() {
            let addrs: Vec<[u8; 32]> = found.iter().map(|sc| sc.address).collect();
            let used = restore::highest_used(self.wallet.as_ref().unwrap(), &addrs);
            let moved = self.restore.as_mut().map(|rs| rs.note_used(used)).unwrap_or(false);
            if moved {
                let target = self
                    .restore
                    .as_ref()
                    .map(|rs| (rs.highest_wots, rs.highest_mss))
                    .unwrap_or((None, None));
                let w = self.wallet.as_mut().unwrap();
                match restore::extend(w, target, DEFAULT_MSS_HEIGHT) {
                    Ok(true) => {
                        rescan_chunk = true;
                        tracing::info!(
                            "restore: highest used key {:?}, watching {:?}",
                            target,
                            restore::window(w)
                        );
                    }
                    Ok(false) => {}
                    Err(e) => tracing::warn!("restore: could not extend the watch window: {e:#}"),
                }
                self.save_restore();
            }
        }

        // Only coins still unspent are imported. The scan returns every output
        // ever paid to a watched address, and a coin spent long ago is not
        // money: imported, it sat in the balance as "unconfirmed" forever.
        let state = self.node.get_state().await;
        let found: Vec<_> = found.into_iter().filter(|sc| state.coins.contains(&sc.coin_id)).collect();
        // Payments to our plans' addresses belong to the plans, not the wallet.
        let found = if plan_watch.is_empty() { found } else { self.take_plan_gifts(found, &plan_watch) };

        // Coins arriving at a key we already spent from are quarantined by
        // `import_scanned` (a second signature would leak the key), so they
        // never reach the balance. Say so explicitly rather than dropping them
        // silently — the money is real and the recipient needs to know.
        let mut stranded: Vec<(u64, [u8; 32])> = Vec::new();
        {
            let w = self.wallet.as_ref().unwrap();
            let mss_addrs: HashSet<[u8; 32]> = w
                .mss_keys()
                .iter()
                .map(|m| midstate::core::compute_address(&m.master_pk))
                .collect();
            let burned: HashSet<[u8; 32]> = w
                .coins()
                .iter()
                .filter(|c| c.wots_signed)
                .map(|c| c.address)
                .collect();
            let held: HashSet<[u8; 32]> = w.coins().iter().map(|c| c.coin_id).collect();
            for sc in &found {
                // Only payments new to the wallet: a restore scans chunks more
                // than once, and a coin already set aside was reported then.
                if burned.contains(&sc.address)
                    && !mss_addrs.contains(&sc.address)
                    && !held.contains(&sc.coin_id)
                {
                    stranded.push((sc.value, sc.address));
                }
            }
        }
        for (value, addr) in &stranded {
            let _ = self.events.send(WalletEvent::Warning {
                text: format!(
                    "Payment of {} arrived at {}, a one-time address this wallet has already \
                     spent from. It cannot be recovered — that key can never sign again.",
                    value,
                    &midstate::core::encode_address_with_checksum(addr)[..12]
                ),
            });
        }

        let mut new_ids = Vec::new();
        let mut new_value = 0u64;
        {
            let w = self.wallet.as_mut().unwrap();
            for sc in &found {
                match w.import_scanned(sc.address, sc.value, sc.salt, None) {
                    Ok(Some(id)) => {
                        new_ids.push(id);
                        new_value += sc.value;
                    }
                    Ok(None) => {}
                    Err(e) => tracing::warn!("import of scanned coin failed: {e:#}"),
                }
            }
            if !new_ids.is_empty() {
                w.record_received(new_ids.clone(), status.timestamp);
                if let Err(e) = w.save() {
                    tracing::error!("wallet save after import failed: {e:#}");
                }
            }
        }
        // A key the wallet has no record of signing may still have signed on
        // chain (a restore, or another copy of this phrase).
        if !new_ids.is_empty() {
            self.quarantine_signed_keys().await;
        }

        if !rescan_chunk {
            self.scan_pos = end;
            self.persist_scan_pos();
        }

        if !new_ids.is_empty() {
            let _ = self.events.send(WalletEvent::Incoming {
                total_value: new_value,
                count: new_ids.len(),
                height: end,
            });
            let _ = self.events.send(WalletEvent::WalletChanged);
        }
    }

    // ── Scan-position sidecar ───────────────────────────────────────────

    fn scan_pos_path(&self) -> PathBuf {
        self.wallet_path.with_extension("scanpos")
    }
    fn load_scan_pos(&self) -> u64 {
        std::fs::read_to_string(self.scan_pos_path())
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    }
    fn persist_scan_pos(&self) {
        let _ = std::fs::write(self.scan_pos_path(), self.scan_pos.to_string());
    }
}

/// Why this sweep can never succeed, if it never can.
///
/// The distinction the watcher needs is between "try again shortly" and "this
/// will fail identically forever". Only the second kind should settle the swap
/// — a node that happens to be unreachable must not cost anyone their claim.
///
/// Returns `None` when the sweep is merely failing, which is the normal case
/// and stays on the retry path.
fn sweep_dead_end(sw: &Swap, tip: u64) -> Option<String> {
    // Below the minimum the claim transaction costs more than it collects.
    // Nothing about waiting changes that: the unit's value is fixed at the
    // moment the covenant was funded.
    if !swap::unit_is_tradeable(sw.mds_value) {
        return Some(format!(
            "the unit is {} units, below the {} minimum needed to pay for its own claim \
             transaction — it cannot be collected",
            sw.mds_value,
            swap::MIN_SWAP_UNIT
        ));
    }
    // Past the covenant's timelock the refund branch is open and the coins
    // belong to the other side. Retrying here is not just futile, it hides the
    // fact that the swap has been lost.
    if tip > sw.mds_timeout_height {
        return Some(format!(
            "the covenant's claim window closed at height {} (now {}), so the seller can \
             reclaim the MDS",
            sw.mds_timeout_height, tip
        ));
    }
    // A sweep needs the preimage; without one there is nothing to build.
    if sw.preimage.as_deref().unwrap_or("").is_empty() {
        return Some("no preimage was ever recorded for this swap".to_string());
    }
    None
}

fn parse_hex32(s: &str) -> Result<[u8; 32]> {
    let b = hex::decode(s.trim())?;
    let arr: [u8; 32] = b.as_slice().try_into().map_err(|_| anyhow!("expected 32 bytes"))?;
    Ok(arr)
}

/// Reconstruct (recipient_amount, fee) for a resumed pending commit:
/// change outputs are identified by `change_seeds`; fee = inputs − outputs.
fn reconstruct_meta(
    w: &Wallet,
    inputs: &[[u8; 32]],
    outputs: &[midstate::core::OutputData],
    commitment: &[u8; 32],
) -> (u64, u64) {
    let out_value = |o: &midstate::core::OutputData| match o {
        midstate::core::OutputData::Standard { value, .. } => *value,
        _ => 0,
    };
    let out_sum: u64 = outputs.iter().map(out_value).sum();
    let in_sum: u64 = inputs.iter().filter_map(|id| w.find_coin(id)).map(|c| c.value).sum();
    let change_sum: u64 = w
        .find_pending(commitment)
        .map(|p| {
            p.change_seeds
                .iter()
                .filter_map(|(idx, _)| outputs.get(*idx))
                .map(out_value)
                .sum()
        })
        .unwrap_or(0);
    (out_sum.saturating_sub(change_sum), in_sum.saturating_sub(out_sum))
}

/// A proposed next state for a channel we send on.
struct Draft {
    sender_amt: u64,
    receiver_amt: u64,
    htlcs: Vec<qb::Htlc>,
}

fn chat_dictionary_vec() -> Vec<String> {
    midstate::chat::CHAT_DICTIONARY
        .iter()
        .map(|w| -> String {
            let w: &str = w.as_ref();
            w.to_string()
        })
        .collect()
}

/// The walkthrough shown before a swap starts. Written for someone who has
/// never done one: what happens, in order, and who is waiting on whom.
fn swap_steps(side: Side, rail: Rail) -> Vec<String> {
    let mds_leg = match rail {
        Rail::Submarine => "over your payment channel — instant, nothing touches the chain",
        Rail::OnChain => "as an on-chain lock — two confirmations on a 60-second chain",
    };
    match side {
        Side::SellMds => vec![
            "Your wallet picks a secret and publishes only its hash. Nobody can              reverse it, and both chains lock against that same hash.".into(),
            format!("You lock the MDS {mds_leg}. If the other side never pays, it comes                      straight back to you."),
            "They escrow the ETH on Base against the same hash. You can verify the              amount before doing anything further.".into(),
            "You claim the ETH, which publishes the secret. This is the only moment              either side is committed.".into(),
            "They read the secret and take the MDS. The swap is done — if they never              do, your lock expires and returns to you anyway.".into(),
        ],
        Side::BuyMds => vec![
            "The seller picks a secret and shows you its hash. Both legs lock to it.".into(),
            format!("They lock the MDS {mds_leg}. Your wallet checks the amount and the                      deadline before you commit anything."),
            "You escrow the ETH on Base. It is refundable to you if the swap stalls.".into(),
            "They claim the ETH, publishing the secret in the process.".into(),
            "Your wallet spots the secret and takes the MDS automatically. If the seller              never claims, your ETH refunds itself after the deadline.".into(),
        ],
    }
}
