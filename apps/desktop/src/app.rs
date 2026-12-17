//! Application state and frame loop. All chain/wallet truth arrives as
//! [`Msg`]s from the bridge; the UI only renders state and emits [`Action`]s.

use crate::bridge::{dispatch, Action, Msg, Reads};
use crate::theme;
use crate::views;
use crate::watchdog;
use eframe::egui::{self, Align2, Color32, FontId, RichText};
use midstate_walletd::api::*;
use midstate_walletd::WalletdHandle;
use std::sync::mpsc::{Receiver, Sender};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Dashboard,
    Send,
    Receive,
    Names,
    Burns,
    History,
    Coins,
    Chat,
    Channels,
    Trade,
    Bonds,
    Plans,
    Node,
    Settings,
}

impl Tab {
    pub const ALL: [Tab; 14] = [
        Tab::Dashboard,
        Tab::Send,
        Tab::Receive,
        Tab::Names,
        Tab::Burns,
        Tab::History,
        Tab::Coins,
        Tab::Chat,
        Tab::Channels,
        Tab::Trade,
        Tab::Bonds,
        Tab::Plans,
        Tab::Node,
        Tab::Settings,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Tab::Dashboard => "Dashboard",
            Tab::Send => "Send",
            Tab::Receive => "Receive",
            Tab::Names => "Names",
            Tab::Burns => "Burns",
            Tab::History => "History",
            Tab::Coins => "Coins",
            Tab::Chat => "Messages",
            Tab::Channels => "Channels",
            Tab::Trade => "Trade",
            Tab::Bonds => "Bonds",
            Tab::Plans => "Plans",
            Tab::Node => "Node",
            Tab::Settings => "Settings",
        }
    }
}

/// Sub-navigation within the Coins tab.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CoinsTab {
    Holdings,
    Housekeeping,
    Advanced,
    /// The MDW account's coins.
    Mdw,
}

/// Sub-navigation within the Channels tab.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ChanTab {
    List,
    Pay,
    Hub,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Onboard {
    Menu,
    Create,
    Sheet,
    Confirm,
    Restore,
    Unlock,
}

/// How long a frame may spend on walletd's messages before drawing.
const MESSAGE_BUDGET: std::time::Duration = std::time::Duration::from_millis(8);

pub struct App {
    rt: tokio::runtime::Runtime,
    pub msg_tx: Sender<Msg>,
    msg_rx: Receiver<Msg>,
    /// Reads already on their way, so polls do not pile up behind a busy
    /// walletd (see `Reads`).
    reads: Reads,
    pub handle: Option<WalletdHandle>,
    pub boot_error: Option<String>,

    // Chain / wallet state
    pub status: Option<WalletStatus>,
    pub sync: Option<SyncStatus>,
    pub balance: Option<Balance>,
    pub coins: Vec<CoinView>,
    /// The wallet's PQ receive address, once the bridge has answered.
    pub pq_address: Option<String>,
    /// What the PQ set holds, and how far the wallet has scanned it.
    pub pq_balance: Option<midstate_walletd::api::PqBalance>,
    /// A one-line answer to the last PQ action (sent, migrated, or why not).
    pub pq_notice: String,
    /// What the PQ send panel's destination last resolved to, checked against a
    /// `.mds` name's commitment. The view only sends from a target that still
    /// matches what is typed.
    pub pq_target: Option<midstate_walletd::api::PqTarget>,
    pub addresses: Vec<AddressInfo>,
    /// Names this wallet registered (MSN-1), and the one being typed.
    pub names: Vec<NameView>,
    pub name_input: String,
    /// The name whose records are open for editing, and the edit.
    pub name_edit: Option<(String, NameEdit)>,
    pub name_years: u64,
    /// The name looked up in Find, and the spend waiting on a confirm.
    pub name_card: Option<NameCard>,
    pub name_confirm: Option<&'static str>,
    pub name_market: Vec<MarketView>,
    pub name_deals: Vec<SoldView>,
    /// Market filters: search text, kind (0 all, 1 sale, 2 rent), sort (0 cheapest, 1 dearest, 2 ending soonest).
    pub market_query: String,
    pub market_kind: usize,
    pub market_sort: usize,
    /// A watch's price cap, in gMDS (empty: claim only).
    pub watch_max: String,
    /// The name being given away, and to whom.
    pub name_give: Option<(String, String)>,
    pub names_last_poll: f64,
    /// The Burns page (MSB-1): the chain's burn and this wallet's backing,
    /// the burn being drafted, the document picked to notarize, and what is
    /// known of it.
    pub burns: Option<BurnsView>,
    pub burns_last_poll: f64,
    pub burn_form: crate::views::burns::BurnForm,
    pub doc: Option<crate::views::burns::Doc>,
    pub doc_path: String,
    pub notary: Option<NotaryView>,
    /// What backs the name in the Send box (MSB-1), once asked.
    pub payee_backing: Option<(String, Option<BackingView>)>,
    /// The name an offer is being made for, and its price (gMDS) and days.
    pub name_offer: Option<(String, bool, String, String)>,
    pub history: Vec<HistoryView>,
    pub sends: Vec<SendProgress>,
    pub node: Option<NodeInfo>,
    /// Local mining status. `None` until the Node tab has been opened once.
    pub mining: Option<MiningView>,
    /// Hasher thread count the user has dialled in. 0 = every core.
    pub mining_threads: usize,
    /// What the hasher hashes on: GPUs and CPU, GPUs only, or CPU only.
    pub mining_backend: MinerBackend,
    /// Pool the hasher should connect to. Blank means this machine's own pool.
    pub mining_pool: String,
    /// True once the user has edited the pool field, so a status refresh stops
    /// overwriting what they are typing.
    pub mining_pool_touched: bool,

    // UI state
    pub tab: Tab,
    /// The simple view (Home, Send, Receive, Activity, Messages, Names,
    /// Settings) rather than every tab.
    pub simple: bool,
    pub simple_flow: crate::views::simple::send::Flow,
    /// MDS (0) or MDW (1) on the simple Send and Receive pages.
    pub simple_asset: usize,
    /// The simple Send page's amount, in gMDS as typed.
    pub simple_amount: String,
    /// The simple Receive page asked walletd for a reusable address.
    pub simple_addr_asked: bool,
    pub name_copied_at: Option<f64>,
    /// Which name the simple view copied last.
    pub name_input_copied: String,
    pub updater: crate::update::Updater,
    pub onboard: Onboard,
    pub busy: bool,
    pub error: String,
    pub toasts: Vec<(f64, String)>,

    // Onboarding forms
    pub pw: String,
    pub pw2: String,
    pub phrase: String,
    pub mnemonic: Vec<String>,
    pub quiz: Vec<(usize, String)>,

    // Send form
    pub send_to: String,
    pub send_amount: String,
    pub send_private: bool,
    pub addr_ok: Option<bool>,
    pub addr_reason: Option<String>,
    /// The address a name in `send_to` pays.
    pub addr_resolved: Option<String>,

    // Receive
    pub recv_label: String,
    pub recv_mss: bool,
    pub current_addr: Option<AddressInfo>,
    pub qr: Option<(String, egui::TextureHandle)>,
    pub copied_at: Option<f64>,

    // Settings / node
    pub rescan_h: String,
    pub settings_msg: String,

    // Sync progress bookkeeping (client-side rate/ETA over recent ticks)
    pub t0: std::time::Instant,
    pub sync_samples: std::collections::VecDeque<(f64, u64)>,
    pub primer_page: usize,

    // Chat
    pub chat: Vec<ChatView>,
    pub chat_dict: Vec<String>,
    pub chat_busy: bool,
    pub chat_last_poll: f64,
    /// Sealed conversations, newest first, and the messenger showing them.
    pub conversations: Vec<ConversationView>,
    pub msgr: crate::views::chat::Messenger,
    pub sealed_busy: bool,
    /// What a name can point at, of this wallet's (its plans).
    pub name_targets: Vec<PayTargetView>,

    // Q-Bolt channels
    pub channels: Vec<ChannelView>,
    pub chan_identity: Option<IdentityView>,
    pub chan_peer: String,
    pub chan_amount: String,
    pub chan_life: String,
    pub chan_pay: std::collections::HashMap<String, String>,
    pub chan_last_poll: f64,
    pub invoices: Vec<InvoiceView>,
    /// The hub policy as the daemon last reported it. Never written to by the
    /// settings UI — it is the baseline unsaved edits are compared against.
    pub hub: Option<HubView>,
    /// Local, unsaved edits to that policy.
    ///
    /// Kept separate from `hub` on purpose. Writing edits straight back into
    /// `hub` makes the two identical again on the very next frame, so the
    /// "changed" test goes false and the Save button disappears one frame
    /// after it appears — visible for about 16ms, and impossible to click.
    /// The edit then lives only in the GUI's memory and is never sent to the
    /// daemon, which is why toggling a policy appeared to work and changed
    /// nothing.
    pub hub_draft: Option<HubView>,
    pub inv_amount: String,
    pub pay_invoice_text: String,
    pub last_invoice: Option<InvoiceView>,
    pub node_last_poll: f64,
    pub theme_applied: Option<bool>,
    pub send_unit: usize,
    pub balance_unit: usize,
    pub ask_peer: String,
    pub ask_pending: bool,
    pub coins_tab: CoinsTab,
    pub hist_filter: usize,
    pub hist_search: String,
    pub hist_open: Option<usize>,
    pub evm: Option<EvmAccountView>,
    pub book: Option<OrderBookView>,
    pub dex_cfg: Option<DexConfigView>,
    /// What walletd currently holds, so edits have a baseline to differ from.
    pub dex_cfg_saved: Option<DexConfigView>,
    pub dex_syncing: bool,
    pub dex_last_sync: f64,
    pub dex_last_poll: f64,
    // Guided swap
    pub my_orders: Vec<MyOrderView>,
    pub swaps: Vec<SwapView>,
    pub my_bids: Vec<MyBidView>,
    pub hubs: Vec<HubAdView>,
    pub bid_mds: String,
    pub bid_wei: String,
    pub bid_hours: String,
    pub bid_bond: String,
    pub own_phrase: bool,
    pub chan_tab: ChanTab,
    pub verify_input: String,
    pub verify_result: Option<bool>,
    pub logo: Option<egui::TextureHandle>,
    pub req_payee: String,
    pub req_amount: String,

    // Coin-management forms (Coins tab)
    pub consolidate_addr: String,
    pub defrag_max: String,
    pub coins_notice: String,
    pub coin_export: Option<CoinExport>,
    pub import_seed: String,
    pub import_value: String,
    pub import_salt: String,
    pub import_label: String,
    pub abandon_addr: String,

    // Mining bonds (Bonds tab)
    pub bonds: Vec<BondView>,
    pub bond_key: String,
    /// The bond's value is `1 << bond_exp`: one coin, so a power of two.
    pub bond_exp: u32,
    /// Days of mining the new bond is locked for.
    pub bond_days: u64,
    /// A test bond: the smallest coin, unlocking a few blocks out.
    pub bond_test: bool,
    /// The new-bond form is open (it always is while there are no bonds).
    pub bond_form_open: bool,
    /// A co-bond's pool name, kept as the bond's label.
    pub bond_label: String,
    /// A pool's co-bond terms, for the address they were asked of.
    pub pool_terms: Option<(String, Result<midstate_walletd::co_bond::PoolTerms, String>)>,
    /// The pool address last asked about, and when the field last changed.
    pub pool_asked: String,
    pub pool_edit_at: f64,
    /// "Lock bond" was pressed once; the next press locks.
    pub bond_confirm: bool,
    pub bond_import: String,
    pub bond_import_label: String,
    pub bond_notice: String,
    pub bonds_last_poll: f64,
    /// Midwimble's bond rules and this wallet's mining key.
    pub bond_rules: Option<BondRulesView>,
    /// 0: lock on this wallet's own mining key (it mines from here);
    /// 1: on another key (a pool's, for a co-bond, or one of midwimble's).
    pub bond_key_mode: usize,
    /// Midstate's bonded proof of work, and this app's node's mining key.
    pub bonded_pow: Option<BondedPowView>,

    // Bonds for rent (Bonds tab)
    /// 0: this wallet's bonds; 1: bonds for rent.
    pub bonds_view: usize,
    pub rentals: Option<RentalsView>,
    /// Days of mining an offer gives, as typed.
    pub rent_days: String,
    /// The rent asked, as typed, in `rent_unit`.
    pub rent_price: String,
    pub rent_unit: usize,
    /// "Offer" was pressed once; the next press offers.
    pub rent_confirm: bool,
    /// The listing whose "Rent" was pressed once; the next press rents it.
    pub rent_pick: Option<String>,
    pub rental_notice: String,

    // Plans tab: inheritance plans and payment streams
    pub plans: Option<midstate_walletd::api::PlansView>,
    pub plans_last_poll: f64,
    /// 0: inheritance; 1: streams; 2: codes.
    pub plans_tab: usize,
    pub plans_notice: String,
    /// The action whose first press armed it; the next press does it.
    pub plans_confirm: Option<String>,
    pub payee_name: String,
    pub payee_code_out: String,
    pub plan_import_code: String,
    pub plan_import_label: String,
    pub plan_label: String,
    pub plan_amount: String,
    pub plan_unit: usize,
    pub plan_days: String,
    /// (payee code, share in percent) per heir.
    pub plan_heirs: Vec<(String, String)>,
    pub stream_label: String,
    pub stream_payee: String,
    pub stream_amount: String,
    pub stream_unit: usize,
    pub stream_every: String,
    pub stream_count: String,
    pub stream_delay: String,
    pub stream_cancellable: bool,
    pub stream_code_out: String,

    // MDW: midwimble, beside midstate in every tab
    /// Which coin the Send, Receive and History tabs show: 0 MDS, 1 MDW.
    pub send_asset: usize,
    pub recv_asset: usize,
    pub hist_asset: usize,
    /// Which node the Node tab details: 0 midstate, 1 midwimble.
    pub node_chain: usize,
    pub mwb_node: Option<MwbNodeInfo>,
    pub mwb_history: Vec<MwbHistoryView>,
    pub mwb_coins: Vec<MwbCoinView>,
    pub mwb_hist_filter: usize,
    pub mwb_hist_open: Option<usize>,
    pub mwb_rescan_h: String,
    pub mwb_history_last_poll: f64,
    pub mwb_node_last_poll: f64,

    // MDS <-> MDW (Trade tab, midwimble market)
    /// 0: MDS <-> ETH on Base; 1: MDS <-> USDC on Base; 2: MDS <-> MDW on
    /// midwimble.
    pub market: usize,
    // MDS <-> ETH (Trade tab)
    pub eth_market: Option<EthMarketView>,
    /// 0 buy, 1 sell, 2 my trades.
    pub eth_tab: usize,
    /// The sell order whose buy form is open.
    pub eth_buy: Option<String>,
    pub eth_buy_amount: String,
    /// The buy order whose sell confirmation is open.
    pub eth_fill: Option<String>,
    pub eth_sell_mds: String,
    pub eth_sell_price: String,
    pub eth_sell_min: String,
    pub eth_sell_hours: String,
    pub eth_notice: String,
    pub eth_last_poll: f64,
    pub evm_last_poll: f64,
    pub mwb_tab: usize,
    pub mwb_account: Option<MwbAccountView>,
    pub mwb_book: Vec<MwbBookEntryView>,
    pub mwb_orders: Vec<MwbOrderView>,
    pub mwb_swaps: Vec<MwbSwapView>,
    pub mwb_side: usize,
    pub mwb_mds: String,
    pub mwb_mds_unit: usize,
    pub mwb_mdw: String,
    pub mwb_life: String,
    pub mwb_send_to: String,
    pub mwb_send_amount: String,
    pub mwb_phrase: String,
    pub mwb_notice: String,
    /// The order whose Take was pressed once; the next press takes it.
    pub mwb_take_armed: Option<String>,
    pub mwb_last_poll: f64,
    pub mwb_account_last_poll: f64,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        theme::load_pref();
        theme::apply(&cc.egui_ctx);
        let logo = Some(theme::load_logo(&cc.egui_ctx));

        let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
        let (msg_tx, msg_rx) = std::sync::mpsc::channel::<Msg>();

        // Boot walletd + embedded node off-thread; UI shows progress meanwhile.
        {
            let tx = msg_tx.clone();
            let ctx = cc.egui_ctx.clone();
            rt.spawn(async move {
                // Started again after an update: the old copy may still be
                // letting go of the data folder and ports for a moment.
                let relaunched = std::env::var_os("MIDSTATE_RELAUNCHED").is_some();
                let mut tries = 0;
                let booted = loop {
                    match boot().await {
                        Err(e) if relaunched && tries < 20 => {
                            tries += 1;
                            tracing::info!("waiting for the previous copy to close: {e:#}");
                            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                        }
                        r => break r,
                    }
                };
                match booted {
                    Ok(handle) => {
                        // Forward every walletd event into the message pump.
                        let mut rx = handle.subscribe();
                        let ev_tx = tx.clone();
                        let ev_ctx = ctx.clone();
                        tokio::spawn(async move {
                            loop {
                                match rx.recv().await {
                                    Ok(ev) => {
                                        let _ = ev_tx.send(Msg::Event(ev));
                                        ev_ctx.request_repaint();
                                    }
                                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                        continue
                                    }
                                    Err(_) => break,
                                }
                            }
                        });
                        let _ = tx.send(Msg::Ready(handle));
                    }
                    Err(e) => {
                        let _ = tx.send(Msg::BootFailed(format!("{e:#}")));
                    }
                }
                ctx.request_repaint();
            });
        }

        let updater = crate::update::spawn(&rt, cc.egui_ctx.clone(), profile().base);
        Self {
            simple: crate::views::simple::load_view_pref(),
            simple_flow: Default::default(),
            simple_asset: 0,
            simple_amount: String::new(),
            simple_addr_asked: false,
            name_copied_at: None,
            name_input_copied: String::new(),
            updater,
            rt,
            msg_tx,
            msg_rx,
            reads: Reads::default(),
            handle: None,
            boot_error: None,
            status: None,
            sync: None,
            balance: None,
            coins: Vec::new(),
            pq_address: None,
            pq_balance: None,
            pq_notice: String::new(),
            pq_target: None,
            addresses: Vec::new(),
            history: Vec::new(),
            sends: Vec::new(),
            node: None,
            mining: None,
            mining_threads: 0,
            mining_backend: MinerBackend::Auto,
            mining_pool: String::new(),
            mining_pool_touched: false,
            tab: Tab::Dashboard,
            onboard: Onboard::Menu,
            busy: false,
            error: String::new(),
            toasts: Vec::new(),
            pw: String::new(),
            pw2: String::new(),
            phrase: String::new(),
            mnemonic: Vec::new(),
            quiz: Vec::new(),
            send_to: String::new(),
            send_amount: String::new(),
            send_private: false,
            addr_ok: None,
            addr_reason: None,
            addr_resolved: None,
            names: Vec::new(),
            name_input: String::new(),
            name_edit: None,
            name_years: 1,
            name_card: None,
            name_confirm: None,
            name_market: Vec::new(),
            name_deals: Vec::new(),
            market_query: String::new(),
            market_kind: 0,
            market_sort: 0,
            watch_max: String::new(),
            name_give: None,
            names_last_poll: 0.0,
            burns: None,
            burns_last_poll: 0.0,
            burn_form: Default::default(),
            doc: None,
            doc_path: String::new(),
            notary: None,
            payee_backing: None,
            name_offer: None,
            recv_label: String::new(),
            recv_mss: true,
            current_addr: None,
            qr: None,
            copied_at: None,
            rescan_h: String::new(),
            settings_msg: String::new(),
            t0: std::time::Instant::now(),
            sync_samples: std::collections::VecDeque::new(),
            primer_page: 0,
            chat: Vec::new(),
            chat_dict: Vec::new(),
            chat_busy: false,
            chat_last_poll: 0.0,
            conversations: Vec::new(),
            msgr: Default::default(),
            sealed_busy: false,
            name_targets: Vec::new(),
            channels: Vec::new(),
            chan_identity: None,
            chan_peer: String::new(),
            chan_amount: String::new(),
            chan_life: "4320".into(),
            chan_pay: std::collections::HashMap::new(),
            chan_last_poll: 0.0,
            invoices: Vec::new(),
            hub: None,
            hub_draft: None,
            inv_amount: String::new(),
            pay_invoice_text: String::new(),
            last_invoice: None,
            node_last_poll: 0.0,
            theme_applied: None,
            send_unit: 0,
            balance_unit: 3,
            ask_peer: String::new(),
            ask_pending: false,
            coins_tab: CoinsTab::Holdings,
            hist_filter: 0,
            hist_search: String::new(),
            hist_open: None,
            evm: None,
            book: None,
            dex_cfg: None,
            dex_cfg_saved: None,
            dex_syncing: false,
            dex_last_sync: -1.0,
            dex_last_poll: 0.0,
            my_orders: Vec::new(),
            swaps: Vec::new(),
            my_bids: Vec::new(),
            hubs: Vec::new(),
            bid_mds: String::new(),
            bid_wei: String::new(),
            bid_hours: "24".into(),
            bid_bond: "0".into(),
            own_phrase: false,
            chan_tab: ChanTab::List,
            verify_input: String::new(),
            verify_result: None,
            logo,
            req_payee: String::new(),
            req_amount: String::new(),
            consolidate_addr: String::new(),
            defrag_max: "40".into(),
            coins_notice: String::new(),
            coin_export: None,
            import_seed: String::new(),
            import_value: String::new(),
            import_salt: String::new(),
            import_label: String::new(),
            abandon_addr: String::new(),
            bonds: Vec::new(),
            bond_key: String::new(),
            bond_exp: midstate_walletd::bond::midwimble::min_bond(theme::now_secs()).trailing_zeros(),
            bond_days: 90,
            bond_test: false,
            bond_form_open: false,
            bond_label: String::new(),
            pool_terms: None,
            pool_asked: String::new(),
            pool_edit_at: 0.0,
            bond_confirm: false,
            bond_import: String::new(),
            bond_import_label: String::new(),
            bond_notice: String::new(),
            bonds_last_poll: 0.0,
            bond_rules: None,
            bond_key_mode: 0,
            bonded_pow: None,
            bonds_view: 0,
            rentals: None,
            rent_days: "30".into(),
            rent_price: String::new(),
            rent_unit: 3,
            rent_confirm: false,
            rent_pick: None,
            rental_notice: String::new(),
            plans: None,
            plans_last_poll: 0.0,
            plans_tab: 0,
            plans_notice: String::new(),
            plans_confirm: None,
            payee_name: String::new(),
            payee_code_out: String::new(),
            plan_import_code: String::new(),
            plan_import_label: String::new(),
            plan_label: String::new(),
            plan_amount: String::new(),
            plan_unit: 3,
            plan_days: "365".into(),
            plan_heirs: vec![(String::new(), String::new())],
            stream_label: String::new(),
            stream_payee: String::new(),
            stream_amount: String::new(),
            stream_unit: 3,
            stream_every: "30".into(),
            stream_count: "12".into(),
            stream_delay: "0".into(),
            stream_cancellable: true,
            stream_code_out: String::new(),
            send_asset: 0,
            recv_asset: 0,
            hist_asset: 0,
            node_chain: 0,
            mwb_node: None,
            mwb_history: Vec::new(),
            mwb_coins: Vec::new(),
            mwb_hist_filter: 0,
            mwb_hist_open: None,
            mwb_rescan_h: String::new(),
            mwb_history_last_poll: 0.0,
            mwb_node_last_poll: 0.0,
            market: 0,
            eth_market: None,
            eth_tab: 0,
            eth_buy: None,
            eth_buy_amount: String::new(),
            eth_fill: None,
            eth_sell_mds: String::new(),
            eth_sell_price: String::new(),
            eth_sell_min: String::new(),
            eth_sell_hours: "24".into(),
            eth_notice: String::new(),
            eth_last_poll: 0.0,
            evm_last_poll: 0.0,
            mwb_tab: 0,
            mwb_account: None,
            mwb_book: Vec::new(),
            mwb_orders: Vec::new(),
            mwb_swaps: Vec::new(),
            mwb_side: 0,
            mwb_mds: String::new(),
            mwb_mds_unit: 3,
            mwb_mdw: String::new(),
            mwb_life: "1440".into(),
            mwb_send_to: String::new(),
            mwb_send_amount: String::new(),
            mwb_phrase: String::new(),
            mwb_notice: String::new(),
            mwb_take_armed: None,
            mwb_last_poll: 0.0,
            mwb_account_last_poll: 0.0,
        }
    }

    /// Fire an action on the runtime (no-op until walletd is up).
    pub fn go(&self, ctx: &egui::Context, action: Action) {
        if let Some(h) = self.handle.clone() {
            dispatch(self.rt.handle(), h, self.msg_tx.clone(), ctx.clone(), action, &self.reads);
        }
    }

    pub fn reload_wallet(&self, ctx: &egui::Context) {
        for a in [
            Action::LoadBalance,
            Action::LoadCoins,
            Action::LoadAddresses,
            Action::LoadNames,
            Action::LoadMarket,
            Action::LoadHistory,
            Action::LoadSends,
            Action::LoadMwbAccount,
            Action::LoadMwbHistory,
            // The PQ half of the wallet: its address and what the set holds.
            // Loaded with everything else on unlock, restore and reload, which
            // is what the panel was missing — it only ever asked from a path
            // that a fresh unlock does not take.
            Action::LoadPqAddress,
            Action::LoadPqBalance,
        ] {
            self.go(ctx, a);
        }
    }

    /// 0..1 sync fraction against the estimated target (None once synced).
    pub fn sync_fraction(&self) -> Option<f32> {
        let s = self.sync.as_ref()?;
        if !s.is_syncing {
            return None;
        }
        let target = if s.sync_target > 0 { s.sync_target } else { s.est_target_height.max(s.height).max(1) };
        let is_headers = s.sync_phase == "headers";
        
        let frac = if is_headers {
            let h_frac = (s.sync_cursor as f32 / target as f32).clamp(0.0, 1.0);
            h_frac * 0.10 // Headers take the first 10% of the bar
        } else {
            let b_frac = (s.height as f32 / target as f32).clamp(0.0, 1.0);
            0.10 + (b_frac * 0.90) // Batches take the remaining 90%
        };
        Some(frac.clamp(0.0, 1.0))
    }

    /// Blocks applied per second over the recent sample window.
    pub fn sync_rate(&self) -> Option<f64> {
        let (t0, h0) = *self.sync_samples.front()?;
        let (t1, h1) = *self.sync_samples.back()?;
        if t1 - t0 < 8.0 || h1 <= h0 {
            return None;
        }
        Some((h1 - h0) as f64 / (t1 - t0))
    }

    pub fn sync_eta_secs(&self) -> Option<u64> {
        let s = self.sync.as_ref()?;
        let rate = self.sync_rate()?;
        if rate < 0.05 {
            return None;
        }
        let remaining = s.est_target_height.saturating_sub(s.height);
        Some((remaining as f64 / rate) as u64)
    }

    fn toast(&mut self, ctx: &egui::Context, text: String) {
        let t = ctx.input(|i| i.time);
        self.toasts.push((t, text));
    }

    fn on_msg(&mut self, ctx: &egui::Context, msg: Msg) {
        match msg {
            Msg::Ready(h) => {
                self.handle = Some(h);
                self.go(ctx, Action::LoadStatus);
                self.go(ctx, Action::LoadNodeInfo);
            }
            Msg::BootFailed(e) => self.boot_error = Some(e),
            Msg::Event(ev) => match ev {
                WalletEvent::NodeTick { status } => {
                    let t = self.t0.elapsed().as_secs_f64();
                    self.sync_samples.push_back((t, status.height));
                    while self.sync_samples.len() > 45 {
                        self.sync_samples.pop_front();
                    }
                    self.sync = Some(status);
                }
                WalletEvent::WalletChanged => self.reload_wallet(ctx),
                WalletEvent::SendUpdate { progress } => {
                    match self.sends.iter_mut().find(|s| s.id == progress.id) {
                        Some(s) => *s = progress,
                        None => self.sends.insert(0, progress),
                    }
                    self.sends.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
                }
                WalletEvent::Incoming { total_value, count, .. } => {
                    let text = if self.simple {
                        format!("Received {}", crate::views::simple::gmds(total_value))
                    } else {
                        format!(
                            "Received {} units ({} coin{})",
                            theme::units(total_value),
                            count,
                            if count == 1 { "" } else { "s" }
                        )
                    };
                    self.toast(ctx, text);
                }
                WalletEvent::Warning { text } => self.toast(ctx, text),
                WalletEvent::PeerAddress { peer, address } => {
                    // Drop it straight into the Send form — getting a fresh
                    // address is only useful if it lands where it is needed.
                    self.send_to = address.clone();
                    // The signature proves *who* sent it, not that the key is
                    // still unused. A peer restored from an old backup can hand
                    // over a burned address in good faith, and sending there is
                    // unrecoverable — so it goes through the same check as one
                    // typed by hand.
                    self.addr_ok = None;
                    self.addr_reason = None;
                    self.go(ctx, Action::ValidateAddress { addr: address });
                     self.ask_pending = false;
                    self.ask_pending = false;
                    self.ask_peer.clear();
                    self.toast(
                        ctx,
                        format!(
                            "{} sent a fresh address — filled in for you.",
                            crate::theme::short_hex(&peer, 8)
                        ),
                    );
                }
                WalletEvent::ChannelNotice { text } => {
                    self.toast(ctx, text);
                    if self.handle.is_some() {
                        self.go(ctx, Action::LoadChannels);
                    }
                }
            },
            Msg::Status(s) => {
                let was_unlocked = self.status.as_ref().map(|s| s.unlocked).unwrap_or(false);
                if s.unlocked && !was_unlocked {
                    self.reload_wallet(ctx);
                }
                self.onboard = if !s.exists {
                    if matches!(self.onboard, Onboard::Unlock) { Onboard::Menu } else { self.onboard }
                } else if !s.unlocked && self.mnemonic.is_empty() {
                    Onboard::Unlock
                } else {
                    self.onboard
                };
                self.status = Some(s);
            }
            Msg::Balance(b) => self.balance = Some(b),
            Msg::PqAddress(a) => self.pq_address = Some(a),
            Msg::PqTarget(t) => {
                self.busy = false;
                self.pq_target = Some(t);
            }
            Msg::PqBalance(b) => self.pq_balance = Some(b),
            Msg::PqSent => {
                self.pq_notice = "PQ transfer accepted.".into();
                self.go(ctx, Action::LoadPqBalance);
            }
            Msg::PqMigrated(r) => {
                // One bundle is the ordinary case; more than one means the
                // sweep was over a block's burn cap and went out in pieces,
                // each waiting for its own block.
                self.pq_notice = match r.bundles() {
                    0 => "Migration accepted.".to_string(),
                    1 => "Migration accepted: the pair is queued for the next block.".to_string(),
                    n => {
                        let mints: Vec<String> =
                            r.mints.iter().map(|m| hex::encode(&m[..4])).collect();
                        format!(
                            "Migration accepted in {n} bundles ({}), one per block: {}.",
                            crate::views::mdw::mdw(r.total),
                            mints.join(", ")
                        )
                    }
                };
                // Coins the sweep left behind: say what, how much, and which of
                // the two reasons — waiting for the raise, or over the cap the
                // raise brings and so stranded at every height.
                if r.waiting_coins > 0 {
                    self.pq_notice.push_str(&format!(
                        " {} coin(s) holding {} are waiting for block {}: one block burns at most \
                         {} now, and a legacy output is burned whole with no change, so a coin over \
                         the cap cannot be split. The cap rises to {} at block {} and the migration \
                         moves them then.",
                        r.waiting_coins,
                        crate::views::mdw::mdw(r.waiting),
                        midstate_walletd::H_BURN_CAP_RAISE,
                        crate::views::mdw::mdw(r.cap),
                        crate::views::mdw::mdw(midstate_walletd::MAX_TURNSTILE_BURN_PER_BLOCK_V2),
                        midstate_walletd::H_BURN_CAP_RAISE
                    ));
                }
                if r.skipped_coins > 0 {
                    self.pq_notice.push_str(&format!(
                        " {} coin(s) holding {} cannot be migrated at any height: they are over the \
                         {} the cap reaches at block {}, and past block {} legacy change is refused, \
                         so a single coin over the raised cap cannot be split. They stay in the \
                         legacy pool until it seals.",
                        r.skipped_coins,
                        crate::views::mdw::mdw(r.skipped),
                        crate::views::mdw::mdw(midstate_walletd::MAX_TURNSTILE_BURN_PER_BLOCK_V2),
                        midstate_walletd::H_BURN_CAP_RAISE,
                        midstate_walletd::mwb_trade::MW_PQ_FROM
                    ));
                }
                self.go(ctx, Action::LoadPqBalance);
                self.go(ctx, Action::LoadMwbAccount);
            }
            Msg::PqConsolidated(r) => {
                self.busy = false;
                // A round is four merges at most, and each is `2-in / 1-out`, so
                // a balance spread over N coins halves per round. Say what went
                // out and how many coins are left to merge, not just "accepted":
                // the point of the button is the shape of the balance after it.
                self.pq_notice = if r.txs.is_empty() {
                    "Nothing to consolidate.".to_string()
                } else {
                    format!(
                        "Consolidating {} in {} merge(s): the coins are merged two at a time and \
                         the merged coins arrive in the next block. {} coin(s) still to merge.",
                        crate::views::mdw::mdw(r.merged),
                        r.txs.len(),
                        r.remaining
                    )
                };
                self.go(ctx, Action::LoadPqBalance);
            }
            Msg::Coins(mut c) => {
                c.sort_by(|a, b| b.value.cmp(&a.value));
                self.coins = c;
            }
            Msg::Addresses(a) => self.addresses = a,
            Msg::History(h) => self.history = h,
            Msg::Sends(s) => self.sends = s,
            Msg::Node(n) => self.node = Some(n),
            Msg::Mining(m) => {
                // Adopt the daemon's settings on first load so the controls
                // reflect a session that was already running when we attached.
                if self.mining.is_none() {
                    self.mining_threads = m.threads;
                    self.mining_backend = m.backend;
                }
                if !self.mining_pool_touched && self.mining_pool.is_empty() {
                    self.mining_pool = if m.pool_url.is_empty() {
                        m.default_pool_url.clone()
                    } else {
                        m.pool_url.clone()
                    };
                }
                self.mining = Some(m);
            }
            Msg::PhraseVerified(ok) => {
                self.busy = false;
                self.verify_result = Some(ok);
                if ok {
                    // Never keep the words around after the check.
                    self.verify_input.clear();
                }
            }
            Msg::WalletCreated => {
                self.busy = false;
                self.mnemonic.clear();
                self.quiz.clear();
                self.pw.clear();
                self.pw2.clear();
                self.phrase.clear();
                self.own_phrase = false;
                self.error.clear();
                self.go(ctx, Action::LoadStatus);
                self.reload_wallet(ctx);
            }
            Msg::Mnemonic(p) => {
                self.busy = false;
                self.error.clear();
                self.mnemonic = p.split_whitespace().map(String::from).collect();
                self.own_phrase = false;
                self.phrase.clear();
                let mut idx = std::collections::BTreeSet::new();
                while idx.len() < 3.min(self.mnemonic.len()) {
                    idx.insert(rand::random::<usize>() % self.mnemonic.len());
                }
                self.quiz = idx.into_iter().map(|i| (i, String::new())).collect();
                self.onboard = Onboard::Sheet;
                self.go(ctx, Action::LoadStatus);
            }
            Msg::Restored | Msg::Unlocked => {
                self.busy = false;
                self.error.clear();
                self.pw.clear();
                self.pw2.clear();
                self.phrase.clear();
                self.go(ctx, Action::LoadStatus);
                self.reload_wallet(ctx);
            }
            Msg::Locked => {
                self.balance = None;
                self.coins.clear();
                self.addresses.clear();
                self.history.clear();
                self.sends.clear();
                self.current_addr = None;
                self.qr = None;
                self.chat.clear();
                self.coin_export = None;
                self.verify_input.clear();
                self.verify_result = None;
                self.channels.clear();
                self.chan_identity = None;
                self.chan_pay.clear();
                self.invoices.clear();
                self.last_invoice = None;
                self.hub = None;
                self.hub_draft = None;
                self.evm = None;
                self.book = None;
                self.bonds.clear();
                self.bond_confirm = false;
                self.rentals = None;
                self.rent_confirm = false;
                self.rent_pick = None;
                self.plans = None;
                self.plans_confirm = None;
                self.plans_notice.clear();
                self.payee_code_out.clear();
                self.stream_code_out.clear();
                self.mwb_history.clear();
                self.mwb_coins.clear();
                self.mwb_send_to.clear();
                self.mwb_send_amount.clear();
                self.mwb_notice.clear();
                self.tab = Tab::Dashboard;
                self.simple_flow = Default::default();
                self.simple_amount.clear();
                self.onboard = Onboard::Unlock;
                self.go(ctx, Action::LoadStatus);
            }
            Msg::AddressCreated(a) => {
                self.busy = false;
                self.recv_label.clear();
                self.current_addr = Some(a);
                self.go(ctx, Action::LoadAddresses);
            }
            Msg::SendStarted => {
                self.busy = false;
                self.send_to.clear();
                self.send_amount.clear();
                self.simple_amount.clear();
                self.addr_ok = None;
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::RetryOk => self.go(ctx, Action::LoadSends),
            Msg::AddressValid { addr, ok, reason, resolved } => {
                if addr == self.send_to.trim() {
                    self.addr_ok = Some(ok);
                    self.addr_reason = reason;
                    if ok && resolved.is_some() {
                        self.go(ctx, Action::LoadPayeeBacking { name: addr.clone() });
                    }
                    self.addr_resolved = resolved;
                }
            }
            Msg::PayeeBacking { name, backing } => self.payee_backing = Some((name, backing)),
            Msg::Names(n) => self.names = n,
            Msg::Burns(b) => self.burns = Some(b),
            Msg::Burned(_) => {
                self.busy = false;
                self.burn_form.confirm = false;
                self.toast(ctx, "Burn on its way: the Send tab follows it.".into());
                self.go(ctx, Action::LoadBurns);
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::DocumentHashed { path, size, blake3, sha256 } => {
                self.notary = None;
                self.go(ctx, Action::LookupNotary { hash: blake3.clone() });
                self.doc = Some(crate::views::burns::Doc { path, size, blake3, sha256 });
            }
            Msg::Notary(n) => {
                // A lookup for the document's other hash adds to what is known.
                match self.notary.as_mut() {
                    Some(old) if self.doc.as_ref().is_some_and(|d| d.sha256 == n.hash || d.blake3 == n.hash) && old.hash != n.hash => {
                        old.marks.extend(n.marks);
                        old.marks.sort_by_key(|m| m.height);
                    }
                    _ => {
                        let sha = self.doc.as_ref().filter(|d| d.blake3 == n.hash).map(|d| d.sha256.clone());
                        self.notary = Some(n);
                        if let Some(sha) = sha {
                            self.go(ctx, Action::LookupNotary { hash: sha });
                        }
                    }
                }
            }
            Msg::InboxBarSet => self.go(ctx, Action::LoadConversations),
            Msg::NameFound(c) => self.name_card = Some(c),
            Msg::Market(m) => self.name_market = m,
            Msg::NameDeals(d) => self.name_deals = d,
            Msg::NameChanged => {
                self.busy = false;
                self.name_input.clear();
                self.name_edit = None;
                self.name_offer = None;
                self.name_confirm = None;
                self.name_give = None;
                self.go(ctx, Action::LoadMarket);
                if let Some(c) = &self.name_card {
                    self.go(ctx, Action::FindName { name: c.name.trim_end_matches(".mds").to_string(), years: self.name_years });
                }
                self.go(ctx, Action::LoadNames);
            }
            Msg::RescanOk => {
                self.settings_msg = "Rescanning — balance updates as the scan runs.".into();
            }
            Msg::ConsolidateStarted(c) => {
                self.busy = false;
                self.consolidate_addr.clear();
                self.coins_notice = format!(
                    "Consolidation started ({}). Watch it on the Send tab.",
                    crate::theme::short_hex(&c, 8)
                );
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::DefragDone(m) => {
                self.busy = false;
                self.coins_notice = m;
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::SendAbandoned => {
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::AddressAbandoned(n) => {
                self.busy = false;
                self.abandon_addr.clear();
                self.coins_notice = format!("Abandoned {n} coin record(s) from this wallet file.");
                self.reload_wallet(ctx);
            }
            Msg::CoinImported(id) => {
                self.busy = false;
                self.import_seed.clear();
                self.import_value.clear();
                self.import_salt.clear();
                self.import_label.clear();
                self.coins_notice =
                    format!("Imported coin {}.", crate::theme::short_hex(&id, 8));
                self.reload_wallet(ctx);
            }
            Msg::CoinExported(e) => {
                self.busy = false;
                self.coin_export = Some(e);
            }
            Msg::ChatSent => {
                self.chat_busy = false;
                self.msgr.public_sent();
                self.go(ctx, Action::LoadChat);
            }
            Msg::Chat(v) => self.chat = v,
            Msg::ChatDict(d) => self.chat_dict = d,
            Msg::Conversations(v) => self.conversations = v,
            Msg::SealedChanged => self.go(ctx, Action::LoadConversations),
            Msg::SealedSettings => {
                self.go(ctx, Action::LoadStatus);
                self.go(ctx, Action::LoadConversations);
            }
            Msg::PostageSet(names) => {
                if !names.is_empty() {
                    self.toast(ctx, format!("Saving the new price to {}: it applies once that confirms.", names.join(", ")));
                }
                self.go(ctx, Action::LoadStatus);
                self.go(ctx, Action::LoadNames);
            }
            Msg::Recipient { name, card } => self.msgr.recipient(name, card),
            Msg::SealedSent => {
                self.sealed_busy = false;
                self.msgr.sent();
                self.go(ctx, Action::LoadConversations);
            }
            Msg::NameTargets(v) => self.name_targets = v,
            Msg::Channels(v) => self.channels = v,
            Msg::ChanIdentity(i) => self.chan_identity = Some(i),
            Msg::ChannelOpened(id) => {
                self.busy = false;
                self.chan_peer.clear();
                self.chan_amount.clear();
                self.toast(
                    ctx,
                    format!(
                        "Channel {} funding on-chain — it becomes payable once the peer acknowledges.",
                        crate::theme::short_hex(&id, 8)
                    ),
                );
                self.go(ctx, Action::LoadChannels);
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::InvoiceCreated(i) => {
                self.busy = false;
                self.inv_amount.clear();
                self.last_invoice = Some(i);
                self.go(ctx, Action::LoadInvoices);
            }
            Msg::Invoices(v) => self.invoices = v,
            Msg::Hub(h) => {
                // The daemon clamps some fields on save (jit_capacity and
                // max_auto_capacity are floored at MIN_CAPACITY), so what comes
                // back is not always what was sent. Dropping the draft here is
                // what makes the UI show the value that is actually in force.
                self.hub = Some(h);
                self.hub_draft = None;
            }
            Msg::HubSaved => {
                self.busy = false;
                self.go(ctx, Action::LoadHub);
            }
            Msg::EthMarket(v) => self.eth_market = Some(v),
            Msg::EthDone(m) => {
                self.busy = false;
                self.eth_notice = m;
                self.eth_sell_mds.clear();
                self.go(ctx, Action::LoadEthMarket);
            }
            Msg::MyOrders(v) => self.my_orders = v,
            Msg::Swaps(v) => self.swaps = v,
            Msg::MyBids(v) => self.my_bids = v,
            Msg::Hubs(v) => self.hubs = v,
            Msg::BidPlaced(tx) => {
                self.busy = false;
                self.bid_mds.clear();
                self.bid_wei.clear();
                self.eth_notice = format!(
                    "Buy order escrowed ({}). It becomes fillable once the transaction is \
                     mined and the contract assigns it an id.",
                    crate::theme::short_hex(&tx, 8)
                );
                self.go(ctx, Action::LoadMyBids);
            }
            Msg::BidCancelled(m) => {
                self.busy = false;
                self.eth_notice = m;
                self.go(ctx, Action::LoadMyBids);
            }
            Msg::OrderReclaimed(m) => {
                self.busy = false;
                self.eth_notice = m;
                self.go(ctx, Action::LoadMyOrders);
                self.go(ctx, Action::LoadSends);
            }
            Msg::HistoryRepaired(m) => {
                self.busy = false;
                self.settings_msg = m;
                self.go(ctx, Action::LoadHistory);
            }
            Msg::EvmAccount(v) => self.evm = Some(v),
            Msg::OrderBook(v) => {
                // Still catching up: read on at once rather than in a minute.
                if v.behind > 0 && !self.dex_syncing {
                    self.dex_last_sync = -1.0;
                }
                self.book = Some(v);
            }
            Msg::OrderBookSynced => {
                self.dex_syncing = false;
                self.go(ctx, Action::LoadOrderBook);
                self.go(ctx, Action::LoadEvmAccount);
            }
            Msg::DexConfig(v) => {
                self.dex_cfg_saved = Some(v.clone());
                self.dex_cfg = Some(v);
            }
            Msg::Bonds(b) => self.bonds = b,
            Msg::Rentals(r) => self.rentals = Some(r),
            Msg::Plans(p) => self.plans = Some(p),
            Msg::PlansDone(text) => {
                self.busy = false;
                self.plans_notice = text;
                self.plans_confirm = None;
                if self.plans_notice.starts_with("Plan made") {
                    self.plan_amount.clear();
                    self.plan_heirs = vec![(String::new(), String::new())];
                }
                if self.plans_notice.starts_with("Following") {
                    self.plan_import_code.clear();
                    self.plan_import_label.clear();
                }
                self.go(ctx, Action::LoadPlans);
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::PayeeCode(code) => {
                self.busy = false;
                self.payee_code_out = code;
                self.plans_notice = "A new payee code: copy it and give it to the person naming or paying you.".into();
            }
            Msg::StreamCode(code) => {
                self.busy = false;
                self.plans_confirm = None;
                self.stream_code_out = code;
                self.stream_amount.clear();
                self.plans_notice = "Stream started: the funding send is on the Send tab.".into();
                self.go(ctx, Action::LoadPlans);
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::RentalDone(text) => {
                self.busy = false;
                self.rental_notice = text;
                self.rent_confirm = false;
                self.rent_pick = None;
                if self.rental_notice.starts_with("Offered") {
                    self.rent_price.clear();
                }
                self.go(ctx, Action::LoadRentals);
                self.go(ctx, Action::LoadBonds);
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::BondDone(text) => {
                self.busy = false;
                self.bond_notice = text;
                self.bond_confirm = false;
                if self.bond_notice.starts_with("Locking") {
                    self.bond_key.clear();
                    self.bond_label.clear();
                    self.bond_test = false;
                    self.bond_form_open = false;
                }
                if self.bond_notice.starts_with("Imported") {
                    self.bond_import.clear();
                    self.bond_import_label.clear();
                }
                self.go(ctx, Action::LoadBonds);
                self.go(ctx, Action::LoadSends);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::DexConfigSaved => {
                self.busy = false;
                self.book = None;
                self.dex_last_sync = -1.0;
                self.go(ctx, Action::LoadDexConfig);
                self.go(ctx, Action::LoadEvmAccount);
            }
            Msg::AddressRequested => {
                self.busy = false;
                self.ask_pending = true;
            }
            Msg::IdentityRotated(pk) => {
                self.busy = false;
                self.chan_identity = None;
                self.toast(
                    ctx,
                    format!("New channel identity {}.", crate::theme::short_hex(&pk, 8)),
                );
                self.go(ctx, Action::ChannelIdentity);
            }
            Msg::ChannelDone => {
                self.pay_invoice_text.clear();
                self.busy = false;
                self.go(ctx, Action::LoadChannels);
                self.go(ctx, Action::LoadBalance);
            }
            Msg::MwbAccount(a) => self.mwb_account = Some(a),
            Msg::MwbEnabled => {
                self.busy = false;
                self.mwb_notice = "MDW account added. It is scanning midwimble for coins this phrase \
                                   already holds; the balance fills in as it goes."
                    .into();
                self.go(ctx, Action::LoadMwbAccount);
                self.go(ctx, Action::LoadMwbHistory);
            }
            Msg::MwbSent(kernel) => {
                self.busy = false;
                self.mwb_send_to.clear();
                self.mwb_send_amount.clear();
                self.mwb_notice = format!(
                    "Sent (kernel {}). It is final once a block takes it, about a minute; until then \
                     the coins it spends stay set aside for it.",
                    crate::theme::short_hex(&kernel, 8)
                );
                self.go(ctx, Action::LoadMwbAccount);
                self.go(ctx, Action::LoadMwbHistory);
            }
            Msg::MwbBook(v) => self.mwb_book = v,
            Msg::MwbOrderPlaced(id) => {
                self.busy = false;
                self.mwb_mds.clear();
                self.mwb_mdw.clear();
                self.mwb_notice = format!(
                    "Order {} published on the chat bus. It stands while this wallet is online; \
                     when someone takes it, the swap runs by itself.",
                    crate::theme::short_hex(&id, 6)
                );
                self.go(ctx, Action::LoadMwbOrders);
                self.go(ctx, Action::LoadMwbBook);
            }
            Msg::MwbOrderCancelled => {
                self.busy = false;
                self.go(ctx, Action::LoadMwbOrders);
                self.go(ctx, Action::LoadMwbBook);
            }
            Msg::MwbOrders(v) => self.mwb_orders = v,
            Msg::MwbTaken(id) => {
                self.busy = false;
                self.mwb_tab = 2;
                self.mwb_notice = format!(
                    "Taking the order: swap {} is negotiating with the maker's wallet. Nothing of \
                     yours moves until their coins are locked on chain.",
                    crate::theme::short_hex(&id, 6)
                );
                self.go(ctx, Action::LoadMwbSwaps);
            }
            Msg::MwbSwaps(v) => self.mwb_swaps = v,
            Msg::MwbNode(n) => self.mwb_node = n,
            Msg::MwbHistory(v) => self.mwb_history = v,
            Msg::MwbCoins(v) => self.mwb_coins = v,
            Msg::BondedPow(v) => self.bonded_pow = Some(v),
            Msg::BondRules(r) => {
                // Start the amount at what a new bond needs, once.
                if self.bond_rules.is_none() && r.registration_min.is_power_of_two() {
                    self.bond_exp = self.bond_exp.max(r.registration_min.trailing_zeros());
                }
                self.bond_rules = Some(r);
            }
            Msg::PoolTerms(url, r) => {
                self.pool_terms = Some((url, r));
            }
            Msg::CoBondFile(id, text) => {
                self.busy = false;
                ctx.copy_text(text.clone());
                self.bond_notice = match views::bonds::save_co_bond_file(&id, &text) {
                    Ok(path) => format!("Saved {} and copied it. Send it to your pool.", path.display()),
                    Err(_) => "Co-bond file copied. Paste it into a .json file and send it to your pool.".into(),
                };
            }
            Msg::MwbRescanOk => {
                self.busy = false;
                self.mwb_rescan_h.clear();
                self.settings_msg = "Rescanning midwimble: the MDW balance updates as the scan runs.".into();
                self.go(ctx, Action::LoadMwbAccount);
            }
            Msg::Err { what, err } => {
                // Background loads fail benignly while locked; don't banner those.
                let background = matches!(
                    what,
                    "status" | "balance" | "coins" | "addresses" | "history" | "sends" | "node info" | "chat" | "channels" | "channel identity" | "invoices" | "hub" | "order book" | "base account" | "dex settings" | "swap quote" | "my orders" | "swaps" | "my bids" | "hubs" | "bonds" | "mdw account" | "mdw book" | "mdw orders" | "mdw swaps" | "mdw node" | "mdw history" | "mdw coins" | "bond rules" | "rentals" | "plans" | "names" | "market" | "name deals" | "messages" | "name targets" | "burns" | "notary" | "payee backing"
                );
                if what == "sealed message" {
                    self.sealed_busy = false;
                    self.msgr.send_failed();
                }
                if background {
                    tracing::debug!("{what}: {err}");
                } else {
                    self.busy = false;
                    self.error = format!("{what}: {err}");
                }
            }
        }
    }

    fn ribbon(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 18.0;
            match &self.sync {
                None => {
                    ui.label(RichText::new("starting node…").font(FontId::monospace(11.5)).color(theme::muted()));
                }
                Some(s) => {
                    theme::dot(ui, s.peer_count > 0);
                    kv(ui, "peers", &s.peer_count.to_string(), theme::ink());
                    let height_v = if s.is_syncing && s.est_target_height > s.height {
                        format!("{} / ~{}", theme::units(s.height), theme::units(s.est_target_height))
                    } else {
                        theme::units(s.height)
                    };
                    kv(ui, "height", &height_v, theme::ink());
                    if s.is_syncing {
                        ui.label(RichText::new("syncing…").font(FontId::monospace(11.5)).color(theme::muted()));
                    }
                    kv(ui, "mempool", &s.mempool.to_string(), theme::ink());
                    kv(ui, "coins", &theme::units(s.num_coins as u64), theme::ink());
                }
            }
            // The embedded midwimble node, beside midstate's.
            if let Some(n) = self.mwb_account.as_ref().and_then(|a| a.node.as_ref()) {
                ui.label(RichText::new("·").font(FontId::monospace(11.5)).color(theme::faint()));
                theme::dot(ui, n.peers > 0);
                ui.label(RichText::new("midwimble").font(FontId::monospace(11.5)).color(theme::muted()));
                kv(ui, "peers", &n.peers.to_string(), theme::ink());
                kv(ui, "height", &theme::units(n.height), theme::ink());
                if n.syncing {
                    ui.label(RichText::new("syncing…").font(FontId::monospace(11.5)).color(theme::muted()));
                }
            }
        });

        fn kv(ui: &mut egui::Ui, k: &str, v: &str, vc: Color32) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                ui.label(RichText::new(k).font(FontId::monospace(11.5)).color(theme::faint()));
                ui.label(RichText::new(v).font(FontId::monospace(11.5)).color(vc));
            });
        }
    }

    fn draw_toasts(&mut self, ctx: &egui::Context) {
        let now = ctx.input(|i| i.time);
        self.toasts.retain(|(t, _)| now - t < 7.0);
        if self.toasts.is_empty() {
            return;
        }
        egui::Area::new(egui::Id::new("toasts"))
            .anchor(Align2::RIGHT_BOTTOM, egui::vec2(-16.0, -16.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                for (_, text) in &self.toasts {
                    egui::Frame::default()
                        .fill(theme::panel2())
                        .stroke(egui::Stroke::new(1.0, theme::border2()))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::symmetric(12, 8))
                        .show(ui, |ui| ui.label(text.as_str()));
                }
            });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let _frame_mark = watchdog::Frame::begin(ctx.input(|i| i.viewport().minimized.unwrap_or(false)));
        watchdog::doing("handling walletd's messages", "");
        // Messages come in bursts: walletd answers at once everything that
        // queued while it was busy. Handle what fits in a few milliseconds
        // and leave the rest to the next frame, so no burst holds the window
        // still.
        let budget = std::time::Instant::now() + MESSAGE_BUDGET;
        while let Ok(msg) = self.msg_rx.try_recv() {
            self.on_msg(ctx, msg);
            if std::time::Instant::now() >= budget {
                ctx.request_repaint();
                break;
            }
        }
        watchdog::doing("polling", "");
        // Theme: track the OS unless overridden, and re-tone when it flips.
        let os_dark = ctx.system_theme().map(|t| t == egui::Theme::Dark).unwrap_or(true);
        theme::set_os_dark(os_dark);
        if self.theme_applied != Some(theme::is_dark()) {
            theme::apply(ctx);
            self.theme_applied = Some(theme::is_dark());
        }

        // Keep relative times and the ribbon fresh even between events.
        ctx.request_repaint_after(std::time::Duration::from_secs(1));

        // The peer list lives in node info, which is otherwise only loaded
        // once — poll it while the Node tab is open so the list matches the
        // live count in the ribbon.
        if self.tab == Tab::Node && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.node_last_poll > 3.0 {
                self.node_last_poll = t;
                self.go(ctx, Action::LoadNodeInfo);
                self.go(ctx, Action::LoadMining);
            }
        }

        // The MDW account and midwimble's node show in the ribbon and on the
        // Dashboard, so keep them fresh whatever tab is open (the node's line
        // shows while the wallet is locked too).
        if self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.mwb_account_last_poll > 4.0 {
                self.mwb_account_last_poll = t;
                self.go(ctx, Action::LoadMwbAccount);
                // The PQ half changes as the scanner catches up, so poll it on
                // the same clock rather than only on unlock and after an action.
                self.go(ctx, Action::LoadPqBalance);
            }
        }
        // MDW history feeds the Dashboard, Send, Receive and History tabs;
        // the coin list only its own sub-tab.
        let unlocked = self.status.as_ref().is_some_and(|s| s.unlocked);
        if self.handle.is_some() && unlocked {
            let t = self.t0.elapsed().as_secs_f64();
            let wants_history = matches!(self.tab, Tab::Dashboard | Tab::Send | Tab::Receive | Tab::History);
            let wants_coins = self.tab == Tab::Coins && self.coins_tab == CoinsTab::Mdw;
            if (wants_history || wants_coins) && t - self.mwb_history_last_poll > 4.0 {
                self.mwb_history_last_poll = t;
                self.go(ctx, if wants_coins { Action::LoadMwbCoins } else { Action::LoadMwbHistory });
            }
        }
        // Midwimble's node in full: the Node tab, and its paths in Settings.
        if self.handle.is_some()
            && (self.tab == Tab::Node || (self.tab == Tab::Settings && self.mwb_node.is_none()))
        {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.mwb_node_last_poll > 3.0 {
                self.mwb_node_last_poll = t;
                self.go(ctx, Action::LoadMwbNode);
            }
        }

        // Poll chat while the tab is open (history lives in the node).
        if self.tab == Tab::Chat && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.chat_last_poll > 2.0 {
                self.chat_last_poll = t;
                self.go(ctx, Action::LoadChat);
                self.go(ctx, Action::LoadConversations);
                // What strangers pay, as it lands.
                self.go(ctx, Action::LoadStatus);
                if self.chat_dict.is_empty() {
                    self.go(ctx, Action::LoadChatDict);
                }
            }
        }
        // Unread messages show on the rail whatever tab is open.
        if self.tab != Tab::Chat && self.handle.is_some() && unlocked {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.chat_last_poll > 6.0 {
                self.chat_last_poll = t;
                self.go(ctx, Action::LoadConversations);
            }
        }
        if self.tab == Tab::Trade && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            // Scan both chains once when the tab is first opened. Polling alone
            // only re-reads what is already cached, so without this the book
            // stays empty until someone presses Refresh.
            // Rescan on open and then keep up: incremental scans are cheap
            // (about 30 new Base blocks a minute, and midstate is local), and
            // without this your own newly published order never shows up.
            // Base is read only while its market is on screen; with it hidden
            // the wallet makes no calls to Base at all.
            // Both Base markets read the same book and the same trades.
            let eth = self.market <= 1;
            if eth && t - self.eth_last_poll > 3.0 {
                self.eth_last_poll = t;
                self.go(ctx, Action::LoadEthMarket);
            }
            if eth && !self.dex_syncing && (self.dex_last_sync < 0.0 || t - self.dex_last_sync > 60.0) {
                self.dex_last_sync = t;
                self.dex_syncing = true;
                self.go(ctx, Action::SyncOrderBook);
            }
            if self.market == 2 && t - self.mwb_last_poll > 3.0 {
                self.mwb_last_poll = t;
                for a in [Action::LoadMwbAccount, Action::LoadMwbBook, Action::LoadMwbOrders, Action::LoadMwbSwaps] {
                    self.go(ctx, a);
                }
            }
            if eth && t - self.dex_last_poll > 5.0 {
                self.dex_last_poll = t;
                self.go(ctx, Action::LoadOrderBook);
                self.go(ctx, Action::LoadMyOrders);
                self.go(ctx, Action::LoadSwaps);
                self.go(ctx, Action::LoadMyBids);
                // Balances move with every trade: read again now and then.
                if self.evm.is_none() || t - self.evm_last_poll > 30.0 {
                    self.evm_last_poll = t;
                    self.go(ctx, Action::LoadEvmAccount);
                }
                if self.dex_cfg.is_none() {
                    self.go(ctx, Action::LoadDexConfig);
                }
            }
        }
        if self.tab == Tab::Bonds && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.bonds_last_poll > 3.0 {
                self.bonds_last_poll = t;
                self.go(ctx, Action::LoadBonds);
                self.go(ctx, Action::LoadBondRules);
                self.go(ctx, Action::LoadBondedPow);
                self.go(ctx, Action::LoadRentals);
                if self.balance.is_none() {
                    self.go(ctx, Action::LoadBalance);
                }
            }
        }
        if self.tab == Tab::Names && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.names_last_poll > 5.0 {
                self.names_last_poll = t;
                self.go(ctx, Action::LoadNames);
                self.go(ctx, Action::LoadMarket);
                self.go(ctx, Action::LoadNameDeals);
            }
        }
        if self.tab == Tab::Burns && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.burns_last_poll > 10.0 {
                self.burns_last_poll = t;
                self.go(ctx, Action::LoadBurns);
                if self.names.is_empty() {
                    self.go(ctx, Action::LoadNames);
                }
            }
            // A file dropped on the window is the document to notarize.
            let dropped: Vec<String> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.as_ref().map(|p| p.display().to_string())).collect());
            if let Some(path) = dropped.into_iter().next() {
                self.doc_path = path.clone();
                self.go(ctx, Action::HashDocument { path });
            }
        }
        if self.tab == Tab::Plans && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.plans_last_poll > 5.0 {
                self.plans_last_poll = t;
                self.go(ctx, Action::LoadPlans);
            }
        }
        if self.tab == Tab::Channels && self.handle.is_some() {
            let t = self.t0.elapsed().as_secs_f64();
            if t - self.chan_last_poll > 2.0 {
                self.chan_last_poll = t;
                self.go(ctx, Action::LoadChannels);
                if self.chan_identity.is_none() {
                    self.go(ctx, Action::ChannelIdentity);
                }
                if self.hub_draft.is_none() {
                    self.go(ctx, Action::LoadHub);
                }
                self.go(ctx, Action::LoadHubs);
                self.go(ctx, Action::LoadInvoices);
            }
        }

        watchdog::doing("drawing", "the ribbon");
        if !self.simple {
            egui::TopBottomPanel::top("ribbon")
                .frame(
                    egui::Frame::default()
                        .fill(theme::bg())
                        .inner_margin(egui::Margin::symmetric(24, 8))
                        .stroke(egui::Stroke::new(1.0, theme::border())),
                )
                .show(ctx, |ui| self.ribbon(ui));
        }

        if let Some(e) = self.boot_error.clone() {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.add_space(80.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("The node could not start").size(16.0).strong());
                    ui.add_space(8.0);
                    ui.label(RichText::new(e).color(theme::red()));
                    theme::hint(ui, "Common cause: another midstate instance is using the same data directory.");
                });
            });
            return;
        }

        let ready = self.handle.is_some() && self.status.is_some();
        if !ready {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.add_space(120.0);
                ui.vertical_centered(|ui| {
                    ui.spinner();
                    ui.add_space(10.0);
                    ui.label(RichText::new("Starting the embedded node…").color(theme::muted()));
                });
            });
            return;
        }

        let status = self.status.clone().unwrap();
        // A freshly created wallet is already unlocked, so `unlocked` alone
        // would hand control to the main UI and the recovery phrase would
        // never be drawn. Hold onboarding open until the phrase has been
        // shown AND confirmed — the quiz clears `mnemonic` on success.
        if !status.exists || !status.unlocked || !self.mnemonic.is_empty() {
            watchdog::doing("drawing", "onboarding");
            views::onboarding::show(self, ctx, &status);
            self.draw_toasts(ctx);
            return;
        }

        watchdog::doing("drawing", "the tab rail");
        egui::SidePanel::left("rail")
            .exact_width(200.0)
            .resizable(false)
            .frame(
                egui::Frame::default()
                    .fill(theme::bg())
                    .inner_margin(egui::Margin::symmetric(12, 18))
                    .stroke(egui::Stroke::new(1.0, theme::border())),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = &self.logo {
                        theme::logo(ui, tex, 22.0, theme::ink());
                        ui.add_space(8.0);
                    }
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.label(RichText::new("MID").font(FontId::monospace(13.0)).color(theme::muted()));
                    ui.label(RichText::new("STATE").font(theme::font_mono_medium(13.0)).color(theme::ink()));
                });
                ui.add_space(14.0);
                let unread = views::chat::unread(&self.conversations);
                let tabs: &[Tab] = if self.simple { &views::simple::TABS } else { &Tab::ALL };
                for &t in tabs {
                    let name = if self.simple { views::simple::tab_name(t) } else { t.name() };
                    let label = if t == Tab::Chat && unread > 0 { format!("{name}  {unread}") } else { name.to_string() };
                    let r = if self.simple {
                        views::simple::rail_item(ui, self.tab == t, &label)
                    } else {
                        ui.selectable_label(self.tab == t, label)
                    };
                    if r.clicked() {
                        if t != self.tab {
                            self.simple_addr_asked = false;
                        }
                        self.tab = t;
                        self.error.clear();
                    }
                }
                ui.with_layout(egui::Layout::bottom_up(egui::Align::LEFT), |ui| {
                    if self.simple {
                        let (live, text) = views::simple::connection(self);
                        ui.horizontal(|ui| {
                            theme::dot(ui, live);
                            ui.label(RichText::new(text).size(12.5).color(theme::muted()));
                        });
                    } else if ui.button("Lock wallet").clicked() {
                        self.go(&ui.ctx().clone(), Action::Lock);
                    }
                    if let crate::update::Status::Ready { version } = self.updater.status() {
                        ui.add_space(6.0);
                        let v = version.trim_start_matches('v').to_string();
                        if ui
                            .link(RichText::new(format!("Restart to update to {v}")).size(12.5))
                            .on_hover_text("Midstate closes and opens again, updated")
                            .clicked()
                        {
                            crate::update::request_restart();
                            ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                        }
                    }
                });
            });

        watchdog::doing("drawing the tab", self.tab.name());
        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(theme::bg()).inner_margin(egui::Margin::symmetric(28, 20)))
            .show(ctx, |ui| {
                if self.tab == Tab::Chat {
                    // A messenger fills the window; its panes scroll on their own.
                    views::chat::show(self, ui);
                    return;
                }
                if self.simple && !views::simple::TABS.contains(&self.tab) {
                    self.tab = Tab::Dashboard;
                }
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.set_max_width(if self.simple { 720.0 } else { 880.0 });
                        ui.with_layout(egui::Layout::top_down(egui::Align::LEFT), |ui| {
                            if self.simple {
                                match self.tab {
                                    Tab::Send => views::simple::send::show(self, ui),
                                    Tab::Receive => views::simple::receive::show(self, ui),
                                    Tab::History => views::simple::activity::show(self, ui),
                                    Tab::Names => views::simple::names::show(self, ui),
                                    Tab::Settings => views::simple::settings::show(self, ui),
                                    _ => views::simple::home::show(self, ui),
                                }
                                return;
                            }
                            match self.tab {
                                Tab::Dashboard => views::dashboard::show(self, ui),
                                Tab::Send => views::send::show(self, ui),
                                Tab::Receive => views::receive::show(self, ui),
                                Tab::Names => views::names::show(self, ui),
                                Tab::Burns => views::burns::show(self, ui),
                                Tab::History => views::history::show(self, ui),
                                Tab::Coins => views::coins::show(self, ui),
                                Tab::Chat => views::chat::show(self, ui),
                                Tab::Channels => views::channels::show(self, ui),
                                Tab::Trade => views::trade::show(self, ui),
                                Tab::Bonds => views::bonds::show(self, ui),
                                Tab::Plans => views::plans::show(self, ui),
                                Tab::Node => views::node::show(self, ui),
                                Tab::Settings => views::settings::show(self, ui, &status),
                            }
                        });
                    });
                });
            });

        self.draw_toasts(ctx);
    }
}

/// Where this instance keeps everything, and which ports its node binds.
///
/// Defaults match the single-instance case exactly. Overriding them is what
/// makes a second wallet possible on one machine — needed to trade with
/// yourself, and to run a hub beside a personal wallet. Ports must differ too:
/// each instance runs its own full node.
///
/// ```text
/// MIDSTATE_PROFILE=bob            # ~/.local/share/midstate-desktop-bob
/// MIDSTATE_DATA_DIR=/path/to/dir  # explicit, wins over PROFILE
/// MIDSTATE_P2P_PORT=9334
/// MIDSTATE_RPC_PORT=8546          # "none" disables the RPC listener
/// MIDWIMBLE_P2P_PORT=9443         # the embedded midwimble node's port
/// MIDWIMBLE_EXPLORER_PORT=9445     # its explorer on loopback; "none" for none
/// ```
///
/// A taken explorer port falls back to a free one, so a second profile
/// needs no explorer port of its own.
pub(crate) struct Profile {
    pub(crate) base: std::path::PathBuf,
    p2p_port: u16,
    rpc_port: Option<u16>,
    mwb_port: u16,
    mwb_explorer_port: Option<u16>,
}

pub(crate) fn profile() -> Profile {
    let name = std::env::var("MIDSTATE_PROFILE").ok().filter(|s| !s.is_empty());
    let base = match std::env::var("MIDSTATE_DATA_DIR") {
        Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
        _ => {
            let dir = match &name {
                Some(n) => format!("midstate-desktop-{n}"),
                None => "midstate-desktop".to_string(),
            };
            dirs::data_dir()
                .unwrap_or_else(|| std::path::PathBuf::from("."))
                .join(dir)
        }
    };
    let p2p_port = std::env::var("MIDSTATE_P2P_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9333);
    let rpc_port = match std::env::var("MIDSTATE_RPC_PORT") {
        Ok(v) if v.eq_ignore_ascii_case("none") => None,
        Ok(v) => v.parse().ok(),
        Err(_) => Some(8545),
    };
    let mwb_port = std::env::var("MIDWIMBLE_P2P_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9433);
    let mwb_explorer_port = match std::env::var("MIDWIMBLE_EXPLORER_PORT") {
        Ok(v) if v.eq_ignore_ascii_case("none") => None,
        Ok(v) => Some(v.parse().unwrap_or(midstate_walletd::mwb_node::DEFAULT_EXPLORER_PORT)),
        Err(_) => Some(midstate_walletd::mwb_node::DEFAULT_EXPLORER_PORT),
    };
    Profile { base, p2p_port, rpc_port, mwb_port, mwb_explorer_port }
}

async fn boot() -> anyhow::Result<WalletdHandle> {
    use midstate_walletd::{node_host, service};

    let p = profile();
    let chain_dir = p.base.join("chain");
    let wallet_path = p.base.join("wallets").join("wallet.dat");
    std::fs::create_dir_all(&chain_dir)?;
    tracing::info!(
        "profile: data {} · p2p {} · rpc {:?}",
        p.base.display(),
        p.p2p_port,
        p.rpc_port
    );

    let cfg = node_host::NodeConfig {
        data_dir: chain_dir.clone(),
        p2p_port: p.p2p_port,
        rpc_port: p.rpc_port,
        // Bonded PoW: the key the node signs its miner's bonded blocks with.
        bond_key: midstate_walletd::mining_key::current(&chain_dir),
        ..Default::default()
    };
    let rpc_url = cfg.rpc_port.map(|p| format!("http://127.0.0.1:{p}"));
    let cfg_rpc_port = cfg.rpc_port;
    let node = node_host::start_node(cfg).await?;
    // Midwimble, for the MDW account and MDS <-> MDW swaps. Everything else
    // works without it, so a failure here is logged rather than fatal.
    let mwb_cfg = midstate_walletd::mwb_node::MwbNodeConfig {
        data_dir: p.base.join("midwimble"),
        p2p_port: p.mwb_port,
        bootstrap: Vec::new(),
        explorer_port: p.mwb_explorer_port,
        // Midwimble's relay follows midstate through this app's own node.
        midstate_rpc: cfg_rpc_port.map(|port| format!("127.0.0.1:{port}")),
    };
    let mwb = match midstate_walletd::mwb_node::start_mwb_node(mwb_cfg).await {
        Ok(n) => Some(n),
        Err(e) => {
            tracing::error!("midwimble node did not start, so MDW trading is off: {e:#}");
            None
        }
    };
    Ok(service::spawn(node, mwb, wallet_path, chain_dir, rpc_url))
}
