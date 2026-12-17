use crate::app::{App, CoinsTab, Tab};
use crate::theme::{self, ago, fmt_duration, send_timeline, short_hex, units};
use crate::views::mdw::{self as m, mdw};
use eframe::egui::{self, FontId, RichText, Ui};
use midstate_walletd::api::SendStage;

pub fn show(app: &mut App, ui: &mut Ui) {
    theme::heading(ui, "Dashboard");

    // ── Money ───────────────────────────────────────────────────────────
    let b = app.balance.clone();
    // Balances run to ten digits; a unit picker makes the headline readable
    // without hiding the exact figure below it.
    ui.horizontal(|ui| {
        theme::hint(ui, "show amounts in");
        theme::unit_selector(ui, &mut app.balance_unit);
        if let Some(bal) = &b {
            ui.label(
                RichText::new(format!("= {} units exactly", units(bal.confirmed)))
                    .size(11.0)
                    .color(theme::faint()),
            );
        }
    });
    ui.add_space(4.0);
    let uu = app.balance_unit;
    let show = |v: u64| theme::in_unit(v, uu);
    ui.columns(4, |c| {
        theme::stat(
            &mut c[0],
            "Spendable",
            &b.as_ref().map(|b| show(b.confirmed)).unwrap_or_else(|| "—".into()),
            theme::UNIT_NAMES[uu.min(3)],
        );
        theme::stat(
            &mut c[1],
            "In flight",
            &b.as_ref().map(|b| show(b.in_flight)).unwrap_or_else(|| "—".into()),
            theme::UNIT_NAMES[uu.min(3)],
        );
        theme::stat(
            &mut c[2],
            "Unconfirmed",
            &b.as_ref().map(|b| show(b.unconfirmed)).unwrap_or_else(|| "—".into()),
            theme::UNIT_NAMES[uu.min(3)],
        );
        theme::stat(
            &mut c[3],
            "Coins",
            &b.as_ref().map(|b| units(b.coin_count as u64)).unwrap_or_else(|| "—".into()),
            "",
        );
    });

    mdw_money(app, ui);

    if let Some(b) = &b {
        if b.immature > 0 {
            theme::hint(
                ui,
                &format!(
                    "{} more is newly mined and still maturing: a reward can be spent once its \
                     block is buried deep enough to survive a reorg{}. Until then it is not \
                     counted as spendable.",
                    units(b.immature),
                    b.matures_at.map(|h| format!(" (all of it from block {h})")).unwrap_or_default()
                ),
            );
        }
        if b.unconfirmed > 0 {
            theme::hint(
                ui,
                &format!(
                    "{} is not in the chain's coin set right now — either still confirming or \
                     stranded by a reorg. It stays listed under Coins.",
                    units(b.unconfirmed)
                ),
            );
        }
    }

    if app.sync.as_ref().map(|s| s.is_syncing).unwrap_or(false) {
        sync_panel(app, ui);
        primer(app, ui);
    }

    if let Some(s) = app.sync.as_ref().filter(|s| s.restore_pass > 0) {
        theme::hint(
            ui,
            &format!(
                "Restoring: scanning the chain for coins this recovery phrase received before \
                 (pass {}, block {} of {}). Sending is paused until it finishes, so that no \
                 one-time key the original wallet used is signed with again.",
                s.restore_pass,
                units(s.restore_scan_pos),
                units(s.height)
            ),
        );
    }

    // ── What needs attention ────────────────────────────────────────────
    let active: Vec<_> = app
        .sends
        .iter()
        .filter(|s| s.stage != SendStage::Confirmed && s.stage != SendStage::Failed)
        .cloned()
        .collect();
    if !active.is_empty() {
        theme::heading(ui, "Active sends");
        for s in &active {
            theme::panel_frame().show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.label(theme::mono(format!("{} units", units(s.amount))));
                    theme::right_aligned(ui, |ui| {
                        ui.label(theme::mono(short_hex(&s.id, 8)).color(theme::muted()));
                    });
                });
                send_timeline(ui, s);
                theme::hint(ui, &s.detail);
            });
            ui.add_space(4.0);
        }
    }

    ui.add_space(4.0);
    ui.columns(3, |cols| {
        wallet_health(app, &mut cols[0]);
        network_panel(app, &mut cols[1]);
        midwimble_panel(app, &mut cols[2]);
    });

    // ── Recent activity ─────────────────────────────────────────────────
    ui.add_space(4.0);
    theme::heading(ui, "Recent activity");
    let recent = recent_rows(app);
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if recent.is_empty() {
            theme::hint(ui, "No activity yet. Share an address from the Receive tab to get paid.");
            return;
        }
        egui::Grid::new("recent").num_columns(5).spacing([22.0, 7.0]).striped(true).show(ui, |ui| {
            for r in &recent {
                ui.label(theme::mono(r.coin).size(10.5).color(theme::faint()));
                theme::badge(ui, &r.kind, if r.incoming { theme::ink() } else { theme::muted() });
                ui.label(theme::mono(&r.amount));
                ui.label(theme::mono(&r.fee).color(theme::muted()).size(11.5));
                ui.label(RichText::new(if r.time > 0 { ago(r.time) } else { "—".into() }).color(theme::muted()).size(11.5));
                ui.end_row();
            }
        });
    });
    if !recent.is_empty() {
        ui.horizontal(|ui| {
            theme::hint(ui, "Full record on the");
            if ui.link(RichText::new("History").size(12.0)).clicked() {
                app.tab = Tab::History;
            }
            theme::hint(ui, "tab.");
        });
    }
}

/// One line of recent activity, from either chain.
struct Recent {
    coin: &'static str,
    kind: String,
    amount: String,
    fee: String,
    incoming: bool,
    time: u64,
}

/// The latest of both histories, newest first.
fn recent_rows(app: &App) -> Vec<Recent> {
    let mut v: Vec<Recent> = app
        .history
        .iter()
        .take(8)
        .map(|h| {
            let incoming = h.kind == "received" || h.kind == "coinbase";
            Recent {
                coin: "MDS",
                kind: h.kind.clone(),
                amount: if h.amount > 0 {
                    format!("{}{}", if incoming { "+" } else { "" }, units(h.amount))
                } else {
                    "—".into()
                },
                fee: if h.fee > 0 { format!("fee {}", units(h.fee)) } else { "—".into() },
                incoming,
                time: h.timestamp,
            }
        })
        .collect();
    v.extend(app.mwb_history.iter().filter(|h| h.status != "failed").take(8).map(|h| Recent {
        coin: "MDW",
        kind: m::kind_label(&h.kind).to_string(),
        amount: format!("{}{}", if h.incoming { "+" } else { "-" }, mdw(h.amount)),
        fee: if h.fee > 0 { format!("fee {}", m::plain(h.fee)) } else { "—".into() },
        incoming: h.incoming,
        // A payment still waiting sorts as now.
        time: if h.status == "pending" { theme::now_secs() } else { h.time },
    }));
    v.sort_by(|a, b| b.time.cmp(&a.time));
    v.truncate(8);
    v
}

/// MDW beside MDS: the PQ balance once the chain is past the fork, the legacy
/// balance before it, and what is left of the legacy pool either way.
fn mdw_money(app: &mut App, ui: &mut Ui) {
    let Some(a) = app.mwb_account.clone() else { return };
    let Some(n) = a.node.clone() else { return };
    ui.add_space(4.0);
    if !a.enabled {
        ui.horizontal(|ui| {
            theme::hint(ui, "MDW: this wallet has no midwimble account yet.");
            if ui.link(RichText::new("Add it").size(12.0)).clicked() {
                app.tab = Tab::Receive;
                app.recv_asset = 1;
            }
        });
        return;
    }
    let pq_era = midstate_walletd::mwb_trade::legacy_send_paused(n.height);
    let pq = app.pq_balance.clone().unwrap_or_default();
    if pq_era {
        // Past the fork the spendable MDW is the PQ balance; the legacy figure
        // is a migration queue, and saying "MDW spendable" for it would tell
        // someone they can send value the legacy path cannot move.
        ui.columns(4, |c| {
            theme::stat(&mut c[0], "PQ MDW spendable", &m::plain(pq.confirmed), "MDW");
            theme::stat(&mut c[1], "PQ coins", &units(pq.coin_count as u64), "spendable");
            let pending = pq.pending_out + pq.migrating;
            theme::stat(
                &mut c[2],
                "Pending PQ",
                &m::plain(pending),
                if pending > 0 { "sends, migrations" } else { "none" },
            );
            theme::stat(
                &mut c[3],
                "Legacy MDW (migrate to PQ)",
                &m::plain(a.spendable),
                if a.stuck > 0 {
                    "some stranded over the cap"
                } else if a.waiting > 0 {
                    "unlocks at the cap raise"
                } else if a.spendable > 0 {
                    "click to migrate"
                } else {
                    "none"
                },
            );
        });
        if a.spendable > 0 {
            ui.horizontal(|ui| {
                theme::hint(
                    ui,
                    &format!(
                        "{} legacy MDW cannot be paid out after block {}; it can be migrated into the PQ set.",
                        m::plain(a.spendable),
                        theme::units(midstate_walletd::mwb_trade::MW_PQ_FROM)
                    ),
                );
                if ui.link(RichText::new("Migrate \u{2192}").size(12.0)).clicked() {
                    app.tab = Tab::Coins;
                    app.coins_tab = CoinsTab::Mdw;
                }
            });
            if a.waiting > 0 {
                ui.label(
                    RichText::new(format!(
                        "{} of that is in {} coin(s) between the {} a block may burn now and the {} \
                         it will burn from block {}: a legacy output is burned whole and cannot be \
                         split, so they move when the cap rises.",
                        m::mdw(a.waiting),
                        a.waiting_coins,
                        m::mdw(a.migration_cap),
                        m::mdw(a.migration_cap_next),
                        theme::units(midstate_walletd::H_BURN_CAP_RAISE)
                    ))
                    .size(11.5)
                    .color(theme::muted()),
                );
            }
            if a.stuck > 0 {
                ui.label(
                    RichText::new(format!(
                        "{} of that is in {} coin(s) over the {} the cap reaches at block {}: a \
                         legacy output is burned whole and cannot be split, so those cannot be \
                         migrated at any height.",
                        m::mdw(a.stuck),
                        a.stuck_coins,
                        m::mdw(if a.migration_cap_next > 0 { a.migration_cap_next } else { a.migration_cap }),
                        theme::units(midstate_walletd::H_BURN_CAP_RAISE)
                    ))
                    .size(11.5)
                    .color(theme::amber()),
                );
            }
        }
        if pq.scanned_height < pq.tip {
            ui.label(
                RichText::new(format!(
                    "Finding your PQ coins: scanned {} of {}.",
                    theme::units(pq.scanned_height),
                    theme::units(pq.tip)
                ))
                .size(11.5)
                .color(theme::muted()),
            );
        }
        return;
    }
    ui.columns(4, |c| {
        theme::stat(&mut c[0], "MDW spendable", &m::plain(a.spendable), "MDW");
        theme::stat(&mut c[1], "Set aside", &m::plain(a.reserved), "payments, swaps");
        theme::stat(&mut c[2], "Maturing", &m::plain(a.immature), "mined");
        theme::stat(&mut c[3], "MDW coins", &units(a.coins as u64), "");
    });
}

/// Things that quietly stop a wallet working: exhausted signing keys and
/// coin fragmentation. Both are invisible until they bite, so surface them.
fn wallet_health(app: &mut App, ui: &mut Ui) {
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new("Wallet").font(theme::font_medium(14.0)));

        let live: Vec<_> = app.coins.iter().filter(|c| c.live && !c.in_flight).collect();
        let one_time = live.iter().filter(|c| c.kind != "mss").count();
        let reusable_addrs = app.addresses.iter().filter(|a| a.kind == "mss").count();
        let sigs: u64 = app.addresses.iter().filter_map(|a| a.remaining_sigs).sum();

        row(ui, "reusable addresses", &format!("{reusable_addrs}"));
        row(ui, "signatures available", &units(sigs));
        row(ui, "one-time coins", &format!("{one_time}"));

        // A normal send caps at 256 inputs, so fragmentation has a hard edge.
        if one_time > 120 {
            theme::hint(
                ui,
                "Coins are fragmenting. A single transaction can spend at most 256 inputs, so \
                 run Defrag on the Coins tab before it becomes a problem.",
            );
        }
        if sigs == 0 && reusable_addrs > 0 {
            theme::hint(ui, "Your reusable addresses are out of signatures — generate a new one.");
        }
        if !app.channels.is_empty() {
            let open = app.channels.iter().filter(|c| c.status == "active").count();
            let locked: u64 = app
                .channels
                .iter()
                .filter(|c| c.status == "active")
                .map(|c| c.my_balance)
                .sum();
            row(ui, "channels", &format!("{open} open · {} yours", units(locked)));
        }
    });
}

/// Midwimble's node, condensed, as midstate's beside it.
fn midwimble_panel(app: &mut App, ui: &mut Ui) {
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("Midwimble").font(theme::font_medium(14.0)));
            theme::right_aligned(ui, |ui| {
                m::explorer_button(ui, "explorer", m::mwb_explorer(app), "midwimble's block explorer, served beside its node");
            });
        });
        let Some(a) = app.mwb_account.clone() else {
            theme::hint(ui, "Starting the node…");
            return;
        };
        let Some(n) = a.node.clone() else {
            theme::hint(ui, "The midwimble node did not start, so MDW is unavailable. The log says why.");
            return;
        };
        ui.horizontal(|ui| {
            theme::badge(
                ui,
                if n.syncing { "syncing" } else if n.peers == 0 { "no peers yet" } else { "in sync" },
                if n.syncing || n.peers == 0 { theme::muted() } else { theme::ink() },
            );
            theme::badge(ui, &format!("{} peer(s)", n.peers), if n.peers == 0 { theme::muted() } else { theme::ink() });
        });
        row(ui, "height", &units(n.height));
        if a.enabled && a.scanned < n.height {
            row(ui, "finding coins", &format!("{} of {}", units(a.scanned), units(n.height)));
        }
        if ui.button(RichText::new("Trade MDS ↔ MDW").size(11.0)).clicked() {
            app.tab = Tab::Trade;
            app.market = 2;
            app.mwb_last_poll = 0.0;
        }
        if n.peers == 0 {
            theme::hint(ui, "No peers yet: the node is still dialing midwimble's seed.");
        }
    });
}

/// Midstate's node and chain condition, condensed. The full picture lives
/// on the Node tab.
fn network_panel(app: &mut App, ui: &mut Ui) {
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("Midstate").font(theme::font_medium(14.0)));
            theme::right_aligned(ui, |ui| {
                m::explorer_button(ui, "explorer", m::mds_explorer(app), "midstate's block explorer, served by this node");
            });
        });
        let Some(s) = app.sync.clone() else {
            theme::hint(ui, "Starting the node…");
            return;
        };

        ui.horizontal(|ui| {
            theme::badge(
                ui,
                if s.is_syncing { "syncing" } else { "in sync" },
                if s.is_syncing { theme::muted() } else { theme::ink() },
            );
            theme::badge(
                ui,
                &format!("{} peer(s)", s.peer_count),
                if s.peer_count == 0 { theme::muted() } else { theme::ink() },
            );
        });
        row(ui, "height", &units(s.height));
        row(ui, "mempool", &format!("{} waiting", s.mempool));
        // `u64::MAX` is the "no bound yet" value, not a depth: printing it would
        // read as 18 quintillion blocks.
        let settles = if s.safe_depth == u64::MAX {
            "—".to_string()
        } else {
            format!("{} blocks", s.safe_depth)
        };
        row(ui, "settles after", &settles);

        if let Some(n) = app.node.clone() {
            let age = theme::now_secs().saturating_sub(n.tip_timestamp);
            row(ui, "last block", &fmt_duration(age));
            row(ui, "chain coins", &units(n.utxo_count as u64));
        }
        if s.peer_count == 0 {
            theme::hint(ui, "No peers yet — the node is still dialing the bootstrap list.");
        }
    });
}

fn row(ui: &mut Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(label.to_uppercase())
                .font(FontId::monospace(9.5))
                .color(theme::muted()),
        );
        theme::right_aligned(ui, |ui| {
            ui.label(theme::mono(value).size(11.5));
        });
    });
}

/// The sync state, made first-class: an ink progress bar against the
/// estimated chain height, with honest phase labeling, rate, and ETA.
fn sync_panel(app: &mut App, ui: &mut Ui) {
    ui.add_space(6.0);
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let Some(s) = app.sync.clone() else { return };
        
        let is_headers = s.sync_phase == "headers";
        let target = if s.sync_target > 0 { s.sync_target } else { s.est_target_height.max(s.height) };
 

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("SYNCING THE CHAIN")
                    .font(FontId::monospace(10.0))
                    .color(theme::muted()),
            );
            theme::right_aligned(ui, |ui| {
                if let Some(frac) = app.sync_fraction() {
                    ui.label(theme::mono(format!("{:.1}%", frac * 100.0)).size(11.0).color(theme::bright()));
                }
            });
        });
        ui.add_space(4.0);
        theme::progress_bar(ui, app.sync_fraction().unwrap_or(0.0));
        ui.add_space(6.0);

        let rate = app.sync_rate();
        let caption = if is_headers {
            format!(
                "Downloading block headers: {} of ~{}...",
                units(s.sync_cursor), units(target)
            )
        } else if s.height <= 2 && rate.is_none() {
            format!(
                "Verifying block headers first — the bar moves once whole blocks start \
                 applying. Target: ~{} blocks.",
                units(target)
            )
        } else {
            let mut c = format!("Block {} of ~{}", units(s.height), units(target));
            if let Some(r) = rate {
                c.push_str(&format!(" · {:.0} blocks/s", r));
            }
            if let Some(eta) = app.sync_eta_secs() {
                c.push_str(&format!(" · ~{} left", fmt_duration(eta)));
            }
            c
        };
        theme::hint(ui, &caption);
        theme::hint(
            ui,
            "Every block is verified on this machine. Receiving addresses already work; \
             sending unlocks at the tip.",
        );
    });
}

/// Five short cards that use the sync wait to teach what makes this chain
/// different. Structure over decoration; no motion.
fn primer(app: &mut App, ui: &mut Ui) {
    const CARDS: [(&str, &str); 5] = [
        (
            "Your node is the wallet",
            "This app runs a full Midstate node. Balances, payments, and history come \
             from blocks your own machine verified — no servers, no trusted third party. \
             While it catches up, you can already create addresses and receive; the chain \
             will show those coins as soon as their blocks are reached.",
        ),
        (
            "Keys sign exactly once",
            "Midstate uses post-quantum one-time signatures (WOTS). The moment a key \
             signs, it must never sign again. The wallet enforces this for you: change \
             from every send goes to fresh keys, and an address that has received once \
             is marked \u{201c}used \u{2014} don\u{2019}t share again\u{201d} on the Receive tab.",
        ),
        (
            "Reusable addresses exist too",
            "For anything public \u{2014} payouts, donations, an address you print \u{2014} \
             generate a reusable address instead. It bundles 1,024 one-time keys under a \
             single address, and the Receive tab shows how many signatures it has left.",
        ),
        (
            "Sending is a two-step ritual",
            "A send first posts a sealed commitment on-chain, then reveals it once the \
             commitment is mined. You'll watch both stages on a timeline. It's safe to \
             close the app mid-send \u{2014} it resumes where it left off at next unlock. An \
             optional privacy delay makes the two steps harder to link.",
        ),
        (
            "While you wait",
            "Three useful things you can do right now: write your 24-word recovery \
             phrase on paper if you haven't; open Receive and make your first address; \
             and if you have a CLI wallet, close this app and copy its wallet.dat into \
             this app's data directory (path is under Settings) to bring your coins over.",
        ),
    ];

    ui.add_space(6.0);
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        let page = app.primer_page.min(CARDS.len() - 1);
        let (title, body) = CARDS[page];

        ui.label(
            RichText::new(format!("WHILE YOU SYNC \u{2014} {} / {}", page + 1, CARDS.len()))
                .font(FontId::monospace(10.0))
                .color(theme::faint()),
        );
        ui.add_space(4.0);
        ui.label(RichText::new(title).font(theme::font_medium(15.0)).color(theme::ink()));
        ui.add_space(4.0);
        ui.label(RichText::new(body).color(theme::bright()));
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(page > 0, egui::Button::new("Back")).clicked() {
                app.primer_page = page - 1;
            }
            theme::right_aligned(ui, |ui| {
                let last = page + 1 == CARDS.len();
                if ui.button(if last { "Start over" } else { "Next" }).clicked() {
                    app.primer_page = if last { 0 } else { page + 1 };
                }
            });
        });
    });
}
