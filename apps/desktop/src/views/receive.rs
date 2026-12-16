use crate::app::App;
use crate::bridge::Action;
use crate::theme::{self, ago, units};
use crate::views::mdw::{self as m, mdw};
use midstate_walletd::api::AddressInfo;
use eframe::egui::{self, Color32, ColorImage, RichText, TextEdit, TextureOptions, Ui};
use qrcode::QrCode;

pub fn show(app: &mut App, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    theme::heading(ui, "Receive");
    if theme::segmented(ui, &crate::views::send::ASSETS, &mut app.recv_asset) {
        app.copied_at = None;
        app.error.clear();
    }
    ui.add_space(6.0);
    if app.recv_asset == 1 {
        receive_mdw(app, ui, &ctx);
        return;
    }

    ui.columns(2, |cols| {
        // Left: generator
        theme::panel_frame().show(&mut cols[0], |ui| {
            ui.set_width(ui.available_width());
            theme::hint(ui, "Label (optional, stored locally)");
            ui.add(
                TextEdit::singleline(&mut app.recv_label)
                    .hint_text("e.g. mining payouts")
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(6.0);
            ui.checkbox(&mut app.recv_mss, "Reusable address");
            theme::hint(
                ui,
                &format!(
                    "Good for {} incoming payments. Untick for a strictly one-time \
                     address — safest, but never share it twice.",
                    units(1024)
                ),
            );
            ui.add_space(10.0);
            theme::right_aligned(ui, |ui| {
                if ui
                    .add_enabled(!app.busy, egui::Button::new(RichText::new("New address").strong()))
                    .clicked()
                {
                    app.busy = true;
                    app.error.clear();
                    let label = {
                        let l = app.recv_label.trim();
                        if l.is_empty() { None } else { Some(l.to_string()) }
                    };
                    app.go(&ctx, Action::NewAddress { mss: app.recv_mss, label });
                }
            });
            if !app.error.is_empty() {
                ui.label(RichText::new(&app.error).color(theme::red()));
            }
        });

        // Right: current address + QR
        theme::panel_frame().show(&mut cols[1], |ui| {
            ui.set_width(ui.available_width());
            match app.current_addr.clone() {
                None => {
                    ui.add_space(50.0);
                    ui.vertical_centered(|ui| {
                        theme::hint(ui, "Generate an address to show it here with a QR code.");
                    });
                    ui.add_space(50.0);
                }
                Some(a) => {
                    ensure_qr(app, &ctx, &a.address);
                    ui.vertical_centered(|ui| {
                        if let Some((_, tex)) = &app.qr {
                            ui.image(egui::load::SizedTexture::new(tex.id(), egui::vec2(168.0, 168.0)));
                        }
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(theme::grouped_hash(&a.address, 24))
                                .monospace()
                                .size(11.0),
                        );
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.add_space(ui.available_width() / 2.0 - 90.0);
                            theme::badge(
                                ui,
                                if a.kind == "mss" { "reusable" } else { "one-time" },
                                if a.kind == "mss" { theme::gold() } else { theme::muted() },
                            );
                            let now = ui.input(|i| i.time);
                            let copied = app.copied_at.map(|t| now - t < 1.5).unwrap_or(false);
                            if ui.button(if copied { "Copied" } else { "Copy address" }).clicked() {
                                ui.ctx().copy_text(a.address.clone());
                                app.copied_at = Some(now);
                            }
                        });
                    });
                }
            }
        });
    });

    theme::heading(ui, "Your addresses");
    theme::hint(
        ui,
        "Select any reusable address that still has signatures, or any one-time address whose \
         key has not signed yet, to show it again below. A one-time key stays safe until it \
         signs — but every coin at that address must then be spent in a single transaction, \
         so receiving there repeatedly builds up one large mandatory spend.",
    );
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if app.addresses.is_empty() {
            theme::hint(ui, "No addresses yet.");
            return;
        }
        // Collected outside the closure so we can mutate app state afterward.
        let mut reselect: Option<AddressInfo> = None;
        let current = app.current_addr.as_ref().map(|a| a.address.clone());
        // Live coins per address. A one-time key stays safe until it signs, but
        // every coin at it must be spent in ONE transaction (the co-spend rule),
        // and a normal send caps out at 256 inputs — so the count matters.
        let mut coins_at: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for c in app.coins.iter().filter(|c| c.live) {
            *coins_at.entry(c.address.clone()).or_insert(0) += 1;
        }

        egui::Grid::new("addresses").num_columns(5).spacing([20.0, 8.0]).striped(true).show(ui, |ui| {
            header(ui, &["Address", "Type", "Label", "Status", ""]);
            for a in &app.addresses {
                ui.label(theme::mono(theme::short_hex(&a.address, 10)).color(theme::muted()).size(12.0));
                theme::badge(
                    ui,
                    if a.kind == "mss" { "reusable" } else { "one-time" },
                    if a.kind == "mss" { theme::gold() } else { theme::muted() },
                );
                ui.label(RichText::new(a.label.as_deref().unwrap_or("—")).color(theme::muted()));

                // Eligibility: MSS keeps working while it has signatures; a
                // one-time key is safe only until it has been used.
                let reusable = match (a.kind.as_str(), a.used, a.remaining_sigs) {
                    ("mss", _, Some(r)) => {
                        let low = r == 0;
                        ui.label(
                            theme::mono(format!("{} sigs left", units(r)))
                                .color(if low { theme::amber() } else { theme::muted() })
                                .size(12.0),
                        );
                        r > 0
                    }
                    (_, true, _) => {
                        // The key has signed. A second signature would leak it,
                        // so the wallet refuses to import anything more here.
                        ui.label(
                            RichText::new("spent — coins sent here cannot be recovered")
                                .color(theme::amber())
                                .size(12.0),
                        );
                        false
                    }
                    _ => {
                        let n = coins_at.get(&a.address).copied().unwrap_or(0);
                        if n == 0 {
                            ui.label(RichText::new("unused").color(theme::green()).size(12.0));
                        } else {
                            // Key unsigned, so still safe to receive to — but the
                            // siblings pile up into one mandatory spend.
                            let tight = n >= 200;
                            ui.label(
                                RichText::new(format!("unsigned key · {n} coin(s) to co-spend"))
                                    .color(if tight { theme::amber() } else { theme::muted() })
                                    .size(12.0),
                            );
                        }
                        true
                    }
                };

                let is_current = current.as_deref() == Some(a.address.as_str());
                if is_current {
                    ui.label(RichText::new("showing").color(theme::muted()).size(11.0));
                } else if reusable {
                    if ui.button(RichText::new("Select").size(11.0)).clicked() {
                        reselect = Some(a.clone());
                    }
                } else {
                    ui.label("");
                }
                ui.end_row();
            }
        });

        if let Some(a) = reselect {
            // Local-only: current_addr already holds an AddressInfo and the QR
            // panel re-renders from it. No wallet round-trip needed.
            app.copied_at = None;
            app.current_addr = Some(a);
        }
    });
}

fn header(ui: &mut Ui, cols: &[&str]) {
    for c in cols {
        ui.label(
            RichText::new(c.to_uppercase())
                .font(egui::FontId::monospace(10.0))
                .color(theme::muted()),
        );
    }
    ui.end_row();
}

/// Build (and cache) the QR texture for the current address.
pub(crate) fn ensure_qr(app: &mut App, ctx: &egui::Context, addr: &str) {
    if app.qr.as_ref().map(|(a, _)| a == addr).unwrap_or(false) {
        return;
    }
    let Ok(code) = QrCode::new(addr.as_bytes()) else { return };
    let w = code.width();
    let colors = code.to_colors();
    let margin = 4usize;
    let n = w + margin * 2;
    let mut pixels = vec![Color32::WHITE; n * n];
    for y in 0..w {
        for x in 0..w {
            if colors[y * w + x] == qrcode::Color::Dark {
                pixels[(y + margin) * n + (x + margin)] = Color32::BLACK;
            }
        }
    }
    let img = ColorImage { size: [n, n], pixels };
    let tex = ctx.load_texture(format!("qr:{addr}"), img, TextureOptions::NEAREST);
    app.qr = Some((addr.to_string(), tex));
}

// ── MDW ─────────────────────────────────────────────────────────────────

/// The MDW account's address, and what has arrived at it.
fn receive_mdw(app: &mut App, ui: &mut Ui, ctx: &egui::Context) {
    if !m::account_gate(app, ui, ctx) {
        return;
    }
    let Some(a) = app.mwb_account.clone() else { return };
    let Some(addr) = a.address.clone() else { return };
    let tip = a.node.as_ref().map_or(0, |n| n.height);
    let pq_era = midstate_walletd::mwb_trade::legacy_send_paused(tip);

    if pq_era {
        // From the fork the `mwpq1…` address is the one MDW is received and
        // spent at; the legacy address still receives, but what lands there can
        // only be migrated. So PQ goes first and legacy sits collapsed below a
        // deprecation notice.
        pq_card(app, ui);
        ui.add_space(6.0);
        legacy_deprecated(app, ui, ctx, &addr, &a);
    } else {
        legacy_card(app, ui, ctx, &addr, &a);
        ui.add_space(6.0);
        pq_card(app, ui);
    }

    received_list(app, ui);
}

fn balance_chips(ui: &mut Ui, a: &midstate_walletd::api::MwbAccountView) {
    ui.horizontal(|ui| {
        ui.label(theme::mono(mdw(a.spendable)).size(13.0).color(theme::ink()));
        if a.reserved > 0 {
            ui.label(theme::mono(format!("+ {} set aside", mdw(a.reserved))).size(11.0).color(theme::muted()));
        }
        if a.immature > 0 {
            ui.label(theme::mono(format!("+ {} maturing", mdw(a.immature))).size(11.0).color(theme::muted()));
        }
    });
}

fn legacy_card(
    app: &mut App,
    ui: &mut Ui,
    ctx: &egui::Context,
    addr: &str,
    a: &midstate_walletd::api::MwbAccountView,
) {
    ui.columns(2, |cols| {
        theme::panel_frame().show(&mut cols[0], |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Your MDW address").font(theme::font_medium(14.0)).color(theme::ink()));
            ui.add_space(4.0);
            theme::hint(
                ui,
                "One address, for good. It is a stealth address: every payment to it lands on a \
                 fresh one-time output that only this wallet can find, so it can be shared \
                 publicly, posted or reused without linking the payments to each other or to you.",
            );
            ui.add_space(4.0);
            theme::hint(
                ui,
                "It is also the address midwimble's own wallets open from your recovery phrase: \
                 coins sent there show up here, and the other way round.",
            );
            ui.add_space(8.0);
            balance_chips(ui, a);
            ui.add_space(4.0);
            m::node_line(app, ui);
            theme::hint(ui, "Payments show here once a block takes them, about a minute after they are sent.");
        });

        theme::panel_frame().show(&mut cols[1], |ui| {
            ui.set_width(ui.available_width());
            ensure_qr(app, ctx, addr);
            ui.vertical_centered(|ui| {
                if let Some((_, tex)) = &app.qr {
                    ui.image(egui::load::SizedTexture::new(tex.id(), egui::vec2(168.0, 168.0)));
                }
                ui.add_space(6.0);
                ui.add(egui::Label::new(RichText::new(addr).monospace().size(10.5)).wrap());
                ui.add_space(4.0);
                let now = ui.input(|i| i.time);
                let copied = app.copied_at.map(|t| now - t < 1.5).unwrap_or(false);
                if ui.button(if copied { "Copied" } else { "Copy address" }).clicked() {
                    ui.ctx().copy_text(addr.to_string());
                    app.copied_at = Some(now);
                }
            });
        });
    });
}

/// The legacy address after `H_PQ`: still a receive address, no longer a
/// spendable one. Collapsed by default so the PQ address is what the tab leads
/// with.
fn legacy_deprecated(
    app: &mut App,
    ui: &mut Ui,
    ctx: &egui::Context,
    addr: &str,
    a: &midstate_walletd::api::MwbAccountView,
) {
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            RichText::new("Legacy stealth address \u{2014} deprecated after block 87,000")
                .font(theme::font_medium(13.0))
                .color(theme::amber()),
        );
        theme::hint(
            ui,
            "It still receives, and what lands there still shows in this wallet. But from the fork \
             the legacy pool is exit-only: legacy MDW cannot be paid out, only migrated into the PQ \
             set. Share the PQ address above.",
        );
        balance_chips(ui, a);
        egui::CollapsingHeader::new("Show the legacy address")
            .id_salt("legacy_mdw_address")
            .default_open(false)
            .show(ui, |ui| {
                ensure_qr(app, ctx, addr);
                ui.horizontal(|ui| {
                    if let Some((_, tex)) = &app.qr {
                        ui.image(egui::load::SizedTexture::new(tex.id(), egui::vec2(120.0, 120.0)));
                    }
                    ui.vertical(|ui| {
                        ui.add(egui::Label::new(RichText::new(addr).monospace().size(10.0)).wrap());
                        let now = ui.input(|i| i.time);
                        let copied = app.copied_at.map(|t| now - t < 1.5).unwrap_or(false);
                        if ui.button(if copied { "Copied" } else { "Copy legacy address" }).clicked() {
                            ui.ctx().copy_text(addr.to_string());
                            app.copied_at = Some(now);
                        }
                    });
                });
            });
    });
}

/// The `mwpq1…` address, compact by default.
///
/// The text is 6,287 characters. Showing it inline is what produced an
/// uncontained wall that overflowed the page, so the card leads with a
/// `mwpq10194523…4fc777a801` preview, keeps the copy button beside it, and puts
/// the full text behind a toggle in a bounded scroll area.
fn pq_card(app: &mut App, ui: &mut Ui) {
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(
            RichText::new("Post-Quantum MDW (mwpq1\u{2026})")
                .font(theme::font_medium(15.0))
                .color(theme::ink()),
        );
        ui.add_space(4.0);
        theme::hint(
            ui,
            "The primary MDW address from block 87,000. Value here is spent with lattice keys, \
             so a broken elliptic curve does not touch it. Legacy MDW moves into it through the \
             turnstile: after block 130,200 the legacy pool pays nothing at all.",
        );
        ui.add_space(6.0);
        match app.pq_address.clone() {
            Some(pq) => {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(crate::views::pq::preview(&pq))
                            .monospace()
                            .size(14.0)
                            .color(theme::bright()),
                    );
                    if ui
                        .add(egui::Button::new(RichText::new("Copy PQ Address").strong()))
                        .clicked()
                    {
                        ui.ctx().copy_text(pq.clone());
                        app.pq_notice = "PQ address copied.".into();
                    }
                });
                if let Some(b) = app.pq_balance.clone() {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Confirmed PQ").color(theme::muted()));
                        ui.label(theme::mono(mdw(b.confirmed)).size(12.0).color(theme::ink()));
                        ui.label(RichText::new(format!("in {} coin(s)", b.coin_count)).size(11.0).color(theme::muted()));
                        if b.migrating > 0 {
                            ui.label(theme::mono(format!("\u{b7} {} migrating", mdw(b.migrating))).size(11.0).color(theme::amber()));
                        }
                    });
                }
                egui::CollapsingHeader::new("Show full address")
                    .id_salt("pq_full_address")
                    .default_open(false)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .max_height(150.0)
                            .id_salt("pq_address_scroll")
                            .show(ui, |ui| {
                                ui.add(
                                    egui::Label::new(RichText::new(&pq).monospace().size(10.0))
                                        .wrap(),
                                );
                            });
                        if ui.button("Copy PQ Address").clicked() {
                            ui.ctx().copy_text(pq.clone());
                            app.pq_notice = "PQ address copied.".into();
                        }
                    });
            }
            None => theme::hint(ui, "Not loaded yet \u{2014} unlock the wallet and reopen this tab."),
        }
        if !app.pq_notice.is_empty() {
            ui.label(RichText::new(app.pq_notice.clone()).size(12.0).color(theme::green()));
        }
    });
}

fn received_list(app: &mut App, ui: &mut Ui) {
    theme::heading(ui, "Received");
    let rows: Vec<_> = app.mwb_history.iter().filter(|h| h.incoming).take(10).cloned().collect();
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if rows.is_empty() {
            theme::hint(ui, "Nothing yet. Share the address above to get paid in MDW.");
            return;
        }
        let explorer = m::mwb_explorer(app);
        egui::Grid::new("mdw_received").num_columns(5).spacing([20.0, 8.0]).striped(true).show(ui, |ui| {
            header(ui, &["Amount", "What", "Where", "When", ""]);
            for h in &rows {
                ui.label(theme::mono(format!("+{}", mdw(h.amount))).size(12.0).color(theme::ink()));
                theme::badge(ui, m::kind_label(&h.kind), theme::muted());
                let status = ui.label(theme::mono(m::status_line(h)).size(11.0).color(theme::muted()));
                if h.full_weight_confirmations.is_some() {
                    status.on_hover_text(m::FULL_WEIGHT_HINT);
                }
                ui.label(RichText::new(if h.time > 0 { ago(h.time) } else { "\u{2014}".into() }).size(11.0).color(theme::muted()));
                m::explorer_button(
                    ui,
                    "explorer",
                    explorer.as_deref().and_then(|e| m::history_page(e, h)),
                    "Open the coin in midwimble's explorer, served by your own node",
                );
                ui.end_row();
            }
        });
    });
}
