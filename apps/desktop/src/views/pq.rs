//! Post-Quantum Midwimble: the wallet's `mwpq1…` address, what the PQ set
//! holds, and the two ways value moves — PQ to PQ, and the one-way sweep out of
//! the legacy pool.
//!
//! The panel is mounted in two places and the split is deliberate. `Send → MDW`
//! gets [`send_panel`]: the PQ transfer form, because from `H_PQ` a legacy MDW
//! payment is refused by consensus and a dead-end notice is not a send screen.
//! `Coins → MDW` gets [`panel`]: the address, the balance and the migration —
//! the sweep every legacy coin has to take, which is not a send and does not
//! belong on the send tab twice.
//!
//! Two things here are not like the legacy screens. A PQ transaction has two
//! slots per side, so a send spends at most **two coins**, and a fee takes one
//! of the two output slots: with `fee = 0` the second output is change back to
//! this wallet, and with a fee above zero it is the fee coin, so no change fits.
//! A balance spread over more than two coins therefore has a ceiling per send —
//! the `Consolidate PQ coins` button merges coins so it rises. And the
//! migration is one-way by construction, so the button asks first and says what
//! it does — every eligible legacy coin, into this address, with no way back.
//!
//! A block may burn at most [`midstate_walletd::migration_cap`] of its own
//! height, so a balance over it cannot go in one block: the wallet packs the
//! coins into bundles of at most that and submits one burn-and-mint pair per
//! bundle, each waiting for its own block. The panel says how many before the
//! button is pressed, from the same split the action performs. A single coin over
//! the cap cannot be packed at all — a legacy output is burned whole and, from
//! `H_PQ`, no legacy change output is allowed, so it cannot be split either — and
//! the panel says that plainly instead of promising bundles the action will
//! refuse.
//!
//! The cap is not one number for all time: it rises at
//! [`midstate_walletd::H_BURN_CAP_RAISE`]. A coin over today's cap and inside the
//! raised one is *waiting*, not stuck, and the panel names the block that changes
//! that; only a coin over the raised cap is stranded.

use std::cell::RefCell;

use eframe::egui::{self, RichText, TextEdit, Ui};

use crate::app::{App, CoinsTab, Tab};
use crate::bridge::Action;
use crate::theme;
use crate::views::mdw;
use midstate_walletd::api::PqTarget;
use midstate_walletd::names::is_name;

/// The form's state lives with the view: it is scratch, not wallet state, and
/// nothing about it survives a restart.
struct Form {
    to: String,
    /// The `mwpq1…` text a `.mds` name's holder gave us, checked against the
    /// name's commitment. A literal address is its own text, so this stays
    /// empty for one.
    address: String,
    amount: String,
    fee: String,
    confirm: bool,
    /// `Max` was pressed and nothing has been typed since.
    ///
    /// The amount is then re-derived from the live balance every frame instead
    /// of being frozen as a string: the panel polls `confirmed` every few
    /// seconds and a scan can move it, which is what left `Send PQ` disabled
    /// over a three-unit difference between a captured string and a fresh
    /// balance.
    max_mode: bool,
}

impl Default for Form {
    fn default() -> Self {
        Form {
            to: String::new(),
            address: String::new(),
            amount: String::new(),
            // Zero by default: a fee above zero takes the second output slot,
            // so a send could not also return change. With a zero fee any
            // single-transaction send can pay the change back.
            fee: "0".to_string(),
            confirm: false,
            max_mode: false,
        }
    }
}

/// The target the form may send to: the checked one, while it is still the
/// destination typed.
///
/// A `.mds` name commits to a PQ address rather than carrying it (the text is
/// 6,287 characters; a record holds 255 bytes), so what is verified is the
/// address text, and the name it was verified *for* is part of that: a check
/// left over from another name can never be sent.
fn checked(form: &Form, target: Option<&PqTarget>) -> Option<PqTarget> {
    let t = target?;
    let typed = form.to.trim();
    if typed.is_empty() || t.address.is_empty() {
        return None;
    }
    let mine = if is_name(typed) {
        t.name == typed.to_ascii_lowercase()
    } else {
        t.name.is_empty() && t.address == typed
    };
    mine.then(|| t.clone())
}

/// Whether Send may run: an amount, and a destination that is either an
/// `mwpq1…` address typed as it is or a name checked against its commitment.
fn send_ready(form: &Form, target: Option<&PqTarget>) -> bool {
    let typed = form.to.trim();
    let amount = mdw::parse_mdw(&form.amount).unwrap_or(0);
    let dest = if is_name(typed) { checked(form, target).is_some() } else { typed.starts_with("mwpq1") };
    amount > 0 && dest
}

/// The fee field as an amount: empty and `0` are free, anything else is MDW.
fn parse_fee(text: &str) -> Result<u64, String> {
    let t = text.trim().replace(',', "");
    if t.is_empty() || t == "0" {
        return Ok(0);
    }
    mdw::parse_mdw(&t)
}

/// A compact PQ address preview: `mwpq10194523…4fc777a801`.
///
/// The address is 6,287 characters, so a card shows its ends and the Receive
/// tab owns the full text. The middle is what carries the key material; the
/// ends are what a human compares.
pub fn preview(address: &str) -> String {
    if address.len() <= 24 {
        return address.to_string();
    }
    format!("{}\u{2026}{}", &address[..11], &address[address.len() - 10..])
}

thread_local! {
    static FORM: RefCell<Form> = RefCell::new(Form::default());
}

// ── Coins → MDW ─────────────────────────────────────────────────────────

/// The panel Coins → MDW mounts: address, balance, and the migration.
pub fn panel(app: &mut App, ui: &mut Ui) {
    theme::heading(ui, "Post-Quantum Midwimble");
    address_card(app, ui);
    ui.add_space(8.0);
    balance_line(app, ui, false);
    ui.add_space(12.0);
    migration_panel(app, ui);
    ui.add_space(6.0);
    theme::hint(ui, "Send PQ MDW from the Send tab, MDW asset.");
    notice(app, ui);
}

/// The panel Send → MDW mounts: the PQ transfer form, and where a remaining
/// legacy balance can be migrated.
pub fn send_panel(app: &mut App, ui: &mut Ui) {
    theme::heading(ui, "Send PQ MDW");
    balance_line(app, ui, true);
    ui.add_space(8.0);
    send_form(app, ui);
    ui.add_space(12.0);
    migration_notice(app, ui);
    notice(app, ui);
}

fn notice(app: &mut App, ui: &mut Ui) {
    if !app.pq_notice.is_empty() {
        ui.add_space(6.0);
        ui.label(RichText::new(app.pq_notice.clone()).color(egui::Color32::from_rgb(0x2F, 0x8F, 0x5E)));
    }
    if !app.error.is_empty() {
        ui.label(RichText::new(app.error.clone()).color(theme::red()).size(12.0));
    }
}

fn address_card(app: &mut App, ui: &mut Ui) {
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.label(RichText::new("Your mwpq1\u{2026} address").font(theme::font_medium(14.0)).color(theme::ink()));
        match app.pq_address.clone() {
            Some(address) => {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(preview(&address))
                            .monospace()
                            .size(12.0)
                            .color(theme::bright()),
                    );
                    if ui.button("Copy PQ Address").clicked() {
                        ui.ctx().copy_text(address.clone());
                        app.pq_notice = "PQ address copied.".into();
                    }
                });
                theme::hint(ui, "The full address is on Receive \u{2192} MDW (it is 6,287 characters).");
            }
            None => theme::hint(ui, "No PQ address yet \u{2014} unlock the wallet and reopen this tab."),
        }
    });
}

/// The PQ half's balance, in one strip. `prominent` is the Send tab, where the
/// confirmed figure is what a transfer spends.
fn balance_line(app: &mut App, ui: &mut Ui, prominent: bool) {
    let Some(b) = app.pq_balance.clone() else {
        theme::panel_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            theme::hint(ui, "PQ balance not loaded yet.");
        });
        return;
    };
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        if prominent {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Confirmed PQ").strong());
                ui.label(RichText::new(mdw::mdw(b.confirmed)).size(16.0).color(theme::ink()));
                ui.label(
                    RichText::new(format!("in {} coin(s)", b.coin_count))
                        .color(ui.visuals().weak_text_color()),
                );
            });
        } else {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Confirmed PQ").strong());
                ui.label(mdw::mdw(b.confirmed));
                ui.label(
                    RichText::new(format!("in {} coin(s)", b.coin_count))
                        .color(ui.visuals().weak_text_color()),
                );
            });
        }
        // A LACT+ transaction spends at most two coins, so a balance spread
        // over more has a lower ceiling per send than its total. Say both, and
        // offer the one action that raises the ceiling.
        if b.coin_count > 2 {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "One transaction can spend at most {} \u{2014} the two largest of these \
                         coins. Consolidate to merge them.",
                        mdw::mdw(b.max_single_send)
                    ))
                    .size(11.5)
                    .color(theme::muted()),
                );
                if ui
                    .add_enabled(
                        !app.busy,
                        egui::Button::new(RichText::new("Consolidate PQ coins").size(11.0)),
                    )
                    .on_hover_text(
                        "Merges coins two at a time \u{2014} four merges per round, no fee \u{2014} \
                         paying the merged coins back to this address. Each round halves the coin \
                         count, and the merged coins arrive in the next block. Press again for the \
                         next round.",
                    )
                    .clicked()
                {
                    app.busy = true;
                    app.error.clear();
                    app.go(&ui.ctx().clone(), Action::PqConsolidate);
                }
            });
        }
        ui.horizontal(|ui| {
            if b.pending_out > 0 {
                ui.label(RichText::new("Pending out").color(ui.visuals().weak_text_color()));
                ui.label(mdw::mdw(b.pending_out));
            }
            if b.migrating > 0 {
                ui.label(RichText::new("Migrating").color(ui.visuals().weak_text_color()));
                ui.label(mdw::mdw(b.migrating));
            }
            ui.label(RichText::new("Pool").color(ui.visuals().weak_text_color()));
            ui.label(format!("{}", b.mempool_txs));
            ui.label(RichText::new("Scanned").color(ui.visuals().weak_text_color()));
            let caught = b.scanned_height >= b.tip;
            ui.label(
                RichText::new(format!("{} / {}", theme::units(b.scanned_height), theme::units(b.tip)))
                    .color(if caught { theme::ink() } else { theme::amber() }),
            );
            if !caught {
                ui.label(RichText::new("finding your PQ coins\u{2026}").size(11.0).color(theme::amber()));
            }
        });
        if let Some(e) = &b.error {
            ui.label(RichText::new(format!("PQ set out of step: {e}")).color(theme::red()));
        }
    });
}

fn send_form(app: &mut App, ui: &mut Ui) {
    let (confirmed, coin_count, ceiling) = match app.pq_balance.as_ref() {
        Some(b) => (b.confirmed, b.coin_count, b.max_single_send),
        None => (0, 0, 0),
    };
    let mut form = FORM.with(|f| std::mem::take(&mut *f.borrow_mut()));
    let named = is_name(form.to.trim());
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label("To");
            ui.add(
                TextEdit::singleline(&mut form.to)
                    .hint_text("mwpq1\u{2026} or a name.mds")
                    .desired_width(460.0),
            );
            if named {
                if ui
                    .add_enabled(!app.busy, egui::Button::new("Check"))
                    .on_hover_text("Resolve the name and check the address below against it")
                    .clicked()
                {
                    app.busy = true;
                    app.error.clear();
                    app.pq_target = None;
                    app.go(
                        &ui.ctx().clone(),
                        Action::PqResolve {
                            to: form.to.trim().to_string(),
                            address: form.address.trim().to_string(),
                        },
                    );
                }
            }
        });
        if named {
            // A name carries a commitment, not the address: the text is 6,287
            // characters and a record holds 255 bytes. So the payer pastes what
            // its holder gave it, and the name is what makes the address
            // trustworthy.
            ui.horizontal(|ui| {
                ui.label("Its address");
                ui.add(
                    TextEdit::singleline(&mut form.address)
                        .hint_text("the mwpq1\u{2026} address its holder gave you")
                        .desired_width(460.0),
                );
            });
            theme::hint(
                ui,
                "A .mds name publishes a commitment to its PQ address, not the address itself: what \
                 you paste here is checked against the name before anything is signed.",
            );
        }
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("Amount");
            let typed = ui.add(TextEdit::singleline(&mut form.amount).desired_width(160.0));
            if typed.changed() {
                // Typing takes over from `Max`: the field is the user's now.
                form.max_mode = false;
            }
            ui.label("Fee");
            ui.add(TextEdit::singleline(&mut form.fee).desired_width(100.0));
            let fee_parses = parse_fee(&form.fee).is_ok();
            if ui
                .add_enabled(
                    ceiling > 0 && fee_parses && !app.busy,
                    egui::Button::new(RichText::new("Max").size(11.0)),
                )
                .on_hover_text(
                    "The largest single-transaction send: your two largest coins, less the fee. \
                     Anything above that needs the coins merged first \u{2014} press Consolidate.",
                )
                .clicked()
            {
                form.max_mode = true;
            }
        });
        // `Max` tracks the live balance instead of freezing a string. The panel
        // polls `confirmed` every few seconds, and a value captured at click
        // time goes stale the moment a scan finds a coin \u2014 which is the
        // three-unit mismatch that used to leave `Send PQ` disabled.
        let fee = parse_fee(&form.fee);
        if form.max_mode {
            match &fee {
                Ok(fee_now) => form.amount = mdw::plain(ceiling.saturating_sub(*fee_now)),
                Err(_) => form.max_mode = false,
            }
        }
        let amount = mdw::parse_mdw(&form.amount).unwrap_or(0);
        let fee_ok = fee.is_ok();
        let fee_val = fee.clone().unwrap_or(0);
        let needed = amount.checked_add(fee_val);
        // What the wallet can build in one transaction: the payment plus the
        // fee must fit in the two largest coins.
        let fits = needed.is_some_and(|n| amount > 0 && n <= ceiling);
        match (&fee, needed) {
            (Err(e), _) if !e.is_empty() => {
                ui.label(RichText::new(e).size(12.0).color(theme::amber()));
            }
            (Ok(_), Some(n)) if amount > 0 && n > ceiling => {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "One transaction can spend at most {} \u{2014} your two largest coins. \
                             {} plus the fee is {}.",
                            mdw::mdw(ceiling),
                            mdw::mdw(amount),
                            mdw::mdw(n)
                        ))
                        .size(12.0)
                        .color(theme::amber()),
                    );
                    if coin_count > 2
                        && ui
                            .add_enabled(
                                !app.busy,
                                egui::Button::new(RichText::new("Consolidate").size(11.0)),
                            )
                            .clicked()
                    {
                        app.busy = true;
                        app.error.clear();
                        app.go(&ui.ctx().clone(), Action::PqConsolidate);
                    }
                });
            }
            _ => {}
        }
        if fee_val > 0 && amount > 0 && needed.is_some_and(|n| n < confirmed) {
            theme::hint(
                ui,
                "A fee above 0 takes the second output slot, so a transfer that pays a fee cannot \
                 also return change. Set the fee to 0 to get the difference back in the same \
                 transaction.",
            );
        }
        theme::hint(
            ui,
            "Fee is in MDW; 0 is the default, and it lets any single-transaction send pay the \
             change back to you. A PQ transfer signs with the ML-DSA key and one block takes it.",
        );
        if named {
            match checked(&form, app.pq_target.as_ref()) {
                Some(t) => {
                    ui.label(
                        RichText::new(format!("Verified against {}: paying", t.name))
                            .size(12.0)
                            .color(egui::Color32::from_rgb(0x2F, 0x8F, 0x5E)),
                    );
                    let mut shown = t.address.clone();
                    ui.add(
                        TextEdit::singleline(&mut shown)
                            .desired_width(f32::INFINITY)
                            .font(egui::TextStyle::Monospace),
                    );
                    ui.label(
                        RichText::new(format!("mdw-pq commitment {}", theme::short_hex(&t.commitment, 16)))
                            .monospace()
                            .size(10.5)
                            .color(ui.visuals().weak_text_color()),
                    );
                }
                None => {
                    theme::hint(ui, "Not checked yet: paste its PQ address and press Check.");
                }
            }
        }
        if !form.amount.trim().is_empty() && mdw::parse_mdw(&form.amount).is_err() {
            ui.label(RichText::new("Amount is not an MDW number.").color(theme::red()));
        }
        ui.add_space(8.0);
        let ready = send_ready(&form, app.pq_target.as_ref()) && fits && fee_ok && !app.busy;
        theme::right_aligned(ui, |ui| {
            let label = if app.busy { "Sending\u{2026}" } else { "Send PQ" };
            if ui.add_enabled(ready, egui::Button::new(RichText::new(label).strong())).clicked() {
                // A name sends to the address that was checked against it, never
                // to the text in the box; a literal address is sent as typed.
                let to = match checked(&form, app.pq_target.as_ref()) {
                    Some(t) => t.address,
                    None => form.to.trim().to_string(),
                };
                app.go(&ui.ctx().clone(), Action::PqSend { to, amount, fee: fee_val });
            }
        });
    });
    FORM.with(|f| *f.borrow_mut() = form);
}

// ── Migration ───────────────────────────────────────────────────────────

/// The legacy balance a migration would sweep, as the account's own view now
/// reports it: what the bundles move, and what no bundle can.
struct Sweep {
    total: u64,
    bundles: usize,
    stuck: u64,
    stuck_coins: usize,
    waiting: u64,
    waiting_coins: usize,
    cap: u64,
    cap_next: u64,
    spendable: u64,
}

fn sweep(app: &App) -> Sweep {
    let a = app.mwb_account.clone().unwrap_or_default();
    Sweep {
        total: a.migrate_total,
        bundles: a.migrate_bundles,
        stuck: a.stuck,
        stuck_coins: a.stuck_coins,
        waiting: a.waiting,
        waiting_coins: a.waiting_coins,
        // Both caps come from the account's own view, which derives them from
        // the node's height. There is no 100 MDW fallback: a stale constant is
        // what made the panel report a coin as stranded on the block that
        // migrates it.
        cap: a.migration_cap,
        cap_next: a.migration_cap_next,
        spendable: a.spendable,
    }
}

/// What is waiting, and the block that stops it waiting.
fn waiting_explanation(s: &Sweep) -> String {
    format!(
        "{} coin(s) holding {} are waiting for block {}: a block burns at most {} today, and a \
         legacy output is burned whole with no change, so a coin over the cap cannot be split. At \
         block {} the cap rises to {} and the migration moves them.",
        s.waiting_coins,
        mdw::mdw(s.waiting),
        theme::units(midstate_walletd::H_BURN_CAP_RAISE),
        mdw::mdw(s.cap),
        theme::units(midstate_walletd::H_BURN_CAP_RAISE),
        mdw::mdw(s.cap_next)
    )
}

/// What no height can move: over the cap the raise brings.
fn stuck_explanation(s: &Sweep) -> String {
    format!(
        "{} coin(s) holding {} cannot be migrated at any height. A legacy output is burned whole, \
         the cap reaches {} at block {}, and since block {} a legacy transaction may not keep \
         change \u{2014} so a single coin over the raised cap cannot be split either. It stays in \
         the legacy pool until the pool seals at 130,200.",
        s.stuck_coins,
        mdw::mdw(s.stuck),
        if s.cap_next > 0 { mdw::mdw(s.cap_next) } else { mdw::mdw(s.cap) },
        theme::units(midstate_walletd::H_BURN_CAP_RAISE),
        theme::units(midstate_walletd::mwb_trade::MW_PQ_FROM)
    )
}

/// The full migration panel, on Coins → MDW.
fn migration_panel(app: &mut App, ui: &mut Ui) {
    let s = sweep(app);
    let mut form = FORM.with(|f| std::mem::take(&mut *f.borrow_mut()));
    theme::heading(ui, "Migrate to Post-Quantum");
    ui.label(
        RichText::new(
            "Sweeps every spendable legacy MDW coin into the address above. One-way: there is no \
             path back, and no legacy change is kept.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
    if s.waiting_coins > 0 {
        ui.add_space(4.0);
        ui.label(RichText::new(waiting_explanation(&s)).size(12.0).color(theme::muted()));
    }
    if s.stuck_coins > 0 {
        ui.add_space(4.0);
        ui.label(RichText::new(stuck_explanation(&s)).size(12.0).color(theme::amber()));
    }
    ui.add_space(4.0);
    if s.spendable == 0 {
        ui.label(RichText::new("No spendable legacy coins to migrate.").color(ui.visuals().weak_text_color()));
    } else if s.total == 0 {
        // Every spendable coin is over the cap in force now: either the raise
        // moves them (waiting) or nothing does (stranded), and which one it is
        // is the difference between "come back at block 105,000" and "this can
        // never move".
        let (text, colour) = if s.stuck_coins == 0 {
            (
                format!(
                    "Nothing can be migrated yet: every spendable legacy coin is over one block's \
                     burn cap of {}, and the raise at block {} is what moves them.",
                    mdw::mdw(s.cap),
                    theme::units(midstate_walletd::H_BURN_CAP_RAISE)
                ),
                theme::muted(),
            )
        } else {
            (
                "Nothing can be migrated: every spendable legacy coin is over the cap the raise                  brings."
                    .to_string(),
                theme::amber(),
            )
        };
        ui.label(RichText::new(text).size(12.5).color(colour));
    } else if !form.confirm {
        let label = if s.bundles > 1 {
            format!("Migrate {} in {} bundles \u{2026}", mdw::mdw(s.total), s.bundles)
        } else {
            format!("Migrate {} \u{2026}", mdw::mdw(s.total))
        };
        if ui.button(label).clicked() {
            form.confirm = true;
        }
        if s.stuck_coins > 0 {
            theme::hint(ui, "The stranded coins named above stay behind; the rest moves.");
        } else if s.waiting_coins > 0 {
            theme::hint(ui, "The waiting coins named above stay behind until the cap rises.");
        }
    } else {
        ui.label(
            RichText::new(if s.bundles > 1 {
                format!(
                    "This moves {} into the PQ set in {} bundles, one per block. It cannot be undone.",
                    mdw::mdw(s.total),
                    s.bundles
                )
            } else {
                format!("This moves {} into the PQ set. It cannot be undone.", mdw::mdw(s.total))
            })
            .color(theme::red()),
        );
        ui.horizontal(|ui| {
            if ui.button("Yes, migrate").clicked() {
                app.go(&ui.ctx().clone(), Action::PqMigrate);
                form.confirm = false;
            }
            if ui.button("Cancel").clicked() {
                form.confirm = false;
            }
        });
    }
    FORM.with(|f| *f.borrow_mut() = form);
}

/// The compact migration notice, on Send → MDW: a remaining legacy balance and
/// a link to the one place that can move it.
fn migration_notice(app: &mut App, ui: &mut Ui) {
    let s = sweep(app);
    if s.spendable == 0 {
        return;
    }
    theme::panel_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new("Legacy MDW remains").color(theme::muted()));
            ui.label(RichText::new(mdw::mdw(s.spendable)).strong().color(theme::ink()));
            if s.stuck > 0 {
                ui.label(
                    RichText::new(format!("({} stranded over the raised cap)", mdw::mdw(s.stuck)))
                        .color(theme::amber()),
                );
            } else if s.waiting > 0 {
                ui.label(
                    RichText::new(format!(
                        "({} waiting for block {})",
                        mdw::mdw(s.waiting),
                        theme::units(midstate_walletd::H_BURN_CAP_RAISE)
                    ))
                    .color(theme::muted()),
                );
            }
        });
        theme::hint(
            ui,
            "Legacy MDW cannot be paid out after block 87,000; it can only be migrated into the PQ \
             set. The migration is on Coins \u{2192} MDW.",
        );
        if ui.button("Migrate legacy MDW \u{2192}").clicked() {
            app.tab = Tab::Coins;
            app.coins_tab = CoinsTab::Mdw;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(to: &str, amount: &str) -> Form {
        Form { to: to.into(), amount: amount.into(), ..Form::default() }
    }

    fn checked_target(address: &str, name: &str) -> PqTarget {
        PqTarget { address: address.into(), name: name.into(), commitment: "ab".repeat(32) }
    }

    /// An address typed as it is needs no check: there is nothing to check it
    /// against. Anything that is not an `mwpq1…` address is not a PQ payment.
    #[test]
    fn a_literal_pq_address_sends_as_typed() {
        assert!(send_ready(&form("mwpq1abc", "5"), None));
        assert!(!send_ready(&form("mwpq1abc", "0"), None), "no amount");
        assert!(!send_ready(&form("mw1qlegacy", "5"), None), "a legacy MDW address");
        assert!(!send_ready(&form("nick.mds", "5"), None), "a name is never sent unchecked");
    }

    /// A name sends the address that was checked against it — and only while
    /// the box still names that name, so a check cannot carry over to another
    /// recipient.
    #[test]
    fn a_name_sends_the_address_checked_against_it() {
        let t = checked_target("mwpq1deadbeef", "nick.mds");
        let f = form("nick.mds", "5");
        assert!(send_ready(&f, Some(&t)));
        assert_eq!(checked(&f, Some(&t)).unwrap().address, "mwpq1deadbeef");
        // Case and padding do not make it a different name.
        assert!(send_ready(&form("  Nick.MDS ", "5"), Some(&t)));
        // Another name's check, or an address typed with a check left over.
        let stale = checked_target("mwpq1deadbeef", "someone-else.mds");
        assert!(!send_ready(&f, Some(&stale)));
        assert!(checked(&f, Some(&stale)).is_none());
        // A literal address is ready on its own; a check left over from a name
        // does not get in its way.
        assert!(send_ready(&form("mwpq1deadbeef", "5"), Some(&t)));
        // A name with no address yet (the check did not run) is not sendable.
        let empty = checked_target("", "nick.mds");
        assert!(!send_ready(&f, Some(&empty)));
    }

    /// The fee is an MDW amount; empty and zero are free rather than "not a
    /// number", which is what a bare parser would say.
    #[test]
    fn the_fee_parses_as_mdw_and_zero_is_free() {
        assert_eq!(parse_fee(""), Ok(0));
        assert_eq!(parse_fee("0"), Ok(0));
        assert_eq!(parse_fee("0.00000001"), Ok(1));
        assert_eq!(parse_fee("1,000.5"), Ok(100_050_000_000), "a comma is a thousands separator");
        assert!(parse_fee("0.000000001").is_err(), "nine decimals");
    }

    /// The fee starts at zero, so the first send of a spread balance can pay
    /// its change back instead of needing an exact match.
    #[test]
    fn the_fee_defaults_to_zero() {
        let f = Form::default();
        assert_eq!(parse_fee(&f.fee), Ok(0));
        assert!(!f.max_mode, "Max starts off");
    }

    /// `Max` fills in the single-transaction ceiling, not the balance, and the
    /// arithmetic is exact at all eight decimals.
    #[test]
    fn max_fills_the_ceiling_at_eight_decimals() {
        // 437.93844743 MDW spread over 140 coins; the two largest hold 400 MDW.
        let confirmed = 43_793_844_743u64;
        let ceiling = 40_000_000_000u64;
        let fee = 10_000_000u64; // 0.1 MDW
        let max = ceiling - fee;
        assert_eq!(mdw::plain(max), "399.9");
        assert_eq!(mdw::parse_mdw(&mdw::plain(max)), Ok(max), "exact round trip");
        assert!(ceiling < confirmed, "a spread balance has a lower ceiling");

        // The regression that disabled `Send PQ`: a 7-decimal string is three
        // base units short of the same number.
        let short = 43_783_844_740u64;
        assert_eq!(mdw::plain(short), "437.8384474");
        assert_eq!(confirmed - fee - short, 3);
        assert_ne!(mdw::parse_mdw(&mdw::plain(short)), Ok(confirmed - fee));
    }

    /// The preview keeps both ends of a 6,287-character address and never
    /// prints the middle.
    #[test]
    fn a_pq_address_previews_to_its_ends() {
        let address = format!("mwpq1{}", "0123456789abcdef".repeat(392).chars().take(6_282).collect::<String>());
        let p = preview(&address);
        assert!(p.len() < 30, "{p}");
        assert!(p.starts_with("mwpq1012345"));
        assert!(p.ends_with(&address[address.len() - 10..]));
        assert!(p.contains('\u{2026}'));
        assert_eq!(preview("mwpq1short"), "mwpq1short");
    }
}
