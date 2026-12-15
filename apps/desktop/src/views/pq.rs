//! Post-Quantum Midwimble: the wallet's `mwpq1…` address, what the PQ set
//! holds, and the two ways value moves — PQ to PQ, and the one-way sweep out of
//! the legacy pool.
//!
//! Two things here are not like the legacy screens and are deliberate. A PQ
//! transfer has two output slots, so a payment is either the whole balance or it
//! is refused with a reason rather than quietly losing the change. And the
//! migration is one-way by construction, so the button asks first and says what
//! it does — every spendable legacy coin, into this address, with no way back.
//!
//! A block may burn at most [`midstate_walletd::MIGRATION_CAP`], so a balance
//! over it cannot go in one block: the wallet packs the coins into bundles of
//! at most that and submits one burn-and-mint pair per bundle, each waiting for
//! its own block. The panel says how many before the button is pressed and how
//! many went out after.

use std::cell::RefCell;

use eframe::egui::{self, RichText, TextEdit, Ui};

use crate::app::App;
use crate::bridge::Action;
use crate::theme;
use crate::views::mdw;
use midstate_walletd::api::PqTarget;
use midstate_walletd::names::is_name;

/// The form's state lives with the view: it is scratch, not wallet state, and
/// nothing about it survives a restart.
#[derive(Default)]
struct Form {
    to: String,
    /// The `mwpq1…` text a `.mds` name's holder gave us, checked against the
    /// name's commitment. A literal address is its own text, so this stays
    /// empty for one.
    address: String,
    amount: String,
    fee: String,
    confirm: bool,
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
    let amount = form.amount.trim().parse::<u64>().unwrap_or(0);
    let dest = if is_name(typed) { checked(form, target).is_some() } else { typed.starts_with("mwpq1") };
    amount > 0 && dest
}

thread_local! {
    static FORM: RefCell<Form> = RefCell::new(Form::default());
}

/// The panel, wherever it is placed.
pub fn panel(app: &mut App, ui: &mut Ui) {
    let ctx = ui.ctx().clone();
    theme::heading(ui, "Post-Quantum Midwimble");

    // ── Receive ─────────────────────────────────────────────────────────
    ui.label(
        RichText::new(
            "Payments to this address arrive in the PQ set, spendable only by this \
             wallet's ML-DSA key.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
    ui.add_space(6.0);
    match app.pq_address.clone() {
        Some(address) => {
            ui.horizontal(|ui| {
                let mut shown = address.clone();
                ui.add(
                    TextEdit::singleline(&mut shown)
                        .desired_width(f32::INFINITY)
                        .font(egui::TextStyle::Monospace),
                );
                if ui.button("Copy").clicked() {
                    ctx.copy_text(address.clone());
                    app.pq_notice = "Address copied.".into();
                }
            });
        }
        None => {
            ui.label(RichText::new("No PQ address yet — unlock the wallet.").color(ui.visuals().weak_text_color()));
        }
    }

    ui.add_space(12.0);

    // ── Balance ─────────────────────────────────────────────────────────
    match app.pq_balance.clone() {
        Some(b) => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Confirmed PQ").strong());
                ui.label(mdw::mdw(b.confirmed));
                ui.label(RichText::new(format!("in {} coin(s)", b.coin_count)).color(ui.visuals().weak_text_color()));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Pending").color(ui.visuals().weak_text_color()));
                ui.label(format!("{} tx", b.pending_txs));
                ui.label(RichText::new("Pool").color(ui.visuals().weak_text_color()));
                ui.label(format!("{}", b.mempool_txs));
                ui.label(RichText::new("Scanned").color(ui.visuals().weak_text_color()));
                ui.label(format!("{} / {}", b.scanned_height, b.tip));
            });
            if let Some(e) = &b.error {
                ui.label(RichText::new(format!("PQ set out of step: {e}")).color(egui::Color32::from_rgb(0xE0, 0x6C, 0x6C)));
            }
        }
        None => {
            ui.label(RichText::new("PQ balance not loaded yet.").color(ui.visuals().weak_text_color()));
        }
    }

    ui.add_space(12.0);

    // ── Send ────────────────────────────────────────────────────────────
    theme::heading(ui, "Send PQ");
    let mut form = FORM.with(|f| std::mem::take(&mut *f.borrow_mut()));
    let named = is_name(form.to.trim());
    ui.horizontal(|ui| {
        ui.label("To");
        ui.add(
            TextEdit::singleline(&mut form.to)
                .hint_text("mwpq1… or a name.mds")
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
                    &ctx,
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
        // characters and a record holds 255 bytes. So the payer pastes what its
        // holder gave it, and the name is what makes the address trustworthy.
        ui.horizontal(|ui| {
            ui.label("Its address");
            ui.add(
                TextEdit::singleline(&mut form.address)
                    .hint_text("the mwpq1… address its holder gave you")
                    .desired_width(460.0),
            );
        });
        theme::hint(
            ui,
            "A .mds name publishes a commitment to its PQ address, not the address itself: what \
             you paste here is checked against the name before anything is signed.",
        );
    }
    ui.horizontal(|ui| {
        ui.label("Amount");
        ui.add(TextEdit::singleline(&mut form.amount).desired_width(160.0));
        ui.label("Fee");
        ui.add(TextEdit::singleline(&mut form.fee).desired_width(100.0));
        let amount = form.amount.trim().parse::<u64>().unwrap_or(0);
        let fee = form.fee.trim().parse::<u64>().unwrap_or(0);
        let ready = send_ready(&form, app.pq_target.as_ref());
        if ui
            .add_enabled(ready, egui::Button::new("Send"))
            .on_hover_text(
                "A PQ transfer has two output slots: it must spend the whole balance.",
            )
            .clicked()
        {
            // A name sends to the address that was checked against it, never to
            // the text in the box; a literal address is sent as typed.
            let to = match checked(&form, app.pq_target.as_ref()) {
                Some(t) => t.address,
                None => form.to.trim().to_string(),
            };
            app.go(&ctx, Action::PqSend { to, amount, fee });
        }
    });
    if named {
        match checked(&form, app.pq_target.as_ref()) {
            Some(t) => {
                ui.label(
                    RichText::new(format!("Verified against {}: paying", t.name))
                        .size(12.0)
                        .color(egui::Color32::from_rgb(0x5C, 0xC9, 0x8A)),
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
    if !form.amount.trim().is_empty() && form.amount.trim().parse::<u64>().is_err() {
        ui.label(RichText::new("Amount is not a number.").color(egui::Color32::from_rgb(0xE0, 0x6C, 0x6C)));
    }
    if !app.error.is_empty() {
        ui.label(RichText::new(app.error.clone()).color(egui::Color32::from_rgb(0xE0, 0x6C, 0x6C)).size(12.0));
    }

    ui.add_space(12.0);

    // ── Migrate ─────────────────────────────────────────────────────────
    theme::heading(ui, "Migrate to Post-Quantum");
    // What a migration would sweep is the MDW account's spendable balance — the
    // legacy pool this wallet holds — not the Midstate balance beside it and not
    // gMDS units. `mdw::mdw` prints it the way every MDW field does.
    let spendable = app
        .mwb_account
        .as_ref()
        .map(|a| a.spendable)
        .unwrap_or(0);
    ui.label(
        RichText::new(
            "Sweeps every spendable legacy MDW coin into the address above. One-way: \
             there is no path back, and no legacy change is kept.",
        )
        .small()
        .color(ui.visuals().weak_text_color()),
    );
    // A burn keeps no change and a block burns at most the cap, so the number
    // of bundles is fixed by the coins, not by choice: at least one per cap's
    // worth, and more when whole coins do not pack exactly.
    let cap = midstate_walletd::MIGRATION_CAP;
    let least_bundles = if cap == 0 { 1 } else { spendable.div_ceil(cap) };
    let many = spendable > cap;
    if many {
        ui.label(
            RichText::new(format!(
                "Over one block's limit of {}: this goes out as at least {} bundles, one per \
                 block, each with its own burn and mint.",
                mdw::mdw(cap),
                least_bundles
            ))
            .small()
            .color(ui.visuals().weak_text_color()),
        );
    }
    ui.add_space(4.0);
    if spendable == 0 {
        ui.label(
            RichText::new("No spendable legacy coins to migrate.").color(ui.visuals().weak_text_color()),
        );
    } else if !form.confirm {
        let label = if many {
            format!("Migrate {} in {} bundles …", mdw::mdw(spendable), least_bundles)
        } else {
            format!("Migrate {} …", mdw::mdw(spendable))
        };
        if ui.button(label).clicked() {
            form.confirm = true;
        }
    } else {
        ui.label(
            RichText::new(if many {
                format!(
                    "This moves {} into the PQ set in at least {} bundles, one per block. It \
                     cannot be undone.",
                    mdw::mdw(spendable),
                    least_bundles
                )
            } else {
                format!("This moves {} into the PQ set. It cannot be undone.", mdw::mdw(spendable))
            })
            .color(egui::Color32::from_rgb(0xE0, 0x6C, 0x6C)),
        );
        ui.horizontal(|ui| {
            if ui.button("Yes, migrate").clicked() {
                app.go(&ctx, Action::PqMigrate);
                form.confirm = false;
            }
            if ui.button("Cancel").clicked() {
                form.confirm = false;
            }
        });
    }

    if !app.pq_notice.is_empty() {
        ui.add_space(10.0);
        ui.label(RichText::new(app.pq_notice.clone()).color(egui::Color32::from_rgb(0x5C, 0xC9, 0x8A)));
    }

    FORM.with(|f| *f.borrow_mut() = form);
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
}
