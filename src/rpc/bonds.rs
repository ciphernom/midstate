//! Bonded proof of work over HTTP (`core::bonds`, `core::bonded_pow`).
//!
//! * `GET /bond_params`: the activation heights, quota price, floor and
//!   royalty for the next block.
//! * `GET /bonds`: every registered bond, with its quota use.
//! * `GET /bond_queue`: the registrations and delegations waiting for a
//!   block.
//! * `GET /bond/:id`: one bond by coin id, registered or queued.
//! * `GET /bond_block/:height`: one block's seal, bond operations and
//!   subsidy, royalty outputs included (the explorer's block pages).
//! * `GET /legacy_bond/:id`: a coin's entry on the legacy list, for wallets
//!   that name a royalty address when they register it.
//! * `POST /bond/submit`: queue and relay a registration or delegation (the
//!   `BondTx` JSON that `wallet bond-register` and `wallet bond-delegate`
//!   build).

use crate::core::bonded_pow as bp;
use crate::core::bonds::{BondRecord, BondState, BondTx};
use crate::core::types::{block_reward, Transaction};
use crate::node::NodeHandle;
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Value};

type AppState = NodeHandle;

fn error(code: StatusCode, e: impl std::fmt::Display) -> Response {
    (code, Json(json!({ "error": e.to_string() }))).into_response()
}

fn opt_hex(x: &Option<[u8; 32]>) -> Value {
    x.map_or(Value::Null, |v| Value::String(hex::encode(v)))
}

fn record_json(bonds: &BondState, height: u64, id: &[u8; 32], r: &BondRecord) -> Value {
    let used = bonds.count(id);
    let price = bp::quota_price(height);
    let listed = bp::LEGACY_BONDS.binary_search_by(|b| b.coin_id.cmp(id)).is_ok();
    json!({
        "bond_id": hex::encode(id),
        "value": r.value,
        "owner": hex::encode(r.owner),
        "eligible_from": r.eligible_from,
        "eligible_until": r.eligible_until,
        "mining_root": opt_hex(&r.mining_root),
        "delegate_until": r.delegate_until,
        "delegate_seq": r.delegate_seq,
        "payout": opt_hex(&r.payout),
        "legacy": listed,
        "can_mine": r.can_mine(height),
        // Blocks among the last WINDOW - 1, and what full subsidy covers.
        "window_blocks": used,
        "capacity": r.value / price.max(1),
        "within_quota_next": (used + 1).saturating_mul(price) <= r.value,
    })
}

/// A bond operation or seal for people: hex for bytes, the bond id worked
/// out for a registration, and signature sizes instead of signatures.
fn op_json(op: &BondTx) -> Value {
    match op {
        BondTx::Register { opening, mining_root, delegate_until, payout, owner_sig } => {
            let id = opening.coin_id();
            json!({
                "kind": "register",
                "bond_id": hex::encode(id),
                "value": opening.value,
                "unlock_height": opening.unlock_height,
                "identifier": hex::encode(opening.identifier),
                "owner": hex::encode(opening.owner_pk),
                "address": hex::encode(opening.address()),
                "mining_root": opt_hex(mining_root),
                "delegate_until": delegate_until,
                "payout": opt_hex(payout),
                "legacy": bp::LEGACY_BONDS.binary_search_by(|b| b.coin_id.cmp(&id)).is_ok(),
                "signature_bytes": owner_sig.len(),
            })
        }
        BondTx::Delegate { bond_id, seq, mining_root, delegate_until, owner_sig } => json!({
            "kind": "delegate",
            "bond_id": hex::encode(bond_id),
            "seq": seq,
            "mining_root": opt_hex(mining_root),
            "delegate_until": delegate_until,
            "signature_bytes": owner_sig.len(),
        }),
        BondTx::Seal { mine, root, sig } => json!({
            "kind": "seal",
            "bond_id": mine.map(|m| hex::encode(m.bond_id)),
            "delegate_seq": mine.map(|m| m.delegate_seq),
            "root": hex::encode(root),
            "signature_bytes": sig.len(),
        }),
    }
}

/// `GET /bond_params`
pub async fn get_bond_params(State(node): State<AppState>) -> Json<Value> {
    let state = node.get_state().await;
    let h = state.height;
    let scheduled = block_reward(h);
    let owed = bp::royalty_owed(h, bp::LEGACY_BONDS).map(|j| hex::encode(bp::LEGACY_BONDS[j].coin_id));
    let legacy_value: u128 = bp::LEGACY_BONDS.iter().map(|b| b.value as u128).sum();
    Json(json!({
        "height": h,
        "register_height": bp::REGISTER_HEIGHT,
        "taper_height": bp::TAPER_HEIGHT,
        "full_height": bp::FULL_HEIGHT,
        "phi_ramp_end": bp::TAPER_HEIGHT + bp::PHI_RAMP,
        "window": bp::WINDOW,
        "margin": bp::MARGIN,
        "q_min": bp::Q_MIN,
        "phi_ppm": bp::phi_ppm(h),
        "quota_price": bp::quota_price(h),
        "min_bond_value": bp::min_bond_value(h),
        "scheduled_reward": scheduled,
        "unbonded_reward": bp::split(h, scheduled, None).map(|s| s.miner).unwrap_or(0),
        "royalty_from": bp::ROYALTY_FROM,
        "royalty_shift": bp::ROYALTY_SHIFT,
        "royalty_owed_to": owed,
        "legacy_bonds": bp::LEGACY_BONDS.len(),
        "legacy_value": legacy_value.to_string(),
        "registered": state.bonds.records.len(),
        "never_issued": state.bonds.never_issued.to_string(),
        "mining_root": node.mining_root().await.map(hex::encode),
    }))
}

/// `GET /bonds`
pub async fn get_bonds(State(node): State<AppState>) -> Json<Value> {
    let state = node.get_state().await;
    let h = state.height;
    let records: Vec<Value> = state.bonds.records.iter().map(|(id, r)| record_json(&state.bonds, h, id, r)).collect();
    let queued = node.bond_ops().await.len();
    Json(json!({
        "height": h,
        "quota_price": bp::quota_price(h),
        "count": records.len(),
        "queued_operations": queued,
        "bonds": records,
    }))
}

/// `GET /bond_queue`: the registrations and delegations waiting for a block.
pub async fn get_bond_queue(State(node): State<AppState>) -> Json<Value> {
    let height = node.get_state().await.height;
    let operations: Vec<Value> = node.bond_ops().await.iter().map(op_json).collect();
    Json(json!({ "height": height, "operations": operations }))
}

/// `GET /bond/:id`
pub async fn get_bond(State(node): State<AppState>, Path(id): Path<String>) -> Response {
    let mut bond_id = [0u8; 32];
    if hex::decode_to_slice(id.trim(), &mut bond_id).is_err() {
        return error(StatusCode::BAD_REQUEST, "bond id must be 64 hex characters");
    }
    let state = node.get_state().await;
    let queued: Vec<Value> = node
        .bond_ops()
        .await
        .iter()
        .filter(|op| match op {
            BondTx::Register { opening, .. } => opening.coin_id() == bond_id,
            BondTx::Delegate { bond_id: b, .. } => *b == bond_id,
            BondTx::Seal { .. } => false,
        })
        .map(|op| serde_json::to_value(op).unwrap_or(Value::Null))
        .collect();
    let record = state.bonds.records.get(&bond_id).map(|r| record_json(&state.bonds, state.height, &bond_id, r));
    if record.is_none() && queued.is_empty() {
        return error(StatusCode::NOT_FOUND, "no registration or queued operation for this bond");
    }
    Json(json!({ "height": state.height, "record": record, "queued": queued })).into_response()
}

/// `GET /bond_block/:height`
///
/// `issued` is the subsidy the block's coinbase took (its total less fees)
/// and `never_issued` what the schedule allowed and it did not take; the
/// royalty outputs are found by their salts.
pub async fn get_bond_block(State(node): State<AppState>, Path(height): Path<u64>) -> Response {
    let batch = match node.storage.batches.load(height) {
        Ok(Some(b)) => b,
        Ok(None) => return error(StatusCode::NOT_FOUND, format!("no block at height {height}")),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let mut seal = Value::Null;
    let mut operations = Vec::new();
    for (i, tx) in batch.transactions.iter().enumerate() {
        if let Transaction::Bond(op) = tx {
            let mut v = op_json(op);
            v["index"] = json!(i);
            if op.is_seal() {
                seal = v;
            } else {
                operations.push(v);
            }
        }
    }
    let scheduled = block_reward(height);
    let fees = batch.transactions.iter().fold(0u64, |a, t| a.saturating_add(t.fee()));
    let coinbase = batch.coinbase.iter().fold(0u64, |a, c| a.saturating_add(c.value));
    let owed = bp::royalty_owed(height, bp::LEGACY_BONDS).map(|j| bp::LEGACY_BONDS[j].coin_id);
    let outputs = owed.map(|id| crate::core::bonds::find_royalty(&batch.coinbase, height, &id)).unwrap_or_default();
    let paid = outputs.iter().fold(0u64, |a, &i| a.saturating_add(batch.coinbase[i].value));
    Json(json!({
        "height": height,
        "bonded_rules": height >= bp::REGISTER_HEIGHT,
        "seal": seal,
        "operations": operations,
        "scheduled_reward": scheduled,
        "fees": fees,
        "coinbase_total": coinbase,
        "issued": coinbase.saturating_sub(fees),
        "never_issued": scheduled.saturating_add(fees).saturating_sub(coinbase),
        "royalty": {
            "owed_to": opt_hex(&owed),
            "paid": paid,
            "address": outputs.first().map(|&i| hex::encode(batch.coinbase[i].address)),
            "outputs": outputs,
        },
    }))
    .into_response()
}

/// `GET /legacy_bond/:id`: 404 for a coin not on the list.
pub async fn get_legacy_bond(Path(id): Path<String>) -> Response {
    let mut coin_id = [0u8; 32];
    if hex::decode_to_slice(id.trim(), &mut coin_id).is_err() {
        return error(StatusCode::BAD_REQUEST, "a coin id is 64 hex characters");
    }
    match bp::LEGACY_BONDS.binary_search_by(|b| b.coin_id.cmp(&coin_id)) {
        Ok(j) => {
            let b = &bp::LEGACY_BONDS[j];
            Json(json!({
                "coin_id": hex::encode(b.coin_id),
                "value": b.value,
                "until": b.until,
                "royalty_from": bp::ROYALTY_FROM,
            }))
            .into_response()
        }
        Err(_) => error(StatusCode::NOT_FOUND, "not on the legacy list"),
    }
}

/// `POST /bond/submit` with a `BondTx` (`{"Register": {...}}` or
/// `{"Delegate": {...}}`).
pub async fn submit_bond(State(node): State<AppState>, Json(op): Json<BondTx>) -> Response {
    if op.is_seal() {
        return error(StatusCode::BAD_REQUEST, "a seal belongs to its block");
    }
    let id = match &op {
        BondTx::Register { opening, .. } => opening.coin_id(),
        BondTx::Delegate { bond_id, .. } => *bond_id,
        BondTx::Seal { .. } => unreachable!(),
    };
    match node.submit_bond_op(op).await {
        Ok(()) => Json(json!({ "queued": true, "bond_id": hex::encode(id) })).into_response(),
        Err(e) => error(StatusCode::UNPROCESSABLE_ENTITY, e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::bonds::{BondOpening, MineAuth};

    #[test]
    fn the_routes_fit_together() {
        async fn ok() -> &'static str {
            "ok"
        }
        // A static segment beside a parameter: axum refuses a conflict by
        // panicking here, not when a request comes.
        let _ = axum::Router::<()>::new()
            .route("/bond_params", axum::routing::get(ok))
            .route("/bonds", axum::routing::get(ok))
            .route("/bond_queue", axum::routing::get(ok))
            .route("/bond/:id", axum::routing::get(ok))
            .route("/bond_block/:height", axum::routing::get(ok))
            .route("/legacy_bond/:id", axum::routing::get(ok))
            .route("/bond/submit", axum::routing::post(ok));
    }

    #[test]
    fn operations_read_for_people() {
        let opening = BondOpening { identifier: [1; 32], unlock_height: 9_000, owner_pk: [2; 32], value: 1 << 34, salt: [3; 32] };
        let reg = BondTx::Register {
            opening: opening.clone(),
            mining_root: Some([4; 32]),
            delegate_until: 8_000,
            payout: None,
            owner_sig: vec![0; 700],
        };
        let v = op_json(&reg);
        assert_eq!(v["kind"], "register");
        assert_eq!(v["bond_id"], hex::encode(opening.coin_id()), "a registration names the bond it makes");
        assert_eq!(v["mining_root"], hex::encode([4u8; 32]));
        assert_eq!((v["payout"].clone(), v["signature_bytes"].as_u64()), (Value::Null, Some(700)));
        let del = BondTx::Delegate { bond_id: [5; 32], seq: 3, mining_root: None, delegate_until: 0, owner_sig: vec![0; 9] };
        let v = op_json(&del);
        assert_eq!((v["kind"].as_str(), v["seq"].as_u64(), v["mining_root"].is_null()), (Some("delegate"), Some(3), true));
        let seal = BondTx::Seal { mine: None, root: [6; 32], sig: Vec::new() };
        let v = op_json(&seal);
        assert!(v["bond_id"].is_null() && v["delegate_seq"].is_null(), "an unbonded block");
        let seal = BondTx::Seal { mine: Some(MineAuth { bond_id: [7; 32], delegate_seq: 2 }), root: [6; 32], sig: vec![0; 876] };
        let v = op_json(&seal);
        assert_eq!((v["bond_id"].as_str().map(str::to_owned), v["delegate_seq"].as_u64()), (Some(hex::encode([7u8; 32])), Some(2)));
        assert_eq!(v["signature_bytes"].as_u64(), Some(876));
    }

    #[test]
    fn blocks_are_served_without_bond_signatures() {
        let seal = Transaction::Bond(BondTx::Seal { mine: None, root: [6; 32], sig: vec![9; 876] });
        let del = Transaction::Bond(BondTx::Delegate { bond_id: [5; 32], seq: 1, mining_root: None, delegate_until: 0, owner_sig: vec![9; 748] });
        let mut v = json!({ "transactions": [serde_json::to_value(&del).unwrap(), serde_json::to_value(&seal).unwrap()] });
        crate::rpc::handlers::strip_batch_witnesses(&mut v);
        assert_eq!(v["transactions"][0]["Bond"]["Delegate"]["owner_sig"], "748 bytes stripped");
        assert_eq!(v["transactions"][1]["Bond"]["Seal"]["sig"], "876 bytes stripped");
        // The fold item Midwimble reads stays.
        assert!(v["transactions"][1]["Commit"]["commitment"].is_array());
    }
}
