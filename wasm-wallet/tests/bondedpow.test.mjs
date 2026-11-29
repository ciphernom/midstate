// Bonded proof of work in the web wallet (bondedpow.js): the digests a
// bond's owner signs, against the vectors the Rust tests pin
// (core::bonds::tests::operation_digest_vectors); a signature over one,
// against the WebAssembly's MSS verifier; the operations as the node's serde
// reads them; and where a bond stands.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { initSync, WebWallet, blake3_hash_hex, verify_mss_sig_wasm, compute_coin_id_hex } from '../pkg/wasm_wallet.js';
import {
    le64, registerDigest, delegateDigest, registerOp, delegateOp, parseRoot, registrationOk, eligibleUntil, midstateStatus,
} from '../bondedpow.js';

initSync({ module: fs.readFileSync(new URL('../pkg/wasm_wallet_bg.wasm', import.meta.url)) });

// The bond script (script.rs compile_mining_bond) for the vectors' terms.
const push = (hex) => '01' + le64(hex.length / 2).slice(0, 4) + hex;
const script = push('11'.repeat(32)) + '10' + push('c02709') + '33' + push('22'.repeat(32)) + '32' + push('01');
const COIN = 'f7976d654e8d8ffdc11052a6520f82da6aae3ae54268c69797b4be3289437fee';

test('the coin id of the vectors is the bond script coin', () => {
    // 600,000 = 0x0927c0, little-endian and minimal: c0 27 09.
    assert.equal(compute_coin_id_hex(blake3_hash_hex(script), BigInt(2 ** 34), '33'.repeat(32)), COIN);
});

test('digests match the vectors the Rust tests pin', () => {
    const b3 = blake3_hash_hex;
    assert.equal(registerDigest(b3, { coinId: COIN, miningRoot: '44'.repeat(32), delegateUntil: 556800, payout: '55'.repeat(32) }),
        'c7a134659a407bf8a92ebfedd8b6b644e0c1d167d82ed8dd83f8918b8155b6f6');
    assert.equal(registerDigest(b3, { coinId: COIN, miningRoot: null, delegateUntil: 0, payout: null }),
        '5771c6eba1293873d5ed38e63425674233cbdf276ff896c92d6429f5c0e5ca6a');
    assert.equal(delegateDigest(b3, { bondId: COIN, seq: 3, miningRoot: '66'.repeat(32), delegateUntil: 556800 }),
        '42b91efe644b717074011581d887ba7f23b0b231287d2a54e3741edb22ab9976');
    assert.equal(delegateDigest(b3, { bondId: COIN, seq: 4, miningRoot: null, delegateUntil: 0 }),
        'c83c23365cada90343f21a610d54c0d5d1328e50ebb70dbee86912d06cc1160e');
});

test('an owner key signature over a registration verifies, and reads as serde writes it', () => {
    const wallet = new WebWallet(Array(23).fill('abandon').concat('art').join(' '));
    const address = wallet.get_mss_address(0x80000001, 2, null);
    const pk = wallet.get_mss_pubkey(address);
    const msg = registerDigest(blake3_hash_hex, { coinId: COIN, miningRoot: '44'.repeat(32), delegateUntil: 556800, payout: null });
    const sig = wallet.sign_mss_hex(pk, msg);
    assert.ok(verify_mss_sig_wasm(sig, msg, pk));
    assert.ok(!verify_mss_sig_wasm(sig, delegateDigest(blake3_hash_hex, { bondId: COIN, seq: 1, miningRoot: null, delegateUntil: 0 }), pk));
    const op = registerOp({
        identifier: '11'.repeat(32), unlockHeight: 600000, ownerPk: '22'.repeat(32), value: 2 ** 34, salt: '33'.repeat(32),
        miningRoot: '44'.repeat(32), delegateUntil: 556800, payout: null, ownerSig: sig,
    });
    const r = JSON.parse(JSON.stringify(op)).Register;
    assert.deepEqual(Object.keys(r), ['opening', 'mining_root', 'delegate_until', 'payout', 'owner_sig']);
    assert.deepEqual(Object.keys(r.opening), ['identifier', 'unlock_height', 'owner_pk', 'value', 'salt']);
    assert.equal(r.opening.identifier.length, 32);
    assert.equal(r.payout, null);
    assert.equal(r.owner_sig.length, sig.length / 2);
    const d = delegateOp({ bondId: COIN, seq: 2, miningRoot: null, delegateUntil: 0, ownerSig: sig }).Delegate;
    assert.deepEqual(Object.keys(d), ['bond_id', 'seq', 'mining_root', 'delegate_until', 'owner_sig']);
    assert.equal(d.mining_root, null);
});

test('little-endian u64, roots and the registration rule', () => {
    assert.equal(le64(1), '0100000000000000');
    assert.equal(le64(556800), '007f080000000000');
    assert.throws(() => le64(2n ** 64n));
    assert.equal(parseRoot(' 0x' + 'AB'.repeat(32)), 'ab'.repeat(32));
    assert.throws(() => parseRoot('ab'.repeat(36)), /address/);
    assert.throws(() => parseRoot('ab'));
    const p = { height: 460000, register_height: 460000, min_bond_value: 2 ** 30, window: 20160, margin: 43200 };
    assert.ok(registrationOk(p, 2 ** 31, 460000 + 20160 + 43200 + 1));
    assert.ok(!registrationOk(p, 2 ** 31, 460000 + 20160 + 43200), 'the lock must outlast a window and the margin');
    assert.ok(!registrationOk(p, 3 * 2 ** 30, 600000), 'a power of two');
    assert.ok(!registrationOk(p, 2 ** 29, 600000), 'the floor');
    assert.ok(!registrationOk({ ...p, height: 459999 }, 2 ** 31, 600000), 'not before registration opens');
    assert.equal(eligibleUntil(600000, 43200), 556800);
});

test('a bond reads the same as on the desktop', () => {
    const p = { height: 470000, register_height: 460000, taper_height: 530000, min_bond_value: 2 ** 30, window: 20160, margin: 43200 };
    const bond = { value: 2 ** 34, until: 600000 };
    assert.equal(midstateStatus({ p: { ...p, height: 1 }, bond, info: null, live: true, listed: false, left: 16 }).status, '');
    assert.equal(midstateStatus({ p, bond, info: null, live: false, listed: false, left: 16 }).status, '');
    const free = midstateStatus({ p, bond, info: null, live: true, listed: true, left: 16 });
    assert.equal(free.status, 'unregistered');
    assert.ok(free.canRegister && free.note.includes('royalty'));
    assert.ok(!midstateStatus({ p, bond, info: null, live: true, listed: false, left: 1 }).canRegister, 'the last leaf is the unbond\'s');
    assert.ok(!midstateStatus({ p, bond: { value: 2 ** 20, until: 600000 }, info: null, live: true, listed: false, left: 16 }).canRegister);
    assert.equal(midstateStatus({ p, bond, info: { record: null, queued: [{}] }, live: true, listed: false, left: 16 }).status, 'queued');
    const record = { eligible_from: 480160, eligible_until: 556800, mining_root: 'ab'.repeat(32), delegate_until: 556800, payout: null, window_blocks: 0, capacity: 16 };
    const waiting = midstateStatus({ p, bond, info: { record }, live: true, listed: true, left: 15 });
    assert.equal(waiting.status, 'registered');
    assert.ok(waiting.canDelegate && waiting.note.includes('from block 480160') && waiting.note.includes('never issued'));
    const mining = midstateStatus({ p: { ...p, height: 490000 }, bond, info: { record }, live: true, listed: false, left: 2 });
    assert.ok(mining.note.startsWith('Mines with mining key abab'));
    const moving = midstateStatus({ p: { ...p, height: 490000 }, bond, info: { record, queued: [{ Delegate: { seq: 1 } }] }, live: true, listed: false, left: 2 });
    assert.ok(moving.note.includes('delegation waits'));
    assert.ok(!midstateStatus({ p, bond, info: { record }, live: true, listed: false, left: 1 }).canDelegate);
    assert.equal(midstateStatus({ p: { ...p, height: 556800 }, bond, info: { record }, live: true, listed: false, left: 9 }).status, 'ended');
});
