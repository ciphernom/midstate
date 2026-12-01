// peers.test.mjs: the remembered-peer list. It decides who the wallet dials
// before it asks the seeds anything, so the failures that matter are a list
// that grows without bound, one that keeps dead entries forever, and one that
// throws in private mode and takes the page down with it.

import test from 'node:test';
import assert from 'node:assert/strict';
import { loadPeers, rememberPeer, rememberPeers, isWebrtcAddr, PEERS_KEY, MAX_PEERS, TTL_MS } from '../peers.js';

const A = '/ip4/10.0.0.1/udp/9335/webrtc-direct/certhash/uEiAAAA';
const B = '/ip4/10.0.0.2/udp/9335/webrtc-direct/certhash/uEiBBBB';
const C = '/ip4/10.0.0.3/udp/9335/webrtc-direct/certhash/uEiCCCC';

function memoryStorage(initial = {}) {
    const map = new Map(Object.entries(initial));
    return {
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => { map.set(k, String(v)); },
        removeItem: (k) => { map.delete(k); },
        raw: () => map.get(PEERS_KEY),
    };
}

test('an empty or absent store is an empty list', () => {
    assert.deepEqual(loadPeers(memoryStorage()), []);
    assert.deepEqual(loadPeers(null) || [], []);
});

test('junk in storage is ignored, not fatal', () => {
    for (const raw of ['not json', '{}', '[1,2,3]', '[{"addr":5}]']) {
        assert.deepEqual(loadPeers(memoryStorage({ [PEERS_KEY]: raw })), []);
    }
});

test('only webrtc-direct addresses are kept', () => {
    assert.equal(isWebrtcAddr(A), true);
    assert.equal(isWebrtcAddr('/ip4/1.2.3.4/tcp/9333'), false);
    assert.equal(isWebrtcAddr('https://rpc.example'), false);
    assert.equal(isWebrtcAddr(null), false);

    const now = Date.now();
    const s = memoryStorage({ [PEERS_KEY]: JSON.stringify([
        { addr: A, seen: now - 3000 }, { addr: '/ip4/1.2.3.4/tcp/9333', seen: now - 2000 }, { addr: 'nonsense', seen: now - 1000 },
    ]) });
    assert.deepEqual(loadPeers(s, now).map((e) => e.addr), [A]);
});

test('entries older than the TTL are dropped', () => {
    const now = 1_000_000_000_000;
    const s = memoryStorage({ [PEERS_KEY]: JSON.stringify([
        { addr: A, seen: now - 1000 },
        { addr: B, seen: now - TTL_MS - 1 },
    ]) });
    assert.deepEqual(loadPeers(s, now).map((e) => e.addr), [A]);
});

test('duplicates collapse and the newest is first', () => {
    const now = 1_000_000_000_000;
    const s = memoryStorage({ [PEERS_KEY]: JSON.stringify([
        { addr: A, seen: now - 5000 }, { addr: B, seen: now - 1000 }, { addr: A, seen: now - 9000 },
    ]) });
    assert.deepEqual(loadPeers(s, now).map((e) => e.addr), [B, A]);
});

test('remembering puts the peer first, once', () => {
    const now = 1_000_000_000_000;
    const s = memoryStorage();
    rememberPeer(A, s, now - 2000);
    rememberPeer(B, s, now - 1000);
    assert.deepEqual(loadPeers(s, now).map((e) => e.addr), [B, A]);

    rememberPeer(A, s, now);      // dialed again: moves to the front, no copy
    assert.deepEqual(loadPeers(s, now).map((e) => e.addr), [A, B]);
});

test('the list never exceeds MAX_PEERS', () => {
    const s = memoryStorage();
    for (let i = 0; i < MAX_PEERS + 8; i++) {
        rememberPeer(`/ip4/10.0.0.${i}/udp/9335/webrtc-direct/certhash/uEi${i}`, s);
    }
    const list = loadPeers(s);
    assert.equal(list.length, MAX_PEERS);
    assert.equal(list[0].addr, `/ip4/10.0.0.${MAX_PEERS + 7}/udp/9335/webrtc-direct/certhash/uEi${MAX_PEERS + 7}`);
});

test('a non-webrtc address is not remembered', () => {
    const s = memoryStorage();
    rememberPeer('/ip4/1.2.3.4/tcp/9333', s);
    assert.deepEqual(loadPeers(s), []);
});

test('storage that throws is tolerated', () => {
    const angry = {
        getItem() { throw new Error('blocked'); },
        setItem() { throw new Error('blocked'); },
        removeItem() { throw new Error('blocked'); },
    };
    assert.deepEqual(loadPeers(angry), []);
    assert.deepEqual(rememberPeer(A, angry) || [], []);
});

test('several peers are remembered in one write', () => {
    const s = memoryStorage();
    rememberPeers([A, B, C], s);
    assert.deepEqual(loadPeers(s).map((e) => e.addr), [C, B, A]);
});
