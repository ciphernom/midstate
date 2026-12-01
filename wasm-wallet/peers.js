// peers.js: the WebRTC peers this browser has reached before.
//
// ## Reasoning
//
// A browser starts knowing nobody, and the wallet used to solve that by asking
// the seed nodes over HTTPS on every load — which made the seeds a dependency
// rather than a convenience. A node's multiaddr is all that is needed to reach
// it over webrtc-direct, and it stays valid as long as the node keeps its key.
// Remembering the addresses that worked means a browser that has connected
// once dials its own list first and never asks the seed anything, so the seed
// can be retired as long as some other node's address reaches each new browser
// once (the built-in list in net.js).
//
// ## Formal Specification
//
// ```text
// Post (load):
//   result = remembered entries, newest first, each a valid webrtc-direct
//            address first seen within TTL; malformed, stale and duplicate
//            entries are left out of the result
// Post (remember):
//   result = load() with `addr` first, once, seen = now, at most MAX_PEERS
//            entries; a non-webrtc address changes nothing
// ```
//
// ## Safety / Invariants
//
// - Storage is optional: private mode or a blocked origin yields [] and
//   remembering is a no-op — never a throw, because this runs before the
//   wallet can show an error.
// - Only the shape of an address is checked here; the dial is the real test,
//   and entries age out after TTL_MS if that node disappears.

export const PEERS_KEY = 'midstate_webrtc_peers';
export const MAX_PEERS = 16;
export const TTL_MS = 30 * 24 * 60 * 60 * 1000;

const WEBRTC = /\/webrtc-direct\//;
const HASH = /\/certhash\//;

/** Whether a string is a webrtc-direct multiaddr we could dial. */
export function isWebrtcAddr(addr) {
    return typeof addr === 'string' && addr.startsWith('/') && WEBRTC.test(addr) && HASH.test(addr);
}

function store(storage) {
    if (storage !== undefined) return storage;
    try { return globalThis.localStorage || null; } catch (_) { return null; }
}

/**
 * @param {Storage|null} [storage] defaults to localStorage
 * @param {number} [now] for tests
 * @returns {{addr: string, seen: number}[]} newest first
 */
export function loadPeers(storage, now = Date.now()) {
    const s = store(storage);
    let raw = null;
    try { raw = s ? s.getItem(PEERS_KEY) : null; } catch (_) { return []; }
    if (!raw) return [];

    let parsed;
    try { parsed = JSON.parse(raw); } catch (_) { return []; }
    if (!Array.isArray(parsed)) return [];

    const seen = new Set();
    const out = [];
    for (const entry of parsed) {
        const addr = entry && entry.addr;
        if (!isWebrtcAddr(addr) || seen.has(addr)) continue;
        const at = Number(entry.seen) || 0;
        if (!at || now - at > TTL_MS) continue;
        seen.add(addr);
        out.push({ addr, seen: at });
    }
    out.sort((a, b) => b.seen - a.seen);
    return out.slice(0, MAX_PEERS);
}

/** @returns {{addr: string, seen: number}[]} the list after the change */
export function rememberPeer(addr, storage, now = Date.now()) {
    return rememberPeers([addr], storage, now);
}

/** Remember several at once (one write), newest-first order preserved. */
export function rememberPeers(addrs, storage, now = Date.now()) {
    const s = store(storage);
    if (!s) return [];
    const list = loadPeers(s, now);
    for (const addr of addrs || []) {
        if (!isWebrtcAddr(addr)) continue;
        const i = list.findIndex((e) => e.addr === addr);
        if (i >= 0) list.splice(i, 1);
        list.unshift({ addr, seen: now });
    }
    list.length = Math.min(list.length, MAX_PEERS);
    try { s.setItem(PEERS_KEY, JSON.stringify(list)); } catch (_) { return []; }
    return list;
}
