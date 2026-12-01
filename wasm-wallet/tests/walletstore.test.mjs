// walletstore.test.mjs: the page's wallet store, against an in-memory
// IndexedDB and a plain object for localStorage. What matters here is the
// migration (a wallet saved in the one localStorage key before IndexedDB) and
// the failure paths — a save that reports true but stored nothing is the bug
// this whole module exists to prevent.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createWalletStore, DEFAULT_KEY } from '../walletstore.js';

/** The smallest IndexedDB that behaves like one: async, one object store, put/get. */
function fakeIndexedDB({ refuseWrite = false } = {}) {
    const stores = new Map();                       // database name -> Map(key -> value)
    const factory = {
        open(name) {
            const req = {};
            queueMicrotask(() => {
                let data = stores.get(name);
                if (!data) { data = new Map(); stores.set(name, data); }
                const database = {
                    objectStoreNames: { contains: () => true },
                    createObjectStore() { return {}; },
                    transaction(storeName, mode) {
                        if (mode === 'readwrite' && refuseWrite) throw new Error('refused');
                        const tx = { oncomplete: null, onerror: null, onabort: null, objectStore: () => store };
                        const store = {
                            get(k) {
                                const r = { result: data.has(k) ? data.get(k) : null };
                                queueMicrotask(() => { if (r.onsuccess) r.onsuccess(); if (tx.oncomplete) tx.oncomplete(); });
                                return r;
                            },
                            put(v, k) {
                                data.set(k, v);
                                const r = { result: k };
                                queueMicrotask(() => { if (r.onsuccess) r.onsuccess(); if (tx.oncomplete) tx.oncomplete(); });
                                return r;
                            },
                        };
                        return tx;
                    },
                };
                req.result = database;
                if (req.onupgradeneeded) req.onupgradeneeded();
                if (req.onsuccess) req.onsuccess();
            });
            return req;
        },
    };
    return { factory, stores };
}

/** localStorage, as the store uses it. */
function memoryStorage(initial = {}) {
    const map = new Map(Object.entries(initial));
    return {
        getItem: k => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => { map.set(k, String(v)); },
        removeItem: k => { map.delete(k); },
        has: k => map.has(k),
        size: () => map.size,
    };
}

const BUNDLE = JSON.stringify({ salt: 'aa', iv: 'bb', data: 'cc' });

test('nothing stored: get is null', async () => {
    const { factory } = fakeIndexedDB();
    const store = createWalletStore({ index: factory, storage: memoryStorage() });
    assert.equal(await store.get(), null);
});

test('set keeps the bundle in IndexedDB and drops the old key', async () => {
    const { factory, stores } = fakeIndexedDB();
    const legacy = memoryStorage({ [DEFAULT_KEY]: 'stale copy' });
    const store = createWalletStore({ index: factory, storage: legacy });

    assert.equal(await store.set(BUNDLE), true);
    assert.equal(stores.get('midstate_wallet_state').get(DEFAULT_KEY), BUNDLE);
    assert.equal(legacy.has(DEFAULT_KEY), false, 'the localStorage copy is removed');
    assert.equal(await store.get(), BUNDLE);
});

test('get moves a wallet saved the old way, then drops the key', async () => {
    const { factory, stores } = fakeIndexedDB();
    const legacy = memoryStorage({ [DEFAULT_KEY]: BUNDLE });
    const store = createWalletStore({ index: factory, storage: legacy });

    assert.equal(await store.get(), BUNDLE);
    assert.equal(stores.get('midstate_wallet_state').get(DEFAULT_KEY), BUNDLE);
    assert.equal(legacy.has(DEFAULT_KEY), false);
});

test('get prefers IndexedDB to a stale localStorage value', async () => {
    const { factory, stores } = fakeIndexedDB();
    const legacy = memoryStorage({ [DEFAULT_KEY]: 'stale copy' });
    const store = createWalletStore({ index: factory, storage: legacy });
    await store.set(BUNDLE);

    legacy.setItem(DEFAULT_KEY, 'older than the IndexedDB copy');
    assert.equal(await store.get(), BUNDLE);
});

test('without IndexedDB the old single key still works', async () => {
    const legacy = memoryStorage();
    const store = createWalletStore({ index: null, storage: legacy });

    assert.equal(await store.set(BUNDLE), true);
    assert.equal(legacy.getItem(DEFAULT_KEY), BUNDLE);
    assert.equal(await store.get(), BUNDLE);
});

test('a refused IndexedDB write falls back to localStorage', async () => {
    const { factory } = fakeIndexedDB({ refuseWrite: true });
    const legacy = memoryStorage();
    const store = createWalletStore({ index: factory, storage: legacy });

    assert.equal(await store.set(BUNDLE), true);
    assert.equal(legacy.getItem(DEFAULT_KEY), BUNDLE);
});

test('when neither store keeps it, set says so', async () => {
    const store = createWalletStore({ index: null, storage: null });
    assert.equal(await store.set(BUNDLE), false);
});

test('a failed move leaves the wallet where it was', async () => {
    const legacy = memoryStorage({ [DEFAULT_KEY]: BUNDLE });
    // An IndexedDB whose open throws: nothing can be moved anywhere.
    const broken = { open() { throw new Error('blocked'); } };
    const store = createWalletStore({ index: broken, storage: legacy });

    assert.equal(await store.get(), BUNDLE);
    assert.equal(legacy.getItem(DEFAULT_KEY), BUNDLE, 'the only copy is kept');
});
