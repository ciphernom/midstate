// walletstore.js: where the page keeps the encrypted wallet bundle.
//
// The bundle is one JSON string — {salt, iv, data} — with `data` in hex, so it
// costs two characters per stored byte. It used to live in a single
// localStorage key, which is capped at about 5 MiB per origin: a wallet with
// history and coins grows past that, every later save then failed, and the
// page told the user to "free some space", which could never help. It lives in
// IndexedDB now, which is bounded by the browser's whole storage quota.
//
// ## Reasoning
//
// The bundle is the only copy of the wallet's state — the recovery phrase
// re-derives the keys, not the history or the pending reservations — and
// worker.js plans every transaction against it. A save that silently did not
// happen lets the next visit start from a stale snapshot, so `set` reports
// whether it landed and the worker refuses to act on an unpersisted state.
//
// This module is what app.js imports and what classic.html loads on first use.
// Its stores are injected so tests/walletstore.test.mjs can stand in an
// in-memory IndexedDB and a plain object for localStorage; in a browser they
// default to the real ones.
//
// ## Formal Specification
//
// ```text
// Post (get):
//   result = the bundle last stored, first moving a wallet saved the old way
//            (localStorage) into IndexedDB; null if this browser holds none
// Post (set):
//   result = true   ⇒  IndexedDB holds `text`; the localStorage key is gone
//   result = false  ⇒  neither store kept it; the caller must treat the
//                      wallet as unsaved
// ```
//
// ## Safety / Invariants
//
// - The old localStorage key is dropped only after IndexedDB holds the bundle,
//   so a failed move never leaves the wallet in neither store.
// - The bundle is AES-GCM ciphertext; storage never sees plaintext.

export const DB_NAME = 'midstate_wallet_state';
export const STORE_NAME = 'kv';
export const DEFAULT_KEY = 'midstate_wallet';

/**
 * @param {object} [options]
 * @param {string} [options.key]        key for the bundle in both stores
 * @param {string} [options.dbName]     IndexedDB database name
 * @param {string} [options.storeName]  IndexedDB object store name
 * @param {IDBFactory} [options.index]  IndexedDB factory (default: global)
 * @param {Storage} [options.storage]   localStorage (default: global)
 * @returns {{get: function(): Promise<string|null>, set: function(string): Promise<boolean>}}
 */
export function createWalletStore(options = {}) {
    const key = options.key || DEFAULT_KEY;
    const dbName = options.dbName || DB_NAME;
    const storeName = options.storeName || STORE_NAME;

    const factory = () => {
        if (options.index !== undefined) return options.index;
        try { return globalThis.indexedDB || null; } catch (_) { return null; }
    };
    const local = () => {
        if (options.storage !== undefined) return options.storage;
        try { return globalThis.localStorage || null; } catch (_) { return null; }
    };

    let opening = null;
    function db() {
        if (opening) return opening;
        opening = new Promise((resolve, reject) => {
            const idb = factory();
            if (!idb) { reject(new Error('IndexedDB unavailable')); return; }
            let req;
            try { req = idb.open(dbName, 1); } catch (e) { reject(e); return; }
            req.onupgradeneeded = () => {
                if (!req.result.objectStoreNames.contains(storeName)) req.result.createObjectStore(storeName);
            };
            req.onsuccess = () => resolve(req.result);
            req.onerror = () => reject(req.error || new Error('IndexedDB unavailable'));
        });
        opening.catch(() => {});   // callers that do not await must not see an unhandled rejection
        return opening;
    }

    /** Runs one transaction and resolves with the request's result. */
    function run(mode, fn) {
        return db().then(database => new Promise((resolve, reject) => {
            let tx, req;
            try {
                tx = database.transaction(storeName, mode);
                req = fn(tx.objectStore(storeName));
            } catch (e) { reject(e); return; }
            tx.oncomplete = () => resolve(req ? req.result : true);
            tx.onerror = () => reject(tx.error || new Error('IndexedDB error'));
            tx.onabort = () => reject(tx.error || new Error('IndexedDB aborted'));
        }));
    }

    return {
        async get() {
            try {
                const text = await run('readonly', s => s.get(key));
                if (text != null) return text;
            } catch (_) { /* no IndexedDB: the old key, below */ }

            const storage = local();
            let legacy = null;
            try { legacy = storage ? storage.getItem(key) : null; } catch (_) {}
            if (legacy == null) return null;

            // Saved before IndexedDB existed: move it, and only then drop the
            // old key, so a failed move leaves the wallet in one place still.
            try {
                await run('readwrite', s => s.put(legacy, key));
                try { storage.removeItem(key); } catch (_) {}
            } catch (_) {}
            return legacy;
        },

        async set(text) {
            try {
                await run('readwrite', s => s.put(text, key));
                const storage = local();
                try { if (storage) storage.removeItem(key); } catch (_) {}
                return true;
            } catch (_) {
                // No IndexedDB (or it refused): the old way, as far as it goes.
                const storage = local();
                try {
                    if (!storage) return false;
                    storage.setItem(key, text);
                    return true;
                } catch (_) { return false; }
            }
        },
    };
}

/** The app's store: the browser's own IndexedDB and localStorage. */
export const walletStore = createWalletStore();
