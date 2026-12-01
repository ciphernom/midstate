// saveack.js: how the worker learns whether a save it posted was stored.
//
// ## Reasoning
//
// saveState() posts the encrypted wallet bundle to the page, which writes it
// down. It used to be fire-and-forget: when the page's storage was full the
// write failed, the page said so to the user, and the worker went on believing
// the state was durable — so a funding commit could be broadcast with the
// preimage that is its only claim living in an open tab. The page that cares
// (app.js) now answers each save; this is the bookkeeping, kept apart from the
// worker so it can be tested without a browser (tests/saveack.test.mjs).
//
// A page that never opts in — classic.html — keeps the old behaviour: send and
// assume it landed, because that page has nothing to gain from waiting on an
// answer it will not send.
//
// ## Formal Specification
//
// ```text
// Pre (send): enabled ⇒ save is posted with a fresh id
// Post (send):
//   result = true   ⇒  the page answered ok, or the page cannot answer at all
//   result = false  ⇒  the page answered "not stored", or did not answer
//                      within timeoutMs
// Post (settle): the send carrying that id, if any, resolves; other ids wait
//                for their own answer
// ```

export function createSaveAcks({ postMessage, timeoutMs = 15000 } = {}) {
    const waiting = new Map();
    let seq = 0;
    let enabled = false;

    return {
        /** The page can answer saves (it said STORAGE_ACKS). */
        enable() { enabled = true; },

        /** Whether sends are acknowledged by the page. */
        get enabled() { return enabled; },

        /**
         * Posts one save and waits for its answer, when there is one to wait
         * for. Never rejects.
         * @param {string} payload the bundle, already serialised
         * @returns {Promise<boolean>} whether the page stored it
         */
        async send(payload) {
            if (!enabled) {
                postMessage({ type: 'SAVE_WALLET', payload });
                return true;
            }

            const id = ++seq;
            let settle;
            const answered = new Promise(resolve => { settle = resolve; });
            waiting.set(id, settle);

            let timer = null;
            const timedOut = new Promise(resolve => { timer = setTimeout(() => resolve(null), timeoutMs); });
            try {
                postMessage({ type: 'SAVE_WALLET', id, payload });
                const ok = await Promise.race([answered, timedOut]);
                return ok === true;
            } finally {
                clearTimeout(timer);
                waiting.delete(id);
            }
        },

        /**
         * The page's answer to a save.
         * @param {number} id the id the save carried
         * @param {boolean} ok whether it was stored
         */
        settle(id, ok) {
            const answer = waiting.get(id);
            if (!answer) return;          // a late answer for a save that has given up
            waiting.delete(id);
            answer(!!ok);
        },
    };
}
