// saveack.test.mjs: the worker's save bookkeeping. The property that matters
// is that a save the page could not store reports false — the caller
// (reserveAndLock) refuses to broadcast on it — and that a page which does not
// answer at all keeps the old behaviour rather than blocking every save.

import test from 'node:test';
import assert from 'node:assert/strict';
import { createSaveAcks } from '../saveack.js';

/** A postMessage that records what the worker sent. */
function recorder() {
    const sent = [];
    return { sent, postMessage: (msg) => { sent.push(msg); } };
}

test('a page that never opts in is not made to wait', async () => {
    const { sent, postMessage } = recorder();
    const acks = createSaveAcks({ postMessage });

    assert.equal(acks.enabled, false);
    assert.equal(await acks.send('bundle'), true);
    assert.deepEqual(sent.map(m => m.type), ['SAVE_WALLET']);
    assert.equal(sent[0].id, undefined, 'no answer was asked for');
});

test('an answered save reports what the page said', async () => {
    const { sent, postMessage } = recorder();
    const acks = createSaveAcks({ postMessage });
    acks.enable();

    const okPromise = acks.send('bundle');
    assert.equal(sent.length, 1);
    assert.equal(sent[0].type, 'SAVE_WALLET');
    assert.equal(typeof sent[0].id, 'number');
    assert.equal(sent[0].payload, 'bundle');

    acks.settle(sent[0].id, true);
    assert.equal(await okPromise, true);

    const badPromise = acks.send('bundle');
    acks.settle(sent[1].id, false);
    assert.equal(await badPromise, false);
});

test('an unanswered save fails instead of hanging', async () => {
    const { postMessage } = recorder();
    const acks = createSaveAcks({ postMessage, timeoutMs: 20 });
    acks.enable();
    assert.equal(await acks.send('bundle'), false);
});

test('answers go to the save that asked, not the newest', async () => {
    const { sent, postMessage } = recorder();
    const acks = createSaveAcks({ postMessage });
    acks.enable();

    const first = acks.send('one');
    const second = acks.send('two');
    acks.settle(sent[1].id, false);      // the second save is answered first

    assert.equal(await second, false);
    acks.settle(sent[0].id, true);
    assert.equal(await first, true);
});

test('an answer for an unknown id is ignored', async () => {
    const { postMessage } = recorder();
    const acks = createSaveAcks({ postMessage, timeoutMs: 20 });
    acks.enable();
    acks.settle(999, true);              // nothing is waiting on it
    assert.equal(await acks.send('bundle'), false);
});
