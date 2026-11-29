// The web wallet's rules for a node's MSS leaf answer (mssleaf.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { nodeNextLeaf, reconciledLeaf } from '../mssleaf.js';

test('a plain answer is taken as given', () => {
    assert.equal(nodeNextLeaf({ next_index: 0 }, 10), 0);
    assert.equal(nodeNextLeaf({ next_index: 1024 }, 10), 1024);
    assert.equal(nodeNextLeaf(null, 10), null);
    assert.equal(nodeNextLeaf({}, 10), null);
});

test('an answer no honest node gives is refused, not adopted', () => {
    // Past the tree: a copied signature with its leaf index raised.
    assert.throws(() => nodeNextLeaf({ next_index: 1025 }, 10), /only|leaves/);
    // 2^62 would wrap to a low, used leaf in the WASM's u32 setter.
    assert.throws(() => nodeNextLeaf({ next_index: 2 ** 62 }, 10), /Safety Check Failed/);
    assert.throws(() => nodeNextLeaf({ next_index: 2 ** 62 }, 0), /whole number/);
    assert.throws(() => nodeNextLeaf({ next_index: 1.5 }, 10), /whole number/);
    assert.throws(() => nodeNextLeaf({ next_index: -1 }, 10), /whole number/);
    assert.throws(() => nodeNextLeaf({ next_index: '7' }, 10), /whole number/);
});

test('never below our own count; exact in steady use', () => {
    assert.equal(reconciledLeaf(30, null, 10), 30);
    assert.equal(reconciledLeaf(30, 12, 10), 30);
    assert.equal(reconciledLeaf(30, 31, 10), 31, 'one ahead: matched exactly, no leaves burned');
});

test('a restored key skips a margin past the network', () => {
    assert.equal(reconciledLeaf(0, 40, 10), 60);
    assert.equal(reconciledLeaf(0, 1020, 10), 1024, 'never past the tree');
    assert.equal(reconciledLeaf(0, 3, 4), 3, 'no margin a 16-leaf tree cannot spare');
    assert.equal(reconciledLeaf(0, 0, 10), 0);
});
