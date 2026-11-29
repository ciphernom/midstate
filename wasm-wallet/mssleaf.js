// mssleaf.js: how the web wallet takes a node's word on an MSS key's next
// one-time leaf. Pure, so it is tested on its own (tests/mssleaf.test.mjs).
//
// A node answers getMssState with the next leaf it has seen the key use, on
// chain and in its mempool. The wallet never goes below its own count, and
// never adopts an answer no honest node gives.

/** The next leaf a getMssState answer reports, or null if it reports none.
 *  Throws on an answer no honest node gives — not a whole number, or past the
 *  tree's 2^height leaves (`height` 0: unknown, no capacity check). Adopting
 *  one is dangerous, not merely wrong: `set_mss_leaf_index` takes a u32, so a
 *  huge value wraps to a low leaf that is already used, and even a clamped
 *  one leaves the key nothing to sign with. */
export function nodeNextLeaf(st, height) {
    if (!st || st.next_index === undefined || st.next_index === null) return null;
    const v = st.next_index;
    if (!Number.isSafeInteger(v) || v < 0) {
        throw new Error(`Safety Check Failed: the node's MSS index (${v}) is not a whole number. Nothing was signed.`);
    }
    if (height && v > 2 ** height) {
        throw new Error(`Safety Check Failed: the node reports leaf ${v} for a key of ${2 ** height} leaves. ` +
            "No honest node reports that, so nothing was signed. Try another node.");
    }
    return v;
}

/** Our next leaf given the node's: never lower than either. When this
 *  wallet's count is still 0 but the network has seen the key sign, the key
 *  was restored or is in use elsewhere, and the node's figure is only a
 *  lower bound (old nodes missed leaves spent through scripts; pruned history
 *  cannot be rebuilt), so skip a margin past it as the CLI and the desktop
 *  wallet do. Not otherwise: in steady use this wallet's count leads, and a
 *  margin per send would exhaust a tree in a few dozen sends. */
export function reconciledLeaf(local, nodeLeaf, height) {
    if (nodeLeaf === null || nodeLeaf <= local) return local;
    // 20 leaves, as the other wallets skip; less for a small tree, where 20
    // would be most of it.
    const margin = height ? Math.min(20, Math.floor(2 ** height / 32)) : 20;
    const leaf = (local === 0 && nodeLeaf > 0) ? nodeLeaf + margin : nodeLeaf;
    return height ? Math.min(leaf, 2 ** height) : leaf;
}
