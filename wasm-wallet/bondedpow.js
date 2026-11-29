// bondedpow.js: Midstate's bonded proof of work in the web wallet. What a
// bond's owner signs to register the bond with the chain or delegate it to a
// mining key, the operation the node takes at /bond/submit, and where a bond
// stands, for its card (src/core/bonds.rs, src/core/bonded_pow.rs).
//
// No WebAssembly here: the worker passes BLAKE3 in, and signs with the
// bond's owner key. tests/bondedpow.test.mjs checks the digests against the
// vectors the Rust tests pin (core::bonds::tests::operation_digest_vectors),
// and a signature over them against the WebAssembly's MSS verifier.

const asciiHex = (s) => Array.from(new TextEncoder().encode(s)).map((b) => b.toString(16).padStart(2, '0')).join('');

/** types.rs NETWORK_MAGIC, and the domains of bonds.rs. */
const MAGIC = asciiHex('MIDSTATE_MAINNET_V1');
const REGISTER_DOMAIN = asciiHex('midstate/bond-register/v1');
const DELEGATE_DOMAIN = asciiHex('midstate/bond-delegate/v1');

/** A u64, little-endian, as 16 hex characters. */
export function le64(v) {
    let x = BigInt(v), out = '';
    if (x < 0n || x >= 1n << 64n) throw new Error(`${v} does not fit in 64 bits`);
    for (let i = 0; i < 8; i++) {
        out += Number(x & 0xffn).toString(16).padStart(2, '0');
        x >>= 8n;
    }
    return out;
}

function hex32(h, what) {
    const t = String(h || '').trim().toLowerCase();
    if (!/^[0-9a-f]{64}$/.test(t)) throw new Error(`${what} must be 32 bytes of hex`);
    return t;
}

/** bonds.rs `opt32`: 00 for none, 01 and the bytes for some. */
const opt32 = (h, what) => (h ? '01' + hex32(h, what) : '00');

/** bonds.rs `digest`: BLAKE3 over every part, each after its length as a
 *  u64 LE, the network magic and the domain first. */
function digest(blake3Hex, domain, parts) {
    return blake3Hex([MAGIC, domain, ...parts].map((p) => le64(p.length / 2) + p).join(''));
}

/** What the owner signs to register: the coin, its first delegation and its
 *  royalty address (`register_digest`). */
export function registerDigest(blake3Hex, { coinId, miningRoot, delegateUntil, payout }) {
    return digest(blake3Hex, REGISTER_DOMAIN, [
        hex32(coinId, 'The coin id'),
        opt32(miningRoot, 'The mining key root'),
        le64(delegateUntil),
        opt32(payout, 'The royalty address'),
    ]);
}

/** What the owner signs to delegate (`delegate_digest`). */
export function delegateDigest(blake3Hex, { bondId, seq, miningRoot, delegateUntil }) {
    return digest(blake3Hex, DELEGATE_DOMAIN, [
        hex32(bondId, 'The bond id'),
        le64(seq),
        opt32(miningRoot, 'The mining key root'),
        le64(delegateUntil),
    ]);
}

/** Bytes as serde writes them in JSON: an array of numbers. */
function bytes(h) {
    const t = String(h || '').toLowerCase();
    if (!/^([0-9a-f]{2})*$/.test(t)) throw new Error('not hex');
    const out = [];
    for (let i = 0; i < t.length; i += 2) out.push(parseInt(t.slice(i, i + 2), 16));
    return out;
}

function u64Json(v, what) {
    const n = Number(v);
    if (!Number.isSafeInteger(n) || n < 0) throw new Error(`${what} is not a whole number this wallet can write`);
    return n;
}

/** The registration, as /bond/submit takes it (`BondTx::Register`). */
export function registerOp({ identifier, unlockHeight, ownerPk, value, salt, miningRoot, delegateUntil, payout, ownerSig }) {
    return {
        Register: {
            opening: {
                identifier: bytes(hex32(identifier, 'The identifier')),
                unlock_height: u64Json(unlockHeight, 'The unlock height'),
                owner_pk: bytes(hex32(ownerPk, 'The owner key')),
                value: u64Json(value, 'The value'),
                salt: bytes(hex32(salt, 'The salt')),
            },
            mining_root: miningRoot ? bytes(hex32(miningRoot, 'The mining key root')) : null,
            delegate_until: u64Json(delegateUntil, 'The delegation end'),
            payout: payout ? bytes(hex32(payout, 'The royalty address')) : null,
            owner_sig: bytes(ownerSig),
        },
    };
}

/** The delegation, as /bond/submit takes it (`BondTx::Delegate`). */
export function delegateOp({ bondId, seq, miningRoot, delegateUntil, ownerSig }) {
    return {
        Delegate: {
            bond_id: bytes(hex32(bondId, 'The bond id')),
            seq: u64Json(seq, 'The sequence'),
            mining_root: miningRoot ? bytes(hex32(miningRoot, 'The mining key root')) : null,
            delegate_until: u64Json(delegateUntil, 'The delegation end'),
            owner_sig: bytes(ownerSig),
        },
    };
}

/** A mining key's root, as people paste it; refuses a pasted address. */
export function parseRoot(text) {
    const t = String(text || '').trim().toLowerCase().replace(/^0x/, '');
    if (t.length === 72) throw new Error("That looks like an address. Paste the mining key's root: 64 hex characters, from your pool or `midstate bond-key new`.");
    if (!/^[0-9a-f]{64}$/.test(t)) throw new Error("A mining key's root is 64 hex characters.");
    return t;
}

/** `bonded_pow::eligible_until`: a bond stops mining `margin` blocks before it unlocks. */
export const eligibleUntil = (unlock, margin) => Math.max(0, unlock - margin);

/** `bonded_pow::registration_ok`, from the node's /bond_params. */
export function registrationOk(p, value, unlock) {
    const v = BigInt(value);
    return p.height >= p.register_height
        && v > 0n && (v & (v - 1n)) === 0n
        && Number(value) >= p.min_bond_value
        && unlock > p.height + p.window + p.margin;
}

/**
 * Where a bond stands under bonded proof of work, for its card: the same
 * reading as the desktop wallet's (walletd `service_bonded::midstate_view`).
 *
 *   p        the node's /bond_params (`height` is the next block's)
 *   bond     { value, until }
 *   info     the node's /bond/:id answer, or null for a 404
 *   live     the bond's coin is unspent
 *   listed   on the legacy list (/legacy_bond/:id)
 *   left     signatures the owner key has left
 */
export function midstateStatus({ p, bond, info, live, listed, left }) {
    const out = { status: '', note: '', canRegister: false, canDelegate: false, record: null, legacy: !!listed };
    if (!p || p.height < p.register_height) return out;
    const r = info && info.record;
    if (r) {
        out.record = r;
        if (p.height >= r.eligible_until) {
            out.status = 'ended';
            out.note = `Its Midstate mining ended at block ${r.eligible_until}, ${p.margin} blocks before it unlocks.`;
            return out;
        }
        out.status = 'registered';
        out.canDelegate = left > 1;
        const who = r.mining_root ? `mining key ${r.mining_root.slice(0, 12)}…` : '';
        if (!r.mining_root) out.note = 'Registered with no miner: it does not mine until it is delegated.';
        else if (p.height >= r.delegate_until) out.note = `Its delegation to ${who} ended at block ${r.delegate_until}: delegate it again to mine.`;
        else if (p.height < r.eligible_from) out.note = `Registered: it mines with ${who} from block ${r.eligible_from}.`;
        else out.note = `Mines with ${who}: ${r.window_blocks} of the ${r.capacity} blocks a window its value covers at full subsidy.`;
        if ((info.queued || []).some((op) => op && op.Delegate)) out.note += ' A new delegation waits for the next block.';
        if (listed && !r.payout) out.note += ' It is on the legacy list but has no royalty address, so its royalties are never issued.';
        if (left <= 1) out.note += " Its owner key's last signature is kept for the unbond, so it cannot be delegated again.";
        return out;
    }
    if (info && (info.queued || []).length) {
        out.status = 'queued';
        out.note = 'Its registration with Midstate waits for the next block.';
        return out;
    }
    if (!live) return out;
    out.status = 'unregistered';
    const v = BigInt(bond.value);
    if ((v & (v - 1n)) !== 0n || Number(bond.value) < p.min_bond_value) {
        out.note = `Too small to register for Midstate mining: a bond needs ${p.min_bond_value} units now.`;
        return out;
    }
    if (!registrationOk(p, bond.value, bond.until)) {
        out.note = 'Too close to its unlock to register for Midstate mining.';
        return out;
    }
    if (left < 2) {
        out.note = 'Its owner key has too few signatures left to register: the last is kept for the unbond.';
        return out;
    }
    out.canRegister = true;
    out.note = listed
        ? 'On the legacy list: register it with Midstate to be paid its royalty, and to mine.'
        : `Not registered with Midstate. Registered and delegated to a mining key (your pool's, or your own node's), it lets that key keep the full subsidy of the blocks it authorizes once the taper starts at block ${p.taper_height}.`;
    return out;
}
