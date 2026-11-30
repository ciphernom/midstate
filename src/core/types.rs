use serde::{Deserialize, Deserializer, Serialize};
use super::mmr::UtxoAccumulator;


/// A stateless spending condition that governs a UTXO.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum Predicate {
    /// A compiled MidstateScript bytecode payload.
    Script { bytecode: Vec<u8> },
}

impl Predicate {
    /// Address = BLAKE3(bytecode). Every address is Pay-to-Script-Hash.
    pub fn address(&self) -> [u8; 32] {
        match self {
            Predicate::Script { bytecode } => hash(bytecode),
        }
    }

    /// Convenience: build a standard P2PK predicate.
    pub fn p2pk(owner_pk: &[u8; 32]) -> Self {
        Predicate::Script { bytecode: super::script::compile_p2pk(owner_pk) }
    }

    /// Extract owner_pk from a standard P2PK script, if it is one.
    pub fn owner_pk(&self) -> Option<[u8; 32]> {
        match self {
            Predicate::Script { bytecode } => {
                // P2PK: PUSH_DATA(32) + CHECKSIGVERIFY + PUSH_DATA(1) = 40 bytes
                if bytecode.len() == 40
                    && bytecode[0] == 0x01
                    && bytecode[1] == 32
                    && bytecode[2] == 0
                    && bytecode[35] == 0x32
                {
                    let mut pk = [0u8; 32];
                    pk.copy_from_slice(&bytecode[3..35]);
                    Some(pk)
                } else {
                    None
                }
            }
        }
    }
}

/// The proof provided to satisfy a Predicate.
#[derive(Clone, Debug, Serialize, PartialEq, Eq, Hash)]
pub enum Witness {
    /// Raw byte arrays pushed onto the stack before script execution.
    ScriptInputs(Vec<Vec<u8>>),
}

/// Maximum size of a single witness stack item at deserialization time.
/// Matches MAX_ITEM_SIZE from the script VM (131,072 bytes / 128 KB).
/// Rejects oversized items before they reach the script engine, preventing
/// multi-megabyte heap allocations from malicious P2P messages.
const MAX_WITNESS_ITEM_SIZE: usize = 131_072;

impl<'de> Deserialize<'de> for Witness {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        enum WitnessHelper {
            ScriptInputs(Vec<Vec<u8>>),
        }

        let helper = WitnessHelper::deserialize(deserializer)?;
        match helper {
            WitnessHelper::ScriptInputs(items) => {
                for (i, item) in items.iter().enumerate() {
                    if item.len() > MAX_WITNESS_ITEM_SIZE {
                        return Err(serde::de::Error::custom(format!(
                            "Witness stack item {} is {} bytes (max {})",
                            i, item.len(), MAX_WITNESS_ITEM_SIZE
                        )));
                    }
                }
                Ok(Witness::ScriptInputs(items))
            }
        }
    }
}

impl Witness {
    /// Convenience: P2PK witness from a single signature.
    pub fn sig(sig_bytes: Vec<u8>) -> Self {
        Witness::ScriptInputs(vec![sig_bytes])
    }
}

/// Hash a byte slice with BLAKE3 (truncated to 32 bytes — BLAKE3 native output).
pub fn hash(data: &[u8]) -> [u8; 32] {
    *blake3::hash(data).as_bytes()
}

/// Concatenate two byte slices and hash them with BLAKE3.
pub fn hash_concat(a: &[u8], b: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(a);
    hasher.update(b);
    *hasher.finalize().as_bytes()
}

/// Count the number of leading zero bits in a 32-byte hash
pub fn count_leading_zeros(hash: &[u8; 32]) -> u32 {
    let mut zeros = 0;
    for &byte in hash {
        if byte == 0 {
            zeros += 8;
        } else {
            zeros += byte.leading_zeros();
            break;
        }
    }
    zeros
}

/// Compute a standard P2PK address: BLAKE3(compile_p2pk(owner_pk)).
pub fn compute_address(owner_pk: &[u8; 32]) -> [u8; 32] {
    Predicate::p2pk(owner_pk).address()
}

/// Compute a coin ID that commits to address, value, and salt.
/// CoinID = BLAKE3(address || value_le_bytes || salt)
/// The UTXO set stores ONLY this 32-byte hash.
pub fn compute_coin_id(address: &[u8; 32], value: u64, salt: &[u8; 32]) -> [u8; 32] {
     let mut hasher = blake3::Hasher::new();
     hasher.update(address);
     hasher.update(&value.to_le_bytes());
     hasher.update(salt);
     *hasher.finalize().as_bytes()
}

/// Create a state thread commitment by hashing a value or data chunk with a salt.
pub fn compute_value_commitment(value: u64, blinding: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&value.to_le_bytes());
    hasher.update(blinding);
    *hasher.finalize().as_bytes()
}

/// Compute a commitment hash that binds inputs to outputs.
///
/// commitment = BLAKE3(NETWORK_MAGIC || coin_id_1 || ... || new_coin_id_1 || ... || salt)
pub fn compute_commitment(
    input_coins: &[[u8; 32]],
    new_coins: &[[u8; 32]],
    salt: &[u8; 32],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(NETWORK_MAGIC); 
    // Length-prefix both arrays to prevent boundary ambiguity:
    // without this, [A,B]+[C] and [A]+[B,C] hash identically.
    hasher.update(&(input_coins.len() as u32).to_le_bytes());
    for coin in input_coins {
        hasher.update(coin);
    }
    hasher.update(&(new_coins.len() as u32).to_le_bytes());
    for coin in new_coins {
        hasher.update(coin);
    }
    hasher.update(salt);
    *hasher.finalize().as_bytes()
}

/// Decompose a value into power-of-2 denominations (its binary representation).
pub fn decompose_value(mut value: u64) -> Vec<u64> {
    let mut parts = Vec::new();
    let mut bit = 1u64;
    while value > 0 {
        if value & 1 == 1 {
            parts.push(bit);
        }
        value >>= 1;
        if value > 0 {
            bit <<= 1;
        }
    }
    parts
}

/// Encodes a 32-byte address into a 72-character hex string with a 4-byte checksum.
pub fn encode_address_with_checksum(address: &[u8; 32]) -> String {
    let checksum_hash = hash(address);
    let checksum = &checksum_hash[0..4];

    let mut payload = Vec::with_capacity(36);
    payload.extend_from_slice(address);
    payload.extend_from_slice(checksum);

    hex::encode(payload)
}

/// Safely parses an address, automatically handling both legacy (64-char) 
/// and new checksummed (72-char) formats.
pub fn parse_address_flexible(s: &str) -> Result<[u8; 32], String> {
    if s.len() == 64 {
        // Legacy Format (No Checksum)
        let decoded = hex::decode(s).map_err(|e| format!("Invalid hex: {}", e))?;
        let mut addr = [0u8; 32];
        addr.copy_from_slice(&decoded);
        Ok(addr)
    } else if s.len() == 72 {
        // New Format (With Checksum)
        let decoded = hex::decode(s).map_err(|e| format!("Invalid hex: {}", e))?;
        
        let address: [u8; 32] = decoded[0..32].try_into().unwrap();
        let expected_checksum = &decoded[32..36];

        let actual_checksum_hash = hash(&address);
        let actual_checksum = &actual_checksum_hash[0..4];

        if expected_checksum != actual_checksum {
            return Err("Checksum mismatch! The address contains a typo.".to_string());
        }
        Ok(address)
    } else {
        Err(format!("Invalid address length: expected 64 or 72 characters, got {}", s.len()))
    }
}

/// The global consensus state
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct State {
    pub midstate: [u8; 32],
    pub coins: UtxoAccumulator,
    pub commitments: UtxoAccumulator,
    pub depth: u128,
    pub target: [u8; 32],
    pub height: u64,
    pub timestamp: u64,
    #[serde(default)]
    pub commitment_heights: im::HashMap<[u8; 32], u64>,
    // CHANGED: skip + default — the index is rebuilt from `commitment_heights`
    // at load time (see storage.rs::deserialize_state). Not part of the wire
    // format, not part of any consensus hash.
    #[serde(default, skip)]
    pub expirations: im::OrdMap<u64, Vec<[u8; 32]>>,
    /// Append-only log of historical block hashes for light client proofs
    #[serde(default)]
    pub chain_mmr: crate::core::mmr::MerkleMountainRange,
    pub header_hash: [u8; 32],
    #[serde(default)]
    pub burned_wots: UtxoAccumulator,
    /// The coinbase outputs not yet spendable: what coinbase maturity reads.
    /// Not part of any consensus hash (see [`CoinbaseWindow`]).
    #[serde(default)]
    pub coinbase_window: CoinbaseWindow,
    /// Bonded proof of work (`core::bonds`): registered bonds, the quota
    /// ring and the never-issued counter. Empty below
    /// `bonded_pow::REGISTER_HEIGHT`; committed by each block's seal from
    /// there. States saved before it existed load without it
    /// (`storage::deserialize_state`).
    #[serde(default)]
    pub bonds: crate::core::bonds::BondState,
}

/// The coinbase outputs of the last `COINBASE_MATURITY - 1` blocks, by the
/// height that mined them: the outputs a block may not spend yet.
///
/// # Reasoning
/// The UTXO set holds bare coin ids, so it cannot say which coin a coinbase
/// made, or when. Maturity only asks that of coins younger than
/// [`COINBASE_MATURITY`], so the window holds those and no more: memory in
/// proportion to 99 blocks' coinbases, not to the length of the chain. Even
/// at a thousand outputs a block, a busy pool's, that is under 10 MB.
///
/// It is a function of the last blocks alone, so every node holds the same
/// window for the same chain without it being in the state root. That is
/// what lets maturity arrive as a soft fork: no root changes.
///
/// Saved with the state as the per-height log; the id lookup is rebuilt as
/// it loads. A lookup is O(1), recording or retiring a block O(log n).
///
/// # Formal Specification
/// ```text
/// Invariant, for a state at height h (the next block to apply):
///   created_at(id) = Some(c)  ⇔  block c's coinbase created id
///                                 ∧ h - COINBASE_MATURITY < c < h
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "CoinbaseLog", into = "CoinbaseLog")]
pub struct CoinbaseWindow {
    /// Height → the coinbase ids that block created, in output order.
    by_height: im::OrdMap<u64, Vec<[u8; 32]>>,
    /// Coin id → the height that created it. Derived from `by_height`.
    created: im::HashMap<[u8; 32], u64>,
}

/// What a [`CoinbaseWindow`] saves: the per-height log alone.
#[derive(Serialize, Deserialize)]
struct CoinbaseLog {
    by_height: im::OrdMap<u64, Vec<[u8; 32]>>,
}

impl From<CoinbaseLog> for CoinbaseWindow {
    fn from(log: CoinbaseLog) -> Self {
        let mut created = im::HashMap::new();
        for (height, ids) in &log.by_height {
            for id in ids {
                created.insert(*id, *height);
            }
        }
        Self { by_height: log.by_height, created }
    }
}

impl From<CoinbaseWindow> for CoinbaseLog {
    fn from(window: CoinbaseWindow) -> Self {
        Self { by_height: window.by_height }
    }
}

impl CoinbaseWindow {
    /// The height whose coinbase created `coin_id`, if that is in the window.
    pub fn created_at(&self, coin_id: &[u8; 32]) -> Option<u64> {
        self.created.get(coin_id).copied()
    }

    /// Coinbase outputs in the window.
    pub fn len(&self) -> usize {
        self.created.len()
    }

    pub fn is_empty(&self) -> bool {
        self.created.is_empty()
    }

    /// Lowest and highest heights with outputs in the window.
    pub fn span(&self) -> Option<(u64, u64)> {
        Some((self.by_height.get_min()?.0, self.by_height.get_max()?.0))
    }

    /// Record the coinbase of the block at `height`.
    pub fn record(&mut self, height: u64, coin_ids: &[[u8; 32]]) {
        if coin_ids.is_empty() {
            return;
        }
        for id in coin_ids {
            self.created.insert(*id, height);
        }
        let mut ids = self.by_height.remove(&height).unwrap_or_default();
        ids.extend_from_slice(coin_ids);
        self.by_height.insert(height, ids);
    }

    /// Retire the outputs a block at `height` may spend: those mined at
    /// `height - COINBASE_MATURITY` or earlier.
    pub fn prune(&mut self, height: u64) {
        let Some(limit) = height.checked_sub(COINBASE_MATURITY) else { return };
        while let Some(&(oldest, _)) = self.by_height.get_min() {
            if oldest > limit {
                break;
            }
            for id in self.by_height.remove(&oldest).unwrap_or_default() {
                // An id spent and mined again later belongs to the later block.
                if self.created.get(&id) == Some(&oldest) {
                    self.created.remove(&id);
                }
            }
        }
    }
}

/// The Bitcoin block this chain is anchored to.
///
/// # Reasoning
/// Promoted out of `State::genesis()` so that code which must identify the
/// network *without any chain state* — notably DHT rendezvous key derivation,
/// which runs on a node with an empty database and zero peers — can reference
/// the same constant rather than duplicating the literal. A second copy would
/// be free to drift and silently partition discovery.
pub const BITCOIN_BLOCK_HASH: &str =
    "000000000000000000018f5ad5625d43356136c2e50c6dc18967a90a18f0af2e";

/// Height of the anchoring Bitcoin block.
pub const BITCOIN_BLOCK_HEIGHT: u64 = 938708;

/// Timestamp of the anchoring Bitcoin block.
pub const BITCOIN_BLOCK_TIME: u64 = 1772274770;

/// Stable 32-byte network identity.
///
/// # Reasoning
/// Compile-time constant derived solely from the Bitcoin anchor. Requires no
/// database, no peers, and no clock, which is precisely what makes it usable by
/// a node that has never synced. Testnets and hard forks that change the anchor
/// obtain a distinct identity with no further coordination.
///
/// # Formal Specification
///
/// ```text
/// Pre:  true
/// Post: anchor! = BLAKE3(BITCOIN_BLOCK_HASH as bytes)
///       #anchor! = 32
///       anchor! is constant across every node on the network
/// ```
///
/// # Safety / Invariants
/// - **Determinism:** any divergence in this value silently partitions peer
///   discovery, so it must never depend on local state or configuration.
pub fn network_anchor() -> [u8; 32] {
    hash(BITCOIN_BLOCK_HASH.as_bytes())
}

impl State {
    pub fn genesis() -> (Self, Vec<CoinbaseOutput>) {
        // Bitcoin block anchor — see the module-level constants above.
        // Height: 938708
        // Hash: 000000000000000000018f5ad5625d43356136c2e50c6dc18967a90a18f0af2e
        let anchor = network_anchor();

        // --- The Genesis Inscription ---
        // We embed this plaintext directly into the address and salt fields of 
        // the genesis coinbase outputs. This places the message permanently 
        // into the blockchain data on disk, while mathematically ensuring the 
        // initial coins are unspendable (burned).
        
        let mut chunk0 = [0u8; 32];
        chunk0.copy_from_slice(b"Harvest Now, Decrypt Later: The ");
        
        let mut chunk1 = [0u8; 32];
        chunk1.copy_from_slice(b"Quantum Era's Encryption Challen");
        
        let mut chunk2 = [0u8; 32];
        chunk2.copy_from_slice(b"ge (Published Feb 24, 2026, by R");
        
        let mut chunk3 = [0u8; 32];
        let last_part = b"BC Disruptors)";
        chunk3[..last_part.len()].copy_from_slice(last_part);

        // INITIAL_REWARD is 16. We use two outputs of 8 (both are powers of 2).
        let genesis_coinbase = vec![
            CoinbaseOutput {
                address: chunk0, // Plaintext!
                value: 536_870_912,
                salt: chunk1,    // Plaintext!
            },
            CoinbaseOutput {
                address: chunk2, // Plaintext!
                value: 536_870_912,
                salt: chunk3,    // Plaintext!
            }
        ];

        // Initial difficulty target (calibrated for ~60s blocks on baseline hardware)
        let target = [
            0x00, 0x11, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        ];
        let initial_midstate = hash_concat(&anchor, &BITCOIN_BLOCK_HEIGHT.to_le_bytes());

        let state = Self {
            midstate: initial_midstate,
            coins: UtxoAccumulator::new(),
            commitments: UtxoAccumulator::new(),           
            depth: 0,
            target,
            height: 0,
            timestamp: BITCOIN_BLOCK_TIME,
            commitment_heights: im::HashMap::new(),
            expirations: im::OrdMap::new(),
            chain_mmr: crate::core::mmr::MerkleMountainRange::new(),
            header_hash: initial_midstate,
             burned_wots: UtxoAccumulator::new(),
            coinbase_window: CoinbaseWindow::default(),
            bonds: Default::default(),
        };
        (state, genesis_coinbase)
    }

    /// The first block that may spend `coin_id`, while it is a coinbase
    /// output the next block (`self.height`) may not spend yet.
    ///
    /// # Reasoning
    /// Wallets ask this, not the consensus rule: it holds whether or not
    /// [`COINBASE_MATURITY_ACTIVATION_HEIGHT`] has passed. A spend takes a
    /// Commit, then a Reveal blocks later; one started just before activation
    /// would be refused when it landed after it. Holding fresh rewards from
    /// now on costs a miner at most `COINBASE_MATURITY` blocks' wait.
    pub fn coinbase_matures_at(&self, coin_id: &[u8; 32]) -> Option<u64> {
        let matures = self.coinbase_window.created_at(coin_id)?.saturating_add(COINBASE_MATURITY);
        (self.height < matures).then_some(matures)
    }
    
pub fn header(&self) -> BatchHeader {
    let v2 = is_v2_at(self.height);
    let coins_clone = self.coins.clone();
    let commitments_clone = self.commitments.clone();
    let smt_root = hash_concat(&coins_clone.root(v2), &commitments_clone.root(v2));
    let state_root = hash_concat(&smt_root, &self.chain_mmr.root(v2));

    BatchHeader {
        height: self.height,
        prev_midstate: [0u8; 32],
        post_tx_midstate: self.midstate,
        extension: Extension {
            nonce: 0,
            final_hash: self.header_hash,
        },
        timestamp: self.timestamp,
        target: self.target,
            state_root, 
            prev_header_hash: [0u8; 32], 
        }
    }
}
impl Batch {
    /// Compute header from full batch by replaying transaction commitments
    pub fn header(&self) -> BatchHeader {
        let mut midstate = self.prev_midstate;

        // 1. Replay transaction commitments
        for tx in &self.transactions {
            match tx {
                Transaction::Commit { commitment, .. } => {
                    midstate = hash_concat(&midstate, commitment);
                }
                Transaction::Reveal { inputs, outputs, salt, .. } | Transaction::Consolidate { inputs, outputs, salt, .. } => {
                    let mut hasher = blake3::Hasher::new();
                    for i in inputs { hasher.update(&i.coin_id()); }
                    for o in outputs { hasher.update(&o.hash_for_commitment()); }
                    hasher.update(salt);
                    let tx_hash = *hasher.finalize().as_bytes();
                    midstate = hash_concat(&midstate, &tx_hash);
                }
                Transaction::Bond(b) => {
                    midstate = hash_concat(&midstate, &crate::core::bonds::commit_hash(b));
                }
            }
        }

        // 2. Replay coinbase
        for cb in &self.coinbase {
            midstate = hash_concat(&midstate, &cb.coin_id());
        }

// 3. Hash in the state root (Bypass for legacy blocks!)
        if self.state_root != [0u8; 32] {
            midstate = hash_concat(&midstate, &self.state_root);
        }

        BatchHeader {
            height: 0, // Caller assigns this
            prev_header_hash: self.prev_header_hash,
            prev_midstate: self.prev_midstate,
            post_tx_midstate: midstate,
            extension: self.extension.clone(),
            timestamp: self.timestamp,
            target: self.target,
            state_root: self.state_root, 
        }
    }
}

// ── Value-bearing data structures ───────────────────────────────────────────


/// Cleartext output data carried in a transaction.
#[derive(Clone, Debug, serde::Serialize, PartialEq, Eq, Hash)] // <-- Removed serde::Deserialize here
pub enum OutputData {
    Standard {
        address: [u8; 32],
        value: u64,
        salt: [u8; 32],
    },
    /// A zero-value stateful output (State Thread) carrying a 32-byte data commitment.
    /// Used to provide "memory" to scripts across transactions. Scripts can read
    /// this value via OP_READ_INPUT_STATE.
    Confidential {
        address: [u8; 32],
        commitment: [u8; 32],
        salt: [u8; 32],
    },
    /// A provably unspendable data payload that is ignored by the UTXO SMT
    DataBurn {
        payload: Vec<u8>,
        value_burned: u64,
    }
}

// Manually implement Deserialize to enforce the payload size limit
impl<'de> Deserialize<'de> for OutputData {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        enum OutputDataHelper {
            Standard { address: [u8; 32], value: u64, salt: [u8; 32] },
            Confidential { address: [u8; 32], commitment: [u8; 32], salt: [u8; 32] },
            DataBurn { payload: Vec<u8>, value_burned: u64 },
        }

        let helper = OutputDataHelper::deserialize(deserializer)?;
        match helper {
            OutputDataHelper::Standard { address, value, salt } => {
                Ok(OutputData::Standard { address, value, salt })
            }
            OutputDataHelper::Confidential { address, commitment, salt } => {
                Ok(OutputData::Confidential { address, commitment, salt })
            }
            OutputDataHelper::DataBurn { payload, value_burned } => {
                if payload.len() > crate::core::MAX_BURN_DATA_SIZE {
                    return Err(serde::de::Error::custom(format!(
                        "DataBurn payload exceeds max size of {}", 
                        crate::core::MAX_BURN_DATA_SIZE
                    )));
                }
                Ok(OutputData::DataBurn { payload, value_burned })
            }
        }
    }
}

impl OutputData {
    /// Returns the Coin ID if this is a spendable UTXO (Standard or Confidential).
    pub fn coin_id(&self) -> Option<[u8; 32]> {
        match self {
            OutputData::Standard { address, value, salt } => {
                Some(compute_coin_id(address, *value, salt))
            }
            OutputData::Confidential { address, commitment, salt } => {
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"CONFIDENTIAL");
                hasher.update(address);
                hasher.update(commitment);
                hasher.update(salt);
                Some(*hasher.finalize().as_bytes())
            }
            OutputData::DataBurn { .. } => None,
        }
    }

    /// The hash used when computing the transaction commitment. 
    /// Burns must be committed to so they cannot be tampered with in the mempool.
    pub fn hash_for_commitment(&self) -> [u8; 32] {
        match self {
            OutputData::Standard { address, value, salt } => {
                compute_coin_id(address, *value, salt)
            }
            OutputData::Confidential { address, commitment, salt } => {
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"CONFIDENTIAL");
                hasher.update(address);
                hasher.update(commitment);
                hasher.update(salt);
                *hasher.finalize().as_bytes()
            }
            OutputData::DataBurn { payload, value_burned } => {
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"DATABURN");
                hasher.update(&value_burned.to_le_bytes());
                hasher.update(payload);
                *hasher.finalize().as_bytes()
            }
        }
    }

    /// Returns the visible value. State Thread (Confidential) outputs always 
    /// return 0 as they are used for logic continuity rather than value transfer.
    pub fn value(&self) -> u64 {
        match self {
            OutputData::Standard { value, .. } => *value,
            OutputData::Confidential { .. } => 0,
            OutputData::DataBurn { value_burned, .. } => *value_burned,
        }
    }

    pub fn address(&self) -> [u8; 32] {
        match self {
            OutputData::Standard { address, .. } => *address,
            OutputData::Confidential { address, .. } => *address,
            OutputData::DataBurn { .. } => [0u8; 32],
        }
    }

    pub fn salt(&self) -> [u8; 32] {
        match self {
            OutputData::Standard { salt, .. } => *salt,
            OutputData::Confidential { salt, .. } => *salt,
            OutputData::DataBurn { .. } => [0u8; 32],
        }
    }

    /// Returns the commitment hash for confidential outputs, None otherwise.
    pub fn commitment(&self) -> Option<[u8; 32]> {
        match self {
            OutputData::Confidential { commitment, .. } => Some(*commitment),
            _ => None,
        }
    }

    pub fn is_confidential(&self) -> bool {
        matches!(self, OutputData::Confidential { .. })
    }

    /// Returns true if this output type is allowed to have a value of zero.
    /// (Confidential state threads and DataBurns are special cases.)
    pub fn allows_zero_value(&self) -> bool {
        matches!(self, OutputData::Confidential { .. } | OutputData::DataBurn { .. })
    }
}

/// Cleartext input preimage carried in a reveal transaction.
/// Proves what value a coin holds by revealing the preimage of its coin_id.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct InputReveal {
    pub predicate: Predicate,
    pub value: u64,
    pub salt: [u8; 32],
    /// For spending a State Thread (Confidential UTXO), the spender must provide 
    /// the existing state commitment so the node can reconstruct the coin_id
    #[serde(default)]
    pub commitment: Option<[u8; 32]>,
}

impl InputReveal {
    pub fn coin_id(&self) -> [u8; 32] {
        match self.commitment {
            Some(ref c) => {
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"CONFIDENTIAL");
                hasher.update(&self.predicate.address());
                hasher.update(c);
                hasher.update(&self.salt);
                *hasher.finalize().as_bytes()
            }
            None => compute_coin_id(&self.predicate.address(), self.value, &self.salt),
        }
    }
}

/// Coinbase output carried in a Batch. Same validation rules as OutputData.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoinbaseOutput {
    pub address: [u8; 32],
    pub value: u64,
    pub salt: [u8; 32],
}

impl CoinbaseOutput {
    pub fn coin_id(&self) -> [u8; 32] {
        compute_coin_id(&self.address, self.value, &self.salt)
    }
}

// ── Transaction ─────────────────────────────────────────────────────────────

/// A transaction is either a Commit or a Reveal
///
/// Serialized by hand (below) only to give [`Transaction::Bond`] a second key
/// in human-readable formats; the binary encoding is exactly the derived one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Transaction {
    /// Phase 1: Register a commitment binding inputs to outputs.
    Commit {
        commitment: [u8; 32],
        spam_nonce: u64,
    },

    /// Phase 2: Reveal and execute the spend with signatures.
    Reveal {
        /// Preimages proving what each input coin contains.
        inputs: Vec<InputReveal>,
        /// Matches 1:1 with inputs, replacing the old `signatures: Vec<Vec<u8>>`
        witnesses: Vec<Witness>,
        /// New coins to create. Value + salt revealed for validation, then discarded.
        outputs: Vec<OutputData>,
        /// Salt used when computing the commitment.
        salt: [u8; 32],
    },
    
    /// Dust-sweep: Compress thousands of siblings into a single output using 1 signature.
    Consolidate {
        /// Up to MAX_CONSOLIDATE_INPUTS preimages all sharing the SAME address
        inputs: Vec<InputReveal>,
        /// A single signature authenticating the commitment for all inputs
        witness: Witness,
        /// New coins to create (usually a single MSS output)
        outputs: Vec<OutputData>,
        /// Salt used when computing the commitment.
        salt: [u8; 32],
    },

    /// Bonded proof of work (`core::bonds`): bond registrations and
    /// delegations, and the seal that ends every block from
    /// `bonded_pow::REGISTER_HEIGHT`. Appended last, so every other variant
    /// keeps its encoding, and invalid in any block below that height.
    Bond(crate::core::bonds::BondTx),
}

// ── Transaction encoding ──────────────────────────────────────────────────
//
// The binary form (bincode: storage, the network, sizes) is what the derive
// would give: variant index, then fields in order. The human-readable form
// (JSON: RPC, templates) is the derive's too, except for `Bond`, which also
// carries its midstate fold item under a `Commit` key:
//
//   {"Bond": {...}, "Commit": {"commitment": <fold item>}}
//
// Midwimble rebuilds a midstate block's fold from its JSON to merge-mine it
// (`auxpow::ParentTemplate::from_midstate_json`) and to prove anchors in it
// (`anchor::midstate_fold_items`). Its parser reads a `Commit` key as an item
// to fold and fails on kinds it does not know, so with the alias every
// Midwimble release folds a bonded block correctly, unchanged. Nothing trusts
// the alias: midstate recomputes the item, and a wrong one only makes
// Midwimble's own check against the node's mining hash fail. On input the
// alias is accepted and ignored.

impl Serialize for Transaction {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{SerializeMap, SerializeStructVariant};
        match self {
            Transaction::Commit { commitment, spam_nonce } => {
                let mut v = s.serialize_struct_variant("Transaction", 0, "Commit", 2)?;
                v.serialize_field("commitment", commitment)?;
                v.serialize_field("spam_nonce", spam_nonce)?;
                v.end()
            }
            Transaction::Reveal { inputs, witnesses, outputs, salt } => {
                let mut v = s.serialize_struct_variant("Transaction", 1, "Reveal", 4)?;
                v.serialize_field("inputs", inputs)?;
                v.serialize_field("witnesses", witnesses)?;
                v.serialize_field("outputs", outputs)?;
                v.serialize_field("salt", salt)?;
                v.end()
            }
            Transaction::Consolidate { inputs, witness, outputs, salt } => {
                let mut v = s.serialize_struct_variant("Transaction", 2, "Consolidate", 4)?;
                v.serialize_field("inputs", inputs)?;
                v.serialize_field("witness", witness)?;
                v.serialize_field("outputs", outputs)?;
                v.serialize_field("salt", salt)?;
                v.end()
            }
            Transaction::Bond(b) if s.is_human_readable() => {
                #[derive(Serialize)]
                struct FoldAlias {
                    commitment: [u8; 32],
                }
                let mut m = s.serialize_map(Some(2))?;
                m.serialize_entry("Bond", b)?;
                m.serialize_entry("Commit", &FoldAlias { commitment: crate::core::bonds::commit_hash(b) })?;
                m.end()
            }
            Transaction::Bond(b) => s.serialize_newtype_variant("Transaction", 3, "Bond", b),
        }
    }
}

/// The derived binary decoding.
#[derive(Deserialize)]
#[serde(rename = "Transaction")]
enum TransactionWire {
    Commit { commitment: [u8; 32], spam_nonce: u64 },
    Reveal { inputs: Vec<InputReveal>, witnesses: Vec<Witness>, outputs: Vec<OutputData>, salt: [u8; 32] },
    Consolidate { inputs: Vec<InputReveal>, witness: Witness, outputs: Vec<OutputData>, salt: [u8; 32] },
    Bond(crate::core::bonds::BondTx),
}

/// The human-readable decoding: one variant key, or `Bond` with its alias.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TransactionJson {
    #[serde(rename = "Commit", default)]
    commit: Option<CommitJson>,
    #[serde(rename = "Reveal", default)]
    reveal: Option<RevealJson>,
    #[serde(rename = "Consolidate", default)]
    consolidate: Option<ConsolidateJson>,
    #[serde(rename = "Bond", default)]
    bond: Option<crate::core::bonds::BondTx>,
}

#[derive(Deserialize)]
struct CommitJson {
    commitment: [u8; 32],
    #[serde(default)]
    spam_nonce: Option<u64>,
}

#[derive(Deserialize)]
struct RevealJson {
    inputs: Vec<InputReveal>,
    witnesses: Vec<Witness>,
    outputs: Vec<OutputData>,
    salt: [u8; 32],
}

#[derive(Deserialize)]
struct ConsolidateJson {
    inputs: Vec<InputReveal>,
    witness: Witness,
    outputs: Vec<OutputData>,
    salt: [u8; 32],
}

impl<'de> Deserialize<'de> for Transaction {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        if !d.is_human_readable() {
            return Ok(match TransactionWire::deserialize(d)? {
                TransactionWire::Commit { commitment, spam_nonce } => Transaction::Commit { commitment, spam_nonce },
                TransactionWire::Reveal { inputs, witnesses, outputs, salt } => {
                    Transaction::Reveal { inputs, witnesses, outputs, salt }
                }
                TransactionWire::Consolidate { inputs, witness, outputs, salt } => {
                    Transaction::Consolidate { inputs, witness, outputs, salt }
                }
                TransactionWire::Bond(b) => Transaction::Bond(b),
            });
        }
        let j = TransactionJson::deserialize(d)?;
        match (j.bond, j.commit, j.reveal, j.consolidate) {
            (Some(b), _, None, None) => Ok(Transaction::Bond(b)),
            (None, Some(c), None, None) => Ok(Transaction::Commit {
                commitment: c.commitment,
                spam_nonce: c.spam_nonce.ok_or_else(|| D::Error::missing_field("spam_nonce"))?,
            }),
            (None, None, Some(r), None) => Ok(Transaction::Reveal {
                inputs: r.inputs,
                witnesses: r.witnesses,
                outputs: r.outputs,
                salt: r.salt,
            }),
            (None, None, None, Some(c)) => Ok(Transaction::Consolidate {
                inputs: c.inputs,
                witness: c.witness,
                outputs: c.outputs,
                salt: c.salt,
            }),
            _ => Err(D::Error::custom("a transaction has exactly one kind")),
        }
    }
}

impl Transaction {
    /// Coin IDs this transaction spends.
    pub fn input_coin_ids(&self) -> Vec<[u8; 32]> {
        match self {
            Transaction::Commit { .. } | Transaction::Bond(_) => vec![],
            Transaction::Reveal { inputs, .. } | Transaction::Consolidate { inputs, .. } => {
                inputs.iter().map(|i| i.coin_id()).collect()
            }
        }
    }

    /// Output coin IDs this transaction creates.
    pub fn output_coin_ids(&self) -> Vec<[u8; 32]> {
        match self {
            Transaction::Commit { .. } | Transaction::Bond(_) => vec![],
            Transaction::Reveal { outputs, .. } | Transaction::Consolidate { outputs, .. } => {
                outputs.iter().filter_map(|o| o.coin_id()).collect()
            }
        }
    }

    /// Fee = sum(input values) - sum(output values). Zero for Commit.
    /// Fee paid by this transaction, as inputs minus outputs.
    ///
    /// # Reasoning
    ///
    /// The fee is implicit in this model: it is whatever the inputs exceed the
    /// outputs by, never an explicit field. That works because every output's
    /// contribution to the value side is readable.
    ///
    /// `OutputData::Confidential` contributes zero, and that is correct rather
    /// than a limitation. Despite the name it is not a hidden-value output —
    /// it is a zero-value **state thread**, carrying a 32-byte data commitment
    /// that scripts read through `OP_READ_INPUT_STATE` to thread state from one
    /// transaction to the next. It carries data, not money. A stateful covenant
    /// spending 100 into `[Standard 96, Confidential(state)]` really does pay a
    /// fee of 4.
    ///
    /// The name is a trap and has already caused one incorrect "fix" to this
    /// function, on the assumption that the variant meant Elements-style
    /// confidential transactions and that the fee was therefore unknowable.
    /// Making this return 0 whenever a state thread is present would report no
    /// fee for every stateful covenant transaction, which the mempool's own
    /// fee floor then rejects — disabling stateful covenants entirely at the
    /// relay layer. Do not do that. Consider renaming the variant to
    /// `StateThread`.
    ///
    /// # Formal Specification
    ///
    /// ```text
    /// Pre: true (pure; reads no state)
    ///
    /// Post:
    ///   tx = Commit(_)  ⇒ fee! = 0
    ///   otherwise       ⇒ fee! = Σ value(tx.inputs) − Σ value(tx.outputs)
    ///
    ///   where value(Standard{v})     = v
    ///         value(Confidential{..}) = 0        (state thread; carries no value)
    ///         value(DataBurn{v})      = v
    ///
    ///   ∀ tx • fee!(tx) ≤ Σ value(tx.inputs)     (never overstates)
    ///   Σ outputs > Σ inputs ⇒ fee! = 0          (saturates; consensus rejects
    ///                                             the transaction separately)
    /// ```
    ///
    /// ```zed
    ///     Fee
    ///     ----------------
    ///     ΞTransaction
    ///     fee! : ℕ
    ///
    ///     pre  true
    ///
    ///     post fee! = if is_commit(θTransaction) then 0
    ///                 else max(0, (Σ i : inputs • i.value)
    ///                             − (Σ o : outputs • value(o)))
    /// ```
    ///
    /// # Safety / Invariants
    ///
    /// - **Never overstate.** A reported fee is an upper bound on what a miner
    ///   may claim and a sort key the mempool trusts.
    /// - **Saturating, not wrapping.** Outputs exceeding inputs is a consensus
    ///   violation caught in `validate_transaction`; here it must yield `0`
    ///   rather than underflow into an enormous fee.
    /// - **Zero-value outputs are legitimate.** State threads and `DataBurn`
    ///   both rely on it; see `allows_zero_value`.
    pub fn fee(&self) -> u64 {
        match self {
            Transaction::Commit { .. } | Transaction::Bond(_) => 0,
            Transaction::Reveal { inputs, outputs, .. } | Transaction::Consolidate { inputs, outputs, .. } => {
                let in_sum = inputs.iter()
                    .try_fold(0u64, |acc, i| acc.checked_add(i.value))
                    .unwrap_or(u64::MAX);
                let out_sum = outputs.iter()
                    .try_fold(0u64, |acc, o| acc.checked_add(o.value()))
                    .unwrap_or(u64::MAX);
                in_sum.saturating_sub(out_sum)
            }
        }
    }
}

/// Proof of sequential work with checkpoint witnesses
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Extension {
    pub nonce: u64,
    pub final_hash: [u8; 32],
}

/// A batch of transactions plus proof of work
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Batch {
    /// The midstate of the previous batch this one extends
    pub prev_midstate: [u8; 32],
    pub transactions: Vec<Transaction>,
    pub extension: Extension,
    /// Coinbase outputs with revealed values. Each must be a power of 2.
    #[serde(default)]
    pub coinbase: Vec<CoinbaseOutput>,
    /// Block timestamp (seconds since Unix epoch)
    pub timestamp: u64,
    /// Target this batch was mined against
    pub target: [u8; 32],
    /// Explicitly commit to the state
    #[serde(default)]
    pub state_root: [u8; 32],
    pub prev_header_hash: [u8; 32], 
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BatchHeader {
    pub height: u64,
    pub prev_midstate: [u8; 32],
    pub post_tx_midstate: [u8; 32],
    pub extension: Extension,
    pub timestamp: u64,
    pub target: [u8; 32],
    pub state_root: [u8; 32],
    pub prev_header_hash: [u8; 32], 
}

/// Length of `BatchHeader::to_record`.
pub const HEADER_RECORD_LEN: usize = 216;

impl BatchHeader {
    /// Every field, fixed-size, in a fixed order (integers little-endian):
    /// the records of the saved-headers file, where a fixed size puts any
    /// height at a known offset, and what header checkpoints hash. Unlike
    /// `compute_header_hash`, the input to the proof of work, it leaves out
    /// nothing: not `height`, not `prev_midstate`.
    pub fn to_record(&self) -> [u8; HEADER_RECORD_LEN] {
        let mut r = [0u8; HEADER_RECORD_LEN];
        r[0..8].copy_from_slice(&self.height.to_le_bytes());
        r[8..40].copy_from_slice(&self.prev_midstate);
        r[40..72].copy_from_slice(&self.post_tx_midstate);
        r[72..80].copy_from_slice(&self.extension.nonce.to_le_bytes());
        r[80..112].copy_from_slice(&self.extension.final_hash);
        r[112..120].copy_from_slice(&self.timestamp.to_le_bytes());
        r[120..152].copy_from_slice(&self.target);
        r[152..184].copy_from_slice(&self.state_root);
        r[184..216].copy_from_slice(&self.prev_header_hash);
        r
    }

    pub fn from_record(r: &[u8; HEADER_RECORD_LEN]) -> Self {
        let u64_at = |i: usize| u64::from_le_bytes(r[i..i + 8].try_into().expect("8 bytes"));
        let h32_at = |i: usize| -> [u8; 32] { r[i..i + 32].try_into().expect("32 bytes") };
        BatchHeader {
            height: u64_at(0),
            prev_midstate: h32_at(8),
            post_tx_midstate: h32_at(40),
            extension: Extension { nonce: u64_at(72), final_hash: h32_at(80) },
            timestamp: u64_at(112),
            target: h32_at(120),
            state_root: h32_at(152),
            prev_header_hash: h32_at(184),
        }
    }

    /// Whether `next` follows this header on its chain.
    pub fn is_followed_by(&self, next: &BatchHeader) -> bool {
        next.prev_header_hash == self.extension.final_hash && next.prev_midstate == self.post_tx_midstate
    }
}

pub fn compute_header_hash(header: &BatchHeader) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&header.prev_header_hash);
    hasher.update(&header.post_tx_midstate);
    hasher.update(&header.state_root);
    hasher.update(&header.timestamp.to_le_bytes());
    hasher.update(&header.target);
    *hasher.finalize().as_bytes()
}


// ── Protocol constants ──────────────────────────────────────────────────────
pub const MAX_BURN_DATA_SIZE: usize = 80; // OP_RETURN analog - keep small for consensus reasons
pub const NETWORK_MAGIC: &[u8] = b"MIDSTATE_MAINNET_V1";
pub const COMMIT_REPLAY_FIX_ACTIVATION_HEIGHT: u64 = 110_000; 

pub const V2_ACTIVATION_HEIGHT: u64 = 100_000; 
pub const COMMIT_WEIGHT_ACTIVATION_HEIGHT: u64 = 101_000; //ties commits pow to block weight, preventing tragedy of commons. 

/// Activation height for the commit-weight cap (see `COMMIT_WEIGHT_CAP_NUM`).
///
/// # Reasoning
/// The uncapped commit bonus introduced at `COMMIT_WEIGHT_ACTIVATION_HEIGHT`
/// lets a fork's weight be dominated by re-included Commits rather than by
/// Proof-of-Work. Commits are gossiped in cleartext and cost an attacker
/// nothing to collect, and a commitment already sealed in one fork is still
/// absent from a competing fork's `commitments` set — so the same Commit work
/// can be counted on both sides of a reorg. The honest chain accrues those
/// bonuses spread over up to `COMMITMENT_TTL` blocks; an attacker can pack the
/// identical set into a handful of private blocks and claim the same weight.
///
/// Measured on mainnet at ~height 232_600, a block carried ~1.05e8 work while
/// one Commit was credited 2^24 = 1.68e7 — about 16% of a full block. A block
/// filled to `MAX_BATCH_COMMITS` would therefore carry ~3.35e10, equivalent to
/// roughly 318 blocks of Proof-of-Work. The attack is unavailable at current
/// transaction volume simply because too few live Commits exist; it becomes
/// available precisely when the chain succeeds.
///
/// # Safety / Invariants
/// - **Consensus-critical:** every node must apply the cap at exactly this
///   height or the chain splits. Scheduled far ahead of the current tip to give
///   operators a long upgrade window.
pub const COMMIT_WEIGHT_CAP_ACTIVATION_HEIGHT: u64 = 300_000;

/// Numerator/denominator of the maximum Commit bonus, as a fraction of the
/// block's own Proof-of-Work.
///
/// # Reasoning
/// Set to 1/4. The bonus exists to break ties in favour of Commit-including
/// blocks and to remove the free-rider incentive to omit them, and 25% of a
/// block's work is decisive for both. It is far too small to let banked or
/// re-included Commits outrun honest hashpower: after the cap, out-weighting
/// the honest chain requires a majority of Proof-of-Work again, as Nakamoto
/// consensus intends.
pub const COMMIT_WEIGHT_CAP_NUM: u128 = 1;
pub const COMMIT_WEIGHT_CAP_DEN: u128 = 4;

/// Activation height for the lower commit-weight cap
/// (`COMMIT_WEIGHT_CAP_V2_NUM` / `COMMIT_WEIGHT_CAP_V2_DEN`): bonded PoW's
/// Stage A, the hard fork every node takes anyway.
///
/// # Reasoning
/// A 1/4 cap still lets cheap work buy weight. A Commit's 2^24 credit is
/// BLAKE3, while a block's work is the Walk: at mainnet difficulty (~1.05e8
/// per block) two self-mined 24-bit Commits, seconds on one CPU core, fill
/// the cap. An attacker who always does that out-weighs honest blocks that
/// carry no Commits with 1/(2 + 1/4) = 44.4% of the hashpower, not a majority.
///
/// # Safety / Invariants
/// - **Consensus-critical:** applied by `block_weight` from exactly this
///   height; below it the 1/4 cap (or none) applies as before.
pub const COMMIT_WEIGHT_CAP_V2_ACTIVATION_HEIGHT: u64 = crate::core::bonded_pow::REGISTER_HEIGHT;

/// The commit bonus from `COMMIT_WEIGHT_CAP_V2_ACTIVATION_HEIGHT`: at most
/// 1/64 of the block's own Proof-of-Work.
///
/// # Reasoning
/// - **Majority again, near enough.** With the bonus always maxed out, an
///   attacker needs 1/(2 + 1/64) = 64/129 ≈ 49.6% of the hashpower.
/// - **Ties still go to the block that carries Commits.** Two blocks on the
///   same parent have the same target (it depends only on the height and the
///   parent's timestamp), so the same Proof-of-Work: any bonus at all decides
///   between them, and 1/64 of a block is well above one hash.
/// - **The inclusion incentive is unchanged in kind.** At mainnet difficulty
///   one Commit (2^24) already exceeds 1/64 of a block, as two exceed 1/4, so
///   the bonus was, and stays, earned by the first Commit or two.
pub const COMMIT_WEIGHT_CAP_V2_NUM: u128 = 1;
pub const COMMIT_WEIGHT_CAP_V2_DEN: u128 = 64;

/// Activation height for `OP_SUM_INPUT_VALUE`.
///
/// # Reasoning
/// Before this height the opcode is `InvalidOpcode`, so a node on old rules and
/// a node on new rules agree byte-for-byte about every historical block. From
/// this height covenants can express per-transaction value rules instead of
/// per-coin ones.
///
/// This closes a fund-loss bug in the limit-order covenant. The old script
/// required `outputs_back_to_self + max_claim >= OP_INPUT_VALUE`, which held
/// for each coin individually but not for a set: a taker spending several of a
/// maker's covenant coins in one transaction satisfied every input against the
/// same single remainder output and kept the difference. The desktop wallet
/// splits one ask into several covenant coins, so the exposure was real rather
/// than theoretical.
///
/// Shares the activation height of the commit-weight cap so operators have one
/// upgrade deadline rather than two.
///
/// # Safety / Invariants
/// - **Consensus-critical:** every node must gate at exactly this height.
pub const COVENANT_SUM_ACTIVATION_HEIGHT: u64 = COMMIT_WEIGHT_CAP_ACTIVATION_HEIGHT;

/// Activation height for the v6 opcode bank: `OP_NIP`, `OP_TUCK`, `OP_NOT`,
/// `OP_LESS_THAN` and `OP_MERKLE_VERIFY`.
///
/// # Reasoning
/// `OP_MERKLE_VERIFY` is the reason this bank exists. A Merkle proof written in
/// script costs a flat 60 bytes per level, because the language has no jumps
/// and must unroll the walk. Measured against a script-written Merkle ledger:
/// depth 1 compiles to 486 B and each further level adds exactly 60, reaching
/// 966 B of the 1024 B limit at depth 9. That caps such a ledger at 512 rows —
/// a script-size artifact, not a protocol rule. Verifying a proof in one opcode
/// makes depth a function of witness size instead, and returns roughly half the
/// script budget to the contract.
///
/// The four stack and comparison opcodes ride along because they are cheap and
/// the bank costs one upgrade deadline either way. `OP_NIP` in particular lets
/// the compiler clean up macro arguments in one byte instead of two.
///
/// # Safety / Invariants
/// - **Consensus-critical (hard fork):** every node must gate at exactly
///   this height.
/// - Equal to [`WALK_ACTIVATION_HEIGHT`] (checked at compile time): every
///   node upgrades for the Walk anyway, so both share one deadline. Moved
///   forward from 400,000 in v6.2.0; v6.0.0 to v6.1.1 still gate at 400,000.
pub const V6_ACTIVATION_HEIGHT: u64 = 371_500;
#[cfg(not(feature = "fast-mining"))]
const _: () = assert!(V6_ACTIVATION_HEIGHT == WALK_ACTIVATION_HEIGHT);

/// True iff a state at the given height should hash with V2 rules.
/// Single source of truth for V2 activation across the codebase.
#[inline]
pub fn is_v2_at(height: u64) -> bool {
    height >= V2_ACTIVATION_HEIGHT
}

#[cfg(not(feature = "fast-mining"))]
pub const EXTENSION_ITERATIONS: u64 = 1_000_000;
#[cfg(feature = "fast-mining")]
pub const EXTENSION_ITERATIONS: u64 = 100;

/// Activation height for Midstate Walk (`core::walk`), the proof of work that
/// replaces the `EXTENSION_ITERATIONS` BLAKE3 chain.
///
/// # Reasoning
/// The BLAKE3 chain needs 32 bytes of state per nonce, so a GPU runs tens of
/// thousands of nonces at once and the network's hashrate became a GPU
/// fleet's. Midstate Walk gives every attempt a 256 KiB scratchpad, a program
/// drawn from the data, and 64-bit multiply, divide and AES rounds: what a
/// CPU core (a Raspberry Pi 5's included) has and a GPU thread does not.
///
/// Every block keeps the proof of work in force at its height for ever: a
/// node verifies block `h` with [`pow_algo_at`]`(h)`, so history below this
/// height still validates with the BLAKE3 chain.
///
/// # Safety / Invariants
/// - **Consensus-critical (hard fork):** every node must switch at exactly
///   this height; nodes that have not upgraded reject the first Walk block.
/// - Moved forward from 420,000: scheduled about 9,400 blocks (~6.6 days)
///   past the tip at the time of writing (~362,060). The v6 opcode bank
///   (`V6_ACTIVATION_HEIGHT`) activates at the same height. Releases v6.0.0
///   to v6.1.1 still switch at 420,000.
/// - Midwimble mirrors it as `MIDSTATE_WALK_ACTIVATION_HEIGHT`.
#[cfg(not(feature = "fast-mining"))]
pub const WALK_ACTIVATION_HEIGHT: u64 = 371_500;
/// Test builds switch after a handful of blocks, so tests cross the boundary.
#[cfg(feature = "fast-mining")]
pub const WALK_ACTIVATION_HEIGHT: u64 = 20;

/// Difficulty reset at [`WALK_ACTIVATION_HEIGHT`]: from that height the ASERT
/// target is multiplied by `2^WALK_TARGET_SHIFT`.
///
/// # Reasoning
/// A new proof of work changes the network's attempts per second at a stroke
/// (GPUs drop out; a CPU core tries hundreds of Walk nonces a second against
/// ~15 BLAKE3-chain nonces). ASERT would absorb the change, but only at one
/// doubling per `ASERT_HALF_LIFE` of drift, so the first blocks would take
/// hours. Shifting the target is the same as moving ASERT's schedule by
/// `WALK_TARGET_SHIFT` half-lives: it keeps the rule a pure function of
/// (height, timestamp), and ASERT corrects whatever error the estimate has.
///
/// The value is `round(log2(chain attempts/s before the fork ÷ expected Walk
/// attempts/s after it))`. At ~height 354,000 the network made ~9.2M chain
/// attempts/s; 3 expects ~1.1M Walk attempts/s at the switch, about 3,500
/// CPU cores at ~320 attempts/s each (4 expects half that). **Re-measure
/// both sides before release.** Erring high gives fast blocks for an hour or
/// two; erring low gives slow ones for several hours.
#[cfg(not(feature = "fast-mining"))]
pub const WALK_TARGET_SHIFT: i64 = 3;
/// Test builds: a fast-mining Walk attempt costs about what a fast-mining
/// chain attempt does, so no reset.
#[cfg(feature = "fast-mining")]
pub const WALK_TARGET_SHIFT: i64 = 0;

/// Which proof of work a block uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PowAlgo {
    /// `EXTENSION_ITERATIONS` sequential BLAKE3 hashes (`extension::create_extension`).
    Blake3Chain,
    /// Midstate Walk (`core::walk`).
    Walk,
}

impl PowAlgo {
    /// The name miners and RPC clients see (`"blake3-chain"`, `"walk"`).
    pub fn name(self) -> &'static str {
        match self {
            PowAlgo::Blake3Chain => "blake3-chain",
            PowAlgo::Walk => "walk",
        }
    }

    /// The algorithm a [`PowAlgo::name`] names.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "blake3-chain" => Some(PowAlgo::Blake3Chain),
            "walk" => Some(PowAlgo::Walk),
            _ => None,
        }
    }
}

/// The proof of work that block `height` must carry. Single source of truth
/// for the switch.
#[inline]
pub fn pow_algo_at(height: u64) -> PowAlgo {
    if height >= WALK_ACTIVATION_HEIGHT {
        PowAlgo::Walk
    } else {
        PowAlgo::Blake3Chain
    }
}

/// Maximum number of Reveals (actual value transfers) per batch
pub const MAX_BATCH_REVEALS: usize = 500;

/// Maximum inputs for a consolidate tx
pub const MAX_CONSOLIDATE_INPUTS: usize = 8192;

/// Maximum number of Commits per batch. High limit to prevent bottlenecks.
pub const MAX_BATCH_COMMITS: usize = 2_000;

// ── Difficulty adjustment ───────────────────────────────────────────────────

pub const TARGET_BLOCK_TIME: u64 = 60;
/// ASERT half-life in seconds. Difficulty halves (or doubles) for every
/// half-life of drift between actual and ideal elapsed time since genesis.
pub const ASERT_HALF_LIFE: i64 = 4 * 60 * 60; // 4 hours (240 blocks)
/// Maximum number of recent timestamps kept for median-time-past validation
/// and timestamp window management in the node layer.
pub const DIFFICULTY_LOOKBACK: u64 = 60;
pub const MEDIAN_TIME_PAST_WINDOW: usize = 11;
/// Commitment time-to-live in blocks. A commitment must be revealed within
/// this window or it expires and is garbage-collected from state.
///
/// Defends against the free-option 
/// state-bloat attack where an attacker mines 0-fee Commits endlessly.
pub const COMMITMENT_TTL: u64 = 1000;

/// Blocks behind tip before checkpoints are pruned from stored batches.
/// Pruning reclaims ~32 KB per block (~98% of batch storage). Pruned batches
/// remain fully verifiable via full-chain recomputation in verify_extension.
///
/// Note on pruning safety:
/// Blocks older than PRUNE_DEPTH are considered finalized for pruning purposes.
/// Their UTXO state is fully captured in the rolling UtxoAccumulator + commitments.
/// Therefore it is consensus-safe to delete the raw batch data.
///
/// However, the network must retain at least one or two archival nodes
/// that do not prune, so that new peers can still perform a full genesis sync.
pub const PRUNE_DEPTH: u64 = 1000;


pub const V4_ACTIVATION_HEIGHT: u64 = 163_675;
pub const TIMEWARP_FIX_ACTIVATION_HEIGHT: u64 = 250_000;

/// Soft-fork activation for the per-input Consolidate predicate tightening:
///
///   * **Per-input Consolidate predicate evaluation** — a Consolidate executed
///     its shared predicate only against `inputs[0]`'s context, so coins 2..N
///     guarded by a covenant reading per-input value/state were spent without
///     their own conditions being checked; from this height the predicate is
///     evaluated against every input.
///
/// This is a *tightening*: every block valid under the new rule is valid under
/// the old one, so non-upgraded nodes continue to follow the upgraded majority
/// chain — a soft fork, not a hard fork. No state-root formula changes. It is
/// sound as a soft fork because the verdict depends only on the predicate
/// bytecode, which every node sees identically for a given transaction.
///
/// IMPORTANT: set this to a height comfortably ahead of the network tip at
/// release time so the super-majority of hashpower upgrades before activation.
pub const V5_ACTIVATION_HEIGHT: u64 = 340_000;

/// Activation height for the one-time-key (WOTS/MSS) reuse *rejection*.
///
/// This was originally folded into `V5_ACTIVATION_HEIGHT` (340_000), but the
/// check reads each node's local `SPENT_ADDRESSES_TABLE`, which is NOT part of
/// the state root and is populated inconsistently across the sync, orphan and
/// peer-relay paths (audit finding K1): a block containing reuse is rejected by
/// one node, ghost-healed and accepted by another, so enforcing at 340_000 would
/// split the chain rather than act as a clean soft fork. The same deferral also
/// prevents the rule from invalidating the "Bounty Hunter" burn, which is itself
/// a second signature by the reused key.
///
/// It is therefore deferred (u64::MAX = never) until the spent-key set is folded
/// into the state root, so every node computes the same verdict deterministically.
/// Setting a real height here REQUIRES that consensus-state change to ship first.
pub const REUSE_ENFORCE_ACTIVATION_HEIGHT: u64 = u64::MAX;

pub const COMMIT_POW_WINDOW: u64 = 1000;

/// Blocks a coinbase output waits before it may be spent: the coinbase of
/// block `h` is spendable from block `h + COINBASE_MATURITY`.
///
/// # Reasoning
/// A reorg takes the reward of every block it abandons out of existence, and
/// with it every transaction downstream of that reward. An ordinary
/// transaction is mined again on the new chain; one spending a reward that is
/// gone never can be, and whoever was paid from it loses the payment. Making
/// a reward wait until its block is buried keeps that loss from spreading.
///
/// 100 blocks, as Bitcoin and midwimble use (midwimble's
/// `COINBASE_MATURITY`): about 100 minutes at one-minute blocks.
#[cfg(not(feature = "fast-mining"))]
pub const COINBASE_MATURITY: u64 = 100;
/// Test builds: three blocks, as midwimble's fast-mining builds.
#[cfg(feature = "fast-mining")]
pub const COINBASE_MATURITY: u64 = 3;

/// Activation height for coinbase maturity (see [`COINBASE_MATURITY`]).
///
/// # Reasoning
/// A soft fork: the rule only refuses blocks, so every block valid under it
/// is valid to a node that does not know it, and those nodes keep following
/// the upgraded chain. Nothing it reads is in the state root, and the root
/// does not change. Rewards mined just before this height are held too:
/// from here on a block may not spend any reward fewer than
/// `COINBASE_MATURITY` blocks old, whenever it was mined.
///
/// # Safety / Invariants
/// - **Consensus-critical:** every node must start enforcing at exactly this
///   height. Scheduled about two weeks past the tip at the time of writing
///   (~380,430), so miners can upgrade first; a majority of hashpower must
///   have upgraded by then, or a block an old miner builds on an immature
///   reward splits the chain.
#[cfg(not(feature = "fast-mining"))]
pub const COINBASE_MATURITY_ACTIVATION_HEIGHT: u64 = 400_000;
/// Test builds cross it after a few dozen blocks.
#[cfg(feature = "fast-mining")]
pub const COINBASE_MATURITY_ACTIVATION_HEIGHT: u64 = 40;

// The window keeps a block's coinbase until it matures, which takes at least
// one block more than the block it was mined in.
const _: () = assert!(COINBASE_MATURITY >= 2);

// ── Economics ───────────────────────────────────────────────────────────────

/// Blocks per year at TARGET_BLOCK_TIME seconds per block.
pub const BLOCKS_PER_YEAR: u64 = 365 * 24 * 3600 / TARGET_BLOCK_TIME; 

/// Initial block reward in value units (2^30).
pub const INITIAL_REWARD: u64 = 1_073_741_824;

pub const MAX_TX_INPUTS: usize = 256;
pub const MAX_TX_OUTPUTS: usize = 256;
/// Maximum size of a single signature in bytes.
/// WOTS = 576, MSS(height=20) = 1280. Pad for safety.
pub const MAX_SIGNATURE_SIZE: usize = 1_536;
/// Cap on total signature verifications per batch to prevent CPU exhaustion.
/// 100 txs × 256 inputs = 25,600 WOTS verifications ≈ 15B hashes — too much.
/// 1,024 total inputs keeps verification under ~600M hashes (~0.5s).
pub const MAX_BATCH_INPUTS: usize = 1_024;

/// Cap on total outputs per batch to strictly bound worst-case block size 
/// and prevent exceeding the 10MB P2P message limit.
pub const MAX_BATCH_OUTPUTS: usize = 10_000;

/// Block reward value at a given height. Halves every BLOCKS_PER_YEAR, minimum 1.
pub fn block_reward(height: u64) -> u64 {
    let halvings = height / BLOCKS_PER_YEAR;
    INITIAL_REWARD >> halvings.min(30)
}

/// First height paid the floor reward of 1 unit. The halvings end here, and
/// issuance continues as a tail of 1 unit per block, forever.
pub const TAIL_EMISSION_HEIGHT: u64 = 30 * BLOCKS_PER_YEAR;

/// Everything the halving schedule issues before the tail begins, genesis
/// included: 525,600 × (2^31 − 2) = 1,128,717,404,337,600 units, about
/// 1,051,200 gMDS. This is the figure listing sites ask for as "max supply";
/// strictly the tail makes supply unbounded, by 525,600 units a year.
pub const SCHEDULED_SUPPLY: u64 = cumulative_reward(TAIL_EMISSION_HEIGHT);

/// Sum of the block rewards of heights `0..blocks`: everything issued by a
/// chain of `blocks` blocks, the (burned) genesis reward included. Fees are not
/// issuance — they move existing value to the miner — so this is the chain's
/// gross supply before burns.
///
/// Closed form, one step per halving era rather than one per block: the reward
/// is constant within an era, and from era 30 on it sits at the floor of 1.
///
/// ```text
/// Pre:  true
/// Post: result = Σ_{h=0}^{blocks-1} block_reward(h), saturating at u64::MAX
/// ```
pub const fn cumulative_reward(blocks: u64) -> u64 {
    let mut total: u64 = 0;
    let mut era: u64 = 0;
    loop {
        let start = era * BLOCKS_PER_YEAR;
        if start >= blocks {
            return total;
        }
        if era >= 30 {
            // Floor reward of 1 from here on: one unit per remaining block.
            return total.saturating_add(blocks - start);
        }
        let end = if blocks < start + BLOCKS_PER_YEAR { blocks } else { start + BLOCKS_PER_YEAR };
        total = total.saturating_add((end - start) * (INITIAL_REWARD >> era));
        era += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_deterministic() {
        assert_eq!(hash(b"hello"), hash(b"hello"));
    }

    #[test]
    fn hash_different_inputs_differ() {
        assert_ne!(hash(b"hello"), hash(b"world"));
    }

    #[test]
    fn hash_empty_input() {
        let h = hash(b"");
        assert_ne!(h, [0u8; 32]); // BLAKE3 of empty is defined, not zero
    }

    #[test]
    fn hash_concat_not_commutative() {
        let a = b"alpha";
        let b = b"beta";
        assert_ne!(hash_concat(a, b), hash_concat(b, a));
    }

    #[test]
    fn hash_concat_vs_manual() {
        // hash_concat(a,b) should equal BLAKE3(a || b)
        let a = b"foo";
        let b = b"bar";
        let expected = {
            let mut h = blake3::Hasher::new();
            h.update(a);
            h.update(b);
            *h.finalize().as_bytes()
        };
        assert_eq!(hash_concat(a, b), expected);
    }

    // ── compute_address ─────────────────────────────────────────────────

    #[test]
    fn compute_address_deterministic() {
        let pk = [0xAA; 32];
        assert_eq!(compute_address(&pk), compute_address(&pk));
    }

    #[test]
    fn compute_address_is_hash_of_script() {
        let pk = [0xBB; 32];
        assert_eq!(compute_address(&pk), hash(&crate::core::script::compile_p2pk(&pk)));
    }

    // ── compute_coin_id ─────────────────────────────────────────────────

    #[test]
    fn coin_id_deterministic() {
        let addr = [1u8; 32];
        let salt = [2u8; 32];
        assert_eq!(
            compute_coin_id(&addr, 16, &salt),
            compute_coin_id(&addr, 16, &salt),
        );
    }

    #[test]
    fn coin_id_differs_by_value() {
        let addr = [1u8; 32];
        let salt = [2u8; 32];
        assert_ne!(
            compute_coin_id(&addr, 8, &salt),
            compute_coin_id(&addr, 16, &salt),
        );
    }

    #[test]
    fn coin_id_differs_by_salt() {
        let addr = [1u8; 32];
        assert_ne!(
            compute_coin_id(&addr, 8, &[0u8; 32]),
            compute_coin_id(&addr, 8, &[1u8; 32]),
        );
    }

    #[test]
    fn coin_id_differs_by_address() {
        let salt = [2u8; 32];
        assert_ne!(
            compute_coin_id(&[0u8; 32], 8, &salt),
            compute_coin_id(&[1u8; 32], 8, &salt),
        );
    }

    // ── compute_commitment ──────────────────────────────────────────────

    #[test]
    fn commitment_deterministic() {
        let inputs = vec![[1u8; 32]];
        let outputs = vec![[2u8; 32]];
        let salt = [3u8; 32];
        assert_eq!(
            compute_commitment(&inputs, &outputs, &salt),
            compute_commitment(&inputs, &outputs, &salt),
        );
    }

    #[test]
    fn commitment_differs_with_different_salt() {
        let inputs = vec![[1u8; 32]];
        let outputs = vec![[2u8; 32]];
        assert_ne!(
            compute_commitment(&inputs, &outputs, &[0u8; 32]),
            compute_commitment(&inputs, &outputs, &[1u8; 32]),
        );
    }

    // ── decompose_value ─────────────────────────────────────────────────

    #[test]
    fn decompose_zero() {
        assert!(decompose_value(0).is_empty());
    }

    #[test]
    fn decompose_power_of_two() {
        assert_eq!(decompose_value(16), vec![16]);
        assert_eq!(decompose_value(1), vec![1]);
    }

    #[test]
    fn decompose_sums_correctly() {
        for v in [1, 7, 15, 100, 255, 1023, 65535] {
            let parts = decompose_value(v);
            assert_eq!(parts.iter().sum::<u64>(), v);
            for &p in &parts {
                assert!(p.is_power_of_two());
            }
        }
    }

    #[test]
    fn decompose_all_unique() {
        let parts = decompose_value(255);
        let mut sorted = parts.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(parts.len(), sorted.len(), "decomposition should have unique denominations");
    }

    // ── block_reward ────────────────────────────────────────────────────

    #[test]
    fn block_reward_initial() {
        assert_eq!(block_reward(0), INITIAL_REWARD);
    }

    #[test]
    fn block_reward_first_halving() {
        assert_eq!(block_reward(BLOCKS_PER_YEAR), INITIAL_REWARD / 2);
    }

    #[test]
    fn block_reward_floor_at_one() {
        assert_eq!(block_reward(u64::MAX), 1);
        assert_eq!(block_reward(BLOCKS_PER_YEAR * 100), 1);
    }

    #[test]
    fn block_reward_monotonically_decreasing() {
        let mut prev = block_reward(0);
        for era in 1..=10 {
            let r = block_reward(BLOCKS_PER_YEAR * era);
            assert!(r <= prev);
            prev = r;
        }
    }

    // ── cumulative_reward / SCHEDULED_SUPPLY ────────────────────────────

    #[test]
    fn cumulative_reward_matches_summing_every_block() {
        // Walk every height through the last halving and two years of tail,
        // checking the closed form at era boundaries and inside eras.
        let last = TAIL_EMISSION_HEIGHT + 2 * BLOCKS_PER_YEAR;
        let mut sum: u64 = 0;
        for h in 0..=last {
            let at_boundary = h % BLOCKS_PER_YEAR <= 1 || h % BLOCKS_PER_YEAR == BLOCKS_PER_YEAR - 1;
            if at_boundary || h % 99_991 == 0 {
                assert_eq!(cumulative_reward(h), sum, "blocks = {h}");
            }
            sum += block_reward(h);
        }
        assert_eq!(cumulative_reward(last + 1), sum);
    }

    #[test]
    fn scheduled_supply_is_the_halving_total() {
        assert_eq!(BLOCKS_PER_YEAR, 525_600);
        assert_eq!(SCHEDULED_SUPPLY, 525_600 * ((1u64 << 31) - 2));
        assert_eq!(SCHEDULED_SUPPLY, 1_128_717_404_337_600);
        assert_eq!(block_reward(TAIL_EMISSION_HEIGHT - 1), 2);
        assert_eq!(block_reward(TAIL_EMISSION_HEIGHT), 1);
        // The tail adds exactly one unit per block.
        assert_eq!(cumulative_reward(TAIL_EMISSION_HEIGHT + 1000), SCHEDULED_SUPPLY + 1000);
    }

    #[test]
    fn cumulative_reward_saturates_instead_of_overflowing() {
        assert_eq!(cumulative_reward(0), 0);
        assert_eq!(cumulative_reward(1), INITIAL_REWARD);
        assert_eq!(cumulative_reward(u64::MAX), u64::MAX);
    }

    // ── OutputData / InputReveal / CoinbaseOutput coin_id ───────────────

    #[test]
    fn output_data_coin_id() {
        let o = OutputData::Standard { address: [1u8; 32], value: 8, salt: [2u8; 32] };
        assert_eq!(o.coin_id(), Some(compute_coin_id(&[1u8; 32], 8, &[2u8; 32])));
    }

    #[test]
    fn confidential_coin_id_differs_from_standard() {
        let addr = [1u8; 32];
        let salt = [2u8; 32];
        let commitment = compute_value_commitment(8, &[0xAA; 32]);
        let std = OutputData::Standard { address: addr, value: 8, salt };
        let conf = OutputData::Confidential { address: addr, commitment, salt };
        assert_ne!(std.coin_id(), conf.coin_id());
        assert!(conf.coin_id().is_some());
    }

    #[test]
    fn confidential_value_is_zero() {
        let o = OutputData::Confidential {
            address: [1u8; 32],
            commitment: [2u8; 32],
            salt: [3u8; 32],
        };
        assert_eq!(o.value(), 0);
        assert!(o.is_confidential());
        assert!(o.commitment().is_some());
    }

    #[test]
    fn confidential_address_and_salt() {
        let addr = [0xAA; 32];
        let salt = [0xBB; 32];
        let o = OutputData::Confidential { address: addr, commitment: [0; 32], salt };
        assert_eq!(o.address(), addr);
        assert_eq!(o.salt(), salt);
    }

    #[test]
    fn confidential_hash_for_commitment_matches_coin_id() {
        let o = OutputData::Confidential {
            address: [1u8; 32],
            commitment: [2u8; 32],
            salt: [3u8; 32],
        };
        assert_eq!(o.hash_for_commitment(), o.coin_id().unwrap());
    }

    #[test]
    fn state_thread_output_contributes_no_value_to_the_fee() {
        // `Confidential` is a zero-value state thread, not a hidden-value
        // output. It carries a data commitment for OP_READ_INPUT_STATE, so it
        // contributes nothing to the value side and the fee is simply whatever
        // the inputs exceed the *other* outputs by.
        //
        // The old version of this test was named `fee_zero_with_confidential_output`
        // and asserted 0, on the assumption that the value was hidden and the
        // fee therefore unknowable. It is not hidden; it is zero.

        // Degenerate case: everything goes to the miner.
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&[0u8; 32]), value: 100, salt: [0u8; 32] , commitment: None }],
            witnesses: vec![Witness::sig(vec![])],
            outputs: vec![OutputData::Confidential {
                address: [0u8; 32],
                commitment: [0u8; 32],
                salt: [0u8; 32],
            }],
            salt: [0u8; 32],
        };
        assert_eq!(tx.fee(), 100, "a zero-value output leaves the whole input as fee");

        // Realistic case: a stateful covenant carries value forward alongside
        // its state. This is the one that must not regress — reporting 0 here
        // would put every stateful spend below the mempool's fee floor.
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&[0u8; 32]), value: 100, salt: [0u8; 32] , commitment: None }],
            witnesses: vec![Witness::sig(vec![])],
            outputs: vec![
                OutputData::Standard { address: [1u8; 32], value: 96, salt: [1u8; 32] },
                OutputData::Confidential {
                    address: [0u8; 32],
                    commitment: [0xAB; 32],
                    salt: [0u8; 32],
                },
            ],
            salt: [0u8; 32],
        };
        assert_eq!(tx.fee(), 4, "state thread must not swallow the fee calculation");
    }

    #[test]
    fn standard_not_confidential() {
        let o = OutputData::Standard { address: [0; 32], value: 1, salt: [0; 32] };
        assert!(!o.is_confidential());
        assert!(o.commitment().is_none());
    }

    #[test]
    fn compute_value_commitment_deterministic() {
        let c1 = compute_value_commitment(100, &[0xAA; 32]);
        let c2 = compute_value_commitment(100, &[0xAA; 32]);
        assert_eq!(c1, c2);
    }

    #[test]
    fn compute_value_commitment_differs_by_value() {
        assert_ne!(
            compute_value_commitment(100, &[0xAA; 32]),
            compute_value_commitment(101, &[0xAA; 32]),
        );
    }

    #[test]
    fn compute_value_commitment_differs_by_blinding() {
        assert_ne!(
            compute_value_commitment(100, &[0xAA; 32]),
            compute_value_commitment(100, &[0xBB; 32]),
        );
    }

    #[test]
    fn input_reveal_coin_id_uses_address() {
        let pk = [0xAA; 32];
        let ir = InputReveal { predicate: Predicate::p2pk(&pk), value: 4, salt: [0u8; 32] , commitment: None };
        let expected_addr = Predicate::p2pk(&pk).address();
        assert_eq!(ir.coin_id(), compute_coin_id(&expected_addr, 4, &[0u8; 32]));
    }

    #[test]
    fn coinbase_output_coin_id() {
        let cb = CoinbaseOutput { address: [5u8; 32], value: 16, salt: [6u8; 32] };
        assert_eq!(cb.coin_id(), compute_coin_id(&[5u8; 32], 16, &[6u8; 32]));
    }

    // ── Transaction methods ─────────────────────────────────────────────

    #[test]
    fn commit_fee_is_zero() {
        let tx = Transaction::Commit { commitment: [0u8; 32], spam_nonce: 0 };
        assert_eq!(tx.fee(), 0);
        assert!(tx.input_coin_ids().is_empty());
        assert!(tx.output_coin_ids().is_empty());
    }

    #[test]
    fn reveal_fee_computed() {
        let tx = Transaction::Reveal {
            inputs: vec![InputReveal { predicate: Predicate::p2pk(&[0u8; 32]), value: 10, salt: [0u8; 32] , commitment: None }],
            witnesses: vec![Witness::sig(vec![])],
            outputs: vec![OutputData::Standard { address: [0u8; 32], value: 8, salt: [0u8; 32] }],
            salt: [0u8; 32],
        };
        assert_eq!(tx.fee(), 2);
    }

    #[test]
    fn reveal_input_output_coin_ids() {
        let input = InputReveal { predicate: Predicate::p2pk(&[1u8; 32]), value: 8, salt: [2u8; 32] , commitment: None };
        let output = OutputData::Standard { address: [3u8; 32], value: 4, salt: [4u8; 32] };
        let tx = Transaction::Reveal {
            inputs: vec![input.clone()],
            witnesses: vec![Witness::sig(vec![])],
            outputs: vec![output.clone()],
            salt: [0u8; 32],
        };
        assert_eq!(tx.input_coin_ids(), vec![input.coin_id()]);
        assert_eq!(tx.output_coin_ids(), vec![output.coin_id().unwrap()]);
    }

    // ── State::genesis ──────────────────────────────────────────────────

    #[test]
    fn genesis_deterministic() {
        let (s1, cb1) = State::genesis();
        let (s2, cb2) = State::genesis();
        assert_eq!(s1.midstate, s2.midstate);
        assert_eq!(s1.height, 0);
        assert_eq!(cb1.len(), cb2.len());
        for (a, b) in cb1.iter().zip(cb2.iter()) {
            assert_eq!(a.coin_id(), b.coin_id());
        }
    }

    #[test]
    fn genesis_coinbase_values_sum_to_initial_reward() {
        let (_, cb) = State::genesis();
        let total: u64 = cb.iter().map(|c| c.value).sum();
        assert_eq!(total, INITIAL_REWARD);
    }

    #[test]
    fn genesis_coinbase_all_power_of_two() {
        let (_, cb) = State::genesis();
        for c in &cb {
            assert!(c.value.is_power_of_two(), "coinbase value {} not power of 2", c.value);
        }
    }

    // ── Coinbase maturity window ────────────────────────────────────────

    fn coinbase_ids(height: u64, n: u8) -> Vec<[u8; 32]> {
        (0..n).map(|i| hash_concat(&height.to_le_bytes(), &[i])).collect()
    }

    /// Driven the way `apply_batch` drives it (record block h, then prune
    /// for block h + 1), the window holds exactly the rewards the next block
    /// may not spend, and no more.
    #[test]
    fn the_window_holds_exactly_the_immature_rewards() {
        let mut w = CoinbaseWindow::default();
        let next = 3 * COINBASE_MATURITY;
        for h in 0..next {
            w.record(h, &coinbase_ids(h, 2));
            w.prune(h + 1);
            assert!(w.len() as u64 <= 2 * (COINBASE_MATURITY - 1), "bounded at height {h}");
        }
        for c in 0..next {
            let immature = next < c + COINBASE_MATURITY;
            for id in coinbase_ids(c, 2) {
                assert_eq!(w.created_at(&id), immature.then_some(c), "block {c}");
            }
        }
        assert_eq!(w.len() as u64, 2 * (COINBASE_MATURITY - 1));
        assert_eq!(w.span(), Some((next - COINBASE_MATURITY + 1, next - 1)));
    }

    /// A reward id spent and paid again by a later coinbase is the later
    /// block's: retiring the earlier block leaves it in the window.
    #[test]
    fn a_reward_paid_again_belongs_to_the_later_block() {
        let mut w = CoinbaseWindow::default();
        let id = [7u8; 32];
        w.record(10, &[id]);
        w.record(11, &[id]);
        w.prune(10 + COINBASE_MATURITY);
        assert_eq!(w.created_at(&id), Some(11));
        w.prune(11 + COINBASE_MATURITY);
        assert_eq!(w.created_at(&id), None);
        assert!(w.is_empty());
        assert_eq!(w.span(), None);
    }

    /// The window saves as its per-height log alone, and comes back with
    /// the id lookup rebuilt.
    #[test]
    fn the_window_saves_its_log_and_rebuilds_the_lookup() {
        let mut w = CoinbaseWindow::default();
        w.record(5, &coinbase_ids(5, 3));
        w.record(6, &coinbase_ids(6, 1));
        let bytes = bincode::serialize(&w).unwrap();
        // Map length, then per height: key, list length, 32 bytes an id.
        assert_eq!(bytes.len(), 8 + (8 + 8 + 3 * 32) + (8 + 8 + 32));
        let back: CoinbaseWindow = bincode::deserialize(&bytes).unwrap();
        assert_eq!(back.len(), 4);
        for id in coinbase_ids(5, 3) {
            assert_eq!(back.created_at(&id), Some(5));
        }
        assert_eq!(back.created_at(&coinbase_ids(6, 1)[0]), Some(6));
    }

    /// `coinbase_matures_at` counts from the block that mined the reward,
    /// says nothing of coins no coinbase made, and nothing once the next
    /// block may spend it.
    #[test]
    fn coinbase_matures_at_counts_from_the_mining_block() {
        let (mut st, _) = State::genesis();
        let id = [9u8; 32];
        st.coinbase_window.record(49, &[id]);
        st.height = 50;
        assert_eq!(st.coinbase_matures_at(&id), Some(49 + COINBASE_MATURITY));
        assert_eq!(st.coinbase_matures_at(&[1u8; 32]), None, "not a reward");
        st.height = 49 + COINBASE_MATURITY;
        assert_eq!(st.coinbase_matures_at(&id), None, "spendable once COINBASE_MATURITY blocks deep");
    }

    /// Adding the window changed no consensus hash: the header a state
    /// commits to is the same with or without it.
    #[test]
    fn the_window_is_in_no_consensus_hash() {
        let (mut st, _) = State::genesis();
        let before = st.header();
        st.coinbase_window.record(0, &coinbase_ids(0, 4));
        let after = st.header();
        assert_eq!(compute_header_hash(&before), compute_header_hash(&after));
        assert_eq!(before.state_root, after.state_root);
    }
}

/// `Transaction::Bond` encodings: bincode is the derive's for every variant,
/// JSON adds the fold-item alias Midwimble's parsers read, and both round-trip.
#[cfg(test)]
mod bond_encoding_tests {
    use super::*;
    use crate::core::bonds::{commit_hash, BondTx, MineAuth};

    /// What `#[derive(Serialize)]` gave `Transaction` before the hand-written
    /// impl, with `Bond` appended.
    #[derive(Serialize)]
    enum Derived {
        Commit { commitment: [u8; 32], spam_nonce: u64 },
        #[allow(dead_code)]
        Reveal { inputs: Vec<InputReveal>, witnesses: Vec<Witness>, outputs: Vec<OutputData>, salt: [u8; 32] },
        #[allow(dead_code)]
        Consolidate { inputs: Vec<InputReveal>, witness: Witness, outputs: Vec<OutputData>, salt: [u8; 32] },
        Bond(BondTx),
    }

    fn seal() -> BondTx {
        BondTx::Seal { mine: Some(MineAuth { bond_id: [1; 32], delegate_seq: 2 }), root: [3; 32], sig: vec![4, 5] }
    }

    /// Midwimble's `auxpow::tx_fold_item`, on the JSON it reads.
    fn midwimble_fold_item(tx: &serde_json::Value) -> Option<[u8; 32]> {
        let c = tx.get("Commit")?;
        let bytes: Vec<u8> = c["commitment"].as_array()?.iter().map(|b| b.as_u64().unwrap() as u8).collect();
        bytes.try_into().ok()
    }

    #[test]
    fn binary_encoding_is_the_derived_one() {
        let commit = Transaction::Commit { commitment: [9; 32], spam_nonce: 77 };
        assert_eq!(
            bincode::serialize(&commit).unwrap(),
            bincode::serialize(&Derived::Commit { commitment: [9; 32], spam_nonce: 77 }).unwrap()
        );
        let bond = Transaction::Bond(seal());
        let bytes = bincode::serialize(&bond).unwrap();
        assert_eq!(bytes, bincode::serialize(&Derived::Bond(seal())).unwrap());
        assert_eq!(&bytes[..4], &3u32.to_le_bytes(), "Bond is variant 3");
        assert_eq!(bincode::deserialize::<Transaction>(&bytes).unwrap(), bond);
        let back: Transaction = bincode::deserialize(&bincode::serialize(&commit).unwrap()).unwrap();
        assert_eq!(back, commit);
    }

    #[test]
    fn json_carries_the_fold_item_for_midwimble() {
        let commit = Transaction::Commit { commitment: [9; 32], spam_nonce: 77 };
        let cj = serde_json::to_value(&commit).unwrap();
        assert_eq!(cj, serde_json::to_value(Derived::Commit { commitment: [9; 32], spam_nonce: 77 }).unwrap());
        assert_eq!(serde_json::from_value::<Transaction>(cj).unwrap(), commit);

        let b = seal();
        let tx = Transaction::Bond(b.clone());
        let j = serde_json::to_value(&tx).unwrap();
        assert_eq!(midwimble_fold_item(&j), Some(commit_hash(&b)));
        assert_eq!(serde_json::from_value::<Transaction>(j.clone()).unwrap(), tx);
        // Without the alias, as the derive would write it, it reads too.
        let plain = serde_json::to_value(Derived::Bond(b.clone())).unwrap();
        assert_eq!(serde_json::from_value::<Transaction>(plain).unwrap(), tx);
        // A wrong alias is ignored, not trusted.
        let mut wrong = j;
        wrong["Commit"]["commitment"] = serde_json::to_value([0u8; 32]).unwrap();
        assert_eq!(serde_json::from_value::<Transaction>(wrong).unwrap(), tx);
        // Two kinds, or none, is not a transaction.
        assert!(serde_json::from_str::<Transaction>("{}").is_err());
        assert!(serde_json::from_str::<Transaction>(r#"{"Commit":{"commitment":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}}"#).is_err());
        assert!(serde_json::from_str::<Transaction>(r#"{"Other":{}}"#).is_err());
    }

    #[test]
    fn a_batch_header_folds_bond_transactions_like_apply() {
        let mut state = State::genesis().0;
        let batch = Batch {
            prev_midstate: state.midstate,
            prev_header_hash: state.header_hash,
            transactions: vec![Transaction::Bond(seal())],
            extension: Extension { nonce: 0, final_hash: [0; 32] },
            coinbase: vec![],
            timestamp: 0,
            target: [0xff; 32],
            state_root: [0; 32],
        };
        crate::core::transaction::apply_transaction(&mut state, &batch.transactions[0]).unwrap();
        assert_eq!(batch.header().post_tx_midstate, state.midstate);
        // Round trip through JSON, as a pool or Midwimble hands a template back.
        let j = serde_json::to_string(&batch).unwrap();
        let back: Batch = serde_json::from_str(&j).unwrap();
        assert_eq!(back.header().post_tx_midstate, state.midstate);
    }
}
