use crate::core::types::{Batch, Transaction, hash_concat};
use std::collections::HashSet;

/// False Positive Rate = 1 / FPR_INVERSE (1 in 1,000,000)
const FPR_INVERSE: u64 = 1_000_000;
/// Golomb-Rice parameter: 2^P ≈ FPR_INVERSE. For 1,000,000, P = 20.
const P: u8 = 20; 

pub struct CompactFilter {
    pub data: Vec<u8>,
}

impl CompactFilter {
    
    /// Returns the canonical set of items that `build` will fold into the
    /// filter for `batch`. The element count is `items_in(batch).len()`.
    /// 
    /// Single source of truth: `build` should call this internally, and any
    /// caller that needs the count alongside the filter (light client push,
    /// GetFilters RPC) should call it here. Drift between filter contents
    /// and reported element count is a consensus break for light clients.
    pub fn items_in(batch: &Batch) -> HashSet<[u8; 32]> {
        let mut items = HashSet::new();
        for tx in &batch.transactions {
            match tx {
                Transaction::Commit { commitment, .. } => {
                    items.insert(*commitment);
                }
                Transaction::Reveal { inputs, outputs, .. }
                | Transaction::Consolidate { inputs, outputs, .. } => {
                    for input in inputs {
                        items.insert(input.coin_id());
                        items.insert(input.predicate.address());
                    }
                    for output in outputs {
                        if let Some(cid) = output.coin_id() {
                            items.insert(cid);
                        }
                        items.insert(output.address());
                    }
                }
                // A wallet watching its bond coin finds the blocks that
                // register, delegate or mine with it.
                Transaction::Bond(b) => match b {
                    crate::core::bonds::BondTx::Register { opening, .. } => {
                        items.insert(opening.coin_id());
                        items.insert(opening.address());
                    }
                    crate::core::bonds::BondTx::Delegate { bond_id, .. } => {
                        items.insert(*bond_id);
                    }
                    crate::core::bonds::BondTx::Seal { mine, .. } => {
                        if let Some(m) = mine {
                            items.insert(m.bond_id);
                        }
                    }
                },
            }
        }
        for cb in &batch.coinbase {
            items.insert(cb.coin_id());
            items.insert(cb.address);
        }
        items
    }
    
    /// Build a Golomb-Coded Set filter for a given Batch
    pub fn build(batch: &Batch) -> Self {
        // 1. Get the canonical item set. HashSet already deduplicates, so the
        // explicit sort+dedup the old code did is now subsumed by collection.
        let items = Self::items_in(batch);
        let n = items.len() as u64;
        if n == 0 {
            return Self { data: vec![] };
        }

        // 2. Hash items into a uniform distribution [0, N * FPR]
        let modulus = n * FPR_INVERSE;
        let mut hashes: Vec<u64> = items.into_iter().map(|item| {
            // Key the hash with the block's final_hash to prevent precomputation attacks
            let h = hash_concat(&batch.extension.final_hash, &item);
            let raw = u64::from_le_bytes(h[..8].try_into().unwrap());
            raw % modulus
        }).collect();

        // 3. Sort hashes to encode deltas
        hashes.sort();

        // 4. Golomb-Rice encoding of the deltas
        let mut writer = BitWriter::new();
        let mut last = 0u64;
        for h in hashes {
            let diff = h - last;
            encode_golomb(&mut writer, diff);
            last = h;
        }

        Self { data: writer.into_bytes() }
    }
}

// ── Bit Fiddling Helpers ────────────────────────────────────────────────────

struct BitWriter {
    buffer: Vec<u8>,
    current_byte: u8,
    bits_in_byte: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self { buffer: Vec::new(), current_byte: 0, bits_in_byte: 0 }
    }

    fn write_bit(&mut self, bit: bool) {
        if bit {
            self.current_byte |= 1 << (7 - self.bits_in_byte);
        }
        self.bits_in_byte += 1;
        if self.bits_in_byte == 8 {
            self.buffer.push(self.current_byte);
            self.current_byte = 0;
            self.bits_in_byte = 0;
        }
    }

    fn write_bits(&mut self, value: u64, count: u8) {
        for i in (0..count).rev() {
            self.write_bit((value >> i) & 1 == 1);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if self.bits_in_byte > 0 {
            self.buffer.push(self.current_byte);
        }
        self.buffer
    }
}

/// Golomb-Rice encoding: Quotient as unary, remainder as binary
fn encode_golomb(writer: &mut BitWriter, value: u64) {
    let quotient = value >> P;
    let remainder = value & ((1 << P) - 1);

    // Unary encode quotient (Q '1's followed by a '0')
    for _ in 0..quotient {
        writer.write_bit(true);
    }
    writer.write_bit(false);

    // Binary encode remainder
    writer.write_bits(remainder, P);
}

// ── Client-side filter matching ─────────────────────────────────────────────

struct BitReader<'a> {
    data: &'a [u8],
    byte_index: usize,
    bit_index: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_index: 0, bit_index: 0 }
    }

    fn read_bit(&mut self) -> Option<bool> {
        if self.byte_index >= self.data.len() {
            return None;
        }
        let bit = (self.data[self.byte_index] >> (7 - self.bit_index)) & 1 == 1;
        self.bit_index += 1;
        if self.bit_index == 8 {
            self.bit_index = 0;
            self.byte_index += 1;
        }
        Some(bit)
    }

    fn read_bits(&mut self, count: u8) -> Option<u64> {
        let mut value = 0u64;
        for _ in 0..count {
            value = (value << 1) | (self.read_bit()? as u64);
        }
        Some(value)
    }
}

/// Decode a single Golomb-Rice coded value.
fn decode_golomb(reader: &mut BitReader) -> Option<u64> {
    // Unary: count '1' bits until '0'
    let mut quotient = 0u64;
    loop {
        match reader.read_bit() {
            Some(true) => quotient += 1,
            Some(false) => break,
            None => return None,
        }
    }
    // Binary: read P-bit remainder
    let remainder = reader.read_bits(P)?;
    Some((quotient << P) | remainder)
}

/// Decode an entire filter into the sorted list of hash values.
// only every called by unit tests. 
#[allow(dead_code)]
fn decode_filter(data: &[u8], n: u64) -> Vec<u64> {
    if data.is_empty() || n == 0 {
        return vec![];
    }
    
    // Cap the pre-allocation to prevent OOM panics from malicious RPC nodes.
    // A Golomb-Rice encoded element takes at least 1 bit, so data.len() * 8
    // is the absolute theoretical maximum number of elements.
    let max_possible = (data.len() * 8) as usize;
    let safe_capacity = std::cmp::min(n as usize, max_possible);
    
    let mut reader = BitReader::new(data);
    let mut values = Vec::with_capacity(safe_capacity);
    let mut cumulative = 0u64;
    
    for _ in 0..n {
        match decode_golomb(&mut reader) {
            Some(delta) => {
                cumulative += delta;
                values.push(cumulative);
            }
            None => break,
        }
    }
    values
}

/// Check if ANY of the given items might be present in a compact filter.
///
/// `filter_data`: raw Golomb-coded bytes from `CompactFilter::build()` or
///                from the `/filters` RPC endpoint.
/// `block_hash`:  the `extension.final_hash` of the block this filter covers.
///                Required because the filter uses it as a hash key.
/// `n`:           the number of elements encoded in the filter.
/// `items`:       set of 32-byte items to test (addresses, coin_ids, etc).
///
/// Returns `true` if there's a potential match (may be a false positive at
/// rate 1/FPR_INVERSE). Returns `false` only if NO item is in the filter.
pub fn match_any(filter_data: &[u8], block_hash: &[u8; 32], n: u64, items: &[[u8; 32]]) -> bool {
    if filter_data.is_empty() || n == 0 || items.is_empty() {
        return false;
    }

    let modulus = n * FPR_INVERSE;

    // Hash the query items the same way build() does
    let mut query_hashes: Vec<u64> = items.iter().map(|item| {
        let h = hash_concat(block_hash, item);
        let raw = u64::from_le_bytes(h[..8].try_into().unwrap());
        raw % modulus
    }).collect();
    query_hashes.sort_unstable();
    query_hashes.dedup();

    // Zero-allocation intersection: Decode and compare on the fly
    let mut reader = BitReader::new(filter_data);
    let mut cumulative = 0u64;
    let mut qi = 0;

    for _ in 0..n {
        if qi >= query_hashes.len() { break; }
        match decode_golomb(&mut reader) {
            Some(delta) => {
                cumulative += delta;
                while qi < query_hashes.len() && query_hashes[qi] < cumulative {
                    qi += 1;
                }
                if qi < query_hashes.len() && query_hashes[qi] == cumulative {
                    return true;
                }
            }
            None => break,
        }
    }
    false
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::{CoinbaseOutput, InputReveal, OutputData, Predicate, Extension};

    // Helper to generate a minimal valid-looking Batch
    fn dummy_batch() -> Batch {
        Batch {
            prev_midstate: [0; 32],
            prev_header_hash: [0; 32], 
            transactions: vec![],
            extension: Extension { nonce: 0, final_hash: [1; 32]},
            coinbase: vec![],
            timestamp: 0,
            target: [0xff; 32],
            state_root: [0; 32],
        }
    }

    // ── BitWriter Tests ─────────────────────────────────────────────────────

    #[test]
    fn test_bit_writer_basic() {
        let mut writer = BitWriter::new();
        writer.write_bit(true);  // 1
        writer.write_bit(false); // 0
        writer.write_bits(0b1011, 4); // 1011
        writer.write_bit(false); // 0
        writer.write_bit(true);  // 1
        
        // Expected bits: 10101101 -> 0xAD
        let bytes = writer.into_bytes();
        assert_eq!(bytes, vec![0xAD]);
    }

    #[test]
    fn test_bit_writer_cross_byte_boundary() {
        let mut writer = BitWriter::new();
        writer.write_bits(0xFF, 8); // 11111111
        writer.write_bit(true);     // 10000000 (padded to byte)
        
        let bytes = writer.into_bytes();
        assert_eq!(bytes, vec![0xFF, 0x80]); // Second byte is padded with trailing zeros
    }

    // ── CompactFilter Builder Tests ─────────────────────────────────────────

    #[test]
    fn test_empty_batch_yields_empty_filter() {
        let batch = dummy_batch();
        let filter = CompactFilter::build(&batch);
        assert!(filter.data.is_empty(), "Empty batch should have an empty filter");
    }

    #[test]
    fn test_filter_with_coinbase() {
        let mut batch = dummy_batch();
        batch.coinbase.push(CoinbaseOutput {
            address: [2; 32],
            value: 50,
            salt: [3; 32],
        });

        let filter = CompactFilter::build(&batch);
        assert!(!filter.data.is_empty(), "Filter should contain encoded data");
    }

    #[test]
    fn test_filter_deduplication() {
        // Create a batch with duplicate items (e.g., a tx sending to the same address twice)
        let mut batch_dup = dummy_batch();
        let address = [2; 32]; // <--- Change 'addr' to 'address'
        batch_dup.coinbase.push(CoinbaseOutput { address, value: 50, salt: [3; 32] });
        batch_dup.coinbase.push(CoinbaseOutput { address, value: 25, salt: [4; 32] });

        // Create a batch with only the unique identifiable elements
        let mut batch_single = dummy_batch();
        batch_single.coinbase.push(CoinbaseOutput { address, value: 50, salt: [3; 32] });

        let filter_dup = CompactFilter::build(&batch_dup);
        let filter_single = CompactFilter::build(&batch_single);

        assert!(!filter_dup.data.is_empty());
        
        // Let's force an exact duplicate item insertion
        let mut batch_exact_dup = dummy_batch();
        let cb = CoinbaseOutput { address, value: 50, salt: [3; 32] };
        batch_exact_dup.coinbase.push(cb.clone());
        batch_exact_dup.coinbase.push(cb); // Exact duplicate
        
        let filter_exact_dup = CompactFilter::build(&batch_exact_dup);
        assert_eq!(filter_exact_dup.data, filter_single.data, "Exact duplicate elements should be deduped");
    }

    #[test]
    fn test_filter_determinism() {
        let mut batch = dummy_batch();
        batch.transactions.push(Transaction::Commit {
            commitment: [5; 32],
            spam_nonce: 123,
        });

        let filter1 = CompactFilter::build(&batch);
        let filter2 = CompactFilter::build(&batch);
        
        assert_eq!(filter1.data, filter2.data, "Building the same filter twice must yield identical bytes");
    }

    #[test]
    fn test_filter_extracts_all_tx_elements() {
        let mut batch = dummy_batch();
        
        // Add a commit
        batch.transactions.push(Transaction::Commit {
            commitment: [7; 32],
            spam_nonce: 0,
        });

        // Add a reveal
        batch.transactions.push(Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&[8; 32]),
                value: 10,
                salt: [9; 32],
                commitment: None,
            }],
            witnesses: vec![],
            outputs: vec![OutputData::Standard {
                address: [10; 32],
                value: 9,
                salt: [11; 32],
            }],
            salt: [12; 32],
        });

        let filter = CompactFilter::build(&batch);
        assert!(!filter.data.is_empty());
        // Since P=20, each element adds at least ~20 bits (2.5 bytes). 
        // We have 1 commit + (1 input coin_id + 1 input addr) + (1 output coin_id + 1 output addr) = 5 items.
        // 5 items * 2.5 bytes = ~12.5 bytes minimum.
        assert!(filter.data.len() >= 12, "Filter size should reflect the number of elements");
    }

    // ── Filter Matching Tests ───────────────────────────────────────────────

    #[test]
    fn test_match_any_finds_included_address() {
        let mut batch = dummy_batch();
        let address = [0x42; 32];
        batch.coinbase.push(CoinbaseOutput {
            address,
            value: 50,
            salt: [3; 32],
        });

        let filter = CompactFilter::build(&batch);
        // n = number of unique items. Coinbase adds: coin_id + address = 2 items
        let n = 2;
        assert!(
            match_any(&filter.data, &batch.extension.final_hash, n, &[address]),
            "Filter should match an address that was included in the batch"
        );
    }

    #[test]
    fn test_match_any_rejects_absent_address() {
        let mut batch = dummy_batch();
        batch.coinbase.push(CoinbaseOutput {
            address: [0x42; 32],
            value: 50,
            salt: [3; 32],
        });

        let filter = CompactFilter::build(&batch);
        let n = 2;
        let absent = [0xFF; 32];
        assert!(
            !match_any(&filter.data, &batch.extension.final_hash, n, &[absent]),
            "Filter should not match an address absent from the batch"
        );
    }

    #[test]
    fn test_match_any_empty_filter() {
        let batch = dummy_batch();
        let filter = CompactFilter::build(&batch);
        assert!(!match_any(&filter.data, &batch.extension.final_hash, 0, &[[1; 32]]));
    }

    #[test]
    fn test_match_any_empty_query() {
        let mut batch = dummy_batch();
        batch.coinbase.push(CoinbaseOutput {
            address: [1; 32], value: 50, salt: [2; 32],
        });
        let filter = CompactFilter::build(&batch);
        assert!(!match_any(&filter.data, &batch.extension.final_hash, 2, &[]));
    }

    #[test]
    fn test_encode_decode_round_trip() {
        // Encode a known sequence and verify decode matches
        let values = vec![5u64, 12, 100, 1000, 50000];
        let mut writer = BitWriter::new();
        let mut prev = 0u64;
        for &v in &values {
            encode_golomb(&mut writer, v - prev);
            prev = v;
        }
        let data = writer.into_bytes();

        let decoded = decode_filter(&data, values.len() as u64);
        assert_eq!(decoded, values);
    }

    #[test]
    fn test_match_any_with_reveal_outputs() {
        let mut batch = dummy_batch();
        let recipient_addr = [0xAA; 32];
        batch.transactions.push(Transaction::Reveal {
            inputs: vec![InputReveal {
                predicate: Predicate::p2pk(&[8; 32]),
                value: 10,
                salt: [9; 32],
                commitment: None,
            }],
            witnesses: vec![],
            outputs: vec![OutputData::Standard {
                address: recipient_addr,
                value: 9,
                salt: [11; 32],
            }],
            salt: [12; 32],
        });

        let filter = CompactFilter::build(&batch);
        // Items: input coin_id, input address, output coin_id, output address = 4 unique
        let n = 4;
        assert!(match_any(&filter.data, &batch.extension.final_hash, n, &[recipient_addr]));
        assert!(!match_any(&filter.data, &batch.extension.final_hash, n, &[[0xBB; 32]]));
    }
}
