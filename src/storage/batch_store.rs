//! Database-backed storage for Blocks (Batches), Headers, and Compact Filters.
//!
//! # Architecture
//! Historically, this module stored one file per block, header, and filter. At 1 block 
//! per minute, this resulted in ~1.5 million files per year, which guarantees **Inode Exhaustion** 
//! on standard `ext4` filesystems (like those used on Raspberry Pis) in roughly 1.3 years, 
//! fatally bricking the OS.
//!
//! This module now uses **Redb** (a pure-Rust, Copy-On-Write B-Tree database) to store 
//! the entire chain in a single file. This provides:
//! 1. **1 Inode usage** regardless of chain length.
//! 2. **ACID compliance**, completely eliminating the need for complex `.tmp` file renaming during reorgs.
//! 3. **O(1) Tip resolution**, bypassing slow directory scans on startup.

use crate::core::{Batch, BatchHeader};
use crate::core::filter::CompactFilter;
use anyhow::Result;
use redb::{Database, ReadableTable};
use std::path::PathBuf;
use std::sync::Arc;


// ═══════════════════════════════════════════════════════════════════════════
//  BATCH STORE IMPLEMENTATION
// ═══════════════════════════════════════════════════════════════════════════

/// Heights one pruning transaction removes (`BatchStore::prune_tail`): it
/// bounds both the blocks a prune holds in memory and how long it holds the
/// database's write lock.
pub const PRUNE_CHUNK: u64 = 256;

#[derive(Debug, Clone)]
pub struct BatchStore {
    db: Arc<Database>,
    /// The old flat-file path. Preserved so we can clean it up after migration, 
    /// and so upstream logic can locate the adjacent `snapshots/` directory.
    legacy_fs_path: PathBuf, 
    /// Address balances and supply, kept in step with every write below when
    /// the node runs with `--rich-list`. Off (its hooks do nothing) otherwise.
    balances: super::balance_index::BalanceIndex,
    /// The MSN-1 name registry, kept in step the same way. Always on.
    names: super::name_index::NameIndex,
    /// Every burn, and MSB-1 backing by subject, kept in step the same way.
    /// Always on.
    burns: super::burn_index::BurnIndex,
}

impl BatchStore {
    pub fn new(db: Arc<Database>, legacy_fs_path: PathBuf) -> Result<Self> {
        let store = Self { db, legacy_fs_path, balances: Default::default(), names: Default::default(), burns: Default::default() };
        Ok(store)
    }

    /// The rich-list index's switch and worker, shared by every clone of this store.
    pub fn balances(&self) -> &super::balance_index::BalanceIndex {
        &self.balances
    }

    /// The name index's hooks and worker, shared by every clone of this store.
    pub fn names(&self) -> &super::name_index::NameIndex {
        &self.names
    }

    /// The burn index's hooks and worker, shared by every clone of this store.
    pub fn burns(&self) -> &super::burn_index::BurnIndex {
        &self.burns
    }

    


    /// Returns the legacy root path. Preserved so `node.rs` can resolve sibling directories 
    /// like `snapshots/`.
    pub fn base_path(&self) -> &PathBuf {
        &self.legacy_fs_path 
    }

    /// Deletes all blocks, headers, and filters at or above the given height.
    /// Used during a deep reorg to cleanly prune the abandoned fork.
    pub fn truncate(&self, new_tip_height: u64) -> Result<()> {
        let highest = self.highest()?;
        // `highest` is the top stored height, inclusive: truncating to it
        // deletes that one block. (`>=` here kept it.) An empty table also
        // reports 0, so check that a block is really there.
        if new_tip_height > highest || self.load(highest)?.is_none() { return Ok(()); }

        // Read the batches BEFORE deleting them: the search index is hash→heights
        // with no reverse map, so the only way to know which entries belong to a
        // height is to recompute them from its batch. Left behind, they become
        // phantom results pointing at blocks that no longer exist.
        let mut doomed: Vec<(u64, Batch)> = Vec::new();
        for height in new_tip_height..=highest {
            if let Some(batch) = self.load(height)? {
                doomed.push((height, batch));
            }
        }

        let write_txn = self.db.begin_write()?;
        // Before the deletes: the balance index unapplies the doomed blocks,
        // reading them from the batch table in this same transaction.
        self.balances.on_truncate(&write_txn, new_tip_height)?;
        self.names.on_truncate(&write_txn, new_tip_height)?;
        self.burns.on_truncate(&write_txn, new_tip_height)?;
        {
            let mut b = write_txn.open_table(super::BATCHES_TABLE)?;
            let mut h = write_txn.open_table(super::HEADERS_TABLE)?;
            let mut f = write_txn.open_table(super::FILTERS_TABLE)?;

            for height in new_tip_height..=highest {
                b.remove(height)?;
                h.remove(height)?;
                f.remove(height)?;
            }
        }
        for (height, batch) in &doomed {
            super::search_index::unindex_batch_in_txn(&write_txn, *height, batch)?;
        }
        write_txn.commit()?;

        // Rewind the backfill watermark so the replacement fork gets indexed.
        // Without this the index would believe those heights were already done
        // and the new blocks would never be searchable.
        super::search_index::rewind_progress(&self.db, new_tip_height)?;
        Ok(())
    }

    /// Prunes ancient historical data from the *bottom* of the database.
    /// Deletes all blocks, headers, and filters with height < `up_to_height`.
    ///
    /// This is the correct method for routine pruning of old history. It works
    /// in chunks of `PRUNE_CHUNK` heights, one write transaction each, and
    /// returns how many heights it covered.
    /// It is the opposite of `truncate()`, which is used for reorgs (deletes the tip).
    ///
    /// # Formal Specification
    /// ```text
    /// Pre:  up_to_height > 0
    /// Post: ∀ h < up_to_height: data for height h has been removed
    ///       (if it existed)
    /// ```
    pub fn prune_tail(&self, up_to_height: u64) -> Result<u64> {
        // A chunk per write transaction. All at once, the first prune of a
        // node with its whole history (just synced, or `--prune` newly turned
        // on) read every doomed block into memory before deleting any, and
        // held one write transaction across the whole chain.
        let mut pruned = 0u64;
        loop {
            let lowest = match self.lowest()? {
                Some(h) => h,
                None => return Ok(pruned),       // database is empty
            };
            if lowest >= up_to_height {
                return Ok(pruned);               // nothing (more) to prune
            }
            let end = lowest.saturating_add(PRUNE_CHUNK).min(up_to_height);

            // Read the doomed batches before the write transaction removes
            // them (see truncate() for why the index needs them).
            let mut doomed: Vec<(u64, Batch)> = Vec::new();
            for height in lowest..end {
                if let Some(batch) = self.load(height)? {
                    doomed.push((height, batch));
                }
            }

            let write_txn = self.db.begin_write()?;
            {
                let mut b = write_txn.open_table(super::BATCHES_TABLE)?;
                let mut h = write_txn.open_table(super::HEADERS_TABLE)?;
                let mut f = write_txn.open_table(super::FILTERS_TABLE)?;

                for height in lowest..end {
                    b.remove(height)?;
                    h.remove(height)?;
                    f.remove(height)?;
                }
            }
            // Drop the index entries too. A pruned block whose hashes still resolve
            // would send search to a height it can no longer load.
            for (height, batch) in &doomed {
                super::search_index::unindex_batch_in_txn(&write_txn, *height, batch)?;
            }
            write_txn.commit()?;
            pruned += end - lowest;
        }
    }

    /// Persists a new block to the database. Atomically writes the full Batch, 
    /// its extracted Header, and its generated Neutrino Filter.
    pub fn save(&self, height: u64, batch: &Batch) -> Result<()> {
        let write_txn = self.db.begin_write()?;
        self.save_in(&write_txn, height, batch)?;
        write_txn.commit()?;
        Ok(())
    }

    /// `save` inside the caller's write transaction, so a run of blocks can
    /// share one commit (see `Storage::commit_blocks`).
    pub(crate) fn save_in(&self, write_txn: &redb::WriteTransaction, height: u64, batch: &Batch) -> Result<()> {
        // First, while whatever is stored at `height` is still there: a reorg
        // overwrites heights in place, and the balance index must unapply the
        // old block before the new one replaces it.
        self.balances.on_save(write_txn, height, batch)?;
        self.names.on_save(write_txn, height, batch)?;
        self.burns.on_save(write_txn, height, batch)?;
        {
            let mut b = write_txn.open_table(super::BATCHES_TABLE)?;
            let mut h = write_txn.open_table(super::HEADERS_TABLE)?;
            let mut f = write_txn.open_table(super::FILTERS_TABLE)?;

            b.insert(height, bincode::serialize(batch)?.as_slice())?;

            let mut header = batch.header();
            header.height = height;
            h.insert(height, bincode::serialize(&header)?.as_slice())?;

            let filter = CompactFilter::build(batch);
            f.insert(height, filter.data.as_slice())?;
        }
        // Index inside the SAME transaction as the batch. A batch on disk whose
        // index entries are missing is a silently wrong search result, and a
        // crash between two commits would produce exactly that.
        super::search_index::index_batch_in_txn(write_txn, height, batch)?;
        Ok(())
    }

    /// Every filter in `start..=end`, in one transaction.
    ///
    /// `load_filter` opens a fresh read transaction and re-opens the table per
    /// call. That is fine for a light client fetching one height, and terrible
    /// for `search()`, which walks thousands: the per-call overhead dominates
    /// the actual work. One ordered scan is the same data for ~3x less.
    ///
    /// Absent heights are simply missing from the map — callers must not read
    /// that as "empty filter".
    pub fn load_filter_range(&self, start: u64, end: u64) -> Result<std::collections::BTreeMap<u64, Vec<u8>>> {
        let mut out = std::collections::BTreeMap::new();
        if end < start { return Ok(out); }
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::FILTERS_TABLE)?;
        for entry in table.range(start..=end)? {
            let (k, v) = entry?;
            out.insert(k.value(), v.value().to_vec());
        }
        Ok(out)
    }

    /// Loads a Compact Filter for the given height. Used by light clients to scan the chain.
    pub fn load_filter(&self, height: u64) -> Result<Option<Vec<u8>>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::FILTERS_TABLE)?;
        if let Some(guard) = table.get(height)? {
            Ok(Some(guard.value().to_vec()))
        } else {
            Ok(None)
        }
    }

    /// Loads a full Batch (Block) from the database. Handles legacy schema migration automatically.
    pub fn load(&self, height: u64) -> Result<Option<Batch>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::BATCHES_TABLE)?;
        if let Some(guard) = table.get(height)? {
            let batch: Batch = bincode::deserialize(guard.value())?;
            Ok(Some(batch))
        } else {
            Ok(None)
        }
    }

    /// Loads an isolated Header. If the block was mined before isolated headers were supported,
    /// it falls back to loading the full batch and extracting the header in memory.
    fn load_header(&self, height: u64) -> Result<Option<BatchHeader>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::HEADERS_TABLE)?;
        if let Some(guard) = table.get(height)? {
            let header: BatchHeader = bincode::deserialize(guard.value())?;
            Ok(Some(header))
        } else {
            // Fallback for pre-header migration blocks
            if let Some(batch) = self.load(height)? {
                let mut header = batch.header();
                header.height = height;
                Ok(Some(header))
            } else {
                Ok(None)
            }
        }
    }

    /// Loads a sequential array of headers. Stops early if a gap is encountered.
    pub fn load_headers(&self, start: u64, end: u64) -> Result<Vec<BatchHeader>> {
        if end <= start { return Ok(Vec::new()); }
        
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::HEADERS_TABLE)?;
        
        let mut headers = Vec::with_capacity((end - start) as usize);
        for h in start..end {
            if let Some(guard) = table.get(h)? {
                let header: BatchHeader = bincode::deserialize(guard.value())?;
                headers.push(header);
            } else {
                // Fallback for extremely old pre-migration blocks
                drop(table);
                drop(read_txn);
                for fh in h..end {
                    if let Some(header) = self.load_header(fh)? {
                        headers.push(header);
                    } else {
                        break;
                    }
                }
                break;
            }
        }
        Ok(headers)
    }

    pub fn load_range(&self, start: u64, end: u64) -> Result<Vec<(u64, Batch)>> {
        if end <= start { return Ok(Vec::new()); }
        
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::BATCHES_TABLE)?;
        
        let mut batches = Vec::new();
        for height in start..end {
            if let Some(guard) = table.get(height)? {
                let batch: Batch = bincode::deserialize(guard.value())?;
                batches.push((height, batch));
            } else {
                break;
            }
        }
        Ok(batches)
    }

    /// O(1) B-Tree right-most edge traversal
    /// Lowest stored height, or `None` if the store is empty.
    ///
    /// The mirror of [`highest`], and deliberately written in the same shape:
    /// bind the value to a local, THEN return it. redb's `AccessGuard` borrows
    /// the table, which borrows the transaction — so an `if let`/`match` left as
    /// a block's tail expression keeps a temporary alive past the locals it
    /// borrows from, and the borrow checker rejects it. Binding first drops the
    /// guard before the table.
    ///
    /// `None` rather than `0`: an empty store and a store starting at genesis
    /// are different, and conflating them makes `prune_tail` iterate from 0 over
    /// nothing.
    pub fn lowest(&self) -> Result<Option<u64>> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::BATCHES_TABLE)?;
        let min_val = if let Some(first) = table.first()? {
            Some(first.0.value())
        } else {
            None
        };
        Ok(min_val)
    }

    pub fn highest(&self) -> Result<u64> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(super::BATCHES_TABLE)?;
        let max_val = if let Some(last) = table.last()? {
            last.0.value()
        } else {
            0
        };
        Ok(max_val)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;
    use redb::TableDefinition;

    // We redefine these here just for the tests so they don't break if `super::` is messy in the test scope
    const BATCHES_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("batches");
    const HEADERS_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("headers");
    const FILTERS_TABLE: TableDefinition<u64, &[u8]> = TableDefinition::new("filters");

    fn dummy_batch(nonce: u64) -> Batch {
        let ms = crate::core::types::hash(&nonce.to_le_bytes());
        let state_root = [0u8; 32];
        
        let candidate_header = BatchHeader {
            height: 0,
            prev_header_hash: [0u8; 32],
            prev_midstate: ms,
            post_tx_midstate: ms, // dummy
            extension: crate::core::Extension { nonce: 0, final_hash: [0u8; 32] },
            timestamp: 1000 + nonce,
            target: [0xff; 32],
            state_root,
        };
        let mining_hash = crate::core::types::compute_header_hash(&candidate_header);
        let ext = crate::core::extension::create_extension(mining_hash, nonce);
        
        Batch {
            prev_midstate: ms,
            prev_header_hash: [0u8; 32],
            transactions: vec![],
            extension: ext,
            coinbase: vec![],
            timestamp: 1000 + nonce,
            target: [0xff; 32],
            state_root,
        }
    }

    fn setup_store(dir: &std::path::Path) -> BatchStore {
        let db_path = dir.join("test.redb");
        let db = Database::create(&db_path).unwrap();
        let write_txn = db.begin_write().unwrap();
        write_txn.open_table(BATCHES_TABLE).unwrap();
        write_txn.open_table(HEADERS_TABLE).unwrap();
        write_txn.open_table(FILTERS_TABLE).unwrap();
        write_txn.commit().unwrap();
        BatchStore::new(Arc::new(db), dir.join("batches")).unwrap()
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = tempdir().unwrap();
        let store = setup_store(dir.path());

        let batch = dummy_batch(42);
        store.save(0, &batch).unwrap();
        let loaded = store.load(0).unwrap().unwrap();
        assert_eq!(loaded.prev_midstate, batch.prev_midstate);
        assert_eq!(loaded.extension.nonce, batch.extension.nonce);
    }

    #[test]
    fn highest_batch_fetches_btree_edge() {
        let dir = tempdir().unwrap();
        let store = setup_store(dir.path());

        assert_eq!(store.highest().unwrap(), 0);
        store.save(5, &dummy_batch(5)).unwrap();
        store.save(100, &dummy_batch(100)).unwrap();
        assert_eq!(store.highest().unwrap(), 100); // 100 is higher than 5
    }

    #[test]
    fn truncate_removes_higher_blocks() {
        let dir = tempdir().unwrap();
        let store = setup_store(dir.path());

        store.save(0, &dummy_batch(0)).unwrap();
        store.save(1, &dummy_batch(1)).unwrap();
        store.save(2, &dummy_batch(2)).unwrap();

        assert_eq!(store.highest().unwrap(), 2);
        store.truncate(1).unwrap(); // Should delete 1 and 2
        
        assert_eq!(store.highest().unwrap(), 0);
        assert!(store.load(1).unwrap().is_none());
        assert!(store.load(2).unwrap().is_none());
    }

    /// Truncating to the top height deletes that block: "at or above".
    #[test]
    fn truncate_to_the_top_height_deletes_it() {
        let dir = tempdir().unwrap();
        let store = setup_store(dir.path());
        for h in 0..3 {
            store.save(h, &dummy_batch(h)).unwrap();
        }
        store.truncate(2).unwrap();
        assert!(store.load(2).unwrap().is_none());
        assert!(store.load(1).unwrap().is_some());
        // Past the top, and on an empty table: nothing to do.
        store.truncate(5).unwrap();
        assert!(store.load(1).unwrap().is_some());
        let empty = tempdir().unwrap();
        setup_store(empty.path()).truncate(0).unwrap();
    }

    /// A prune over more than one chunk removes the blocks, headers and
    /// filters below the floor, keeps the rest, and counts the heights.
    #[test]
    fn prune_tail_works_through_several_chunks() {
        let dir = tempdir().unwrap();
        let store = setup_store(dir.path());
        let batch = dummy_batch(7);
        for h in 0..2 * PRUNE_CHUNK + 50 {
            store.save(h, &batch).unwrap();
        }
        let floor = 2 * PRUNE_CHUNK + 10;
        assert_eq!(store.prune_tail(floor).unwrap(), floor);
        assert_eq!(store.lowest().unwrap(), Some(floor));
        for h in [0, PRUNE_CHUNK, floor - 1] {
            assert!(store.load(h).unwrap().is_none());
            assert!(store.load_header(h).unwrap().is_none());
            assert!(store.load_filter(h).unwrap().is_none());
        }
        assert!(store.load(floor).unwrap().is_some());
        assert!(store.load_header(floor).unwrap().is_some());
        assert!(store.load_filter(floor).unwrap().is_some());
        assert_eq!(store.prune_tail(floor).unwrap(), 0, "nothing left to do");
    }
}
