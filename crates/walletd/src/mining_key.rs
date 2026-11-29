//! The mining key this app's node signs bonded blocks with (bonded PoW,
//! `midstate::bond_node`).
//!
//! A bond delegated to the key's root lets the node sign the blocks its miner
//! finds with it, which keeps their full subsidy once Midstate's taper starts.
//! Every signature uses up one leaf of the key, and the node records each
//! leaf in the key's file before it signs.
//!
//! Keys live in `<chain dir>/mining-keys/<root>.key`, and the file `current`
//! there names the one the node loads. A new key never replaces an old one's
//! file: the node may still hold the old key, and it writes its counter to
//! that file. Never copy a key file to another node.

use anyhow::{anyhow, Context, Result};
use midstate::bond_node::{peek_key, BondKey, KeyInfo};
use std::path::{Path, PathBuf};

/// The directory under the chain directory.
pub const DIR: &str = "mining-keys";
/// 2^14 = 16,384 signatures: years of a small miner's blocks, and a few
/// minutes to make.
pub const HEIGHT: u32 = 14;
/// Under this many signatures left, the wallet suggests a new key.
pub const LOW: u64 = 1_000;

fn dir(chain_dir: &Path) -> PathBuf {
    chain_dir.join(DIR)
}

/// The key file the node should load, if there is one.
pub fn current(chain_dir: &Path) -> Option<PathBuf> {
    let name = std::fs::read_to_string(dir(chain_dir).join("current")).ok()?;
    let name = name.trim();
    if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
        return None;
    }
    let path = dir(chain_dir).join(name);
    path.is_file().then_some(path)
}

/// Where the current key stands: its file's root, height and leaves used.
pub fn info(chain_dir: &Path) -> Option<KeyInfo> {
    current(chain_dir).and_then(|p| peek_key(&p).ok())
}

/// Make a new key of `height` and make it the current one. Returns its file
/// and root. Slow (minutes at [`HEIGHT`]): run it off the async runtime.
pub fn create(chain_dir: &Path, height: u32) -> Result<(PathBuf, [u8; 32])> {
    let dir = dir(chain_dir);
    std::fs::create_dir_all(&dir).with_context(|| format!("could not make {}", dir.display()))?;
    let tmp = dir.join(format!(".new-{}.key", std::process::id()));
    let root = BondKey::create(&tmp, height)?.root();
    let name = format!("{}.key", hex::encode(root));
    let path = dir.join(&name);
    if path.exists() {
        let _ = std::fs::remove_file(&tmp);
        return Err(anyhow!("a key with root {} exists already", hex::encode(root)));
    }
    std::fs::rename(&tmp, &path).context("could not put the new key in place")?;
    let pointer = dir.join(".current.tmp");
    std::fs::write(&pointer, &name).context("could not record the new key")?;
    std::fs::rename(&pointer, dir.join("current")).context("could not record the new key")?;
    Ok((path, root))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_key_becomes_current_and_leaves_the_old_one_alone() {
        let d = tempfile::tempdir().unwrap();
        assert!(current(d.path()).is_none() && info(d.path()).is_none());
        let (first, root1) = create(d.path(), 2).unwrap();
        assert_eq!(current(d.path()), Some(first.clone()));
        let i = info(d.path()).unwrap();
        assert_eq!((i.root, i.height, i.next_leaf), (Some(root1), 2, 0));
        let before = std::fs::read(&first).unwrap();
        let (second, root2) = create(d.path(), 2).unwrap();
        assert_ne!(root1, root2);
        assert_eq!(current(d.path()), Some(second));
        assert_eq!(std::fs::read(&first).unwrap(), before, "the old key's file is untouched");
        // A pointer that names nothing usable is no key.
        std::fs::write(d.path().join(DIR).join("current"), "../elsewhere.key").unwrap();
        assert!(current(d.path()).is_none());
    }
}
