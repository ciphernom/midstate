//! Embeds the midwimble full node in-process, beside midstate's
//! ([`crate::node_host`]), for the MDW account and the MDW leg of swaps.
//!
//! The thread model is `node_host`'s, for the same reason: the libp2p swarm
//! inside the node is `Send` but not `Sync`, so the node's event loop is
//! created and driven on a dedicated OS thread with its own runtime, and only
//! the `NodeHandle` (`Clone + Send + Sync`) leaves it.
//!
//! The embedded node never mines by itself. It follows midstate's headers
//! through midstate's node RPC when it has one, so the blocks this wallet's
//! bond merge-mines can relay what a registration needs (`mwb_mining`). It
//! serves no RPC: walletd reads its state, storage and mempool through the
//! handle, and submits through it.
//! What it does serve is midwimble's block explorer, read-only and on
//! loopback, so every MDW payment the wallet shows is one click from the
//! chain this machine verified.

use anyhow::{anyhow, Context, Result};
use midwimble::node::{Node, NodeConfig, NodeHandle};
use std::path::{Path, PathBuf};

/// midwimble's chain database, the only file a recovery moves
/// (`Storage::open`: `dir.join("chain.redb")`).
const CHAIN_DB: &str = "chain.redb";
/// Where a database this build cannot open is moved: beside it, in the same
/// directory, so the move is a rename and never a copy that a full disk could
/// leave half-written.
const LAB_SEED_BACKUP: &str = "chain.redb.lab-seed-bak";

/// Mainnet seed, from midwimble's network manifest (`scripts/testnet.json`;
/// the network that opened as the testnet became mainnet in place on
/// 2026-10-31). It shares a host with midstate's first bootstrap node.
pub const DEFAULT_MWB_BOOTSTRAP: &[&str] =
    &["/ip4/134.199.148.215/tcp/9433/p2p/12D3KooWCvjd2SBokjWMH712NXNFWHKr7kJAeBsUQ447LHk7wrzu"];

/// The explorer's port: midwimble's own suggestion for `--explorer`, one
/// above its RPC (9434).
pub const DEFAULT_EXPLORER_PORT: u16 = 9435;

#[derive(Clone, Debug)]
pub struct MwbNodeConfig {
    /// Chain database directory, separate from midstate's.
    pub data_dir: PathBuf,
    /// P2P listen port (midwimble's default is 9433).
    pub p2p_port: u16,
    /// Bootstrap peer multiaddrs. Empty ⇒ [`DEFAULT_MWB_BOOTSTRAP`].
    pub bootstrap: Vec<String>,
    /// Loopback port for the block explorer. `None` serves none, `Some(0)`
    /// any free port; a port already taken falls back to a free one.
    pub explorer_port: Option<u16>,
    /// Midstate's node RPC (`host:port`), polled for the headers midwimble's
    /// blocks relay. A bond registers only while the relay holds its proof's
    /// header, so a node that may mine one in should follow midstate.
    pub midstate_rpc: Option<String>,
}

impl Default for MwbNodeConfig {
    fn default() -> Self {
        Self {
            data_dir: PathBuf::from("./midwimble"),
            p2p_port: 9433,
            bootstrap: Vec::new(),
            explorer_port: Some(DEFAULT_EXPLORER_PORT),
            midstate_rpc: None,
        }
    }
}

/// The running node, and where to find it.
#[derive(Clone)]
pub struct MwbNode {
    pub handle: NodeHandle,
    /// `http://127.0.0.1:<port>/`, while the explorer is served.
    pub explorer: Option<String>,
    pub data_dir: PathBuf,
    pub p2p_port: u16,
}

/// Whether `e` is midwimble refusing to load a PQ snapshot written under
/// `LAB_SEED` (`Storage::load_lact_utxos`).
///
/// A node built before the network parameters were fixed derived its PQ
/// ledger from the laboratory seed, so the snapshot in its database describes
/// commitments this chain does not have and no later read repairs it: the
/// database has to be rebuilt. The match is on the two tokens midwimble's
/// message carries — `PQ snapshot` and `LAB_SEED` — rather than on the whole
/// sentence, so a rewording of the explanation around them does not silently
/// disable the recovery; an unrelated failure carries neither.
fn is_lab_seed_snapshot_error(e: &anyhow::Error) -> bool {
    e.chain().any(|cause| {
        let message = cause.to_string();
        message.contains("PQ snapshot") && message.contains("LAB_SEED")
    })
}

/// Moves `<data_dir>/chain.redb` aside so the next start builds a fresh chain.
///
/// Only the chain database moves: `identity.key` (the peer id this node is
/// known by) and every wallet file stay where they are, because a database
/// that cannot verify its PQ set says nothing about either. A previous
/// recovery's copy is removed first rather than kept beside the new one — it
/// holds a database as unusable as the one being moved, and a single backup
/// name keeps "has a recovery already run here?" answerable from `ls`.
fn backup_lab_seed_chain(data_dir: &Path) -> Result<PathBuf> {
    let db = data_dir.join(CHAIN_DB);
    let backup = data_dir.join(LAB_SEED_BACKUP);
    if let Ok(meta) = backup.symlink_metadata() {
        // `symlink_metadata`, not `exists`: a stale dangling link must be
        // removed too, and following it would remove its target instead.
        let removed = if meta.is_dir() {
            std::fs::remove_dir_all(&backup)
        } else {
            std::fs::remove_file(&backup)
        };
        removed.with_context(|| format!("removing the stale {}", backup.display()))?;
    }
    std::fs::rename(&db, &backup)
        .with_context(|| format!("moving {} to {}", db.display(), backup.display()))?;
    Ok(backup)
}

/// Runs one node start and, when midwimble refuses the database's `LAB_SEED`
/// PQ snapshot, moves that database aside and runs the start once more.
///
/// Exactly one retry, never a loop: the second attempt opens a database this
/// build just created, so another refusal is a different fault and reporting
/// it is more useful than moving files again. A failed move is reported with
/// the original startup error attached, since that error is the reason the
/// move was attempted.
async fn start_after_lab_seed_recovery<F, Fut, T>(data_dir: &Path, mut attempt: F) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T>>,
{
    match attempt().await {
        Err(e) if is_lab_seed_snapshot_error(&e) => {
            let backup = backup_lab_seed_chain(data_dir)
                .with_context(|| format!("recovering from a LAB_SEED database ({e:#})"))?;
            tracing::warn!(
                "midwimble: {} holds a PQ snapshot written under the laboratory seed \
                 (LAB_SEED), which this build cannot verify. Moved it to {} and starting \
                 with a fresh chain; identity.key and the wallet files are untouched, and \
                 the node will resync. Original error: {e:#}",
                data_dir.display(),
                backup.display()
            );
            attempt().await
        }
        other => other,
    }
}

/// Starts the embedded midwimble node on its own thread. Resolves once the
/// node has opened its database and identity; sync then runs in the
/// background, observable through the handle (`info().syncing`,
/// `state().height`).
pub async fn start_mwb_node(cfg: MwbNodeConfig) -> Result<MwbNode> {
    let listen: libp2p::Multiaddr = format!("/ip4/0.0.0.0/tcp/{}", cfg.p2p_port)
        .parse()
        .context("invalid midwimble listen multiaddr")?;
    let sources: Vec<String> = if cfg.bootstrap.is_empty() {
        DEFAULT_MWB_BOOTSTRAP.iter().map(|s| s.to_string()).collect()
    } else {
        cfg.bootstrap.clone()
    };
    let bootstrap = sources
        .iter()
        .map(|s| s.parse::<libp2p::Multiaddr>())
        .collect::<Result<Vec<_>, _>>()
        .context("invalid midwimble bootstrap multiaddr")?;
    std::fs::create_dir_all(&cfg.data_dir)
        .with_context(|| format!("creating {}", cfg.data_dir.display()))?;

    let mut config = NodeConfig::new(cfg.data_dir.clone(), listen);
    config.bootstrap = bootstrap;
    config.midstate_rpc = cfg.midstate_rpc.clone();
    // While the tip is a run of other producers' over-cap blocks, the blocks
    // this wallet's bond merge-mines build on the block before it, so one of
    // them replaces the run (`midwimble::core::orphan`), as on midwimble's
    // own node. MIDSTATE_MDW_NO_ORPHAN=1 keeps them on the tip, as
    // `midwimble node --no-orphan-over-cap` does.
    config.orphan_over_cap = std::env::var("MIDSTATE_MDW_NO_ORPHAN").map_or(true, |v| v != "1");
    let explorer_port = cfg.explorer_port;

    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(NodeHandle, Option<String>)>>();
    std::thread::Builder::new()
        .name("midwimble-node".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("midwimble-node-io")
                .build()
            {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = ready_tx.send(Err(anyhow!("could not build the midwimble runtime: {e}")));
                    return;
                }
            };
            rt.block_on(async move {
                let data_dir = config.data_dir.clone();
                // Each attempt needs its own `NodeConfig`: `Node::new` takes it
                // by value, and a retry that reused the consumed one would need
                // a `Clone` of the node instead of its configuration.
                let start = move || Node::new(config.clone());
                let (node, handle) = match start_after_lab_seed_recovery(&data_dir, start).await {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.context(
                            "midwimble node startup failed (is another instance using its data dir?)",
                        )));
                        return;
                    }
                };
                let explorer = match explorer_port {
                    Some(port) => serve_explorer(&handle, port).await,
                    None => None,
                };
                let _ = ready_tx.send(Ok((handle, explorer)));
                if let Err(e) = node.run().await {
                    tracing::error!("midwimble node event loop exited: {e:#}");
                }
            });
        })
        .context("failed to spawn the midwimble node thread")?;

    let (handle, explorer) = ready_rx
        .await
        .map_err(|_| anyhow!("midwimble node thread exited before startup finished"))??;
    Ok(MwbNode { handle, explorer, data_dir: cfg.data_dir, p2p_port: cfg.p2p_port })
}

/// Binds the explorer on loopback (`port`, or any free one if that is
/// taken) and serves it on the node's runtime. The explorer only reads, and
/// builds its index the first time a page asks, so an unopened explorer
/// costs nothing. A failure leaves the wallet as it is, without the link.
async fn serve_explorer(handle: &NodeHandle, port: u16) -> Option<String> {
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
        Ok(l) => l,
        Err(e) if port != 0 => {
            tracing::info!("midwimble explorer: port {port} is taken ({e}); using a free one");
            match tokio::net::TcpListener::bind(("127.0.0.1", 0)).await {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!("midwimble explorer not served: {e}");
                    return None;
                }
            }
        }
        Err(e) => {
            tracing::warn!("midwimble explorer not served: {e}");
            return None;
        }
    };
    let url = format!("http://{}/", listener.local_addr().ok()?);
    let node = handle.clone();
    tokio::spawn(async move {
        let index = midwimble::explorer::SharedIndex::default();
        if let Err(e) = midwimble::rpc::serve_explorer_on(node, listener, index).await {
            tracing::warn!("midwimble explorer stopped: {e:#}");
        }
    });
    tracing::info!("midwimble explorer at {url}");
    Some(url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// midwimble's refusal, as `Storage::load_lact_utxos` words it.
    fn lab_seed_refusal() -> anyhow::Error {
        anyhow!(
            "PQ snapshot was written under the laboratory seed (LAB_SEED), but this chain's \
             parameters come from \"midstate.pq.params.v1\": its commitments would not verify \
             here. The database is from a build before the network seed was fixed; resync from \
             a checkpoint instead"
        )
    }

    /// A v2.0.0-shaped midwimble directory: the refused database beside the
    /// identity and wallet files a recovery must leave alone.
    fn lab_seed_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(CHAIN_DB), b"a v2.0.0 chain").expect("chain");
        std::fs::write(dir.path().join("identity.key"), b"this node's peer identity")
            .expect("identity");
        std::fs::create_dir(dir.path().join("wallets")).expect("wallets");
        std::fs::write(dir.path().join("wallets").join("wallet.dat"), b"the wallet file")
            .expect("wallet");
        dir
    }

    #[test]
    fn the_lab_seed_refusal_is_matched_through_the_startup_context() {
        let wrapped = lab_seed_refusal().context(
            "midwimble node startup failed (is another instance using its data dir?)",
        );
        assert!(
            is_lab_seed_snapshot_error(&wrapped),
            "the context start_mwb_node adds must not hide the cause"
        );
        assert!(
            !is_lab_seed_snapshot_error(&anyhow!(
                "database belongs to a different network (genesis mismatch)"
            )),
            "another refusal keeps its database"
        );
        assert!(
            !is_lab_seed_snapshot_error(&anyhow!("opening /tmp/chain.redb: Address already in use")),
            "a taken port is not a lab-seed database"
        );
    }

    #[test]
    fn a_recovery_moves_only_the_chain_database() {
        let dir = lab_seed_dir();
        // A previous recovery's copy is replaced, not kept beside the new one.
        std::fs::write(dir.path().join(LAB_SEED_BACKUP), b"an older, equally unusable chain")
            .expect("stale backup");

        let backup = backup_lab_seed_chain(dir.path()).expect("the database moves");

        assert_eq!(backup, dir.path().join(LAB_SEED_BACKUP));
        assert_eq!(std::fs::read(&backup).unwrap(), b"a v2.0.0 chain");
        assert!(!dir.path().join(CHAIN_DB).exists(), "the refused database is out of the way");
        assert_eq!(
            std::fs::read(dir.path().join("identity.key")).unwrap(),
            b"this node's peer identity",
            "the peer identity survives"
        );
        assert_eq!(
            std::fs::read(dir.path().join("wallets").join("wallet.dat")).unwrap(),
            b"the wallet file",
            "the wallet survives"
        );
    }

    #[test]
    fn a_missing_database_is_reported_rather_than_silently_retried() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = backup_lab_seed_chain(dir.path()).expect_err("nothing to move");
        assert!(format!("{err:#}").contains(CHAIN_DB), "{err:#}");
    }

    #[tokio::test]
    async fn a_lab_seed_failure_is_retried_once_over_a_fresh_database() {
        let dir = lab_seed_dir();
        let calls = Arc::new(AtomicUsize::new(0));
        let moved_before_retry = Arc::new(AtomicUsize::new(0));
        let attempt = {
            let calls = calls.clone();
            let moved_before_retry = moved_before_retry.clone();
            let data_dir = dir.path().to_path_buf();
            move || {
                let calls = calls.clone();
                let moved_before_retry = moved_before_retry.clone();
                let data_dir = data_dir.clone();
                async move {
                    if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        // The first attempt is the one that opens the real,
                        // refused database.
                        assert!(data_dir.join(CHAIN_DB).exists());
                        return Err(lab_seed_refusal());
                    }
                    // The retry must find the database already moved: what it
                    // creates from here is this build's own chain.
                    if !data_dir.join(CHAIN_DB).exists()
                        && data_dir.join(LAB_SEED_BACKUP).exists()
                    {
                        moved_before_retry.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok("started")
                }
            }
        };

        let started = start_after_lab_seed_recovery(dir.path(), attempt)
            .await
            .expect("the retry starts the node");

        assert_eq!(started, "started");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "one retry, not a loop");
        assert_eq!(
            moved_before_retry.load(Ordering::SeqCst),
            1,
            "the retry runs after the database has moved"
        );
        assert_eq!(
            std::fs::read(dir.path().join(LAB_SEED_BACKUP)).unwrap(),
            b"a v2.0.0 chain"
        );
        assert_eq!(
            std::fs::read(dir.path().join("identity.key")).unwrap(),
            b"this node's peer identity"
        );
        assert_eq!(
            std::fs::read(dir.path().join("wallets").join("wallet.dat")).unwrap(),
            b"the wallet file"
        );
    }

    #[tokio::test]
    async fn another_failure_is_reported_without_moving_the_database() {
        let dir = lab_seed_dir();
        let calls = Arc::new(AtomicUsize::new(0));
        let attempt = {
            let calls = calls.clone();
            move || {
                let calls = calls.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Err::<(), _>(anyhow!("opening /tmp/chain.redb: Address already in use"))
                }
            }
        };

        let out = start_after_lab_seed_recovery(dir.path(), attempt).await;

        assert!(out.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1, "no retry for a fault a move cannot fix");
        assert!(dir.path().join(CHAIN_DB).exists(), "the database stays put");
        assert!(!dir.path().join(LAB_SEED_BACKUP).exists());
    }

    #[tokio::test]
    async fn a_second_lab_seed_refusal_is_reported_not_retried_again() {
        let dir = lab_seed_dir();
        let calls = Arc::new(AtomicUsize::new(0));
        let attempt = {
            let calls = calls.clone();
            move || {
                let calls = calls.clone();
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Err::<(), _>(lab_seed_refusal())
                }
            }
        };

        let out = start_after_lab_seed_recovery(dir.path(), attempt).await;

        assert!(out.is_err(), "the second refusal is reported");
        assert_eq!(calls.load(Ordering::SeqCst), 2, "still one retry, not a loop");
        assert!(dir.path().join(LAB_SEED_BACKUP).exists(), "the first move happened");
    }
}
