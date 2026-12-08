//! The embedded midwimble node starts in-process on its own thread, serves
//! its chain state and blocks to walletd, and the MDW account scans what it
//! serves. Offline: the seed is unreachable here, so the chain is genesis.

use midstate_walletd::mwb_account::{BlockView, MwbAccount};
use midstate_walletd::mwb_node::{start_mwb_node, MwbNodeConfig};
use midwimble::core::mw::stealth::WalletKeys;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// A bare HTTP/1.0 GET: status line and body.
async fn get(base: &str, path: &str) -> (String, String) {
    let host = base.trim_start_matches("http://").trim_end_matches('/');
    let mut s = tokio::net::TcpStream::connect(host).await.expect("the explorer listens");
    s.write_all(format!("GET {path} HTTP/1.0\r\nHost: {host}\r\n\r\n").as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await.unwrap();
    let text = String::from_utf8_lossy(&buf).to_string();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    (head.lines().next().unwrap_or("").to_string(), body.to_string())
}

#[tokio::test(flavor = "multi_thread")]
async fn the_midwimble_node_starts_serves_its_explorer_and_its_blocks_scan() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = MwbNodeConfig {
        data_dir: dir.path().join("midwimble"),
        p2p_port: 0,
        bootstrap: Vec::new(),
        explorer_port: Some(0),
        midstate_rpc: None,
    };
    let node = start_mwb_node(cfg.clone()).await.expect("the node starts");
    let h = node.handle.clone();

    let state = h.state();
    assert!(state.height >= 1, "genesis is applied");
    let genesis = h.storage().load_batch(0).unwrap().expect("block 0 is stored");

    let keys = WalletKeys::random();
    let mut acct = MwbAccount::starting_at(0);
    let d = acct.scan(&keys, &BlockView::of(0, &genesis)).unwrap();
    assert!(d.received.is_empty(), "nothing in genesis is ours");
    assert_eq!(acct.scanned, 1);
    assert!(h.mempool().await.unwrap().is_empty());

    // The explorer: on loopback, its page and the JSON it reads.
    let url = node.explorer.clone().expect("the explorer is served");
    assert!(url.starts_with("http://127.0.0.1:"), "{url}");
    let (status, page) = get(&url, "/").await;
    assert!(status.contains("200"), "{status}");
    assert!(page.contains("Midwimble"), "the explorer's page");
    let (status, block) = get(&url, "/explorer/block/0").await;
    assert!(status.contains("200"), "{status}: {block}");
    assert!(block.contains("\"height\":0"), "{block}");

    // A second node on the same data directory is refused, not corrupted.
    assert!(start_mwb_node(cfg).await.is_err());
    h.shutdown();
}

/// A v2.0.0 database — its PQ set written under the laboratory seed, which
/// this build refuses — is moved aside on startup: the node comes up on a
/// fresh chain, keeps its identity, and leaves the refused copy beside it.
#[tokio::test(flavor = "multi_thread")]
async fn a_legacy_lab_seed_database_is_moved_aside_and_the_node_starts() {
    let dir = tempfile::tempdir().unwrap();
    let mwb = dir.path().join("midwimble");
    std::fs::create_dir_all(&mwb).unwrap();
    // Exactly the shape midwimble refuses at `Storage::load_lact_utxos`: a
    // snapshot whose seed is the laboratory one.
    {
        let storage = midwimble::storage::Storage::open(&mwb).expect("open the legacy database");
        storage
            .save_lact_utxos(&midwimble::core::lact::ledger::LactUtxoSet::lab())
            .expect("write a lab-seed snapshot");
    }
    let cfg = MwbNodeConfig {
        data_dir: mwb.clone(),
        p2p_port: 0,
        bootstrap: Vec::new(),
        explorer_port: None,
        midstate_rpc: None,
    };

    let node = start_mwb_node(cfg).await.expect("the node recovers and starts");
    let h = node.handle.clone();

    let backup = mwb.join("chain.redb.lab-seed-bak");
    assert!(backup.is_file(), "the refused database is kept beside the new one");
    assert!(mwb.join("identity.key").is_file(), "the peer identity is preserved");
    assert!(h.state().height >= 1, "the fresh chain has its genesis");

    // The moved copy is the refused one: reopened, it still holds the lab-seed
    // snapshot and is refused by name.
    let moved = tempfile::tempdir().unwrap();
    std::fs::copy(&backup, moved.path().join("chain.redb")).unwrap();
    let refused = match midwimble::storage::Storage::open(moved.path())
        .and_then(|s| s.load_lact_utxos())
    {
        Ok(_) => panic!("the moved database must still refuse to load"),
        Err(e) => format!("{e:#}"),
    };
    assert!(refused.contains("LAB_SEED"), "{refused}");

    h.shutdown();
}
