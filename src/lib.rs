// Wasm-safe modules (Pure Math & Cryptography)
pub mod core;
pub mod wallet;

//  Native-only modules (Storage, Networking, Sockets)
#[cfg(not(target_arch = "wasm32"))]
pub mod storage;

#[cfg(not(target_arch = "wasm32"))]
pub mod mempool;

#[cfg(not(target_arch = "wasm32"))]
pub mod network;

#[cfg(not(target_arch = "wasm32"))]
pub mod node;

#[cfg(not(target_arch = "wasm32"))]
pub mod rpc;

#[cfg(not(target_arch = "wasm32"))]
pub mod metrics;

// Wasm-safe: Pure data structures and PoW math used by the light client
pub mod chat;

// Wasm-safe: sealed chat messages between names (ML-KEM-512 + XChaCha20-Poly1305).
pub mod sealed;

#[cfg(not(target_arch = "wasm32"))]
pub mod mining;

// Bonded PoW on the node: the mining key, the bond operation pool and the
// bond tail of every template (consensus is in `core::bonds`).
#[cfg(not(target_arch = "wasm32"))]
pub mod bond_node;

#[cfg(not(target_arch = "wasm32"))]
pub mod license;

#[cfg(not(target_arch = "wasm32"))]
pub mod pool;

#[cfg(not(target_arch = "wasm32"))]
pub mod sync;
#[cfg(not(target_arch = "wasm32"))]
pub mod checkpoints;

#[cfg(not(target_arch = "wasm32"))]
pub mod mix;

// Export the core types everywhere
pub use core::types::*;
