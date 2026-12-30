//! The clusfer worker: engines on localhost, a pull loop per engine instance.

pub mod announce;
pub mod budget;
pub mod caps;
pub mod engine;
pub mod executor;
pub mod fit;
pub mod google;
pub mod health;
pub mod hw;
pub mod install;
pub mod managed;
pub mod metrics;
pub mod overflow;
pub mod process;
pub mod pull;
pub mod request_map;
pub mod spec;

pub use executor::{Body, ExecError, Executor, HttpEngine, Response};
pub use pull::{Instance, Outcome, PullOptions};

/// Install the TLS crypto provider reqwest and async-nats use. Call once at start.
// rustls marks the ring provider deprecated (no post-quantum key exchange); Lictor uses it too.
#[allow(deprecated)]
pub fn install_crypto() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}
