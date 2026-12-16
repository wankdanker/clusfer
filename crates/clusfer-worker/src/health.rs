//! Engine health, as a watch channel the pull loop follows.

use std::time::Duration;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

/// Poll `url` every `every`; the channel is `true` while it answers 2xx.
pub fn poll(url: String, every: Duration, shutdown: CancellationToken) -> watch::Receiver<bool> {
    let (tx, rx) = watch::channel(false);
    let client = reqwest::Client::builder().timeout(Duration::from_secs(5)).build().expect("HTTP client");
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(every);
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = tick.tick() => {}
            }
            let ok = matches!(client.get(&url).send().await, Ok(r) if r.status().is_success());
            if *tx.borrow() != ok {
                tracing::info!(%url, healthy = ok, "engine health changed");
            }
            tx.send_replace(ok);
        }
    });
    rx
}

/// A channel that is always healthy, for engines run and watched by someone else.
pub fn always() -> watch::Receiver<bool> {
    let (tx, rx) = watch::channel(true);
    // Keep the sender alive so `changed()` never reports a closed channel.
    std::mem::forget(tx);
    rx
}
