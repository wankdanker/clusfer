//! Bodies too big for one NATS message go through the `bodies` object store: the message
//! carries [`header::BODY_REF`](crate::header::BODY_REF) naming the object, and an empty
//! payload. Requests (`req-<job id>`) are deleted by the gateway once the request ends;
//! replies (`rep-<job id>`) by the gateway once read. The bucket drops anything left
//! behind (a crashed process) after [`MAX_AGE`].

use async_nats::jetstream::{self, object_store::ObjectStore};
use bytes::Bytes;
use std::time::Duration;
use tokio::io::AsyncReadExt;

/// The object store bucket.
pub const BUCKET: &str = crate::BODIES_BUCKET;
/// Objects older than this are dropped.
pub const MAX_AGE: Duration = Duration::from_secs(900);
/// Room left in a message for headers.
const HEADROOM: usize = 64 * 1024;

/// The bucket, created if missing.
pub async fn bucket(js: &jetstream::Context, replicas: usize) -> Result<ObjectStore, String> {
    if let Ok(store) = js.get_object_store(BUCKET).await {
        return Ok(store);
    }
    js.create_object_store(jetstream::object_store::Config {
        bucket: BUCKET.to_string(),
        description: Some("clusfer request and reply bodies too big for one message".into()),
        max_age: MAX_AGE,
        num_replicas: replicas.max(1),
        ..Default::default()
    })
    .await
    .map_err(|e| format!("creating the {BUCKET} object store: {e}"))
}

/// Largest body sent inline on a connection to a server with this payload limit.
pub fn inline_limit(max_payload: usize) -> usize {
    max_payload.saturating_sub(HEADROOM).max(16 * 1024)
}

/// The object holding a job's request body.
pub fn request_object(job_id: &str) -> String {
    format!("req-{job_id}")
}

/// The object holding a job's reply body.
pub fn reply_object(job_id: &str) -> String {
    format!("rep-{job_id}")
}

pub async fn put(store: &ObjectStore, name: &str, body: &Bytes) -> Result<(), String> {
    let mut reader: &[u8] = body.as_ref();
    store.put(name, &mut reader).await.map(|_| ()).map_err(|e| format!("storing body {name}: {e}"))
}

pub async fn get(store: &ObjectStore, name: &str) -> Result<Bytes, String> {
    let mut object = store.get(name).await.map_err(|e| format!("reading body {name}: {e}"))?;
    let mut out = Vec::new();
    object.read_to_end(&mut out).await.map_err(|e| format!("reading body {name}: {e}"))?;
    Ok(Bytes::from(out))
}

pub async fn delete(store: &ObjectStore, name: &str) {
    let _ = store.delete(name).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_limits() {
        assert_eq!(request_object("01J"), "req-01J");
        assert_eq!(reply_object("01J"), "rep-01J");
        assert_eq!(inline_limit(1024 * 1024), 1024 * 1024 - 64 * 1024);
        assert_eq!(inline_limit(1000), 16 * 1024);
    }
}
