//! Downloads with a pinned checksum, and archive extraction.
//!
//! An install goes into a temporary directory next to its final place and is renamed when
//! complete, so a crash or a second worker on the same data directory never sees half of one.

use futures::StreamExt;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::io::AsyncWriteExt;

/// Download `url` to `dest`, checking its SHA-256 against `sha256` (lowercase hex; empty
/// skips the check). `HF_TOKEN` is sent to Hugging Face, for gated files.
pub async fn download(url: &str, dest: &Path, sha256: &str) -> Result<(), String> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()
        .map_err(|e| e.to_string())?;
    let mut req = client.get(url);
    if url.starts_with("https://huggingface.co/")
        && let Ok(token) = std::env::var("HF_TOKEN")
        && !token.is_empty()
    {
        req = req.bearer_auth(token);
    }
    let resp = req.send().await.map_err(|e| format!("downloading {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("downloading {url}: HTTP {}", resp.status()));
    }
    let total = resp.content_length();
    tracing::info!(%url, mib = total.map(|b| b / (1024 * 1024)), "downloading");
    // Its own temporary file: two workers sharing a data directory may download it at once.
    let part = dest.with_extension(format!("part-{}-{}", std::process::id(), crate::install::nonce()));
    let mut file = tokio::fs::File::create(&part).await.map_err(|e| format!("{}: {e}", part.display()))?;
    let mut hasher = Sha256::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("downloading {url}: {e}"))?;
        hasher.update(&chunk);
        file.write_all(&chunk).await.map_err(|e| format!("{}: {e}", part.display()))?;
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    let got = hex(&hasher.finalize());
    if !sha256.is_empty() && got != sha256 {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(format!("{url}: checksum mismatch (expected {sha256}, got {got})"));
    }
    match tokio::fs::rename(&part, dest).await {
        Ok(()) => Ok(()),
        // Someone else finished first.
        Err(_) if dest.is_file() => {
            let _ = tokio::fs::remove_file(&part).await;
            Ok(())
        }
        Err(e) => Err(format!("{}: {e}", dest.display())),
    }
}

/// A number unlikely to repeat, for temporary file names.
pub fn nonce() -> u64 {
    use std::hash::{BuildHasher, RandomState};
    RandomState::new().hash_one(std::time::SystemTime::now())
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Extract a `.tar.gz` or `.zip` archive into `into` (created if missing).
pub async fn extract(archive: &Path, into: &Path) -> Result<(), String> {
    let archive = archive.to_path_buf();
    let into = into.to_path_buf();
    tokio::task::spawn_blocking(move || extract_blocking(&archive, &into)).await.map_err(|e| e.to_string())?
}

fn extract_blocking(archive: &Path, into: &Path) -> Result<(), String> {
    let err = |e: std::io::Error| format!("extracting {}: {e}", archive.display());
    std::fs::create_dir_all(into).map_err(err)?;
    let file = std::fs::File::open(archive).map_err(err)?;
    let name = archive.to_string_lossy();
    if name.ends_with(".zip") {
        let mut zip = zip::ZipArchive::new(file).map_err(|e| format!("extracting {name}: {e}"))?;
        zip.extract(into).map_err(|e| format!("extracting {name}: {e}"))
    } else if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
        tar.set_preserve_permissions(true);
        tar.unpack(into).map_err(err)
    } else {
        Err(format!("{name}: unknown archive type"))
    }
}

/// A pinned download: where it comes from and what it must hash to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asset {
    pub url_base: &'static str,
    pub file: &'static str,
    pub sha256: &'static str,
}

/// Make sure `asset` is downloaded and extracted at `dir`, and return `dir`.
/// Does nothing when `dir` exists already (it only appears once complete).
pub async fn ensure_extracted(asset: &Asset, dir: &Path) -> Result<PathBuf, String> {
    if dir.is_dir() {
        return Ok(dir.to_path_buf());
    }
    let parent = dir.parent().ok_or("install directory has no parent")?;
    tokio::fs::create_dir_all(parent).await.map_err(|e| format!("{}: {e}", parent.display()))?;
    let tmp =
        parent.join(format!(".{}.tmp-{}", dir.file_name().unwrap_or_default().to_string_lossy(), std::process::id()));
    let _ = tokio::fs::remove_dir_all(&tmp).await;
    tokio::fs::create_dir_all(&tmp).await.map_err(|e| format!("{}: {e}", tmp.display()))?;
    let archive = tmp.join(asset.file);
    let result = async {
        download(&format!("{}/{}", asset.url_base, asset.file), &archive, asset.sha256).await?;
        let unpacked = tmp.join("x");
        extract(&archive, &unpacked).await?;
        match tokio::fs::rename(&unpacked, dir).await {
            Ok(()) => Ok(()),
            Err(_) if dir.is_dir() => Ok(()), // another worker finished first
            Err(e) => Err(format!("{}: {e}", dir.display())),
        }
    }
    .await;
    let _ = tokio::fs::remove_dir_all(&tmp).await;
    result.map(|()| dir.to_path_buf())
}

/// Find an executable named `name` (plus `.exe` on Windows) in `dir` or one of its subdirectories.
pub fn find_executable(dir: &Path, name: &str) -> Option<PathBuf> {
    let file = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    let direct = dir.join(&file);
    if direct.is_file() {
        return Some(direct);
    }
    std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path().join(&file)).find(|p| p.is_file())
}

/// Look `name` up on `PATH`.
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let names: Vec<String> =
        if cfg!(windows) { vec![format!("{name}.exe"), name.to_string()] } else { vec![name.to_string()] };
    std::env::split_paths(&path).flat_map(|d| names.iter().map(move |n| d.join(n))).find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn extracts_tar_gz_and_finds_the_binary() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src/llama-b1");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("llama-server"), "#!/bin/sh\n").unwrap();
        let archive = dir.path().join("a.tar.gz");
        {
            let f = std::fs::File::create(&archive).unwrap();
            let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            let mut tar = tar::Builder::new(gz);
            tar.append_dir_all("llama-b1", &src).unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        }
        let out = dir.path().join("out");
        extract(&archive, &out).await.unwrap();
        let found = find_executable(&out, "llama-server").unwrap();
        assert_eq!(found, out.join("llama-b1/llama-server"));
        assert!(find_executable(&out, "nope").is_none());
    }

    #[test]
    fn hex_is_lowercase() {
        assert_eq!(hex(&[0x0a, 0xff]), "0aff");
    }

    fn tar_gz(dir: &Path) -> Vec<u8> {
        let src = dir.join("pkg");
        std::fs::create_dir_all(src.join("bin")).unwrap();
        std::fs::write(src.join("bin").join("tool"), "#!/bin/sh\n").unwrap();
        let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        tar.append_dir_all("pkg", &src).unwrap();
        tar.into_inner().unwrap().finish().unwrap()
    }

    /// Serves `files` by name; anything else is a 404. Counts requests.
    async fn server(files: Vec<(&'static str, Vec<u8>)>) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let hits = std::sync::Arc::new(AtomicUsize::new(0));
        let h = hits.clone();
        let files = std::sync::Arc::new(files);
        let app = axum::Router::new().route(
            "/{name}",
            axum::routing::get(move |axum::extract::Path(name): axum::extract::Path<String>| {
                let files = files.clone();
                h.fetch_add(1, Ordering::SeqCst);
                async move {
                    match files.iter().find(|(n, _)| *n == name) {
                        Some((_, b)) => Ok(b.clone()),
                        None => Err(axum::http::StatusCode::NOT_FOUND),
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (url, hits)
    }

    fn sha(b: &[u8]) -> String {
        hex(&Sha256::digest(b))
    }

    #[tokio::test]
    async fn downloads_check_their_checksum() {
        crate::install_crypto();
        let dir = tempfile::tempdir().unwrap();
        let body = b"engine bytes".to_vec();
        let (url, _) = server(vec![("e.bin", body.clone())]).await;
        let dest = dir.path().join("e.bin");
        download(&format!("{url}/e.bin"), &dest, &sha(&body)).await.unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        // An empty checksum skips the check.
        download(&format!("{url}/e.bin"), &dir.path().join("f.bin"), "").await.unwrap();

        let bad = dir.path().join("bad.bin");
        let err = download(&format!("{url}/e.bin"), &bad, &"0".repeat(64)).await.unwrap_err();
        assert!(err.contains("checksum mismatch") && err.contains(&sha(&body)), "{err}");
        let err = download(&format!("{url}/missing"), &bad, "").await.unwrap_err();
        assert!(err.contains("HTTP 404"), "{err}");
        let err = download("http://127.0.0.1:9/x", &bad, "").await.unwrap_err();
        assert!(err.starts_with("downloading http://127.0.0.1:9/x"), "{err}");
        // Nothing half-written is left behind.
        let left: Vec<_> = std::fs::read_dir(dir.path()).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left.len(), 2, "{left:?}");
    }

    #[tokio::test]
    async fn ensure_extracted_installs_once() {
        crate::install_crypto();
        let dir = tempfile::tempdir().unwrap();
        let archive = tar_gz(dir.path());
        let digest: &'static str = Box::leak(sha(&archive).into_boxed_str());
        let (url, hits) = server(vec![("pkg.tar.gz", archive)]).await;
        let base: &'static str = Box::leak(url.into_boxed_str());
        let asset = Asset { url_base: base, file: "pkg.tar.gz", sha256: digest };
        let at = dir.path().join("engines").join("pkg-1");
        assert_eq!(ensure_extracted(&asset, &at).await.unwrap(), at);
        assert!(find_executable(&at, "tool").is_none(), "one level down only");
        assert!(find_executable(&at.join("pkg"), "tool").is_some());
        // Present already: no download.
        ensure_extracted(&asset, &at).await.unwrap();
        assert_eq!(hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        // A bad checksum installs nothing and leaves no temporary directory.
        let wrong = Asset { sha256: "00", ..asset };
        let other = dir.path().join("engines").join("pkg-2");
        assert!(ensure_extracted(&wrong, &other).await.unwrap_err().contains("checksum mismatch"));
        let names: Vec<String> = std::fs::read_dir(dir.path().join("engines"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["pkg-1"]);
    }

    #[tokio::test]
    async fn extracts_zip_and_refuses_other_archives() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.zip");
        {
            let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
            zip.start_file("llama/llama-server.exe", zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(b"MZ").unwrap();
            zip.finish().unwrap();
        }
        let out = dir.path().join("out");
        extract(&path, &out).await.unwrap();
        assert!(out.join("llama/llama-server.exe").is_file());

        let rar = dir.path().join("a.rar");
        std::fs::write(&rar, "x").unwrap();
        assert!(extract(&rar, &out).await.unwrap_err().contains("unknown archive type"));
        let broken = dir.path().join("b.zip");
        std::fs::write(&broken, "not a zip").unwrap();
        assert!(extract(&broken, &out).await.unwrap_err().starts_with("extracting"));
        assert!(extract(&dir.path().join("none.tar.gz"), &out).await.is_err());
    }

    #[test]
    fn which_finds_programs_on_path() {
        assert!(which("sh").is_some() || cfg!(windows));
        assert!(which("surely-not-a-program-clusfer").is_none());
    }
}
