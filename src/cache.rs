// What's downloaded: the model files in Apollo's cache (llama.cpp's own layout, models--owner--repo/snapshots/...).

use crate::paths::Paths;
use std::path::{Path, PathBuf};

/// Every file in a model's snapshots, subfolders included (some repositories keep each quantization's split files in a
/// folder of its own, like UD-Q4_K_M/...-00001-of-00002.gguf).
fn snapshot_files(snapshots: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(snapshots).into_iter().flatten().flatten().map(|s| s.path()).collect();
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            // Files in a snapshot are links to blobs: follow them to tell a folder from a file.
            if std::fs::metadata(&p).map(|m| m.is_dir()).unwrap_or(false) {
                dirs.push(p);
            } else {
                files.push(p);
            }
        }
    }
    files
}

fn snapshots(paths: &Paths, repo: &str) -> PathBuf {
    paths.cache.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots")
}

/// The size on disk of a downloaded model (owner/repo:QUANT): its files in the cache, vision projector included. A file
/// is counted once however many snapshots link it (a repository updated on Hugging Face keeps its older snapshot).
pub fn model_size(paths: &Paths, id: &str) -> u64 {
    use std::os::unix::fs::MetadataExt;
    let Some((repo, quant)) = id.split_once(':') else { return 0 };
    let quant = quant.to_lowercase();
    let mut seen = std::collections::HashSet::new();
    let mut total = 0;
    for f in snapshot_files(&snapshots(paths, repo)) {
        let name = f.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        if name.ends_with(".gguf")
            && (name.contains(&quant) || name.starts_with("mmproj"))
            && let Ok(m) = std::fs::metadata(&f)
            && seen.insert((m.dev(), m.ino()))
        {
            total += m.len();
        }
    }
    total
}

/// The model's own file (the first part of a split one), not its sidecars.
pub fn model_file(paths: &Paths, id: &str) -> Option<PathBuf> {
    let (repo, quant) = id.split_once(':')?;
    let quant = quant.to_lowercase();
    let mut found: Vec<PathBuf> = snapshot_files(&snapshots(paths, repo))
        .into_iter()
        .filter(|p| {
            let n = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
            n.ends_with(".gguf") && n.contains(&quant) && !n.starts_with("mmproj") && !n.starts_with("mtp")
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// Whether the model (owner/repo:QUANT) is downloaded.
pub fn downloaded(paths: &Paths, id: &str) -> bool {
    model_file(paths, id).is_some()
}
