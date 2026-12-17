// What's downloaded: the model files in Apollo's cache (llama.cpp's own layout, models--owner--repo/snapshots/...).

use crate::paths::Paths;
use anyhow::Result;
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
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let n = name.to_lowercase();
            n.ends_with(".gguf") && n.contains(&quant) && !is_sidecar(&name)
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// A file llama.cpp's downloader pairs with a model rather than lists as one: a vision projector, an MTP head or a
/// DFlash draft (its keyword anywhere in the name, matched as llama.cpp does: case and all).
pub fn is_sidecar(name: &str) -> bool {
    ["mmproj", "mtp-", "dflash-"].iter().any(|k| name.contains(k))
}

/// Whether the model (owner/repo:QUANT) is downloaded.
pub fn downloaded(paths: &Paths, id: &str) -> bool {
    model_file(paths, id).is_some()
}

/// Delete a downloaded model's files (owner/repo:QUANT) without llama-server, which won't delete a model it has once
/// listed by its settings, even after they are gone: its links in every snapshot, its vision projector and other
/// sidecars too when no other quantization of the repository is left, then the files nothing links. Returns the bytes
/// freed.
pub fn remove_model(paths: &Paths, id: &str) -> u64 {
    let Some((repo, quant)) = id.split_once(':') else { return 0 };
    let quant = quant.to_lowercase();
    let snaps = snapshots(paths, repo);
    let model_file = |p: &Path| {
        let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        name.to_lowercase().ends_with(".gguf") && !is_sidecar(&name)
    };
    for f in snapshot_files(&snaps) {
        let name = f.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        if model_file(&f) && name.contains(&quant) {
            let _ = std::fs::remove_file(&f);
        }
    }
    if !snapshot_files(&snaps).iter().any(|f| model_file(f)) {
        for f in snapshot_files(&snaps) {
            let _ = std::fs::remove_file(&f);
        }
    }
    for snap in std::fs::read_dir(&snaps).into_iter().flatten().flatten() {
        remove_empty_dirs(&snap.path());
    }
    let repo_dir = snaps.parent().expect("in a repository").to_path_buf();
    let freed = prune_repo(&repo_dir);
    // Nothing of the repository left: its folder goes too (refs, and downloads that never finished).
    if std::fs::read_dir(&snaps).map(|mut d| d.next().is_none()).unwrap_or(true) {
        let _ = std::fs::remove_dir_all(&repo_dir);
    }
    freed
}

/// Link a file of the snapshot `rev` (its path in the repository) to a blob, as llama.cpp's cache does, replacing what
/// was linked there.
pub fn link_blob(repo_dir: &Path, rev: &str, file: &str, blob_name: &str) -> Result<()> {
    let link = repo_dir.join("snapshots").join(rev).join(file);
    std::fs::create_dir_all(link.parent().expect("in a snapshot"))?;
    let _ = std::fs::remove_file(&link);
    let up = "../".repeat(2 + file.matches('/').count());
    std::os::unix::fs::symlink(format!("{up}blobs/{blob_name}"), &link)?;
    Ok(())
}

/// What `update` did.
#[derive(Default, Debug)]
pub struct Updated {
    /// Files that changed and were downloaded.
    pub changed: Vec<String>,
    /// Files the repository no longer has: the ones on disk are kept.
    pub gone: Vec<String>,
}

/// Bring a downloaded model (owner/repo:QUANT) up to the repository's commit `rev`, which llama-server won't do for a
/// model it has: its files and sidecars in the snapshot on disk are linked into a snapshot for `rev`, those unchanged
/// to the same file, those changed downloaded by `fetch` (to the path given); then `rev` becomes the one in use.
/// A table put in place of the model's own part is left to tables::place. Nothing happens when `rev` is the one on
/// disk. The files replaced go with the next cache::prune.
pub fn update(paths: &Paths, id: &str, rev: &str, tree: &[crate::hf::File], fetch: &dyn Fn(&crate::hf::File, &Path) -> Result<()>) -> Result<Updated> {
    let mut done = Updated::default();
    let Some((repo, quant)) = id.split_once(':') else { return Ok(done) };
    let quant = quant.to_lowercase();
    let snaps = snapshots(paths, repo);
    let repo_dir = snaps.parent().expect("in a repository").to_path_buf();
    let named = std::fs::read_to_string(repo_dir.join("refs/main")).ok().map(|s| s.trim().to_string()).filter(|s| snaps.join(s).is_dir());
    let newest = || {
        std::fs::read_dir(&snaps).into_iter().flatten().flatten().filter(|e| e.path().is_dir()).max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok()).map(|e| e.file_name().to_string_lossy().into_owned())
    };
    let Some(current) = named.or_else(newest) else { return Ok(done) };
    if current == rev {
        return Ok(done);
    }
    let old = snaps.join(&current);
    for link in snapshot_files_in(&old) {
        let rel = link.strip_prefix(&old).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        let name = link.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let lower = name.to_lowercase();
        let ours = is_sidecar(&name) || (lower.ends_with(".gguf") && lower.contains(&quant));
        let target = std::fs::read_link(&link).ok().and_then(|t| t.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_default();
        if !ours || target.contains(".part-") || std::fs::symlink_metadata(snaps.join(rev).join(&rel)).is_ok() {
            continue;
        }
        match tree.iter().find(|f| f.path == rel) {
            Some(f) if f.sha256.as_deref() == Some(target.as_str()) => link_blob(&repo_dir, rev, &rel, &target)?,
            Some(f) => {
                let blob_name = f.sha256.clone().unwrap_or_else(|| rel.replace('/', "--"));
                let blob = repo_dir.join("blobs").join(&blob_name);
                if !std::fs::metadata(&blob).is_ok_and(|m| m.len() == f.size) {
                    fetch(f, &blob)?;
                }
                link_blob(&repo_dir, rev, &rel, &blob_name)?;
                done.changed.push(rel);
            }
            None => {
                link_blob(&repo_dir, rev, &rel, &target)?;
                done.gone.push(rel);
            }
        }
    }
    std::fs::create_dir_all(repo_dir.join("refs"))?;
    std::fs::write(repo_dir.join("refs/main"), rev)?;
    Ok(done)
}

/// Clear what updates on Hugging Face left behind. A repository updated there gets a new snapshot when it is pulled
/// again, and the older snapshot keeps linking the files it replaced: a second copy of a 20 GB model, unused. For each
/// file path, the newest snapshot's link is kept (the one `refs/main` names first, then the most recent) and older
/// links to the same path go; a quantization only an older snapshot has stays. Then every downloaded file no snapshot
/// links is removed, except unfinished downloads. Returns each repository's freed bytes.
pub fn prune(paths: &Paths) -> Vec<(String, u64)> {
    let mut freed = Vec::new();
    for repo_dir in std::fs::read_dir(&paths.cache).into_iter().flatten().flatten().map(|e| e.path()) {
        let Some(name) = repo_dir.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        let Some(repo) = name.strip_prefix("models--") else { continue };
        let bytes = prune_repo(&repo_dir);
        if bytes > 0 {
            freed.push((repo.replacen("--", "/", 1), bytes));
        }
    }
    freed
}

fn prune_repo(repo_dir: &Path) -> u64 {
    let snaps_dir = repo_dir.join("snapshots");
    let blobs_dir = repo_dir.join("blobs");
    // Newest first: the snapshots the refs name, then by when they were made.
    let named: Vec<String> = std::fs::read_dir(repo_dir.join("refs")).into_iter().flatten().flatten().filter_map(|r| std::fs::read_to_string(r.path()).ok()).map(|s| s.trim().to_string()).collect();
    let mut snaps: Vec<(bool, std::time::SystemTime, PathBuf)> = std::fs::read_dir(&snaps_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().is_dir())
        .map(|e| {
            let named = named.iter().any(|n| e.file_name().to_string_lossy() == *n);
            (named, e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), e.path())
        })
        .collect();
    snaps.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));

    let mut seen = std::collections::HashSet::new();
    for (_, _, snap) in &snaps {
        for link in snapshot_files_in(snap) {
            let rel = link.strip_prefix(snap).map(Path::to_path_buf).unwrap_or_default();
            if !seen.insert(rel) {
                let _ = std::fs::remove_file(&link);
            }
        }
        remove_empty_dirs(snap);
    }

    // The files the remaining links point at.
    let mut used = std::collections::HashSet::new();
    for (_, _, snap) in &snaps {
        for link in snapshot_files_in(snap) {
            if let Ok(target) = std::fs::canonicalize(&link) {
                used.insert(target);
            }
        }
    }
    let mut bytes = 0;
    for blob in std::fs::read_dir(&blobs_dir).into_iter().flatten().flatten().map(|e| e.path()) {
        let name = blob.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if name.ends_with(".downloadInProgress") || !blob.is_file() {
            continue;
        }
        if std::fs::canonicalize(&blob).is_ok_and(|b| !used.contains(&b)) {
            let size = std::fs::metadata(&blob).map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(&blob).is_ok() {
                bytes += size;
            }
        }
    }
    bytes
}

/// The files of one snapshot (links to blobs), subfolders included.
fn snapshot_files_in(snap: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut dirs = vec![snap.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                dirs.push(p);
            } else {
                files.push(p);
            }
        }
    }
    files
}

/// What a repository's folder in the cache held before a download (its files, links and blobs), so that a download that
/// fails can be taken back: nothing it left stays.
pub struct Before {
    repo_dir: PathBuf,
    existed: bool,
    entries: std::collections::HashSet<PathBuf>,
}

/// The files under `dir`, links not followed.
fn entries_in(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                dirs.push(e.path());
            } else {
                found.push(e.path());
            }
        }
    }
    found
}

pub fn before(paths: &Paths, repo: &str) -> Before {
    let repo_dir = snapshots(paths, repo).parent().expect("in a repository").to_path_buf();
    Before { existed: repo_dir.exists(), entries: entries_in(&repo_dir).into_iter().collect(), repo_dir }
}

/// Remove what was added to the repository's folder since `before` (finished files and unfinished ones), and the folder
/// itself if it wasn't there. Returns the bytes freed.
pub fn undo(b: &Before) -> u64 {
    let mut bytes = 0;
    for p in entries_in(&b.repo_dir).into_iter().filter(|p| !b.entries.contains(p)) {
        let size = std::fs::symlink_metadata(&p).map(|m| if m.is_file() { m.len() } else { 0 }).unwrap_or(0);
        if std::fs::remove_file(&p).is_ok() {
            bytes += size;
        }
    }
    if b.existed {
        for sub in ["snapshots", "blobs"] {
            for e in std::fs::read_dir(b.repo_dir.join(sub)).into_iter().flatten().flatten() {
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    remove_empty_dirs(&e.path());
                }
            }
        }
    } else {
        let _ = std::fs::remove_dir_all(&b.repo_dir);
    }
    bytes
}

/// Remove downloads that stopped: llama.cpp's unfinished files (….downloadInProgress) not written to for `idle`, and the
/// folder of a repository left with nothing downloaded. Returns the repositories and the bytes freed.
pub fn clear_unfinished(paths: &Paths, idle: std::time::Duration) -> Vec<(String, u64)> {
    let mut freed = Vec::new();
    for repo_dir in std::fs::read_dir(&paths.cache).into_iter().flatten().flatten().map(|e| e.path()) {
        let Some(name) = repo_dir.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        let Some(repo) = name.strip_prefix("models--") else { continue };
        let mut bytes = 0;
        let mut any = false;
        for p in entries_in(&repo_dir) {
            if !p.to_string_lossy().ends_with(".downloadInProgress") {
                continue;
            }
            let Ok(m) = std::fs::metadata(&p) else { continue };
            if m.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age >= idle) && std::fs::remove_file(&p).is_ok() {
                bytes += m.len();
                any = true;
            }
        }
        if any && snapshot_files(&repo_dir.join("snapshots")).is_empty() {
            let _ = std::fs::remove_dir_all(&repo_dir);
        }
        if any {
            freed.push((repo.replacen("--", "/", 1), bytes));
        }
    }
    freed
}

/// Remove the folders left empty under `dir`, and `dir` itself if nothing is left.
fn remove_empty_dirs(dir: &Path) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            remove_empty_dirs(&e.path());
        }
    }
    let _ = std::fs::remove_dir(dir); // fails, as it should, while anything is in it
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn a_models_own_files_go_and_the_repositorys_go_with_the_last_one() {
        let cache = std::env::temp_dir().join(format!("apollo-remove-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let repo = cache.join("models--o--m-GGUF");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        for (name, size) in [("q4a", 4), ("q4b", 3), ("q8", 5), ("mm", 2)] {
            std::fs::write(blobs.join(name), vec![0u8; size]).unwrap();
        }
        let link = |rel: &str, blob: &str| {
            let p = repo.join("snapshots/aaa").join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            symlink(blobs.join(blob), &p).unwrap();
        };
        link("UD-Q4_K_M/m-UD-Q4_K_M-00001-of-00002.gguf", "q4a");
        link("UD-Q4_K_M/m-UD-Q4_K_M-00002-of-00002.gguf", "q4b");
        link("m-Q8_0.gguf", "q8");
        link("mmproj-BF16.gguf", "mm");
        let mut paths = Paths::new().unwrap();
        paths.cache = cache.clone();
        assert_eq!(remove_model(&paths, "o/m-GGUF:Q4_K_M"), 7);
        assert!(repo.join("snapshots/aaa/m-Q8_0.gguf").exists() && repo.join("snapshots/aaa/mmproj-BF16.gguf").exists(), "another quantization and the shared projector stay");
        assert!(!repo.join("snapshots/aaa/UD-Q4_K_M").exists());
        assert_eq!(remove_model(&paths, "o/m-GGUF:Q8_0"), 7, "the last quantization takes the projector with it");
        assert!(!repo.exists());
        std::fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn an_update_downloads_only_what_changed_and_keeps_the_table_put_in_place() {
        let cache = std::env::temp_dir().join(format!("apollo-update-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let repo = cache.join("models--o--m-GGUF");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        for (name, size) in [("aaa1", 4), ("mm1", 2), ("t8.part-2-of-2", 6), ("q8x", 3)] {
            std::fs::write(blobs.join(name), vec![0u8; size]).unwrap();
        }
        let link = |rel: &str, blob: &str| {
            let p = repo.join("snapshots/old").join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            symlink(blobs.join(blob), &p).unwrap();
        };
        link("UD-Q4_K_M/m-UD-Q4_K_M-00001-of-00002.gguf", "aaa1");
        link("UD-Q4_K_M/m-UD-Q4_K_M-00002-of-00002.gguf", "t8.part-2-of-2");
        link("mmproj-BF16.gguf", "mm1");
        link("m-Q8_0.gguf", "q8x");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "old").unwrap();
        let file = |path: &str, size: u64, sha: &str| crate::hf::File { path: path.into(), size, sha256: Some(sha.into()) };
        // Part 1 changed; the projector didn't; the table's own part (bundled upstream) must not be fetched.
        let tree = vec![
            file("UD-Q4_K_M/m-UD-Q4_K_M-00001-of-00002.gguf", 5, "aaa2"),
            file("UD-Q4_K_M/m-UD-Q4_K_M-00002-of-00002.gguf", 9, "iq4"),
            file("mmproj-BF16.gguf", 2, "mm1"),
        ];
        let fetched = std::cell::RefCell::new(vec![]);
        let fetch = |f: &crate::hf::File, dest: &Path| {
            fetched.borrow_mut().push(f.path.clone());
            std::fs::write(dest, vec![1u8; f.size as usize])?;
            Ok(())
        };
        let mut paths = Paths::new().unwrap();
        paths.cache = cache.clone();
        let done = update(&paths, "o/m-GGUF:Q4_K_M", "new", &tree, &fetch).unwrap();
        assert_eq!(*fetched.borrow(), vec!["UD-Q4_K_M/m-UD-Q4_K_M-00001-of-00002.gguf".to_string()]);
        assert_eq!(done.changed, vec!["UD-Q4_K_M/m-UD-Q4_K_M-00001-of-00002.gguf".to_string()]);
        assert!(repo.join("snapshots/new/mmproj-BF16.gguf").exists(), "unchanged files are linked, not fetched");
        assert!(!repo.join("snapshots/new/m-Q8_0.gguf").exists(), "another quantization isn't touched");
        assert!(!repo.join("snapshots/new/UD-Q4_K_M/m-UD-Q4_K_M-00002-of-00002.gguf").exists(), "the table part is tables::place's");
        assert_eq!(std::fs::read_to_string(repo.join("refs/main")).unwrap(), "new");
        assert!(update(&paths, "o/m-GGUF:Q4_K_M", "new", &tree, &fetch).unwrap().changed.is_empty(), "up to date: nothing to do");
        std::fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn prune_drops_replaced_copies_and_keeps_the_rest() {
        let cache = std::env::temp_dir().join(format!("apollo-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let repo = cache.join("models--o--m-GGUF");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        for (name, size) in [("old1", 4), ("new1", 5), ("part2", 3), ("q8only", 2), ("abc.downloadInProgress", 1)] {
            std::fs::write(blobs.join(name), vec![0u8; size]).unwrap();
        }
        let link = |snap: &str, rel: &str, blob: &str| {
            let p = repo.join("snapshots").join(snap).join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            symlink(blobs.join(blob), &p).unwrap();
        };
        // An older snapshot (Q4 part 1 since replaced, Q4 part 2 unchanged, a Q8 pulled only back then)...
        link("aaa", "Q4/m-00001.gguf", "old1");
        link("aaa", "Q4/m-00002.gguf", "part2");
        link("aaa", "m-Q8.gguf", "q8only");
        // ...and the current one, which refs/main names.
        link("bbb", "Q4/m-00001.gguf", "new1");
        link("bbb", "Q4/m-00002.gguf", "part2");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "bbb").unwrap();

        let mut paths = Paths::new().unwrap();
        paths.cache = cache.clone();
        assert_eq!(prune(&paths), vec![("o/m-GGUF".to_string(), 4)]);
        let left: std::collections::BTreeSet<String> = std::fs::read_dir(&blobs).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, ["abc.downloadInProgress", "new1", "part2", "q8only"].map(String::from).into());
        assert!(repo.join("snapshots/aaa/m-Q8.gguf").exists(), "a quantization only the older snapshot has stays");
        assert!(!repo.join("snapshots/aaa/Q4").exists(), "the older snapshot's replaced folder goes");
        assert!(repo.join("snapshots/bbb/Q4/m-00001.gguf").exists());
        assert_eq!(prune(&paths), vec![], "nothing more the second time");
        std::fs::remove_dir_all(&cache).unwrap();
    }

    #[test]
    fn a_download_that_fails_leaves_nothing_and_stopped_downloads_go() {
        let cache = std::env::temp_dir().join(format!("apollo-undo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache);
        let mut paths = Paths::new().unwrap();
        paths.cache = cache.clone();
        let repo = cache.join("models--o--m-GGUF");
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(repo.join("snapshots/aaa")).unwrap();
        std::fs::write(blobs.join("q8"), [0u8; 5]).unwrap();
        symlink(blobs.join("q8"), repo.join("snapshots/aaa/m-Q8_0.gguf")).unwrap();

        // Another quantization of a repository already here: only what the download added goes.
        let b = before(&paths, "o/m-GGUF");
        std::fs::write(blobs.join("q2"), [0u8; 7]).unwrap();
        std::fs::write(blobs.join("pq2.downloadInProgress"), [0u8; 3]).unwrap();
        std::fs::create_dir_all(repo.join("snapshots/bbb")).unwrap();
        symlink(blobs.join("q2"), repo.join("snapshots/bbb/m-Q2_0.gguf")).unwrap();
        assert_eq!(undo(&b), 10);
        let mut left: Vec<PathBuf> = entries_in(&repo).into_iter().map(|p| p.strip_prefix(&repo).unwrap().to_path_buf()).collect();
        left.sort();
        assert_eq!(left, [PathBuf::from("blobs/q8"), PathBuf::from("snapshots/aaa/m-Q8_0.gguf")]);
        assert!(!repo.join("snapshots/bbb").exists());

        // A repository that wasn't here goes whole.
        let b = before(&paths, "o/new-GGUF");
        let fresh = cache.join("models--o--new-GGUF");
        std::fs::create_dir_all(fresh.join("blobs")).unwrap();
        std::fs::write(fresh.join("blobs/x.downloadInProgress"), [0u8; 2]).unwrap();
        undo(&b);
        assert!(!fresh.exists());

        // Unfinished files: kept while recent, gone once idle; a repository with nothing finished goes with them.
        std::fs::create_dir_all(fresh.join("blobs")).unwrap();
        std::fs::write(fresh.join("blobs/x.downloadInProgress"), [0u8; 2]).unwrap();
        std::fs::write(blobs.join("y.downloadInProgress"), [0u8; 4]).unwrap();
        assert_eq!(clear_unfinished(&paths, std::time::Duration::from_secs(600)), vec![]);
        let mut freed = clear_unfinished(&paths, std::time::Duration::ZERO);
        freed.sort();
        assert_eq!(freed, vec![("o/m-GGUF".to_string(), 4), ("o/new-GGUF".to_string(), 2)]);
        assert!(!fresh.exists());
        assert!(repo.join("snapshots/aaa/m-Q8_0.gguf").exists(), "a repository with a model keeps it");
        std::fs::remove_dir_all(&cache).unwrap();
    }
}
