// Per-layer n-gram tables (Qwen4's "engram"): one large tensor, per_layer_token_embd, that a model looks a few rows up
// in for each token. llama.cpp reads its rows from disk as they are needed (--lazy-mode), so the table lives on the
// SSD, not in RAM or VRAM; Apollo keeps it that way for every model that has one.
//
// Some repositories also publish the table at other precisions as files of their own, beside the quantizations. When
// a quantization keeps its table in a part of its own (Qwen4's: part 2 of 2), the table chosen takes that part's place
// in llama.cpp's cache before the model is downloaded, renumbered as that part: llama.cpp takes a file it finds there
// as the part, so the table the model came with is never downloaded. Otherwise the table chosen is kept in
// ~/.apollo/tables and given to llama-server with --ple, and the one built in stays (unread).

use crate::config::Config;
use crate::gguf;
use crate::hf;
use crate::paths::Paths;
use crate::presets::Records;
use anyhow::Result;
use std::path::PathBuf;

pub const TENSOR: &str = "per_layer_token_embd.weight";

pub struct Table {
    /// The file in the repository.
    pub file: String,
    pub size: u64,
    pub sha256: Option<String>,
    /// Its precision, as llama.cpp names the type (Q8_0, say).
    pub kind: String,
}

/// The tables a repository offers as files of their own, smallest first: the files that hold nothing but the table,
/// read from their headers.
pub fn offered(repo: &str, tree: &[hf::File], token: Option<&str>) -> Vec<Table> {
    let mut out: Vec<Table> = tree
        .iter()
        .filter(|f| {
            let p = f.path.to_lowercase();
            !p.contains("imatrix") && (p.ends_with(".gguf_file") || (p.contains("engram") && p.ends_with(".gguf")))
        })
        .filter_map(|f| {
            let tensors = hf::head(repo, &f.path, token, |r| gguf::tensor_types(r)).ok()?;
            let [(name, kind)] = tensors.as_slice() else { return None };
            (name == TENSOR).then(|| Table { file: f.path.clone(), size: f.size, sha256: f.sha256.clone(), kind: gguf::type_name(*kind) })
        })
        .collect();
    out.sort_by_key(|t| t.size);
    out
}

/// The table built into a quantization's files.
pub struct Bundled {
    /// Its precision.
    pub kind: String,
    /// The part of a split file that holds the table and nothing else, when it has one.
    pub part: Option<Part>,
}

/// A part of a split model: its file in the repository, which part it is (from 1) and of how many.
pub struct Part {
    pub file: String,
    pub no: u16,
    pub count: u16,
}

/// The table built into a quantization's files (`first` is its first file), if it has one. The later parts of a
/// split file are read first: a repository that offers tables puts the table in a part of its own.
pub fn bundled(repo: &str, first: &str, token: Option<&str>) -> Option<Bundled> {
    let parts: Vec<(String, Option<(u16, u16)>)> = match regex::Regex::new(r"^(.*)-00001-of-(\d{5})\.gguf$").ok()?.captures(first) {
        Some(c) => {
            let n: u16 = c[2].parse().unwrap_or(1);
            (1..=n).rev().map(|i| (format!("{}-{i:05}-of-{}.gguf", &c[1], &c[2]), Some((i, n)))).collect()
        }
        None => vec![(first.to_string(), None)],
    };
    for (f, number) in parts {
        if let Ok(tensors) = hf::head(repo, &f, token, |r| gguf::tensor_types(r))
            && let Some((_, kind)) = tensors.iter().find(|(n, _)| n == TENSOR)
        {
            let part = number.filter(|_| tensors.len() == 1).map(|(no, count)| Part { file: f.clone(), no, count });
            return Some(Bundled { kind: gguf::type_name(*kind), part });
        }
    }
    None
}

/// Put a file in a part's place in llama.cpp's cache: downloaded (and checked) into the repository's blobs, renumbered
/// as that part when it is another file (a table chosen in place of the model's own), and linked from the snapshot
/// llama.cpp reads (`rev`) under the part's name. Whatever was linked there before is left for cache::prune.
pub fn place(paths: &Paths, repo: &str, rev: &str, source: &hf::File, part: &Part, token: Option<&str>) -> Result<()> {
    let (file, size, sha256) = (source.path.as_str(), source.size, source.sha256.as_deref());
    let repo_dir = paths.cache.join(format!("models--{}", repo.replace('/', "--")));
    let renumber = file != part.file;
    let id = sha256.map(str::to_string).unwrap_or_else(|| file.replace('/', "--"));
    let blob_name = if renumber { format!("{id}.part-{}-of-{}", part.no, part.count) } else { id };
    let blob = repo_dir.join("blobs").join(&blob_name);
    if !std::fs::metadata(&blob).is_ok_and(|m| m.len() == size) {
        std::fs::create_dir_all(repo_dir.join("blobs"))?;
        let name = file.rsplit('/').next().unwrap_or(file);
        println!("Downloading {name} ({}){}...", crate::util::human_bytes(size), if renumber { format!(", as part {} of {} of the model", part.no, part.count) } else { String::new() });
        crate::util::download(&hf::url(repo, file), &blob, Some(size), sha256, token)?;
        if renumber {
            gguf::set_split(&blob, part.no - 1, part.count)?;
        }
    }
    let link = repo_dir.join("snapshots").join(rev).join(&part.file);
    std::fs::create_dir_all(link.parent().expect("in a snapshot"))?;
    let _ = std::fs::remove_file(&link);
    let up = "../".repeat(2 + part.file.matches('/').count());
    std::os::unix::fs::symlink(format!("{up}blobs/{blob_name}"), &link)?;
    Ok(())
}

/// Whether the part's place in the snapshot holds a table put there in place of the model's own.
pub fn replaced(paths: &Paths, repo: &str, rev: &str, part: &Part) -> bool {
    let link = paths.cache.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots").join(rev).join(&part.file);
    std::fs::read_link(link).is_ok_and(|t| t.to_string_lossy().contains(".part-"))
}

/// Where a repository's chosen tables are kept.
fn dir(paths: &Paths, repo: &str) -> PathBuf {
    paths.tables.join(repo.replace('/', "--"))
}

/// The table on disk, downloaded and checked first if it isn't there yet.
pub fn fetch(paths: &Paths, repo: &str, t: &Table, token: Option<&str>) -> Result<PathBuf> {
    let name = t.file.rsplit('/').next().unwrap_or(&t.file);
    let dest = dir(paths, repo).join(name);
    if std::fs::metadata(&dest).is_ok_and(|m| m.len() == t.size) {
        return Ok(dest);
    }
    std::fs::create_dir_all(dir(paths, repo))?;
    println!("Downloading the {} n-gram table ({})...", t.kind, crate::util::human_bytes(t.size));
    crate::util::download(&hf::url(repo, &t.file), &dest, Some(t.size), t.sha256.as_deref(), token)?;
    Ok(dest)
}

/// The tables some model's settings name, from Apollo's records and the person's config.toml.
fn in_use(paths: &Paths, cfg: &Config) -> Vec<PathBuf> {
    let records = Records::load(paths).unwrap_or_default();
    let all = records.models.values().map(|r| &r.settings).chain(cfg.models.values()).chain(std::iter::once(&cfg.defaults));
    all.filter_map(|s| s.get("ple").and_then(|v| v.as_str()))
        .flat_map(|v| v.split(',').map(|p| PathBuf::from(p.trim())).collect::<Vec<_>>())
        .filter_map(|p| std::fs::canonicalize(p).ok())
        .collect()
}

/// Remove the tables no model uses any more (a model removed, or another table chosen for it); returns the bytes
/// freed. Unfinished downloads stay, to be resumed.
pub fn prune(paths: &Paths, cfg: &Config) -> u64 {
    let used = in_use(paths, cfg);
    let mut freed = 0;
    for repo_dir in std::fs::read_dir(&paths.tables).into_iter().flatten().flatten().map(|e| e.path()) {
        for f in std::fs::read_dir(&repo_dir).into_iter().flatten().flatten().map(|e| e.path()) {
            if f.extension().is_some_and(|e| e == "part") || std::fs::canonicalize(&f).is_ok_and(|c| used.contains(&c)) {
                continue;
            }
            let size = std::fs::metadata(&f).map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(&f).is_ok() {
                freed += size;
            }
        }
        let _ = std::fs::remove_dir(&repo_dir); // only once it's empty
    }
    freed
}

/// The size of the table a model's settings name (0 without one).
pub fn size_for(paths: &Paths, cfg: &Config, id: &str) -> u64 {
    let records = Records::load(paths).unwrap_or_default();
    let settings = crate::presets::effective(cfg, &records, id);
    settings.get("ple").and_then(|v| v.as_str()).map(|v| v.split(',').filter_map(|p| std::fs::metadata(p.trim()).ok()).map(|m| m.len()).sum()).unwrap_or(0)
}

