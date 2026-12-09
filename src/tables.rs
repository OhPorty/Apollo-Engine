// Per-layer n-gram tables (Qwen4's "engram"): one large tensor, per_layer_token_embd, that a model looks a few rows up
// in for each token. llama.cpp reads its rows from disk as they are needed (--lazy-mode), so the table lives on the
// SSD, not in RAM or VRAM; Apollo keeps it that way for every model that has one.
//
// Some repositories also publish the table at other precisions as files of their own, beside the quantizations. The
// one chosen is kept in ~/.apollo/tables, outside llama.cpp's cache (which clears old snapshots by itself), and given
// to llama-server with --ple. The quantization's own copy stays: llama-server, loading a model by its repository,
// downloads any of its files that are missing, so the table built into it is skipped rather than deleted.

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

/// The precision of the table built into a quantization's files (`first` is its first file), if it has one. The
/// later parts of a split file are read first: a repository that offers tables puts the table in a part of its own.
pub fn bundled(repo: &str, first: &str, token: Option<&str>) -> Option<String> {
    let parts = regex::Regex::new(r"^(.*)-00001-of-(\d{5})\.gguf$").ok()?.captures(first).map(|c| {
        let n: u32 = c[2].parse().unwrap_or(1);
        (1..=n).rev().map(|i| format!("{}-{i:05}-of-{}.gguf", &c[1], &c[2])).collect::<Vec<_>>()
    });
    for f in parts.unwrap_or_else(|| vec![first.to_string()]) {
        if let Ok(tensors) = hf::head(repo, &f, token, |r| gguf::tensor_types(r))
            && let Some((_, kind)) = tensors.iter().find(|(n, _)| n == TENSOR)
        {
            return Some(gguf::type_name(*kind));
        }
    }
    None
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

