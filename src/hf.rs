// Reading a Hugging Face repository without downloading it: its files, and the header at the start of one.

use anyhow::{Result, bail};

pub struct File {
    pub path: String,
    pub size: u64,
    /// The SHA-256 of a file stored with Git LFS (every model file), to check a download against.
    pub sha256: Option<String>,
}

/// Every file in a repository, subfolders included.
pub fn tree(repo: &str, token: Option<&str>) -> Result<Vec<File>> {
    let mut req = crate::util::http()?.get(format!("https://huggingface.co/api/models/{repo}/tree/main?recursive=true"));
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let r = req.send()?;
    match r.status().as_u16() {
        401 | 403 => bail!("{repo} needs access: accept its terms on Hugging Face and set hf_token in config.toml"),
        404 => bail!("there is no Hugging Face repository {repo}"),
        _ => {}
    }
    let tree: Vec<serde_json::Value> = r.error_for_status()?.json()?;
    Ok(tree
        .iter()
        .filter(|f| f["type"] == "file")
        .filter_map(|f| {
            Some(File { path: f["path"].as_str()?.to_string(), size: f["size"].as_u64().unwrap_or(0), sha256: f["lfs"]["oid"].as_str().map(str::to_string) })
        })
        .collect())
}

pub fn url(repo: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/main/{file}")
}

/// Something read from the start of a file in a repository (a GGUF header), fetching its first 8 MB, or 64 MB when
/// the header is longer than that (a large vocabulary).
pub fn head<T>(repo: &str, file: &str, token: Option<&str>, parse: impl Fn(&mut &[u8]) -> Result<T>) -> Result<T> {
    let mut last = None;
    for mb in [8u64, 64] {
        let mut req = crate::util::http()?.get(url(repo, file)).header("Range", format!("bytes=0-{}", mb * 1024 * 1024 - 1));
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let bytes = req.send()?.error_for_status()?.bytes()?;
        match parse(&mut &bytes[..]) {
            Ok(v) => return Ok(v),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| anyhow::anyhow!("no header")))
}

/// The commit the repository's main branch is at: the snapshot folder llama.cpp's cache keeps its files in.
pub fn revision(repo: &str, token: Option<&str>) -> Result<String> {
    let mut req = crate::util::http()?.get(format!("https://huggingface.co/api/models/{repo}/revision/main"));
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let info: serde_json::Value = req.send()?.error_for_status()?.json()?;
    info["sha"].as_str().map(str::to_string).ok_or_else(|| anyhow::anyhow!("Hugging Face didn't say which commit {repo} is at"))
}
