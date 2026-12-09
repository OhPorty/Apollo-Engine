// Where Apollo keeps everything: one folder, ~/.apollo unless APOLLO_HOME says otherwise.

use anyhow::{Context, Result};
use std::path::PathBuf;

#[derive(Clone)]
pub struct Paths {
    pub root: PathBuf,
    /// Installed llama.cpp builds, one folder each, and `current`, a link to the one in use.
    pub engines: PathBuf,
    /// Downloaded models, in llama.cpp's own cache layout (LLAMA_CACHE).
    pub cache: PathBuf,
    /// N-gram tables chosen instead of the ones built into models (see tables.rs), a folder per repository.
    pub tables: PathBuf,
    pub logs: PathBuf,
    /// Settings: written by `apollo` with defaults on first use, then the person's to edit.
    pub config: PathBuf,
    /// The recommended settings found for each pulled model (Apollo's own record).
    pub models: PathBuf,
    /// Generated from the two above for llama-server; not to be edited by hand.
    pub presets: PathBuf,
    /// The context window apps asked each model to run with (see control.rs).
    pub windows: PathBuf,
    pub pid: PathBuf,
    /// The key apps send when Apollo listens beyond this computer (see Config::api_key).
    pub api_key: PathBuf,
    /// Source checkouts for engines built here.
    pub src: PathBuf,
}

impl Paths {
    pub fn new() -> Result<Self> {
        let root = match std::env::var_os("APOLLO_HOME") {
            Some(p) => PathBuf::from(p),
            None => PathBuf::from(std::env::var_os("HOME").context("HOME is not set")?).join(".apollo"),
        };
        let p = Paths {
            engines: root.join("engines"),
            cache: root.join("models"),
            tables: root.join("tables"),
            logs: root.join("logs"),
            config: root.join("config.toml"),
            models: root.join("models.toml"),
            presets: root.join("presets.ini"),
            windows: root.join("windows.toml"),
            pid: root.join("apollo.pid"),
            api_key: root.join("api-key"),
            src: root.join("src"),
            root,
        };
        for d in [&p.root, &p.engines, &p.cache, &p.logs] {
            std::fs::create_dir_all(d).with_context(|| format!("can't create {}", d.display()))?;
        }
        Ok(p)
    }

    pub fn current_engine(&self) -> PathBuf {
        self.engines.join("current")
    }
}
