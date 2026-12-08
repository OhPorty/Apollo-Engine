// The person's settings (~/.apollo/config.toml). Written with defaults and explanations the first time, and never
// rewritten after that: what is in the file is theirs.

use crate::paths::Paths;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Where the server listens. Keep 127.0.0.1 unless other computers should reach it; anywhere else, every request
    /// needs the key in ~/.apollo/api-key.
    pub host: String,
    pub port: u16,
    /// Minutes without a request before a model is unloaded from memory (0 keeps models loaded).
    pub idle_unload_minutes: u64,
    /// How many models may be loaded at once; the one used longest ago is unloaded first.
    pub models_max: u32,
    /// Hugging Face token for gated or private models. HF_TOKEN in the environment works too.
    pub hf_token: Option<String>,
    pub engine: EngineConfig,
    /// llama-server settings for every model, as in its presets: key = value, without leading dashes.
    pub defaults: BTreeMap<String, toml::Value>,
    /// Settings for one model, over the recommended ones: [models."owner/repo:QUANT"].
    pub models: BTreeMap<String, BTreeMap<String, toml::Value>>,
}

#[derive(Deserialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct EngineConfig {
    /// "auto", "cuda", "vulkan" or "cpu".
    pub backend: String,
    /// How many installed builds to keep, the one in use included.
    pub keep: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            host: "127.0.0.1".into(),
            port: 11435,
            idle_unload_minutes: 5,
            models_max: 1,
            hf_token: None,
            engine: EngineConfig::default(),
            defaults: BTreeMap::new(),
            models: BTreeMap::new(),
        }
    }
}

/// A new random key in ~/.apollo/api-key, readable by its owner only: written beside it, then swapped in.
fn write_new_key(paths: &Paths) -> Result<String> {
    let mut bytes = [0u8; 24];
    std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut bytes)?;
    let key: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = paths.api_key.with_extension("new");
    let _ = std::fs::remove_file(&tmp);
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp).with_context(|| format!("can't write {}", tmp.display()))?;
    std::io::Write::write_all(&mut f, format!("{key}\n").as_bytes())?;
    std::fs::rename(&tmp, &paths.api_key)?;
    Ok(key)
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig { backend: "auto".into(), keep: 3 }
    }
}

const TEMPLATE: &str = r#"# Apollo's settings. Changes apply on the next `apollo serve` (or `apollo stop` then `apollo serve`).

# Where the server listens. Keep 127.0.0.1 unless other computers should reach it. Listening anywhere else ("0.0.0.0"
# for your network), every request needs the key Apollo keeps in ~/.apollo/api-key: send it as "Authorization: Bearer <key>".
host = "127.0.0.1"
port = 11435

# Minutes without a request before a model is unloaded from memory (0 keeps models loaded).
idle_unload_minutes = 5

# How many models may be loaded at once; the one used longest ago is unloaded first.
models_max = 1

# Hugging Face token for gated or private models (or set HF_TOKEN in the environment).
# hf_token = "hf_..."

[engine]
# "auto", "cuda", "vulkan" or "cpu"
backend = "auto"
# How many installed llama.cpp builds to keep, the one in use included.
keep = 3

# llama-server settings for every model, as in its presets: key = value, without leading dashes.
[defaults]
# cache-ram = 4096

# Settings for one model, over the recommended ones (see `apollo show <model>`):
# [models."unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL"]
# ctx-size = 65536
# temperature = 0.6
"#;

impl Config {
    pub fn load(paths: &Paths) -> Result<Self> {
        if !paths.config.exists() {
            std::fs::write(&paths.config, TEMPLATE).with_context(|| format!("can't write {}", paths.config.display()))?;
        }
        let text = std::fs::read_to_string(&paths.config)?;
        toml::from_str(&text).with_context(|| format!("{} isn't valid", paths.config.display()))
    }

    pub fn hf_token(&self) -> Option<String> {
        self.hf_token.clone().or_else(|| std::env::var("HF_TOKEN").ok()).filter(|t| !t.trim().is_empty())
    }

    /// Whether other computers can reach the server (it listens on more than this computer's own address).
    pub fn reachable(&self) -> bool {
        !matches!(self.host.as_str(), "127.0.0.1" | "localhost" | "::1")
    }

    /// The key every request needs when other computers can reach the server: made once, kept in ~/.apollo/api-key
    /// (readable by its owner only). None while the server only listens on this computer.
    pub fn api_key(&self, paths: &Paths) -> Result<Option<String>> {
        if !self.reachable() {
            return Ok(None);
        }
        if let Ok(k) = std::fs::read_to_string(&paths.api_key)
            && !k.trim().is_empty()
        {
            return Ok(Some(k.trim().to_string()));
        }
        Ok(Some(write_new_key(paths)?))
    }

    /// Replace the key with a new one (the old one stops working when the server next starts). Returns it.
    pub fn new_api_key(&self, paths: &Paths) -> Result<String> {
        write_new_key(paths)
    }

    pub fn base_url(&self) -> String {
        let host = if self.host == "0.0.0.0" { "127.0.0.1" } else { &self.host };
        format!("http://{host}:{}", self.port)
    }
}

#[cfg(test)]
mod key_tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn a_key_only_when_other_computers_can_reach_it_made_once_and_private() {
        let root = std::env::temp_dir().join(format!("apollo-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let mut paths = Paths::new().unwrap();
        paths.api_key = root.join("api-key");
        let mut cfg = Config::default();
        assert_eq!(cfg.api_key(&paths).unwrap(), None, "this computer only: no key");
        assert!(!paths.api_key.exists());
        cfg.host = "0.0.0.0".into();
        let key = cfg.api_key(&paths).unwrap().unwrap();
        assert_eq!(key.len(), 48);
        assert_eq!(std::fs::metadata(&paths.api_key).unwrap().permissions().mode() & 0o777, 0o600);
        assert_eq!(cfg.api_key(&paths).unwrap().unwrap(), key, "the same key every time");
        let fresh = cfg.new_api_key(&paths).unwrap();
        assert_ne!(fresh, key);
        assert_eq!(cfg.api_key(&paths).unwrap().unwrap(), fresh, "the new key from then on");
        assert_eq!(std::fs::metadata(&paths.api_key).unwrap().permissions().mode() & 0o777, 0o600);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
