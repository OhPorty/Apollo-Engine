// The person's settings (~/.apollo/config.toml). Written with defaults and explanations the first time, and never
// rewritten after that: what is in the file is theirs.

use crate::paths::Paths;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Where the server listens. Keep 127.0.0.1 unless other computers should reach it.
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

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig { backend: "auto".into(), keep: 3 }
    }
}

const TEMPLATE: &str = r#"# Apollo's settings. Changes apply on the next `apollo serve` (or `apollo stop` then `apollo serve`).

# Where the server listens. Keep 127.0.0.1 unless other computers should reach it.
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

    pub fn base_url(&self) -> String {
        let host = if self.host == "0.0.0.0" { "127.0.0.1" } else { &self.host };
        format!("http://{host}:{}", self.port)
    }
}
