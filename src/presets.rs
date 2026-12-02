// Settings per model: what the model's makers recommend, found when it is pulled, under what the person set. Written
// out as llama-server's preset file, which the router reads.

use crate::config::Config;
use crate::paths::Paths;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const CATALOG: &str = include_str!("catalog.toml");

#[derive(Deserialize)]
struct Catalog {
    family: Vec<Family>,
}

#[derive(Deserialize)]
struct Family {
    name: String,
    #[serde(rename = "match")]
    pattern: String,
    source: String,
    settings: BTreeMap<String, toml::Value>,
}

/// Apollo's record of each pulled model: the settings found for it and where they came from.
#[derive(Serialize, Deserialize, Default)]
pub struct Records {
    #[serde(default)]
    pub models: BTreeMap<String, Record>,
}

#[derive(Serialize, Deserialize, Clone, Default)]
pub struct Record {
    /// Where each group of settings came from, for `apollo show`.
    pub sources: Vec<String>,
    pub settings: BTreeMap<String, toml::Value>,
}

impl Records {
    pub fn load(paths: &Paths) -> Result<Self> {
        match std::fs::read_to_string(&paths.models) {
            Ok(t) => toml::from_str(&t).with_context(|| format!("{} isn't valid", paths.models.display())),
            Err(_) => Ok(Records::default()),
        }
    }

    pub fn save(&self, paths: &Paths) -> Result<()> {
        let text = format!("# Written by apollo: recommended settings found for each model. Put your own in config.toml.\n\n{}", toml::to_string_pretty(self)?);
        std::fs::write(&paths.models, text)?;
        Ok(())
    }
}

/// The recommended settings for a Hugging Face repository: its family's documented ones, then the sampling in its base
/// model's generation_config.json. Nothing found means llama.cpp's defaults and those in the GGUF file itself.
pub fn recommend(repo: &str, token: Option<&str>) -> Record {
    let mut rec = Record::default();
    let info = hf_info(repo, token).unwrap_or(serde_json::Value::Null);
    let base: Vec<String> = match &info["cardData"]["base_model"] {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    let names: Vec<&str> = std::iter::once(repo).chain(base.iter().map(String::as_str)).collect();

    // The model's own generation settings first, so a documented family's values go over them.
    for b in base.iter().map(String::as_str).chain(std::iter::once(repo)) {
        if let Some(gen_cfg) = generation_config(b, token) {
            let mut found = vec![];
            for (theirs, ours) in [("temperature", "temperature"), ("top_p", "top-p"), ("top_k", "top-k"), ("min_p", "min-p"), ("repetition_penalty", "repeat-penalty"), ("presence_penalty", "presence-penalty")] {
                if let Some(v) = gen_cfg.get(theirs).and_then(json_to_toml) {
                    rec.settings.insert(ours.into(), v);
                    found.push(ours);
                }
            }
            if !found.is_empty() {
                rec.sources.push(format!("{} from https://huggingface.co/{b}/blob/main/generation_config.json", found.join(", ")));
                break;
            }
        }
    }
    if let Ok(cat) = toml::from_str::<Catalog>(CATALOG) {
        for f in cat.family {
            let Ok(re) = regex::RegexBuilder::new(&f.pattern).case_insensitive(true).build() else { continue };
            if names.iter().any(|n| re.is_match(n)) {
                rec.settings.extend(f.settings);
                rec.sources.push(format!("{} settings from {}", f.name, f.source));
                break;
            }
        }
    }
    rec
}

/// The multi-token prediction layers built into a model file (0 when it has none or can't be read).
pub fn mtp_layers(path: &std::path::Path) -> i64 {
    let Ok(meta) = crate::gguf::metadata(path) else { return 0 };
    meta.iter().find(|(k, _)| k.ends_with(".nextn_predict_layers")).and_then(|(_, v)| v.as_int()).unwrap_or(0)
}

/// An MTP head, as a sidecar file or built into the model, drafts tokens for faster writing; llama-server only uses it
/// when told to.
pub fn use_mtp(rec: &mut Record, sidecar: bool, built_in: i64) {
    if rec.settings.contains_key("spec-type") || (!sidecar && built_in == 0) {
        return;
    }
    rec.settings.insert("spec-type".into(), toml::Value::String("draft-mtp".into()));
    rec.sources.push(if sidecar {
        "spec-type: the repository has an MTP head, downloaded with the model".to_string()
    } else {
        format!("spec-type: the model file has an MTP head built in ({built_in} layer{})", if built_in == 1 { "" } else { "s" })
    });
}

fn hf_info(repo: &str, token: Option<&str>) -> Result<serde_json::Value> {
    let mut req = crate::util::http()?.get(format!("https://huggingface.co/api/models/{repo}"));
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    Ok(req.send()?.error_for_status()?.json()?)
}

fn generation_config(repo: &str, token: Option<&str>) -> Option<serde_json::Map<String, serde_json::Value>> {
    let mut req = crate::util::http().ok()?.get(format!("https://huggingface.co/{repo}/resolve/main/generation_config.json"));
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let r = req.send().ok()?;
    if !r.status().is_success() {
        return None;
    }
    r.json::<serde_json::Value>().ok()?.as_object().cloned()
}

fn json_to_toml(v: &serde_json::Value) -> Option<toml::Value> {
    match v {
        serde_json::Value::Number(n) if n.is_i64() => n.as_i64().map(toml::Value::Integer),
        serde_json::Value::Number(n) => n.as_f64().map(toml::Value::Float),
        serde_json::Value::Bool(b) => Some(toml::Value::Boolean(*b)),
        _ => None,
    }
}

/// One model's settings as they will be used: recommended, then the person's own.
pub fn effective(cfg: &Config, records: &Records, id: &str) -> BTreeMap<String, toml::Value> {
    let mut s = records.models.get(id).map(|r| r.settings.clone()).unwrap_or_default();
    if let Some(own) = cfg.models.get(id) {
        s.extend(own.clone());
    }
    s
}

/// Apollo's own settings for every model, chosen for one person's machine and measured against Ollama on the same
/// models (see README): the person's [defaults] in config.toml go over them.
pub const BUILT_IN: &[(&str, &str, &str)] = &[
    // One conversation at a time: it gets the whole window, and the prompt cache stays its own.
    ("parallel", "1", "one conversation slot"),
    // The vision encoder runs on the CPU. On the GPU it takes ~1 GB that llama-server's fitting otherwise gives to the
    // model itself; measured: writing 21 -> 32 tokens/s, an image turn no slower overall.
    ("no-mmproj-offload", "true", "vision encoder on the CPU"),
    // Drafted tokens are sampled on the GPU (as Ollama does).
    ("spec-draft-backend-sampling", "true", "draft sampling on the GPU"),
    // For models that draft (an MTP head, say): 2 tokens per step. Measured with 2, 3 and 4: 2 wrote fastest overall
    // (32 tokens/s); 4 lost a fifth on code, where more drafts are rejected.
    ("spec-draft-n-max", "2", "two drafted tokens per step"),
];

/// The preset file for llama-server, from Apollo's defaults, the person's, and each model's settings.
pub fn write(paths: &Paths, cfg: &Config, records: &Records) -> Result<()> {
    let mut ini = String::from("; Written by apollo from config.toml and models.toml; changes here are overwritten.\nversion = 1\n\n[*]\n");
    for (k, v, _) in BUILT_IN {
        // A setting of the person's replaces Apollo's, also when they write it the other way round (mmproj-offload).
        let other = k.strip_prefix("no-").map(str::to_string).unwrap_or_else(|| format!("no-{k}"));
        if !cfg.defaults.contains_key(*k) && !cfg.defaults.contains_key(&other) {
            writeln!(ini, "{k} = {v}")?;
        }
    }
    for (k, v) in &cfg.defaults {
        writeln!(ini, "{k} = {}", ini_value(v))?;
    }
    let ids: std::collections::BTreeSet<&String> = records.models.keys().chain(cfg.models.keys()).collect();
    for id in ids {
        let s = effective(cfg, records, id);
        if s.is_empty() {
            continue;
        }
        writeln!(ini, "\n[{id}]")?;
        for (k, v) in &s {
            writeln!(ini, "{k} = {}", ini_value(v))?;
        }
    }
    let tmp = paths.presets.with_extension("ini.new");
    std::fs::write(&tmp, ini)?;
    std::fs::rename(tmp, &paths.presets)?;
    Ok(())
}

fn ini_value(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => s.clone(),
        toml::Value::Integer(i) => i.to_string(),
        toml::Value::Float(f) => f.to_string(),
        toml::Value::Boolean(b) => b.to_string(),
        // Tables and arrays (chat-template-kwargs, say) are given to llama-server as JSON.
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_parses_and_values_are_written_for_llama_server() {
        let cat: Catalog = toml::from_str(CATALOG).expect("catalog.toml is valid");
        assert!(cat.family.iter().all(|f| regex::Regex::new(&f.pattern).is_ok() && !f.source.is_empty()));
        assert_eq!(ini_value(&toml::Value::Float(0.6)), "0.6");
        assert_eq!(ini_value(&toml::Value::Boolean(false)), "false");
        let kwargs: toml::Value = toml::from_str::<toml::Table>("k = { enable_thinking = true }").unwrap()["k"].clone();
        assert_eq!(ini_value(&kwargs), r#"{"enable_thinking":true}"#);
    }

    #[test]
    fn an_mtp_head_is_used_only_when_there_is_one_and_never_over_a_setting() {
        let mut none = Record::default();
        use_mtp(&mut none, false, 0);
        assert!(none.settings.is_empty());
        let mut built_in = Record::default();
        use_mtp(&mut built_in, false, 1);
        assert_eq!(built_in.settings["spec-type"], toml::Value::String("draft-mtp".into()));
        assert!(built_in.sources[0].contains("built in (1 layer)"));
        let mut sidecar = Record::default();
        use_mtp(&mut sidecar, true, 0);
        assert!(sidecar.sources[0].contains("downloaded with the model"));
        let mut set = Record::default();
        set.settings.insert("spec-type".into(), toml::Value::String("ngram-simple".into()));
        use_mtp(&mut set, true, 1);
        assert_eq!(set.settings["spec-type"], toml::Value::String("ngram-simple".into()));
    }

    /// Reaches Hugging Face: run with `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn recommends_the_documented_qwen_settings_over_generation_config() {
        let r = recommend("unsloth/Qwen3.6-35B-A3B-GGUF", None);
        assert_eq!(r.settings.get("presence-penalty"), Some(&toml::Value::Float(1.5)));
        assert_eq!(r.settings.get("top-k"), Some(&toml::Value::Integer(20)));
        assert!(r.sources.iter().any(|s| s.contains("Qwen/Qwen3.6-35B-A3B")), "{:?}", r.sources);
        println!("{:#?} {:#?}", r.settings, r.sources);
    }
}
