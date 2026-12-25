// Settings per model: what the model's makers recommend, found when it is pulled, under what the person set. Written
// out as llama-server's preset file, which the router reads.

use crate::config::Config;
use crate::paths::Paths;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Sampling settings as model cards and generation_config.json name them, and as llama-server does.
const SAMPLING: [(&str, &str); 6] = [("temperature", "temperature"), ("top_p", "top-p"), ("top_k", "top-k"), ("min_p", "min-p"), ("repetition_penalty", "repeat-penalty"), ("presence_penalty", "presence-penalty")];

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
    /// The person's answers when the model was pulled, offered again as the defaults when it is pulled again.
    #[serde(default)]
    pub chosen: Choices,
    /// The thinking levels the model's chat template declares (none in it: empty), read when it was pulled; reported
    /// to apps. Not yet read for a model pulled before Apollo did this.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<crate::thinking::Thinking>,
}

#[derive(Serialize, Deserialize, Clone, Default, Debug, PartialEq)]
pub struct Choices {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mtp: Option<bool>,
    /// The n-gram table's precision (Q8_0, say), or "bundled" for the one built into the model's files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    /// The KV cache's type, for both K and V (f16, q8_0, q4_0...).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv: Option<String>,
    /// How many times a looped model runs its shared block of layers for each token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loops: Option<u32>,
}

/// A looped model's loop count as its file gives it: a block of layers run again and again for each token, more
/// loops for more accuracy at more compute (Nemotron-Labs Dory2.0, Nanbeige).
#[derive(Debug, Clone, PartialEq)]
pub struct Loops {
    /// The key llama.cpp reads the count from (dory2.num_loops), which --override-kv replaces.
    pub key: String,
    /// The count the file loads with unasked.
    pub own: u32,
    /// The most it was trained for: its loop_conditioning.max_loops (or max_loops), else the count it has.
    pub max: u32,
}

impl Loops {
    /// From a model file's metadata; None for a model that doesn't loop (no count, or one loop at most).
    pub fn of(meta: &BTreeMap<String, crate::gguf::Value>) -> Option<Loops> {
        let int = |suffix: &str| meta.iter().find(|(k, _)| k.ends_with(suffix)).and_then(|(k, v)| Some((k.clone(), u32::try_from(v.as_int()?).ok()?)));
        let (key, own) = int(".num_loops")?;
        let max = int(".loop_conditioning.max_loops").or_else(|| int(".max_loops")).map(|(_, m)| m).unwrap_or(own).max(own);
        (max > 1).then_some(Loops { key, own: own.max(1), max })
    }
}

/// The loop count chosen, as llama-server's --override-kv of the key the model reads it from.
pub fn use_loops(rec: &mut Record, loops: &Loops) {
    let Some(n) = rec.chosen.loops else { return };
    rec.settings.insert("override-kv".into(), toml::Value::String(format!("{}=int:{n}", loops.key)));
    rec.sources.push(format!("override-kv: {n} loop{} of the {} it was trained for at most, chosen when pulled (the file's own is {})", if n == 1 { "" } else { "s" }, loops.max, loops.own));
}

/// The KV cache types offered when a model is pulled, with what each costs and gives.
pub const KV_CHOICES: [(&str, &str); 3] =
    [("f16", "full precision, llama.cpp's default"), ("q8_0", "half the memory of f16, nearly the same output"), ("q4_0", "a quarter of the memory of f16, noticeably less accurate")];

/// Every KV cache type llama-server takes (--cache-type-k), for --kv.
pub const KV_TYPES: [&str; 10] = ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"];

/// The person's answers as llama-server settings, with where each came from. `table_path`: a table given with --ple;
/// `in_place`: the table chosen took the place of the model's own part in the cache.
pub fn use_choices(rec: &mut Record, table_path: Option<&std::path::Path>, has_table: bool, in_place: bool) {
    if let Some(kv) = &rec.chosen.kv {
        rec.settings.insert("cache-type-k".into(), toml::Value::String(kv.clone()));
        rec.settings.insert("cache-type-v".into(), toml::Value::String(kv.clone()));
        rec.sources.push(format!("cache-type-k, cache-type-v: {kv}, chosen when pulled"));
    }
    if let Some(p) = table_path {
        rec.settings.insert("ple".into(), toml::Value::String(p.display().to_string()));
        rec.sources.push(format!("ple: the {} n-gram table, chosen when pulled (in place of the one built in)", rec.chosen.table.as_deref().unwrap_or("chosen")));
    }
    if in_place {
        let table = rec.chosen.table.as_deref().unwrap_or("chosen");
        rec.sources.push(format!("the {table} n-gram table, chosen when pulled, is the model's own part in place of the one it came with (never downloaded)"));
        // Loading a model by its repository downloads what is missing or updated there: the table it came with would
        // come back. Its files are fetched by `apollo pull` alone.
        rec.settings.insert("offline".into(), toml::Value::Boolean(true));
        rec.sources.push("offline: loading never downloads, so the table it came with doesn't come back; apollo pull fetches its files".into());
    }
    if has_table || table_path.is_some() {
        // Rows are read from the SSD as the model needs them, however small the table (auto does so only above 4 GiB).
        rec.settings.insert("lazy-mode".into(), toml::Value::String("on".into()));
        rec.sources.push("lazy-mode: the model has an n-gram table, read from the SSD as needed rather than kept in memory".into());
    }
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

/// The recommended settings for a Hugging Face repository: the sampling its makers recommend in the model card (the
/// base model's first), over the sampling in its generation_config.json. Nothing found means llama.cpp's defaults
/// and those in the GGUF file itself.
pub fn recommend(repo: &str, token: Option<&str>) -> Record {
    let mut rec = Record::default();
    let info = hf_info(repo, token).unwrap_or(serde_json::Value::Null);
    let base: Vec<String> = match &info["cardData"]["base_model"] {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(a) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };

    // The model's own generation settings first, so a documented family's values go over them.
    for b in base.iter().map(String::as_str).chain(std::iter::once(repo)) {
        if let Some(gen_cfg) = generation_config(b, token) {
            let mut found = vec![];
            for (theirs, ours) in SAMPLING {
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
    // The model card's recommended sampling: the makers' (the base model's) card first.
    for b in base.iter().map(String::as_str).chain(std::iter::once(repo)) {
        if let Some((settings, line)) = card(b, token).and_then(|text| card_sampling(&text)) {
            rec.settings.extend(settings);
            rec.sources.push(format!("sampling from https://huggingface.co/{b} (model card: \"{line}\")"));
            break;
        }
    }
    rec
}

fn card(repo: &str, token: Option<&str>) -> Option<String> {
    let mut req = crate::util::http().ok()?.get(format!("https://huggingface.co/{repo}/raw/main/README.md"));
    if let Some(t) = token {
        req = req.bearer_auth(t);
    }
    let r = req.send().ok()?;
    if !r.status().is_success() {
        return None;
    }
    r.text().ok()
}

/// The sampling a model card recommends, with the line it came from: the lines that set at least three sampling
/// values (`temperature=1.0, top_p=0.95, ...`; code examples set one per line), preferring thinking mode (what
/// Athena uses) and general tasks, otherwise the first.
pub fn card_sampling(text: &str) -> Option<(BTreeMap<String, toml::Value>, String)> {
    let value = regex::Regex::new(r"(?i)\b(temperature|top_p|top_k|min_p|repetition_penalty|presence_penalty)\s*[=:]\s*`?\s*(-?[0-9]+(?:\.[0-9]+)?)").ok()?;
    let mut best: Option<(i32, BTreeMap<String, toml::Value>, String)> = None;
    for line in text.lines() {
        let mut settings = BTreeMap::new();
        for c in value.captures_iter(line) {
            let theirs = c[1].to_lowercase();
            let Some((_, ours)) = SAMPLING.iter().find(|(t, _)| *t == theirs) else { continue };
            let v = if theirs == "top_k" { c[2].parse::<i64>().ok().map(toml::Value::Integer) } else { c[2].parse::<f64>().ok().map(toml::Value::Float) };
            if let Some(v) = v {
                settings.entry(ours.to_string()).or_insert(v);
            }
        }
        if settings.len() < 3 {
            continue;
        }
        let l = line.to_lowercase();
        let thinking = l.contains("thinking") && !l.contains("non-thinking") && !l.contains("instruct");
        let score = if thinking { 2 } else { 0 } + if l.contains("general") { 1 } else { 0 };
        if best.as_ref().is_none_or(|(s, _, _)| score > *s) {
            let label = line.split(':').next().unwrap_or(line).trim_start_matches(['>', '-', '*', ' ']).trim().chars().take(80).collect();
            best = Some((score, settings, label));
        }
    }
    best.map(|(_, s, l)| (s, l))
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
    // The window an app asked a model to run with (control.rs) goes over every other setting of it.
    let windows = crate::control::windows(paths);
    // Only downloaded models: settings for one that's gone would have llama-server list it as a model.
    let ids: std::collections::BTreeSet<&String> = records.models.keys().chain(cfg.models.keys()).chain(windows.keys()).filter(|id| crate::cache::downloaded(paths, id)).collect();
    for id in ids {
        let mut s = effective(cfg, records, id);
        if let Some(ctx) = windows.get(id) {
            s.insert("ctx-size".into(), toml::Value::Integer(*ctx as i64));
        }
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

/// Forget models that are no longer downloaded (see `forget`); returns their names.
pub fn prune(paths: &Paths) -> Result<Vec<String>> {
    let mut ids: std::collections::BTreeSet<String> = Records::load(paths)?.models.into_keys().collect();
    ids.extend(crate::control::windows(paths).into_keys());
    ids.extend(config_models(paths));
    let gone: Vec<String> = ids.into_iter().filter(|id| !crate::cache::downloaded(paths, id)).collect();
    forget(paths, &gone)?;
    Ok(gone)
}

/// Remove everything Apollo keeps for these models: its records of them, the windows apps asked for, and their
/// sections in config.toml (the rest of that file, comments included, stays exactly as it was written).
pub fn forget(paths: &Paths, ids: &[String]) -> Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    let mut records = Records::load(paths)?;
    if ids.iter().any(|id| records.models.remove(id).is_some()) {
        records.save(paths)?;
    }
    let mut windows = crate::control::windows(paths);
    if ids.iter().any(|id| windows.remove(id).is_some()) {
        crate::control::save_windows(paths, &windows)?;
    }
    if let Ok(text) = std::fs::read_to_string(&paths.config) {
        let pruned = ids.iter().fold(text.clone(), |t, id| without_section(&t, id));
        if pruned != text {
            std::fs::write(&paths.config, pruned)?;
        }
    }
    Ok(())
}

/// The models config.toml has a [models."..."] section for.
fn config_models(paths: &Paths) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(&paths.config) else { return vec![] };
    let Ok(table) = toml::from_str::<toml::Table>(&text) else { return vec![] };
    table.get("models").and_then(|m| m.as_table()).map(|m| m.keys().cloned().collect()).unwrap_or_default()
}

/// `text` (a TOML file) without the [models."id"] section (and its subtables), everything else as it was.
fn without_section(text: &str, id: &str) -> String {
    let own = |line: &str| -> bool {
        let t = line.trim();
        let Some(inner) = t.strip_prefix('[').and_then(|r| r.strip_suffix(']')) else { return false };
        let inner = inner.trim();
        inner == format!("models.\"{id}\"") || inner.starts_with(&format!("models.\"{id}\"."))
    };
    let mut out: Vec<&str> = Vec::new();
    let mut skipping = false;
    for line in text.lines() {
        if line.trim_start().starts_with('[') {
            skipping = own(line);
        }
        if !skipping {
            out.push(line);
        }
    }
    let mut joined = out.join("\n");
    while joined.contains("\n\n\n") {
        joined = joined.replace("\n\n\n", "\n\n");
    }
    if text.ends_with('\n') && !joined.ends_with('\n') {
        joined.push('\n');
    }
    joined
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
    fn a_gone_models_section_leaves_config_toml_otherwise_as_written() {
        let text = "# Apollo settings\nport = 11435\n\n# my notes on the big one\n[models.\"a/b:Q4_K_M\"]\nctx-size = 65536\n\n[models.\"a/b:Q4_K_M\".chat-template-kwargs]\nx = 1\n\n[models.\"c/d:Q8_0\"]\ntemperature = 0.5 # mine\n";
        let out = without_section(text, "a/b:Q4_K_M");
        assert_eq!(out, "# Apollo settings\nport = 11435\n\n# my notes on the big one\n[models.\"c/d:Q8_0\"]\ntemperature = 0.5 # mine\n");
        assert_eq!(without_section(text, "x/y:Q4_0"), text);
    }

    #[test]
    fn the_answers_at_pull_become_settings_and_are_kept_for_the_next_pull() {
        let mut rec = Record { chosen: Choices { kv: Some("q8_0".into()), table: Some("Q8_0".into()), ..Default::default() }, ..Default::default() };
        use_choices(&mut rec, Some(std::path::Path::new("/t/engram-Q8_0.gguf_file")), true, false);
        assert_eq!(rec.settings["cache-type-k"], toml::Value::String("q8_0".into()));
        assert_eq!(rec.settings["cache-type-v"], toml::Value::String("q8_0".into()));
        assert_eq!(rec.settings["ple"], toml::Value::String("/t/engram-Q8_0.gguf_file".into()));
        assert_eq!(rec.settings["lazy-mode"], toml::Value::String("on".into()));
        let records = Records { models: [("a/b:Q4_K_M".to_string(), rec)].into() };
        let back: Records = toml::from_str(&toml::to_string_pretty(&records).unwrap()).unwrap();
        assert_eq!(back.models["a/b:Q4_K_M"].chosen.kv.as_deref(), Some("q8_0"));
        // A record from before there were answers reads as none given.
        let old: Records = toml::from_str("[models.\"a/b:Q4\"]\nsources = []\n[models.\"a/b:Q4\".settings]\n").unwrap();
        assert_eq!(old.models["a/b:Q4"].chosen, Choices::default());
        // A table built in, with nothing chosen, is still read from the SSD; no table, no setting.
        let mut built_in = Record::default();
        use_choices(&mut built_in, None, true, false);
        assert_eq!(built_in.settings.get("lazy-mode"), Some(&toml::Value::String("on".into())));
        let mut none = Record::default();
        use_choices(&mut none, None, false, false);
        assert!(none.settings.is_empty());
        // A table in place of the model's own part: no --ple, read from the SSD, and loads stay off the network.
        let mut in_place = Record { chosen: Choices { table: Some("Q8_0".into()), ..Default::default() }, ..Default::default() };
        use_choices(&mut in_place, None, true, true);
        assert!(!in_place.settings.contains_key("ple"));
        assert_eq!(in_place.settings["offline"], toml::Value::Boolean(true));
        assert_eq!(in_place.settings["lazy-mode"], toml::Value::String("on".into()));
    }

    #[test]
    fn a_looped_models_loop_count_is_read_from_its_file_and_chosen_up_to_its_most() {
        use crate::gguf::Value;
        let meta = |kv: &[(&str, i64)]| -> BTreeMap<String, Value> { kv.iter().map(|(k, v)| (k.to_string(), Value::Int(*v))).collect() };
        // Nemotron-Labs Dory2.0's header.
        let dory = Loops::of(&meta(&[("dory2.block_count", 52), ("dory2.num_loops", 4), ("dory2.loop_conditioning.max_loops", 4)])).unwrap();
        assert_eq!(dory, Loops { key: "dory2.num_loops".into(), own: 4, max: 4 });
        // A file that loads with fewer loops than it was trained for offers up to the most.
        assert_eq!(Loops::of(&meta(&[("x.num_loops", 2), ("x.max_loops", 6)])).map(|l| (l.own, l.max)), Some((2, 6)));
        // Without a stated most, the count it has is the most.
        assert_eq!(Loops::of(&meta(&[("nanbeige.num_loops", 3)])).map(|l| l.max), Some(3));
        // One loop, or no count at all, is a model that doesn't loop.
        assert_eq!(Loops::of(&meta(&[("nanbeige.num_loops", 1)])), None);
        assert_eq!(Loops::of(&meta(&[("qwen35moe.block_count", 40)])), None);

        let mut rec = Record { chosen: Choices { loops: Some(2), ..Default::default() }, ..Default::default() };
        use_loops(&mut rec, &dory);
        assert_eq!(rec.settings["override-kv"], toml::Value::String("dory2.num_loops=int:2".into()));
        let back: Records = toml::from_str(&toml::to_string_pretty(&Records { models: [("a/b:Q4".to_string(), rec)].into() }).unwrap()).unwrap();
        assert_eq!(back.models["a/b:Q4"].chosen.loops, Some(2));
        let mut none = Record::default();
        use_loops(&mut none, &dory);
        assert!(none.settings.is_empty());
    }

    #[test]
    fn values_are_written_for_llama_server() {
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

    #[test]
    fn a_model_cards_recommended_sampling_is_read_preferring_thinking_mode_for_general_tasks() {
        // Qwen3.6's card: several modes on lines of their own.
        let qwen36 = "## Best Practices\n> - Thinking mode for general tasks: `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`\n> - Thinking mode for precise coding tasks (e.g. WebDev): `temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`\n> - Instruct (or non-thinking) mode: `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`\n    temperature=0.7,\n";
        let (s, line) = card_sampling(qwen36).unwrap();
        assert_eq!(s["presence-penalty"], toml::Value::Float(1.5));
        assert_eq!(s["temperature"], toml::Value::Float(1.0));
        assert_eq!(s["top-k"], toml::Value::Integer(20));
        assert_eq!(s["repeat-penalty"], toml::Value::Float(1.0));
        assert_eq!(line, "Thinking mode for general tasks");
        // Qwen4's: each value quoted on its own, non-thinking listed second.
        let qwen4 = "> - Non-thinking Mode: `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`\n> - Thinking Mode: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`\n";
        let (s, line) = card_sampling(qwen4).unwrap();
        assert_eq!(s["presence-penalty"], toml::Value::Float(0.0));
        assert_eq!(s["min-p"], toml::Value::Float(0.0));
        assert_eq!(line, "Thinking Mode");
        // A card with only a code example (one value per line) recommends nothing.
        assert!(card_sampling("client.chat(\n    temperature=0.7,\n    top_p=0.8,\n)").is_none());
    }

    /// Reaches Hugging Face: run with `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn recommends_the_documented_qwen_settings_over_generation_config() {
        let r = recommend("unsloth/Qwen3.6-35B-A3B-GGUF", None);
        assert_eq!(r.settings.get("presence-penalty"), Some(&toml::Value::Float(1.5)));
        assert_eq!(r.settings.get("top-k"), Some(&toml::Value::Integer(20)));
        assert!(r.sources.iter().any(|s| s.contains("Qwen/Qwen3.6-35B-A3B")), "{:?}", r.sources);
        let r = recommend("unsloth/Qwen4-35B-A3B-GGUF", None);
        assert_eq!(r.settings.get("presence-penalty"), Some(&toml::Value::Float(0.0)));
        assert_eq!(r.settings.get("min-p"), Some(&toml::Value::Float(0.0)));
        println!("{:#?} {:#?}", r.settings, r.sources);
    }
}
