// Apollo: bare llama.cpp with the conveniences of Ollama.

mod ask;
mod cache;
mod config;
mod control;
mod daemon;
mod engine;
mod gguf;
mod hf;
mod paths;
mod presets;
mod server;
mod tables;
mod thinking;
mod util;

use cache::{model_file, model_size};
use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use config::Config;
use paths::Paths;
use presets::Records;
use server::Server;

#[derive(Parser)]
#[command(name = "apollo", version, about = "Bare llama.cpp with the conveniences of Ollama", disable_help_subcommand = true)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the server in the background (models load when a request names them and unload when idle)
    Serve {
        /// Stay in the foreground (for systemd and the like)
        #[arg(long)]
        foreground: bool,
    },
    /// Stop the server and unload every model
    Stop,
    /// Whether the server runs, with which llama.cpp build, and which models are loaded
    Status,
    /// The key apps send (Authorization: Bearer <key>) when other computers can reach the server
    Key {
        /// Replace it with a new one (restart the server, then give apps the new key)
        #[arg(long)]
        new: bool,
    },
    /// Download a model from Hugging Face, asking what to download with it and how to run it, and look up its
    /// recommended settings. Pulled again, it asks again, with the last answers as the defaults.
    Pull {
        /// owner/repo, or owner/repo:QUANT (e.g. unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL)
        model: String,
        /// Don't download the vision projector
        #[arg(long, alias = "novision")]
        no_vision: bool,
        /// Don't download or use a multi-token prediction (MTP) head for faster writing
        #[arg(long, alias = "nomtp")]
        no_mtp: bool,
        /// The n-gram table to use, for a model that has one: its precision (Q8_0, say) or "bundled"
        #[arg(long)]
        table: Option<String>,
        /// The KV cache's type, for K and V: f16 (llama.cpp's default), q8_0, q4_0, ...
        #[arg(long)]
        kv: Option<String>,
        /// For a looped model: how many times it runs its shared layers per token, at most the most it was trained for
        #[arg(long)]
        loops: Option<u32>,
        /// Ask nothing: take the defaults (the last answers, when it was pulled before)
        #[arg(short, long)]
        yes: bool,
    },
    /// List downloaded models
    List,
    /// List loaded models
    Ps,
    /// Loaded models, system RAM and GPU memory, redrawn every second until Ctrl+C (like `watch -n 1 apollo ps`)
    Top {
        /// Seconds between redraws
        #[arg(short = 'n', long, default_value_t = 1.0)]
        interval: f64,
    },
    /// A model's files and settings, and where the settings come from
    Show { model: String },
    /// Load a model now, instead of on its first request
    Load { model: String },
    /// Unload a model from memory
    Unload { model: String },
    /// Delete a downloaded model
    Rm { model: String },
    /// Install, update, build or switch the llama.cpp build in use
    Engine {
        #[command(subcommand)]
        cmd: EngineCmd,
    },
}

#[derive(Subcommand)]
enum EngineCmd {
    /// Install the newest official llama.cpp build for this computer (or the release given) and use it
    Update {
        /// A release, e.g. b12911
        #[arg(long)]
        tag: Option<String>,
    },
    /// Build llama.cpp from source here, for exactly this GPU, and use it
    Build {
        #[arg(long)]
        tag: Option<String>,
    },
    /// Installed builds
    List,
    /// Switch to an installed build
    Use { tag: String },
    /// Remove an installed build
    Rm { tag: String },
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let paths = Paths::new()?;
    let cfg = Config::load(&paths)?;
    match cli.cmd {
        Cmd::Serve { foreground: true } => daemon::run(&paths, &cfg),
        Cmd::Serve { foreground: false } => daemon::start(&paths, &cfg),
        Cmd::Stop => daemon::stop(&paths),
        Cmd::Status => status(&paths, &cfg),
        Cmd::Key { new } => key(&paths, &cfg, new),
        Cmd::Pull { model, no_vision, no_mtp, table, kv, loops, yes } => {
            let given = Given { vision: no_vision.then_some(false), mtp: no_mtp.then_some(false), table, kv, loops };
            pull(&paths, &cfg, &model, given, ask::interactive(yes))
        }
        Cmd::List => list(&paths, &cfg, false),
        Cmd::Ps => list(&paths, &cfg, true),
        Cmd::Top { interval } => top(&paths, &cfg, interval),
        Cmd::Show { model } => show(&paths, &cfg, &model),
        Cmd::Load { model } => {
            let s = connect(&paths, &cfg)?;
            let id = resolve(&s, &model)?;
            println!("Loading {id}...");
            s.load(&id)?;
            s.wait_loaded(&id)?;
            println!("{id} is loaded.");
            Ok(())
        }
        Cmd::Unload { model } => {
            let s = connect(&paths, &cfg)?;
            let id = resolve(&s, &model)?;
            s.unload(&id)?;
            s.wait_unloaded(&id)?;
            println!("{id} is unloaded.");
            Ok(())
        }
        Cmd::Rm { model } => remove(&paths, &cfg, &model),
        Cmd::Engine { cmd } => match cmd {
            EngineCmd::Update { tag } => {
                let t = engine::update(&paths, &cfg, tag.as_deref())?;
                println!("llama.cpp {t} is in use.{}", restart_note(&paths));
                Ok(())
            }
            EngineCmd::Build { tag } => {
                let t = engine::build(&paths, &cfg, tag.as_deref())?;
                println!("llama.cpp {t} (built here) is in use.{}", restart_note(&paths));
                Ok(())
            }
            EngineCmd::List => {
                let cur = engine::current(&paths).map(|(_, t)| t);
                let tags = engine::installed(&paths)?;
                if tags.is_empty() {
                    println!("No llama.cpp build is installed. Run `apollo engine update`.");
                }
                for t in tags {
                    println!("{} {t}", if Some(&t) == cur.as_ref() { "*" } else { " " });
                }
                Ok(())
            }
            EngineCmd::Use { tag } => {
                engine::switch(&paths, &tag)?;
                println!("llama.cpp {tag} is in use.{}", restart_note(&paths));
                Ok(())
            }
            EngineCmd::Rm { tag } => {
                engine::remove(&paths, &tag)?;
                println!("Removed {tag}.");
                Ok(())
            }
        },
    }
}

fn restart_note(paths: &Paths) -> &'static str {
    if daemon::running(paths).is_some() { " Restart the server to use it: apollo stop, then apollo serve." } else { "" }
}

/// The running server, started first if it isn't running.
fn connect(paths: &Paths, cfg: &Config) -> Result<Server> {
    let s = Server::of(paths, cfg)?;
    if daemon::running(paths).is_none() {
        daemon::start(paths, cfg)?;
    } else if !s.healthy() {
        bail!("Apollo is running but doesn't answer at {}; see {}", cfg.base_url(), paths.logs.join("apollo.log").display());
    }
    Ok(s)
}

/// A model by its full name, or by a part of it that names just one.
fn resolve(s: &Server, name: &str) -> Result<String> {
    let models = s.models(false)?;
    if let Some(m) = models.iter().find(|m| m.id.eq_ignore_ascii_case(name)) {
        return Ok(m.id.clone());
    }
    let lower = name.to_lowercase();
    let hits: Vec<&str> = models.iter().map(|m| m.id.as_str()).filter(|id| id.to_lowercase().contains(&lower)).collect();
    match hits.as_slice() {
        [one] => Ok(one.to_string()),
        [] => bail!("no downloaded model is called {name:?}; see `apollo list`"),
        many => bail!("{name:?} could be any of: {}", many.join(", ")),
    }
}

fn status(paths: &Paths, cfg: &Config) -> Result<()> {
    match engine::current(paths) {
        Some((dir, tag)) => println!("llama.cpp build: {tag} ({})", dir.display()),
        None => println!("llama.cpp build: none installed (run `apollo engine update`)"),
    }
    match daemon::running(paths) {
        None => println!("Server: not running (start it with `apollo serve`)"),
        Some(pid) => {
            println!("Server: running (process {pid}) at {}, OpenAI-compatible API at {}/v1", cfg.base_url(), cfg.base_url());
            if cfg.reachable() {
                println!("Reachable from other computers (listening on {}:{}); every request needs the key in {}", cfg.host, cfg.port, paths.api_key.display());
            }
            let s = Server::of(paths, cfg)?;
            let loaded: Vec<String> = s.models(false)?.into_iter().filter(|m| m.status.value != "unloaded").map(|m| format!("{} ({})", m.id, m.status.value)).collect();
            println!("Loaded: {}", if loaded.is_empty() { "nothing".into() } else { loaded.join(", ") });
        }
    }
    println!("Unloads after {} idle minutes; at most {} model(s) loaded at once. Settings: {}", cfg.idle_unload_minutes, cfg.models_max, paths.config.display());
    Ok(())
}

fn list(paths: &Paths, cfg: &Config, loaded_only: bool) -> Result<()> {
    let s = connect(paths, cfg)?;
    let rows = rows(paths, cfg, &s.models(true)?, loaded_only);
    if rows.is_empty() {
        println!("{}", if loaded_only { "No model is loaded." } else { "No models yet. Download one with `apollo pull owner/repo`." });
    }
    for r in rows {
        println!("{r}");
    }
    Ok(())
}

/// One line per model: name, size on disk, vision, context window (the one it runs with, while loaded), state.
fn rows(paths: &Paths, cfg: &Config, models: &[server::Model], loaded_only: bool) -> Vec<String> {
    let mut rows = vec![];
    for m in models {
        if loaded_only && m.status.value == "unloaded" {
            continue;
        }
        let size = util::human_bytes(model_size(paths, &m.id) + tables::size_for(paths, cfg, &m.id));
        let vision = m.sidecars.iter().any(|s| s == "mmproj")
            || m.architecture.as_ref().and_then(|a| a["input_modalities"].as_array()).is_some_and(|i| i.iter().any(|v| v == "image"));
        let state = if m.status.failed { format!("{} (last load failed)", m.status.value) } else { m.status.value.clone() };
        let window = m.meta.as_ref().and_then(|v| v["n_ctx"].as_u64()).or(m.context_length);
        let ctx = window.map(|c| format!("{}k ctx", c / 1024)).unwrap_or_default();
        rows.push((m.id.as_str(), size, format!("{:<6}  {ctx:>9}", if vision { "vision" } else { "" }), state));
    }
    let w = rows.iter().map(|r| r.0.len()).max().unwrap_or(0);
    rows.into_iter().map(|(id, size, vision, state)| format!("{id:<w$}  {size:>9}  {vision:<6}  {state}")).collect()
}

/// `apollo ps` redrawn in place until Ctrl+C. It only watches: a stopped server is shown as stopped, not started.
fn top(paths: &Paths, cfg: &Config, interval: f64) -> Result<()> {
    use std::io::Write;
    if interval.is_nan() || interval < 0.1 {
        bail!("the interval is at least 0.1 seconds");
    }
    let s = Server::of(paths, cfg)?;
    loop {
        let mut lines = vec![format!("Apollo  {}  (every {interval}s, Ctrl+C to stop)", clock()), String::new()];
        lines.extend(ram());
        lines.extend(gpu_memory());
        match daemon::running(paths) {
            None => lines.push("Server: not running (start it with `apollo serve`)".into()),
            Some(_) => match s.models(false) {
                Err(_) => lines.push(format!("Server: running, but doesn't answer at {}", cfg.base_url())),
                Ok(models) => {
                    let rows = rows(paths, cfg, &models, true);
                    lines.push(String::new());
                    if rows.is_empty() {
                        lines.push("No model is loaded.".into());
                    }
                    lines.extend(rows);
                }
            },
        }
        // Home, each line over the old one, then clear what's left: no blank flash between frames.
        let mut frame = String::from("\x1b[H");
        for l in &lines {
            frame.push_str(l);
            frame.push_str("\x1b[K\n");
        }
        frame.push_str("\x1b[J");
        let mut out = std::io::stdout().lock();
        out.write_all(frame.as_bytes())?;
        out.flush()?;
        drop(out);
        std::thread::sleep(std::time::Duration::from_secs_f64(interval));
    }
}

/// The local time of day, HH:MM:SS.
fn clock() -> String {
    let now = unsafe { libc::time(std::ptr::null_mut()) };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&now, &mut tm) };
    format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
}

/// System memory in use (what programs hold; the cache of files read from disk, such as n-gram table rows, is
/// counted apart because the system gives it back as soon as anything needs it).
fn ram() -> Option<String> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.trim().trim_end_matches(" kB").trim().parse::<u64>().ok()).map(|k| k * 1024);
    let (total, available) = (kb("MemTotal:")?, kb("MemAvailable:")?);
    let cached = kb("Cached:").unwrap_or(0) + kb("Buffers:").unwrap_or(0);
    let swap = kb("SwapTotal:").unwrap_or(0).saturating_sub(kb("SwapFree:").unwrap_or(0));
    Some(format!(
        "RAM: {} of {} in use, {} file cache{}",
        util::human_bytes(total.saturating_sub(available)),
        util::human_bytes(total),
        util::human_bytes(cached),
        if swap > 0 { format!(", {} in swap", util::human_bytes(swap)) } else { String::new() }
    ))
}

/// Each NVIDIA GPU's memory in use and how busy it is, when nvidia-smi is there to say.
fn gpu_memory() -> Vec<String> {
    let Some(out) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .filter(|o| o.status.success())
    else {
        return vec![];
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let [name, used, total, busy] = f.as_slice() else { return None };
            let mib = |v: &str| v.parse::<u64>().ok().map(|m| util::human_bytes(m * 1024 * 1024));
            Some(format!("GPU {name}: {} of {} memory, {busy}% busy", mib(used)?, mib(total)?))
        })
        .collect()
}

fn show(paths: &Paths, cfg: &Config, name: &str) -> Result<()> {
    let s = connect(paths, cfg)?;
    let id = resolve(&s, name)?;
    let m = s.models(false)?.into_iter().find(|m| m.id == id).expect("resolved");
    println!("{id}");
    if let Some(p) = &m.path {
        println!("  file:     {p}");
    }
    println!("  size:     {}", util::human_bytes(model_size(paths, &id) + tables::size_for(paths, cfg, &id)));
    if let Some(c) = m.context_length {
        println!("  context:  {c} tokens (the most the model takes; llama-server fits what memory allows)");
    }
    if !m.sidecars.is_empty() {
        println!("  with:     {}", m.sidecars.join(", "));
    }
    println!("  state:    {}", m.status.value);
    let records = Records::load(paths)?;
    let settings = presets::effective(cfg, &records, &id);
    if settings.is_empty() {
        println!("  settings: llama.cpp's defaults and those in the model file");
    } else {
        println!("  settings:");
        for (k, v) in &settings {
            let mine = cfg.models.get(&id).is_some_and(|o| o.contains_key(k));
            println!("    {k} = {v}{}", if mine { "   (yours, from config.toml)" } else { "" });
        }
    }
    let levels = records.models.get(&id).and_then(|r| r.thinking.clone()).unwrap_or_else(|| thinking::read(paths, &id));
    if !levels.values.is_empty() {
        let unasked = levels.default.as_ref().map(|d| format!(" ({d} unasked)")).unwrap_or_default();
        println!("  thinking: {}{unasked}, as the model's chat template names them", levels.values.join(", "));
    }
    if let Some(r) = records.models.get(&id) {
        for src in &r.sources {
            println!("  from:     {src}");
        }
    }
    Ok(())
}

/// Quantizations to pick, in order, when none is named: the usual balance of size and quality.
const PREFERRED: [&str; 7] = ["Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "IQ4_XS", "Q4_0", "Q5_K_M", "Q8_0"];

/// A model as people write it, as (owner/repo, quantization): `owner/repo[:QUANT]`, also with Ollama's `hf.co/` or a
/// `huggingface.co/` address in front, and with a file's name (`...-Q8_0.gguf`) in place of the quantization.
fn model_spec(spec: &str) -> (String, Option<String>) {
    let mut s = spec.trim();
    for prefix in ["https://", "http://"] {
        s = s.strip_prefix(prefix).unwrap_or(s);
    }
    for prefix in ["hf.co/", "huggingface.co/", "www.huggingface.co/"] {
        s = s.strip_prefix(prefix).unwrap_or(s);
    }
    // A link to a file in the repository names the quantization: ?show_file_info=FILE, /blob/main/FILE or
    // /resolve/main/FILE (a page of the repository, /tree/main/..., names none).
    let (s, query) = s.split_once('?').unwrap_or((s, ""));
    let s = s.split('#').next().unwrap_or(s);
    let mut linked = query.split('&').find_map(|kv| kv.strip_prefix("show_file_info=")).map(str::to_string);
    let mut s = s.to_string();
    for page in ["/blob/", "/resolve/", "/tree/"] {
        if let Some(i) = s.find(page) {
            let file = s[i + page.len()..].split_once('/').map(|(_, f)| f.to_string());
            if page != "/tree/" && linked.is_none() {
                linked = file;
            }
            s.truncate(i);
        }
    }
    let (repo, quant) = match s.split_once(':') {
        Some((r, q)) => (r.trim_end_matches('/').to_string(), Some(q.to_string())),
        None => (s.trim_end_matches('/').to_string(), linked.filter(|f| f.to_lowercase().ends_with(".gguf"))),
    };
    // A file's name: its quantization, or the name itself (matched against the repository's files).
    let quant = quant.map(|q| if q.to_lowercase().ends_with(".gguf") { quants(&[(q.clone(), 0)]).into_iter().next().map(|(x, _)| x).unwrap_or_else(|| q[..q.len() - 5].to_string()) } else { q });
    (repo, quant)
}

/// Answers given on the command line, so their questions aren't asked.
struct Given {
    vision: Option<bool>,
    mtp: Option<bool>,
    table: Option<String>,
    kv: Option<String>,
    loops: Option<u32>,
}

fn pull(paths: &Paths, cfg: &Config, spec: &str, given: Given, asking: bool) -> Result<()> {
    let (repo, quant) = model_spec(spec);
    if repo.matches('/').count() != 1 {
        bail!("give a Hugging Face repository as owner/repo, or owner/repo:QUANT");
    }
    if let Some(kv) = &given.kv
        && !presets::KV_TYPES.contains(&kv.to_lowercase().as_str())
    {
        bail!("--kv takes one of: {}", presets::KV_TYPES.join(", "));
    }
    let token = cfg.hf_token();
    let token = token.as_deref();
    let tree = hf::tree(&repo, token)?;
    // N-gram tables published on their own aren't quantizations of the model (an ngram-Q8_0.gguf is no Q8_0).
    let names: Vec<String> = tree.iter().filter(|f| !tables::may_be_table(&f.path)).map(|f| f.path.clone()).collect();
    let files: Vec<(String, u64)> = tree.iter().filter(|f| f.path.ends_with(".gguf") && !tables::may_be_table(&f.path) && !f.path.rsplit('/').next().unwrap_or(&f.path).to_lowercase().starts_with("mmproj")).map(|f| (f.path.clone(), f.size)).collect();
    let quants = quants(&files);
    let others = |except: &str| quants.iter().filter(|(q, _)| q != except).map(|(q, s)| format!("{q} ({})", util::human_bytes(*s))).collect::<Vec<_>>().join(", ");

    // The questions, all before anything is downloaded; the answers from the last pull are the defaults.
    let quant = match quant {
        Some(q) => {
            if !files.iter().any(|(f, _)| f.to_lowercase().contains(&q.to_lowercase())) {
                bail!("{repo} has no {q} file; it has: {}", others(""));
            }
            q
        }
        None => {
            if quants.is_empty() {
                bail!("{repo} has no GGUF files");
            }
            let pick = PREFERRED.iter().find_map(|p| quants.iter().position(|(q, _)| q.eq_ignore_ascii_case(p))).unwrap_or(0);
            if asking {
                let options: Vec<(String, String)> = quants.iter().map(|(q, s)| (q.clone(), util::human_bytes(*s))).collect();
                quants[ask::choose(&format!("Which quantization of {repo}? Smaller is lighter and faster, larger more accurate."), &options, pick)?].0.clone()
            } else {
                let q = quants[pick].0.clone();
                println!("No quantization named; taking {q}. Others: {}", others(&q));
                q
            }
        }
    };
    // The file is always the one asked for; llama-server lists it under the last word of its name, which can be
    // another file's too (…-Q2_0-mtp.gguf and …-PQ2_0-mtp.gguf are both MTP), so that name only finds it afterwards.
    let asked = format!("{repo}:{quant}");
    let id = match listed_tag(&names, &quant) {
        Some(tag) => {
            println!("llama.cpp lists the file for {quant} as {repo}:{tag}, so that is its name here.");
            format!("{repo}:{tag}")
        }
        None => asked.clone(),
    };
    // Loaded by that name, llama-server takes the first file it fits, which may be another one (and downloads it):
    // a model whose name first fits another file is given its file by name.
    let pinned = file_for(&names, &quant).filter(|f| id.split_once(':').and_then(|(_, tag)| file_for(&names, tag)).as_ref() != Some(f));
    let before = Records::load(paths)?.models.iter().find(|(k, _)| same_model(k, &id)).map(|(_, r)| r.chosen.clone()).unwrap_or_default();
    let yes_no = |given: Option<bool>, before: Option<bool>, question: &str| -> Result<bool> {
        match given {
            Some(v) => Ok(v),
            None if asking => ask::yes_no(question, before.unwrap_or(true)),
            None => Ok(before.unwrap_or(true)),
        }
    };
    let offered = |kind: &str| names.iter().any(|f| f.rsplit('/').next().unwrap_or(f).to_lowercase().starts_with(if kind == "mtp" { "mtp-" } else { kind }));
    let first = file_for(&names, &quant);
    let mut chosen = presets::Choices::default();

    if offered("mmproj") {
        chosen.vision = Some(yes_no(given.vision, before.vision, "Download the vision projector, so the model can read images?")?);
    }
    // The model file's own keys, from its first megabytes.
    let meta = first.as_deref().and_then(|f| hf::head(&repo, f, token, |r| Ok(gguf::metadata_prefix(r))).ok()).unwrap_or_default();
    let built_in_mtp = meta.iter().any(|(k, v)| k.ends_with(".nextn_predict_layers") && v.as_int().unwrap_or(0) > 0);
    if offered("mtp") || built_in_mtp {
        chosen.mtp = Some(yes_no(given.mtp, before.mtp, "Use multi-token prediction (MTP), for faster writing?")?);
    }

    // The n-gram table: the one built in, or one the repository offers at another precision (the only way, when the
    // part of the model that holds it isn't there).
    let bundled = first.as_deref().and_then(|f| tables::bundled(&repo, f, &names, token));
    let built_in = bundled.as_ref().and_then(|b| b.kind.clone());
    let tables_offered = tables::offered(&repo, &tree, token);
    let alternatives: Vec<&tables::Table> = tables_offered.iter().filter(|t| Some(&t.kind) != built_in.as_ref()).collect();
    if let Some(tables::Bundled { kind: None, part: Some(part) }) = &bundled
        && alternatives.is_empty()
    {
        bail!(
            "{repo}'s {quant} comes in {} parts, and part {} ({}) isn't in the repository; no n-gram table to put in its place is either, so it can't be downloaded",
            part.count, part.no, part.file
        );
    }
    let mut table = None;
    if !alternatives.is_empty() {
        let mut options: Vec<(String, String)> = vec![];
        if let Some(b) = &built_in {
            options.push(("bundled".into(), format!("{b}, the one the model comes with")));
        }
        for t in &alternatives {
            let quality = match t.kind.as_str() {
                "BF16" | "F16" | "F32" => ", lossless",
                "Q8_0" => ", nearly lossless",
                _ => "",
            };
            options.push((t.kind.clone(), format!("{} to download{quality}", util::human_bytes(t.size))));
        }
        let find = |name: &str| options.iter().position(|(n, _)| n.eq_ignore_ascii_case(name));
        let default = before.table.as_deref().and_then(find).or_else(|| find("Q8_0")).unwrap_or(0);
        let pick = match &given.table {
            Some(g) => find(g).ok_or_else(|| anyhow::anyhow!("--table takes one of: {}", options.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ")))?,
            None if asking => ask::choose("Which n-gram table? It is read from the SSD as needed, so a larger one costs disk space, not memory.", &options, default)?,
            None => default,
        };
        let name = options[pick].0.clone();
        table = alternatives.into_iter().find(|t| t.kind == name);
        chosen.table = Some(name);
    } else if let Some(g) = &given.table
        && !g.eq_ignore_ascii_case("bundled")
    {
        bail!("{repo} offers no n-gram table to choose");
    }

    // A looped model runs a shared block of layers several times per token: more loops, more accuracy and compute.
    let loops = presets::Loops::of(&meta);
    match (&loops, given.loops) {
        (Some(l), Some(n)) if !(1..=l.max).contains(&n) => bail!("--loops takes 1 to {} for {repo}", l.max),
        (Some(l), given_loops) => {
            let default = before.loops.filter(|n| (1..=l.max).contains(n)).unwrap_or(l.own);
            chosen.loops = Some(match given_loops {
                Some(n) => n,
                None if asking => ask::number(
                    &format!("How many loops? The model runs its shared layers this many times for each token: more is more accurate and slower (1 to {}, its own is {})", l.max, l.own),
                    1,
                    l.max,
                    default,
                )?,
                None => default,
            });
        }
        (None, Some(_)) => bail!("{repo} isn't a looped model; --loops is for one that is"),
        (None, None) => {}
    }

    let mut kv_options: Vec<(String, String)> = presets::KV_CHOICES.iter().map(|(k, a)| (k.to_string(), a.to_string())).collect();
    let kv_before = before.kv.clone().unwrap_or_else(|| "f16".into());
    if !kv_options.iter().any(|(k, _)| *k == kv_before) {
        kv_options.push((kv_before.clone(), "chosen last time".into()));
    }
    chosen.kv = Some(match &given.kv {
        Some(k) => k.to_lowercase(),
        None if asking => {
            let default = kv_options.iter().position(|(k, _)| *k == kv_before).unwrap_or(0);
            kv_options[ask::choose("KV cache precision? It holds the context: every token in the window takes memory at this precision.", &kv_options, default)?].0.clone()
        }
        None => kv_before,
    });
    if asking {
        println!();
    }

    // A table chosen in place of the model's own part goes in that part's place first, so the server, finding it
    // there, never downloads the one the model came with (see tables.rs).
    let rev = hf::revision(&repo, token)?;
    let part = bundled.as_ref().and_then(|b| b.part.as_ref());
    // A download that fails leaves nothing: what it added to the repository's folder goes.
    let before = cache::before(paths, &repo);
    let mut in_place = false;
    if let Some(part) = part {
        let file = |path: &str| tree.iter().find(|f| f.path == path).ok_or_else(|| anyhow::anyhow!("{repo} no longer has {path}"));
        if let Some(t) = table {
            tables::place(paths, &repo, &rev, file(&t.file)?, part, token)?;
            in_place = true;
        } else if tables::replaced(paths, &repo, &rev, part) {
            // Back to the table the model came with.
            tables::place(paths, &repo, &rev, file(&part.file)?, part, token)?;
        }
    }

    let s = connect(paths, cfg)?;
    // The sidecars wanted, and which of them the repository has (llama.cpp's names: mmproj*, mtp-*).
    let mut sidecars: Vec<&str> = vec![];
    if chosen.vision == Some(true) {
        sidecars.push("mmproj");
    }
    // An MTP head built into the model file needs no other; only a model without one gets the repository's.
    if chosen.mtp == Some(true) && offered("mtp") && !built_in_mtp {
        sidecars.push("mtp");
    }
    let have = s.models(true)?.into_iter().find(|m| same_model(&m.id, &id) && m.status.value != "incomplete" && m.status.value != "downloading");
    let sidecar_name = |k: &&str| if *k == "mtp" { "MTP head" } else { "vision projector" };
    let fetched = (|| -> Result<server::Model> {
        if let Some(m) = &have {
            // llama-server downloads nothing for a model it has: what changed on Hugging Face since is fetched here.
            let fetch = |f: &hf::File, dest: &std::path::Path| {
                println!("Downloading {} ({})...", f.path.rsplit('/').next().unwrap_or(&f.path), util::human_bytes(f.size));
                util::download(&hf::url(&repo, &f.path), dest, Some(f.size), f.sha256.as_deref(), token)
            };
            let done = cache::update(paths, &m.id, &rev, &tree, &fetch)?;
            if done.changed.is_empty() {
                println!("{id} is downloaded and up to date; looking up its settings again.");
            } else {
                println!("Updated {id} to the repository's latest ({} file{} changed).", done.changed.len(), if done.changed.len() == 1 { "" } else { "s" });
            }
            if !done.gone.is_empty() {
                println!("The repository no longer has {}; the copies here are kept.", done.gone.join(", "));
            }
            // llama-server adds nothing to a model it has: a sidecar asked for now comes only with a fresh download.
            let missing: Vec<&str> = sidecars.iter().filter(|k| !m.sidecars.iter().any(|x| x == *k)).map(sidecar_name).collect();
            if !missing.is_empty() {
                println!("It was downloaded without its {}; to get that, remove it (apollo rm) and pull it again.", missing.join(" and "));
            }
        } else {
            let extras: Vec<&str> = sidecars.iter().map(sidecar_name).collect();
            readable(paths, &repo, &quant, &names, token)?;
            println!("Downloading {id}{}...", if extras.is_empty() { String::new() } else { format!(" with its {}", extras.join(" and ")) });
            s.download(&asked, &sidecars)?;
        }
        let got = s.models(true)?.into_iter().find(|m| same_model(&m.id, &id));
        got.ok_or_else(|| anyhow::anyhow!("the download finished, but the server doesn't list {id}"))
    })();
    let m = match fetched {
        Ok(m) => m,
        Err(e) => {
            let freed = cache::undo(&before);
            let _ = s.models(true);
            if freed > 0 {
                eprintln!("Removed the {} this download left.", util::human_bytes(freed));
            }
            return Err(e);
        }
    };
    let table_path = match table {
        Some(t) if !in_place => Some(tables::fetch(paths, &repo, t, token)?),
        _ => None,
    };

    println!("Looking up recommended settings...");
    let mut rec = presets::recommend(&repo, token);
    if chosen.mtp == Some(true) {
        let sidecar = m.sidecars.iter().any(|x| x == "mtp");
        let built_in = model_file(paths, &m.id).map(|f| presets::mtp_layers(&f)).unwrap_or(0);
        presets::use_mtp(&mut rec, sidecar, built_in);
    }
    rec.chosen = chosen;
    presets::use_choices(&mut rec, table_path.as_deref(), bundled.is_some(), in_place);
    if let Some(l) = &loops {
        presets::use_loops(&mut rec, l);
    }
    rec.thinking = Some(thinking::read(paths, &m.id));
    if let Some(f) = &pinned {
        rec.settings.insert("hf-file".into(), toml::Value::String(f.clone()));
        rec.sources.push(format!("hf-file: llama.cpp's name for the model, {}, first fits another file of the repository", m.id));
    }
    let mut records = Records::load(paths)?;
    records.models.insert(m.id.clone(), rec);
    records.save(paths)?;
    presets::write(paths, cfg, &records)?;
    s.models(true)?;
    // Files this download replaced (the repository was updated since the last pull) go, and tables no model uses.
    for (repo, bytes) in cache::prune(paths) {
        println!("Removed {:.1} GB of {repo} that this download replaced.", bytes as f64 / 1e9);
    }
    let freed = tables::prune(paths, cfg);
    if freed > 0 {
        println!("Removed {:.1} GB of n-gram tables no model uses any more.", freed as f64 / 1e9);
    }
    let with: Vec<&str> = [("mmproj", "vision"), ("mtp", "an MTP head")].iter().filter(|(k, _)| m.sidecars.iter().any(|x| x == k)).map(|(_, n)| *n).collect();
    println!("{} is ready{}.", m.id, if with.is_empty() { String::new() } else { format!(", with {}", with.join(" and ")) });
    show(paths, cfg, &m.id)
}

/// Print the key apps send, on its own line so it can be copied or piped. Without one (the server only listens on
/// this computer), say so on stderr and how to let other computers in.
fn key(paths: &Paths, cfg: &Config, new: bool) -> Result<()> {
    if new {
        if !cfg.reachable() {
            bail!("Apollo only listens on this computer ({}), so it has no key to replace.", cfg.host);
        }
        println!("{}", cfg.new_api_key(paths)?);
        eprintln!("A new key. The old one works until the server restarts: sudo systemctl restart apollo (or apollo stop, then apollo serve). Then give the apps that use Apollo the new key.");
        return Ok(());
    }
    match cfg.api_key(paths)? {
        Some(k) => println!("{k}"),
        None => eprintln!("No key: Apollo only listens on this computer ({}). Set host = \"0.0.0.0\" in {} to let your network in; requests then need a key, which this prints.", cfg.host, paths.config.display()),
    }
    Ok(())
}

/// Whether the server's name for a model is the one pulled: it shortens some quantization names (UD-Q4_K_M to Q4_K_M).
fn same_model(listed: &str, pulled: &str) -> bool {
    let (Some((r1, q1)), Some((r2, q2))) = (listed.split_once(':'), pulled.split_once(':')) else { return listed.eq_ignore_ascii_case(pulled) };
    let (q1, q2) = (q1.to_lowercase(), q2.to_lowercase());
    r1.eq_ignore_ascii_case(r2) && (q1 == q2 || q2.trim_start_matches("ud-") == q1)
}

/// A file's quantization as llama.cpp reads it: the last "-" or "." separated word before .gguf (and a split's number).
fn file_tag(path: &str) -> Option<String> {
    let name = path.rsplit('/').next().unwrap_or(path);
    let stem = name.strip_suffix(".gguf")?;
    let stem = regex::Regex::new(r"(?i)^(.+)-\d{5}-of-\d{5}$").ok()?.captures(stem).map(|c| c[1].to_string()).unwrap_or_else(|| stem.to_string());
    let tag = stem.rsplit(['-', '.']).next()?;
    (tag != stem).then(|| tag.to_uppercase())
}

/// The name llama-server lists a model under when the quantization asked for is a file's whole name, or another word
/// of it than the last (…-Q2_0-mtp.gguf is listed as MTP); None when it's listed as asked.
fn listed_tag(names: &[String], quant: &str) -> Option<String> {
    let tag = file_tag(&file_for(names, quant)?)?;
    (!same_model(&format!("r:{tag}"), &format!("r:{quant}"))).then_some(tag)
}

/// A model file as llama.cpp's downloader counts one: not an importance matrix, and not a sidecar (a vision projector,
/// MTP head or DFlash draft: a name with mmproj, mtp- or dflash- anywhere in it).
fn is_model_file(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.ends_with(".gguf") && !cache::is_sidecar(name) && !name.contains("imatrix")
}

/// The file llama-server downloads for `quant`: the first model file with it as a whole word (its first part, if split).
fn file_for(names: &[String], quant: &str) -> Option<String> {
    let re = regex::RegexBuilder::new(&format!(r"(^|[-./]){}[.-]", regex::escape(quant))).case_insensitive(true).build().ok()?;
    names.iter().find(|f| is_model_file(f) && re.is_match(f) && !regex::Regex::new(r"-0000[2-9]-of-|-000[1-9]\d-of-").map(|r| r.is_match(f)).unwrap_or(false)).cloned()
}

/// The first tensor in a Hugging Face file whose weight format the engine can't read, read from the file's header
/// (its first megabytes) without downloading the file.
fn unreadable_tensor(repo: &str, file: &str, types: u32, token: Option<&str>) -> Result<Option<(String, u32)>> {
    Ok(hf::head(repo, file, token, |r| gguf::tensor_types(r))?.into_iter().find(|(_, t)| *t >= types))
}

/// Stop before downloading a file whose weights this llama.cpp build can't read, naming the files here it can.
fn readable(paths: &Paths, repo: &str, quant: &str, names: &[String], token: Option<&str>) -> Result<()> {
    // Not known (no build, or no way to tell): leave it to the download.
    let Some(types) = engine::type_count(paths) else { return Ok(()) };
    let Some(file) = file_for(names, quant) else { return Ok(()) };
    let Ok(Some((tensor, kind))) = unreadable_tensor(repo, &file, types, token) else { return Ok(()) };
    let tag = engine::current(paths).map(|(_, t)| t).unwrap_or_default();
    let mut others: Vec<String> = names.iter().filter(|f| is_model_file(f)).filter_map(|f| file_tag(f)).filter(|t| !t.eq_ignore_ascii_case(quant)).collect();
    others.sort();
    others.dedup();
    let can: Vec<String> = others.into_iter().filter(|q| file_for(names, q).is_some_and(|f| matches!(unreadable_tensor(repo, &f, types, token), Ok(None)))).collect();
    let name = file.rsplit('/').next().unwrap_or(&file);
    bail!(
        "{name} stores its weights in a format this llama.cpp build ({tag}) can't read ({tensor} is ggml type {kind}; it reads types 0 to {}), so nothing was downloaded. {}",
        types - 1,
        if can.is_empty() { "None of this repository's files can be read by it; its model card says which llama.cpp it needs.".to_string() } else { format!("Files here it can read: {}.", can.join(", ")) }
    )
}

/// The quantization names in a repository's file names, with their total sizes (parts of a split file together).
fn quants(files: &[(String, u64)]) -> Vec<(String, u64)> {
    let re = regex::Regex::new(r"(?i)((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?))(?:-\d{5}-of-\d{5})?\.gguf$").expect("valid");
    let mut out: Vec<(String, u64)> = vec![];
    for (f, size) in files {
        let name = f.rsplit('/').next().unwrap_or(f);
        let Some(c) = re.captures(name) else { continue };
        let q = c[1].to_string();
        match out.iter_mut().find(|(x, _)| x.eq_ignore_ascii_case(&q)) {
            Some(e) => e.1 += size,
            None => out.push((q, *size)),
        }
    }
    out.sort_by_key(|(_, s)| *s);
    out
}

fn remove(paths: &Paths, cfg: &Config, name: &str) -> Result<()> {
    let s = connect(paths, cfg)?;
    let id = resolve(&s, name)?;
    if s.models(false)?.iter().any(|m| m.id == id && m.status.value != "unloaded") {
        s.unload(&id)?;
        s.wait_unloaded(&id)?;
    }
    // Its settings first: while llama-server lists a model by its settings, it won't delete its files.
    presets::forget(paths, std::slice::from_ref(&id))?;
    presets::write(paths, cfg, &Records::load(paths)?)?;
    s.models(true)?;
    if let Err(e) = s.delete(&id) {
        // llama-server keeps a model it once listed by its settings as such, and won't delete one of those: its files
        // go without it, and it drops the model once it finds them gone.
        if !format!("{e:#}").contains("not removable") {
            return Err(e);
        }
        cache::remove_model(paths, &id);
    }
    s.models(true)?;
    tables::prune(paths, cfg);
    println!("Deleted {id}.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_for_a_quantization_is_the_one_llama_cpp_downloads() {
        let names: Vec<String> = ["Ternary-Bonsai-2-4B-DFlash2-BF16.gguf", "Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf", "Ternary-Bonsai-2-4B-PQ2_0.gguf", "Ternary-Bonsai-2-4B-PTQ1_0.gguf", "Ternary-Bonsai-2-4B-Q2_0.gguf", "Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf", "UD-Q4_K_M/Qwen4-UD-Q4_K_M-00001-of-00002.gguf", "UD-Q4_K_M/Qwen4-UD-Q4_K_M-00002-of-00002.gguf"].map(String::from).to_vec();
        assert_eq!(file_for(&names, "Q2_0").as_deref(), Some("Ternary-Bonsai-2-4B-Q2_0.gguf"), "a whole word: not PQ2_0");
        assert_eq!(file_for(&names, "Q8_0").as_deref(), Some("Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf"), "llama.cpp's pick, the vision file left out");
        assert_eq!(file_for(&names, "UD-Q4_K_M").as_deref(), Some("UD-Q4_K_M/Qwen4-UD-Q4_K_M-00001-of-00002.gguf"));
        // A DFlash draft named for the quantization is a sidecar, not the model (Qwen4's repository has one).
        let qwen4: Vec<String> = ["MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf", "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"].map(String::from).to_vec();
        assert_eq!(file_for(&qwen4, "Q4_K_M").as_deref(), Some("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"));
        assert_eq!(file_tag("Ternary-Bonsai-2-4B-PQ2_0.gguf").as_deref(), Some("PQ2_0"));
        assert_eq!(file_tag("UD-Q4_K_M/Qwen4-UD-Q4_K_M-00002-of-00002.gguf").as_deref(), Some("Q4_K_M"));
    }

    #[test]
    fn a_model_pulled_by_its_file_name_goes_by_the_name_llama_server_lists() {
        let names: Vec<String> = ["Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf", "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf", "Ternary-Bonsai-2.5-27B-Q2_0.gguf", "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf", "UD-Q4_K_M/Qwen4-UD-Q4_K_M-00001-of-00002.gguf"].map(String::from).to_vec();
        assert_eq!(listed_tag(&names, "Ternary-Bonsai-2.5-27B-Q2_0-mtp").as_deref(), Some("MTP"));
        // llama.cpp's pick for Q2_0 is the first file with it as a whole word: the -mtp one, listed as MTP too.
        assert_eq!(listed_tag(&names, "Q2_0").as_deref(), Some("MTP"));
        assert_eq!(listed_tag(&names[2..], "Q2_0"), None);
        assert_eq!(listed_tag(&names, "UD-Q4_K_M"), None);
        assert_eq!(listed_tag(&names, "Q8_0"), None, "no model file for it: left as asked");
    }

    #[test]
    fn a_model_is_understood_as_people_write_it() {
        let spark = ("XHToken/Spark-X2.6-1.7B-GGUF".to_string(), Some("Q8_0".to_string()));
        assert_eq!(model_spec("hf.co/XHToken/Spark-X2.6-1.7B-GGUF:Spark-X2.6-1.7B-Q8_0.gguf"), spark);
        assert_eq!(model_spec("https://huggingface.co/XHToken/Spark-X2.6-1.7B-GGUF:Q8_0"), spark);
        assert_eq!(model_spec("XHToken/Spark-X2.6-1.7B-GGUF:Q8_0"), spark);
        assert_eq!(model_spec("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"), ("unsloth/Qwen4-35B-A3B-GGUF".to_string(), Some("UD-Q4_K_M".to_string())));
        assert_eq!(model_spec("hf.co/owner/repo"), ("owner/repo".to_string(), None));
        // A link to one of its files, as Hugging Face shows them.
        let gsq = ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF".to_string(), Some("IQ3_XXS".to_string()));
        assert_eq!(model_spec("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF?show_file_info=Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"), gsq);
        assert_eq!(model_spec("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"), gsq);
        assert_eq!(model_spec("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf?download=true"), ("unsloth/Qwen4-35B-A3B-GGUF".to_string(), Some("UD-Q4_K_M".to_string())));
        assert_eq!(model_spec("https://huggingface.co/owner/repo/tree/main/UD-Q4_K_M"), ("owner/repo".to_string(), None));
        assert_eq!(model_spec("https://huggingface.co/owner/repo#files"), ("owner/repo".to_string(), None));
    }

    #[test]
    fn the_servers_shortened_names_are_the_same_model() {
        assert!(same_model("unsloth/Qwen3.6-35B-A3B-MTP-GGUF:Q4_K_M", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_M"));
        assert!(same_model("a/b:Q8_0", "A/B:q8_0"));
        assert!(!same_model("a/b:Q4_K_M", "a/b:UD-Q4_K_XL"));
        assert!(!same_model("a/c:Q4_K_M", "a/b:Q4_K_M"));
    }

    #[test]
    fn quantizations_are_read_from_file_names() {
        let files = vec![
            ("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf".to_string(), 10),
            ("Qwen3.6-35B-A3B-Q8_0.gguf".to_string(), 30),
            ("BF16/Qwen3.6-35B-A3B-BF16-00001-of-00002.gguf".to_string(), 40),
            ("BF16/Qwen3.6-35B-A3B-BF16-00002-of-00002.gguf".to_string(), 20),
            ("Qwen3.6-35B-A3B-MXFP4_MOE.gguf".to_string(), 15),
            ("Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf".to_string(), 5),
            ("notes.gguf".to_string(), 1),
        ];
        let q = quants(&files);
        assert_eq!(q, vec![("UD-IQ2_XXS".into(), 5), ("UD-Q4_K_XL".into(), 10), ("MXFP4_MOE".into(), 15), ("Q8_0".into(), 30), ("BF16".into(), 60)]);
    }
}
