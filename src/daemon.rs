// The background service: `apollo serve` starts it detached from the terminal, `apollo stop` ends it. It runs
// llama-server as a router (requests go to llama-server directly, never through Apollo), restarts it if it crashes,
// and unloads models that have been idle, so they hold no memory at all.

use crate::config::Config;
use crate::engine;
use crate::paths::Paths;
use crate::presets::{self, Records};
use crate::server::Server;
use anyhow::{Context, Result, bail};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

/// The service's process id, when it is running.
pub fn running(paths: &Paths) -> Option<i32> {
    let pid: i32 = std::fs::read_to_string(&paths.pid).ok()?.trim().parse().ok()?;
    // Signal 0 checks that the process exists; the name check that it is still ours.
    let alive = unsafe { libc::kill(pid, 0) } == 0;
    let ours = std::fs::read_to_string(format!("/proc/{pid}/cmdline")).is_ok_and(|c| c.contains("apollo") && c.contains("serve"));
    (alive && ours).then_some(pid)
}

/// Start the service in the background and wait until it answers.
pub fn start(paths: &Paths, cfg: &Config) -> Result<()> {
    if let Some(pid) = running(paths) {
        println!("Apollo is already running (process {pid}) at {}.", cfg.base_url());
        return Ok(());
    }
    if engine::current(paths).is_none() {
        bail!("no llama.cpp build is installed yet: run `apollo engine update` first");
    }
    let log = paths.logs.join("apollo.log");
    let out = std::fs::OpenOptions::new().create(true).append(true).open(&log)?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(["serve", "--foreground"]).stdin(Stdio::null()).stdout(out.try_clone()?).stderr(out);
    // Its own session: no terminal, and closing this one doesn't end it.
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd.spawn().context("can't start the service")?;
    let server = Server::of(paths, cfg)?;
    let started = Instant::now();
    while started.elapsed() < Duration::from_secs(60) {
        if let Some(status) = child.try_wait()? {
            bail!("the service stopped right away ({status}); see {}", log.display());
        }
        if server.healthy() {
            println!("Apollo is running at {} (OpenAI-compatible API at {}/v1). Log: {}", cfg.base_url(), cfg.base_url(), log.display());
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    bail!("the service didn't answer within a minute; see {}", log.display())
}

pub fn stop(paths: &Paths) -> Result<()> {
    let Some(pid) = running(paths) else {
        println!("Apollo isn't running.");
        let _ = std::fs::remove_file(&paths.pid);
        return Ok(());
    };
    unsafe { libc::kill(pid, libc::SIGTERM) };
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(30) {
        if running(paths).is_none() {
            println!("Apollo stopped; its models are unloaded.");
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    bail!("Apollo (process {pid}) didn't stop within 30 seconds")
}

/// The service itself, in the foreground (for `apollo serve`, which starts it detached, or for systemd).
pub fn run(paths: &Paths, cfg: &Config) -> Result<()> {
    if let Some(pid) = running(paths) {
        bail!("Apollo is already running (process {pid})");
    }
    std::fs::write(&paths.pid, std::process::id().to_string())?;
    unsafe {
        libc::signal(libc::SIGTERM, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
        libc::signal(libc::SIGINT, on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }
    let result = supervise(paths, cfg);
    let _ = std::fs::remove_file(&paths.pid);
    result
}

fn supervise(paths: &Paths, cfg: &Config) -> Result<()> {
    // Copies of model files that an update on Hugging Face replaced go (nothing is downloading yet).
    for (repo, bytes) in crate::cache::prune(paths) {
        log(&format!("removed {:.1} GB of {repo} that a newer download replaced", bytes as f64 / 1e9));
    }
    // Downloads that stopped part way (the server or a pull ended): nothing is downloading yet, so every one goes.
    for (repo, bytes) in crate::cache::clear_unfinished(paths, Duration::ZERO) {
        log(&format!("removed {:.1} GB of {repo} that a download left unfinished", bytes as f64 / 1e9));
    }
    // What was kept for models that are no longer downloaded goes: llama-server would list them as models.
    match presets::prune(paths) {
        Ok(gone) if !gone.is_empty() => log(&format!("forgot models that are no longer downloaded: {}", gone.join(", "))),
        Ok(_) => {}
        Err(e) => log(&format!("couldn't forget models that are gone: {e:#}")),
    }
    let freed = crate::tables::prune(paths, cfg);
    if freed > 0 {
        log(&format!("removed {:.1} GB of n-gram tables no model uses any more", freed as f64 / 1e9));
    }
    presets::write(paths, cfg, &Records::load(paths)?)?;
    // Apps choosing the window a model runs with; without it, models still run with their presets.
    if let Err(e) = crate::control::serve(paths.clone(), cfg.clone()) {
        log(&format!("{e:#}"));
    }
    let server = Server::of(paths, cfg)?;
    let mut restarts: Vec<Instant> = vec![];
    let mut router = spawn_router(paths, cfg)?;
    let mut last_sweep = Instant::now();
    let mut last_unfinished = Instant::now();
    loop {
        if STOP.load(Ordering::SeqCst) {
            log("stopping");
            end(&mut router);
            return Ok(());
        }
        if let Some(status) = router.try_wait()? {
            restarts.retain(|t| t.elapsed() < Duration::from_secs(300));
            if restarts.len() >= 5 {
                bail!("llama-server stopped 5 times in 5 minutes (last: {status}); giving up");
            }
            log(&format!("llama-server stopped ({status}); starting it again"));
            restarts.push(Instant::now());
            std::thread::sleep(Duration::from_secs(2));
            router = spawn_router(paths, cfg)?;
        }
        // A model that has gone to sleep still holds a process and some GPU memory: unload it completely.
        if cfg.idle_unload_minutes > 0 && last_sweep.elapsed() > Duration::from_secs(10) {
            last_sweep = Instant::now();
            if let Ok(models) = server.models(false) {
                for m in models.iter().filter(|m| m.status.value == "sleeping") {
                    match server.unload(&m.id) {
                        Ok(()) => log(&format!("unloaded {} after {} idle minutes", m.id, cfg.idle_unload_minutes)),
                        Err(e) => log(&format!("couldn't unload {}: {e}", m.id)),
                    }
                }
            }
        }
        // A download nothing has written to for 10 minutes was abandoned (a load that went to another file, a pull that
        // was stopped): its unfinished files go.
        if last_unfinished.elapsed() > Duration::from_secs(60) {
            last_unfinished = Instant::now();
            for (repo, bytes) in crate::cache::clear_unfinished(paths, Duration::from_secs(600)) {
                log(&format!("removed {:.1} GB of {repo} that a download left unfinished", bytes as f64 / 1e9));
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn spawn_router(paths: &Paths, cfg: &Config) -> Result<Child> {
    let (dir, tag) = engine::current(paths).context("no llama.cpp build is installed: run `apollo engine update`")?;
    let mut cmd = engine::server_command(&dir);
    cmd.arg("--host").arg(&cfg.host).arg("--port").arg(cfg.port.to_string());
    cmd.arg("--models-preset").arg(&paths.presets);
    cmd.arg("--models-max").arg(cfg.models_max.to_string());
    // Reachable from other computers: every request needs the key (made on first use, see Config::api_key).
    if cfg.api_key(paths)?.is_some() {
        cmd.arg("--api-key-file").arg(&paths.api_key);
    }
    if cfg.idle_unload_minutes > 0 {
        cmd.arg("--sleep-idle-seconds").arg((cfg.idle_unload_minutes * 60).to_string());
    }
    cmd.env("LLAMA_CACHE", &paths.cache);
    if let Some(t) = cfg.hf_token() {
        cmd.env("HF_TOKEN", t);
    }
    // Its own process group, so that stopping it stops the model processes it started as well.
    cmd.process_group(0).stdin(Stdio::null());
    let child = cmd.spawn().with_context(|| format!("can't start llama-server from {}", dir.display()))?;
    log(&format!("started llama-server {tag} (process {}) at {}", child.id(), cfg.base_url()));
    Ok(child)
}

/// Stop the router and every model process it started.
fn end(router: &mut Child) {
    let pg = router.id() as i32;
    unsafe { libc::killpg(pg, libc::SIGTERM) };
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(15) {
        if router.try_wait().ok().flatten().is_some() && unsafe { libc::killpg(pg, 0) } != 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    unsafe { libc::killpg(pg, libc::SIGKILL) };
    let _ = router.wait();
}

fn log(msg: &str) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    eprintln!("[apollo {secs}] {msg}");
}
