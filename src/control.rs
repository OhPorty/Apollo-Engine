// Apps choose the window a model runs with. llama-server sets a model's context when it loads it, and its own load
// request takes only the model's name; with no context set, its fitting shrinks the window (to 4096 tokens) before
// it moves layers off the GPU. So an app (Athena) asks Apollo, on the port after llama-server's:
//
//   POST /window {"model": "owner/repo:QUANT", "ctx": 65536}
//
// Apollo remembers the window for that model (windows.toml), writes it into the model's preset, and has llama-server
// read its presets again; a model loaded with another window is unloaded first. The next request to the model loads it
// with that window, through llama-server as always: Apollo is never between an app and a model.
//
//   GET /apollo    {"apollo": "<version>"}, to tell Apollo is there
//   GET /models    {"models": [{"id": "owner/repo:QUANT", "thinking": {"values": ["xhigh", "high", "low", "off"],
//                  "default": "high"}}, ...]}: each downloaded model's thinking levels as its chat template names
//                  them (read when it was pulled; "thinking" left out for a model whose template names none)

use crate::config::Config;
use crate::paths::Paths;
use crate::presets::{self, Records};
use crate::server::Server;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

/// The windows apps have asked for, by model.
pub fn windows(paths: &Paths) -> BTreeMap<String, u64> {
    std::fs::read_to_string(&paths.windows).ok().and_then(|t| toml::from_str(&t).ok()).unwrap_or_default()
}

fn remember(paths: &Paths, model: &str, ctx: u64) -> Result<()> {
    let mut all = windows(paths);
    all.insert(model.to_string(), ctx);
    save_windows(paths, &all)
}

pub fn save_windows(paths: &Paths, all: &BTreeMap<String, u64>) -> Result<()> {
    let text = format!("# The context window apps asked each model to run with (written by Apollo).\n{}", toml::to_string(all)?);
    std::fs::write(&paths.windows, text)?;
    Ok(())
}

/// Answer apps on `cfg.port + 1`, one request at a time (so two windows are never applied at once).
pub fn serve(paths: Paths, cfg: Config) -> Result<()> {
    let addr = format!("{}:{}", cfg.host, cfg.port + 1);
    let listener = TcpListener::bind(&addr).with_context(|| format!("can't listen on {addr} for apps choosing a model's window"))?;
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let _ = answer(stream, &paths, &cfg);
        }
    });
    Ok(())
}

fn answer(mut stream: TcpStream, paths: &Paths, cfg: &Config) -> Result<()> {
    stream.set_read_timeout(Some(std::time::Duration::from_secs(10)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let mut length = 0usize;
    let mut auth = String::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                length = v.trim().parse().unwrap_or(0).min(64 * 1024);
            } else if k.trim().eq_ignore_ascii_case("authorization") {
                auth = v.trim().to_string();
            }
        }
    }
    let mut body = vec![0u8; length];
    reader.read_exact(&mut body)?;
    // Reachable from other computers: the same key as llama-server's.
    let key = cfg.api_key(paths).ok().flatten();
    let allowed = key.as_ref().is_none_or(|k| auth.strip_prefix("Bearer ").is_some_and(|a| a.trim() == k));
    let (status, reply) = match (method, path) {
        _ if !allowed => (401, json!({ "error": { "message": "send Apollo's key: Authorization: Bearer <the key in ~/.apollo/api-key>" } })),
        ("GET", "/apollo") => (200, json!({ "apollo": env!("CARGO_PKG_VERSION") })),
        ("GET", "/models") => match models(paths, cfg) {
            Ok(v) => (200, v),
            Err(e) => (500, json!({ "error": { "message": e.to_string() } })),
        },
        ("POST", "/window") => match serde_json::from_slice::<Value>(&body).map_err(anyhow::Error::from).and_then(|b| window(paths, cfg, &b)) {
            Ok(v) => (200, v),
            Err(e) => (400, json!({ "error": { "message": e.to_string() } })),
        },
        _ => (404, json!({ "error": { "message": "Apollo answers GET /apollo, GET /models and POST /window here; models are on llama-server's port" } })),
    };
    let text = reply.to_string();
    write!(stream, "HTTP/1.1 {status} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", if status == 200 { "OK" } else { "Error" }, text.len())?;
    Ok(())
}

/// Each downloaded model with the thinking levels its template names. A model pulled before Apollo read them has them
/// read now, once, into its record.
fn models(paths: &Paths, cfg: &Config) -> Result<Value> {
    let server = Server::of(paths, cfg)?;
    let mut records = Records::load(paths)?;
    let mut read_now = false;
    let mut out = Vec::new();
    for m in server.models(false)? {
        if !crate::cache::downloaded(paths, &m.id) {
            continue;
        }
        let levels = match records.models.get_mut(&m.id) {
            Some(r) => r
                .thinking
                .get_or_insert_with(|| {
                    read_now = true;
                    crate::thinking::read(paths, &m.id)
                })
                .clone(),
            None => crate::thinking::read(paths, &m.id),
        };
        out.push(if levels.values.is_empty() { json!({ "id": m.id }) } else { json!({ "id": m.id, "thinking": levels }) });
    }
    if read_now {
        records.save(paths)?;
    }
    Ok(json!({ "models": out }))
}

/// Have `model` run with the window `ctx` (0: the model's full window) from its next load on.
fn window(paths: &Paths, cfg: &Config, body: &Value) -> Result<Value> {
    let model = body["model"].as_str().context("say which model (\"model\")")?;
    let ctx = body["ctx"].as_u64().context("say the window, in tokens (\"ctx\"; 0 for the model's full window)")?;
    if ctx != 0 && ctx < 2048 {
        bail!("a window of {ctx} tokens is too small (2048 at least)");
    }
    let server = Server::of(paths, cfg)?;
    let m = server.models(false)?.into_iter().find(|m| m.id == model).with_context(|| format!("there's no model {model}"))?;
    let loaded = m.status.value != "unloaded";
    let running_ctx = m.meta.as_ref().and_then(|v| v["n_ctx"].as_u64());
    if windows(paths).get(model) == Some(&ctx) && (!loaded || running_ctx.is_none_or(|n| ctx == 0 || n == ctx)) {
        return Ok(json!({ "model": model, "ctx": ctx, "changed": false }));
    }
    if loaded {
        server.unload(model)?;
        server.wait_unloaded(model)?;
    }
    remember(paths, model, ctx)?;
    presets::write(paths, cfg, &Records::load(paths)?)?;
    server.models(true)?;
    log(&format!("{model} runs with a window of {} from its next load", if ctx == 0 { "its full size".to_string() } else { format!("{ctx} tokens") }));
    Ok(json!({ "model": model, "ctx": ctx, "changed": true, "unloaded": loaded }))
}

fn log(msg: &str) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    eprintln!("[apollo {secs}] {msg}");
}
