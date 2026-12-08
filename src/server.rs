// Talking to the running llama-server router: which models there are and in what state, loading, unloading,
// downloading and deleting them. Everything here is llama-server's own API; Apollo adds nothing in between.

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::BufRead;
use std::time::Duration;

pub struct Server {
    base: String,
    http: reqwest::blocking::Client,
    /// Sent with every request while the server needs a key (it listens beyond this computer).
    key: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub status: Status,
    #[serde(default)]
    pub sidecars: Vec<String>,
    pub path: Option<String>,
    #[serde(default)]
    pub architecture: Option<Value>,
    pub context_length: Option<u64>,
    /// While loaded: llama-server's facts about it (n_ctx, the window it runs with, among them).
    #[serde(default)]
    pub meta: Option<Value>,
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct Status {
    #[serde(default)]
    pub value: String,
    #[serde(default)]
    pub failed: bool,
}

impl Server {
    pub fn new(base: &str) -> Result<Self> {
        Ok(Server { base: base.trim_end_matches('/').to_string(), http: crate::util::http()?, key: None })
    }

    /// The server Apollo runs, as its settings say: its address, and its key when it needs one.
    pub fn of(paths: &crate::paths::Paths, cfg: &crate::config::Config) -> Result<Self> {
        Ok(Server { key: cfg.api_key(paths)?, ..Server::new(&cfg.base_url())? })
    }

    /// A request with the key, when there is one.
    fn request(&self, method: reqwest::Method, url: String) -> reqwest::blocking::RequestBuilder {
        let r = self.http.request(method, url);
        if let Some(k) = &self.key { r.bearer_auth(k) } else { r }
    }

    pub fn healthy(&self) -> bool {
        self.request(reqwest::Method::GET, format!("{}/health", self.base)).timeout(Duration::from_secs(2)).send().is_ok_and(|r| r.status().is_success())
    }

    /// `reload` makes the router read its model sources and presets again.
    pub fn models(&self, reload: bool) -> Result<Vec<Model>> {
        #[derive(Deserialize)]
        struct List {
            data: Vec<Model>,
        }
        let url = format!("{}/models{}", self.base, if reload { "?reload=1" } else { "" });
        let list: List = self.request(reqwest::Method::GET, url).timeout(Duration::from_secs(30)).send()?.error_for_status()?.json()?;
        Ok(list.data)
    }

    pub fn unload(&self, model: &str) -> Result<()> {
        self.post("/models/unload", json!({ "model": model }))
    }

    /// Wait until the model is ready to answer, or its load has failed.
    pub fn wait_loaded(&self, model: &str) -> Result<()> {
        loop {
            let m = self.models(false)?.into_iter().find(|m| m.id == model);
            match m.as_ref().map(|m| (m.status.value.as_str(), m.status.failed)) {
                Some(("loaded", _)) => return Ok(()),
                Some(("unloaded", true)) => bail!("{model} failed to load; the server's log says why"),
                None => bail!("the server no longer lists {model}"),
                _ => std::thread::sleep(Duration::from_millis(300)),
            }
        }
    }

    /// Wait until the model's process has ended (an unload takes a moment).
    pub fn wait_unloaded(&self, model: &str) -> Result<()> {
        for _ in 0..100 {
            if self.models(false)?.iter().all(|m| m.id != model || m.status.value == "unloaded") {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        bail!("{model} is still unloading after 20 seconds")
    }

    pub fn load(&self, model: &str) -> Result<()> {
        self.post("/models/load", json!({ "model": model }))
    }

    pub fn delete(&self, model: &str) -> Result<()> {
        let r = self.request(reqwest::Method::DELETE, format!("{}/models", self.base)).query(&[("model", model)]).send()?;
        check(r)
    }

    fn post(&self, path: &str, body: Value) -> Result<()> {
        let r = self.request(reqwest::Method::POST, format!("{}{path}", self.base)).json(&body).timeout(Duration::from_secs(600)).send()?;
        check(r)
    }

    /// Download a model (and its sidecars, such as the vision projector), showing progress until it is done.
    pub fn download(&self, model: &str, sidecars: &[&str]) -> Result<()> {
        // Listen first, so no event is missed.
        let events = self.request(reqwest::Method::GET, format!("{}/models/sse", self.base)).send()?.error_for_status()?;
        self.post("/models", json!({ "model": model, "sidecars": sidecars })).context("the server didn't start the download")?;
        let mut last_line = String::new();
        for line in std::io::BufReader::new(events).lines() {
            let line = line?;
            let Some(data) = line.strip_prefix("data:") else { continue };
            let Ok(ev) = serde_json::from_str::<Value>(data.trim()) else { continue };
            if ev["model"].as_str() != Some(model) {
                continue;
            }
            match ev["event"].as_str().unwrap_or("") {
                "download_progress" => {
                    let (mut done, mut total) = (0u64, 0u64);
                    if let Some(files) = ev["data"]["progress"].as_object() {
                        for f in files.values() {
                            done += f["done"].as_u64().unwrap_or(0);
                            total += f["total"].as_u64().unwrap_or(0);
                        }
                        let names: Vec<&str> = files.keys().map(|u| u.rsplit('/').next().unwrap_or(u)).collect();
                        let now = names.join(", ");
                        if now != last_line {
                            eprintln!("\r  files: {now}");
                            last_line = now;
                        }
                    }
                    if total > 0 {
                        crate::util::progress(done, Some(total));
                    }
                }
                "download_finished" => {
                    eprintln!();
                    return Ok(());
                }
                "download_failed" => {
                    eprintln!();
                    bail!("the download failed: {}", ev["data"]);
                }
                _ => {}
            }
        }
        bail!("the server closed the connection before the download finished")
    }
}

fn check(r: reqwest::blocking::Response) -> Result<()> {
    if r.status().is_success() {
        return Ok(());
    }
    let status = r.status();
    let body: Value = r.json().unwrap_or(Value::Null);
    let msg = body["error"]["message"].as_str().map(str::to_string).unwrap_or_else(|| body.to_string());
    bail!("{status}: {msg}")
}
