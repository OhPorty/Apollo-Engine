// Small shared pieces: HTTP, verified downloads, and running a command for its output.

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, Write};
use std::path::Path;
use std::process::Command;
use std::time::{Duration, Instant};

pub fn http() -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .user_agent(concat!("apollo/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(20))
        .timeout(None)
        .build()?)
}

pub fn human_bytes(n: u64) -> String {
    let n = n as f64;
    if n >= 1e9 {
        format!("{:.2} GB", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.0} MB", n / 1e6)
    } else {
        format!("{:.0} KB", n / 1e3)
    }
}

/// Download to `dest`, resuming a partial file, and check it against the expected size and SHA-256.
pub fn download(url: &str, dest: &Path, size: Option<u64>, sha256: Option<&str>, token: Option<&str>) -> Result<()> {
    let part = dest.with_extension("part");
    let mut file = std::fs::OpenOptions::new().create(true).append(true).read(true).open(&part)?;
    let mut have = file.metadata()?.len();
    if size.is_some_and(|s| have > s) {
        file.set_len(0)?;
        have = 0;
    }
    if size != Some(have) {
        let mut req = http()?.get(url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        if let Some(t) = token {
            req = req.bearer_auth(t);
        }
        let mut resp = req.send()?.error_for_status().with_context(|| format!("downloading {url}"))?;
        if have > 0 && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
            // The server sent the whole file again.
            file.set_len(0)?;
            have = 0;
        }
        let total = size.or_else(|| resp.content_length().map(|l| l + have));
        let mut buf = vec![0u8; 1 << 20];
        let mut last = Instant::now();
        loop {
            let n = resp.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            have += n as u64;
            if last.elapsed() > Duration::from_millis(500) {
                last = Instant::now();
                progress(have, total);
            }
        }
        progress(have, total);
        eprintln!();
    }
    if let Some(s) = size
        && have != s
    {
        bail!("{} is {} bytes, {} were expected", part.display(), have, s);
    }
    if let Some(want) = sha256 {
        file.rewind()?;
        let mut h = Sha256::new();
        std::io::copy(&mut file, &mut h)?;
        let got = format!("{:x}", h.finalize());
        if !got.eq_ignore_ascii_case(want) {
            std::fs::remove_file(&part)?;
            bail!("the checksum of {} doesn't match (got {got}, expected {want}); the file was removed", dest.display());
        }
    }
    std::fs::rename(&part, dest)?;
    Ok(())
}

pub fn progress(done: u64, total: Option<u64>) {
    match total {
        Some(t) if t > 0 => eprint!("\r  {:>5.1}%  {} of {}   ", done as f64 * 100.0 / t as f64, human_bytes(done), human_bytes(t)),
        _ => eprint!("\r  {}   ", human_bytes(done)),
    }
    let _ = std::io::stderr().flush();
}

/// Run a command and give its output (stdout and stderr together); an error when it fails.
pub fn run_quiet(cmd: &mut Command) -> Result<String> {
    let out = cmd.output().with_context(|| format!("can't run {:?}", cmd.get_program()))?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        bail!("{:?} failed: {}", cmd.get_program(), text.trim());
    }
    Ok(text)
}
