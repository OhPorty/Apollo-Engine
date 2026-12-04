// llama.cpp itself: installed from the project's own release builds (or built here from source), checked before it is
// used, and switched in one step, with earlier builds kept to go back to.

use crate::config::Config;
use crate::paths::Paths;
use crate::util::{download, human_bytes, run_quiet};
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::process::Command;

const RELEASES: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30";

#[derive(Deserialize)]
struct Release {
    tag_name: String,
    assets: Vec<Asset>,
}

#[derive(Deserialize, Clone)]
struct Asset {
    name: String,
    size: u64,
    browser_download_url: String,
    digest: Option<String>,
}

/// What this computer can run, best first.
#[derive(Clone, Debug, PartialEq)]
pub enum Backend {
    /// The CUDA version the driver supports, e.g. (13, 3).
    Cuda(u32, u32),
    Vulkan,
    Cpu,
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Backend::Cuda(a, b) => write!(f, "CUDA (driver supports {a}.{b})"),
            Backend::Vulkan => write!(f, "Vulkan"),
            Backend::Cpu => write!(f, "CPU"),
        }
    }
}

pub fn detect_backend(cfg: &Config) -> Result<Backend> {
    let cuda = || -> Option<Backend> {
        let out = Command::new("nvidia-smi").output().ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        let v = regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)").ok()?.captures(&text)?;
        Some(Backend::Cuda(v[1].parse().ok()?, v[2].parse().ok()?))
    };
    let vulkan = || Path::new("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists();
    Ok(match cfg.engine.backend.as_str() {
        "auto" => cuda().unwrap_or(if vulkan() { Backend::Vulkan } else { Backend::Cpu }),
        "cuda" => cuda().ok_or_else(|| anyhow!("engine.backend is cuda, but nvidia-smi doesn't report a CUDA driver"))?,
        "vulkan" => Backend::Vulkan,
        "cpu" => Backend::Cpu,
        other => bail!("engine.backend must be auto, cuda, vulkan or cpu, not {other:?}"),
    })
}

/// The build in use: its folder and name.
pub fn current(paths: &Paths) -> Option<(PathBuf, String)> {
    let dir = std::fs::canonicalize(paths.current_engine()).ok()?;
    let tag = dir.file_name()?.to_string_lossy().into_owned();
    dir.join("llama-server").exists().then_some((dir, tag))
}

/// How many weight formats (ggml types) the build in use can read: types 0 to this minus 1. From the build's own
/// source (built here) or its release's ggml.h on GitHub, remembered next to the build. None when it can't be found.
pub fn type_count(paths: &Paths) -> Option<u32> {
    let (dir, tag) = current(paths)?;
    let remembered = dir.join("ggml-type-count");
    if let Some(n) = std::fs::read_to_string(&remembered).ok().and_then(|t| t.trim().parse().ok()) {
        return Some(n);
    }
    let base = tag.trim_end_matches("-local");
    let header = std::fs::read_to_string(paths.src.join(base).join("ggml").join("include").join("ggml.h")).ok().or_else(|| {
        let url = format!("https://raw.githubusercontent.com/ggml-org/llama.cpp/{base}/ggml/include/ggml.h");
        crate::util::http().ok()?.get(url).send().ok()?.error_for_status().ok()?.text().ok()
    })?;
    let n: u32 = regex::Regex::new(r"GGML_TYPE_COUNT\s*=\s*(\d+)").ok()?.captures(&header)?[1].parse().ok()?;
    let _ = std::fs::write(&remembered, n.to_string());
    Some(n)
}

pub fn installed(paths: &Paths) -> Result<Vec<String>> {
    let mut tags: Vec<String> = std::fs::read_dir(&paths.engines)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().join("llama-server").exists() && e.file_name() != "current")
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    tags.sort_by_key(|t| std::cmp::Reverse(build_number(t)));
    Ok(tags)
}

fn build_number(tag: &str) -> u64 {
    tag.trim_start_matches('b').split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse().ok()).unwrap_or(0)
}

/// How llama-server is started from a build: the libraries it ships sit next to it.
pub fn server_command(dir: &Path) -> Command {
    let mut c = Command::new(dir.join("llama-server"));
    let lib = std::env::var("LD_LIBRARY_PATH").map(|old| format!("{}:{old}", dir.display())).unwrap_or_else(|_| dir.display().to_string());
    c.env("LD_LIBRARY_PATH", lib);
    c
}

/// The release build for this computer: the newest numbered release, or the one asked for.
fn pick_release(backend: &Backend, wanted: Option<&str>) -> Result<(String, Vec<Asset>)> {
    let releases: Vec<Release> = crate::util::http()?.get(RELEASES).send()?.error_for_status()?.json()?;
    let numbered = releases.into_iter().filter(|r| r.tag_name.starts_with('b') && r.tag_name[1..].chars().all(|c| c.is_ascii_digit()));
    for r in numbered {
        if wanted.is_some_and(|w| w != r.tag_name) {
            continue;
        }
        if let Some(assets) = assets_for(&r, backend) {
            return Ok((r.tag_name, assets));
        }
        if wanted.is_some() {
            bail!("release {} has no build for {backend}", r.tag_name);
        }
    }
    bail!("no release {}with a build for {backend} among the last 30", wanted.map(|w| format!("{w} ")).unwrap_or_default())
}

fn assets_for(r: &Release, backend: &Backend) -> Option<Vec<Asset>> {
    let tag = &r.tag_name;
    let find = |name: &str| r.assets.iter().find(|a| a.name == name).cloned();
    match backend {
        Backend::Cuda(major, minor) => {
            // The newest CUDA build the driver can run, with the CUDA libraries that go with it.
            let re = regex::Regex::new(&format!(r"^llama-{tag}-bin-ubuntu-cuda-(\d+)\.(\d+)-x64\.tar\.gz$")).ok()?;
            let mut builds: Vec<(u32, u32, Asset)> = r
                .assets
                .iter()
                .filter_map(|a| re.captures(&a.name).map(|c| (c[1].parse().unwrap_or(0), c[2].parse().unwrap_or(0), a.clone())))
                .filter(|(a, b, _)| (*a, *b) <= (*major, *minor))
                .collect();
            builds.sort_by_key(|(a, b, _)| std::cmp::Reverse((*a, *b)));
            let (a, b, main) = builds.into_iter().next()?;
            let runtime = find(&format!("cudart-llama-{tag}-bin-ubuntu-cuda-{a}.{b}-x64.tar.gz"))?;
            Some(vec![main, runtime])
        }
        Backend::Vulkan => Some(vec![find(&format!("llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz"))?]),
        Backend::Cpu => Some(vec![find(&format!("llama-{tag}-bin-ubuntu-x64.tar.gz"))?]),
    }
}

/// Install a release build (the newest, or `tag`), check it, and make it the one in use.
pub fn update(paths: &Paths, cfg: &Config, tag: Option<&str>) -> Result<String> {
    let backend = detect_backend(cfg)?;
    println!("Looking for the newest llama.cpp build for {backend}...");
    let (tag, assets) = pick_release(&backend, tag)?;
    if current(paths).is_some_and(|(_, t)| t == tag) {
        println!("{tag} is already in use.");
        return Ok(tag);
    }
    let dest = paths.engines.join(&tag);
    if !dest.join("llama-server").exists() {
        let dl = paths.engines.join(".download");
        std::fs::create_dir_all(&dl)?;
        let part = paths.engines.join(format!(".{tag}.partial"));
        let _ = std::fs::remove_dir_all(&part);
        std::fs::create_dir_all(&part)?;
        for a in &assets {
            let file = dl.join(&a.name);
            println!("Downloading {} ({})", a.name, human_bytes(a.size));
            let want = a.digest.as_deref().and_then(|d| d.strip_prefix("sha256:")).context("GitHub gave no checksum for this file")?;
            download(&a.browser_download_url, &file, Some(a.size), Some(want), None)?;
            unpack(&file, &part)?;
        }
        check(&part, &backend).context("the new build doesn't work here, so it was not put in use")?;
        let _ = std::fs::remove_dir_all(&dest);
        std::fs::rename(&part, &dest)?;
        let _ = std::fs::remove_dir_all(&dl);
    }
    switch(paths, &tag)?;
    prune(paths, cfg.engine.keep)?;
    Ok(tag)
}

/// The archives hold one top folder; its contents go straight into `into`.
fn unpack(file: &Path, into: &Path) -> Result<()> {
    let mut ar = tar::Archive::new(flate2::read::GzDecoder::new(std::fs::File::open(file)?));
    for entry in ar.entries()? {
        let mut e = entry?;
        let path = e.path()?.into_owned();
        let rest: PathBuf = path.components().skip(1).collect();
        if rest.as_os_str().is_empty() || rest.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            continue;
        }
        let out = into.join(&rest);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)?;
        }
        e.unpack(&out)?;
    }
    Ok(())
}

/// A build is only put in use when it starts here and sees the device it was meant for.
fn check(dir: &Path, backend: &Backend) -> Result<()> {
    let version = run_quiet(server_command(dir).arg("--version"))?;
    let devices = run_quiet(server_command(dir).arg("--list-devices"))?;
    let needs = match backend {
        Backend::Cuda(..) => Some("CUDA"),
        Backend::Vulkan => Some("Vulkan"),
        Backend::Cpu => None,
    };
    if let Some(kind) = needs
        && !devices.contains(kind)
    {
        bail!("it doesn't see a {kind} device:\n{devices}");
    }
    println!("Checked: {}", version.lines().find(|l| l.contains("version")).unwrap_or("").trim());
    Ok(())
}

pub fn switch(paths: &Paths, tag: &str) -> Result<()> {
    let target = paths.engines.join(tag);
    if !target.join("llama-server").exists() {
        bail!("{tag} isn't installed; installed are: {}", installed(paths)?.join(", "));
    }
    // A new link, then renamed over the old one: there is never a moment without one.
    let tmp = paths.engines.join(".current.new");
    let _ = std::fs::remove_file(&tmp);
    std::os::unix::fs::symlink(tag, &tmp)?;
    std::fs::rename(&tmp, paths.current_engine())?;
    Ok(())
}

/// Keep the newest builds and the one in use; remove the rest.
fn prune(paths: &Paths, keep: usize) -> Result<()> {
    let cur = current(paths).map(|(_, t)| t);
    let tags = installed(paths)?;
    for t in tags.iter().skip(keep.max(1)) {
        if Some(t) != cur.as_ref() {
            std::fs::remove_dir_all(paths.engines.join(t))?;
            println!("Removed the old build {t}.");
        }
    }
    Ok(())
}

/// Build llama.cpp here, for exactly this GPU: the newest release tag, or the one given.
pub fn build(paths: &Paths, cfg: &Config, tag: Option<&str>) -> Result<String> {
    let backend = detect_backend(cfg)?;
    let tag = match tag {
        Some(t) => t.to_string(),
        None => pick_release(&backend, None)?.0,
    };
    let name = format!("{tag}-local");
    let src = paths.src.join(&tag);
    if !src.join("CMakeLists.txt").exists() {
        std::fs::create_dir_all(&paths.src)?;
        println!("Getting the source of {tag}...");
        let ok = Command::new("git")
            .args(["clone", "--depth", "1", "--branch", &tag, "https://github.com/ggml-org/llama.cpp.git"])
            .arg(&src)
            .status()?;
        if !ok.success() {
            bail!("git clone failed");
        }
    }
    let mut args: Vec<String> = vec![
        "-B".into(), "build".into(), "-DCMAKE_BUILD_TYPE=Release".into(), "-DBUILD_SHARED_LIBS=OFF".into(),
        "-DLLAMA_BUILD_TESTS=OFF".into(), "-DLLAMA_BUILD_EXAMPLES=OFF".into(),
    ];
    match backend {
        Backend::Cuda(..) => {
            args.push("-DGGML_CUDA=ON".into());
            if let Some(cap) = compute_capability() {
                args.push(format!("-DCMAKE_CUDA_ARCHITECTURES={cap}"));
            }
            // nvcc refuses host compilers newer than it knows; pick the newest one it accepts.
            if let Some(host) = cuda_host_compiler() {
                args.push(format!("-DCMAKE_CUDA_HOST_COMPILER={host}"));
            }
        }
        Backend::Vulkan => args.push("-DGGML_VULKAN=ON".into()),
        Backend::Cpu => {}
    }
    println!("Configuring: cmake {}", args.join(" "));
    if !Command::new("cmake").args(&args).current_dir(&src).status()?.success() {
        bail!("cmake configuration failed (see above)");
    }
    let jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).to_string();
    println!("Building llama-server with {jobs} jobs; this takes a while...");
    if !Command::new("cmake").args(["--build", "build", "--target", "llama-server", "-j", &jobs]).current_dir(&src).status()?.success() {
        bail!("the build failed (see above)");
    }
    let part = paths.engines.join(format!(".{name}.partial"));
    let _ = std::fs::remove_dir_all(&part);
    std::fs::create_dir_all(&part)?;
    std::fs::copy(src.join("build/bin/llama-server"), part.join("llama-server"))?;
    check(&part, &backend).context("the new build doesn't work here, so it was not put in use")?;
    let dest = paths.engines.join(&name);
    let _ = std::fs::remove_dir_all(&dest);
    std::fs::rename(&part, &dest)?;
    switch(paths, &name)?;
    prune(paths, cfg.engine.keep)?;
    Ok(name)
}

fn compute_capability() -> Option<String> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output().ok()?;
    let mut caps: Vec<String> = String::from_utf8_lossy(&out.stdout).lines().map(|l| l.trim().replace('.', "")).filter(|l| !l.is_empty()).collect();
    caps.sort();
    caps.dedup();
    (!caps.is_empty()).then(|| caps.join(";"))
}

fn cuda_host_compiler() -> Option<String> {
    let nvcc = String::from_utf8_lossy(&Command::new("nvcc").arg("--version").output().ok()?.stdout).into_owned();
    let v = regex::Regex::new(r"release (\d+)\.(\d+)").ok()?.captures(&nvcc)?;
    let (major, minor): (u32, u32) = (v[1].parse().ok()?, v[2].parse().ok()?);
    // The newest GCC each CUDA release accepts (from NVIDIA's installation guides).
    let max_gcc = match (major, minor) {
        (12, 0..=3) => 12,
        (12, 4..=7) => 13,
        (12, _) => 14,
        (m, _) if m >= 13 => 15,
        _ => 11,
    };
    (6..=max_gcc).rev().map(|v| format!("/usr/bin/g++-{v}")).find(|p| Path::new(p).exists())
}

pub fn remove(paths: &Paths, tag: &str) -> Result<()> {
    if current(paths).is_some_and(|(_, t)| t == tag) {
        bail!("{tag} is the build in use; switch to another one first (apollo engine use <build>)");
    }
    let dir = paths.engines.join(tag);
    if !dir.join("llama-server").exists() {
        bail!("{tag} isn't installed");
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str) -> Asset {
        Asset { name: name.into(), size: 1, browser_download_url: String::new(), digest: None }
    }

    #[test]
    fn picks_the_newest_cuda_build_the_driver_runs_with_its_runtime() {
        let r = Release {
            tag_name: "b1".into(),
            assets: ["llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz", "cudart-llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz", "llama-b1-bin-ubuntu-x64.tar.gz", "llama-b1-bin-ubuntu-vulkan-x64.tar.gz"].map(asset).to_vec(),
        };
        let names = |b| assets_for(&r, &b).map(|a| a.into_iter().map(|a| a.name).collect::<Vec<_>>());
        assert_eq!(names(Backend::Cuda(13, 3)).unwrap(), ["llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz"]);
        assert_eq!(names(Backend::Cuda(13, 6)).unwrap()[0], "llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz");
        assert!(names(Backend::Cuda(12, 4)).is_none());
        assert_eq!(names(Backend::Cpu).unwrap(), ["llama-b1-bin-ubuntu-x64.tar.gz"]);
    }

    #[test]
    fn unpacking_drops_the_top_folder_and_refuses_paths_out_of_it() {
        let dir = std::env::temp_dir().join(format!("apollo-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a.tar.gz");
        {
            let mut b = tar::Builder::new(flate2::write::GzEncoder::new(std::fs::File::create(&file).unwrap(), flate2::Compression::fast()));
            for (path, body) in [("top/llama-server", "x"), ("top/lib/a.so", "y")] {
                let mut h = tar::Header::new_gnu();
                h.set_size(body.len() as u64);
                h.set_mode(0o755);
                h.set_cksum();
                b.append_data(&mut h, path, body.as_bytes()).unwrap();
            }
            b.into_inner().unwrap().finish().unwrap();
        }
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        unpack(&file, &out).unwrap();
        assert_eq!(std::fs::read_to_string(out.join("llama-server")).unwrap(), "x");
        assert_eq!(std::fs::read_to_string(out.join("lib/a.so")).unwrap(), "y");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
