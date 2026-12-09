// Reading the metadata at the start of a GGUF file (the key/value pairs before the tensors), without loading the model.

use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::io::{BufReader, Read};
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// Arrays are skipped over; only their length is kept.
    Array(u64),
}

impl Value {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }
}

pub fn metadata(path: &Path) -> Result<BTreeMap<String, Value>> {
    let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("{} isn't a GGUF file", path.display());
    }
    let version = u32_(&mut r)?;
    if version < 2 {
        bail!("GGUF version {version} is too old");
    }
    let _tensors = u64_(&mut r)?;
    let count = u64_(&mut r)?;
    let mut out = BTreeMap::new();
    for _ in 0..count {
        let key = string(&mut r)?;
        let kind = u32_(&mut r)?;
        out.insert(key, value(&mut r, kind)?);
    }
    Ok(out)
}

/// The metadata a file's first bytes hold, as far as they go: enough for the model's own keys, which come before its
/// vocabulary.
pub fn metadata_prefix(r: &mut impl Read) -> BTreeMap<String, Value> {
    let mut out = BTreeMap::new();
    let mut read = || -> Result<()> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            bail!("not a GGUF file");
        }
        u32_(r)?;
        u64_(r)?;
        let count = u64_(r)?;
        for _ in 0..count {
            let key = string(r)?;
            let kind = u32_(r)?;
            out.insert(key, value(r, kind)?);
        }
        Ok(())
    };
    let _ = read();
    out
}

/// Renumber a part of a split model in place: its split.no (counted from 0) and split.count, the UINT16 keys at the
/// start of its header. The rest of the file stays as it was.
pub fn set_split(path: &Path, no: u16, count: u16) -> Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    let mut head = Vec::new();
    (&mut f).take(16 << 20).read_to_end(&mut head)?;
    for (key, v) in [("split.no", no), ("split.count", count)] {
        let mut pattern = (key.len() as u64).to_le_bytes().to_vec();
        pattern.extend(key.as_bytes());
        pattern.extend(2u32.to_le_bytes()); // GGUF_TYPE_UINT16
        let Some(at) = head.windows(pattern.len()).position(|w| w == pattern) else { bail!("{} has no {key} to renumber", path.display()) };
        f.seek(SeekFrom::Start((at + pattern.len()) as u64))?;
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

/// A ggml type number as llama.cpp names it (the common ones; others by number).
pub fn type_name(kind: u32) -> String {
    let name = match kind {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        20 => "IQ4_NL",
        23 => "IQ4_XS",
        30 => "BF16",
        _ => return format!("type {kind}"),
    };
    name.to_string()
}

/// Each tensor's name and weight format (its ggml type number), from the start of a GGUF file: the header holds the
/// whole tensor list before any weights, so the first few megabytes are enough.
pub fn tensor_types(r: &mut impl Read) -> Result<Vec<(String, u32)>> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = u32_(r)?;
    if version < 2 {
        bail!("GGUF version {version} is too old");
    }
    let tensors = u64_(r)?;
    let count = u64_(r)?;
    for _ in 0..count {
        let _key = string(r)?;
        let kind = u32_(r)?;
        value(r, kind)?;
    }
    let mut out = Vec::new();
    for _ in 0..tensors {
        let name = string(r)?;
        let dims = u32_(r)?;
        for _ in 0..dims {
            u64_(r)?;
        }
        let kind = u32_(r)?;
        let _offset = u64_(r)?;
        out.push((name, kind));
    }
    Ok(out)
}

fn value(r: &mut impl Read, kind: u32) -> Result<Value> {
    Ok(match kind {
        0 => Value::Int(byte(r)? as i64),
        1 => Value::Int(byte(r)? as i8 as i64),
        2 => Value::Int(u16::from_le_bytes(bytes(r)?) as i64),
        3 => Value::Int(i16::from_le_bytes(bytes(r)?) as i64),
        4 => Value::Int(u32_(r)? as i64),
        5 => Value::Int(i32::from_le_bytes(bytes(r)?) as i64),
        6 => Value::Float(f32::from_le_bytes(bytes(r)?) as f64),
        7 => Value::Bool(byte(r)? != 0),
        8 => Value::Str(string(r)?),
        9 => {
            let inner = u32_(r)?;
            let n = u64_(r)?;
            for _ in 0..n {
                value(r, inner)?;
            }
            Value::Array(n)
        }
        10 => Value::Int(u64_(r)? as i64),
        11 => Value::Int(i64::from_le_bytes(bytes(r)?)),
        12 => Value::Float(f64::from_le_bytes(bytes(r)?)),
        other => bail!("unknown GGUF value type {other}"),
    })
}

fn bytes<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn byte(r: &mut impl Read) -> Result<u8> {
    Ok(bytes::<1>(r)?[0])
}
fn u32_(r: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(r)?))
}
fn u64_(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(r)?))
}
fn string(r: &mut impl Read) -> Result<String> {
    let n = u64_(r)?;
    if n > 1 << 30 {
        bail!("a GGUF string of {n} bytes: the file is damaged");
    }
    let mut b = vec![0u8; n as usize];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_split_part_is_renumbered_in_place() {
        // A header with split.no = 0, split.count = 1 (UINT16) and split.tensors.count, then some data.
        let mut file = b"GGUF".to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(1u64.to_le_bytes());
        file.extend(3u64.to_le_bytes());
        for (k, t, v) in [("split.no", 2u32, 0u64), ("split.count", 2, 1), ("split.tensors.count", 5, 882)] {
            file.extend((k.len() as u64).to_le_bytes());
            file.extend(k.as_bytes());
            file.extend(t.to_le_bytes());
            file.extend(if t == 2 { (v as u16).to_le_bytes().to_vec() } else { (v as u32).to_le_bytes().to_vec() });
        }
        file.extend([7u8; 64]);
        let path = std::env::temp_dir().join(format!("apollo-split-{}.gguf", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        set_split(&path, 1, 2).unwrap();
        let m = metadata(&path).unwrap();
        assert_eq!(m["split.no"], Value::Int(1));
        assert_eq!(m["split.count"], Value::Int(2));
        assert_eq!(m["split.tensors.count"], Value::Int(882));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), file.len() as u64);
        std::fs::remove_file(&path).unwrap();
    }

    use super::*;
    use std::io::Write;

    #[test]
    fn reads_keys_of_every_kind_and_skips_arrays() {
        let mut f = Vec::new();
        f.extend(b"GGUF");
        f.extend(3u32.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.extend(4u64.to_le_bytes());
        let key = |f: &mut Vec<u8>, k: &str| {
            f.extend((k.len() as u64).to_le_bytes());
            f.extend(k.as_bytes());
        };
        key(&mut f, "general.architecture");
        f.extend(8u32.to_le_bytes());
        key(&mut f, "qwen35moe");
        key(&mut f, "tokenizer.ggml.tokens");
        f.extend(9u32.to_le_bytes());
        f.extend(8u32.to_le_bytes());
        f.extend(2u64.to_le_bytes());
        key(&mut f, "a");
        key(&mut f, "bc");
        key(&mut f, "qwen35moe.nextn_predict_layers");
        f.extend(4u32.to_le_bytes());
        f.extend(1u32.to_le_bytes());
        key(&mut f, "general.sampling.temp");
        f.extend(6u32.to_le_bytes());
        f.extend(0.5f32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("apollo-gguf-{}.gguf", std::process::id()));
        std::fs::File::create(&path).unwrap().write_all(&f).unwrap();
        let m = metadata(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(m["general.architecture"], Value::Str("qwen35moe".into()));
        assert_eq!(m["tokenizer.ggml.tokens"], Value::Array(2));
        assert_eq!(m["qwen35moe.nextn_predict_layers"].as_int(), Some(1));
        assert_eq!(m["general.sampling.temp"], Value::Float(0.5));
    }
}
