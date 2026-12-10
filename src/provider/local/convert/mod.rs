//! Conversion of a Hugging Face safetensors checkpoint to a GGUF file the
//! engine loads unchanged.
//!
//! A port of the pinned llama.cpp converter (`conversion/*.py` at commit
//! `67107ac34f62882d8b53ea41ad68010ea635b9be`) for the architectures of
//! `model/arch.rs`, in pure Rust:
//!
//! - [`hf`]: the checkpoint's files (`config.json`, tokenizer files, shards),
//!   and their download;
//! - [`safetensors`]: shard headers and positional reads, in row blocks (the
//!   crate forbids `unsafe`, so nothing is memory-mapped);
//! - [`config`]: the `{arch}.*` metadata and generated tensors
//!   (`set_gguf_parameters`, `generate_extra_tensors`);
//! - [`tensors`]: tensor names and values (`modify_tensors`), planned from the
//!   shard headers alone, then streamed and quantized one tensor at a time;
//! - [`vocab`], [`spm`], [`chktxt`]: the tokenizer metadata;
//! - [`gguf_writer`]: the streaming GGUF v3 writer;
//! - [`deepseek41`]: DeepSeek-V4.1, whose FP8 32x32 / FP4 / Engram checkpoint
//!   has its own planner and streaming writers and converts to a split set
//!   (and its DSpark drafter to a `dflash` file); [`engram`] holds the
//!   numpy-compatible hash constants of its Engram layers;
//! - `qwen4`: the tensors and `ple.*` keys Qwen4 adds to the Qwen 3.5 rules.
//!
//! The header (metadata plus every tensor's name, shape and type) is known
//! before any weight is read, so the writer streams. A tensor that needs no
//! rearranging is read in blocks of at most 32 MiB of `f32`, two buffers in
//! flight (one is read ahead while the other is encoded), plus its quantized
//! form. A tensor that is rearranged (the Q/K permutation, the value-head
//! reorder, a transpose) or generated is held whole as `f32`. Peak memory is
//! therefore one tensor at most, never the model. The result is checked
//! before it is renamed into place: the metadata must load through the
//! engine's own `Hparams` and tokenizer readers.

pub(crate) mod arch;
pub(crate) mod chktxt;
pub(crate) mod config;
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) mod deepseek41;
#[cfg(feature = "provider-local-drafters")]
pub(crate) mod dflash;
#[cfg(feature = "provider-local-drafters")]
pub(crate) mod eagle;
#[cfg(feature = "provider-local-deepseek41")]
pub(crate) mod engram;
pub(crate) mod gguf_writer;
pub(crate) mod hf;
#[cfg(test)]
mod oracle;
#[cfg(all(test, feature = "provider-local-drafters"))]
mod oracle_dflash;
#[cfg(all(test, feature = "provider-local-deepseek41"))]
mod oracle_ds41;
#[cfg(test)]
mod oracle_local;
#[cfg(all(test, feature = "provider-local-qwen4"))]
mod oracle_qwen4;
#[cfg(test)]
mod quant_e2e;
pub(crate) mod quantmix;
#[cfg(feature = "provider-local-qwen4")]
mod qwen4;
mod refquant;
pub(crate) mod safetensors;
pub(crate) mod spm;
pub(crate) mod tekken;
pub(crate) mod tensors;
pub(crate) mod vocab;

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::provider::local::gguf::Value;
use sha2::{Digest, Sha256};

use self::arch::ConvArch;
use self::gguf_writer::{Dtype, GgufWriter};
use self::hf::CheckpointDir;
use self::safetensors::Shards;
use self::tensors::Plan;
use super::cache::{self, report};
use super::tokenizer::Tokenizer;
use super::{ConvertConfig, DownloadProgressCallback, EngramQuant, ModelSource, WeightQuant};
use crate::error::CucaError;

/// A [`CucaError::Config`] from a message (shared by every converter module).
fn cfg_err(msg: impl Into<String>) -> CucaError {
    CucaError::Config(msg.into())
}

/// Which model a plan is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// The model itself.
    Main,
    /// A drafter; for a DeepSeek-V4.1 checkpoint, its DSpark stages
    /// (`dflash`).
    Drafter,
}

/// Write buffer of the output file.
const WRITE_BUFFER: usize = 1 << 20;

/// Slack on top of the tensor data for the metadata and the GGUF headers.
const HEADER_SLACK: u64 = 256 << 20;

/// The storage type of an n-gram (Engram) table under `quant`.
fn engram_dtype(quant: EngramQuant) -> Dtype {
    match quant {
        EngramQuant::Q8_0 => Dtype::Q8_0,
        EngramQuant::Q4_0 => Dtype::Q4_0,
        EngramQuant::Bf16 => Dtype::Bf16,
    }
}

/// Free bytes of the volume holding `dir`, if the platform can tell.
fn available_space(dir: &Path) -> Option<u64> {
    fs4::available_space(dir).ok()
}

/// Fail before writing when `dir` (created when missing) cannot hold `need`
/// bytes of the conversion of `what`; a platform that cannot report free
/// space skips the check.
///
/// # Errors
///
/// [`CucaError::Config`] naming the sizes and what to change.
fn preflight(dir: &Path, need: u64, what: &str) -> Result<(), CucaError> {
    std::fs::create_dir_all(dir)?;
    let Some(free) = available_space(dir) else {
        return Ok(());
    };
    check_space(free, need, dir, what)
}

fn check_space(free: u64, need: u64, dir: &Path, what: &str) -> Result<(), CucaError> {
    if free >= need {
        return Ok(());
    }
    let gb = |b: u64| b as f64 / 1e9;
    Err(cfg_err(format!(
        "converting {what} writes {:.1} GB into `{}`, which has {:.1} GB free; free {:.1} GB more, choose another cache directory, or convert with a smaller precision (`ConvertConfig::quant`, `engram_quant: q4_0` halves an Engram or n-gram table)",
        gb(need),
        dir.display(),
        gb(free),
        gb(need - free)
    )))
}

/// Where the converted GGUF of `source` under `convert` lives under `cache_dir`:
/// `<cache>/converted/<repo / as -->/<revision>/model-<quant>.gguf` for a
/// checkpoint, `<cache>/converted/dir-<key>/model-<quant>.gguf` for a
/// directory (the key covers its path, `config.json` and shards). A
/// non-default [`ConvertConfig::engram_quant`] adds `-engram-<name>` to the
/// stem. DeepSeek-V4.1 writes a split set next to this nominal path, see
/// [`converted`].
pub(crate) fn output_path(
    cache_dir: &Path,
    source: &ModelSource,
    convert: ConvertConfig,
) -> Result<PathBuf, CucaError> {
    let engram = if convert.engram_quant == EngramQuant::default() {
        String::new()
    } else {
        format!("-engram-{}", convert.engram_quant.name())
    };
    let file = format!("model-{}{engram}.gguf", convert.quant.name());
    match source {
        ModelSource::Checkpoint { repo, revision } => {
            // Validates the components the way the download cache does.
            cache::cached_path(cache_dir, repo, revision, &file)?;
            Ok(cache_dir
                .join("converted")
                .join(repo.replace('/', "--"))
                .join(revision)
                .join(file))
        }
        ModelSource::Dir(dir) => Ok(cache_dir
            .join("converted")
            .join(format!("dir-{}", dir_key(dir)?))
            .join(file)),
        _ => Err(cfg_err("only a checkpoint source is converted")),
    }
}

/// Mix a file's name, byte length and modification time in seconds into a
/// cache-key hash.
fn hash_file_stamp(hasher: &mut Sha256, name: &str, meta: &std::fs::Metadata) {
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    hasher.update(b"\0");
    hasher.update(name.as_bytes());
    hasher.update(meta.len().to_le_bytes());
    hasher.update(mtime.to_le_bytes());
}

/// The first 16 hex digits of a finished cache-key hash.
fn short_digest(hasher: Sha256) -> String {
    cache::hex(&hasher.finalize()[..8])
}

/// The cache key of a checkpoint directory: SHA-256 over the canonical path of
/// `dir` and, for `config.json` and every `*.safetensors` file in name order,
/// its name, byte length and modification time in seconds.
fn dir_key(dir: &Path) -> Result<String, CucaError> {
    let canonical = dir.canonicalize().map_err(|e| CucaError::Io {
        message: format!(
            "cannot resolve checkpoint directory `{}`: {e}",
            dir.display()
        ),
    })?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(&canonical)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    n == "config.json" || n == hf::PARAMS_FILE || n.ends_with(".safetensors")
                })
        })
        .collect();
    files.sort();
    let mut hasher = Sha256::new();
    hasher.update(canonical.to_string_lossy().as_bytes());
    for file in files {
        let name = file
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        hash_file_stamp(&mut hasher, &name, &std::fs::metadata(&file)?);
    }
    Ok(short_digest(hasher))
}

/// `general.name` for a checkpoint directory: the repository's name for a
/// cached download (`.../Owner--Name/<revision>`), else the directory's.
fn model_name(dir: &Path) -> String {
    let leaf = dir.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let is_revision = leaf.len() == 40 && leaf.bytes().all(|b| b.is_ascii_hexdigit());
    let repo = if is_revision {
        dir.parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .unwrap_or(leaf)
    } else {
        leaf
    };
    repo.rsplit("--").next().unwrap_or(repo).to_string()
}

/// The file to load for the nominal conversion output `out` of a model in
/// `role`, if the conversion finished: `out` itself, or for a DeepSeek-V4.1
/// checkpoint the first part of the split set its backbone converts to
/// (`deepseek41::finished_set`; the first part is renamed into place last,
/// so it marks a complete set) or the file of its DSpark drafter
/// (`deepseek41::drafter_path`).
pub(crate) fn converted(out: &Path, role: Role) -> Option<PathBuf> {
    if out.exists() {
        return Some(out.to_path_buf());
    }
    match role {
        #[cfg(feature = "provider-local-deepseek41")]
        Role::Main => deepseek41::finished_set(out),
        #[cfg(feature = "provider-local-deepseek41")]
        Role::Drafter => Some(deepseek41::drafter_path(out)).filter(|p| p.exists()),
        #[cfg(not(feature = "provider-local-deepseek41"))]
        Role::Main | Role::Drafter => None,
    }
}

/// Convert `checkpoint` to the GGUF file `out` at `quant`: [`convert_set`] for
/// the backbone, without its path.
#[cfg(test)]
pub(crate) fn convert(
    checkpoint: &CheckpointDir,
    out: &Path,
    quant: WeightQuant,
    progress: Option<&DownloadProgressCallback>,
) -> Result<(), CucaError> {
    let config = ConvertConfig {
        quant,
        ..ConvertConfig::default()
    };
    convert_set(checkpoint, out, config, Role::Main, progress).map(|_| ())
}

/// Convert `checkpoint`, in `role`, to the GGUF file `out`, returning the path to
/// load.
///
/// Writes `<out>.partial` and renames it into place under an exclusive
/// `<out>.lock` file (the pattern of the model download), so concurrent
/// loaders convert once and a present `out` is always complete. An existing
/// `out` is left alone. `progress` receives the tensors converted so far in
/// `downloaded_bytes` and the tensor count in `total_bytes`. A DeepSeek-V4.1
/// checkpoint writes a split set (as the `Main` role) or its drafter's file (as
/// the `Drafter` role) next to `out` instead (see `deepseek41`), and reports
/// bytes written and bytes to write; the returned path is the file to load. The
/// role changes nothing for the other architectures.
///
/// # Errors
///
/// [`CucaError::Config`] for an architecture, tensor, rope scaling or
/// tokenizer the converter does not support (a DeepSeek-V4.1 checkpoint
/// without the `provider-local-deepseek41` cargo feature), or a checkpoint the
/// engine could not load after conversion (naming the missing metadata key);
/// [`CucaError::Io`] for file errors.
pub(crate) fn convert_set(
    checkpoint: &CheckpointDir,
    out: &Path,
    convert: ConvertConfig,
    role: Role,
    progress: Option<&DownloadProgressCallback>,
) -> Result<PathBuf, CucaError> {
    #[cfg(not(feature = "provider-local-deepseek41"))]
    let _ = role;
    if arch::is_deepseek41(&checkpoint.config) {
        #[cfg(feature = "provider-local-deepseek41")]
        return match role {
            Role::Main => deepseek41::convert(checkpoint, out, convert, progress),
            Role::Drafter => deepseek41::convert_drafter(checkpoint, out, convert, progress),
        };
        #[cfg(not(feature = "provider-local-deepseek41"))]
        return Err(super::feature_off(
            "converting a DeepSeek-V4.1 checkpoint",
            "provider-local-deepseek41",
        ));
    }
    write_atomically(out, |partial| {
        convert_locked(checkpoint, partial, convert, progress)
    })?;
    Ok(out.to_path_buf())
}

/// Produce the file `out` with `build`, which writes the path it is given.
///
/// Writes `<out>.partial` and renames it into place under an exclusive
/// `<out>.lock` file (the pattern of the model download), so concurrent
/// loaders build once and a present `out` is always complete. An existing
/// `out` is left alone and `build` is not called; a failed build removes the
/// partial file.
pub(crate) fn write_atomically(
    out: &Path,
    build: impl FnOnce(&Path) -> Result<(), CucaError>,
) -> Result<(), CucaError> {
    let _lock = cache::lock_file(out)?;
    // Another loader may have built the file while this one waited.
    if out.exists() {
        return Ok(());
    }
    let partial = cache::with_suffix(out, ".partial");
    let built = build(&partial).and_then(|()| std::fs::rename(&partial, out).map_err(Into::into));
    if built.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    built
}

/// Stream the GGUF file `partial`: the metadata `kv`, then every plan's
/// tensor read from `shards`, stored as [`quantmix::assign`] chooses for
/// `quant` and `info`. `progress` receives the plans written so far and their
/// count. Before anything is written, the volume of `partial` must hold the
/// tensors' bytes ([`preflight`], naming the model by `general.name`).
pub(super) fn write_plans(
    partial: &Path,
    kv: &[(String, Value)],
    plans: &[Plan],
    shards: &Shards,
    (quant, info): (WeightQuant, &quantmix::ModelInfo),
    progress: Option<&DownloadProgressCallback>,
) -> Result<(), CucaError> {
    // llama.cpp's `n_layer_all`: the file's block count.
    let n_layer = kv
        .iter()
        .find(|(k, _)| k.ends_with(".block_count"))
        .and_then(|(_, v)| v.to_u32().ok())
        .map_or(0, |n| n as usize);
    let info = quantmix::ModelInfo { n_layer, ..*info };
    let dtypes = quantmix::assign(plans, quant, &info)?;
    let specs: Vec<_> = plans.iter().zip(dtypes).map(|(p, d)| p.spec(d)).collect();
    let bytes: u64 = specs.iter().map(|s| s.byte_len() as u64).sum();
    let what = kv
        .iter()
        .find(|(k, _)| k == "general.name")
        .and_then(|(_, v)| match v {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        })
        .unwrap_or("the model");
    preflight(
        partial.parent().unwrap_or(Path::new(".")),
        bytes + HEADER_SLACK,
        what,
    )?;
    let file = File::create(partial)?;
    let mut writer = GgufWriter::start(BufWriter::with_capacity(WRITE_BUFFER, file), kv, &specs)?;
    let total = plans.len() as u64;
    report(progress, 0, total);
    for (i, (plan, spec)) in plans.iter().zip(&specs).enumerate() {
        plan.write(shards, spec.dtype, &mut |bytes| writer.write(bytes))?;
        report(progress, i as u64 + 1, total);
    }
    let mut sink = writer.finish()?;
    sink.flush()?;
    sink.get_ref().sync_all()?;
    Ok(())
}

fn convert_locked(
    ck: &CheckpointDir,
    partial: &Path,
    convert: ConvertConfig,
    progress: Option<&DownloadProgressCallback>,
) -> Result<(), CucaError> {
    let quant = convert.quant;
    // A DFlash drafter checkpoint has its own tensor set, no tokenizer and no
    // `ConvArch`: it converts on its own path.
    #[cfg(feature = "provider-local-drafters")]
    if dflash::is_dflash(&ck.config) {
        return dflash::convert(ck, partial, quant, progress);
    }
    let arch = ConvArch::from_config(&ck.config)?;
    arch::check_compiled(arch)?;
    let hp = config::Hp::new(&ck.config)?.with_defaults(arch);
    let shards = Shards::open(&ck.shards)?;
    let n_mtp = if arch.is_qwen_hybrid() {
        tensors::mtp_blocks(&shards)
    } else {
        0
    };
    #[cfg(feature = "provider-local-qwen4")]
    let mut meta = config::build(arch, &hp, &model_name(&ck.dir), quant, n_mtp)?;
    #[cfg(not(feature = "provider-local-qwen4"))]
    let meta = config::build(arch, &hp, &model_name(&ck.dir), quant, n_mtp)?;
    #[cfg(feature = "provider-local-qwen4")]
    if arch == ConvArch::Qwen4Exp {
        meta.kv.extend(qwen4::ple_kv(&hp, &shards)?);
    }
    let vocab = vocab::build(arch, ck, &hp)?;
    // Gemma 3 and 4 drop the embedding rows past the real vocabulary.
    let n_vocab = vocab
        .as_ref()
        .filter(|_| matches!(arch, ConvArch::Gemma3 | ConvArch::Gemma4))
        .map(|v| v.n_vocab);
    let plans = tensors::plan(arch, &hp, &shards, meta.extra, n_vocab)?;

    let mut kv = meta.kv;
    kv.extend(config::sampling_defaults(ck.generation_config.as_ref()));
    if let Some(v) = vocab {
        // A later write of a key replaces an earlier one (the tekken path
        // rewrites `<arch>.vocab_size`).
        for (k, value) in v.kv {
            match kv.iter_mut().find(|(have, _)| *have == k) {
                Some(slot) => slot.1 = value,
                None => kv.push((k, value)),
            }
        }
    }
    let names: HashSet<&str> = plans.iter().map(|p| p.name.as_str()).collect();
    // The engine's own reader validates the metadata it will read.
    config::check(&kv, &|n| names.contains(n))?;
    if !matches!(arch, ConvArch::Gemma4Assistant | ConvArch::Mistral4Eagle) {
        let md: HashMap<String, _> = kv.iter().cloned().collect();
        Tokenizer::from_gguf(&md)
            .map_err(|e| cfg_err(format!("the converted tokenizer does not load: {e}")))?;
    }
    // llama.cpp's `LLM_TYPE_70B`, the one model-size check of its type table.
    let llama_70b = arch == ConvArch::Llama && hp.n_layer()? == 80 && {
        let n_head = hp.n_head()?;
        hp.uint(&["num_key_value_heads", "n_kv_heads"])
            .unwrap_or(n_head)
            != n_head
    };
    let info = quantmix::ModelInfo {
        llama_70b,
        // Qwen4's n-gram table is stored like DeepSeek-V4.1's Engram table.
        table: (arch == ConvArch::Qwen4Exp).then(|| engram_dtype(convert.engram_quant)),
        ..Default::default()
    };
    write_plans(partial, &kv, &plans, &shards, (quant, &info), progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_paths_follow_the_cache_layout() {
        let cache = Path::new("cache");
        let ck = ModelSource::Checkpoint {
            repo: "Qwen/Qwen3-0.6B".into(),
            revision: "abc".into(),
        };
        assert_eq!(
            output_path(cache, &ck, ConvertConfig::default()).unwrap(),
            cache
                .join("converted")
                .join("Qwen--Qwen3-0.6B")
                .join("abc")
                .join("model-q8_0.gguf")
        );
        let bad = ModelSource::Checkpoint {
            repo: "a/b".into(),
            revision: "../x".into(),
        };
        let f16 = ConvertConfig {
            quant: WeightQuant::F16,
            ..ConvertConfig::default()
        };
        assert!(output_path(cache, &bad, f16).is_err());
        assert!(output_path(cache, &ModelSource::File("x".into()), f16).is_err());
        // A non-default Engram storage type is cached beside the default.
        let q4 = ConvertConfig {
            engram_quant: EngramQuant::Q4_0,
            ..ConvertConfig::default()
        };
        assert_eq!(
            output_path(cache, &ck, q4)
                .unwrap()
                .file_name()
                .and_then(|n| n.to_str()),
            Some("model-q8_0-engram-q4_0.gguf")
        );
    }

    #[test]
    fn directory_keys_track_the_files() {
        let dir = safetensors::tests::temp_dir("key");
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("model.safetensors"), b"abc").unwrap();
        std::fs::write(dir.join("tokenizer.json"), "x").unwrap();
        let a = dir_key(&dir).unwrap();
        assert_eq!(a.len(), 16);
        assert_eq!(a, dir_key(&dir).unwrap());
        std::fs::write(dir.join("tokenizer.json"), "yy").unwrap();
        assert_eq!(a, dir_key(&dir).unwrap(), "tokenizer files do not matter");
        std::fs::write(dir.join("model.safetensors"), b"abcd").unwrap();
        assert_ne!(a, dir_key(&dir).unwrap(), "a changed shard does");
        assert!(dir_key(&dir.join("missing")).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn model_names_come_from_the_repository() {
        let rev = "a".repeat(40);
        let dir = Path::new("cache")
            .join("huggingface")
            .join("Qwen--Qwen3-0.6B")
            .join(&rev);
        assert_eq!(model_name(&dir), "Qwen3-0.6B");
        assert_eq!(model_name(Path::new("some/My Model")), "My Model");
    }

    #[test]
    fn too_little_space_is_refused_with_the_sizes() {
        let dir = Path::new("cache");
        assert!(check_space(10, 10, dir, "x").is_ok());
        let e = check_space(100_000_000_000, 298_000_000_000, dir, "DeepSeek-V4.1")
            .unwrap_err()
            .to_string();
        assert!(e.contains("298.0 GB") && e.contains("100.0 GB free"), "{e}");
        assert!(
            e.contains("198.0 GB more") && e.contains("engram_quant"),
            "{e}"
        );
    }

    #[test]
    fn the_free_space_of_the_output_volume_is_read_and_enforced() {
        let dir = safetensors::tests::temp_dir("space");
        let free = available_space(&dir).expect("this platform reports free space");
        assert!(free > 0);
        assert!(preflight(&dir, 1, "a test model").is_ok());
        let e = preflight(&dir, u64::MAX, "a test model")
            .unwrap_err()
            .to_string();
        assert!(e.contains("a test model") && e.contains("GB free"), "{e}");
        // The directory is created when it is missing.
        let nested = dir.join("a").join("b");
        assert!(preflight(&nested, 1, "x").is_ok() && nested.is_dir());
        let _ = std::fs::remove_dir_all(dir);
    }
}
