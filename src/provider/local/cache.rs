//! The model cache: where it lives, how a Hugging Face file maps into it,
//! and the lock, digest and progress helpers shared by download and convert.

use std::ffi::OsString;
#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
use super::{DownloadProgress, DownloadProgressCallback};
use crate::error::CucaError;

/// A non-empty env value, if set.
fn env_nonempty(env: &dyn Fn(&str) -> Option<OsString>, key: &str) -> Option<OsString> {
    env(key).filter(|v| !v.is_empty())
}

/// Resolve the model cache root: `explicit`
/// ([`LocalModelConfig::cache_dir`](super::LocalModelConfig::cache_dir)),
/// else [`platform_cache_dir`] over the process environment.
pub(crate) fn resolve_cache_dir(explicit: Option<&Path>) -> Result<PathBuf, CucaError> {
    match explicit {
        Some(dir) => Ok(dir.to_path_buf()),
        None => platform_cache_dir(&|key| std::env::var_os(key)),
    }
}

/// The platform's cache directory, as the operating system publishes it: on
/// Windows `%LOCALAPPDATA%\cuca`, else `%USERPROFILE%\AppData\Local\cuca`; on
/// macOS `$HOME/Library/Caches/cuca`; elsewhere `$XDG_CACHE_HOME/cuca`, else
/// `$HOME/.cache/cuca`. Empty values count as unset. `env` reads the
/// variables, so tests can inject a fake environment.
fn platform_cache_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Result<PathBuf, CucaError> {
    let platform = if cfg!(windows) {
        env_nonempty(env, "LOCALAPPDATA")
            .map(|d| PathBuf::from(d).join("cuca"))
            .or_else(|| {
                env_nonempty(env, "USERPROFILE")
                    .map(|d| PathBuf::from(d).join("AppData").join("Local").join("cuca"))
            })
    } else if cfg!(target_os = "macos") {
        env_nonempty(env, "HOME")
            .map(|d| PathBuf::from(d).join("Library").join("Caches").join("cuca"))
    } else {
        env_nonempty(env, "XDG_CACHE_HOME")
            .map(|d| PathBuf::from(d).join("cuca"))
            .or_else(|| {
                env_nonempty(env, "HOME").map(|d| PathBuf::from(d).join(".cache").join("cuca"))
            })
    };
    platform.ok_or_else(|| {
        CucaError::Config(
            "cannot resolve a model cache directory; set LocalModelConfig::cache_dir".into(),
        )
    })
}

/// Validate one repository path component (`repo`, `revision` or `file`).
fn check_component(label: &str, value: &str) -> Result<(), CucaError> {
    let bad = value.is_empty()
        || value.contains('\\')
        || value.starts_with('/')
        || value.split('/').any(|segment| {
            segment.is_empty() || segment == "." || segment == ".." || segment.contains(':')
        });
    if bad {
        return Err(CucaError::Config(format!(
            "invalid model {label} `{value}`: it must be a relative `/`-separated path of plain segments"
        )));
    }
    Ok(())
}

/// Cache location of a repository file:
/// `<cache>/huggingface/<repo with '/' as "--">/<revision>/<file>`.
///
/// Fails with [`CucaError::Config`] when `repo`, `revision` or `file` is empty,
/// has an empty, `.`, `..` or `:`-containing segment, contains a backslash, or
/// starts with `/`.
pub(crate) fn cached_path(
    cache_dir: &Path,
    repo: &str,
    revision: &str,
    file: &str,
) -> Result<PathBuf, CucaError> {
    check_component("repo", repo)?;
    check_component("revision", revision)?;
    check_component("file", file)?;
    let mut path = cache_dir
        .join("huggingface")
        .join(repo.replace('/', "--"))
        .join(revision);
    for segment in file.split('/') {
        path.push(segment);
    }
    Ok(path)
}

/// `path` with `suffix` appended to its file name (`.partial`, `.lock`).
#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
pub(crate) fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// An exclusive `<target>.lock` file, released on drop.
///
/// The empty lock file is left in place: deleting it after unlock would race
/// with a process still blocked on it.
#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
pub(crate) struct FileLock {
    _file: File,
}

/// Take the exclusive `<target>.lock` file (creating `target`'s directory and
/// the lock file), waiting for another loader that holds it.
#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
pub(crate) fn lock_file(target: &Path) -> Result<FileLock, CucaError> {
    let parent = target.parent().ok_or_else(|| {
        CucaError::Config(format!("`{}` has no parent directory", target.display()))
    })?;
    std::fs::create_dir_all(parent)?;
    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(with_suffix(target, ".lock"))?;
    file.lock()?;
    Ok(FileLock { _file: file })
}

/// Lowercase hex of `bytes`.
#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Report progress when a callback is installed; `total` is a byte count or
/// `None` while unknown.
#[cfg(any(
    feature = "provider-local-download",
    feature = "provider-local-convert"
))]
pub(crate) fn report(
    progress: Option<&DownloadProgressCallback>,
    downloaded: u64,
    total: impl Into<Option<u64>>,
) {
    if let Some(cb) = progress {
        (cb.0)(DownloadProgress {
            downloaded_bytes: downloaded,
            total_bytes: total.into(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |key| {
            pairs
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| OsString::from(v))
        }
    }

    #[test]
    fn explicit_cache_dir_wins() {
        let dir = resolve_cache_dir(Some(Path::new("/explicit"))).expect("resolves");
        assert_eq!(dir, PathBuf::from("/explicit"));
    }

    #[test]
    fn platform_directory_precedence() {
        if cfg!(windows) {
            let env = fake_env(&[("LOCALAPPDATA", "C:/Local"), ("USERPROFILE", "C:/Users/u")]);
            assert_eq!(
                platform_cache_dir(&env).expect("resolves"),
                PathBuf::from("C:/Local").join("cuca")
            );
            let env = fake_env(&[("USERPROFILE", "C:/Users/u")]);
            assert_eq!(
                platform_cache_dir(&env).expect("resolves"),
                PathBuf::from("C:/Users/u")
                    .join("AppData")
                    .join("Local")
                    .join("cuca")
            );
        } else if cfg!(target_os = "macos") {
            let env = fake_env(&[("HOME", "/Users/u"), ("XDG_CACHE_HOME", "/xdg")]);
            assert_eq!(
                platform_cache_dir(&env).expect("resolves"),
                PathBuf::from("/Users/u")
                    .join("Library")
                    .join("Caches")
                    .join("cuca")
            );
        } else {
            let env = fake_env(&[("XDG_CACHE_HOME", "/xdg"), ("HOME", "/home/u")]);
            assert_eq!(
                platform_cache_dir(&env).expect("resolves"),
                PathBuf::from("/xdg").join("cuca")
            );
            let env = fake_env(&[("HOME", "/home/u")]);
            assert_eq!(
                platform_cache_dir(&env).expect("resolves"),
                PathBuf::from("/home/u").join(".cache").join("cuca")
            );
        }
    }

    #[test]
    fn unresolvable_cache_dir_is_a_config_error() {
        let env = fake_env(&[("HOME", ""), ("LOCALAPPDATA", "")]);
        let err = platform_cache_dir(&env).expect_err("nothing to resolve from");
        assert!(matches!(&err, CucaError::Config(m) if m.contains("cache_dir")));
    }

    #[test]
    fn cached_path_layout() {
        let path = cached_path(Path::new("cache"), "org/model", "abc123", "dir/model.gguf")
            .expect("valid components");
        let expected: PathBuf = [
            "cache",
            "huggingface",
            "org--model",
            "abc123",
            "dir",
            "model.gguf",
        ]
        .iter()
        .collect();
        assert_eq!(path, expected);
    }

    #[test]
    fn cached_path_rejects_traversal_and_bad_components() {
        let cache = Path::new("cache");
        let bad = [
            ("", "rev", "f.gguf"),
            ("org/m", "", "f.gguf"),
            ("org/m", "rev", ""),
            ("../m", "rev", "f.gguf"),
            ("org/m", "..", "f.gguf"),
            ("org/m", "rev", "../f.gguf"),
            ("org/m", "rev", "a/../../f.gguf"),
            ("org/m", "rev", "a\\b.gguf"),
            ("org\\m", "rev", "f.gguf"),
            ("org/m", "rev", "/abs.gguf"),
            ("org/m", "rev", "a//b.gguf"),
            ("org/m", "rev", "C:evil.gguf"),
        ];
        for (repo, rev, file) in bad {
            assert!(
                matches!(
                    cached_path(cache, repo, rev, file),
                    Err(CucaError::Config(_))
                ),
                "should reject ({repo:?}, {rev:?}, {file:?})"
            );
        }
    }
}
