//! Filesystem publication and process-level storage conventions.
//!
//! Temporary siblings keep replacement writes on the destination filesystem.
//! Durable publication syncs file contents before replacing directory entries.

use serde::Serialize;
use std::env;

use std::error::Error;
#[cfg(unix)]
use std::fs::File;
use std::path;

use std::result;
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

type Result<T> = result::Result<T, Box<dyn Error>>;
fn stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// Write and sync a temporary sibling, then replace the destination and sync its directory. The parent must exist.
pub fn atomic_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let temporary = path.with_extension(format!("{}.partial", stamp()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    if let Err(error) = replace_file(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    sync_directory(path.parent().unwrap_or(Path::new(".")))?;
    Ok(())
}

/// Serialize pretty RON and publish it through atomic_bytes; the parent directory must exist.
pub fn atomic_ron(path: &Path, value: &impl Serialize) -> Result<()> {
    atomic_bytes(
        path,
        ron::ser::to_string_pretty(value, Default::default())?.as_bytes(),
    )?;
    Ok(())
}
/// Resolve an output to an absolute normalized path, canonicalizing existing ancestors even when the final file is absent.
pub fn resolve_destination(path: &Path) -> io::Result<PathBuf> {
    let absolute = path::absolute(path)?;
    let mut normalized = PathBuf::new();
    for part in absolute.components() {
        match part {
            path::Component::ParentDir => {
                normalized.pop();
            }
            path::Component::CurDir => {}
            other => normalized.push(other.as_os_str()),
        }
    }
    if normalized.exists() {
        return fs::canonicalize(normalized);
    }
    let name = normalized
        .file_name()
        .ok_or_else(|| invalid("invalid output path"))?
        .to_owned();
    Ok(resolve_destination(
        normalized
            .parent()
            .ok_or_else(|| invalid("invalid output parent"))?,
    )?
    .join(name))
}

/// Persistent application workspace, independent of the executable and launch directory.
pub fn data_dir() -> io::Result<PathBuf> {
    if let Some(path) = env::var_os("TURNET_DATA_DIR").filter(|p| !p.is_empty()) {
        let path = PathBuf::from(path);
        if !path.is_absolute() {
            return Err(invalid("TURNET_DATA_DIR must be an absolute path"));
        }
        return Ok(path);
    }
    #[cfg(windows)]
    {
        let root = env::var_os("APPDATA")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                env::var_os("USERPROFILE").map(|p| PathBuf::from(p).join("AppData/Roaming"))
            })
            .ok_or_else(|| invalid("Cannot find APPDATA; set TURNET_DATA_DIR"))?;
        if !root.is_absolute() {
            return Err(invalid(
                "Application-data path must be absolute; set TURNET_DATA_DIR",
            ));
        }
        return Ok(root.join("Turnet"));
    }
    #[cfg(target_os = "macos")]
    {
        let home =
            env::var_os("HOME").ok_or_else(|| invalid("Cannot find HOME; set TURNET_DATA_DIR"))?;
        let home = PathBuf::from(home);
        if !home.is_absolute() {
            return Err(invalid("HOME must be absolute; set TURNET_DATA_DIR"));
        }
        return Ok(home.join("Library/Application Support/Turnet"));
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        if let Some(path) = env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
        {
            return Ok(path.join("turnet"));
        }
        let home =
            env::var_os("HOME").ok_or_else(|| invalid("Cannot find HOME; set TURNET_DATA_DIR"))?;
        let home = PathBuf::from(home);
        if !home.is_absolute() {
            return Err(invalid("HOME must be absolute; set TURNET_DATA_DIR"));
        }
        Ok(home.join(".local/share/turnet"))
    }
}

/// Sync directory entries after publication on supported platforms; otherwise leave them unchanged.
pub fn sync_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

#[cfg(not(windows))]
fn replace_file(source: &Path, target: &Path) -> io::Result<()> {
    fs::rename(source, target)
}

#[cfg(windows)]
fn replace_file(source: &Path, target: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(source: *const u16, target: *const u16, flags: u32) -> i32;
    }
    let source = source
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    let target = target
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    // REPLACE_EXISTING | WRITE_THROUGH; both strings remain live and NUL terminated.
    if unsafe { MoveFileExW(source.as_ptr(), target.as_ptr(), 0x1 | 0x8) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

// Only local references move with the workspace. External imports retain their location.
fn workspace_root(base: &Path) -> Option<&Path> {
    base.ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == ".turnet"))
}

pub fn stored_path(base: &Path, path: &Path) -> PathBuf {
    let Some(root) = workspace_root(base) else {
        return path.to_owned();
    };
    if !path.starts_with(root) {
        return path.to_owned();
    }
    let common = base.ancestors().find(|p| path.starts_with(p)).unwrap();
    let mut relative: PathBuf = base
        .strip_prefix(common)
        .unwrap()
        .components()
        .map(|_| "..")
        .collect();
    relative.push(path.strip_prefix(common).unwrap());
    if relative.as_os_str().is_empty() {
        relative.push(".");
    }
    relative
}

pub fn resolved_path(base: &Path, path: &Path) -> PathBuf {
    if path.as_os_str().is_empty() {
        return PathBuf::new();
    }
    if path.is_absolute() {
        return path.to_owned();
    }
    let mut result = base.to_owned();
    for component in path.components() {
        match component {
            path::Component::CurDir => {}
            path::Component::ParentDir => {
                result.pop();
            }
            other => result.push(other),
        }
    }
    result
}
