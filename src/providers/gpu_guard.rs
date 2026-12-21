//! Fail-closed GPU/UMA exclusivity guard and zero-waste node sleep/wake state machine.
//!
//! Two cooperating subsystems protect unified-memory and single-GPU hosts from catastrophic
//! driver wedges and idle memory waste:
//!
//! 1. **Fail-Closed GPU/UMA Exclusivity Guard** ([`acquire_gpu_lock`], [`probe_gpu_guard`],
//!    [`scan_gpu_processes`]):
//!    - Scans active host processes for heavy GPU inference engines (default: `llama-server`,
//!      `ollama`, `vllm`, `sglang`), catching **both** live processes and kernel-exiting (`?E`)
//!      or zombie (`Z`) processes rendered as `(llama-server)` by `ps` (which `pgrep -x` misses).
//!    - Acquires a non-blocking advisory `flock(LOCK_EX | LOCK_NB)` on a configurable lock file
//!      (default: `<temp_dir>/tachibana-gpu-metal.lock`) and returns an RAII [`GpuLockHandle`]
//!      that clears its holder record and releases the lock on [`Drop`].
//!    - Supports an explicit escape hatch via `TACHIBANA_ALLOW_CONCURRENT_GPU=1` or
//!      [`GpuGuardConfig::allow_concurrent`], recorded verbatim in [`GpuGuardStatus`].
//!
//! 2. **Zero-Waste Node Sleep/Wake & Passive-Probe Lifecycle** ([`NodeLifecycle`],
//!    [`NodePowerState`], [`SleepWakePolicy`]):
//!    - Keeps idle nodes at `0 B` RAM/GPU (`Cold` / `Sleeping`).
//!    - Guarantees passive probes (`/health`, `/v1/models`) never wake a `Cold` or `Sleeping`
//!      node.
//!    - Walks idle nodes gracefully through `Warm` → `ResidencyYielded` (preserving KV cache)
//!      → `Checkpointing` → `Cold` only when `active_reqs == 0`.
//!    - Refuses explicit sleep requests mid-turn with [`SleepError::Busy`].

use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::fs::File;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

/// Environment variable enabling concurrent GPU usage without exclusivity enforcement.
pub const ENV_ALLOW_CONCURRENT_GPU: &str = "TACHIBANA_ALLOW_CONCURRENT_GPU";

/// Default advisory lock filename inside `std::env::temp_dir()`.
pub const DEFAULT_LOCK_FILENAME: &str = "tachibana-gpu-metal.lock";

/// Default heavy GPU engine process names watched by the exclusivity scanner.
pub const DEFAULT_WATCHED_PROCESSES: &[&str] = &["llama-server", "ollama", "vllm", "sglang"];

/// Maximum bytes read from an existing lock file when formatting contention diagnostics.
const MAX_LOCK_READ_BYTES: usize = 512;

#[cfg(unix)]
mod sys_flock {
    use std::ffi::c_int;
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::os::unix::io::AsRawFd;
    use std::path::Path;

    pub const LOCK_EX: c_int = 2;
    pub const LOCK_NB: c_int = 4;
    pub const LOCK_UN: c_int = 8;

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub const O_NOFOLLOW: c_int = 0x0100;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub const O_CLOEXEC: c_int = 0x1000000;

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k"
        )
    ))]
    pub const O_NOFOLLOW: c_int = 0x8000;
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k"
        ))
    ))]
    pub const O_NOFOLLOW: c_int = 0x20000;
    #[cfg(target_os = "linux")]
    pub const O_CLOEXEC: c_int = 0x80000;

    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    pub const O_NOFOLLOW: c_int = 0;
    #[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux")))]
    pub const O_CLOEXEC: c_int = 0;

    extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
        fn geteuid() -> u32;
    }

    pub fn current_euid() -> u32 {
        // SAFETY: `geteuid()` is a standard POSIX syscall with no pointer arguments or failure modes.
        unsafe { geteuid() }
    }

    /// Safely open a lock file without following symlinks (`O_NOFOLLOW | O_CLOEXEC`) and verify
    /// that the opened descriptor refers to a regular file owned by the current effective UID
    /// (when opened for writing) before any flock/truncation/write occurs.
    pub fn open_lock_file_nofollow(path: &Path, writable: bool) -> io::Result<File> {
        let mut opts = OpenOptions::new();
        opts.read(true);
        if writable {
            opts.write(true).create(true).truncate(false).mode(0o600);
        }
        let flags = O_NOFOLLOW | O_CLOEXEC;
        if flags != 0 {
            opts.custom_flags(flags);
        }
        let file = opts.open(path)?;
        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "lock path is not a regular file",
            ));
        }
        if writable {
            let euid = current_euid();
            if meta.uid() != euid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "lock file is owned by uid {} instead of current effective uid {euid}",
                        meta.uid()
                    ),
                ));
            }
        }
        Ok(file)
    }

    /// Attempt a non-blocking exclusive advisory lock on `file`, retrying on `EINTR`.
    pub fn try_lock_exclusive(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }

    /// Release an advisory lock on `file`, retrying on `EINTR`.
    pub fn unlock(file: &File) -> io::Result<()> {
        loop {
            // SAFETY: `file.as_raw_fd()` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
}

/// Process-local lock registry placed in front of `flock` so concurrent lock attempts within
/// the same process fail closed cleanly even across separate open file descriptions.
fn process_local_locks() -> &'static Mutex<HashSet<PathBuf>> {
    static LOCKS: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Normalize a lock path to a stable canonical key for the process-local lock table.
fn canonical_lock_key(path: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return canon;
    }
    if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name()) {
        if !parent.as_os_str().is_empty() {
            if let Ok(canon_parent) = std::fs::canonicalize(parent) {
                return canon_parent.join(file_name);
            }
        }
    }
    path.to_path_buf()
}

/// RAII rollback guard for a process-local lock reservation until transferred to [`GpuLockHandle`].
struct LocalLockReservation {
    key: Option<PathBuf>,
}

impl LocalLockReservation {
    fn try_acquire(key: PathBuf) -> Result<Self, ()> {
        let mut held = process_local_locks()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if held.insert(key.clone()) {
            Ok(Self { key: Some(key) })
        } else {
            Err(())
        }
    }

    fn take_key(mut self) -> Option<PathBuf> {
        self.key.take()
    }
}

impl Drop for LocalLockReservation {
    fn drop(&mut self) {
        if let Some(key) = self.key.take() {
            let mut held = process_local_locks()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            held.remove(&key);
        }
    }
}

// ---- Live + kernel-exiting (?E) process scanner --------------------------------------------

/// A conflicting heavy GPU process discovered on the host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuProcess {
    /// OS process identifier.
    pub pid: u32,
    /// Raw scheduler state string reported by `ps` or `/proc` (e.g. `"S"`, `"?E"`, `"UE"`, `"Z"`).
    pub state: String,
    /// Raw command / comm token reported by the OS (e.g. `"/opt/bin/llama-server"` or `"(llama-server)"`).
    pub command: String,
    /// Canonical engine name from the watch list that matched this process.
    pub matched_engine: String,
    /// True when the process is in a kernel-exiting (`E`, e.g. macOS `P_WEXIT` `?E` driver wedge),
    /// zombie (`Z`), or dead (`X`) state.
    pub is_kernel_zombie: bool,
}

impl fmt::Display for GpuProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_kernel_zombie {
            write!(
                f,
                "pid={} ({}, state={} [kernel-zombie])",
                self.pid, self.command, self.state
            )
        } else {
            write!(
                f,
                "pid={} ({}, state={})",
                self.pid, self.command, self.state
            )
        }
    }
}

/// Returns true if a `ps` or `/proc` state string represents a kernel-exiting (`E`),
/// zombie (`Z`), or dead (`X`) process.
fn is_zombie_or_exiting_state(state: &str) -> bool {
    state.chars().any(|c| matches!(c, 'E' | 'Z' | 'X'))
}

/// Normalize a `comm` field from `ps` or `/proc`:
/// - Unwraps enclosing parentheses such as `(llama-server)` used for kernel-exiting/zombie tasks.
/// - Extracts the final path component when a full executable path is reported.
fn extract_comm_basename(raw_comm: &str) -> &str {
    let trimmed = raw_comm.trim();
    let unwrapped = if trimmed.len() >= 2 && trimmed.starts_with('(') && trimmed.ends_with(')') {
        trimmed[1..trimmed.len() - 1].trim()
    } else {
        trimmed
    };
    unwrapped
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(unwrapped)
        .trim()
}

/// Pure parser for `ps -Ao pid=,state=,comm=` output, excluding the current process PID.
///
/// Matches both live binaries (e.g. `llama-server`, `/usr/local/bin/llama-server`) and
/// kernel-exiting / zombie entries rendered with parentheses (e.g. `(llama-server)` with state
/// `?E`, `UE`, or `Z`), flagging `is_kernel_zombie = true`.
pub fn parse_ps_output(output: &str, watched: &[&str]) -> Vec<GpuProcess> {
    parse_ps_output_excluding(output, watched, Some(std::process::id()))
}

/// Pure parser variant accepting an explicit `self_pid` to ignore (useful for deterministic tests).
pub fn parse_ps_output_excluding(
    output: &str,
    watched: &[&str],
    self_pid: Option<u32>,
) -> Vec<GpuProcess> {
    if watched.is_empty() {
        return Vec::new();
    }

    let mut matches = Vec::new();
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Token 1: PID
        let Some((pid_str, after_pid)) = split_first_token(trimmed) else {
            continue;
        };
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };
        if pid == 0 || self_pid == Some(pid) {
            continue;
        }

        // Token 2: STATE
        let Some((state, after_state)) = split_first_token(after_pid) else {
            continue;
        };

        // Token 3..end: COMM (may contain spaces if path has spaces)
        let command = after_state.trim();
        if command.is_empty() {
            continue;
        }

        let basename = extract_comm_basename(command);
        let Some(&matched_engine) = watched.iter().find(|&&name| !name.is_empty() && basename == name)
        else {
            continue;
        };

        matches.push(GpuProcess {
            pid,
            state: state.to_string(),
            command: command.to_string(),
            matched_engine: matched_engine.to_string(),
            is_kernel_zombie: is_zombie_or_exiting_state(state),
        });
    }

    matches
}

/// Split the first ASCII-whitespace-delimited token from `input`, returning `(token, rest)`.
fn split_first_token(input: &str) -> Option<(&str, &str)> {
    let trimmed = input.trim_start();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.find(char::is_whitespace) {
        Some(idx) => Some((&trimmed[..idx], trimmed[idx..].trim_start())),
        None => Some((trimmed, "")),
    }
}

/// Pure parser for a single Linux `/proc/<pid>/stat` line (`<pid> (<comm>) <state> ...`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn parse_linux_proc_stat(
    stat_line: &str,
    watched: &[&str],
    self_pid: Option<u32>,
) -> Option<GpuProcess> {
    if watched.is_empty() {
        return None;
    }
    let open = stat_line.find('(')?;
    let close = stat_line.rfind(')')?;
    if close <= open {
        return None;
    }

    let pid = stat_line[..open].trim().parse::<u32>().ok()?;
    if pid == 0 || self_pid == Some(pid) {
        return None;
    }

    let comm = &stat_line[open + 1..close];
    let after = stat_line[close + 1..].trim_start();
    let (state, _) = split_first_token(after)?;

    let basename = extract_comm_basename(comm);
    let &matched_engine = watched.iter().find(|&&name| !name.is_empty() && basename == name)?;
    let is_kernel_zombie = is_zombie_or_exiting_state(state);
    let display_comm = if is_kernel_zombie {
        format!("({comm})")
    } else {
        comm.to_string()
    };

    Some(GpuProcess {
        pid,
        state: state.to_string(),
        command: display_comm,
        matched_engine: matched_engine.to_string(),
        is_kernel_zombie,
    })
}

/// Scan `/proc` directly on Linux without spawning a subprocess.
#[cfg(target_os = "linux")]
fn scan_linux_proc(watched: &[&str]) -> std::io::Result<Vec<GpuProcess>> {
    let self_pid = Some(std::process::id());
    let mut found = Vec::new();
    for entry in std::fs::read_dir("/proc")? {
        let Ok(entry) = entry else {
            continue;
        };
        let file_name = entry.file_name();
        let Some(name_str) = file_name.to_str() else {
            continue;
        };
        if !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let stat_path = entry.path().join("stat");
        let Ok(stat_line) = std::fs::read_to_string(&stat_path) else {
            continue;
        };
        if let Some(proc_info) = parse_linux_proc_stat(&stat_line, watched, self_pid) {
            found.push(proc_info);
        }
    }
    found.sort_by_key(|p| p.pid);
    Ok(found)
}

/// Scan running and kernel-exiting (`?E`/`Z`) GPU processes matching `watched` on the host.
///
/// Always excludes the current process (`std::process::id()`).
pub fn scan_gpu_processes(watched: &[&str]) -> Result<Vec<GpuProcess>, GpuGuardError> {
    if watched.is_empty() {
        return Ok(Vec::new());
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(procs) = scan_linux_proc(watched) {
            return Ok(procs);
        }
    }

    #[cfg(unix)]
    {
        let output = Command::new("ps")
            .args(["-Ao", "pid=,state=,comm="])
            .output()
            .map_err(|err| GpuGuardError::ProcessScanFailed {
                message: format!("failed to invoke `ps -Ao pid=,state=,comm=`: {err}"),
            })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(GpuGuardError::ProcessScanFailed {
                message: format!(
                    "`ps -Ao pid=,state=,comm=` exited with {}: {}",
                    output.status,
                    stderr.trim()
                ),
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut procs = parse_ps_output(&stdout, watched);
        procs.sort_by_key(|p| p.pid);
        Ok(procs)
    }

    #[cfg(not(unix))]
    {
        Ok(Vec::new())
    }
}

// ---- Non-blocking RAII flock GPU exclusivity guard -----------------------------------------

/// Configuration for the fail-closed GPU/UMA exclusivity guard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuGuardConfig {
    /// Path to the advisory lock file.
    /// Defaults to `std::env::temp_dir().join("tachibana-gpu-metal.lock")`.
    pub lock_path: PathBuf,
    /// Heavy GPU engine binary names to detect via process scanning.
    pub watched_processes: Vec<String>,
    /// Explicit override bypassing process-conflict and flock exclusivity checks.
    pub allow_concurrent: bool,
    /// When true, `TACHIBANA_ALLOW_CONCURRENT_GPU=1` also activates the override.
    pub respect_env_override: bool,
    /// Whether to scan OS processes for live and `?E` zombie engines before locking.
    pub scan_processes: bool,
}

impl Default for GpuGuardConfig {
    fn default() -> Self {
        Self {
            lock_path: default_lock_path(),
            watched_processes: DEFAULT_WATCHED_PROCESSES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            allow_concurrent: false,
            respect_env_override: true,
            scan_processes: true,
        }
    }
}

impl GpuGuardConfig {
    /// Construct a configuration anchored at a custom lock file path.
    pub fn with_lock_path(lock_path: impl Into<PathBuf>) -> Self {
        Self {
            lock_path: lock_path.into(),
            ..Self::default()
        }
    }

    /// Returns `(override_active, reason)` accounting for config and environment flags.
    pub fn override_state(&self) -> (bool, Option<String>) {
        if self.allow_concurrent {
            return (
                true,
                Some("explicit config override (allow_concurrent=true)".to_string()),
            );
        }
        if self.respect_env_override && env_override_enabled() {
            return (
                true,
                Some(format!("environment override ({ENV_ALLOW_CONCURRENT_GPU}=1)")),
            );
        }
        (false, None)
    }

    fn watched_refs(&self) -> Vec<&str> {
        self.watched_processes.iter().map(String::as_str).collect()
    }
}

/// Default lock file path (`<temp_dir>/tachibana-gpu-metal.lock`).
pub fn default_lock_path() -> PathBuf {
    std::env::temp_dir().join(DEFAULT_LOCK_FILENAME)
}

fn env_override_enabled() -> bool {
    std::env::var(ENV_ALLOW_CONCURRENT_GPU)
        .map(|val| matches!(val.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

/// Fail-closed error returned when acquiring GPU exclusivity is unsafe or blocked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuGuardError {
    /// One or more conflicting GPU processes (live and/or `?E` kernel zombies) exist on host.
    ConflictingProcesses {
        processes: Vec<GpuProcess>,
        reboot_required: bool,
        message: String,
    },
    /// Another active process/handle already holds the non-blocking `flock` on `lock_path`.
    WouldBlock {
        lock_path: PathBuf,
        holder: Option<String>,
        message: String,
    },
    /// Process inspection failed; refusing to proceed fail-closed.
    ProcessScanFailed { message: String },
    /// I/O or OS error opening, locking, or updating the lock file.
    Io { lock_path: PathBuf, message: String },
}

impl GpuGuardError {
    /// True when acquisition failed because the lock file is already exclusively held.
    pub fn is_would_block(&self) -> bool {
        matches!(self, Self::WouldBlock { .. })
    }

    /// True when a `?E` / zombie GPU process indicates a wedged driver requiring a reboot.
    pub fn requires_reboot(&self) -> bool {
        matches!(
            self,
            Self::ConflictingProcesses {
                reboot_required: true,
                ..
            }
        )
    }
}

impl fmt::Display for GpuGuardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConflictingProcesses { message, .. }
            | Self::WouldBlock { message, .. }
            | Self::ProcessScanFailed { message }
            | Self::Io { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for GpuGuardError {}

/// Snapshot of the GPU exclusivity guard's current status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuGuardStatus {
    pub lock_path: PathBuf,
    /// True when this handle currently owns the exclusive lock.
    pub lock_held: bool,
    /// True when another holder currently owns the exclusive lock (during probing).
    pub lock_contended: bool,
    /// Trimmed metadata read from the lock file (e.g. `pid=... started_at=...`).
    pub lock_holder: Option<String>,
    /// True when concurrent GPU override bypassed exclusivity enforcement.
    pub override_active: bool,
    /// Explanation of why override is active, when applicable.
    pub override_reason: Option<String>,
    /// Conflicting processes detected on the host (excluding self PID).
    pub conflicting_processes: Vec<GpuProcess>,
    /// True if any conflicting process is in a kernel-exiting (`?E`) or zombie (`Z`) state.
    pub reboot_required: bool,
    /// True when OS process scanning was actually performed for this status snapshot.
    #[serde(default)]
    pub process_scan_performed: bool,
    /// Optional diagnostic note when process scanning was skipped or failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_note: Option<String>,
    /// Overall verdict: whether acquiring GPU memory is verified safe right now.
    pub safe_to_acquire: bool,
}

/// RAII handle representing acquired GPU/UMA exclusivity.
///
/// Dropping this handle clears its PID/timestamp record while holding the lock, releases the
/// Unix `flock(LOCK_UN)`, closes the file descriptor, and releases the process-local lock
/// reservation. (The lock file path itself is kept intact on Unix to avoid the classic
/// `flock` + `unlink` inode-split race between concurrent acquirers.)
#[derive(Debug)]
pub struct GpuLockHandle {
    file: Option<File>,
    local_lock_key: Option<PathBuf>,
    status: GpuGuardStatus,
}

impl GpuLockHandle {
    /// Read-only view of the guard status recorded at acquisition time.
    pub fn status(&self) -> &GpuGuardStatus {
        &self.status
    }

    /// Path to the configured lock file.
    pub fn lock_path(&self) -> &Path {
        &self.status.lock_path
    }

    /// True if this handle actively holds the OS `flock`.
    pub fn is_lock_held(&self) -> bool {
        self.status.lock_held
    }

    /// True if acquisition succeeded via the concurrent-GPU override escape hatch.
    pub fn is_override_active(&self) -> bool {
        self.status.override_active
    }
}

impl Drop for GpuLockHandle {
    fn drop(&mut self) {
        if let Some(mut file) = self.file.take() {
            // Clear our holder record while still holding LOCK_EX so probes never read stale PIDs.
            let _ = file.set_len(0);
            let _ = file.flush();
            #[cfg(unix)]
            {
                let _ = sys_flock::unlock(&file);
            }
            #[cfg(not(unix))]
            {
                drop(file);
                let _ = std::fs::remove_file(&self.status.lock_path);
            }
        }
        if let Some(key) = self.local_lock_key.take() {
            let mut held = process_local_locks()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            held.remove(&key);
        }
    }
}

/// Safely read and normalize lock holder text from an open file without risking empty-buffer
/// or newline underflow.
fn read_lock_holder_safe(file: &mut File) -> Option<String> {
    if file.seek(SeekFrom::Start(0)).is_err() {
        return None;
    }
    let mut buf = Vec::new();
    let mut limited = file.take(MAX_LOCK_READ_BYTES as u64);
    if limited.read_to_end(&mut buf).is_err() || buf.is_empty() {
        return None;
    }
    normalize_holder_text(&String::from_utf8_lossy(&buf))
}

/// Normalize lock-file contents by collapsing whitespace/newlines safely.
/// Returns `None` for empty or whitespace/newline-only buffers.
fn normalize_holder_text(raw: &str) -> Option<String> {
    let parts: Vec<&str> = raw.split_whitespace().collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join(" "))
    }
}

/// Format the PID + UTC timestamp record written into the lock file.
fn format_lock_payload(pid: u32, timestamp_rfc3339: &str) -> String {
    format!("pid={pid}\nstarted_at={timestamp_rfc3339}\n")
}

/// Evaluate a list of scanned GPU processes and build a fail-closed error if any conflict exists.
pub fn check_process_conflicts(processes: &[GpuProcess]) -> Result<(), GpuGuardError> {
    if processes.is_empty() {
        return Ok(());
    }

    let reboot_required = processes.iter().any(|p| p.is_kernel_zombie);
    let summary = processes
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");

    let message = if reboot_required {
        format!(
            "refusing to acquire GPU memory: conflicting process(es) detected [{summary}]. \
             One or more processes are stuck in kernel-exiting (?E/Z) state — the GPU driver \
             may be wedged and a host reboot is required before proceeding. \
             Set {ENV_ALLOW_CONCURRENT_GPU}=1 only if you intentionally want to bypass this guard."
        )
    } else {
        format!(
            "refusing to acquire GPU memory: conflicting GPU engine process(es) active [{summary}]. \
             Stop the conflicting instance(s) first, or set {ENV_ALLOW_CONCURRENT_GPU}=1 to override."
        )
    };

    Err(GpuGuardError::ConflictingProcesses {
        processes: processes.to_vec(),
        reboot_required,
        message,
    })
}

/// Acquire the fail-closed GPU/UMA exclusivity lock.
///
/// Order of operations when override is inactive:
/// 1. Pre-scan live + `?E` kernel-zombie GPU processes via [`scan_gpu_processes`] (excluding self).
///    Fail closed immediately with exact PIDs and reboot guidance if any conflict is found.
/// 2. Acquire the process-local lock guard for `config.lock_path`, open `config.lock_path`, and
///    acquire a non-blocking `flock(LOCK_EX | LOCK_NB)` (retrying on `EINTR`).
///    Fail closed with [`GpuGuardError::WouldBlock`] if another holder already owns it.
/// 3. Re-scan conflicting GPU processes AFTER acquiring the `flock` to close the TOCTOU window
///    where an external engine spawns between the pre-scan and lock acquisition; if a conflict
///    appeared, unlock and fail closed.
/// 4. Truncate and write current `pid` + RFC-3339 timestamp safely, returning [`GpuLockHandle`].
pub fn acquire_gpu_lock(config: &GpuGuardConfig) -> Result<GpuLockHandle, GpuGuardError> {
    acquire_gpu_lock_with_scanner(config, scan_gpu_processes)
}

fn acquire_gpu_lock_with_scanner<F>(
    config: &GpuGuardConfig,
    mut scanner: F,
) -> Result<GpuLockHandle, GpuGuardError>
where
    F: FnMut(&[&str]) -> Result<Vec<GpuProcess>, GpuGuardError>,
{
    let (override_active, override_reason) = config.override_state();
    let watched = config.watched_refs();

    if override_active {
        let (conflicting_processes, process_scan_performed) = if config.scan_processes {
            match scanner(&watched) {
                Ok(procs) => (procs, true),
                Err(_) => (Vec::new(), false),
            }
        } else {
            (Vec::new(), false)
        };
        let reboot_required = conflicting_processes.iter().any(|p| p.is_kernel_zombie);
        tracing::warn!(
            lock_path = %config.lock_path.display(),
            reason = override_reason.as_deref().unwrap_or("override"),
            conflicts = conflicting_processes.len(),
            reboot_required,
            "GPU exclusivity guard bypassed via override"
        );
        return Ok(GpuLockHandle {
            file: None,
            local_lock_key: None,
            status: GpuGuardStatus {
                lock_path: config.lock_path.clone(),
                lock_held: false,
                lock_contended: false,
                lock_holder: None,
                override_active: true,
                override_reason,
                conflicting_processes,
                reboot_required,
                process_scan_performed,
                safety_note: None,
                safe_to_acquire: true,
            },
        });
    }

    // Step 1: Pre-scan live + kernel-exiting (?E/Z) processes.
    if config.scan_processes {
        let conflicts = scanner(&watched)?;
        check_process_conflicts(&conflicts)?;
    }

    // Step 2: Ensure lock directory exists, acquire process-local guard, then flock.
    if let Some(parent) = config.lock_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|err| GpuGuardError::Io {
                lock_path: config.lock_path.clone(),
                message: format!(
                    "failed to create lock directory {}: {err}",
                    parent.display()
                ),
            })?;
        }
    }

    let lock_key = canonical_lock_key(&config.lock_path);
    let local_reservation = LocalLockReservation::try_acquire(lock_key).map_err(|()| {
        #[cfg(unix)]
        let opened = sys_flock::open_lock_file_nofollow(&config.lock_path, false).ok();
        #[cfg(not(unix))]
        let opened = File::open(&config.lock_path).ok();
        let holder = opened
            .and_then(|mut f| read_lock_holder_safe(&mut f))
            .or_else(|| Some(format!("pid={} (in-process)", std::process::id())));
        let message = format!(
            "refusing to acquire GPU memory: lock {} is already held in this process ({}). \
             Stop the other instance first, or set {ENV_ALLOW_CONCURRENT_GPU}=1 to override.",
            config.lock_path.display(),
            holder.as_deref().unwrap_or("unknown")
        );
        GpuGuardError::WouldBlock {
            lock_path: config.lock_path.clone(),
            holder,
            message,
        }
    })?;

    #[cfg(unix)]
    let mut file = {
        let mut f = sys_flock::open_lock_file_nofollow(&config.lock_path, true).map_err(|err| {
            GpuGuardError::Io {
                lock_path: config.lock_path.clone(),
                message: format!(
                    "failed to safely open GPU lock file {} (O_NOFOLLOW): {err}",
                    config.lock_path.display()
                ),
            }
        })?;

        if let Err(err) = sys_flock::try_lock_exclusive(&f) {
            if err.kind() == std::io::ErrorKind::WouldBlock {
                let holder = read_lock_holder_safe(&mut f);
                let message = format!(
                    "refusing to acquire GPU memory: lock {} is already held ({}). \
                     Stop the other instance first, or set {ENV_ALLOW_CONCURRENT_GPU}=1 to override.",
                    config.lock_path.display(),
                    holder.as_deref().unwrap_or("unknown")
                );
                return Err(GpuGuardError::WouldBlock {
                    lock_path: config.lock_path.clone(),
                    holder,
                    message,
                });
            }
            return Err(GpuGuardError::Io {
                lock_path: config.lock_path.clone(),
                message: format!(
                    "failed to flock GPU lock file {}: {err}",
                    config.lock_path.display()
                ),
            });
        }
        f
    };

    #[cfg(not(unix))]
    let mut file = match OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&config.lock_path)
    {
        Ok(f) => f,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let holder = File::open(&config.lock_path)
                .ok()
                .and_then(|mut f| read_lock_holder_safe(&mut f));
            let message = format!(
                "refusing to acquire GPU memory: lock {} is already held ({}). \
                 Stop the other instance first, or set {ENV_ALLOW_CONCURRENT_GPU}=1 to override.",
                config.lock_path.display(),
                holder.as_deref().unwrap_or("unknown")
            );
            return Err(GpuGuardError::WouldBlock {
                lock_path: config.lock_path.clone(),
                holder,
                message,
            });
        }
        Err(err) => {
            return Err(GpuGuardError::Io {
                lock_path: config.lock_path.clone(),
                message: format!(
                    "failed to create GPU lock file {}: {err}",
                    config.lock_path.display()
                ),
            });
        }
    };

    // Step 3: Re-scan conflicting processes AFTER acquiring the flock to close TOCTOU window.
    if config.scan_processes {
        if let Err(err) = scanner(&watched).and_then(|conflicts| check_process_conflicts(&conflicts)) {
            #[cfg(unix)]
            let _ = sys_flock::unlock(&file);
            #[cfg(not(unix))]
            {
                drop(file);
                let _ = std::fs::remove_file(&config.lock_path);
            }
            return Err(err);
        }
    }

    // Step 4: Write current PID + timestamp safely.
    let pid = std::process::id();
    let timestamp = Utc::now().to_rfc3339();
    let payload = format_lock_payload(pid, &timestamp);
    file.set_len(0)
        .and_then(|()| file.seek(SeekFrom::Start(0)))
        .and_then(|_| file.write_all(payload.as_bytes()))
        .and_then(|()| file.flush())
        .map_err(|err| {
            #[cfg(unix)]
            let _ = sys_flock::unlock(&file);
            GpuGuardError::Io {
                lock_path: config.lock_path.clone(),
                message: format!(
                    "failed to write holder metadata to {}: {err}",
                    config.lock_path.display()
                ),
            }
        })?;

    let lock_holder = normalize_holder_text(&payload);
    let safety_note = (!config.scan_processes).then(|| {
        "process scan skipped (scan_processes=false); lock acquired without process verification"
            .to_string()
    });
    Ok(GpuLockHandle {
        file: Some(file),
        local_lock_key: local_reservation.take_key(),
        status: GpuGuardStatus {
            lock_path: config.lock_path.clone(),
            lock_held: true,
            lock_contended: false,
            lock_holder,
            override_active: false,
            override_reason: None,
            conflicting_processes: Vec::new(),
            reboot_required: false,
            process_scan_performed: config.scan_processes,
            safety_note,
            safe_to_acquire: config.scan_processes,
        },
    })
}

/// Non-destructively inspect the current GPU guard state without acquiring or creating the lock.
pub fn probe_gpu_guard(config: &GpuGuardConfig) -> GpuGuardStatus {
    let (override_active, override_reason) = config.override_state();
    let watched = config.watched_refs();

    let (conflicting_processes, process_scan_performed, scan_ok, safety_note) =
        if config.scan_processes {
            match scan_gpu_processes(&watched) {
                Ok(procs) => (procs, true, true, None),
                Err(err) => (
                    Vec::new(),
                    false,
                    false,
                    Some(format!("process scan failed; safety unknown: {err}")),
                ),
            }
        } else {
            (
                Vec::new(),
                false,
                false,
                Some(
                    "process scan skipped (scan_processes=false); safety unverified".to_string(),
                ),
            )
        };
    let reboot_required = conflicting_processes.iter().any(|p| p.is_kernel_zombie);

    let (lock_contended, lock_holder) = probe_lock_file(&config.lock_path);

    let safe_to_acquire = override_active
        || (process_scan_performed && scan_ok && !lock_contended && conflicting_processes.is_empty());

    GpuGuardStatus {
        lock_path: config.lock_path.clone(),
        lock_held: false,
        lock_contended,
        lock_holder,
        override_active,
        override_reason,
        conflicting_processes,
        reboot_required,
        process_scan_performed,
        safety_note,
        safe_to_acquire,
    }
}

fn probe_lock_file(lock_path: &Path) -> (bool, Option<String>) {
    let lock_key = canonical_lock_key(lock_path);
    let held_in_process = {
        let held = process_local_locks()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        held.contains(&lock_key)
    };
    if held_in_process {
        #[cfg(unix)]
        let opened = sys_flock::open_lock_file_nofollow(lock_path, false).ok();
        #[cfg(not(unix))]
        let opened = File::open(lock_path).ok();
        let holder = opened
            .and_then(|mut f| read_lock_holder_safe(&mut f))
            .or_else(|| Some(format!("pid={} (in-process)", std::process::id())));
        return (true, holder);
    }

    #[cfg(unix)]
    let Ok(mut file) = sys_flock::open_lock_file_nofollow(lock_path, false) else {
        return (false, None);
    };
    #[cfg(not(unix))]
    let Ok(mut file) = File::open(lock_path) else {
        return (false, None);
    };

    #[cfg(unix)]
    {
        match sys_flock::try_lock_exclusive(&file) {
            Ok(()) => {
                let _ = sys_flock::unlock(&file);
                (false, None)
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                let holder = read_lock_holder_safe(&mut file);
                (true, holder)
            }
            Err(_) => {
                // Fail-closed if lock state cannot be determined cleanly.
                let holder = read_lock_holder_safe(&mut file);
                (true, holder)
            }
        }
    }

    #[cfg(not(unix))]
    {
        let holder = read_lock_holder_safe(&mut file);
        (true, holder)
    }
}

// ---- Zero-waste node sleep/wake & passive-probe state machine ------------------------------

/// Power and memory-residency state of an inference node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodePowerState {
    /// Zero RAM / zero GPU memory resident; weights unloaded.
    Cold,
    /// Booting model and allocating GPU/UMA memory.
    Waking,
    /// Weights and KV cache resident and actively ready to serve.
    Warm,
    /// GPU residency yielded after idle threshold or VM pressure while preserving KV cache.
    ResidencyYielded,
    /// Persisting session/KV checkpoint prior to releasing GPU memory.
    Checkpointing,
    /// Voluntarily quiesced with zero active GPU footprint; wakes only on active requests.
    Sleeping,
}

impl NodePowerState {
    /// True when the node occupies `0 B` of resident GPU/model memory.
    pub fn is_zero_memory(&self) -> bool {
        matches!(self, Self::Cold | Self::Sleeping)
    }

    /// True when the node can serve requests without reloading weights.
    pub fn is_resident(&self) -> bool {
        matches!(self, Self::Warm | Self::ResidencyYielded)
    }
}

/// Host virtual-memory pressure signal fed into [`NodeLifecycle::tick`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VmPressureLevel {
    #[default]
    Normal = 0,
    Warning = 1,
    Critical = 2,
}

impl VmPressureLevel {
    /// Map macOS `kern.memorystatus_vm_pressure_level` bitmask values (`1=normal, 2=warn, 4=critical`).
    pub fn from_macos_level(level: u32) -> Self {
        match level {
            0 | 1 => Self::Normal,
            2 => Self::Warning,
            _ => Self::Critical,
        }
    }
}

/// Tunable thresholds governing residency yield and zero-waste shutdown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepWakePolicy {
    /// Idle seconds (`active_reqs == 0`) before transitioning `Warm` → `ResidencyYielded`.
    pub yield_after_secs: u64,
    /// Idle seconds (`active_reqs == 0`) before transitioning to `Checkpointing` → `Cold`.
    pub idle_shutdown_secs: u64,
    /// Minimum VM pressure level that immediately triggers `Warm` → `ResidencyYielded` when idle.
    pub yield_on_vm_pressure: VmPressureLevel,
    /// Whether shutdown passes through `Checkpointing` before entering `Cold`/`Sleeping`.
    pub checkpoint_before_cold: bool,
}

impl Default for SleepWakePolicy {
    fn default() -> Self {
        Self {
            yield_after_secs: 60,
            idle_shutdown_secs: 300,
            yield_on_vm_pressure: VmPressureLevel::Warning,
            checkpoint_before_cold: true,
        }
    }
}

/// Outcome of routing an incoming HTTP/RPC request through [`NodeLifecycle::handle_request`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestDisposition {
    /// Passive probe (`/health`, `/v1/models`): answered without mutating power state.
    PassiveNoWake,
    /// Active request triggered a transition from `Cold` or `Sleeping` into `Waking`.
    WakeTriggered,
    /// Active request arrived while `Waking`; wait for readiness.
    AlreadyWaking,
    /// Active request resumed a `ResidencyYielded` node directly to `Warm` with KV intact.
    ResumedFromYield,
    /// Node is `Warm`; serve immediately.
    ServeNow,
    /// Active request arrived during `Checkpointing`; wake is queued once checkpoint finishes.
    DeferredDuringCheckpoint,
}

/// Error returned when an explicit sleep request cannot be honored safely.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepError {
    /// One or more active requests are still in flight; refusing to sleep mid-turn.
    Busy(usize),
    /// Node is already in a zero-memory asleep state.
    AlreadyAsleep(NodePowerState),
    /// A wake or checkpoint transition is already underway.
    TransitionInProgress(NodePowerState),
}

impl fmt::Display for SleepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy(active) => write!(
                f,
                "cannot sleep node while {active} active request(s) are in flight"
            ),
            Self::AlreadyAsleep(state) => write!(f, "node is already in {state:?} state"),
            Self::TransitionInProgress(state) => {
                write!(f, "node cannot sleep during {state:?} transition")
            }
        }
    }
}

impl std::error::Error for SleepError {}

/// Deterministic state machine governing zero-waste node sleep, residency yielding,
/// passive-probe isolation, and on-demand wakeups.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeLifecycle {
    state: NodePowerState,
    policy: SleepWakePolicy,
    kv_cache_intact: bool,
    wake_pending_after_checkpoint: bool,
    sleep_target_is_sleeping: bool,
    passive_probes_handled: u64,
    wake_count: u64,
    yield_count: u64,
    shutdown_count: u64,
}

impl Default for NodeLifecycle {
    fn default() -> Self {
        Self::new(SleepWakePolicy::default())
    }
}

impl NodeLifecycle {
    /// Create a new node lifecycle starting in [`NodePowerState::Cold`] (`0 B` RAM/GPU).
    pub fn new(policy: SleepWakePolicy) -> Self {
        Self {
            state: NodePowerState::Cold,
            policy,
            kv_cache_intact: false,
            wake_pending_after_checkpoint: false,
            sleep_target_is_sleeping: false,
            passive_probes_handled: 0,
            wake_count: 0,
            yield_count: 0,
            shutdown_count: 0,
        }
    }

    /// Create a lifecycle pre-initialized to a specific state (e.g. an already-warm worker).
    pub fn with_state(policy: SleepWakePolicy, state: NodePowerState) -> Self {
        let kv_cache_intact = matches!(
            state,
            NodePowerState::Warm
                | NodePowerState::ResidencyYielded
                | NodePowerState::Checkpointing
        );
        Self {
            state,
            policy,
            kv_cache_intact,
            wake_pending_after_checkpoint: false,
            sleep_target_is_sleeping: false,
            passive_probes_handled: 0,
            wake_count: 0,
            yield_count: 0,
            shutdown_count: 0,
        }
    }

    /// Current power state.
    pub fn state(&self) -> NodePowerState {
        self.state
    }

    /// Active sleep/wake policy.
    pub fn policy(&self) -> &SleepWakePolicy {
        &self.policy
    }

    /// True when the KV cache remains preserved (including across `ResidencyYielded`).
    pub fn kv_cache_intact(&self) -> bool {
        self.kv_cache_intact
    }

    /// Count of passive probes handled without waking the node.
    pub fn passive_probes_handled(&self) -> u64 {
        self.passive_probes_handled
    }

    /// Count of `Cold`/`Sleeping` → `Waking` transitions initiated by active requests.
    pub fn wake_count(&self) -> u64 {
        self.wake_count
    }

    /// Count of `Warm` → `ResidencyYielded` transitions.
    pub fn yield_count(&self) -> u64 {
        self.yield_count
    }

    /// Count of completed transitions into `Cold` or `Sleeping`.
    pub fn shutdown_count(&self) -> u64 {
        self.shutdown_count
    }

    /// Route an incoming request through the power state machine.
    ///
    /// Passive probes (`is_passive = true`, such as `/health` or `/v1/models`) **never**
    /// transition `Cold` or `Sleeping` into `Waking` and never disturb an idle yield or
    /// checkpoint. Active requests (`is_passive = false`) wake a `Cold`/`Sleeping` node or
    /// instantly resume a `ResidencyYielded` node with its KV cache intact.
    pub fn handle_request(&mut self, is_passive: bool) -> RequestDisposition {
        if is_passive {
            self.passive_probes_handled += 1;
            return RequestDisposition::PassiveNoWake;
        }

        match self.state {
            NodePowerState::Cold | NodePowerState::Sleeping => {
                self.state = NodePowerState::Waking;
                self.wake_pending_after_checkpoint = false;
                self.sleep_target_is_sleeping = false;
                self.wake_count += 1;
                RequestDisposition::WakeTriggered
            }
            NodePowerState::Waking => RequestDisposition::AlreadyWaking,
            NodePowerState::Warm => RequestDisposition::ServeNow,
            NodePowerState::ResidencyYielded => {
                self.state = NodePowerState::Warm;
                RequestDisposition::ResumedFromYield
            }
            NodePowerState::Checkpointing => {
                self.wake_pending_after_checkpoint = true;
                RequestDisposition::DeferredDuringCheckpoint
            }
        }
    }

    /// Mark a `Waking` transition complete, moving into `Warm` with KV cache ready.
    pub fn complete_wake(&mut self) -> Result<NodePowerState, &'static str> {
        if self.state != NodePowerState::Waking {
            return Err("node is not in Waking state");
        }
        self.state = NodePowerState::Warm;
        self.kv_cache_intact = true;
        Ok(self.state)
    }

    /// Abort a failed `Waking` attempt, returning fail-closed to `Cold` (`0 B`).
    pub fn fail_wake(&mut self) -> NodePowerState {
        if self.state == NodePowerState::Waking {
            self.state = NodePowerState::Cold;
            self.kv_cache_intact = false;
        }
        self.state
    }

    /// Finish an in-progress `Checkpointing` phase, transitioning to `Cold`, `Sleeping`,
    /// or `Waking` (if an active request arrived during checkpointing).
    pub fn complete_checkpoint(&mut self) -> NodePowerState {
        if self.state != NodePowerState::Checkpointing {
            return self.state;
        }
        if self.wake_pending_after_checkpoint {
            self.wake_pending_after_checkpoint = false;
            self.sleep_target_is_sleeping = false;
            self.state = NodePowerState::Waking;
            self.wake_count += 1;
        } else if self.sleep_target_is_sleeping {
            self.sleep_target_is_sleeping = false;
            self.state = NodePowerState::Sleeping;
            self.kv_cache_intact = false;
            self.shutdown_count += 1;
        } else {
            self.state = NodePowerState::Cold;
            self.kv_cache_intact = false;
            self.shutdown_count += 1;
        }
        self.state
    }

    /// Advance the idle/pressure state machine.
    ///
    /// Transitions `Warm` → `ResidencyYielded` (preserving KV cache) → `Checkpointing` → `Cold`
    /// only when `active_reqs == 0`. Never yields or sleeps mid-turn while requests are in flight.
    pub fn tick(
        &mut self,
        idle_secs: u64,
        vm_pressure_level: VmPressureLevel,
        active_reqs: usize,
    ) -> NodePowerState {
        if active_reqs > 0 {
            // Never yield residency or sleep while any request is in flight.
            if self.state == NodePowerState::ResidencyYielded {
                self.state = NodePowerState::Warm;
            }
            return self.state;
        }

        match self.state {
            NodePowerState::Warm => {
                let idle_yield = idle_secs >= self.policy.yield_after_secs
                    || idle_secs >= self.policy.idle_shutdown_secs;
                let pressure_yield = vm_pressure_level >= self.policy.yield_on_vm_pressure;
                if idle_yield || pressure_yield {
                    self.state = NodePowerState::ResidencyYielded;
                    self.yield_count += 1;
                    // KV cache is intentionally preserved across residency yield.
                }
            }
            NodePowerState::ResidencyYielded => {
                if idle_secs >= self.policy.idle_shutdown_secs {
                    if self.policy.checkpoint_before_cold {
                        self.state = NodePowerState::Checkpointing;
                        self.sleep_target_is_sleeping = false;
                    } else {
                        self.state = NodePowerState::Cold;
                        self.kv_cache_intact = false;
                        self.shutdown_count += 1;
                    }
                }
            }
            NodePowerState::Checkpointing => {
                self.complete_checkpoint();
            }
            NodePowerState::Cold | NodePowerState::Waking | NodePowerState::Sleeping => {}
        }

        self.state
    }

    /// Request an explicit transition to sleep.
    ///
    /// Fails closed with [`SleepError::Busy`] whenever `active_reqs > 0`, preventing callers
    /// from killing or double-booting an active inference turn.
    pub fn request_sleep(&mut self, active_reqs: usize) -> Result<NodePowerState, SleepError> {
        if active_reqs > 0 {
            return Err(SleepError::Busy(active_reqs));
        }

        match self.state {
            NodePowerState::Cold | NodePowerState::Sleeping => {
                Err(SleepError::AlreadyAsleep(self.state))
            }
            NodePowerState::Waking | NodePowerState::Checkpointing => {
                Err(SleepError::TransitionInProgress(self.state))
            }
            NodePowerState::Warm | NodePowerState::ResidencyYielded => {
                if self.policy.checkpoint_before_cold {
                    self.state = NodePowerState::Checkpointing;
                    self.sleep_target_is_sleeping = true;
                } else {
                    self.state = NodePowerState::Sleeping;
                    self.kv_cache_intact = false;
                    self.shutdown_count += 1;
                }
                Ok(self.state)
            }
        }
    }
}

// ---- Unit tests ----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_test_lock_path(label: &str) -> PathBuf {
        let id = uuid::Uuid::new_v4();
        std::env::temp_dir().join(format!("tachibana-gpu-guard-test-{label}-{id}.lock"))
    }

    fn non_self_pid(base: u32) -> u32 {
        let me = std::process::id();
        if base == me {
            base.saturating_add(100)
        } else {
            base
        }
    }

    #[test]
    fn parse_ps_output_catches_live_and_kernel_zombie_and_ignores_self_and_unrelated() {
        let self_pid = std::process::id();
        let live_pid = non_self_pid(41001);
        let zombie_pid = non_self_pid(41002);
        let z_state_pid = non_self_pid(41003);
        let unrelated_pid = non_self_pid(41004);
        let path_pid = non_self_pid(41005);

        let ps_sample = format!(
            "\
  {self_pid} R+   llama-server
  {live_pid} S    llama-server
  {zombie_pid} ?E   (llama-server)
  {z_state_pid} Z+   (ollama)
  {unrelated_pid} S    /usr/sbin/syslogd
  {path_pid} S    /opt/homebrew/bin/vllm
  99999 S    llama-server-helper
"
        );

        let found = parse_ps_output(&ps_sample, DEFAULT_WATCHED_PROCESSES);
        assert_eq!(found.len(), 4, "expected 4 matches, got: {found:?}");

        assert_eq!(found[0].pid, live_pid);
        assert_eq!(found[0].matched_engine, "llama-server");
        assert!(!found[0].is_kernel_zombie);

        assert_eq!(found[1].pid, zombie_pid);
        assert_eq!(found[1].state, "?E");
        assert_eq!(found[1].command, "(llama-server)");
        assert_eq!(found[1].matched_engine, "llama-server");
        assert!(found[1].is_kernel_zombie);

        assert_eq!(found[2].pid, z_state_pid);
        assert_eq!(found[2].matched_engine, "ollama");
        assert!(found[2].is_kernel_zombie);

        assert_eq!(found[3].pid, path_pid);
        assert_eq!(found[3].matched_engine, "vllm");
        assert!(!found[3].is_kernel_zombie);

        // Self PID and unrelated binaries must never be flagged.
        assert!(found.iter().all(|p| p.pid != self_pid));
        assert!(found.iter().all(|p| p.pid != unrelated_pid));
        assert!(found.iter().all(|p| p.pid != 99999));
    }

    #[test]
    fn parse_linux_proc_stat_handles_live_and_zombie() {
        let live = parse_linux_proc_stat(
            "1234 (llama-server) S 1 1234 1234 0 -1",
            DEFAULT_WATCHED_PROCESSES,
            Some(9999),
        )
        .expect("live linux proc should match");
        assert_eq!(live.pid, 1234);
        assert!(!live.is_kernel_zombie);

        let zombie = parse_linux_proc_stat(
            "1235 (llama-server) Z 1 1235 1235 0 -1",
            DEFAULT_WATCHED_PROCESSES,
            Some(9999),
        )
        .expect("zombie linux proc should match");
        assert_eq!(zombie.pid, 1235);
        assert!(zombie.is_kernel_zombie);
        assert_eq!(zombie.command, "(llama-server)");

        // Self PID is excluded.
        assert!(parse_linux_proc_stat(
            "9999 (llama-server) R 1 9999 9999 0 -1",
            DEFAULT_WATCHED_PROCESSES,
            Some(9999),
        )
        .is_none());
    }

    #[test]
    fn check_process_conflicts_reports_exact_pids_and_reboot_guidance() {
        let zombie = GpuProcess {
            pid: 7777,
            state: "?E".to_string(),
            command: "(llama-server)".to_string(),
            matched_engine: "llama-server".to_string(),
            is_kernel_zombie: true,
        };
        let err = check_process_conflicts(&[zombie]).expect_err("must fail closed");
        assert!(err.requires_reboot());
        let msg = err.to_string();
        assert!(msg.contains("7777"), "message missing PID: {msg}");
        assert!(msg.contains("reboot"), "message missing reboot advice: {msg}");

        let live = GpuProcess {
            pid: 8888,
            state: "S".to_string(),
            command: "ollama".to_string(),
            matched_engine: "ollama".to_string(),
            is_kernel_zombie: false,
        };
        let err_live = check_process_conflicts(&[live]).expect_err("must fail closed");
        assert!(!err_live.requires_reboot());
        assert!(err_live.to_string().contains("8888"));
    }

    #[test]
    fn normalize_holder_text_handles_empty_and_newline_only_safely() {
        assert_eq!(normalize_holder_text(""), None);
        assert_eq!(normalize_holder_text("\n"), None);
        assert_eq!(normalize_holder_text("\r\n\n  \t\r\n"), None);
        assert_eq!(
            normalize_holder_text("pid=1234\nstarted_at=2026-12-21T00:00:00Z\n"),
            Some("pid=1234 started_at=2026-12-21T00:00:00Z".to_string())
        );
    }

    #[test]
    fn acquire_gpu_lock_enforces_exclusivity_releases_on_drop_and_honors_override() {
        let lock_path = unique_test_lock_path("exclusivity");
        let base_cfg = GpuGuardConfig {
            lock_path: lock_path.clone(),
            watched_processes: Vec::new(),
            allow_concurrent: false,
            respect_env_override: false,
            scan_processes: true,
        };

        // Initial probe sees uncontended, verified-safe state.
        let initial_probe = probe_gpu_guard(&base_cfg);
        assert!(!initial_probe.lock_contended);
        assert!(initial_probe.process_scan_performed);
        assert!(initial_probe.safe_to_acquire);

        // First acquisition succeeds.
        let handle1 = acquire_gpu_lock(&base_cfg).expect("first lock acquisition should succeed");
        assert!(handle1.is_lock_held());
        assert!(!handle1.is_override_active());
        assert!(handle1
            .status()
            .lock_holder
            .as_deref()
            .unwrap_or("")
            .contains(&format!("pid={}", std::process::id())));

        // Probe while held sees contention and holder PID.
        let held_probe = probe_gpu_guard(&base_cfg);
        assert!(held_probe.lock_contended);
        assert!(!held_probe.safe_to_acquire);
        assert!(held_probe
            .lock_holder
            .as_deref()
            .unwrap_or("")
            .contains(&format!("pid={}", std::process::id())));

        // Second concurrent acquisition fails closed with WouldBlock (caught by process-local guard).
        let err = acquire_gpu_lock(&base_cfg).expect_err("second acquisition must block");
        assert!(err.is_would_block(), "expected WouldBlock, got: {err:?}");
        assert!(
            err.to_string().contains(&format!("pid={}", std::process::id())),
            "error should cite holder PID: {err}"
        );

        // Explicit allow_concurrent=true bypasses exclusivity and logs override in status.
        let override_cfg = GpuGuardConfig {
            allow_concurrent: true,
            ..base_cfg.clone()
        };
        let override_handle =
            acquire_gpu_lock(&override_cfg).expect("override acquisition should succeed");
        assert!(override_handle.is_override_active());
        assert!(!override_handle.is_lock_held());
        assert!(override_handle.status().override_reason.is_some());
        drop(override_handle);

        // Dropping override handle must NOT disturb handle1's active lock.
        assert!(acquire_gpu_lock(&base_cfg).is_err());

        // Dropping handle1 releases both flock and process-local lock; re-acquisition succeeds.
        drop(handle1);
        let post_drop_probe = probe_gpu_guard(&base_cfg);
        assert!(!post_drop_probe.lock_contended);
        assert!(post_drop_probe.safe_to_acquire);

        let handle2 =
            acquire_gpu_lock(&base_cfg).expect("re-acquisition after drop should succeed");
        assert!(handle2.is_lock_held());
        drop(handle2);

        let _ = std::fs::remove_file(&lock_path);
    }

    #[test]
    fn probe_gpu_guard_fails_closed_when_process_scan_disabled() {
        let lock_path = unique_test_lock_path("no-scan");
        let cfg = GpuGuardConfig {
            lock_path: lock_path.clone(),
            watched_processes: Vec::new(),
            allow_concurrent: false,
            respect_env_override: false,
            scan_processes: false,
        };
        let status = probe_gpu_guard(&cfg);
        assert!(!status.process_scan_performed);
        assert!(!status.safe_to_acquire);
        assert!(status
            .safety_note
            .as_deref()
            .unwrap_or("")
            .contains("scan_processes=false"));

        // Override still explicitly reports safe_to_acquire = true.
        let override_cfg = GpuGuardConfig {
            allow_concurrent: true,
            ..cfg
        };
        let override_status = probe_gpu_guard(&override_cfg);
        assert!(override_status.override_active);
        assert!(override_status.safe_to_acquire);
        let _ = std::fs::remove_file(&lock_path);
    }

    #[test]
    fn acquire_gpu_lock_rescans_after_flock_and_releases_on_toctou_conflict() {
        let lock_path = unique_test_lock_path("toctou");
        let cfg = GpuGuardConfig {
            lock_path: lock_path.clone(),
            watched_processes: vec!["llama-server".to_string()],
            allow_concurrent: false,
            respect_env_override: false,
            scan_processes: true,
        };

        let mut scan_calls = 0usize;
        let err = acquire_gpu_lock_with_scanner(&cfg, |_watched| {
            scan_calls += 1;
            if scan_calls == 1 {
                // Pre-scan sees no conflict.
                Ok(Vec::new())
            } else {
                // Post-flock re-scan catches a concurrent engine spawned in the TOCTOU window.
                Ok(vec![GpuProcess {
                    pid: 55555,
                    state: "S".to_string(),
                    command: "llama-server".to_string(),
                    matched_engine: "llama-server".to_string(),
                    is_kernel_zombie: false,
                }])
            }
        })
        .expect_err("post-flock TOCTOU conflict must fail closed");

        assert_eq!(scan_calls, 2, "must scan both before and after flock");
        assert!(
            matches!(err, GpuGuardError::ConflictingProcesses { .. }),
            "expected ConflictingProcesses, got {err:?}"
        );

        // Both the flock and the process-local lock must be cleanly released after rollback.
        let clean_handle = acquire_gpu_lock_with_scanner(&cfg, |_| Ok(Vec::new()))
            .expect("lock must be released after TOCTOU rollback");
        assert!(clean_handle.is_lock_held());
        drop(clean_handle);
        let _ = std::fs::remove_file(&lock_path);
    }

    #[test]
    fn node_lifecycle_passive_probes_never_wake_cold_or_sleeping_node() {
        let mut lc = NodeLifecycle::default();
        assert_eq!(lc.state(), NodePowerState::Cold);
        assert!(lc.state().is_zero_memory());

        // Repeated /health and /v1/models probes must never wake Cold node.
        for _ in 0..5 {
            assert_eq!(lc.handle_request(true), RequestDisposition::PassiveNoWake);
            assert_eq!(lc.state(), NodePowerState::Cold);
        }
        assert_eq!(lc.wake_count(), 0);
        assert_eq!(lc.passive_probes_handled(), 5);

        // Same invariant holds in Sleeping state.
        let mut sleeping =
            NodeLifecycle::with_state(SleepWakePolicy::default(), NodePowerState::Sleeping);
        assert_eq!(
            sleeping.handle_request(true),
            RequestDisposition::PassiveNoWake
        );
        assert_eq!(sleeping.state(), NodePowerState::Sleeping);
        assert_eq!(sleeping.wake_count(), 0);
    }

    #[test]
    fn node_lifecycle_wakes_yields_preserves_kv_and_shuts_down_cold() {
        let policy = SleepWakePolicy {
            yield_after_secs: 60,
            idle_shutdown_secs: 300,
            yield_on_vm_pressure: VmPressureLevel::Warning,
            checkpoint_before_cold: true,
        };
        let mut lc = NodeLifecycle::new(policy);

        // Active request wakes Cold -> Waking -> Warm.
        assert_eq!(lc.handle_request(false), RequestDisposition::WakeTriggered);
        assert_eq!(lc.state(), NodePowerState::Waking);
        assert_eq!(lc.handle_request(false), RequestDisposition::AlreadyWaking);
        assert_eq!(lc.complete_wake(), Ok(NodePowerState::Warm));
        assert!(lc.kv_cache_intact());
        assert_eq!(lc.handle_request(false), RequestDisposition::ServeNow);

        // Active requests in flight prevent yielding or shutting down on tick.
        assert_eq!(
            lc.tick(999, VmPressureLevel::Critical, 1),
            NodePowerState::Warm
        );
        assert!(lc.kv_cache_intact());

        // Idle >= yield_after_secs with active_reqs == 0 transitions Warm -> ResidencyYielded
        // WITHOUT dropping KV cache.
        assert_eq!(
            lc.tick(60, VmPressureLevel::Normal, 0),
            NodePowerState::ResidencyYielded
        );
        assert!(lc.kv_cache_intact());
        assert_eq!(lc.yield_count(), 1);

        // Active request resumes ResidencyYielded -> Warm instantaneously with KV intact.
        assert_eq!(
            lc.handle_request(false),
            RequestDisposition::ResumedFromYield
        );
        assert_eq!(lc.state(), NodePowerState::Warm);
        assert!(lc.kv_cache_intact());

        // VM pressure warning also triggers ResidencyYielded when idle.
        assert_eq!(
            lc.tick(5, VmPressureLevel::Warning, 0),
            NodePowerState::ResidencyYielded
        );
        assert!(lc.kv_cache_intact());

        // Idle >= idle_shutdown_secs moves ResidencyYielded -> Checkpointing -> Cold.
        assert_eq!(
            lc.tick(300, VmPressureLevel::Normal, 0),
            NodePowerState::Checkpointing
        );
        assert_eq!(
            lc.tick(301, VmPressureLevel::Normal, 0),
            NodePowerState::Cold
        );
        assert!(lc.state().is_zero_memory());
        assert!(!lc.kv_cache_intact());
        assert_eq!(lc.shutdown_count(), 1);
    }

    #[test]
    fn node_lifecycle_request_sleep_fails_closed_when_busy() {
        let mut lc = NodeLifecycle::with_state(SleepWakePolicy::default(), NodePowerState::Warm);

        // Refuses to sleep mid-turn with exact active request count.
        assert_eq!(lc.request_sleep(2), Err(SleepError::Busy(2)));
        assert_eq!(lc.state(), NodePowerState::Warm);

        // Succeeds cleanly once active requests drain to 0.
        assert_eq!(lc.request_sleep(0), Ok(NodePowerState::Checkpointing));
        assert_eq!(lc.complete_checkpoint(), NodePowerState::Sleeping);
        assert!(lc.state().is_zero_memory());
        assert!(!lc.kv_cache_intact());

        // Subsequent sleep on already-sleeping node reports AlreadyAsleep.
        assert_eq!(
            lc.request_sleep(0),
            Err(SleepError::AlreadyAsleep(NodePowerState::Sleeping))
        );
    }

    #[test]
    fn active_request_during_checkpoint_rearms_wake_instead_of_dropping_cold() {
        let mut lc = NodeLifecycle::with_state(SleepWakePolicy::default(), NodePowerState::Warm);
        assert_eq!(lc.request_sleep(0), Ok(NodePowerState::Checkpointing));
        assert_eq!(
            lc.handle_request(false),
            RequestDisposition::DeferredDuringCheckpoint
        );
        // Completing checkpoint wakes instead of entering Sleeping/Cold.
        assert_eq!(lc.complete_checkpoint(), NodePowerState::Waking);
        assert_eq!(lc.complete_wake(), Ok(NodePowerState::Warm));
    }

    #[cfg(unix)]
    #[test]
    fn acquire_gpu_lock_refuses_symlink_without_truncating_target() {
        let victim_path = unique_test_lock_path("symlink-victim");
        let lock_path = unique_test_lock_path("symlink-lock");
        let sentinel = "important-victim-content-must-not-be-truncated\n";
        std::fs::write(&victim_path, sentinel).expect("write victim file");
        std::os::unix::fs::symlink(&victim_path, &lock_path).expect("create symlink at lock_path");

        let cfg = GpuGuardConfig {
            lock_path: lock_path.clone(),
            watched_processes: Vec::new(),
            allow_concurrent: false,
            respect_env_override: false,
            scan_processes: false,
        };

        let err = acquire_gpu_lock(&cfg).expect_err("symlink at lock_path must be refused");
        assert!(
            matches!(err, GpuGuardError::Io { .. }),
            "expected Io error refusing symlink, got: {err:?}"
        );

        let victim_after = std::fs::read_to_string(&victim_path).expect("read victim after refusal");
        assert_eq!(
            victim_after, sentinel,
            "symlink target must never be followed or truncated"
        );

        let _ = std::fs::remove_file(&lock_path);
        let _ = std::fs::remove_file(&victim_path);
    }
}
