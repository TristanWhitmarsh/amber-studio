//! One log file per session in the platform log directory; old logs are
//! removed so at most [`KEEP_LOGS`] remain.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{fmt, EnvFilter};

pub const KEEP_LOGS: usize = 20;

pub struct LogHandle {
    pub dir: PathBuf,
    pub file: Option<PathBuf>,
    _guard: Option<WorkerGuard>,
}

pub fn log_dir() -> PathBuf {
    crate::config::project_dirs()
        .map(|d| d.data_local_dir().join("logs"))
        .unwrap_or_else(|| std::env::temp_dir().join("amber-studio-logs"))
}

/// Civil date-time (UTC) from a Unix timestamp: (y, m, d, hh, mm, ss).
pub fn civil_from_unix(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's days-from-civil inverse.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (
        y,
        m,
        d,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

pub fn timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (y, m, d, hh, mm, ss) = civil_from_unix(secs);
    format!("{y:04}-{m:02}-{d:02}_{hh:02}-{mm:02}-{ss:02}")
}

fn prune(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut logs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("amber-studio_") && n.ends_with(".log"))
        })
        .collect();
    logs.sort();
    while logs.len() >= KEEP_LOGS {
        let p = logs.remove(0);
        let _ = std::fs::remove_file(p);
    }
}

/// Initialise logging to stderr and a per-session file.
pub fn init() -> LogHandle {
    let dir = log_dir();
    let filter = || {
        EnvFilter::try_from_env("AMBER_LOG").unwrap_or_else(|_| {
            EnvFilter::new("info,wgpu_core=warn,wgpu_hal=warn,naga=warn,zarrs=warn")
        })
    };
    let stderr_layer = fmt::layer()
        .with_writer(std::io::stderr)
        .with_filter(filter());

    let file_setup = std::fs::create_dir_all(&dir).ok().and_then(|_| {
        prune(&dir);
        let name = format!("amber-studio_{}.log", timestamp());
        let path = dir.join(&name);
        let file = std::fs::File::create(&path).ok()?;
        let (nb, guard) = tracing_appender::non_blocking(file);
        Some((path, nb, guard))
    });

    match file_setup {
        Some((path, nb, guard)) => {
            let file_layer = fmt::layer()
                .with_ansi(false)
                .with_writer(nb)
                .with_filter(filter());
            let _ = tracing_subscriber::registry()
                .with(stderr_layer)
                .with(file_layer)
                .try_init();
            LogHandle {
                dir,
                file: Some(path),
                _guard: Some(guard),
            }
        }
        None => {
            let _ = tracing_subscriber::registry().with(stderr_layer).try_init();
            LogHandle {
                dir,
                file: None,
                _guard: None,
            }
        }
    }
}

use tracing_subscriber::Layer;

/// Last `n` lines of a file.
pub fn tail(path: &Path, n: usize) -> String {
    let Ok(s) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = s.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// Open a folder in the platform file manager.
pub fn open_folder(path: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    let cmd = "explorer";
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(all(unix, not(target_os = "macos")))]
    let cmd = "xdg-open";
    std::process::Command::new(cmd)
        .arg(path)
        .spawn()
        .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates() {
        assert_eq!(civil_from_unix(0), (1970, 1, 1, 0, 0, 0));
        // 2025-02-07 02:47:59 UTC
        assert_eq!(civil_from_unix(1_738_896_479), (2025, 2, 7, 2, 47, 59));
        // leap day 2024-02-29 12:00:00
        assert_eq!(civil_from_unix(1_709_208_000), (2024, 2, 29, 12, 0, 0));
    }
}
