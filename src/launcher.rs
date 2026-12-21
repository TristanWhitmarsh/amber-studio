//! `--create-launcher`: install a desktop menu entry and desktop button (Linux).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

const ICONS: &[(u32, &[u8])] = &[
    (32, include_bytes!("../assets/icon-32.png")),
    (48, include_bytes!("../assets/icon-48.png")),
    (64, include_bytes!("../assets/icon-64.png")),
    (128, include_bytes!("../assets/icon-128.png")),
    (256, include_bytes!("../assets/icon-256.png")),
    (512, include_bytes!("../assets/icon-512.png")),
];

/// Text of the `.desktop` entry that starts `exe`.
pub fn desktop_entry(exe: &Path) -> String {
    // Desktop Entry spec: quote the path if it has spaces or reserved characters.
    let exe = exe.to_string_lossy();
    let needs_quotes = exe
        .chars()
        .any(|c| c.is_whitespace() || "\"'\\><~|&;$*?#()`".contains(c));
    let exec = if needs_quotes {
        format!(
            "\"{}\"",
            exe.replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('`', "\\`")
                .replace('$', "\\$")
        )
    } else {
        exe.into_owned()
    };
    format!(
        "[Desktop Entry]\n\
         Type=Application\n\
         Version=1.0\n\
         Name=Amber Studio\n\
         GenericName=Volume viewer\n\
         Comment=3D volume viewer for STPT and OME-Zarr data\n\
         Exec={exec} %f\n\
         Icon=amber-studio\n\
         Terminal=false\n\
         Categories=Science;Graphics;Viewer;\n\
         StartupWMClass=amber-studio\n"
    )
}

/// Install icons, the menu entry and (if `~/Desktop` exists) a desktop button.
/// Returns the files written.
pub fn create_launcher() -> Result<Vec<PathBuf>> {
    let home = directories::BaseDirs::new().context("no home folder")?;
    let data = home.data_dir().to_path_buf(); // ~/.local/share
    let exe = std::env::current_exe().context("cannot find the running executable")?;
    let exe = exe.canonicalize().unwrap_or(exe);
    let mut written = Vec::new();

    for (size, bytes) in ICONS {
        let p = data
            .join("icons/hicolor")
            .join(format!("{size}x{size}"))
            .join("apps/amber-studio.png");
        write(&p, bytes)?;
        written.push(p);
    }
    let entry = desktop_entry(&exe);
    let menu = data.join("applications/amber-studio.desktop");
    write(&menu, entry.as_bytes())?;
    set_executable(&menu);
    written.push(menu);

    if let Some(desktop) =
        directories::UserDirs::new().and_then(|u| u.desktop_dir().map(Path::to_path_buf))
    {
        if desktop.is_dir() {
            let p = desktop.join("amber-studio.desktop");
            write(&p, entry.as_bytes())?;
            set_executable(&p);
            written.push(p);
        }
    }
    // Refresh caches where the tools exist; failures are harmless.
    let _ = std::process::Command::new("update-desktop-database")
        .arg(data.join("applications"))
        .status();
    let _ = std::process::Command::new("gtk-update-icon-cache")
        .args(["-f", "-t"])
        .arg(data.join("icons/hicolor"))
        .status();
    Ok(written)
}

fn write(p: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    std::fs::write(p, bytes).with_context(|| format!("writing {}", p.display()))
}

fn set_executable(p: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(m) = std::fs::metadata(p) {
        let mut perm = m.permissions();
        perm.set_mode(perm.mode() | 0o755);
        let _ = std::fs::set_permissions(p, perm);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_has_exec_and_icon() {
        let e = desktop_entry(Path::new("/opt/amber/amber-studio"));
        assert!(e.contains("Exec=/opt/amber/amber-studio %f\n"));
        assert!(e.contains("Icon=amber-studio\n"));
        assert!(e.starts_with("[Desktop Entry]\n"));
    }

    #[test]
    fn paths_with_spaces_are_quoted() {
        let e = desktop_entry(Path::new("/home/a b/amber-studio"));
        assert!(e.contains("Exec=\"/home/a b/amber-studio\" %f\n"));
    }
}
