//! Build script: embed the application icon in the Windows executable, so
//! Explorer, the taskbar and shortcuts show it.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/icon.ico");
    #[cfg(windows)]
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/icon.ico")
            .set("ProductName", "Amber Studio")
            .set("FileDescription", "Amber Studio")
            .set("LegalCopyright", "Copyright (c) 2026 Tristan Whitmarsh");
        if let Err(e) = res.compile() {
            // A missing resource compiler should not break the build.
            println!("cargo:warning=could not embed the Windows icon: {e}");
        }
    }
}
