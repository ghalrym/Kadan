fn main() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // Tauri v2 links TaskDialogIndirect (comctl32.dll v6). tauri_build embeds
        // the Common Controls v6 manifest in the app binary, but Cargo's unit test
        // executables do not inherit it and fail at startup with 0xc0000139.
        let manifest_path = std::path::PathBuf::from(
            std::env::var("CARGO_MANIFEST_DIR").expect("missing CARGO_MANIFEST_DIR"),
        )
        .join("tests-comctl32.manifest");
        println!("cargo:rustc-link-arg-tests=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-tests=/MANIFESTINPUT:{}",
            manifest_path.display()
        );
        println!("cargo:rerun-if-changed={}", manifest_path.display());
    }
    tauri_build::build()
}
