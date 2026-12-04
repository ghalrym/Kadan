//! Reads a copied picture from the system clipboard.
//!
//! The Linux webview (WebKitGTK) does not hand pasted picture data to the page,
//! so the page asks the app for it. The Windows and macOS webviews deliver a
//! pasted picture to the page themselves and never need this.

/// The clipboard's picture as PNG, or `None` when it holds no picture.
#[cfg(target_os = "linux")]
pub async fn picture_png(app: &tauri::AppHandle) -> Result<Option<Vec<u8>>, String> {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    // GTK may only be used from the thread that runs the app's windows.
    app.run_on_main_thread(move || {
        let picture = gtk::Clipboard::get(&gtk::gdk::SELECTION_CLIPBOARD)
            .wait_for_image()
            .map(|image| {
                image
                    .save_to_bufferv("png", &[])
                    .map_err(|error| error.to_string())
            })
            .transpose();
        let _ = sender.send(picture);
    })
    .map_err(|error| error.to_string())?;
    receiver.await.map_err(|error| error.to_string())?
}

#[cfg(not(target_os = "linux"))]
pub async fn picture_png(_app: &tauri::AppHandle) -> Result<Option<Vec<u8>>, String> {
    Ok(None)
}
