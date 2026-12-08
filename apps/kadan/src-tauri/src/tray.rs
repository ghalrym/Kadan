use crate::config::RunMode;
use std::sync::Mutex;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager};

const INITIAL_STATUS_TEXT: &str = "Kadan";

#[derive(Debug)]
struct TrayStatusTracker {
    last_text: Mutex<&'static str>,
}

impl TrayStatusTracker {
    fn new() -> Self {
        Self {
            last_text: Mutex::new(INITIAL_STATUS_TEXT),
        }
    }

    /// Transitions the tracked status text to `next` if it differs from the
    /// currently applied text, returning the previous text so failed UI updates
    /// can roll back and retry on the next tick.
    fn take_update(&self, next: &'static str) -> Option<&'static str> {
        let mut last = self.last_text.lock().unwrap_or_else(|e| e.into_inner());
        if *last == next {
            return None;
        }
        let previous = *last;
        *last = next;
        Some(previous)
    }

    fn rollback(&self, attempted: &'static str, previous: &'static str) {
        let mut last = self.last_text.lock().unwrap_or_else(|e| e.into_inner());
        if *last == attempted {
            *last = previous;
        }
    }
}

struct TrayStatus {
    item: MenuItem<tauri::Wry>,
    tracker: TrayStatusTracker,
}

pub fn should_hide_to_tray_on_close(
    mode: RunMode,
    has_active_server: bool,
    keep_available_in_background: bool,
) -> bool {
    mode == RunMode::Host || (has_active_server && keep_available_in_background)
}

pub fn setup_tray(app: &AppHandle) -> tauri::Result<()> {
    let status = MenuItem::with_id(app, "status", INITIAL_STATUS_TEXT, false, None::<&str>)?;
    let open = MenuItem::with_id(app, "open", "Open Kadan", true, None::<&str>)?;
    let sep = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, "quit", "Quit Kadan", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&status, &open, &sep, &quit])?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("Kadan")
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show_main_window(tray.app_handle());
            }
        })
        .on_menu_event(|app, event| match event.id.as_ref() {
            "open" => show_main_window(app),
            "quit" => app.exit(0),
            _ => {}
        });

    if let Some(img) = app.default_window_icon().cloned() {
        builder = builder.icon(img);
    }
    builder.build(app)?;
    app.manage(TrayStatus {
        item: status,
        tracker: TrayStatusTracker::new(),
    });
    Ok(())
}

fn status_text(
    mode: RunMode,
    has_server: bool,
    is_signed_in: bool,
    keep_available_in_background: bool,
) -> &'static str {
    match (mode, has_server, is_signed_in, keep_available_in_background) {
        (RunMode::Host, _, _, _) => "Running on this computer",
        (RunMode::Connect, false, _, _) => "Choose where Kadan runs",
        (RunMode::Connect, true, false, _) => "Sign in to run tasks here",
        (RunMode::Connect, true, true, true) => "Ready for tasks",
        (RunMode::Connect, true, true, false) => "Ready for tasks while Kadan is open",
    }
}

pub fn update_status(
    app: &AppHandle,
    mode: RunMode,
    has_server: bool,
    keep_available_in_background: bool,
    is_signed_in: bool,
) {
    let Some(status) = app.try_state::<TrayStatus>() else {
        return;
    };
    let text = status_text(mode, has_server, is_signed_in, keep_available_in_background);
    let Some(previous) = status.tracker.take_update(text) else {
        return;
    };
    let app = app.clone();
    let handle = app.clone();
    if let Err(error) = app.run_on_main_thread(move || {
        if let Some(status) = handle.try_state::<TrayStatus>() {
            if let Err(error) = status.item.set_text(text) {
                status.tracker.rollback(text, previous);
                eprintln!("Could not update the tray menu: {error}");
            }
        }
    }) {
        status.tracker.rollback(text, previous);
        eprintln!("Could not update the tray menu: {error}");
    }
}

pub fn show_main_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosting_always_stays_in_the_tray() {
        assert!(should_hide_to_tray_on_close(RunMode::Host, false, false));
    }

    #[test]
    fn connecting_stays_in_the_tray_only_with_a_server_and_background_enabled() {
        assert!(should_hide_to_tray_on_close(RunMode::Connect, true, true));
        assert!(!should_hide_to_tray_on_close(RunMode::Connect, true, false));
        assert!(!should_hide_to_tray_on_close(RunMode::Connect, false, true));
        assert!(!should_hide_to_tray_on_close(
            RunMode::Connect,
            false,
            false
        ));
    }

    #[test]
    fn running_on_this_computer_shows_where_kadan_runs() {
        for flags in [false, true] {
            assert_eq!(
                status_text(RunMode::Host, flags, flags, flags),
                "Running on this computer"
            );
        }
    }

    #[test]
    fn another_computer_without_a_choice_asks_where_kadan_runs() {
        assert_eq!(
            status_text(RunMode::Connect, false, true, true),
            "Choose where Kadan runs"
        );
    }

    #[test]
    fn another_computer_status_follows_sign_in_and_background_setting() {
        assert_eq!(
            status_text(RunMode::Connect, true, false, true),
            "Sign in to run tasks here"
        );
        assert_eq!(
            status_text(RunMode::Connect, true, true, true),
            "Ready for tasks"
        );
        assert_eq!(
            status_text(RunMode::Connect, true, true, false),
            "Ready for tasks while Kadan is open"
        );
    }

    #[test]
    fn tracker_skips_identical_updates_and_applies_transitions() {
        let tracker = TrayStatusTracker::new();

        // First real status always differs from the initial "Kadan" menu label.
        assert_eq!(
            tracker.take_update("Running on this computer"),
            Some(INITIAL_STATUS_TEXT)
        );
        // Repeated identical status updates are skipped.
        assert_eq!(tracker.take_update("Running on this computer"), None);
        assert_eq!(tracker.take_update("Running on this computer"), None);

        // Actual transitions update the stored text, then deduplicate again.
        assert_eq!(
            tracker.take_update("Ready for tasks"),
            Some("Running on this computer")
        );
        assert_eq!(tracker.take_update("Ready for tasks"), None);

        // Transitioning back to an earlier status applies again.
        assert_eq!(
            tracker.take_update("Running on this computer"),
            Some("Ready for tasks")
        );
        assert_eq!(tracker.take_update("Running on this computer"), None);
    }

    #[test]
    fn tracker_rollback_allows_retry_without_clobbering_newer_transitions() {
        let tracker = TrayStatusTracker::new();

        let previous = tracker
            .take_update("Running on this computer")
            .expect("first update should apply");
        tracker.rollback("Running on this computer", previous);

        // After rollback, the same status is accepted again.
        assert_eq!(
            tracker.take_update("Running on this computer"),
            Some(INITIAL_STATUS_TEXT)
        );

        // A stale rollback from an older attempt does not clobber a newer state.
        let prev_ready = tracker
            .take_update("Ready for tasks")
            .expect("transition should apply");
        tracker.rollback("Running on this computer", INITIAL_STATUS_TEXT);
        assert_eq!(tracker.take_update("Ready for tasks"), None);

        // Rolling back the current state still works as expected.
        tracker.rollback("Ready for tasks", prev_ready);
        assert_eq!(
            tracker.take_update("Ready for tasks"),
            Some("Running on this computer")
        );
    }
}
