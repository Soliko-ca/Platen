//! Platen Desktop (Tauri v2) — Global Hotkey Popover, System Tray, and Local Scratchpad.

mod commands;
mod platform;

use commands::{
    apply_and_paste_back, apply_single_edit, check_text, get_accessibility_status,
    get_engine_status, get_prompt_preview, hide_popover, load_gguf_model, open_scratchpad,
    read_clipboard_text, request_accessibility_permission, set_hotkey, show_popover_with_text,
    trigger_popover_capture, unload_gguf_model, write_clipboard_text, PlatenAppState,
};
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::Manager;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app_state = PlatenAppState::new();

    tauri::Builder::default()
        .manage(app_state)
        .plugin(tauri_plugin_dialog::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _shortcut, event| {
                    if event.state() == ShortcutState::Pressed {
                        let app_handle = app.clone();
                        std::thread::spawn(move || {
                            let captured = platform::capture_selection_text().unwrap_or_default();
                            show_popover_with_text(&app_handle, captured);
                        });
                    }
                })
                .build(),
        )
        .setup(|app| {
            // Register default global shortcut (Cmd/Ctrl+Shift+G) — gracefully ignore if OS blocks
            // prior to Accessibility approval so the scratchpad & tray still work smoothly.
            if let Ok(default_shortcut) = "CmdOrCtrl+Shift+G".parse::<Shortcut>() {
                let _ = app.global_shortcut().register(default_shortcut);
            }

            // Build System Tray Menu.
            let status_item = MenuItem::with_id(
                app,
                "status",
                "Platen • 100% Local • 0 bytes sent",
                false,
                None::<&str>,
            )?;
            let sep1 = PredefinedMenuItem::separator(app)?;
            let quick_fix = MenuItem::with_id(
                app,
                "quick_fix",
                "Quick Fix Selection (⌘⇧G)",
                true,
                None::<&str>,
            )?;
            let scratchpad = MenuItem::with_id(
                app,
                "open_scratchpad",
                "Open Scratchpad",
                true,
                None::<&str>,
            )?;
            let sep2 = PredefinedMenuItem::separator(app)?;
            let quit = MenuItem::with_id(app, "quit", "Quit Platen", true, None::<&str>)?;

            let menu = Menu::with_items(
                app,
                &[&status_item, &sep1, &quick_fix, &scratchpad, &sep2, &quit],
            )?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("Platen — 100% Local • 0 bytes sent")
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "quick_fix" => {
                        let handle = app.clone();
                        std::thread::spawn(move || {
                            let captured = platform::capture_selection_text().unwrap_or_default();
                            show_popover_with_text(&handle, captured);
                        });
                    }
                    "open_scratchpad" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.unminimize();
                            let _ = win.set_focus();
                        }
                    }
                    "quit" => {
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.unminimize();
                            let _ = win.set_focus();
                        }
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _tray = tray_builder.build(app)?;

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_text,
            apply_single_edit,
            get_engine_status,
            get_prompt_preview,
            load_gguf_model,
            unload_gguf_model,
            get_accessibility_status,
            request_accessibility_permission,
            read_clipboard_text,
            write_clipboard_text,
            apply_and_paste_back,
            hide_popover,
            open_scratchpad,
            trigger_popover_capture,
            set_hotkey,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Platen desktop application");
}
