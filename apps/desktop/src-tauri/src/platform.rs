//! OS-level integration for Platen Desktop:
//! - macOS Accessibility permission detection & native onboarding prompt
//! - Non-destructive clipboard save/restore (`arboard`)
//! - Selected-text capture & paste-back to the frontmost desktop app

use std::thread;
use std::time::Duration;

use arboard::Clipboard;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct AccessibilityStatus {
    pub platform: String,
    pub granted: bool,
    pub instructions: String,
}

#[cfg(target_os = "macos")]
mod macos_ffi {
    use std::ffi::c_void;

    type CFStringRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFBooleanRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CGEventSourceRef = *const c_void;
    type CGEventRef = *const c_void;

    const K_CG_HID_EVENT_TAP: u32 = 0;
    const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;
    const KEYCODE_C: u16 = 8;
    const KEYCODE_V: u16 = 9;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXIsProcessTrustedWithOptions(options: CFDictionaryRef) -> bool;
        static kAXTrustedCheckOptionPrompt: CFStringRef;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        static kCFBooleanTrue: CFBooleanRef;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        fn CFDictionaryCreate(
            allocator: CFAllocatorRef,
            keys: *const CFTypeRef,
            values: *const CFTypeRef,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> CFDictionaryRef;
        fn CFRelease(cf: CFTypeRef);
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventCreateKeyboardEvent(
            source: CGEventSourceRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CGEventRef;
        fn CGEventSetFlags(event: CGEventRef, flags: u64);
        fn CGEventPost(tap: u32, event: CGEventRef);
    }

    pub fn is_trusted() -> bool {
        // SAFETY: Pure C status query from Apple ApplicationServices framework.
        unsafe { AXIsProcessTrusted() }
    }

    pub fn prompt_permission() -> bool {
        // SAFETY: Standard CoreFoundation CFDictionary + AXIsProcessTrustedWithOptions call.
        unsafe {
            let keys = [kAXTrustedCheckOptionPrompt as CFTypeRef];
            let values = [kCFBooleanTrue as CFTypeRef];
            let dict = CFDictionaryCreate(
                std::ptr::null(),
                keys.as_ptr(),
                values.as_ptr(),
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            let trusted = AXIsProcessTrustedWithOptions(dict);
            if !dict.is_null() {
                CFRelease(dict);
            }
            trusted
        }
    }

    pub fn send_cmd_key(keycode: u16) -> Result<(), String> {
        if !is_trusted() {
            return Err("macOS Accessibility permission is required to capture or paste text into other apps.".to_string());
        }
        // SAFETY: Creates and posts standard macOS synthetic Command+key events, then releases them.
        unsafe {
            let down = CGEventCreateKeyboardEvent(std::ptr::null(), keycode, true);
            let up = CGEventCreateKeyboardEvent(std::ptr::null(), keycode, false);
            if down.is_null() || up.is_null() {
                if !down.is_null() {
                    CFRelease(down);
                }
                if !up.is_null() {
                    CFRelease(up);
                }
                return Err("Failed to allocate CoreGraphics keyboard event.".to_string());
            }
            CGEventSetFlags(down, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventSetFlags(up, K_CG_EVENT_FLAG_MASK_COMMAND);
            CGEventPost(K_CG_HID_EVENT_TAP, down);
            CGEventPost(K_CG_HID_EVENT_TAP, up);
            CFRelease(down);
            CFRelease(up);
        }
        Ok(())
    }

    pub fn send_cmd_c() -> Result<(), String> {
        send_cmd_key(KEYCODE_C)
    }

    pub fn send_cmd_v() -> Result<(), String> {
        send_cmd_key(KEYCODE_V)
    }
}

pub fn accessibility_status() -> AccessibilityStatus {
    #[cfg(target_os = "macos")]
    {
        let granted = macos_ffi::is_trusted();
        AccessibilityStatus {
            platform: "macos".to_string(),
            granted,
            instructions: if granted {
                "Accessibility permission granted. Global hotkey capture & paste-back are active."
                    .to_string()
            } else {
                "Grant Platen access in System Settings → Privacy & Security → Accessibility to enable instant selected-text capture and paste-back across apps.".to_string()
            },
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        AccessibilityStatus {
            platform: std::env::consts::OS.to_string(),
            granted: true,
            instructions: "Desktop global shortcut & clipboard integration ready.".to_string(),
        }
    }
}

pub fn request_accessibility_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        let trusted = macos_ffi::prompt_permission();
        if !trusted {
            let _ = std::process::Command::new("open")
                .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
                .spawn();
        }
        trusted
    }

    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn read_clipboard() -> Result<String, String> {
    let mut clipboard = Clipboard::new().map_err(|e| format!("Clipboard unavailable: {e}"))?;
    clipboard
        .get_text()
        .map_err(|e| format!("Could not read clipboard text: {e}"))
}

pub fn write_clipboard(text: &str) -> Result<(), String> {
    let mut clipboard = Clipboard::new().map_err(|e| format!("Clipboard unavailable: {e}"))?;
    clipboard
        .set_text(text.to_string())
        .map_err(|e| format!("Could not write clipboard text: {e}"))
}

/// Non-destructively capture selected text from the frontmost app using Cmd+C + clipboard sentinel,
/// restoring the user's previous clipboard contents immediately afterward.
pub fn capture_selection_text() -> Result<String, String> {
    let mut clipboard = Clipboard::new().map_err(|e| format!("Clipboard unavailable: {e}"))?;
    let previous = clipboard.get_text().ok();

    #[cfg(target_os = "macos")]
    {
        if macos_ffi::is_trusted() {
            // Put a unique in-memory sentinel so we know whether Cmd+C actually copied a selection.
            let sentinel = "__PLATEN_SELECTION_SENTINEL__";
            let _ = clipboard.set_text(sentinel.to_string());
            let _ = macos_ffi::send_cmd_c();
            thread::sleep(Duration::from_millis(95));

            let copied = clipboard.get_text().ok();
            // Always restore user's prior clipboard so Platen stays invisible.
            if let Some(prev) = previous.clone() {
                let _ = clipboard.set_text(prev);
            }

            if let Some(text) = copied {
                if text != sentinel && !text.trim().is_empty() {
                    return Ok(text);
                }
            }
        }
    }

    // Fallback when Accessibility isn't granted yet or no text is highlighted: use current clipboard text.
    Ok(previous.unwrap_or_default())
}

/// Paste corrected text back into the previously active app and restore the user's prior clipboard.
pub fn paste_back_text(text: &str) -> Result<(), String> {
    let mut clipboard = Clipboard::new().map_err(|e| format!("Clipboard unavailable: {e}"))?;
    let previous = clipboard.get_text().ok();
    clipboard
        .set_text(text.to_string())
        .map_err(|e| format!("Failed to stage corrected text in clipboard: {e}"))?;

    #[cfg(target_os = "macos")]
    {
        // Give macOS a brief beat to return focus after the popover hides.
        thread::sleep(Duration::from_millis(120));
        macos_ffi::send_cmd_v()?;

        // Restore the user's original clipboard shortly after paste completes.
        if let Some(prev) = previous {
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(280));
                if let Ok(mut cb) = Clipboard::new() {
                    let _ = cb.set_text(prev);
                }
            });
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = previous;
        Ok(())
    }
}
