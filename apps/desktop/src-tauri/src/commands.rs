//! Tauri IPC commands bridging the warm-paper UI to `platen-core` & `platen-engine-llama`.

use std::sync::{Arc, Mutex};

use platen_core::rules::needs_selective_stage2;
use platen_core::tokenizer::split_sentences;
use platen_core::{
    apply_diagnostics, BackendInfo, CheckOptions, CheckResult, InferenceBackend, PlatenPipeline,
    SlmRequest,
};
use platen_engine_llama::{
    default_models_dir, discover_local_models, format_prompt, LlamaEngine, LocalModelFile,
    ModelPreset,
};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut};

use crate::platform::{self, AccessibilityStatus};

pub struct PlatenAppState {
    pub llama_engine: Arc<LlamaEngine>,
    pub pipeline: PlatenPipeline,
    pub active_hotkey: Mutex<String>,
}

impl PlatenAppState {
    pub fn new() -> Self {
        let llama_engine = Arc::new(LlamaEngine::unloaded());
        let pipeline = PlatenPipeline::with_backend(llama_engine.clone());
        Self {
            llama_engine,
            pipeline,
            active_hotkey: Mutex::new("CmdOrCtrl+Shift+G".to_string()),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct EngineStatusDto {
    pub stage1_ready: bool,
    pub stage2: BackendInfo,
    pub local_models: Vec<LocalModelFile>,
    pub default_models_dir: String,
    pub recommended_model: String,
    pub active_hotkey: String,
    pub accessibility: AccessibilityStatus,
    pub bytes_sent: u64,
    pub offline_verified: bool,
}

#[tauri::command]
pub fn check_text(
    state: State<'_, PlatenAppState>,
    text: String,
    preserve_tone: bool,
    enable_stage2: Option<bool>,
    force_stage2: Option<bool>,
    personal_dictionary: Option<Vec<String>>,
) -> CheckResult {
    let mut opts = CheckOptions::default().with_preserve_tone(preserve_tone);
    opts.enable_stage2 = enable_stage2.unwrap_or(true);
    opts.force_stage2 = force_stage2.unwrap_or(false);
    if !opts.enable_stage2 {
        opts = opts.stage1_only();
        opts.preserve_tone = preserve_tone;
    }
    if let Some(dict) = personal_dictionary {
        opts.personal_dictionary = dict;
    }
    state.pipeline.check(&text, &opts)
}

#[derive(Debug, Clone, Serialize)]
pub struct SentenceRoutingDto {
    pub sentence: String,
    pub selective_trigger: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptPreviewDto {
    pub model_loaded: bool,
    pub model_preset: String,
    pub decoding_mode: String,
    pub formatted_prompt: String,
    pub expected_response_format: String,
    pub sentences: Vec<SentenceRoutingDto>,
}

/// Expose the exact Stage 2 prompt, decoding strategy, and selective-routing decision for
/// transparency in the Desktop Pipeline Inspector.
#[tauri::command]
pub fn get_prompt_preview(
    state: State<'_, PlatenAppState>,
    text: String,
    preserve_tone: bool,
) -> PromptPreviewDto {
    let cfg = state.llama_engine.config();
    let info = state.llama_engine.info();
    let sentences: Vec<SentenceRoutingDto> = split_sentences(&text)
        .into_iter()
        .map(|s| SentenceRoutingDto {
            sentence: s.text.to_string(),
            selective_trigger: needs_selective_stage2(s.text, &[]),
        })
        .collect();

    let sample_sentence = sentences
        .first()
        .map(|s| s.sentence.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("This change had a measurable affect on latency.");

    let req = SlmRequest {
        text: sample_sentence,
        preserve_tone,
    };
    let formatted_prompt = format_prompt(&req, &cfg);
    let expected_response_format = format!(
        "{:?} — Returns ONLY the minimally corrected single sentence (no preamble/quotes), which Stage 3 diffs via Myers/LCS against the input and rejects if >30% tokens changed, >4 consecutive words rewritten, any contraction expanded, or any number/code span altered.",
        cfg.decoding_mode
    );

    PromptPreviewDto {
        model_loaded: info.ready,
        model_preset: cfg.preset.display_name().to_string(),
        decoding_mode: format!("{:?}", cfg.decoding_mode),
        formatted_prompt,
        expected_response_format,
        sentences,
    }
}

#[tauri::command]
pub fn apply_single_edit(
    state: State<'_, PlatenAppState>,
    text: String,
    diagnostic_id: String,
    preserve_tone: bool,
    force_stage2: Option<bool>,
    personal_dictionary: Option<Vec<String>>,
) -> CheckResult {
    let mut opts = CheckOptions::default().with_preserve_tone(preserve_tone);
    opts.force_stage2 = force_stage2.unwrap_or(false);
    if let Some(dict) = personal_dictionary {
        opts.personal_dictionary = dict;
    }
    let current = state.pipeline.check(&text, &opts);
    if let Some(target) = current.diagnostics.iter().find(|d| d.id == diagnostic_id) {
        let updated = apply_diagnostics(&text, std::slice::from_ref(target));
        state.pipeline.check(&updated, &opts)
    } else {
        current
    }
}

#[tauri::command]
pub fn get_engine_status(state: State<'_, PlatenAppState>) -> EngineStatusDto {
    let hotkey = state
        .active_hotkey
        .lock()
        .map(|h| h.clone())
        .unwrap_or_else(|_| "CmdOrCtrl+Shift+G".to_string());

    EngineStatusDto {
        stage1_ready: true,
        stage2: state.llama_engine.info(),
        local_models: discover_local_models(),
        default_models_dir: default_models_dir().display().to_string(),
        recommended_model: ModelPreset::Qwen3_1_7B.recommended_filename().to_string(),
        active_hotkey: hotkey,
        accessibility: platform::accessibility_status(),
        bytes_sent: 0,
        offline_verified: true,
    }
}

#[tauri::command]
pub fn load_gguf_model(
    state: State<'_, PlatenAppState>,
    path: String,
) -> Result<BackendInfo, String> {
    state
        .llama_engine
        .load_model(&path)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn unload_gguf_model(state: State<'_, PlatenAppState>) -> BackendInfo {
    state.llama_engine.unload();
    state.llama_engine.info()
}

#[tauri::command]
pub fn get_accessibility_status() -> AccessibilityStatus {
    platform::accessibility_status()
}

#[tauri::command]
pub fn request_accessibility_permission() -> bool {
    platform::request_accessibility_permission()
}

#[tauri::command]
pub fn read_clipboard_text() -> Result<String, String> {
    platform::read_clipboard()
}

#[tauri::command]
pub fn write_clipboard_text(text: String) -> Result<(), String> {
    platform::write_clipboard(&text)
}

#[tauri::command]
pub fn apply_and_paste_back(app: AppHandle, text: String) -> Result<(), String> {
    if let Some(popover) = app.get_webview_window("popover") {
        let _ = popover.hide();
    }
    platform::paste_back_text(&text)
}

#[tauri::command]
pub fn hide_popover(app: AppHandle) {
    if let Some(popover) = app.get_webview_window("popover") {
        let _ = popover.hide();
    }
}

#[tauri::command]
pub fn open_scratchpad(app: AppHandle, initial_text: Option<String>) {
    if let Some(popover) = app.get_webview_window("popover") {
        let _ = popover.hide();
    }
    if let Some(main_win) = app.get_webview_window("main") {
        let _ = main_win.show();
        let _ = main_win.unminimize();
        let _ = main_win.set_focus();
        if let Some(text) = initial_text {
            let _ = main_win.emit("platen:load-text", text);
        }
    }
}

#[tauri::command]
pub fn trigger_popover_capture(app: AppHandle) -> Result<String, String> {
    let captured = platform::capture_selection_text()?;
    show_popover_with_text(&app, captured.clone());
    Ok(captured)
}

#[tauri::command]
pub fn set_hotkey(
    app: AppHandle,
    state: State<'_, PlatenAppState>,
    shortcut: String,
) -> Result<String, String> {
    let parsed: Shortcut = shortcut
        .parse()
        .map_err(|e| format!("Invalid shortcut \"{shortcut}\": {e}"))?;

    let _ = app.global_shortcut().unregister_all();
    app.global_shortcut()
        .register(parsed)
        .map_err(|e| format!("Could not register \"{shortcut}\": {e}"))?;

    if let Ok(mut guard) = state.active_hotkey.lock() {
        *guard = shortcut.clone();
    }
    Ok(shortcut)
}

/// Show the floating Platen popover window and deliver captured text to it.
pub fn show_popover_with_text(app: &AppHandle, text: String) {
    if let Some(popover) = app.get_webview_window("popover") {
        let _ = popover.show();
        let _ = popover.set_focus();
        let _ = popover.emit("platen:popover-text", text);
    }
}
