//! Local `llama-cpp-2` (Metal/CPU) implementation of `platen_core::InferenceBackend`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use platen_core::{BackendError, BackendInfo, InferenceBackend, SlmRequest, SlmResponse};
use thiserror::Error;

use crate::config::{DecodingMode, LlamaModelConfig};
use crate::prompt::{
    format_prompt, parse_minimal_sentence_response, parse_slm_json_response, EDIT_ARRAY_GBNF,
};

#[derive(Debug, Error)]
pub enum LlamaEngineError {
    #[error("No local GGUF model path configured")]
    NoModelConfigured,
    #[error("Local GGUF model file not found: {0}")]
    ModelNotFound(PathBuf),
    #[error("llama-cpp-2 native support is disabled (enable `llama-native` feature)")]
    NativeDisabled,
    #[error("llama.cpp backend error: {0}")]
    Backend(String),
}

#[cfg(feature = "llama-native")]
mod native {
    use std::num::NonZeroU32;
    use std::path::Path;
    use std::sync::OnceLock;

    use llama_cpp_2::context::params::LlamaContextParams;
    use llama_cpp_2::context::LlamaContext;
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::sampling::LlamaSampler;
    use llama_cpp_2::token::LlamaToken;

    use super::LlamaEngineError;
    use crate::config::{DecodingMode, LlamaModelConfig};
    use crate::prompt::EDIT_ARRAY_GBNF;

    static LLAMA_BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();

    fn global_backend() -> Result<&'static LlamaBackend, LlamaEngineError> {
        let res = LLAMA_BACKEND.get_or_init(|| {
            let mut backend = LlamaBackend::init().map_err(|e| e.to_string())?;
            if std::env::var_os("PLATEN_DEBUG_SLM").is_none() {
                backend.void_logs();
            }
            Ok(backend)
        });
        match res {
            Ok(b) => Ok(b),
            Err(msg) => Err(LlamaEngineError::Backend(msg.clone())),
        }
    }

    /// Holds a loaded `LlamaModel` alongside one persistent reusable `LlamaContext` + KV prefix
    /// token cache so repeated checks skip reallocating Metal KV buffers and reuse the shared
    /// system/few-shot prompt prefix in sub-millisecond time.
    pub struct LoadedModel {
        // Drop order matters: `ctx` borrows from `model_ptr`, so `ctx` is dropped explicitly first.
        ctx: Option<LlamaContext<'static>>,
        model_ptr: *mut LlamaModel,
        pub path_display: String,
        pub using_gpu: bool,
        last_prompt_tokens: Vec<LlamaToken>,
    }

    impl Drop for LoadedModel {
        fn drop(&mut self) {
            // Drop context before freeing the owning LlamaModel allocation.
            self.ctx = None;
            if !self.model_ptr.is_null() {
                // SAFETY: `model_ptr` was allocated with `Box::into_raw` in `load_model` and `ctx` is already dropped.
                unsafe {
                    drop(Box::from_raw(self.model_ptr));
                }
                self.model_ptr = std::ptr::null_mut();
            }
        }
    }

    // SAFETY: `LoadedModel` is wrapped in a `Mutex` inside `LlamaEngine` so all access is serialized.
    unsafe impl Send for LoadedModel {}

    pub fn load_model(
        path: &Path,
        config: &LlamaModelConfig,
    ) -> Result<LoadedModel, LlamaEngineError> {
        let backend = global_backend()?;
        let path_display = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model.gguf")
            .to_string();

        let make_ctx_params = |use_gpu: bool| {
            LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(config.n_ctx.max(2048)))
                .with_n_batch(2048)
                .with_offload_kqv(use_gpu)
                .with_n_threads(config.n_threads as i32)
                .with_n_threads_batch(config.n_threads as i32)
        };

        // Try GPU offloading first when configured; automatically fall back to CPU if GPU
        // device initialization is unavailable.
        if config.n_gpu_layers > 0 {
            let gpu_params = LlamaModelParams::default().with_n_gpu_layers(config.n_gpu_layers);
            if let Ok(model) = LlamaModel::load_from_file(backend, path, &gpu_params) {
                let model_ptr = Box::into_raw(Box::new(model));
                // SAFETY: `model_ptr` remains pinned at this heap address until `LoadedModel::drop` after `ctx` drops.
                let model_ref: &'static LlamaModel = unsafe { &*model_ptr };
                if let Ok(ctx) = model_ref.new_context(backend, make_ctx_params(true)) {
                    return Ok(LoadedModel {
                        ctx: Some(ctx),
                        model_ptr,
                        path_display,
                        using_gpu: true,
                        last_prompt_tokens: Vec::new(),
                    });
                }
                unsafe {
                    drop(Box::from_raw(model_ptr));
                }
            }
        }

        let cpu_params = LlamaModelParams::default().with_n_gpu_layers(0);
        let model = LlamaModel::load_from_file(backend, path, &cpu_params)
            .map_err(|e| LlamaEngineError::Backend(format!("Failed to load GGUF model: {e}")))?;
        let model_ptr = Box::into_raw(Box::new(model));
        let model_ref: &'static LlamaModel = unsafe { &*model_ptr };
        let ctx = match model_ref.new_context(backend, make_ctx_params(false)) {
            Ok(c) => c,
            Err(e) => {
                unsafe {
                    drop(Box::from_raw(model_ptr));
                }
                return Err(LlamaEngineError::Backend(format!(
                    "Failed to create context: {e}"
                )));
            }
        };

        Ok(LoadedModel {
            ctx: Some(ctx),
            model_ptr,
            path_display,
            using_gpu: false,
            last_prompt_tokens: Vec::new(),
        })
    }

    pub fn infer_text(
        loaded: &mut LoadedModel,
        prompt: &str,
        input_len_chars: usize,
        config: &LlamaModelConfig,
    ) -> Result<String, LlamaEngineError> {
        // SAFETY: `loaded.model_ptr` is heap-pinned and outlives this function; splitting the
        // raw pointer dereference avoids aliasing `&loaded` while mutably borrowing `loaded.ctx`.
        let model: &LlamaModel = unsafe { &*loaded.model_ptr };
        let vocab = model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), true, true);

        if tokens.is_empty() {
            return Ok(String::new());
        }

        // Reuse longest common KV prefix (shared system prompt + few-shot examples).
        let mut common_len = loaded
            .last_prompt_tokens
            .iter()
            .zip(tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        // Always feed at least the last prompt token so logits are freshly computed.
        common_len = common_len.min(tokens.len().saturating_sub(1));

        let ctx = loaded
            .ctx
            .as_mut()
            .ok_or_else(|| LlamaEngineError::Backend("Missing LlamaContext".to_string()))?;

        if common_len > 0 {
            let trimmed = ctx
                .clear_kv_cache_seq(Some(0), Some(common_len as u32), None)
                .unwrap_or(false);
            if !trimmed {
                ctx.clear_kv_cache();
                common_len = 0;
            }
        } else {
            ctx.clear_kv_cache();
        }

        let suffix = &tokens[common_len..];
        let batch_cap = suffix.len().max(512);
        let mut batch = LlamaBatch::new(batch_cap, 1);
        let last_idx = suffix.len() - 1;
        for (offset, &tok) in suffix.iter().enumerate() {
            let pos = (common_len + offset) as i32;
            batch
                .add(tok, pos, &[0], offset == last_idx)
                .map_err(|e| LlamaEngineError::Backend(format!("Batch add failed: {e}")))?;
        }

        ctx.decode(&mut batch)
            .map_err(|e| LlamaEngineError::Backend(format!("Prefill decode failed: {e}")))?;

        let use_gbnf =
            config.decoding_mode == DecodingMode::GbnfJson && config.use_gbnf_grammar;

        // Deterministic greedy decoding (temp=0, no repeat penalty) prevents synonym drift.
        let mut sampler = if use_gbnf {
            let grammar = LlamaSampler::grammar(model, EDIT_ARRAY_GBNF, "root")
                .map_err(|e| LlamaEngineError::Backend(format!("GBNF grammar init failed: {e}")))?;
            LlamaSampler::chain([grammar, LlamaSampler::greedy()], true)
        } else {
            LlamaSampler::greedy()
        };

        let token_budget = match config.decoding_mode {
            DecodingMode::MinimalEditSentence => {
                ((input_len_chars / 3) as u32 + 32).clamp(48, config.max_tokens)
            }
            DecodingMode::GbnfJson => config.max_tokens,
        };

        let mut output_bytes: Vec<u8> = Vec::with_capacity(256);
        let prompt_len = tokens.len() as i32;

        for (n_cur, _) in (prompt_len..).zip(0..token_budget) {
            // Note: `llama_sampler_sample` already calls `llama_sampler_accept` internally;
            // calling `sampler.accept(token)` again would double-advance GBNF grammar state.
            let token = sampler.sample(ctx, batch.n_tokens() - 1);

            if vocab.is_eog(token) {
                break;
            }

            vocab.token_to_piece_into(token, &mut output_bytes, false, None);

            if let Ok(so_far) = std::str::from_utf8(&output_bytes) {
                match config.decoding_mode {
                    DecodingMode::GbnfJson => {
                        if is_balanced_json_object(so_far) {
                            break;
                        }
                    }
                    DecodingMode::MinimalEditSentence => {
                        if !so_far.trim().is_empty() && so_far.ends_with('\n') {
                            break;
                        }
                    }
                }
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| LlamaEngineError::Backend(format!("Decode step batch failed: {e}")))?;

            ctx.decode(&mut batch)
                .map_err(|e| LlamaEngineError::Backend(format!("Decode step failed: {e}")))?;
        }

        // Save prompt prefix tokens so the next sentence reuses the shared system+few-shot KV cache!
        loaded.last_prompt_tokens = tokens;

        Ok(String::from_utf8_lossy(&output_bytes).into_owned())
    }

    fn is_balanced_json_object(s: &str) -> bool {
        let trimmed = s.trim();
        if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
            return false;
        }
        let mut depth = 0i32;
        let mut in_string = false;
        let mut escaped = false;
        for ch in trimmed.chars() {
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
}

struct EngineInner {
    config: LlamaModelConfig,
    #[cfg(feature = "llama-native")]
    loaded: Option<native::LoadedModel>,
    #[cfg(not(feature = "llama-native"))]
    loaded_name: Option<String>,
}

/// Thread-safe Stage 2 local SLM inference engine powered by `llama-cpp-2` (Metal on macOS).
pub struct LlamaEngine {
    inner: Mutex<EngineInner>,
}

impl Default for LlamaEngine {
    fn default() -> Self {
        Self::unloaded()
    }
}

impl LlamaEngine {
    /// Construct an engine with no model loaded yet (Stage 1 rules still run seamlessly).
    pub fn unloaded() -> Self {
        Self {
            inner: Mutex::new(EngineInner {
                config: LlamaModelConfig::default(),
                #[cfg(feature = "llama-native")]
                loaded: None,
                #[cfg(not(feature = "llama-native"))]
                loaded_name: None,
            }),
        }
    }

    /// Construct and immediately load a local `.gguf` file from disk.
    pub fn from_config(config: LlamaModelConfig) -> Result<Self, LlamaEngineError> {
        let engine = Self::unloaded();
        if let Some(path) = config.model_path.clone() {
            engine.load_model_with_config(&path, config)?;
        }
        Ok(engine)
    }

    /// Load (or hot-swap) a local `.gguf` model file into memory / Metal GPU.
    pub fn load_model(&self, path: impl AsRef<Path>) -> Result<BackendInfo, LlamaEngineError> {
        let cfg = LlamaModelConfig::from_path(path.as_ref());
        self.load_model_with_config(path.as_ref(), cfg)
    }

    pub fn load_model_with_config(
        &self,
        path: &Path,
        mut config: LlamaModelConfig,
    ) -> Result<BackendInfo, LlamaEngineError> {
        if !path.is_file() {
            return Err(LlamaEngineError::ModelNotFound(path.to_path_buf()));
        }
        config.model_path = Some(path.to_path_buf());

        #[cfg(feature = "llama-native")]
        {
            let loaded = native::load_model(path, &config)?;
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| LlamaEngineError::Backend("Engine lock poisoned".to_string()))?;
            guard.config = config;
            guard.loaded = Some(loaded);
            drop(guard);
            Ok(self.info())
        }

        #[cfg(not(feature = "llama-native"))]
        {
            let _ = config;
            Err(LlamaEngineError::NativeDisabled)
        }
    }

    /// Unload the active GGUF model and free Metal/RAM buffers immediately.
    pub fn unload(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            #[cfg(feature = "llama-native")]
            {
                guard.loaded = None;
            }
            #[cfg(not(feature = "llama-native"))]
            {
                guard.loaded_name = None;
            }
            guard.config.model_path = None;
        }
    }

    /// Return the active GBNF grammar string used to constrain SLM outputs.
    pub fn gbnf_grammar() -> &'static str {
        EDIT_ARRAY_GBNF
    }

    /// Return current model configuration snapshot.
    pub fn config(&self) -> LlamaModelConfig {
        self.inner
            .lock()
            .map(|g| g.config.clone())
            .unwrap_or_default()
    }
}

impl InferenceBackend for LlamaEngine {
    fn info(&self) -> BackendInfo {
        let accelerator = if cfg!(all(feature = "llama-native", target_os = "macos")) {
            "Apple Metal (llama-cpp-2)"
        } else if cfg!(feature = "cuda") {
            "CUDA (llama-cpp-2)"
        } else if cfg!(feature = "vulkan") {
            "Vulkan (llama-cpp-2)"
        } else if cfg!(feature = "llama-native") {
            "CPU (llama-cpp-2)"
        } else {
            "Disabled (Stage 1 only)"
        };

        let Ok(guard) = self.inner.lock() else {
            return BackendInfo {
                name: "llama-cpp-2".to_string(),
                model_name: None,
                ready: false,
                hardware_accelerator: accelerator.to_string(),
                supports_gbnf: cfg!(feature = "llama-native"),
            };
        };

        #[cfg(feature = "llama-native")]
        let (ready, model_name, active_accel) = match &guard.loaded {
            Some(m) => {
                let accel = if m.using_gpu {
                    accelerator
                } else {
                    "CPU (llama-cpp-2)"
                };
                (true, Some(m.path_display.clone()), accel)
            }
            None => (false, None, accelerator),
        };

        #[cfg(not(feature = "llama-native"))]
        let (ready, model_name, active_accel) = (false, guard.loaded_name.clone(), accelerator);

        BackendInfo {
            name: if ready {
                format!(
                    "llama-cpp-2 ({}, {:?})",
                    guard.config.preset.display_name(),
                    guard.config.decoding_mode
                )
            } else {
                "llama-cpp-2 (no local GGUF loaded)".to_string()
            },
            model_name,
            ready,
            hardware_accelerator: active_accel.to_string(),
            supports_gbnf: cfg!(feature = "llama-native") && guard.config.use_gbnf_grammar,
        }
    }

    fn check_sentence(&self, request: &SlmRequest<'_>) -> Result<SlmResponse, BackendError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| BackendError::new("LlamaEngine mutex poisoned"))?;

        #[cfg(feature = "llama-native")]
        {
            let cfg = guard.config.clone();
            let Some(ref mut loaded) = guard.loaded else {
                return Ok(SlmResponse::default());
            };
            let prompt = format_prompt(request, &cfg);
            let raw = native::infer_text(loaded, &prompt, request.text.len(), &cfg)
                .map_err(|e| BackendError::new(e.to_string()))?;
            match cfg.decoding_mode {
                DecodingMode::MinimalEditSentence => {
                    Ok(parse_minimal_sentence_response(request.text, &raw))
                }
                DecodingMode::GbnfJson => parse_slm_json_response(request.text, &raw),
            }
        }

        #[cfg(not(feature = "llama-native"))]
        {
            let _ = (request, &guard.config);
            Ok(SlmResponse::default())
        }
    }
}
