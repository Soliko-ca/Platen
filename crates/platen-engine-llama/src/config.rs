//! Configuration, recommended model presets, and strictly local `.gguf` discovery.
//!
//! Platen NEVER downloads models automatically or makes outbound network calls.
//! Users place quantized `.gguf` weights locally (e.g. `Qwen3-1.7B-Q4_K_M.gguf`) in the local
//! models directory or select a file directly in the CLI / Desktop UI.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Recommended local GGUF model families from Section 8.2 of the Platen Design Doc.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPreset {
    /// Desktop Stage 2 Winner: Qwen3 1.7B Q4_K_M (~1.0 GB) with `/no_think`.
    #[default]
    Qwen3_1_7B,
    /// Ultra-compact edge variant: Qwen3 0.6B Q4_K_M (~0.45 GB) with `/no_think`.
    Qwen3_0_6B,
    /// Natural multilingual prose fidelity: Gemma 3 1B Q4_K_M (~0.65 GB).
    Gemma3_1B,
    /// Widely supported GGUF baseline: Llama 3.2 1B Q4_K_M (~0.7 GB).
    Llama3_2_1B,
    /// Any other local GGUF model (defaults to ChatML prompt format).
    Custom,
}

impl ModelPreset {
    /// Infer preset heuristically from a `.gguf` filename.
    pub fn infer_from_path(path: &Path) -> Self {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if name.contains("qwen3") && name.contains("0.6b") {
            Self::Qwen3_0_6B
        } else if name.contains("qwen3") || name.contains("qwen-3") {
            Self::Qwen3_1_7B
        } else if name.contains("gemma") {
            Self::Gemma3_1B
        } else if name.contains("llama-3") || name.contains("llama3") {
            Self::Llama3_2_1B
        } else {
            Self::Custom
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Qwen3_1_7B => "Qwen3 1.7B (Q4_K_M • /no_think)",
            Self::Qwen3_0_6B => "Qwen3 0.6B (Q4_K_M • /no_think)",
            Self::Gemma3_1B => "Gemma 3 1B (Q4_K_M)",
            Self::Llama3_2_1B => "Llama 3.2 1B (Q4_K_M)",
            Self::Custom => "Custom Local GGUF",
        }
    }

    pub fn recommended_filename(&self) -> &'static str {
        match self {
            Self::Qwen3_1_7B => "Qwen3-1.7B-Q4_K_M.gguf",
            Self::Qwen3_0_6B => "Qwen3-0.6B-Q4_K_M.gguf",
            Self::Gemma3_1B => "gemma-3-1b-it-Q4_K_M.gguf",
            Self::Llama3_2_1B => "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            Self::Custom => "model.gguf",
        }
    }
}

/// Decoding strategy for Stage 2 local SLM inference.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecodingMode {
    /// Recommended (Tam et al. 2024; Karpov & Chernodub 2026): few-shot taxonomy-grounded
    /// minimal-edit sentence generation (with clean identity examples, greedy `temp=0`, `/no_think`)
    /// decomposed into minimal byte spans via Platen's Stage 3 Myers/LCS diff + voice guardrail.
    #[default]
    MinimalEditSentence,
    /// Strict GBNF grammar-constrained JSON edit array (`{"edits":[{"original":...,"replacement":...}]}`).
    GbnfJson,
}

/// Configuration for `LlamaEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlamaModelConfig {
    /// Path to a local `.gguf` file on disk.
    pub model_path: Option<PathBuf>,
    /// Prompt template preset (auto-inferred from filename when constructed via `from_path`).
    pub preset: ModelPreset,
    /// Stage 2 decoding strategy (`MinimalEditSentence` vs `GbnfJson`).
    pub decoding_mode: DecodingMode,
    /// Context window size in tokens (2048 is plenty for sentence-by-sentence GEC).
    pub n_ctx: u32,
    /// Number of transformer layers to offload to GPU (99 = all layers on Apple Metal).
    pub n_gpu_layers: u32,
    /// Number of CPU threads for prompt evaluation/decoding.
    pub n_threads: u32,
    /// Maximum tokens to generate for a single sentence response.
    pub max_tokens: u32,
    /// Enforce GBNF grammar-constrained JSON output when `decoding_mode == GbnfJson`.
    pub use_gbnf_grammar: bool,
    /// Suppress Qwen3 chain-of-thought reasoning via `/no_think` for low latency.
    pub suppress_thinking: bool,
}

impl Default for LlamaModelConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() as u32).clamp(2, 8))
            .unwrap_or(4);
        Self {
            model_path: None,
            preset: ModelPreset::Qwen3_1_7B,
            decoding_mode: DecodingMode::MinimalEditSentence,
            n_ctx: 2048,
            n_gpu_layers: if cfg!(target_os = "macos") { 99 } else { 0 },
            n_threads: threads,
            max_tokens: 256,
            use_gbnf_grammar: true,
            suppress_thinking: true,
        }
    }
}

impl LlamaModelConfig {
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let preset = ModelPreset::infer_from_path(&path);
        Self {
            model_path: Some(path),
            preset,
            ..Self::default()
        }
    }
}

/// Metadata for a `.gguf` model file discovered locally on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelFile {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub preset: ModelPreset,
}

/// Default local directory where Platen looks for user-provided `.gguf` files.
pub fn default_models_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("PLATEN_MODELS_DIR") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        #[cfg(target_os = "macos")]
        {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Platen")
                .join("models");
        }
        #[cfg(not(target_os = "macos"))]
        {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("platen")
                .join("models");
        }
    }
    PathBuf::from("models")
}

/// Scan standard local directories (`PLATEN_MODELS_DIR`, OS app data models dir, `./models`)
/// for `.gguf` weight files without touching the network.
pub fn discover_local_models() -> Vec<LocalModelFile> {
    let mut dirs = vec![default_models_dir(), PathBuf::from("models")];
    dirs.dedup();

    let mut found = Vec::new();
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if !is_gguf || !path.is_file() {
                continue;
            }
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.gguf")
                .to_string();
            let preset = ModelPreset::infer_from_path(&path);
            if !found.iter().any(|m: &LocalModelFile| m.path == path) {
                found.push(LocalModelFile {
                    name,
                    path,
                    size_bytes,
                    preset,
                });
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}
