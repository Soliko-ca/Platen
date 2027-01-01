//! `platen-engine-llama` — Stage 2 local on-device SLM inference engine for Platen.
//!
//! Powered by `llama-cpp-2` (Apple Metal on macOS, CPU/Vulkan/CUDA elsewhere) with:
//! - Qwen3 1.7B `Q4_K_M` `/no_think` taxonomy-grounded minimal-edit prompting
//! - Optional GBNF grammar-constrained JSON edit span sampling (for A/B ablations)
//! - Strictly local `.gguf` discovery (zero network calls)

pub mod config;
pub mod engine;
pub mod prompt;

pub use config::{
    default_models_dir, discover_local_models, DecodingMode, LlamaModelConfig, LocalModelFile,
    ModelPreset,
};
pub use engine::{LlamaEngine, LlamaEngineError};
pub use prompt::{
    format_prompt, parse_minimal_sentence_response, parse_slm_json_response, EDIT_ARRAY_GBNF,
};
