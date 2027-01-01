use std::path::Path;

use platen_core::{
    passes_voice_guardrail, EditKind, GuardrailConfig, InferenceBackend, SlmRequest,
};
use platen_engine_llama::{
    format_prompt, parse_minimal_sentence_response, parse_slm_json_response, DecodingMode,
    LlamaEngine, LlamaModelConfig, ModelPreset, EDIT_ARRAY_GBNF,
};

#[test]
fn qwen3_prompt_injects_no_think_and_voice_lock() {
    let cfg = LlamaModelConfig::default();
    let req = SlmRequest {
        text: "I don't think this has a big affect on you're schedule.",
        preserve_tone: true,
    };
    let prompt = format_prompt(&req, &cfg);

    assert!(prompt.contains("/no_think"));
    assert!(prompt.contains("<think>\n\n</think>"));
    assert!(prompt.contains("STRICT VOICE LOCK IS ON"));
    assert!(prompt.contains(req.text));

    // Also verify GBNF JSON mode prompt and minimal sentence parser.
    let mut gbnf_cfg = cfg.clone();
    gbnf_cfg.decoding_mode = DecodingMode::GbnfJson;
    let gbnf_prompt = format_prompt(&req, &gbnf_cfg);
    assert!(gbnf_prompt.contains("{\"edits\""));

    let min_resp = parse_minimal_sentence_response(
        "This change had a measurable affect on memory.",
        "<think></think>\nThis change had a measurable effect on memory.\n",
    );
    assert_eq!(
        min_resp.corrected_sentence.as_deref(),
        Some("This change had a measurable effect on memory.")
    );
}

#[test]
fn infers_model_preset_from_gguf_filename() {
    assert_eq!(
        ModelPreset::infer_from_path(Path::new("Qwen3-1.7B-Q4_K_M.gguf")),
        ModelPreset::Qwen3_1_7B
    );
    assert_eq!(
        ModelPreset::infer_from_path(Path::new("Qwen3-0.6B-Q4_K_M.gguf")),
        ModelPreset::Qwen3_0_6B
    );
    assert_eq!(
        ModelPreset::infer_from_path(Path::new("gemma-3-1b-it-Q4_K_M.gguf")),
        ModelPreset::Gemma3_1B
    );
    assert_eq!(
        ModelPreset::infer_from_path(Path::new("Llama-3.2-1B-Instruct-Q4_K_M.gguf")),
        ModelPreset::Llama3_2_1B
    );
}

#[test]
fn gbnf_grammar_defines_root_and_edit_schema() {
    assert!(EDIT_ARRAY_GBNF.contains("root"));
    assert!(EDIT_ARRAY_GBNF.contains("\\\"edits\\\""));
    assert!(EDIT_ARRAY_GBNF.contains("\\\"original\\\""));
    assert!(EDIT_ARRAY_GBNF.contains("\\\"replacement\\\""));
    assert!(EDIT_ARRAY_GBNF.contains("\\\"kind\\\""));
    assert!(EDIT_ARRAY_GBNF.contains("\\\"reason\\\""));
}

#[test]
fn parses_gbnf_json_response_and_drops_hallucinated_spans() {
    let sentence = "This change had an immediate affect on our release.";
    let raw = r#"<think>ignored</think>
    {"edits":[
        {"original":"affect on","replacement":"effect on","kind":"homophone","reason":"Use noun 'effect' here."},
        {"original":"nonexistent phrase","replacement":"something","kind":"grammar","reason":"Hallucinated"}
    ]}"#;

    let resp = parse_slm_json_response(sentence, raw).expect("valid SLM JSON");
    assert_eq!(resp.edits.len(), 1);
    assert_eq!(resp.edits[0].original, "affect on");
    assert_eq!(resp.edits[0].replacement, "effect on");
    assert_eq!(resp.edits[0].kind, EditKind::Homophone);
    assert_eq!(
        &sentence[resp.edits[0].span.start..resp.edits[0].span.end],
        "affect on"
    );

    // Confirm accepted by Stage 3 guardrail.
    let mut candidate = sentence.to_string();
    candidate.replace_range(
        resp.edits[0].span.start..resp.edits[0].span.end,
        &resp.edits[0].replacement,
    );
    assert!(passes_voice_guardrail(sentence, &candidate, &GuardrailConfig::default()).is_accepted());
}

#[test]
fn unloaded_llama_engine_reports_not_ready_and_noop_gracefully() {
    let engine = LlamaEngine::unloaded();
    let info = engine.info();
    assert!(!info.ready);
    let resp = engine
        .check_sentence(&SlmRequest {
            text: "Hello world.",
            preserve_tone: true,
        })
        .expect("unloaded engine should gracefully return empty response");
    assert!(resp.edits.is_empty());
}
