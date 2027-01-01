use std::sync::Arc;

use platen_core::{
    passes_voice_guardrail, CheckOptions, DiagnosticSource, EditKind, GuardrailConfig,
    MockSlmBackend, PlatenPipeline,
};

#[test]
fn catches_core_typos_contractions_homophones_and_agreement() {
    let pipeline = PlatenPipeline::stage1_only();
    let input = "Hi Clara,\n\nI recieved you're email yesterday and i dont want to miss teh deadline. \
                 We was planning to follow up on the the proposal we discuss yesterday , and we could of \
                 sent a update earlier. Lets make sure its ready before tomorrow.";

    let result = pipeline.check(input, &CheckOptions::default());

    assert_eq!(result.metrics.bytes_sent, 0);
    assert!(result.metrics.offline_verified);
    assert!(result.corrected_text.contains("received"));
    assert!(result.corrected_text.contains("your email"));
    assert!(result.corrected_text.contains("I don't"));
    assert!(result.corrected_text.contains("the deadline"));
    assert!(result.corrected_text.contains("We were"));
    assert!(result.corrected_text.contains("the proposal"));
    assert!(result.corrected_text.contains("we discussed yesterday,"));
    assert!(result.corrected_text.contains("could have"));
    assert!(result.corrected_text.contains("an update"));
    assert!(result.corrected_text.contains("Let's make"));
    assert!(result.corrected_text.contains("it's ready"));
}

#[test]
fn symspell_catches_single_char_typos_without_false_positives() {
    let pipeline = PlatenPipeline::stage1_only();

    // `projcet` (transposition of `project`) and `documnet` (exact typo) and `schedlue` (transposition)
    let input = "Please check the projcet schedlue before the meeting with Clara at https://platen.local/docs or team@platen.local using `snake_case_id` and MVP specs.";
    let result = pipeline.check(input, &CheckOptions::default());

    assert!(
        result.corrected_text.contains("project schedule"),
        "Expected SymSpell to fix transpositions, got: {}",
        result.corrected_text
    );
    // Protected spans (URL, email, code, acronym, proper noun) must remain completely untouched.
    assert!(result.corrected_text.contains("Clara"));
    assert!(result.corrected_text.contains("https://platen.local/docs"));
    assert!(result.corrected_text.contains("team@platen.local"));
    assert!(result.corrected_text.contains("`snake_case_id`"));
    assert!(result.corrected_text.contains("MVP"));
}

#[test]
fn clean_casual_and_academic_prose_has_zero_false_positives() {
    let pipeline = PlatenPipeline::stage1_only();
    let clean = "Sounds good, I'll be there at 2 PM! Let's review an hour of benchmarks for a unique on-device architecture. \
                 Platen runs 100% locally with zero telemetry, e.g. on airplanes behind corporate firewalls.";

    let result = pipeline.check(clean, &CheckOptions::default());
    assert!(
        result.diagnostics.is_empty(),
        "Expected zero false positives, but got: {:?}",
        result.diagnostics
    );
    assert_eq!(result.corrected_text, clean);
}

#[test]
fn preserve_tone_toggle_gates_style_nudges() {
    let pipeline = PlatenPipeline::stage1_only();
    let text = "We built this in order to keep drafts private at this point in time.";

    // Tone locked (default): zero style rewrites.
    let locked = pipeline.check(text, &CheckOptions::default());
    assert!(
        !locked.diagnostics.iter().any(|d| d.kind == EditKind::Style),
        "Style suggestions must not trigger when preserve_tone is true"
    );
    assert_eq!(locked.corrected_text, text);

    // Tone unlocked: style conciseness suggestions surface cleanly.
    let unlocked = pipeline.check(text, &CheckOptions::default().with_preserve_tone(false));
    assert!(unlocked.diagnostics.iter().any(|d| d.kind == EditKind::Style));
    assert_eq!(
        unlocked.corrected_text,
        "We built this to keep drafts private now."
    );
}

#[test]
fn stage3_guardrail_blocks_contraction_expansion_and_heavy_rewrites() {
    let cfg = GuardrailConfig::default();

    // Expanding casual contraction must be blocked.
    let contraction_verdict = passes_voice_guardrail(
        "Hey, I don't think we need a full rewrite.",
        "Hey, I do not think we need a full rewrite.",
        &cfg,
    );
    assert!(
        !contraction_verdict.is_accepted(),
        "Contraction expansion must be blocked when tone is locked"
    );

    // >30% token rewrite must be blocked.
    let heavy_verdict = passes_voice_guardrail(
        "Quick note to check if you are free tomorrow afternoon.",
        "I am writing to formally inquire regarding your calendar availability tomorrow.",
        &cfg,
    );
    assert!(
        !heavy_verdict.is_accepted(),
        "Corporate rewrite (>30% tokens) must be blocked"
    );

    // Minimal targeted single-word grammar fix must be accepted.
    let minimal_verdict = passes_voice_guardrail(
        "This change had a huge affect on our latency benchmarks.",
        "This change had a huge effect on our latency benchmarks.",
        &cfg,
    );
    assert!(
        minimal_verdict.is_accepted(),
        "Targeted single-word grammar fix must pass guardrail"
    );
}

#[test]
fn stage2_mock_slm_integrates_and_guardrail_blocks_aggressive_rewrite() {
    let mock = MockSlmBackend {
        simulate_aggressive_rewrite: true,
    };
    let pipeline = PlatenPipeline::with_backend(Arc::new(mock));

    let text = "Hey, I don't want to loose track of the affect on our quick release.";
    let opts = CheckOptions {
        force_stage2: true,
        ..Default::default()
    };

    let result = pipeline.check(text, &opts);

    assert!(result.metrics.stage2_invoked);
    assert!(result
        .diagnostics
        .iter()
        .any(|d| d.replacement.contains("lose")));
    assert!(result
        .diagnostics
        .iter()
        .any(|d| d.source == DiagnosticSource::Stage2Slm && d.replacement == "effect on"));
    // Aggressive corporate rewrite ("don't" -> "do not", "Hey" -> "Dear Valued Colleague") MUST be blocked!
    assert!(
        !result.blocked_rewrites.is_empty(),
        "Expected Stage 3 guardrail to block simulated aggressive corporate rewrite"
    );
    assert!(result.corrected_text.contains("Hey, I don't want to lose track of the effect on our quick release."));
}

#[test]
fn stage2_only_mode_bypasses_stage1_rules_and_harper() {
    let mock = MockSlmBackend::default();
    let pipeline = PlatenPipeline::with_backend(Arc::new(mock));

    // Contains a Stage 1 typo (`teh`) AND a Stage 2 homophone (`affect on`).
    let text = "We saw teh immediate affect on latency.";
    let opts = CheckOptions::default().stage2_only();
    let result = pipeline.check(text, &opts);

    assert!(result.metrics.stage2_invoked);
    // Stage 1 was bypassed, so `teh` stays untouched while Stage 2 fixes `affect on`.
    assert!(result.corrected_text.contains("teh"));
    assert!(result.corrected_text.contains("effect on"));
    assert!(result
        .diagnostics
        .iter()
        .all(|d| d.source == DiagnosticSource::Stage2Slm));
}

#[test]
fn personal_dictionary_suppresses_custom_terms() {
    let pipeline = PlatenPipeline::stage1_only();
    let opts = CheckOptions {
        personal_dictionary: vec!["projcet".to_string()],
        ..Default::default()
    };

    let res = pipeline.check("Our internal tool is named projcet.", &opts);
    assert!(res.diagnostics.is_empty());
}

#[test]
fn stage1_meets_sub_5ms_warm_latency_target() {
    let pipeline = PlatenPipeline::stage1_only();
    let sample = "Hi Clara,\n\nI recieved you're note about the proposal we discuss yesterday. \
                  I dont think we should rush teh launch, because our team needs an hour to verify \
                  every benchmark locally with zero network egress. Lets sync tomorrow afternoon!";

    // Warm up static SymSpell lexicon once.
    let _ = pipeline.check(sample, &CheckOptions::default().stage1_only());

    let runs = 50;
    let mut durations_ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let res = pipeline.check(sample, &CheckOptions::default().stage1_only());
        durations_ms.push(res.metrics.stage1_ms);
    }
    durations_ms.sort_by(|a, b| a.total_cmp(b));
    let median_ms = durations_ms[runs / 2];

    assert!(
        median_ms < 5.0,
        "Expected Stage 1 median latency < 5.0 ms, got {median_ms:.3} ms"
    );
}

#[cfg(feature = "harper")]
#[test]
fn confidence_tiered_arbitration_lets_stage2_resolve_fuzzy_spelling_in_context() {
    use platen_core::backend::{
        BackendError, BackendInfo, InferenceBackend, SlmRequest, SlmResponse,
    };

    struct ContextualSpellingSlm;

    impl InferenceBackend for ContextualSpellingSlm {
        fn info(&self) -> BackendInfo {
            BackendInfo {
                name: "ContextualSpellingSlm".to_string(),
                model_name: Some("ContextualSpellingSlm".to_string()),
                ready: true,
                hardware_accelerator: "mock".to_string(),
                supports_gbnf: false,
            }
        }

        fn check_sentence(&self, req: &SlmRequest<'_>) -> Result<SlmResponse, BackendError> {
            // Confirm Stage 2 sees the original misspelled token (`cigarrets`), NOT Harper's
            // context-blind fuzzy guess (`garrets`), while deterministic Stage 1 rules (`teh`)
            // were already cleaned before reaching Stage 2.
            let corrected = req.text.replace("cigarrets", "cigarettes");
            Ok(SlmResponse {
                edits: Vec::new(),
                corrected_sentence: Some(corrected),
                reason: Some("Contextual spelling disambiguation.".to_string()),
            })
        }
    }

    let pipeline = PlatenPipeline::with_backend(Arc::new(ContextualSpellingSlm));
    let input = "Avoid teh bad products like alcohol, hair spray and cigarrets.";
    let res = pipeline.check(input, &CheckOptions::default());

    assert!(res.metrics.stage2_invoked);
    assert_eq!(
        res.corrected_text,
        "Avoid the bad products like alcohol, hair spray and cigarettes."
    );
}
