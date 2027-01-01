use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn platen_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_platen"))
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn cli_check_cold_email_json_reports_zero_bytes_and_fixes() {
    let example = workspace_root().join("examples/cold_email.txt");
    let output = Command::new(platen_bin())
        .args(["check", example.to_str().unwrap(), "--json"])
        .output()
        .expect("run platen check --json");

    assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value = serde_json::from_str(&stdout).expect("valid json output");

    assert_eq!(parsed["metrics"]["bytes_sent"], 0);
    assert_eq!(parsed["metrics"]["offline_verified"], true);
    assert_eq!(parsed["preserve_tone"], true);

    let fixed = parsed["corrected_text"].as_str().unwrap();
    assert!(fixed.contains("received"));
    assert!(fixed.contains("your notes"));
    assert!(fixed.contains("I don't"));
    assert!(fixed.contains("the deadline"));
    assert!(fixed.contains("we discussed yesterday"));
    assert!(fixed.contains("Let's make sure"));
    assert!(fixed.contains("could have"));
}

#[test]
fn cli_fix_stdin_and_diff_work_cleanly() {
    let mut child = Command::new(platen_bin())
        .args(["fix", "--diff"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn platen fix --diff");

    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"I recieved you're schedule and dont want to miss teh call.")
        .unwrap();

    let output = child.wait_with_output().expect("wait platen");
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("[-recieved-][+received+]"));
    assert!(stdout.contains("[-you're-][+your+]"));
    assert!(stdout.contains("[-dont-][+don't+]"));
    assert!(stdout.contains("[-teh-][+the+]"));
    assert!(stderr.contains("0 bytes sent"));
}

#[test]
fn cli_no_preserve_tone_enables_conciseness_nudges_on_paper_excerpt() {
    let example = workspace_root().join("examples/paper_excerpt.txt");

    let locked = Command::new(platen_bin())
        .args(["fix", example.to_str().unwrap(), "--preserve-tone"])
        .output()
        .expect("run fix --preserve-tone");
    let locked_text = String::from_utf8_lossy(&locked.stdout);
    assert!(locked_text.contains("the results show"));
    assert!(locked_text.contains("there are"));
    assert!(locked_text.contains("In order to"));

    let unlocked = Command::new(platen_bin())
        .args(["fix", example.to_str().unwrap(), "--no-preserve-tone"])
        .output()
        .expect("run fix --no-preserve-tone");
    let unlocked_text = String::from_utf8_lossy(&unlocked.stdout);
    assert!(unlocked_text.contains("To preserve institutional privacy"));
}

#[test]
fn cli_bench_and_models_succeed() {
    let models_out = Command::new(platen_bin())
        .args(["models"])
        .output()
        .expect("run platen models");
    assert!(models_out.status.success());
    let stdout = String::from_utf8_lossy(&models_out.stdout);
    assert!(stdout.contains("0 bytes sent"));
    assert!(stdout.contains("Qwen3-1.7B-Q4_K_M.gguf"));

    let bench_out = Command::new(platen_bin())
        .args(["bench", "--iterations", "20"])
        .output()
        .expect("run platen bench");
    assert!(bench_out.status.success());
    let bench_stdout = String::from_utf8_lossy(&bench_out.stdout);
    assert!(bench_stdout.contains("PASS (<5 ms target met)"));
}

#[test]
fn cli_eval_runs_builtin_gec_suite_with_high_precision_and_zero_false_positives() {
    let dataset = workspace_root().join("evals/platen_gec_v1.jsonl");
    let output = Command::new(platen_bin())
        .args(["eval", dataset.to_str().unwrap(), "--json"])
        .output()
        .expect("run platen eval --json");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("valid eval JSON");

    assert_eq!(report["bytes_sent"], 0);
    assert_eq!(report["total_cases"], 133);
    assert_eq!(
        report["clean_false_positives"], 0,
        "Clean prose false positives must stay at 0; misses: {}",
        report["misses"]
    );
    let precision = report["precision"].as_f64().unwrap();
    let f05 = report["f05"].as_f64().unwrap();
    assert!(
        precision >= 0.90,
        "Expected edit precision >= 90%, got {:.2}%",
        precision * 100.0
    );
    assert!(
        f05 >= 0.80,
        "Expected GEC F0.5 >= 80%, got {:.2}%",
        f05 * 100.0
    );
    assert_eq!(report["contraction_retention_pct"], 100.0);
}

#[test]
fn cli_eval_runs_platen_bench_v2_suite_cleanly() {
    let dataset = workspace_root().join("evals/platen_bench_v2");
    let output = Command::new(platen_bin())
        .args(["eval", dataset.to_str().unwrap(), "--json"])
        .output()
        .expect("run platen eval platen_bench_v2 --json");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let report: serde_json::Value = serde_json::from_str(&stdout).expect("valid v2 eval JSON");

    assert_eq!(report["bytes_sent"], 0);
    assert_eq!(report["total_cases"], 260);
    assert_eq!(
        report["clean_false_positives"], 0,
        "Clean prose false positives on platen_bench_v2 must stay at 0; misses: {}",
        report["misses"]
    );
    assert_eq!(report["entity_number_corruptions"], 0);
    assert_eq!(report["contraction_retention_pct"], 100.0);

    let precision = report["precision"].as_f64().unwrap();
    let f05 = report["f05"].as_f64().unwrap();
    assert!(
        precision >= 0.94,
        "Expected platen_bench_v2 Stage 1 precision >= 94%, got {:.2}%",
        precision * 100.0
    );
    assert!(
        f05 >= 0.85,
        "Expected platen_bench_v2 Stage 1 F0.5 >= 85%, got {:.2}%",
        f05 * 100.0
    );
}
