use std::process::{Command, Output};

const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../fl-tokenizer/tests/data/golden.gguf");

fn frontland(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frontland")).args(args).output().unwrap()
}

fn stdout(args: &[&str]) -> String {
    let o = frontland(args);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    String::from_utf8(o.stdout).unwrap()
}

#[test]
fn doctor() {
    assert!(stdout(&["doctor"]).contains("Kernels"));
}

#[test]
fn tokenize() {
    let one = stdout(&["tokenize", GOLDEN, "<|im_end|>", "--pieces"]);
    assert!(one.trim_end().ends_with("\"<|im_end|>\"") && one.lines().count() == 1, "{one}");
    assert!(stdout(&["tokenize", GOLDEN, "<|im_end|>", "--no-markers"]).lines().count() > 1);
}

#[test]
fn inspect_explains_an_unsupported_model() {
    assert!(stdout(&["inspect", GOLDEN, "--metadata"]).contains("This engine cannot run it"));
}

#[test]
fn run_explains_an_unsupported_model() {
    let o = frontland(&["run", GOLDEN, "Olá"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("architecture"));
}

#[test]
fn errors_go_to_stderr() {
    let o = frontland(&["inspect", "/no/such.gguf"]);
    assert!(!o.status.success() && o.stdout.is_empty());
    assert!(String::from_utf8_lossy(&o.stderr).contains("/no/such.gguf"));
}
