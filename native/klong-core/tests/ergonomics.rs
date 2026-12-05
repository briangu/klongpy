//! TDD tests for KlongPy 2 ergonomics: &&, ||, :=, .dget, negative take, and adverb call-stack traces.
use klong_core::{Config, Interp, Kind, NoHooks};

fn interp() -> Interp {
    Interp::new(Config::default(), Box::new(NoHooks))
}

fn run_with(ip: &mut Interp, text: &str) -> Result<String, Kind> {
    match ip.run(text, "<test>") {
        Ok(Some(v)) => Ok(ip.format(&v)),
        Ok(None) => Ok(String::new()),
        Err(e) => Err(e.kind),
    }
}

fn ok(text: &str, want: &str) {
    let mut ip = interp();
    match ip.run(text, "<test>") {
        Ok(Some(v)) => assert_eq!(ip.format(&v), want, "{}", text),
        Ok(None) => assert_eq!("", want, "{}", text),
        Err(e) => panic!("{} failed:\n{}", text, e.render()),
    }
}

#[test]
fn short_circuit_and_or() {
    ok("0 && (1+\"bad\")", "0");
    ok("1 || (1+\"bad\")", "1");
    ok("0 && 1", "0");
    ok("1 && 0", "0");
    ok("1 && 1", "1");
    ok("0 || 0", "0");
    ok("0 || 1", "1");
    ok("1 || 0", "1");
    ok("u:::undefined; (~(:undefined~u)) && (u>0.0)", "0");
    ok("v::3.5; (~(:undefined~v)) && (v>0.0)", "1");
    // Falsy values short-circuit &&
    ok("[] && (1+\"bad\")", "0");
    ok("\"\" && (1+\"bad\")", "0");
    ok("0.0 && (1+\"bad\")", "0");
    ok(":undefined && (1+\"bad\")", "0");
    // Truthy values short-circuit ||
    ok("\"ok\" || (1+\"bad\")", "1");
    ok("[1] || (1+\"bad\")", "1");
}

#[test]
fn native_dget_preserves_falsy_values() {
    let mut ip = interp();
    ip.run("d:::{;\"a\";0;\"b\";0.0;\"c\";\"\";\"d\";[];\"u\";:undefined}", "<test>").unwrap();
    assert_eq!(run_with(&mut ip, ".dget(d;\"a\";99)").as_deref(), Ok("0"));
    assert_eq!(run_with(&mut ip, ".dget(d;\"b\";99.0)").as_deref(), Ok("0.0"));
    assert_eq!(run_with(&mut ip, ".dget(d;\"c\";\"x\")").as_deref(), Ok("\"\""));
    assert_eq!(run_with(&mut ip, ".dget(d;\"d\";[1])").as_deref(), Ok("[]"));
    assert_eq!(run_with(&mut ip, ".dget(d;\"missing\";42)").as_deref(), Ok("42"));
    assert_eq!(run_with(&mut ip, ".dget(d;\"u\";42)").as_deref(), Ok("42"));
}

#[test]
fn block_local_binding_does_not_leak_global() {
    let mut ip = interp();
    assert_eq!(
        run_with(&mut ip, "g::100; f::{tmp:<x+1; g:<999; tmp+g}; f(5)").as_deref(),
        Ok("1005")
    );
    // Global g must be untouched
    assert_eq!(run_with(&mut ip, "g").as_deref(), Ok("100"));
    // Local tmp must not exist at global scope (evaluates to bare symbol :tmp at strict=0)
    assert_eq!(run_with(&mut ip, "tmp").as_deref(), Ok(":tmp"));
    // Re-binding updates the same local
    assert_eq!(run_with(&mut ip, "f2::{a:<1; a:<a+2; a}; f2(0)").as_deref(), Ok("3"));
    // Destructuring :< binds locally
    assert_eq!(run_with(&mut ip, "f3::{[p q]:<[10 20]; p+q}; f3(0)").as_deref(), Ok("30"));
    assert_eq!(run_with(&mut ip, "p").as_deref(), Ok(":p"));
    // Classic := (Amend) must remain 100% intact!
    assert_eq!(run_with(&mut ip, "[1 2 3]:=[9 1]").as_deref(), Ok("[1 9 3]"));
}

#[test]
fn negative_take_slices_tail() {
    ok("(-7)#\"2026-12-04\"", "\"6-12-04\"");
    ok("(-2)#[1 2 3 4]", "[3 4]");
}

#[test]
fn adverb_error_includes_call_stack_trace() {
    let mut ip = interp();
    let src = "\
inner::{x+\"bad\"}
outer::{inner'x}
outer([2 0 4])
";
    let err = match ip.run(src, "stack.kg") {
        Err(e) => e,
        Ok(_) => panic!("expected type error"),
    };
    let rendered = err.render();
    assert!(
        rendered.contains("stack.kg:1:") || rendered.contains("inner"),
        "expected inner error site in:\n{}",
        rendered
    );
    assert!(
        rendered.contains("in outer") || rendered.contains("stack.kg:2:") || rendered.contains("stack.kg:3:"),
        "expected call-stack trace frames across adverb in:\n{}",
        rendered
    );
    assert!(
        rendered.contains("traceback") || rendered.contains("called from"),
        "expected traceback section in rendered error:\n{}",
        rendered
    );
}
