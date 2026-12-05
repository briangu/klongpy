//! TDD tests for new klong-lint function-local safety rules (W025 undeclared-local, W026 implicit-param-shadow).
use klong_lint::{lint_source, Options};

fn codes(text: &str) -> Vec<&'static str> {
    lint_source("t.kg", text, &Options::default()).into_iter().map(|d| d.code).collect()
}

#[test]
fn w025_flags_undeclared_local_assignment_inside_function() {
    // Undeclared `tmp::x+1` inside a function leaks to global scope -> W025
    assert!(codes("f::{tmp::x+1; tmp}").contains(&"W025"));
    // Declared in [locals] -> clean
    assert!(!codes("f::{[tmp]; tmp::x+1; tmp}").contains(&"W025"));
    // Block-local `:<` -> clean (no W025 and no W002!)
    assert!(!codes("f::{tmp:<x+1; tmp}").contains(&"W025"));
    assert!(!codes("f::{tmp:<x+1; tmp}").contains(&"W002"));
    // Mutating an already-defined top-level global is allowed (intentional state update)
    assert!(!codes("count::0\ninc::{count::count+1}").contains(&"W025"));
    // Named parameter assignment -> clean
    assert!(!codes("f(a)::{a::a+1; a}").contains(&"W025"));
}

#[test]
fn w026_flags_named_param_or_local_shadowing_implicit_xyz() {
    // Named parameter `z` collides with implicit `z`
    assert!(codes("f(a;b;z)::{a+b+z}").contains(&"W026"));
    // Local `[x]` inside a function shadows implicit `x`
    assert!(codes("f::{[x]; x::1; x}").contains(&"W026"));
    // Normal named params without x/y/z -> clean
    assert!(!codes("f(a;b;c)::{a+b+c}").contains(&"W026"));
}
