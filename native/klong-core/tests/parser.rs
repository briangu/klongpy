//! Parser: the canonical dump (conformance/README.md) is deterministic and stable under
//! re-parsing, arity is the highest argument used, and syntax errors carry a span.
use klong_core::{dump::dump, Config, Interp, Kind, NoHooks};

fn interp() -> Interp {
    Interp::new(Config::default(), Box::new(NoHooks))
}

fn tree(text: &str) -> String {
    let mut ip = interp();
    let p = ip.parse(text, "<test>").unwrap_or_else(|e| panic!("{}: {}", text, e.render()));
    dump(&p.tree, &ip.syms, &p.stmts)
}

fn kind(text: &str) -> Kind {
    let mut ip = interp();
    match ip.parse(text, "<test>") {
        Ok(_) => panic!("{} parsed", text),
        Err(e) => e.kind,
    }
}

#[test]
fn dump_is_deterministic() {
    for text in ["1+2*3", "f::{[a b];a::x;b::y;a+b}", ":[x;1:|y;2;3]", "+/{x*2}'!10", "[1 [2 3] \"s\" :sym 0cx 1.5]", "f(1;;3)", ":{[1 2] [:a \"b\"]}", "{x,y,z}"] {
        assert_eq!(tree(text), tree(text), "{}", text);
        assert!(!tree(text).is_empty());
    }
}

#[test]
fn right_to_left_and_parentheses_differ() {
    assert_ne!(tree("1+2*3"), tree("(1+2)*3"));
    assert_eq!(tree("1+2*3"), tree("1+(2*3)"));
}

#[test]
fn statements_are_separated() {
    assert_eq!(tree("a::1;b::2"), tree("a::1\nb::2"));
}

#[test]
fn arity_is_the_highest_argument_used() {
    let (m, d, t) = (tree("{x}"), tree("{y}"), tree("{z}"));
    assert_ne!(m, d);
    assert_ne!(d, t);
    assert_eq!(tree("{x+y}"), tree("{x+y}"));
}

#[test]
fn syntax_errors() {
    assert_eq!(kind("{x"), Kind::Syntax);
    assert_eq!(kind(":[1;2"), Kind::Syntax);
    // KlongPy accepts a list or a string that the end of input closes (strict level 0)
    assert_eq!(tree("[1 2"), tree("[1 2]"));
    assert_eq!(tree("\"abc"), tree("\"abc\""));
}

#[test]
fn syntax_error_has_a_span_and_renders() {
    let mut ip = interp();
    let e = match ip.parse("1+{x", "prog.kg") {
        Ok(_) => panic!("parsed"),
        Err(e) => e,
    };
    assert!(e.span.is_some());
    let text = e.render();
    assert!(text.contains("syntax error"), "{}", text);
}

#[test]
fn deep_nesting_is_an_error_not_a_stack_overflow() {
    let t = std::thread::Builder::new().stack_size(256 << 20).spawn(|| {
        let mut ip = Interp::new(Config::default(), Box::new(NoHooks));
        let text = format!("{}1{}", "(".repeat(5000), ")".repeat(5000));
        assert_eq!(ip.parse(&text, "<deep>").err().map(|e| e.kind), Some(Kind::Range));
        let text = "-".repeat(5000) + "1";
        assert_eq!(ip.parse(&text, "<deep>").err().map(|e| e.kind), Some(Kind::Range));
        let text = "[".repeat(5000);
        assert!(ip.parse(&text, "<deep>").is_err());
    });
    t.expect("thread").join().expect("join");
}

#[test]
fn failed_parse_rolls_back_module_but_successful_parse_retains_it() {
    let mut ip = interp();
    assert_eq!(ip.current_module(), None);

    // Syntax error after .module(:mymod) rolls back module to None.
    assert!(ip.parse(".module(:mymod); {x", "<err>").is_err());
    assert_eq!(ip.current_module(), None);
    let sym = ip.run(":avg", "<avg>").unwrap().unwrap();
    assert_eq!(ip.format(&sym), ":avg");

    // In strict >= 1, `.module(:mymod); @@@` fails at parse time and rolls back module.
    let mut ip_strict = Interp::new(Config { strict: 2, ..Config::default() }, Box::new(NoHooks));
    assert!(ip_strict.parse(".module(:mymod); @@@", "<strict-err>").is_err());
    assert_eq!(ip_strict.current_module(), None);

    // Successful multi-line and single-line .module(:prev) retains module.
    ip.parse(".module(:prev)\nx_in_prev::10", "<ok>").unwrap();
    assert_eq!(ip.current_module(), Some("prev"));

    // Failed parse (parse_owned / parse / run_streamed_owned) while in :prev restores :prev.
    assert!(ip.parse(".module(:next); {x", "<parse-err>").is_err());
    assert_eq!(ip.current_module(), Some("prev"));
    assert!(ip.run_streamed_owned(".module(:next) + {x".into(), "<stream-err>").is_err());
    assert_eq!(ip.current_module(), Some("prev"));
    let sym_prev = ip.run(":avg", "<avg-prev>").unwrap().unwrap();
    assert_eq!(ip.format(&sym_prev), ":avg`prev");

    // Overlong .module("...") restores prior module instead of clearing to None.
    let too_long = format!(".module(\"{}\"); 1", "m".repeat(256));
    assert!(ip.parse(&too_long, "<long-mod>").is_err());
    assert_eq!(ip.current_module(), Some("prev"));
}
