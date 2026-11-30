use std::fmt::Write;
use std::rc::Rc;

use klong_core::dump::dump;
use klong_core::error::Source;
use klong_core::ops;
use klong_core::parse::{parse, parse_next, Parsed};
use klong_core::sym::Interner;
use klong_core::tree::{Node, NodeId, Range, Tree};
use klong_core::value::{Func, LazyCtx};
use klong_core::{Config, Interp, NoHooks, SymId, Value};

const SOURCE: &str = include_str!("../../../tests/v2/programs/exact_notional.kg");
const EXPECTED: &str = include_str!("../../../docs/assets/verification/OrderedFold.typed");
const NAME: &str = "exact_notional.kg";
const STRICT: u8 = 2;

fn name(syms: &Interner, id: SymId) -> &str {
    let name = syms.name(id);
    assert_eq!(syms.lookup(name), Some(id));
    assert_eq!(syms.qual_base(id), None);
    name
}

fn names(tree: &Tree, range: Range, syms: &Interner) -> String {
    tree.ids(range)
        .iter()
        .map(|&id| name(syms, SymId(id)))
        .collect::<Vec<_>>()
        .join(" ")
}

fn terms(tree: &Tree, range: Range, syms: &Interner) -> String {
    tree.ids(range)
        .iter()
        .map(|&id| term(tree, NodeId(id), syms))
        .collect::<Vec<_>>()
        .join(" ")
}

// Project only the typed node variants admitted by the model. Convert arena
// IDs to names by checking the interner in both directions.
fn term(tree: &Tree, node: NodeId, syms: &Interner) -> String {
    let child = |id| term(tree, id, syms);
    match *tree.node(node) {
        Node::Sym(s) => {
            assert!(ops::by_id(s).is_none(), "expected a plain symbol");
            format!("(sym {})", name(syms, s))
        }
        Node::Lit(Value::Int(n)) => format!("(int {n})"),
        Node::Dyad { op, l, r, missing } => {
            let operator = ops::by_id(op).expect("expected a registered operator");
            assert_eq!(name(syms, op), operator.glyph);
            assert!(operator.dyad.is_some());
            assert!(operator.atomic.is_none());
            format!(
                "(dyad {} {missing} {} {})",
                operator.glyph,
                child(l),
                child(r)
            )
        }
        Node::Fn {
            a,
            args,
            has_args,
            arity,
            call,
            literal,
        } => format!(
            "(fn {has_args} {arity} {call} {literal} {} [{}])",
            child(a),
            terms(tree, args, syms)
        ),
        Node::Body {
            stmts,
            locals,
            params,
            has_params,
        } => format!(
            "(body {has_params} [{}] [{}] [{}])",
            names(tree, params, syms),
            names(tree, locals, syms),
            terms(tree, stmts, syms)
        ),
        Node::Adv {
            verb,
            verb_arity,
            advs,
            first_arity,
            dyad,
            l,
            r,
        } => format!(
            "(adv {verb_arity} {first_arity} {dyad} {} [{}] {} {})",
            child(verb),
            names(tree, advs, syms),
            child(l),
            child(r)
        ),
        _ => panic!("unexpected node in the typed source fragment"),
    }
}

fn certificate(program: &Parsed, strict: u8, syms: &Interner) -> String {
    let mut out = format!("(context {strict} {})\n", program.tree.module.get());
    write_statements(&mut out, program, syms);
    out
}

fn write_statements(out: &mut String, program: &Parsed, syms: &Interner) {
    for &node in &program.stmts {
        writeln!(out, "{}", term(&program.tree, node, syms)).unwrap();
    }
}

fn parse_batch() -> (Parsed, Interner) {
    let mut syms = Interner::new();
    let mut module = None;
    let program = parse(SOURCE, NAME, &mut syms, &mut module, STRICT, 512, None).unwrap();
    assert!(module.is_none() && program.tree.lazy.is_none());
    (program, syms)
}

#[test]
fn exact_notional_batch_parser_matches_the_typed_certificate() {
    let (program, syms) = parse_batch();
    assert_eq!(certificate(&program, STRICT, &syms), EXPECTED);
}

#[test]
fn exact_notional_streamed_parser_matches_the_typed_certificate() {
    let source = Rc::new(Source {
        name: NAME.into(),
        text: SOURCE.into(),
    });
    let lazy = Rc::new(LazyCtx {
        module: None,
        mid: 0,
        strict: STRICT,
    });
    let mut syms = Interner::new();
    let mut module = None;
    let mut pos = 0;
    let mut streamed = None;
    loop {
        let next = parse_next(
            &source,
            pos,
            SOURCE.len(),
            &mut 256,
            Some(lazy.clone()),
            &mut syms,
            &mut module,
            STRICT,
            512,
            None,
        )
        .unwrap();
        assert!(!next.skipped && module.is_none());
        if let Some(program) = next.parsed {
            let context = program.tree.lazy.as_ref().expect("streamed parse context");
            assert!(context.module.is_none());
            let mid = program.tree.module.get();
            assert_eq!(context.mid, mid);
            let header = format!("(context {} {mid})\n", context.strict);
            assert!(EXPECTED.starts_with(&header));
            assert_eq!(program.stmts.len(), 1);
            write_statements(streamed.get_or_insert(header), &program, &syms);
        }
        if next.last {
            assert_eq!(next.end, SOURCE.len());
            break;
        }
        assert!(next.end > pos);
        pos = next.end;
    }
    assert_eq!(streamed.as_deref(), Some(EXPECTED));
}

#[test]
fn typed_certificate_detects_an_adverb_arity_change_hidden_by_the_dump() {
    let (mut program, syms) = parse_batch();
    let snapshot = dump(&program.tree, &syms, &program.stmts);
    let tree = Rc::get_mut(&mut program.tree).unwrap();
    let first_arity = tree
        .nodes
        .iter_mut()
        .find_map(|node| match node {
            Node::Adv { first_arity, .. } => Some(first_arity),
            _ => None,
        })
        .expect("the seeded adverb");
    assert_eq!(*first_arity, 2);
    *first_arity = 1;
    assert_eq!(dump(&program.tree, &syms, &program.stmts), snapshot);
    assert_ne!(certificate(&program, STRICT, &syms), EXPECTED);
}

fn installed_certificate(streamed: bool) -> String {
    let mut ip = Interp::new(
        Config {
            strict: STRICT,
            ..Config::default()
        },
        Box::new(NoHooks),
    );
    if streamed {
        ip.run_streamed_owned(SOURCE.into(), NAME).unwrap();
    } else {
        ip.run(SOURCE, NAME).unwrap();
    }
    let mut out = format!("(installed-context {})\n", ip.cfg.strict);
    let define = ip.syms.lookup("::").unwrap();
    for key in ["step", "foldNotional"] {
        let target = ip.syms.lookup(key).unwrap();
        let Value::Fn(f) = ip.global(key).expect("installed definition") else {
            panic!("expected a function global for {key}");
        };
        let Func::Code {
            tree,
            node,
            callback: None,
        } = &*f
        else {
            panic!("expected uncaptured source code for {key}");
        };
        let origin = tree
            .source
            .as_ref()
            .expect("source of installed definition");
        assert_eq!(origin.name, NAME);
        assert_eq!(origin.text.as_ref(), SOURCE);
        assert!(tree.nodes.iter().any(|candidate| {
            matches!(candidate, Node::Dyad { op, l, r, missing: false }
                if *op == define && r == node && matches!(tree.node(*l), Node::Sym(s) if *s == target))
        }), "installed function must point to the right-hand side of its own definition");
        writeln!(
            out,
            "(code {key} {} no-callback {})",
            tree.module.get(),
            term(tree, *node, &ip.syms)
        )
        .unwrap();
    }
    out
}

#[test]
fn exact_notional_runtime_emits_installed_certificate() {
    let installed = installed_certificate(false);
    assert_eq!(installed_certificate(true), installed);
    if let Some(path) = std::env::var_os("KLONG_NOTIONAL_INSTALLED_CERTIFICATE") {
        std::fs::write(path, installed).expect("write installed certificate for Lean");
    }
}
