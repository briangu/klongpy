#![cfg(not(feature = "bigint"))]

use klong_core::tree::{Node, NodeId, Tree};
use klong_core::value::{Arr, Func, NativeFn};
use klong_core::{Config, Int, Interp, Kind, SymId, Value};
use klong_rt::{Platform, Runtime};
use std::rc::Rc;

struct NoIo;

impl Platform for NoIo {
    fn now_us(&self) -> u64 {
        0
    }

    fn wall_clock(&self) -> Option<f64> {
        None
    }

    fn idle(&mut self) {}

    fn console_read(&mut self, _: &mut [u8]) -> usize {
        0
    }

    fn console_write(&mut self, _: &[u8]) {}
}

fn loaded_runtime() -> Runtime<NoIo> {
    let mut rt = Runtime::new(
        NoIo,
        Config {
            strict: 2,
            ..Config::default()
        },
        None,
    );
    rt.interp
        .run(
            include_str!("../../../tests/v2/programs/exact_notional.kg"),
            "exact_notional.kg",
        )
        .expect("fixture parses and defines step");
    rt
}

#[test]
fn parsed_step_checks_intermediates_at_signed_boundaries() {
    let mut rt = loaded_runtime();
    let step = rt.interp.global("step").expect("step was defined");
    // Include the boundary where squaring a positive integer first overflows.
    let root = if Int::BITS == 32 {
        46_340
    } else {
        3_037_000_499_i64 as Int
    };
    let operands = [
        Int::MIN,
        Int::MIN + 1,
        -root - 1,
        -root,
        -2,
        -1,
        0,
        1,
        2,
        root,
        root + 1,
        Int::MAX - 1,
        Int::MAX,
    ];
    for acc in operands {
        for price in operands {
            for quantity in operands {
                let expected = Int::try_from(i128::from(price) * i128::from(quantity))
                    .and_then(|product| Int::try_from(i128::from(acc) + i128::from(product)))
                    .map_err(|_| Kind::Range);
                let result = rt.interp.apply(
                    &step,
                    vec![Value::Int(acc), Value::ints(vec![price, quantity])],
                    None,
                );
                let actual = match result {
                    Ok(Value::Int(value)) => Ok(value),
                    Err(e) => Err(e.kind),
                    Ok(_) => panic!("step({acc}; [{price} {quantity}]) returned a non-integer"),
                };
                assert_eq!(actual, expected, "step({acc}; [{price} {quantity}])");
            }
        }
    }
}

#[test]
fn parsed_step_matches_checked_reference_for_full_width_generated_rows() {
    let mut rt = loaded_runtime();
    let step = rt.interp.global("step").expect("step was defined");
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state as Int
    };
    let mut counts = [0; 3]; // success, multiply overflow, add overflow
    for case in 0..512 {
        let (total, price, quantity) = (next(), next(), next());
        // Uniform full-width pairs almost always overflow before addition.
        let (total, price, quantity) = match case % 4 {
            0 => (total, price, quantity),
            1 => (0, price, if quantity < 0 { -1 } else { 1 }),
            2 => (if price < 0 { Int::MIN } else { Int::MAX }, price, 1),
            _ => (total, price % 65536, quantity % 32768),
        };
        let expected = price
            .checked_mul(quantity)
            .ok_or(".exactmul")
            .and_then(|product| total.checked_add(product).ok_or(".exactadd"));
        let actual = rt.interp.apply(
            &step,
            vec![Value::Int(total), Value::ints(vec![price, quantity])],
            None,
        );
        match (expected, actual) {
            (Ok(wanted), Ok(Value::Int(got))) => {
                counts[0] += 1;
                assert_eq!(got, wanted);
            }
            (Err(op), Err(error)) => {
                counts[if op == ".exactmul" { 1 } else { 2 }] += 1;
                assert_eq!(error.kind, Kind::Range);
                let source = error.source.as_ref().expect("range error has a source");
                let (start, _) = error.span.expect("range error has a call site");
                assert!(source.text[start as usize..].starts_with(op));
            }
            _ => panic!("wrong result for ({total}; [{price} {quantity}])"),
        }
    }
    assert!(counts.iter().all(|&n| n >= 64), "{counts:?}");
}

#[test]
fn public_fold_reports_the_first_failing_operation_for_short_batches() {
    let mut rt = loaded_runtime();
    let batch = rt.interp.syms.intern("batch");
    let alphabet = [
        [0, 1],
        [1, 1],
        [-1, 1],
        [Int::MAX, 1],
        [Int::MIN, 1],
        [Int::MAX, 2],
        [Int::MIN, -1],
        [-2, 3],
    ];
    for length in 0..=3 {
        for mut code in 0..alphabet.len().pow(length) {
            let rows: Vec<_> = (0..length)
                .map(|_| {
                    let row = alphabet[code % alphabet.len()];
                    code /= alphabet.len();
                    row
                })
                .collect();
            let expected = rows.iter().try_fold(Int::from(0), |total, &[price, qty]| {
                let product =
                    Int::try_from(i128::from(price) * i128::from(qty)).map_err(|_| ".exactmul")?;
                Int::try_from(i128::from(total) + i128::from(product)).map_err(|_| ".exactadd")
            });
            let packed = Value::Ints(Rc::new(Arr::shaped(rows.concat(), &[length, 2])));
            let nested =
                Value::raw_list(rows.iter().map(|row| Value::ints(row.to_vec())).collect())
                    .unwrap();
            for storage in [packed, nested] {
                rt.interp.set_global(batch, storage);
                match (
                    expected,
                    rt.interp.run("foldNotional(batch)", "<public-call>"),
                ) {
                    (Ok(wanted), Ok(Some(Value::Int(actual)))) => {
                        assert_eq!(wanted, actual, "{rows:?}")
                    }
                    (Err(op), Err(error)) => {
                        assert_eq!(error.kind, Kind::Range, "{rows:?}");
                        let source = error.source.as_ref().expect("range error has a source");
                        let (start, _) = error.span.expect("range error has a call site");
                        assert_eq!(source.name, "exact_notional.kg");
                        assert!(
                            source.text[start as usize..].starts_with(op),
                            "{rows:?}: expected {op}"
                        );
                    }
                    _ => panic!("wrong result for {rows:?}, expected {expected:?}"),
                }
            }
        }
    }
}

/// Record the actual native closures referenced by calls in the installed step,
/// in dependency order. Runtime arena indices are meaningful only in this interner.
fn written_bindings(
    ip: &mut Interp,
    tree: &Tree,
    node: NodeId,
    params: &[u32],
    bindings: &mut Vec<(String, NativeFn)>,
) {
    match tree.node(node) {
        Node::Sym(_) | Node::Lit(Value::Int(_)) => {}
        Node::Dyad { l, r, .. } => {
            written_bindings(ip, tree, *l, params, bindings);
            written_bindings(ip, tree, *r, params, bindings);
        }
        Node::Fn {
            a,
            args,
            arity,
            has_args: true,
            call: true,
            literal: false,
        } => {
            for arg in tree.ids(*args) {
                written_bindings(ip, tree, NodeId(*arg), params, bindings);
            }
            let Node::Sym(symbol) = tree.node(*a) else {
                panic!("expected a primitive name");
            };
            assert!(!params.contains(&symbol.0));
            assert_eq!(ip.syms.qual_base(*symbol), None);
            let name = ip.syms.name(*symbol).to_owned();
            assert_eq!(ip.syms.lookup(&name), Some(*symbol));
            let Some(Value::Fn(function)) = ip.lookup(*symbol).unwrap() else {
                panic!("unbound primitive {name}");
            };
            let Func::Native {
                name: id,
                arity: actual,
                f,
                ..
            } = &*function
            else {
                panic!("{name} is not native");
            };
            assert_eq!((*id, *actual), (*symbol, *arity));
            assert_eq!(usize::from(*arity), tree.ids(*args).len());
            bindings.push((format!("{name}/{actual}\n"), f.clone()));
        }
        _ => panic!("unsupported expression in the notional step"),
    }
}

#[test]
fn runtime_boot_links_the_written_calls_to_distinct_native_dyads() {
    let mut rt = loaded_runtime();
    let ip = &mut rt.interp;
    let Some(Value::Fn(step)) = ip.global("step") else {
        panic!("missing step");
    };
    let Func::Code {
        tree,
        node,
        callback: None,
    } = &*step
    else {
        panic!("expected code");
    };
    let Node::Fn { a, .. } = tree.node(*node) else {
        panic!("expected step definition");
    };
    let Node::Body {
        stmts,
        locals,
        params,
        has_params: true,
        ..
    } = tree.node(*a)
    else {
        panic!("expected named frame");
    };
    assert_eq!(tree.module.get(), 0);
    assert!(tree.ids(*locals).is_empty());
    let params = tree.ids(*params);
    assert_eq!(
        params
            .iter()
            .map(|&id| ip.syms.name(SymId(id)))
            .collect::<Vec<_>>(),
        ["total", "row"]
    );
    let [expression] = tree.ids(*stmts) else {
        panic!("expected one statement");
    };
    let mut bindings = Vec::new();
    written_bindings(ip, tree, NodeId(*expression), params, &mut bindings);
    let [product, sum] = &bindings[..] else {
        panic!("expected two primitive calls");
    };
    assert!(!Rc::ptr_eq(&product.1, &sum.1));
    let certificate = format!("{}{}", product.0, sum.0);
    assert_eq!(certificate, ".exactmul/2\n.exactadd/2\n");
    if let Some(path) = std::env::var_os("KLONG_NOTIONAL_BINDINGS_CERTIFICATE") {
        std::fs::write(path, certificate).unwrap();
    }
}

#[test]
fn runtime_step_loop_emits_slot_and_fold_certificate() {
    let mut rt = loaded_runtime();
    rt.interp
        .run(
            "outer(tag;batch)::{[r]; r::.try({foldNotional(batch)}; []); [;tag;r]}",
            "<outer-def>",
        )
        .expect("outer wrapper defines cleanly");
    let batch_sym = rt.interp.syms.intern("batch");
    let batches: Vec<Vec<[Int; 2]>> = vec![
        vec![],
        vec![[10, 5], [20, 3], [100, -1]],
        vec![[Int::MAX, 1], [Int::MIN, 1], [7, 3]],
        vec![[Int::MAX, 2], [1, 1]],
        vec![[-Int::MAX, 1], [Int::MAX, 2], [1, 1]],
        vec![[Int::MAX, 1], [1, 1], [-1, 1]],
    ];

    let mut certificate = String::new();
    for (idx, rows) in batches.iter().enumerate() {
        let packed = Value::Ints(Rc::new(Arr::shaped(
            rows.concat(),
            &[rows.len() as u32, 2],
        )));
        let nested = Value::raw_list(rows.iter().map(|row| Value::ints(row.to_vec())).collect())
            .expect("nested batch list");

        for (label, storage) in [("packed", packed), ("list", nested)] {
            rt.interp.set_global(batch_sym, storage);
            let snap_before = rt.interp.frame_state_snapshot();
            let shadow_before = rt.interp.shadow_sum();

            let outer_val = rt
                .interp
                .run("outer(42; batch)", "<outer-step>")
                .expect("outer wrapper catches fold outcome")
                .expect("outer returns [x; r]");
            assert_eq!(rt.interp.frame_state_snapshot(), snap_before);
            assert_eq!(rt.interp.shadow_sum(), shadow_before);
            let outer_items = outer_val.items().expect("outer list");
            assert!(
                matches!(outer_items.as_slice(), [Value::Int(42), _]),
                "batch {idx} {label}: outer x slot was not preserved"
            );
            let try_items = outer_items[1].items().expect(".try pair");

            let direct = rt.interp.run("foldNotional(batch)", "<direct-step>");
            assert_eq!(rt.interp.frame_state_snapshot(), snap_before);
            assert_eq!(rt.interp.shadow_sum(), shadow_before);

            let outcome = match direct {
                Ok(Some(Value::Int(total))) => {
                    assert!(
                        matches!(try_items.as_slice(), [Value::Int(1), Value::Int(v)] if *v == total),
                        "batch {idx} {label}: outer .try result mismatch"
                    );
                    format!("ok {total}")
                }
                Err(error) => {
                    assert_eq!(error.kind, Kind::Range);
                    assert!(matches!(try_items[0], Value::Int(0)));
                    let Value::Dict(err_dict) = &try_items[1] else {
                        panic!("expected error dictionary in .try result");
                    };
                    let kind_key = Value::text("kind").expect("kind key");
                    assert!(
                        matches!(err_dict.borrow().get(&kind_key), Some(Value::Str(s)) if s.as_str() == "range"),
                        "batch {idx} {label}: expected range kind in .try dict"
                    );
                    let source = error.source.as_ref().expect("range error source");
                    let (start, _) = error.span.expect("range error span");
                    assert_eq!(source.name, "exact_notional.kg");
                    let rest = &source.text[start as usize..];
                    let stage = if rest.starts_with(".exactmul") {
                        "product"
                    } else if rest.starts_with(".exactadd") {
                        "sum"
                    } else {
                        panic!("unexpected failing operation at {rest:?}");
                    };
                    format!("range {stage}")
                }
                _ => panic!("unexpected fold outcome for batch {idx} {label}"),
            };
            certificate.push_str(&format!("batch {idx} {label} {outcome} slots_ok=true\n"));
        }
    }

    if let Some(path) = std::env::var_os("KLONG_NOTIONAL_STEP_CERTIFICATE") {
        std::fs::write(path, &certificate).expect("write step-and-slot certificate for Lean");
    }
}
