#![cfg(feature = "tables")]
//! Integration tests for `.aj`, `.tget`, `.wj`, `.mavg`, `.msum`, and `.mstd`.
use klong_core::{Config, Kind};
use klong_rt::memfs::MemFs;
use klong_rt::{FileSystem, Platform, Runtime};

#[derive(Default)]
struct Board {
    fs: MemFs,
}

impl Platform for Board {
    fn now_us(&self) -> u64 {
        0
    }
    fn wall_clock(&self) -> Option<f64> {
        None
    }
    fn idle(&mut self) {}
    fn console_read(&mut self, _buf: &mut [u8]) -> usize {
        0
    }
    fn console_write(&mut self, _bytes: &[u8]) {}
    fn fs(&mut self) -> Option<&mut dyn FileSystem> {
        Some(&mut self.fs)
    }
}

fn rt() -> Runtime<Board> {
    Runtime::new(Board::default(), Config::default(), None)
}

static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn run(rt: &mut Runtime<Board>, text: &str) -> Result<String, Kind> {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    match rt.run(text, "<test>") {
        Ok(Some(v)) => klong_core::fmt::format_value(&rt.interp.syms, &v, false).map_err(|e| e.kind),
        Ok(None) => Ok(String::new()),
        Err(e) => Err(e.kind),
    }
}

#[test]
fn tget_lazy_index_composite_keys_and_column_lookup_preserved() {
    let mut rt = rt();
    assert_eq!(
        run(
            &mut rt,
            r#"
            t::.table(:{["sym" [:AAPL :MSFT]] ["seq" [1 2]] ["px" [150 300]]});
            .index(t; ["sym"]);
            [;(.tget(t; :AAPL));(.tget(t; [:MSFT]));(.tget(t; :GOOG));(t@"px");(t?"seq")]
            "#
        ),
        Ok("[[:AAPL 1 150] [:MSFT 2 300] :undefined [150 300] [1 2]]".into())
    );
    // Composite keys
    assert_eq!(
        run(
            &mut rt,
            r#"
            c::.table(:{["acct" [1 1 2]] ["lot" [10 20 10]] ["qty" [5 6 7]]});
            .index(c; ["acct" "lot"]);
            [;(.tget(c; [1 20]));(.tget(c; [9 9]))]
            "#
        ),
        Ok("[[1 20 6] :undefined]".into())
    );
    // Unindexed table & wrong arity/shape errors
    assert_eq!(run(&mut rt, r#"u::.table(:{["k" [1]] ["v" [2]]});.tget(u; 1)"#), Err(Kind::Type));
    assert_eq!(run(&mut rt, r#"u::.table(:{["k" [1]] ["v" [2]]});.index(u;["k"]);.tget(u; [1 2])"#), Err(Kind::Shape));
    assert_eq!(run(&mut rt, r#"u::.table(:{["k" []] ["v" []]});.index(u;["k"]);.tget(u; 1)"#), Ok(":undefined".into()));
}

#[test]
fn aj_edge_cases_inf_nan_ties_self_join_and_overrides() {
    let mut rt = rt();
    // +/-inf timestamps, ties pick last, right overrides non-key/non-time left col
    assert_eq!(
        run(
            &mut rt,
            r#"
            pinf::1e308*10.0; ninf::-(1e308*10.0);
            l::.table(:{;"sym";["A" "A" "A"];"ts";[;ninf;10.0;pinf];"px";[1 2 3];"tag";[9 9 9]});
            r::.table(:{;"sym";["A" "A" "A"];"ts";[;ninf;10.0;10.0];"px";[100 200 201];"extra";[7 8 9]});
            j::.aj(l; r; ["sym" "ts"]);
            [;(j@"px");(j@"tag");(j@"extra")]
            "#
        ),
        Ok("[[100 201 201] [9 9 9] [7 9 9]]".into())
    );
    // NaN rejected even when other table is empty
    assert_eq!(
        run(
            &mut rt,
            r#"
            nan::0.0*1e308*10.0;
            e::.table(:{["ts" []] ["v" []]});
            b::.table(:{;"ts";[;nan];"v";[1]});
            .aj(e; b; "ts")
            "#
        ),
        Err(Kind::Range)
    );
    // Self-join and mixed Int/Flt keys
    assert_eq!(
        run(
            &mut rt,
            r#"
            t::.table(:{["k" [1 2]] ["ts" [10 20]] ["v" [100 200]]});
            s::.aj(t; t; ["k" "ts"]);
            r::.table(:{["k" [1.0 2.0]] ["ts" [5.0 25.0]] ["w" [7 8]]});
            m::.aj(t; r; ["k" "ts"]);
            [;(s@"v");(m@"w")]
            "#
        ),
        Ok("[[100 200] [7 :undefined]]".into())
    );
    // Rank-2 batch matrix upsert into keyed table
    assert_eq!(
        run(
            &mut rt,
            r#"
            q::.table(:{["sym" []] ["seq" []] ["px" []]});
            .index(q; ["sym"]);
            .insert(q; +[;([10 20 10]);([1 2 3]);([100 200 105])]);
            [;(#q);(.tget(q; 10));(.tget(q; 20))]
            "#
        ),
        Ok("[2 [10 3 105] [20 2 200]]".into())
    );
}

#[test]
fn wj_relative_explicit_builtin_and_custom_aggs() {
    let mut rt = rt();
    assert_eq!(
        run(
            &mut rt,
            r#"
            tr::.table(:{["sym" [:A :A :B]] ["ts" [10 25 10]] ["qty" [1 2 3]]});
            qt::.table(:{["sym" [:A :A :A :B]] ["ts" [5 10 20 15]] ["bid" [100 102 104 200]]});
            w::.wj(tr; qt; ["sym" "ts"]; [-5 5]; [;["cnt" :count "bid"] ["sbid" :sum "bid"] ["avgb" :avg "bid"] ["fbid" :first "bid"] ["lbid" :last "bid"] ["minb" :min "bid"] ["maxb" :max "bid"]]);
            [;(w@"cnt");(w@"sbid");(w@"fbid");(w@"lbid");(w@"minb");(w@"maxb");[;(w@"avgb")]]
            "#
        ),
        Ok("[[2 1 1] [202 104 200] [100 104 200] [102 104 200] [100 104 200] [102 104 200] [[101.0 104.0 200.0]]]".into())
    );
    // Explicit per-row windows, empty windows, dict aggs, custom function
    assert_eq!(
        run(
            &mut rt,
            r#"
            tr::.table(:{["ts" [10 20 30]] ["x" [1 2 3]]});
            qt::.table(:{["ts" [5 10 15 25]] ["v" [10 20 30 40]]});
            w::.wj(tr; qt; "ts"; [[5 15 30] [10 10 40]]; :{;"cnt";[:count "v"];"dbl";[;{+/x*2};"v"];"s";[:sum "v"]});
            [;(w@"cnt");(w@"dbl");(w@"s")]
            "#
        ),
        Ok("[[2 0 0] [60 [] []] [30 :undefined :undefined]]".into())
    );
    // Arity check (<5 or >5 args)
    assert_eq!(run(&mut rt, r#"t::.table(:{["ts" [1]]});.wj(t;t;"ts";[0 0])"#), Err(Kind::Arity));
    // Reject overwriting time/key column
    assert_eq!(
        run(&mut rt, r#"t::.table(:{["ts" [1]] ["v" [2]]});.wj(t;t;"ts";[0 0];[;["ts" :sum "v"]])"#),
        Err(Kind::Shape)
    );
}

#[test]
fn rolling_primitives_accuracy_undef_nan_and_matrix() {
    let mut rt = rt();
    // Cancellation & shifted std
    #[cfg(not(feature = "float32"))]
    assert_eq!(
        run(&mut rt, r#"[;(.msum(2; [1e16 1.0 2.0]));(.msum(3; [1.0 1e16 2.0 -1e16]));(.mstd(2; 1000000000.0+[1.0 2.0 3.0]))]"#),
        Ok("[[1e+16 1e+16 3.0] [1.0 1e+16 1.0000000000000004e+16 2.0] [0.0 0.5 0.5]]".into())
    );
    #[cfg(feature = "float32")]
    assert_eq!(
        run(&mut rt, r#"[;(.msum(2; [1e8 1.0 2.0]));(.msum(3; [1.0 2e7 2.0 -2e7]));(.mstd(2; 1000000.0+[1.0 2.0 3.0]))]"#),
        Ok("[[100000000.0 100000000.0 3.0] [1.0 20000000.0 20000004.0 2.0] [0.0 0.5 0.5]]".into())
    );
    // NaN isolation
    assert_eq!(
        run(&mut rt, r#"nan::0.0*1e308*10.0; .mavg(2; [;1.0;nan;2.0;4.0])"#),
        Ok("[1.0 nan nan 3.0]".into())
    );
    // :undefined skipped in mixed lists
    assert_eq!(
        run(&mut rt, r#"[;(.msum(2; [;1;:undefined;3]));(.mavg(2; [;:undefined;2;4]))]"#),
        Ok("[[1 1 3] [:undefined 2.0 3.0]]".into())
    );
    // Rank-2 matrix operates along leading axis
    assert_eq!(
        run(&mut rt, r#".msum(2; [[1 10] [2 20] [3 30]])"#),
        Ok("[[1 10] [3 30] [5 50]]".into())
    );
    // Errors
    assert_eq!(run(&mut rt, r#".mavg(0; [1 2 3])"#), Err(Kind::Range));
    assert_eq!(run(&mut rt, r#".msum(1.5; [1 2 3])"#), Err(Kind::Type));
    assert_eq!(run(&mut rt, r#".mstd(2; 42)"#), Err(Kind::Type));
}

#[test]
fn adversarial_regression_overflow_precision_and_signed_zero() {
    let mut rt = rt();
    // 1. Large-spread finite floats in .mstd and .wj :std must return nan on overflow, never 0.0
    #[cfg(not(feature = "float32"))]
    assert_eq!(
        run(
            &mut rt,
            r#"[;(.mstd(2; [1e308 -1e308 1.0]));(.mstd(2; [1e308 1e308 -1e308]))]"#
        ),
        Ok("[[0.0 nan nan] [0.0 0.0 nan]]".into())
    );
    #[cfg(feature = "float32")]
    assert_eq!(
        run(
            &mut rt,
            r#"[;(.mstd(2; [1e38 -1e38 1.0]));(.mstd(2; [1e308 -1e308 1.0]))]"#
        ),
        Ok("[[0.0 1e+38 5e+37] [nan nan nan]]".into())
    );
    assert_eq!(
        run(
            &mut rt,
            r#"
            l::.table(:{["ts" [1]]});
            r::.table(:{["ts" [1 1]] ["v" [1e308 -1e308]]});
            m::.table(:{;"ts";[1 1 1];"v";[;1e308;-1e308;:undefined]});
            [;(.wj(l; r; "ts"; [0 0]; [;[:std "v"]])@"v");(.wj(l; m; "ts"; [0 0]; [;[:std "v"]])@"v")]
            "#
        ),
        Ok("[[nan] [nan]]".into())
    );

    // 2. Int vs Flt precision near 2^63 (or 2^31 under int32) in .aj and .wj
    #[cfg(all(not(feature = "int32"), not(feature = "float32")))]
    assert_eq!(
        run(
            &mut rt,
            r#"
            l::.table(:{["ts" [9223372036854775807 9223372036854775797]]});
            r::.table(:{["ts" [9223372036854775808.0]] ["v" [99]]});
            l2::.table(:{["ts" [9223372036854775808.0]]});
            r2::.table(:{["ts" [9223372036854775807]] ["v" [77]]});
            [;(.aj(l; r; "ts")@"v");(.wj(l; r; "ts"; [0 0]; [;[:count "v"]])@"v");(.aj(l2; r2; "ts")@"v");(.wj(l2; r2; "ts"; [0 0]; [;[:count "v"]])@"v");(.wj(l2; r2; "ts"; [-2048 0]; [;[:count "v"]])@"v")]
            "#
        ),
        Ok("[[:undefined :undefined] [0 0] [77] [0] [1]]".into())
    );
    #[cfg(all(not(feature = "int32"), feature = "float32"))]
    assert_eq!(
        run(
            &mut rt,
            r#"
            l::.table(:{["ts" [9223372036854775807 9223372036854775797]]});
            r::.table(:{["ts" [9223372036854775808.0]] ["v" [99]]});
            l2::.table(:{["ts" [9223372036854775808.0]]});
            r2::.table(:{["ts" [9223372036854775807]] ["v" [77]]});
            [;(.aj(l; r; "ts")@"v");(.wj(l; r; "ts"; [0 0]; [;[:count "v"]])@"v");(.aj(l2; r2; "ts")@"v");(.wj(l2; r2; "ts"; [0 0]; [;[:count "v"]])@"v");(.wj(l2; r2; "ts"; [-549755813888 0]; [;[:count "v"]])@"v")]
            "#
        ),
        Ok("[[:undefined :undefined] [0 0] [77] [0] [1]]".into())
    );
    #[cfg(all(feature = "int32", not(feature = "float32")))]
    assert_eq!(
        run(
            &mut rt,
            r#"
            l::.table(:{["ts" [2147483647 2147483646]]});
            r::.table(:{["ts" [2147483648.0]] ["v" [99]]});
            l2::.table(:{["ts" [2147483648.0]]});
            r2::.table(:{["ts" [2147483647]] ["v" [77]]});
            [;(.aj(l; r; "ts")@"v");(.wj(l; r; "ts"; [0 0]; [;[:count "v"]])@"v");(.aj(l2; r2; "ts")@"v");(.wj(l2; r2; "ts"; [0 0]; [;[:count "v"]])@"v");(.wj(l2; r2; "ts"; [-1 0]; [;[:count "v"]])@"v")]
            "#
        ),
        Ok("[[:undefined :undefined] [0 0] [77] [0] [1]]".into())
    );
    #[cfg(all(feature = "int32", feature = "float32"))]
    assert_eq!(
        run(
            &mut rt,
            r#"
            l::.table(:{["ts" [2147483647 2147483646]]});
            r::.table(:{["ts" [2147483648.0]] ["v" [99]]});
            l2::.table(:{["ts" [2147483648.0]]});
            r2::.table(:{["ts" [2147483647]] ["v" [77]]});
            [;(.aj(l; r; "ts")@"v");(.wj(l; r; "ts"; [0 0]; [;[:count "v"]])@"v");(.aj(l2; r2; "ts")@"v");(.wj(l2; r2; "ts"; [0 0]; [;[:count "v"]])@"v");(.wj(l2; r2; "ts"; [-128 0]; [;[:count "v"]])@"v")]
            "#
        ),
        Ok("[[:undefined :undefined] [0 0] [77] [0] [1]]".into())
    );

    // 3. -0.0 vs +0.0 timestamp ordering & tie-breaking in .aj and .wj
    assert_eq!(
        run(
            &mut rt,
            r#"
            la::.table(:{;"ts";[-0.0]});
            ra::.table(:{;"ts";[0.0];"v";[42]});
            lt::.table(:{;"k";[:A :A];"ts";[0.0 -0.0]});
            rt2::.table(:{;"k";[:A :A];"ts";[0.0 -0.0];"v";[10 20]});
            [;(.aj(la; ra; "ts")@"v");(.aj(lt; rt2; ["k" "ts"])@"v");(.wj(la; ra; "ts"; [-0.0 -0.0]; [;[:count "v"]])@"v")]
            "#
        ),
        Ok("[[42] [20 20] [1]]".into())
    );

    // 4. .msum integer overflow promotes to BigInt (or Range without bigint)
    #[cfg(all(not(feature = "int32"), feature = "bigint"))]
    assert_eq!(
        run(
            &mut rt,
            r#"[;(.msum(2; [9223372036854775807 1]));(.msum(5; [9223372036854775807 1]));(.msum(3; [;9223372036854775807;:undefined;1]));(.msum(2; [[9223372036854775807 10] [1 20]]))]"#
        ),
        Ok("[[9223372036854775807 9223372036854775808] [9223372036854775807 9223372036854775808] [9223372036854775807 9223372036854775807 9223372036854775808] [[9223372036854775807 10] [9223372036854775808 30]]]".into())
    );
    #[cfg(all(not(feature = "int32"), not(feature = "bigint")))]
    assert_eq!(
        run(&mut rt, r#".msum(2; [9223372036854775807 1])"#),
        Err(Kind::Range)
    );
    #[cfg(all(feature = "int32", feature = "bigint"))]
    assert_eq!(
        run(
            &mut rt,
            r#"[;(.msum(2; [2147483647 1]));(.msum(5; [2147483647 1]));(.msum(3; [;2147483647;:undefined;1]));(.msum(2; [[2147483647 10] [1 20]]))]"#
        ),
        Ok("[[2147483647 2147483648] [2147483647 2147483648] [2147483647 2147483647 2147483648] [[2147483647 10] [2147483648 30]]]".into())
    );
    #[cfg(all(feature = "int32", not(feature = "bigint")))]
    assert_eq!(
        run(&mut rt, r#".msum(2; [2147483647 1])"#),
        Err(Kind::Range)
    );
}
