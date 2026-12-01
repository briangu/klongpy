"""
Regression tests capturing runtime correctness issues discovered during the
v2.0 Klong runtime audit across `klong-core` and `klong-rt`.
"""
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from klongpy import KlongInterpreter
from klongpy.backends import host_ops
from klongpy.core import KGSym
from klongpy.errors import KlongArityError, KlongRangeError, KlongSyntaxError, KlongTypeError


ROOT = Path(__file__).resolve().parent.parent
CHECKOUT_KG = ROOT / "native" / "target" / "release" / "kg"
KG_BIN = Path(os.environ.get("KLONG_NATIVE") or (
    CHECKOUT_KG if CHECKOUT_KG.is_file() else shutil.which("kg") or CHECKOUT_KG
))


def _require_kg():
    if os.environ.get("KLONG_NATIVE"):
        assert os.access(KG_BIN, os.X_OK), f"KLONG_NATIVE is not executable: {KG_BIN}"
    elif not KG_BIN.is_file():
        pytest.skip(f"native kg binary not built at {KG_BIN}")


def _run_kg(expr, *extra_args, timeout=15.0):
    _require_kg()
    return subprocess.run(
        [str(KG_BIN), *extra_args, "-e", expr],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Lexer, Parser, Formatter, Interner, and Diagnostics
# ---------------------------------------------------------------------------


def test_parser_unexpected_utf8_string_does_not_panic():
    res = _run_kg('(1 "aaaaaaaaaaaaaaaé")')
    assert "panicked" not in res.stderr
    assert res.returncode == 1
    assert "syntax error" in res.stderr


def test_overlong_qualified_name_does_not_corrupt_sym_x():
    k = KlongInterpreter()
    with pytest.raises(KlongSyntaxError):
        k("a." + "b" * 260)
    assert k("x::10; x") == 10
    assert k("{[x]; 1}@0") == 1


def test_formatting_cyclic_dict_terminates_quickly():
    try:
        res = _run_kg('d:::{}; d,"a",d; d,"b",d; d', "--max-nest", "25", timeout=2.0)
    except subprocess.TimeoutExpired:
        pytest.fail("formatting cyclic dict hung past 2s timeout even with --max-nest 25")
    assert res.returncode == 1


def test_parser_max_depth_enforced_on_elif_chain():
    # Wrapped in an uncalled function so only the parser runs (not evaluator depth).
    chain = "f::{:[0;0" + ":|0;0" * 40 + ";42]}; 1"
    res = _run_kg(chain, "--max-depth", "10")
    assert res.returncode != 0


def test_parser_max_depth_enforced_on_comment_chain():
    chain = '.comment("a")a' * 40 + " 42"
    res = _run_kg(chain, "--max-depth", "10")
    assert res.returncode != 0


def test_arity_does_not_wrap_to_nilad_at_256_params():
    params = ";".join(f"p{i}" for i in range(256))
    res = _run_kg(f"f({params})::{{p0}}; f")
    assert res.stdout.strip() != ":nilad"


def test_arity_does_not_wrap_to_nilad_at_256_projection_holes():
    holes = ";" * 255
    res = _run_kg(f"f::{{1}}; f({holes})")
    assert res.stdout.strip() != ":nilad"


def test_expr_array_strict1_requires_semicolon_separators():
    res = _run_kg("[;1 2]", "--strict", "1")
    assert res.returncode == 1
    assert "syntax error" in res.stderr


def test_expr_array_comment_newline_before_closing_bracket():
    k = KlongInterpreter()
    assert list(k('[;1 :"c"\n]')) == [1]


def test_comment_repeating_multibyte_utf8_marker():
    k = KlongInterpreter()
    assert k('.comment("é")abcdéé 42') == 42


def test_qualified_name_max_length_enforced_inside_module():
    k = KlongInterpreter()
    with pytest.raises(KlongSyntaxError):
        k(".module(:m); a." + "b" * 300 + "::1")


def test_destructure_rejects_invalid_qualified_segment():
    k = KlongInterpreter()
    with pytest.raises(KlongSyntaxError):
        k("[a.1 c]::[1 2]; c")


def test_direct_arg_stray_closer_does_not_corrupt_named_fn_scope():
    k = KlongInterpreter()
    # In strict 0, stray ) is a syntax warning/datum, not closing the inner anonymous function `{...}`.
    # `x` inside the inner `{...}` should not be falsely rejected as a named-param error of outer `f(a)`.
    try:
        k("f(a)::{ {);x} }")
    except KlongSyntaxError as exc:
        assert "is not available in a function with named parameters" not in str(exc)


def test_error_render_caret_aligned_for_utf8_source():
    res = _run_kg('"ééé"+1')
    lines = res.stderr.splitlines()
    src_line = next(l for l in lines if '"ééé"+1' in l)
    caret_line = lines[lines.index(src_line) + 1]
    # Caret for `+` should align with the `+` character column, not shifted by 3 extra UTF-8 bytes.
    assert caret_line.index("^") == src_line.index("+")


# ---------------------------------------------------------------------------
# Dictionary Hashing, Equality, and Value Semantics
# ---------------------------------------------------------------------------


def test_dict_lookup_big_vs_flt_2p63_with_hash_index():
    k = KlongInterpreter()
    expr = (
        "d:::{}; {d,x;0}'[[1 1] [2 2] [3 3] [4 4] [5 5] [6 6] [7 7] [8 8] [9 9]];"
        "b::2^63; f::9223372036854775808.0; d,[;b;222]; d?f"
    )
    assert k(expr) == 222


def test_dict_lookup_large_int_vs_flt_consistent_across_sizes():
    k = KlongInterpreter()
    small = k("s:::{}; s,[9007199254740993 111]; s?9007199254740992.0")
    large = k(
        "d:::{}; {d,x;0}'[[1 1] [2 2] [3 3] [4 4] [5 5] [6 6] [7 7] [8 8] [9 9]];"
        "d,[9007199254740993 111]; d?9007199254740992.0"
    )
    assert small == large


def test_dict_nan_key_rejected():
    k = KlongInterpreter()
    with pytest.raises(KlongRangeError):
        k("inf::1e308*10; nan::inf-inf; d:::{}; d,[;nan;1]")
    assert k('((.try({d,[;nan;x]};,1))@1)@"kind"') == "range"


# ---------------------------------------------------------------------------
# BigInt Arithmetic and Comparisons
# ---------------------------------------------------------------------------


def test_bigint_match_is_exact():
    k = KlongInterpreter()
    assert k("(10^20)~((10^20)+1)") == 0
    assert k("(10^400)~(10^500)") == 0


def test_bigint_integer_division_preserves_precision():
    k = KlongInterpreter()
    assert k("((2^64)+3):%1") == (2**64) + 3
    assert k("(10^400):%1") == 10**400


def test_bigint_negative_one_to_odd_power():
    k = KlongInterpreter()
    assert k("(-1)^((2^64)+1)") == -1
    assert k("(-1)^((10^400)+1)") == -1


def test_bigint_add_infinity():
    k = KlongInterpreter()
    res = k("inf::1e308*10; (10^20)+inf")
    assert res == float("inf")


def test_bigint_remainder():
    k = KlongInterpreter()
    assert k("(10^20)!7") == 2


# ---------------------------------------------------------------------------
# Scoping, Modules, and Function Application
# ---------------------------------------------------------------------------


def test_anonymous_fn_inside_named_fn_cannot_mutate_caller_locals():
    k = KlongInterpreter()
    res = k("outer(a)::{inner(10); a}; inner(b)::{ {a::99}@0 }; outer(5)")
    assert res == 5


def test_classic_module_global_reassigned_from_function():
    k = KlongInterpreter()
    k(".module(:m); g::10; .module(0); f::{a::g; g::20; [;a;g]}")
    assert list(k("f()")) == [10, 20]
    assert k("g") == 20


def test_named_param_function_partial_application_via_at():
    k = KlongInterpreter()
    assert k("f(a;b)::{a+b}; (f@[1])@2") == 3


# ---------------------------------------------------------------------------
# Primitives, Adverbs, Fast Paths, and .fmt
# ---------------------------------------------------------------------------


def test_reshape_rejects_rank2_shape_on_numeric_vector():
    k = KlongInterpreter()
    with pytest.raises(KlongTypeError):
        k("[[2 2] [2 2]]:^[1 2 3 4]")


def test_float_sum_preserves_negative_zero_on_short_vector():
    res = _run_kg("+/[-0.0 -0.0]")
    assert res.returncode == 0
    assert res.stdout.strip() == "-0.0"


def test_over_min_max_on_string_matches_dyad_type_error():
    k = KlongInterpreter()
    with pytest.raises(KlongTypeError):
        k('&/"cba"')
    with pytest.raises(KlongTypeError):
        k('|/"cba"')


def test_scalar_power_whole_float_does_not_saturate_to_i64_bounds():
    k = KlongInterpreter()
    assert k("2.0^100") == pytest.approx(2.0**100)
    assert k("(-2.0)^101") == pytest.approx((-2.0) ** 101)


def test_abs_of_negative_zero_is_positive_zero():
    res = _run_kg("#(-0.0)")
    assert res.returncode == 0
    assert res.stdout.strip() == "0.0"


def test_grade_rank2_float_array_with_nan():
    k = KlongInterpreter()
    assert list(k("n::0.0*1e308*10.0; <[2 1]:^(1.0,n)")) == [0, 1]


def test_amend_depth_infinite_float_index_is_type_error():
    k = KlongInterpreter()
    with pytest.raises(KlongTypeError):
        k("[[1 2]]:-(5.5,(1e308*10.0))")


def test_reciprocal_zero_in_list_matches_scalar_undefined():
    res = _run_kg("%[0]")
    assert res.returncode == 0
    assert res.stdout.strip() == "[:undefined]"


def test_converge_large_integers_uses_exact_equality():
    k = KlongInterpreter()
    assert k("{:[x>0;x-1;0]}:~100002") == 0


def test_grade_nested_list_with_leading_empty_list():
    k = KlongInterpreter()
    assert list(k("<[[[] 5] [3]]")) == [1, 0]


def test_index_depth_dispatches_on_function():
    k = KlongInterpreter()
    assert k("{y+x*x}:@[2 3]") == 7


def test_fmt_decimal_spec_accepts_bigint():
    k = KlongInterpreter()
    assert k('.fmt("{:10.2}"; 2^100)') == "1267650600228229401496703205376.00"


# ---------------------------------------------------------------------------
# Native Table Operations (`table.rs`)
# ---------------------------------------------------------------------------


def test_table_insert_single_row_of_lists_does_not_corrupt():
    res = _run_kg(
        't::.table(:{["a" [[1 2]]] ["b" [[3 4]]]});'
        '.insert(t; [[5 6] [7 8]]);'
        '[;(#t);(t@"a")]'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "[2 [[1 2] [5 6]]]"


def test_table_insert_single_row_mixed_list_and_scalar():
    res = _run_kg(
        't::.table(:{["a" [[1 2]]] ["b" ["x"]]});'
        '.insert(t; [[3 4] "y"]);'
        '#t'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "2"


def test_table_insert_empty_batch_is_noop():
    res = _run_kg(
        't::.table(:{["a" [1 2]] ["b" ["x" "y"]]});'
        '.insert(t; []);'
        '#t'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "2"


def test_table_set_index_rejects_duplicate_keys():
    res = _run_kg(
        't::.table(:{["k" [1 1]] ["v" [10 20]]});'
        '.index(t; ["k"])'
    )
    assert res.returncode == 1


def test_table_insert_widening_preserves_existing_integer_key_identity():
    res = _run_kg(
        't::.table(:{["k" [9007199254740992 9007199254740993]] ["v" [10 20]]});'
        '.index(t;["k"]);'
        '.insert(t;[;9007199254740992.0;30]);'
        '.insert(t;[9007199254740993 40]);'
        '[;(#t);((t@"k")@1);(t@"v")]'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "[2 9007199254740993 [30.0 40.0]]"



# ---------------------------------------------------------------------------
# Re-Review Follow-On Findings
# ---------------------------------------------------------------------------


def test_floor_and_idiv_large_float_do_not_saturate():
    k = KlongInterpreter()
    assert k("_(2.0^63)") == 2**63
    assert list(k("_[;(2.0^63);-(2.0^64)]")) == [2**63, -(2**64)]
    assert k("(2.0^100):%1.0") == 2**100


def test_projection_inline_lambda_keeps_callback_scope():
    k = KlongInterpreter()
    assert k("g(fn)::{fn(2)}; f(a)::{[p]; p::{x+y+a}(1;); g(p)}; f(10)") == 13


def test_projection_local_fn_var_keeps_binding_across_named_fn():
    k = KlongInterpreter()
    assert k("g(fn)::{fn(2)}; f(a)::{[cb p]; cb::{x+y+a}; p::cb(1;); g(p)}; f(10)") == 13


def test_is_defined_respects_lex_base_for_unresolved_projection():
    k = KlongInterpreter()
    assert k("h(n)::{[p]; p::u(1;); 42}; outer::{[u]; u::{x+y}; h(1)}; outer()") == 42


def test_file_module_with_classic_module_block_reassigns_module_var(tmp_path):
    mod = tmp_path / "inner_mod.kg"
    mod.write_text(
        ".module(:inner)\n"
        "cnt::0\n"
        ".module(0)\n"
        "inc::{cnt::cnt+1}\n"
        "get::{cnt}\n"
        'export:::{;"inc";inc;"get";get}\n'
    )
    k = KlongInterpreter()
    k(f'.l("{mod.as_posix()}";:innerMod)')
    k("innerMod.inc()")
    assert k("innerMod.get()") == 1


def test_python_bridge_zero_arg_call_checks_arity():
    k = KlongInterpreter()
    k("f(a;b)::{a+b}")
    with pytest.raises(KlongArityError):
        k["f"]()
    p = k("f@[1]")
    with pytest.raises(KlongArityError):
        p()


def test_table_insert_single_nested_row_on_empty_table():
    res = _run_kg(
        't::.table(:{["a" []] ["b" []]});'
        '.insert(t; [[1 2 3] 10]);'
        '[;(#t);(t@"a");(t@"b")]'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "[1 [[1 2 3]] [10]]"


def test_table_insert_single_nested_row_widening_scalar_col0():
    res = _run_kg(
        't::.table(:{["a" [1]] ["b" [10]]});'
        '.insert(t; [[1 2 3] 20]);'
        '[;(#t);(t@"a");(t@"b")]'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "[2 [1 [1 2 3]] [10 20]]"


def test_table_insert_single_nested_row_when_row0_is_non_list():
    res = _run_kg(
        't::.table(:{["a" [:undefined [1 2]]] ["b" [10 20]]});'
        '.insert(t; [[3 4] 30]);'
        '#t'
    )
    assert res.returncode == 0
    assert res.stdout.strip() == "3"


def test_converge_array_with_nan_terminates():
    res = _run_kg("{,((-1.0)^0.5)}:~0", "--steps", "100", timeout=2.0)
    assert res.returncode == 0
    assert res.stdout.strip() == "[nan]"


def test_converge_equal_bigint_and_float_terminates():
    k = KlongInterpreter()
    assert k("c::0; {c::c+1; :[c=1; 2.0^100; 2^100]}:~(2^100); c") == 1


def test_bigint_rem_mixed_float():
    k = KlongInterpreter()
    assert k("(2^64)!2.5") == 1.0
    assert k("5.5!(2^64)") == 5.5


def test_bigint_div_overflow_and_finiteness():
    k = KlongInterpreter()
    with pytest.raises(KlongRangeError):
        k("(10^400)%2.0")
    with pytest.raises(KlongRangeError):
        k("(10^400)%(1e308*10)")
    assert k("(2^1000)%(1e-20)") == float("inf")


def test_fmt_decimal_spec_huge_bigint_raises_range():
    k = KlongInterpreter()
    with pytest.raises(KlongRangeError):
        k('.fmt("{:5.2}"; 2^2000)')


def test_read_datum_does_not_truncate_string_across_channel_chunk(tmp_path):
    path = tmp_path / "long_string.txt"
    body = "a" * 5000 + "Z"
    path.write_text(f'"{body}"\n')
    res = _run_kg(f'.fc(.ic("{path.as_posix()}")); s::.r(); .cc(.fc(0)); #s')
    assert res.returncode == 0
    assert res.stdout.strip() == "5001"


def test_fmt_oom_short_circuits_on_shared_dag():
    try:
        res = _run_kg("30{[;x;x]}:*[1 2]", "--heap-limit", "2M", timeout=2.0)
    except subprocess.TimeoutExpired:
        pytest.fail("formatting shared DAG hung past 2s after OOM under --heap-limit 2M")
    assert res.returncode == 1


def test_parser_max_depth_enforced_on_newline_adverb_chain():
    _require_kg()
    src = "{1" + "\n+'2" * 2000 + "}"
    res = subprocess.run(
        [str(KG_BIN), "ast", "-"],
        input=src,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    assert res.returncode != 0


def test_host_ops_index_in_depth_dispatches_on_function():
    k = KlongInterpreter()
    fn = k("{y+x*x}")
    arr = np.array([2, 3])
    assert host_ops.eval_dyad_index_in_depth(fn, arr, k._backend) == 7
    hosted = k._backend.kg_asarray([2, 3])
    assert host_ops.eval_dyad_index_in_depth(fn, hosted, k._backend) == 7
    dyad = k("{x+y}")
    assert dyad(hosted, hosted).tolist() == [4, 6]


def test_hosted_convergence_compares_nan_positions():
    k = KlongInterpreter()
    # The first iteration moves NaN. The second leaves it in place.
    assert k("n::((-1.0)^0.5); c::0; {c::c+1; [;2.0;n;-0.0]}:~[;n;2.0;-0.0]; c") == 2


def test_hosted_floor_preserves_integers_and_checks_nonfinite_values():
    k = KlongInterpreter()
    ints = [16777217, (1 << 63) - 1, -(1 << 63)]
    k["a"] = k._backend.kg_asarray(ints)
    assert k("_a").tolist() == ints
    k["a"] = k._backend.kg_asarray([0.0, float("-inf")])
    with pytest.raises(KlongRangeError):
        k("_a")


def test_bigint_min_max_with_nan():
    res = _run_kg("nan::0.0*(1e308*10); [;(nan&(2^100));((2^100)&nan);(nan|(2^100));((2^100)|nan)]")
    assert res.returncode == 0
    assert res.stdout.strip() == "[nan nan nan nan]"


def test_construction_alloc_failure_reproducers_do_not_abort(tmp_path):
    _require_kg()
    locals_200 = "{[" + " ".join(f"a{i}" for i in range(200)) + "]; 1}"
    head_destr_200 = "{[" + " ".join(f"a{i}" for i in range(200)) + "]::!200; 1}"
    destr_64 = "[" + " ".join(f"a{i}" for i in range(64)) + "]::!64"
    params_200 = "f(" + ";".join(f"p{i}" for i in range(200)) + ")::{p0}"
    destr_200 = "[" + " ".join(f"a{i}" for i in range(200)) + "]::!200"
    earr_200 = "[;" + ";".join(str(i) for i in range(200)) + "]"
    edict_100 = ":{;" + ";".join(f'"k{i}";{i}' for i in range(100)) + "}"
    prog_200 = "{ " + "; ".join(str(i) for i in range(200)) + " }"
    qual_127 = ".".join(["a"] * 127)
    cases = [
        (6, locals_200),
        (6, head_destr_200),
        (6, destr_64),
        (6, params_200),
        (6, destr_200),
        (8, earr_200),
        (11, edict_100),
        (8, prog_200),
        (1, qual_127),
        (1, "^(100{,x}:*1)"),
        (4, "((-2),(200#1)):^1"),
        (2, "[1]:=[;1;(200#1)]"),
        (1, "2^10000"),
    ]
    for n, src in cases:
        for flag in ("--fail-every", "--fail-after"):
            p = subprocess.run(
                [str(KG_BIN), flag, str(n), "--conformance"],
                input=src.encode(),
                capture_output=True,
                timeout=30.0,
            )
            assert p.returncode in (0, 1), (
                f"{flag} {n} aborted/crashed (rc={p.returncode}) for {src[:60]!r}: "
                f"{p.stderr.decode(errors='replace')[-200:]}"
            )
            assert "internal" not in p.stdout.decode(errors="replace")


def test_file_mode_large_script_and_fail_after_try_recovery(tmp_path):
    _require_kg()
    script = tmp_path / "large_script.kg"
    # Script >= 512 B: reading the file itself must happen before arming HEAP limits/faults.
    script.write_text('x::"' + ("a" * 700) + '"\n.p(#x)\n', encoding="utf-8")
    p = subprocess.run(
        [str(KG_BIN), "--fail-every", "1", str(script)],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert p.returncode in (0, 1), f"FILE mode >=512B crashed under --fail-every 1: {p.stderr}"

    # --fail-after sweep across parse and eval: every k returns cleanly (no abort),
    # and hitting inside .try({!50000};[]) disarms and lets 1+1 recover.
    recovered = []
    for k in range(1, 13):
        rec = _run_kg('r::.try({!50000};[]); .p(.json([;(r@0);((r@1)@"kind");1+1]))', "--fail-after", str(k))
        assert rec.returncode in (0, 1), f"--fail-after {k} crashed (rc={rec.returncode}): {rec.stderr}"
        assert "internal" not in rec.stderr
        if rec.returncode == 0:
            recovered.append(rec.stdout.strip().splitlines()[0])
    assert '[0,"memory",2]' in recovered

    # --heap-limit .try construction recovery followed by 1+1.
    lim = _run_kg('r::.try({!10000000};[]); .p(.json([;(r@0);((r@1)@"kind");1+1]))', "--heap-limit", "1M")
    assert lim.returncode == 0, lim.stderr
    assert lim.stdout.strip().splitlines()[0] == '[0,"memory",2]'


def test_repl_mode_under_fault_injection_and_heap_limit():
    _require_kg()
    for flag, val in (("--fail-every", "1"), ("--fail-after", "1"), ("--heap-limit", "20K")):
        p1 = subprocess.run(
            [str(KG_BIN), flag, val],
            input="1+1\n]q\n",
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p1.returncode == 0, f"REPL {flag} {val} failed (rc={p1.returncode}): {p1.stderr}"
        assert p1.stdout.strip().splitlines() == ["2"]

        p2 = subprocess.run(
            [str(KG_BIN), flag, val],
            input="!2000\n1+1\n]q\n",
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p2.returncode == 0, f"REPL {flag} {val} recovery failed (rc={p2.returncode}): {p2.stderr}"
        assert "memory error" in p2.stderr
        assert "2" in p2.stdout.strip().splitlines()


def test_bigint_formatting_and_ratio_under_heap_limit_and_fault_injection():
    _require_kg()
    cases = [
        (["--conformance", "--heap-limit", "32K"], "1" + ("0" * 4999)),
        (["--conformance", "--heap-limit", "20K"], "1" + ("0" * 4999)),
        (["--conformance", "--heap-limit", "32K"], "$2^10000"),
        (["--conformance", "--heap-limit", "20K"], "$2^10000"),
        (["--conformance", "--heap-limit", "128K"], "2^100000"),
        (["--conformance", "--heap-limit", "48K"], "2^100000"),
        (["--conformance", "--heap-limit", "64K"], "a::2^100000; b::(2^100000)+1; a%b"),
        (["--conformance", "--fail-every", "1"], "a::2^100000; b::(2^100000)+1; a%b"),
        (["--conformance", "--fail-after", "1"], "a::2^100000; b::(2^100000)+1; a%b"),
    ]
    for args, expr in cases:
        p = subprocess.run(
            [str(KG_BIN), *args],
            input=expr,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode in (0, 1), f"{args} crashed (rc={p.returncode}) for {expr[:30]!r}: {p.stderr}"
        if p.returncode == 1:
            assert p.stdout.strip() == "error: memory", f"unexpected error output: {p.stdout!r} {p.stderr!r}"

    # 2^10000 with formatting across --fail-every 1..=13 and --fail-after 1..=13
    for flag in ("--fail-every", "--fail-after"):
        for k in range(1, 14):
            p = subprocess.run(
                [str(KG_BIN), "--conformance", flag, str(k)],
                input="2^10000",
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p.returncode in (0, 1), f"{flag} {k} crashed (rc={p.returncode}): {p.stderr}"
            if p.returncode == 1:
                assert p.stdout.strip() == "error: memory"


def test_rank2_matrix_py_repr_under_fail_after_no_undefined():
    _require_kg()
    for k in range(1, 16):
        p = _run_kg('m::(2,100):^!200; .fmt("{:1.2}";,m)', "--fail-after", str(k))
        assert p.returncode == 1, f"--fail-after {k} unexpected rc={p.returncode}: {p.stderr}"
        assert ":undefined" not in p.stderr, f":undefined leaked into py_repr at k={k}: {p.stderr}"


def test_bigint_ratio_idiv_rem_heap_limit_sweep_no_abort():
    _require_kg()
    limits = [
        "16K", "32K", "48K", "64K", "80K", "96K", "112K", "120K",
        "128K", "144K", "160K", "192K", "224K", "256K", "320K",
    ]
    exprs = [
        "a::2^50000; b::(2^50000)+1; a%b",
        "a::2^50000; b::(2^49999)+1; a:%b",
        "a::2^50000; b::(2^49999)+1; a!b",
        "a::2^100000; b::(2^100000)+1; a%b",
        "a::2^100000; b::(2^99999)+1; a:%b",
        "a::2^100000; b::(2^99999)+1; a!b",
        "a::2^200000; b::(2^200000)+1; a%b",
        "a::2^200000; b::(2^199999)+1; a:%b",
        "a::2^200000; b::(2^199999)+1; a!b",
    ]
    for expr in exprs:
        for lim in limits:
            p = subprocess.run(
                [str(KG_BIN), "--conformance", "--heap-limit", lim],
                input=expr,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p.returncode in (0, 1), f"{lim} crashed (rc={p.returncode}) for {expr}: {p.stderr}"
            if p.returncode == 1:
                assert p.stdout.strip() == "error: memory", (
                    f"{lim} {expr}: unexpected output {p.stdout!r} {p.stderr!r}"
                )


def test_repl_mode_long_lines_under_heap_limit():
    _require_kg()
    cases = [
        ("20K", "/" + ("x" * 25000) + "\n1+1\n]q\n"),
        ("20K", "a::!1200;1\n/" + ("x" * 12000) + "\n1+1\n]q\n"),
        ("20K", '"' + ("x" * 10000) + '"\n1+1\n]q\n'),
        ("32K", '"' + ("x" * 25000) + '"\n1+1\n]q\n'),
    ]
    for lim, inp in cases:
        p = subprocess.run(
            [str(KG_BIN), "--heap-limit", lim],
            input=inp,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode == 0, f"REPL --heap-limit {lim} aborted (rc={p.returncode}): {p.stderr}"
        lines = [line.strip() for line in p.stdout.splitlines() if line.strip()]
        assert lines and lines[-1] == "2", f"REPL --heap-limit {lim} did not recover: {p.stdout!r} {p.stderr!r}"


def test_json_bigint_oom_never_produces_partial_json():
    _require_kg()
    for k in range(21, 36):
        p = subprocess.run(
            [str(KG_BIN), "--fail-after", str(k)],
            input="a::2^100000\n.json(1,a)\n]q\n",
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode == 0, f"REPL .json --fail-after {k} failed (rc={p.returncode}): {p.stderr}"
        assert "[1,]" not in p.stdout, f"silent invalid JSON '[1,]' at --fail-after {k}: {p.stdout!r}"

    for lim in ("32K", "64K"):
        p = subprocess.run(
            [str(KG_BIN), "--conformance", "--heap-limit", lim],
            input=".json([;1;(2^100000)])",
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode in (0, 1), f".json --heap-limit {lim} crashed (rc={p.returncode}): {p.stderr}"
        assert "[1,]" not in p.stdout
        if p.returncode == 1:
            assert p.stdout.strip() == "error: memory"

    unjson_expr = '.unjson("1' + ("0" * 20000) + '")'
    for lim in ("32K", "48K", "64K"):
        p = subprocess.run(
            [str(KG_BIN), "--conformance", "--heap-limit", lim],
            input=unjson_expr,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode == 1, f".unjson --heap-limit {lim} unexpected rc={p.returncode}: {p.stderr}"
        assert p.stdout.strip() == "error: memory", f".unjson at {lim}: {p.stdout!r} {p.stderr!r}"

    for flag in ("--fail-after", "--fail-every"):
        for k in range(1, 26):
            p = subprocess.run(
                [str(KG_BIN), "--conformance", flag, str(k)],
                input=unjson_expr,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p.returncode in (0, 1), f".unjson {flag} {k} crashed (rc={p.returncode}): {p.stderr}"
            if p.returncode == 1:
                assert p.stdout.strip() == "error: memory", f".unjson {flag} {k}: {p.stdout!r}"

            p_repl = subprocess.run(
                [str(KG_BIN), flag, str(k)],
                input=unjson_expr + "\n1+1\n]q\n",
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p_repl.returncode == 0, f"REPL .unjson {flag} {k} crashed (rc={p_repl.returncode}): {p_repl.stderr}"
            lines = [line.strip() for line in p_repl.stdout.splitlines() if line.strip()]
            assert lines and lines[-1] == "2", f"REPL .unjson {flag} {k} did not recover: {p_repl.stdout!r}"


def test_lexer_bigint_literal_oom_returns_memory_error():
    _require_kg()
    lit_20k = "1" + ("0" * 20000)
    colon_20k = ":1" + ("0" * 20000)
    lit_50k = "1" + ("0" * 50000)

    for expr in (lit_20k, colon_20k):
        for lim in ("20K", "32K", "48K"):
            p = subprocess.run(
                [str(KG_BIN), "--conformance", "--heap-limit", lim],
                input=expr,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p.returncode == 1, f"--heap-limit {lim} unexpected rc={p.returncode}: {p.stderr}"
            assert p.stdout.strip() == "error: memory", f"expected error: memory at {lim}, got {p.stdout!r}"

        p64 = subprocess.run(
            [str(KG_BIN), "--conformance", "--heap-limit", "64K"],
            input=expr,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p64.returncode in (0, 1), f"--heap-limit 64K crashed (rc={p64.returncode}): {p64.stderr}"
        if p64.returncode == 1:
            assert p64.stdout.strip() == "error: memory"
        else:
            assert p64.stdout.strip() == lit_20k

    for lim in ("48K", "64K"):
        p50 = subprocess.run(
            [str(KG_BIN), "--conformance", "--heap-limit", lim],
            input=lit_50k,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p50.returncode == 1, f"50k --heap-limit {lim} unexpected rc={p50.returncode}: {p50.stderr}"
        assert p50.stdout.strip() == "error: memory"

    for expr in (lit_20k, colon_20k, lit_50k):
        for flag in ("--fail-after", "--fail-every"):
            for k in range(1, 26):
                p = subprocess.run(
                    [str(KG_BIN), "--conformance", flag, str(k)],
                    input=expr,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                assert p.returncode in (0, 1), (
                    f"{flag} {k} crashed (rc={p.returncode}) for len={len(expr)}: {p.stderr}"
                )
                if p.returncode == 1:
                    assert p.stdout.strip() == "error: memory", (
                        f"{flag} {k} expected error: memory, got {p.stdout!r}"
                    )

                p_repl = subprocess.run(
                    [str(KG_BIN), flag, str(k)],
                    input=expr + "\n1+1\n]q\n",
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                assert p_repl.returncode == 0, (
                    f"REPL {flag} {k} crashed (rc={p_repl.returncode}) for len={len(expr)}: {p_repl.stderr}"
                )
                lines = [line.strip() for line in p_repl.stdout.splitlines() if line.strip()]
                assert lines and lines[-1] == "2", (
                    f"REPL {flag} {k} did not recover for len={len(expr)}: {p_repl.stdout!r}"
                )


def test_d_amend_rank2_rhs_oom_no_undefined():
    _require_kg()
    for k in range(1, 16):
        p = _run_kg("[1]:=((2,100):^!200)", "--fail-after", str(k))
        assert p.returncode == 1, f"--fail-after {k} unexpected rc={p.returncode}: {p.stderr}"
        assert ":undefined" not in p.stderr, f":undefined leaked into d_amend at k={k}: {p.stderr}"


def test_wide_call_alloc_failure_does_not_abort():
    _require_kg()
    args_60 = ";".join(str(i) for i in range(60))
    cases = [
        ("wide_fmt_60", f'.fmt("{{}}";{args_60})'),
        ("wide_fmt_proj_60", f'p::.fmt("{{}}";;{args_60}); p(0)'),
        ("wide_fmt_apply_60", '.fmt@(["{}"],!59)'),
        ("wide_fmt_apply_proj_60", f'p::.fmt("{{}}";;{args_60}); p@[0]'),
        ("wide_fmt_apply_keep_60", 'p2::.fmt("{}";;;0); p2@(!59)'),
    ]
    for name, expr in cases:
        for stride in (1, 6, 10):
            p = subprocess.run(
                [str(KG_BIN), "--conformance", "--fail-every", str(stride)],
                input=expr,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p.returncode in (0, 1), (
                f"{name} --fail-every {stride} aborted/crashed (rc={p.returncode}): {p.stderr}"
            )
            if p.returncode == 1:
                out = p.stdout.strip()
                assert out.startswith("error: "), f"{name} --fail-every {stride}: unexpected {out!r}"
                assert "error: internal" not in out

        for k in range(1, 13):
            p = subprocess.run(
                [str(KG_BIN), "--conformance", "--fail-after", str(k)],
                input=expr,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p.returncode in (0, 1), (
                f"{name} --fail-after {k} aborted/crashed (rc={p.returncode}): {p.stderr}"
            )
            if p.returncode == 1:
                out = p.stdout.strip()
                assert out.startswith("error: "), f"{name} --fail-after {k}: unexpected {out!r}"
                assert "error: internal" not in out

        for flag, val in (("--fail-every", "10"), ("--fail-after", "10")):
            p_repl = subprocess.run(
                [str(KG_BIN), flag, val],
                input=expr + "\n1+1\n]q\n",
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert p_repl.returncode == 0, (
                f"REPL {name} {flag} {val} failed (rc={p_repl.returncode}): {p_repl.stderr}"
            )
            lines = [line.strip() for line in p_repl.stdout.splitlines() if line.strip()]
            assert lines and lines[-1] == "2", (
                f"REPL {name} {flag} {val} did not recover: {p_repl.stdout!r} {p_repl.stderr!r}"
            )


def test_qualified_511_symbol_alloc_failure_does_not_abort():
    _require_kg()
    expr = f".module(:{'m' * 255}); {'s' * 255}::777; .module(0); {'s' * 255}"
    base = subprocess.run(
        [str(KG_BIN), "--conformance", "--strict", "2"],
        input=expr,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert base.returncode == 0, f"baseline qual511 failed (rc={base.returncode}): {base.stderr}"
    assert base.stdout.strip() == "777"

    for stride in (1, 2, 3, 5, 10):
        p = subprocess.run(
            [str(KG_BIN), "--conformance", "--fail-every", str(stride)],
            input=expr,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode in (0, 1), f"qual511 --fail-every {stride} aborted (rc={p.returncode}): {p.stderr}"
        if p.returncode == 1:
            assert p.stdout.strip() == "error: memory", f"qual511 --fail-every {stride}: {p.stdout!r} {p.stderr!r}"

    for k in range(1, 16):
        p = subprocess.run(
            [str(KG_BIN), "--conformance", "--fail-after", str(k)],
            input=expr,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode in (0, 1), f"qual511 --fail-after {k} aborted (rc={p.returncode}): {p.stderr}"
        if p.returncode == 1:
            assert p.stdout.strip() == "error: memory", f"qual511 --fail-after {k}: {p.stdout!r} {p.stderr!r}"

    for lim in ("16K", "17K", "18K", "19K", "20K", "24K"):
        p = subprocess.run(
            [str(KG_BIN), "--conformance", "--heap-limit", lim],
            input=expr,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode in (0, 1), f"qual511 --heap-limit {lim} aborted (rc={p.returncode}): {p.stderr}"
        if p.returncode == 1:
            assert p.stdout.strip() == "error: memory", f"qual511 --heap-limit {lim}: {p.stdout!r} {p.stderr!r}"

    for flag, val in (("--fail-every", "3"), ("--fail-after", "3"), ("--heap-limit", "18K")):
        p_repl = subprocess.run(
            [str(KG_BIN), flag, val],
            input=expr + "\n1+1\n]q\n",
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p_repl.returncode == 0, f"REPL qual511 {flag} {val} aborted (rc={p_repl.returncode}): {p_repl.stderr}"
        lines = [line.strip() for line in p_repl.stdout.splitlines() if line.strip()]
        assert lines and lines[-1] == "2", f"REPL qual511 {flag} {val} did not recover: {p_repl.stdout!r}"


def test_module_parse_failure_does_not_leak_module_state():
    _require_kg()
    # 1. kg --fail-after 1..6 (including 2) on 511-byte module-qualified parse OOM must not leak module to :avg.
    mod255 = "m" * 255
    expr = f".module(:{mod255}); {'s' * 255}::777; .module(0); {'s' * 255}"
    saw_early_oom = False
    for k in range(1, 7):
        p = subprocess.run(
            [str(KG_BIN), "--fail-after", str(k)],
            input=expr + "\n:avg\n]q\n",
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p.returncode == 0, f"REPL --fail-after {k} failed (rc={p.returncode}): {p.stderr}"
        lines = [line.strip() for line in p.stdout.splitlines() if line.strip()]
        if "memory error" in p.stderr:
            if "1:268:" in p.stderr:
                # Statement 1 (`.module(:m*255)`) completed before statement 2 (`s*255::777`) hit OOM.
                assert lines == [f":avg`{mod255}"], f"REPL --fail-after {k} desynced module state: {lines!r} stderr={p.stderr!r}"
            else:
                saw_early_oom = True
                assert lines == [":avg"], f"REPL --fail-after {k} leaked module state: {lines!r} stderr={p.stderr!r}"
        else:
            assert lines == ["777", ":avg"], f"REPL --fail-after {k} unexpected output: {lines!r} stderr={p.stderr!r}"
    assert saw_early_oom

    # 2. kg REPL syntax error (.module(:mymod); <256*'s'>::1) must not leak :mymod to subsequent :avg or foo::42.
    p_syn = subprocess.run(
        [str(KG_BIN)],
        input=f".module(:mymod); {'s' * 256}::1\n:avg\nfoo::42\n.module(0)\nfoo\n]q\n",
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert p_syn.returncode == 0, f"REPL syntax error test failed (rc={p_syn.returncode}): {p_syn.stderr}"
    syn_lines = [line.strip() for line in p_syn.stdout.splitlines() if line.strip()]
    assert syn_lines == [":avg", "42", "42"], f"REPL syntax error leaked module state: {syn_lines!r}"

    # 3. KlongInterpreter() failed parse after .module(:mymod) must not leak :mymod.
    interp = KlongInterpreter()
    for bad in (".module(:mymod); {x", f".module(:mymod); {'s' * 256}::1"):
        with pytest.raises(KlongSyntaxError):
            interp(bad)
        assert interp.current_module() is None
        avg_sym = interp(":avg")
        assert isinstance(avg_sym, KGSym) and str(avg_sym) == "avg", f"got {avg_sym!r}"
    interp("foo::42")
    assert "foo" in interp.names() and "foo`mymod" not in interp.names()

    # In strict >= 1, `.module(:mymod); @@@` fails at parse time and rolls back :mymod.
    strict_interp = KlongInterpreter(strict=1)
    with pytest.raises(KlongSyntaxError):
        strict_interp(".module(:mymod); @@@")
    assert strict_interp.current_module() is None
    assert str(strict_interp(":avg")) == "avg"

    # Prior module is preserved when a nested .module(:mymod) fails to parse.
    interp(".module(:prev)")
    assert interp.current_module() == "prev"
    with pytest.raises(KlongSyntaxError):
        interp(".module(:mymod); {x")
    assert interp.current_module() == "prev"
    assert str(interp(":avg")) == "avg`prev"


def test_module_eval_failure_keeps_module_and_scope_synced(tmp_path):
    _require_kg()

    # 1. KlongInterpreter post-parse failures before `.module(:mymod)` must not leak `:mymod`.
    for expr, exc_type in (
        ("[1]@5; .module(:mymod)", KlongRangeError),
        ('.extern("f";"int -> int"); .module(:mymod)', KlongTypeError),
    ):
        interp = KlongInterpreter()
        with pytest.raises(exc_type):
            interp(expr)
        assert interp.current_module() is None
        avg_sym = interp(":avg")
        assert isinstance(avg_sym, KGSym) and str(avg_sym) == "avg", f"got {avg_sym!r}"
        interp("foo::42")
        assert "foo" in interp.names() and "foo`mymod" not in interp.names()

    # 2. `.module(:a); secret::123; [1]@5; .module(0)` keeps module synced with `Scope::Module("a")`.
    interp_a = KlongInterpreter()
    with pytest.raises(KlongRangeError):
        interp_a(".module(:a); secret::123; [1]@5; .module(0)")
    assert interp_a.current_module() == "a"
    assert str(interp_a(":avg")) == "avg`a"
    interp_a("pubvar::999")
    assert "pubvar`a" in interp_a.names() and "pubvar" not in interp_a.names()
    assert interp_a("secret") == 123

    # 3. `.module(:a); avar::1; [1]@5; .module(:b)` keeps module synced with `Scope::Module("a")`.
    interp_b = KlongInterpreter()
    with pytest.raises(KlongRangeError):
        interp_b(".module(:a); avar::1; [1]@5; .module(:b)")
    assert interp_b.current_module() == "a"
    assert str(interp_b(":avg")) == "avg`a"
    interp_b("cvar::2")
    assert "cvar`a" in interp_b.names() and "cvar`b" not in interp_b.names()

    # 4. Eval-time `.module(:overflow)` failure at 32,767 scopes keeps module synced in KlongInterpreter.
    interp_ovf = KlongInterpreter()
    batch = ".module(:a); .module(0); " * 100
    for _ in range(163):
        interp_ovf(batch)
    interp_ovf(".module(:a); .module(0); " * 83)
    with pytest.raises(KlongRangeError, match="too many modules"):
        interp_ovf(".module(:overflow)")
    assert interp_ovf.current_module() is None
    assert str(interp_ovf(":avg")) == "avg"

    # 5. kg REPL `.E("[1]@5; .module(:mymod)")` keeps module synced.
    p_e = subprocess.run(
        [str(KG_BIN)],
        input='.E("[1]@5; .module(:mymod)")\n:avg\nfoo::42\n.module(0)\nfoo\n]q\n',
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert p_e.returncode == 0, f"REPL .E failed (rc={p_e.returncode}): {p_e.stderr}"
    e_lines = [line.strip() for line in p_e.stdout.splitlines() if line.strip()]
    assert e_lines == [":avg", "42", "42"], f"REPL .E leaked module state: {e_lines!r}"

    # 6. kg REPL `too many modules` at 32,767 scopes keeps `:avg` unqualified.
    p_ovf = subprocess.run(
        [str(KG_BIN)],
        input=(".module(:a); .module(0)\n" * 16383) + ".module(:overflow)\n:avg\n]q\n",
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert p_ovf.returncode == 0, f"REPL overflow failed (rc={p_ovf.returncode}): {p_ovf.stderr}"
    assert "too many modules" in p_ovf.stderr
    ovf_lines = [line.strip() for line in p_ovf.stdout.splitlines() if line.strip()]
    assert ovf_lines and ovf_lines[-1] == ":avg", f"REPL overflow leaked module state: {ovf_lines[-5:]!r}"

    # 7. Ok-returning `.try`, false `:[0; ...]`, and uncalled `f::{...}` keep module synced in KlongInterpreter.
    for expr in (
        ".try({[1]@5; .module(:mymod)}; [])",
        ":[0; .module(:mymod); 1]",
        "f::{.module(:mymod)}; 1",
    ):
        interp_ok = KlongInterpreter()
        interp_ok(expr)
        assert interp_ok.current_module() is None
        avg_sym = interp_ok(":avg")
        assert isinstance(avg_sym, KGSym) and str(avg_sym) == "avg", f"{expr}: got {avg_sym!r}"
        interp_ok("foo::42")
        assert "foo" in interp_ok.names() and "foo`mymod" not in interp_ok.names()

    # Calling `f()` after `f::{.module(:mymod)}; 1` enters `:mymod` cleanly.
    interp_fn = KlongInterpreter()
    assert interp_fn("f::{.module(:mymod)}; 1") == 1
    assert interp_fn.current_module() is None
    interp_fn("f()")
    assert interp_fn.current_module() == "mymod"
    assert str(interp_fn(":avg")) == "avg`mymod"
    interp_fn(".module(0)")
    assert interp_fn.current_module() is None
    assert str(interp_fn(":avg")) == "avg"

    # `.module(:outer); .try({[1]@5; .module(0)}; [])` keeps `:outer`.
    interp_outer = KlongInterpreter()
    interp_outer(".module(:outer)")
    interp_outer(".try({[1]@5; .module(0)}; [])")
    assert interp_outer.current_module() == "outer"
    assert str(interp_outer(":avg")) == "avg`outer"

    # `.try({.module(:overflow)}; [])` at 32,767 scopes keeps `None` in KlongInterpreter.
    res_try_ovf = interp_ovf(".try({.module(:overflow)}; [])")
    assert res_try_ovf[0] == 0 and "too many modules" in res_try_ovf[1]["message"]
    assert interp_ovf.current_module() is None
    assert str(interp_ovf(":avg")) == "avg"

    # 8. kg REPL Ok-returning `.try`, `:[0; ...]`, `f::{...}`, `f()`, and 32,767-scope `.try` overflow.
    for script, expected in (
        (".try({[1]@5; .module(:mymod)}; [])\n:avg\nfoo::42\n.module(0)\nfoo\n]q\n", [":avg", "42", "42"]),
        (".module(:outer)\n.try({[1]@5; .module(0)}; [])\n:avg\n]q\n", [":avg`outer"]),
        (":[0; .module(:mymod); 1]\n:avg\n]q\n", ["1", ":avg"]),
        ("f::{.module(:mymod)}; 1\n:avg\nf()\n:avg\n]q\n", ["1", ":avg", ":avg`mymod"]),
    ):
        p_ok = subprocess.run(
            [str(KG_BIN)],
            input=script,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p_ok.returncode == 0, f"REPL script failed (rc={p_ok.returncode}): {p_ok.stderr}"
        ok_lines = [line.strip() for line in p_ok.stdout.splitlines() if line.strip() and not line.strip().startswith("[0 :{")]
        assert ok_lines == expected, f"REPL script {script!r} got {ok_lines!r}, expected {expected!r}"

    p_try_ovf = subprocess.run(
        [str(KG_BIN)],
        input=(".module(:a); .module(0)\n" * 16383) + ".try({.module(:overflow)}; [])\n:avg\n]q\n",
        capture_output=True,
        text=True,
        timeout=30.0,
    )
    assert p_try_ovf.returncode == 0, f"REPL try overflow failed (rc={p_try_ovf.returncode}): {p_try_ovf.stderr}"
    try_ovf_lines = [line.strip() for line in p_try_ovf.stdout.splitlines() if line.strip()]
    assert try_ovf_lines and try_ovf_lines[-1] == ":avg", f"REPL try overflow leaked module state: {try_ovf_lines[-5:]!r}"

    # 9. File modules (`cur_mod != 0`) isolate unexecuted/caught `.module(...)` and `.E(...)`
    #    in both `Plain` and `.module(:outer)` across `KlongInterpreter`, `KG_BIN`, and `.venv/bin/kg`.
    realfmod = tmp_path / "realfmod.kg"
    realfmod.write_text(
        'export:::{;"ok";1}\n'
        ':[0; .module(:bogus1); 1]\n'
        '.p([;"after_cond";:avg])\n'
        '.try({[1]@5; .module(:bogus2)}; [])\n'
        '.p([;"after_try";:avg])\n'
        'f::{.module(:bogus3)}; 1\n'
        '.p([;"after_fn";:avg])\n'
        '.p([;"E_avg";.E(":avg")])\n'
        '.E("eleak::99")\n'
        '.module(:good)\n'
        '.p([;"after_good";:avg])\n'
        ':[0; .module(:bogus4); 1]\n'
        '.p([;"after_good_cond";:avg])\n'
        '.p([;"E_avg_in_good";.E(":avg")])\n'
        '.module(0)\n'
        '.p([;"after_stop";:avg])\n',
        encoding="utf-8",
    )

    classic_bad = tmp_path / "classic_bad.kg"
    classic_bad.write_text(".module(:badload)\n[1]@5\n", encoding="utf-8")

    goodfmod = tmp_path / "goodfmod.kg"
    goodfmod.write_text(
        '.module(:good)\n'
        f'.try({{.l("{classic_bad}")}}; [])\n'
        'afterload:::avg\n'
        'eglobal::.E(":avg")\n'
        '.module(0)\n'
        'export:::{;"afterload";afterload;"eglobal";eglobal}\n',
        encoding="utf-8",
    )

    # 9a. KlongInterpreter in `Plain` and `.module(:outer)`.
    k_plain = KlongInterpreter()
    k_plain(f'.l("{realfmod}")')
    assert k_plain.current_module() is None
    assert str(k_plain(":avg")) == "avg"
    assert "eleak" in k_plain.names() and "eleak`bogus3" not in k_plain.names()
    assert k_plain("eleak") == 99

    k_outer = KlongInterpreter()
    k_outer(".module(:outer)")
    k_outer(f'.l("{realfmod}")')
    assert k_outer.current_module() == "outer"
    assert str(k_outer(":avg")) == "avg`outer"
    assert "eleak`outer" in k_outer.names() and "eleak`bogus3" not in k_outer.names()
    assert k_outer("eleak") == 99
    assert k_outer["eleak`outer"] == 99
    k_outer(f'gf::.l("{goodfmod}")')
    assert str(k_outer("gf.afterload")) == "avg`good"
    assert str(k_outer("gf.eglobal")) == "avg`outer"
    assert k_outer.current_module() == "outer"

    # 9b. `KG_BIN` and `.venv/bin/kg` (when present) in `Plain` and `.module(:outer)`.
    kg_bins = [KG_BIN]
    venv_kg = ROOT / ".venv" / "bin" / "kg"
    if venv_kg.is_file() and venv_kg.resolve() != KG_BIN.resolve():
        kg_bins.append(venv_kg)

    for kg_bin in kg_bins:
        p_plain = subprocess.run(
            [str(kg_bin), "-e", f'.l("{realfmod}"); .p([;"plain_avg";:avg]); eleak'],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p_plain.returncode == 0, f"{kg_bin} plain failed: {p_plain.stderr}"
        plain_lines = [line.strip() for line in p_plain.stdout.splitlines() if line.strip()]
        assert plain_lines == [
            "[after_cond avg]",
            "[after_try avg]",
            "[after_fn avg]",
            "[E_avg avg]",
            "[after_good avg`good]",
            "[after_good_cond avg`good]",
            "[E_avg_in_good avg]",
            "[after_stop avg]",
            "[plain_avg avg]",
            "99",
        ], f"{kg_bin} plain got {plain_lines!r}"

        p_outer = subprocess.run(
            [
                str(kg_bin),
                "-e",
                f'.module(:outer); .l("{realfmod}"); .p([;"outer_avg";:avg]); gf::.l("{goodfmod}"); .p([;"afterload";gf.afterload]); .p([;"eglobal";gf.eglobal]); eleak',
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p_outer.returncode == 0, f"{kg_bin} outer failed: {p_outer.stderr}"
        outer_lines = [line.strip() for line in p_outer.stdout.splitlines() if line.strip()]
        assert outer_lines == [
            "[after_cond avg]",
            "[after_try avg]",
            "[after_fn avg]",
            "[E_avg avg`outer]",
            "[after_good avg`good]",
            "[after_good_cond avg`good]",
            "[E_avg_in_good avg`outer]",
            "[after_stop avg]",
            "[outer_avg avg`outer]",
            "[afterload avg`good]",
            "[eglobal avg`outer]",
            "99",
        ], f"{kg_bin} outer got {outer_lines!r}"

    # 10. Indirect `f()`/`g()` inside file modules (`fcall_mod.kg`) and cross-module `expfmod.kg` / `callerfmod.kg`
    #     across `KlongInterpreter`, `KG_BIN`, and `.venv/bin/kg`.
    fcall_mod = tmp_path / "fcall_mod.kg"
    fcall_mod.write_text(
        'export:::{;"ok";1}\n'
        'f::{.module(:a)}; 1\n'
        'f()\n'
        '.p([;"after_f";:avg])\n'
        's1:::avg\n'
        'g::{.module(0)}; 1\n'
        'g()\n'
        '.p([;"after_g";:avg])\n'
        's2:::avg\n'
        '.module(:good)\n'
        '.p([;"after_good";:avg])\n'
        's3:::avg\n'
        'g()\n'
        '.p([;"after_good_g";:avg])\n'
        's4:::avg\n'
        'export:::{;"s1";s1;"s2";s2;"s3";s3;"s4";s4}\n',
        encoding="utf-8",
    )

    expfmod = tmp_path / "expfmod.kg"
    expfmod.write_text(
        'fnMod::{.module(:bogusrt); :avg}\n'
        'fnModErr::{.module(:boguserr); [1]@5}\n'
        'fnModE::{.module(:boguse); .E("1"); :avg}\n'
        'fnGlobal::{.E(".module(:global)")}\n'
        '.module(0)\n'
        'export:::{;"fnMod";fnMod;"fnModErr";fnModErr;"fnModE";fnModE;"fnGlobal";fnGlobal}\n',
        encoding="utf-8",
    )

    callerfmod = tmp_path / "callerfmod.kg"
    callerfmod.write_text(
        f'.l("{expfmod}";:ef)\n'
        '.module(:good2)\n'
        'a1:::avg\n'
        'ef.fnMod()\n'
        ':[0; .module(:unused1); 1]\n'
        'a2:::avg\n'
        '.try({ef.fnModErr()}; [])\n'
        ':[0; .module(:unused2); 1]\n'
        'a3:::avg\n'
        'ef.fnModE()\n'
        ':[0; .module(:unused3); 1]\n'
        'a4:::avg\n'
        '.module(0)\n'
        'export:::{;"a1";a1;"a2";a2;"a3";a3;"a4";a4}\n',
        encoding="utf-8",
    )

    k_xm = KlongInterpreter()
    k_xm(f'.l("{fcall_mod}";:fc)')
    assert k_xm.current_module() is None
    assert str(k_xm("fc.s1")) == "avg`a"
    assert str(k_xm("fc.s2")) == "avg"
    assert str(k_xm("fc.s3")) == "avg`good"
    assert str(k_xm("fc.s4")) == "avg"

    k_xm(f'.l("{expfmod}";:ef)')
    k_xm("ef.fnModE()")
    assert k_xm.current_module() is None
    assert str(k_xm(":avg")) == "avg"
    k_xm("eleak::777")
    assert "eleak" in k_xm.names() and "eleak`boguse" not in k_xm.names()
    assert k_xm("eleak") == 777

    k_xm("ef.fnMod()")
    k_xm(".try({ef.fnModErr()}; [])")
    assert k_xm.current_module() is None
    assert str(k_xm(":avg")) == "avg"

    k_xm(f'.l("{callerfmod}";:cf)')
    assert k_xm.current_module() is None
    for key in ("a1", "a2", "a3", "a4"):
        assert str(k_xm(f"cf.{key}")) == "avg`good2"

    k_xm("ef.fnGlobal()")
    assert k_xm.current_module() == "global"
    assert str(k_xm(":avg")) == "avg`global"
    k_xm(".module(0)")
    assert k_xm.current_module() is None

    for kg_bin in kg_bins:
        p_fc = subprocess.run(
            [str(kg_bin), "-e", f'.l("{fcall_mod}";:m)'],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p_fc.returncode == 0, f"{kg_bin} fcall_mod failed: {p_fc.stderr}"
        fc_lines = [line.strip() for line in p_fc.stdout.splitlines() if line.strip()]
        assert fc_lines == [
            "[after_f avg`a]",
            "[after_g avg]",
            "[after_good avg`good]",
            "[after_good_g avg]",
            ':{["s1" :avg`a] ["s2" :avg] ["s3" :avg`good] ["s4" :avg]}',
        ], f"{kg_bin} fcall_mod got {fc_lines!r}"

        p_xm = subprocess.run(
            [
                str(kg_bin),
                "-e",
                (
                    f'.l("{expfmod}";:ef); ef.fnModE(); .p([;"plain_avg";:avg]); eleak::777; '
                    f'.p([;"eleak";eleak]); .l("{callerfmod}";:cf); '
                    f'.p([;"cf";cf.a1;cf.a2;cf.a3;cf.a4])'
                ),
            ],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert p_xm.returncode == 0, f"{kg_bin} expfmod/callerfmod failed: {p_xm.stderr}"
        xm_lines = [line.strip() for line in p_xm.stdout.splitlines() if line.strip()]
        assert xm_lines == [
            "[plain_avg avg]",
            "[eleak 777]",
            "[cf avg`good2 avg`good2 avg`good2 avg`good2]",
            '"[cf avg`good2 avg`good2 avg`good2 avg`good2]"',
        ], f"{kg_bin} expfmod/callerfmod got {xm_lines!r}"


def test_cli_stdio_warmed_before_fault_injection(tmp_path):
    _require_kg()
    kg_bins = [KG_BIN]
    venv_kg = ROOT / ".venv" / "bin" / "kg"
    if venv_kg.is_file() and venv_kg.resolve() != KG_BIN.resolve():
        kg_bins.append(venv_kg)

    script = tmp_path / "print_one.kg"
    script.write_text(".p(1)\n", encoding="utf-8")

    for kg_bin in kg_bins:
        for flag in ("--fail-after", "--fail-every"):
            for mode_args in (["-e", ".p(1)"], [str(script)]):
                p = subprocess.run(
                    [str(kg_bin), flag, "1", "--heap-limit", "32K", *mode_args],
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                assert p.returncode not in (-6, 134), (
                    f"{kg_bin} {flag} 1 {mode_args} aborted with SIGABRT (rc={p.returncode}): {p.stderr}"
                )
                assert p.returncode in (0, 1), (
                    f"{kg_bin} {flag} 1 {mode_args} failed (rc={p.returncode}): {p.stderr}"
                )
