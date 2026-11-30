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
