"""Command-line contracts for build tools and coding agents running without a terminal."""
import json
import subprocess

import pytest

from .runtime import PROGRAMS, environment


def invoke(command, args, cwd):
    return subprocess.run([*command, *args], cwd=cwd, stdin=subprocess.DEVNULL,
                          env=environment(), capture_output=True, text=True, timeout=10)


@pytest.mark.parametrize("level", ["0", "1", "2"])
def test_malformed_redefinition_stops_before_stale_function_runs(host, tmp_path, level):
    script = tmp_path / "redefine.kg"
    script.write_text("bump(n)::{n+1}\nbump(x)::{x+10}\n.p(bump(1))\n")
    result = invoke(host, ["--strict", level, str(script)], tmp_path)
    assert "redefine.kg:2:" in result.stderr and "parameter" in result.stderr, result.stderr
    assert result.returncode == 1 and result.stdout == "", result.stdout


def test_lint_explains_grouping_a_scalar_in_a_threshold(host, tmp_path):
    script = tmp_path / "threshold.kg"
    script.write_text("full(n)::{n>=2048}\n")
    result = invoke(host, ["lint", "-v", str(script)], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "threshold.kg:1:" in result.stdout and "1 warning" in result.stdout, result.stdout
    assert "~n<2048" in result.stdout.replace(" ", ""), result.stdout


def test_comparison_and_intentional_grouping_stay_lint_clean(host, tmp_path):
    script = tmp_path / "valid.kg"
    script.write_text("full(n)::{~n<2048}\ngroups(items)::{=items}\n.p(full'[2047 2048 2049])\n")
    result = invoke(host, ["lint", str(script)], tmp_path)
    assert result.returncode == 0 and "0 errors, 0 warnings" in result.stdout, result.stdout
    run = invoke(host, [str(script)], tmp_path)
    assert run.returncode == 0 and run.stdout.strip() == "[0 1 1]", run.stderr


def test_help_finds_and_runs_library_example(host, tmp_path):
    example = '.l("nstat");nstat.M([1 9 3])'
    script = invoke(host, [str(PROGRAMS / "help_median.kg")], tmp_path)
    assert script.returncode == 0 and example in script.stdout, script.stderr

    # A help lookup only searches the installed library, even in a project with its own modules.
    (tmp_path / "help.kg").write_text('.err("system";"loaded a local file")')
    for topic in ("median", "nstat.M"):
        result = invoke(host, ["help", topic], tmp_path)
        assert result.returncode == 0 and result.stderr == "", result.stderr
        assert example + "  -->  3" in result.stdout
    result = invoke(host, ["-e", example], tmp_path.parent)
    assert result.returncode == 0 and result.stdout.strip() == "3", result.stderr

    parquet = invoke(host, ["help", "parquet"], tmp_path)
    assert parquet.returncode == 0 and "read-only table" in parquet.stdout
    missing = invoke(host, ["help", 'unknown"topic'], tmp_path)
    assert missing.returncode == 1 and missing.stdout == "" and "no match" in missing.stderr
    for args in (["help"], ["help", "--help"], ["--help"]):
        result = invoke(host, args, tmp_path)
        assert result.returncode == 0 and "median" in result.stdout and result.stderr == ""


def test_discover_capabilities_without_a_repl(kg, tmp_path):
    help_text = invoke(kg, ["--help"], tmp_path)
    assert help_text.returncode == 0 and help_text.stderr == ""
    for command in ("--capabilities", "lint", "ast", "check"):
        assert command in help_text.stdout
    result = invoke(kg, ["--capabilities"], tmp_path)
    assert result.returncode == 0 and result.stderr == ""
    info = json.loads(result.stdout)
    assert info["platform"] == "host"
    assert info["int"] in (32, 64) and info["float"] in (32, 64)
    assert isinstance(info["features"], list)
    assert invoke(kg, ["--version"], tmp_path).stdout.strip() == "kg " + info["version"]
    script = tmp_path / "inspect.kg"
    script.write_text(".p(.json(.ver()))\n")
    assert json.loads(invoke(kg, [str(script)], tmp_path).stdout) == info


def test_file_arguments_arrive_verbatim(kg, tmp_path):
    script = tmp_path / "arguments with spaces.kg"
    script.write_text(".p(.json(.a))\n")
    args = ["two words", "--stats", "-e", "literal", "", "--capabilities"]
    result = invoke(kg, [str(script), *args], tmp_path)
    assert result.returncode == 0 and result.stderr == ""
    assert json.loads(result.stdout) == args


@pytest.mark.parametrize("tool,output", [
    ("lint", "0 errors, 0 warnings in 1 file"),
    ("ast", '(call (sym .l) (str "./support.kg"))'),
], ids=["lint", "ast"])
def test_inspection_leaves_imported_file_unevaluated(host, tool, output, tmp_path):
    project = tmp_path / "project files"
    project.mkdir()
    (project / "support.kg").write_text('.tc(.oc("ran.marker"));.p("loaded");.cc(.tc(0))\n')
    script = project / "generated.kg"
    script.write_text('.l("./support.kg")\n.p("done")\n')
    marker = tmp_path / "ran.marker"

    inspect = invoke(host, [tool, str(script)], tmp_path)
    assert inspect.returncode == 0 and inspect.stderr == ""
    assert output in inspect.stdout.splitlines()
    assert not marker.exists()

    run = invoke(host, [str(script)], tmp_path)
    assert run.returncode == 0 and run.stderr == ""
    assert run.stdout.splitlines() == ["done"]
    assert marker.read_text().splitlines() == ["loaded"]


def test_error_is_located_and_failed_command_has_no_result(kg, tmp_path):
    script = tmp_path / "broken.kg"
    script.write_text("n::1\nnoSuchFunction(n)\n")
    result = invoke(kg, [str(script)], tmp_path)
    assert result.returncode == 1 and result.stdout == ""
    assert "broken.kg:2:" in result.stderr and "name error" in result.stderr
    bad_option = invoke(kg, ["--unknown-option"], tmp_path)
    assert bad_option.returncode == 2 and bad_option.stdout == ""
    assert "usage: kg" in bad_option.stderr


def test_evaluator_depth_diagnostic(kg, tmp_path):
    script = tmp_path / "depth.kg"
    script.write_text("f(n)::{:[n;f(n-1);0]};f(255)\n")
    result = invoke(kg, ["--max-depth", "32", str(script)], tmp_path)
    assert result.returncode == 1
    assert "evaluation depth limit" in result.stderr
