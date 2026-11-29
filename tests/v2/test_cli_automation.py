"""Command-line contracts for build tools and coding agents running without a terminal."""
import hashlib
import json
from pathlib import Path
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


def test_kg_system_config_runs_before_file_and_configures_sql(kg, tmp_path):
    settings = tmp_path / "config"
    settings.mkdir()
    (settings / "cache.kg").write_text("capacity::16*1048576\n")
    cfg = settings / "host.kg"
    cfg.write_text('.l("./cache.kg")\nl2:::{;"level";2;"kind";"unified";"scope";"cluster";'
                   '"capacity_bytes";capacity;"shared_by_cores";4}\n:{;"format";"kg.system.v1";'
                   '"facts";:{;"cpu";:{;"caches";[;l2]}};"runtime";:{;"threads";1}}\n')
    opts = ["--system-config", str(cfg)]
    app = invoke(kg, [*opts, str(PROGRAMS / "system_config.kg"), "exposure"], tmp_path)
    assert app.returncode == 0, app.stderr
    assert json.loads(app.stdout) == [16777216, "exposure"]
    sql = invoke(kg, [*opts, "-e", """d::.db(":memory:");d("SELECT current_setting('threads')")"""], tmp_path)
    assert sql.returncode == 0 and sql.stdout.strip() == "1", sql.stderr
    dot = invoke(kg, [*opts, "--stats", "-e", "a::524288#0.5;+/a*a"], tmp_path)
    assert dot.returncode == 0 and dot.stdout.strip() == "131072.0", dot.stderr
    assert "dot pool: 0 workers" in dot.stderr


@pytest.mark.parametrize("source", ["42", ':{;"format";"kg.system.v2"}',
                                    ':{;"format";"kg.system.v1";"runtime";:{;"threads";0}}',
                                    ':{;"format";"kg.system.v1";"runtime";:{;"threadz";2}}'])
def test_bad_system_config_stops_before_application(kg, tmp_path, source):
    path = tmp_path / "bad.kg"
    path.write_text(source)
    result = invoke(kg, ["--system-config", str(path), "-e", '.p("started")'], tmp_path)
    assert result.returncode != 0 and "bad.kg" in result.stderr
    assert "started" not in result.stdout


def test_inline_dot_calibration_respects_system_budget_and_binary(kg, tmp_path, monkeypatch):
    checksum = hashlib.sha256(Path(kg[0]).read_bytes()).hexdigest()
    program = (
        ':{;"format";"kg.system.v1";"model_snapshot";"sha256:' + 'a' * 64 + '";'
        '"runtime";:{;"threads";1;"dot";:{;"sizes";[[262144 4]];"kg_sha256";"' + checksum + '"}}}'
    )
    cfg = tmp_path / "measured.kg"
    cfg.write_text(program)
    monkeypatch.setenv("KLONG_DOT_PROFILE", str(tmp_path / "missing.json"))
    result = invoke(kg, ["--system-config", str(cfg), "--stats", "-e", "a::262144#0.5;+/a*a"], tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == "65536.0", result.stderr
    assert "dot workers on last call: 1" in result.stderr
    cfg.write_text(program.replace(checksum, "0" * 64))
    result = invoke(kg, ["--system-config", str(cfg), "-e", '.p("started")'], tmp_path)
    assert result.returncode != 0 and "different kg executable" in result.stderr
    assert result.stdout == ""


def test_cache_topology_guides_dot_without_calibrated_sizes(kg, tmp_path):
    config = tmp_path / "domain.kg"
    config.write_text('ic:::{;"level";1;"scope";"core";"kind";"instruction";'
                      '"capacity_bytes";16777216;"shared_by_cores";1}\n'
                      'dc:::{;"level";2;"scope";"cluster";"kind";"unified";'
                      '"capacity_bytes";2097152;"shared_by_cores";2}\n'
                      ':{;"format";"kg.system.v1";"facts";:{;"cpu";:{;"caches";[;ic;dc]}}}')
    proc = invoke(kg, ["--system-config", str(config), "--stats", str(PROGRAMS / "dot_model.kg")], tmp_path)
    assert proc.returncode == 0 and "PASS model-scheduled dot" in proc.stdout, proc.stderr
    assert "dot policy: CPU cache topology" in proc.stderr
