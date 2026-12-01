"""Opaque-box E2E tests for R1: correctness inventory, CI syntax/docs gates, and Web/IPC/WS cleanup."""
import ast
import asyncio
import builtins
import contextlib
import io
import json
import logging
import math
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import tokenize
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import pytest
import websockets

from klongpy.core import KLONG_UNDEFINED
from klongpy.errors import KlongError, KlongSystemError
from klongpy.help_index import help_text
from klongpy.repl import cleanup_repl, create_repl
from klongpy.sys_fn_ipc import create_system_var_ipc
from klongpy.ws.sys_fn_ws import create_system_var_websockets


R1_NEW_SYSTEM_FUNCTIONS = (".aj", ".exactdot", ".exactround", ".exactsum", ".nowns")
NON_FUNCTION_DOT_VARS = {".srv.auth", ".srv.c", ".srv.e", ".srv.o", ".sys.cin", ".sys.cout", ".sys.cerr"}


class _RecordingLogHandler(logging.Handler):
    """Capture formatted log messages and fail immediately on formatting errors."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []
        self.errors: list[Exception] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            self.errors.append(exc)

    def handleError(self, record: logging.LogRecord) -> None:
        self.errors.append(RuntimeError(f"logging handleError for {record!r}"))


@contextlib.contextmanager
def _capture_root_logs():
    root = logging.getLogger()
    old_level = root.level
    handler = _RecordingLogHandler()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        yield handler
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


def _section(text: str, title: str) -> str:
    return text.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def _wait_tcp_listening(port: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    last_exc = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except PermissionError:
            raise
        except OSError as exc:
            last_exc = exc
            time.sleep(0.02)
    raise AssertionError(f"server on 127.0.0.1:{port} did not become ready within {timeout}s ({last_exc})")


def _http_request(method: str, port: int, path: str, *, data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers=headers or {},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.headers.get("Content-Type"), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.headers.get("Content-Type"), err.read().decode("utf-8")


def _wait_until(predicate, *, timeout: float = 5.0, desc: str = "condition") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {desc} after {timeout}s")


def _bounded_call(fn, timeout: float = 10.0):
    q_out: queue.Queue = queue.Queue(maxsize=1)

    def _run():
        try:
            q_out.put((True, fn()))
        except BaseException as exc:  # noqa: BLE001 - propagated to caller thread
            q_out.put((False, exc))

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        ok, payload = q_out.get(timeout=timeout)
    except queue.Empty:
        raise AssertionError(f"operation exceeded {timeout}s timeout") from None
    if not ok:
        raise payload
    return payload


@contextlib.contextmanager
def _repl_pair(free_tcp_port):
    server, server_loops = create_repl()
    client, client_loops = create_repl()
    port = free_tcp_port()
    try:
        assert _bounded_call(lambda: server(f'.srv("127.0.0.1:{port}")')) == 1
        _bounded_call(lambda: client(f'c::.cli("127.0.0.1:{port}")'))
        yield server, client, port
    finally:
        for k in (client, server):
            with contextlib.suppress(Exception):
                k[".system"]["closeEvent"].trigger()
        for loops in (client_loops, server_loops):
            with contextlib.suppress(Exception):
                _bounded_call(lambda l=loops: cleanup_repl(l), timeout=15.0)


def _iter_python_files(root: Path, globs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    for pattern in globs:
        files.extend(sorted(root.glob(pattern)))
    return sorted({p.resolve(): p for p in files}.values())


def _is_embedded_import(tree: ast.AST) -> list[tuple[int, str]]:
    violations: list[tuple[int, str]] = []
    container_types = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.Try,
        ast.With,
        ast.AsyncWith,
    )
    for node in ast.walk(tree):
        if isinstance(node, container_types):
            for child in ast.walk(node):
                if isinstance(child, ast.Import):
                    names = [alias.name for alias in child.names]
                    if names != ["traceback"]:
                        violations.append((child.lineno, f"import {', '.join(names)}"))
                elif isinstance(child, ast.ImportFrom):
                    if child.module != "traceback":
                        violations.append((child.lineno, f"from {child.module} import ..."))
    return sorted(set(violations))


_BUILTIN_NAMES = frozenset(dir(builtins)) | {
    "__name__",
    "__file__",
    "__doc__",
    "__package__",
    "__loader__",
    "__spec__",
    "__cached__",
    "__builtins__",
    "__all__",
}


def _parse_noqa_lines(source: str) -> dict[int, set[str] | None]:
    noqa: dict[int, set[str] | None] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.COMMENT:
            match = re.search(r"#\s*noqa(?::\s*([A-Z0-9,\s]+))?", tok.string, re.I)
            if match:
                codes = (
                    {c.strip().upper() for c in match.group(1).split(",") if c.strip()}
                    if match.group(1)
                    else None
                )
                noqa[tok.start[0]] = codes
    return noqa


def _is_noqa(noqa: dict[int, set[str] | None], lineno: int, code: str) -> bool:
    if lineno not in noqa:
        return False
    codes = noqa[lineno]
    return codes is None or code.upper() in codes


class _ScopeLintAnalyzer(ast.NodeVisitor):
    """Scope-aware AST analyzer checking F401 (unused imports) and F821 (undefined names)."""

    def __init__(self, *, is_init: bool, noqa: dict[int, set[str] | None]):
        self.is_init = is_init
        self.noqa = noqa
        self.has_star_import = False
        self.all_names: set[str] = set()
        self.all_dynamic = False
        self.root = self._new_scope("module", None)
        self.scopes = [self.root]

    @staticmethod
    def _new_scope(kind: str, parent):
        return {
            "kind": kind,
            "parent": parent,
            "defs": set(),
            "globals": set(),
            "nonlocals": set(),
            "uses": set(),
            "imports": [],
            "children": [],
        }

    def _push_scope(self, kind: str):
        sc = self._new_scope(kind, self.scopes[-1])
        self.scopes[-1]["children"].append(sc)
        self.scopes.append(sc)
        return sc

    def _pop_scope(self):
        self.scopes.pop()

    def _cur(self):
        return self.scopes[-1]

    def _bind(self, name: str):
        if not name or name == "_":
            return
        sc = self._cur()
        if name in sc["globals"]:
            self.root["defs"].add(name)
        else:
            sc["defs"].add(name)

    def _use(self, name: str, lineno: int):
        self._cur()["uses"].add((name, lineno))

    def _bind_target(self, target):
        if isinstance(target, ast.Name):
            self._bind(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind_target(elt)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value)
        elif isinstance(target, ast.Attribute):
            self.visit(target.value)
        elif isinstance(target, ast.Subscript):
            self.visit(target.value)
            self.visit(target.slice)

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, (ast.Load, ast.Del)):
            self._use(node.id, node.lineno)
        elif isinstance(node.ctx, ast.Store):
            self._bind(node.id)

    def visit_Global(self, node: ast.Global):
        self._cur()["globals"].update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal):
        self._cur()["nonlocals"].update(node.names)

    def visit_Import(self, node: ast.Import):
        end_line = getattr(node, "end_lineno", None) or node.lineno
        for alias in node.names:
            bound = alias.asname if alias.asname else alias.name.split(".")[0]
            reexport = bool(alias.asname and alias.asname == alias.name.split(".")[-1])
            self._cur()["imports"].append((bound, node.lineno, end_line, alias.name, reexport))
            self._bind(bound)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module == "__future__":
            return
        end_line = getattr(node, "end_lineno", None) or node.lineno
        for alias in node.names:
            if alias.name == "*":
                self.has_star_import = True
                continue
            bound = alias.asname if alias.asname else alias.name
            reexport = bool(alias.asname and alias.asname == alias.name)
            mod_name = node.module or ""
            self._cur()["imports"].append((bound, node.lineno, end_line, f"{mod_name}.{alias.name}", reexport))
            self._bind(bound)

    def visit_Assign(self, node: ast.Assign):
        self.visit(node.value)
        for target in node.targets:
            self._bind_target(target)
            if len(self.scopes) == 1 and isinstance(target, ast.Name) and target.id == "__all__":
                if isinstance(node.value, (ast.List, ast.Tuple, ast.Set)):
                    for elt in node.value.elts:
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                            self.all_names.add(elt.value)
                        else:
                            self.all_dynamic = True
                else:
                    self.all_dynamic = True

    def visit_AnnAssign(self, node: ast.AnnAssign):
        if node.value is not None:
            self.visit(node.value)
        self.visit(node.annotation)
        if node.value is not None:
            self._bind_target(node.target)
        elif isinstance(node.target, ast.Name):
            self._bind(node.target.id)
        else:
            self._bind_target(node.target)

    def visit_AugAssign(self, node: ast.AugAssign):
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self._use(node.target.id, node.target.lineno)
            self._bind(node.target.id)
            if len(self.scopes) == 1 and node.target.id == "__all__":
                self.all_dynamic = True
        else:
            self.visit(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr):
        self.visit(node.value)
        for sc in reversed(self.scopes):
            if sc["kind"] != "comp":
                if node.target.id in sc["globals"]:
                    self.root["defs"].add(node.target.id)
                else:
                    sc["defs"].add(node.target.id)
                break

    def visit_For(self, node: ast.For):
        self.visit(node.iter)
        self._bind_target(node.target)
        for stmt in node.body:
            self.visit(stmt)
        for stmt in node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def visit_With(self, node: ast.With):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._bind_target(item.optional_vars)
        for stmt in node.body:
            self.visit(stmt)

    visit_AsyncWith = visit_With

    def visit_ExceptHandler(self, node: ast.ExceptHandler):
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._bind(node.name)
        for stmt in node.body:
            self.visit(stmt)

    def _visit_type_params(self, node):
        type_params = getattr(node, "type_params", None)
        if type_params:
            for tp in type_params:
                self._bind(tp.name)
                if getattr(tp, "bound", None) is not None:
                    self.visit(tp.bound)

    def _visit_args_meta(self, args: ast.arguments):
        for default in args.defaults:
            self.visit(default)
        for default in args.kw_defaults:
            if default is not None:
                self.visit(default)
        all_args = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
        if args.vararg:
            all_args.append(args.vararg)
        if args.kwarg:
            all_args.append(args.kwarg)
        for arg in all_args:
            if arg.annotation is not None:
                self.visit(arg.annotation)

    def _bind_args(self, args: ast.arguments):
        all_args = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
        if args.vararg:
            all_args.append(args.vararg)
        if args.kwarg:
            all_args.append(args.kwarg)
        for arg in all_args:
            self._bind(arg.arg)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        for dec in node.decorator_list:
            self.visit(dec)
        self._bind(node.name)
        has_tp = bool(getattr(node, "type_params", None))
        if has_tp:
            self._push_scope("func")
            self._visit_type_params(node)
        self._visit_args_meta(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self._push_scope("func")
        self._bind_args(node.args)
        for stmt in node.body:
            self.visit(stmt)
        self._pop_scope()
        if has_tp:
            self._pop_scope()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda):
        for default in node.args.defaults:
            self.visit(default)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        self._push_scope("func")
        self._bind_args(node.args)
        self.visit(node.body)
        self._pop_scope()

    def visit_ClassDef(self, node: ast.ClassDef):
        for dec in node.decorator_list:
            self.visit(dec)
        self._bind(node.name)
        has_tp = bool(getattr(node, "type_params", None))
        if has_tp:
            self._push_scope("func")
            self._visit_type_params(node)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        self._push_scope("class")
        for stmt in node.body:
            self.visit(stmt)
        self._pop_scope()
        if has_tp:
            self._pop_scope()

    def _visit_comp(self, node, elt_nodes):
        self.visit(node.generators[0].iter)
        self._push_scope("comp")
        for idx, gen in enumerate(node.generators):
            if idx > 0:
                self.visit(gen.iter)
            self._bind_target(gen.target)
            for cond in gen.ifs:
                self.visit(cond)
        for elt in elt_nodes:
            self.visit(elt)
        self._pop_scope()

    def visit_ListComp(self, node: ast.ListComp):
        self._visit_comp(node, [node.elt])

    def visit_SetComp(self, node: ast.SetComp):
        self._visit_comp(node, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp):
        self._visit_comp(node, [node.elt])

    def visit_DictComp(self, node: ast.DictComp):
        self._visit_comp(node, [node.key, node.value])

    def visit_MatchAs(self, node):
        if node.pattern is not None:
            self.visit(node.pattern)
        if node.name:
            self._bind(node.name)

    def visit_MatchStar(self, node):
        if node.name:
            self._bind(node.name)

    def visit_MatchMapping(self, node):
        for key in node.keys:
            self.visit(key)
        for pat in node.patterns:
            self.visit(pat)
        if node.rest:
            self._bind(node.rest)

    def analyze(self) -> tuple[list[tuple[int, str]], list[tuple[int, str, str]]]:
        f401: list[tuple[int, str, str]] = []
        f821: list[tuple[int, str]] = []

        def _resolve(sc):
            for child in sc["children"]:
                _resolve(child)
            if sc is self.root:
                return
            used_names = {n for n, _ in sc["uses"]}
            for imp_name, start_ln, end_ln, full_name, reexport in sc["imports"]:
                if imp_name in used_names or reexport:
                    continue
                if any(_is_noqa(self.noqa, ln, "F401") for ln in range(start_ln, end_ln + 1)):
                    continue
                f401.append((start_ln, imp_name, full_name))
            for name, lineno in list(sc["uses"]):
                if name in sc["globals"]:
                    self.root["uses"].add((name, lineno))
                    continue
                if name in sc["defs"] and name not in sc["nonlocals"]:
                    continue
                anc = sc["parent"]
                while anc is not None:
                    if anc["kind"] != "class" and (name in anc["defs"] or name in anc["globals"]):
                        anc["uses"].add((name, lineno))
                        break
                    anc = anc["parent"]
                else:
                    self.root["uses"].add((name, lineno))

        _resolve(self.root)
        root_used = {n for n, _ in self.root["uses"]}
        if not self.has_star_import:
            for name, lineno in sorted(self.root["uses"], key=lambda item: (item[1], item[0])):
                if (
                    name not in self.root["defs"]
                    and name not in _BUILTIN_NAMES
                    and not _is_noqa(self.noqa, lineno, "F821")
                ):
                    f821.append((lineno, name))
        for imp_name, start_ln, end_ln, full_name, reexport in self.root["imports"]:
            if imp_name in root_used or imp_name in self.all_names or self.all_dynamic or reexport or self.is_init:
                continue
            if any(_is_noqa(self.noqa, ln, "F401") for ln in range(start_ln, end_ln + 1)):
                continue
            f401.append((start_ln, imp_name, full_name))
        return f821, f401


def _collect_klongpy_lint_violations(path: Path, source: str, *, allow_torch: bool) -> list[str]:
    violations: list[str] = []
    compile(source, str(path), "exec")
    tree = ast.parse(source, str(path))
    noqa = _parse_noqa_lines(source)

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.INDENT and "\t" in tok.string and not _is_noqa(noqa, tok.start[0], "W191"):
            violations.append(f"{path}:{tok.start[0]} W191 indentation contains tabs")
        elif (
            tok.type == tokenize.OP
            and tok.string == ";"
            and not (_is_noqa(noqa, tok.start[0], "E702") or _is_noqa(noqa, tok.start[0], "E703"))
        ):
            violations.append(f"{path}:{tok.start[0]} E702/E703 statement semicolon")

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None and not _is_noqa(noqa, node.lineno, "E722"):
            violations.append(f"{path}:{node.lineno} E722 bare except")
        elif isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            for idx, op in enumerate(node.ops):
                if not isinstance(op, (ast.Eq, ast.NotEq)):
                    continue
                for side in (operands[idx], operands[idx + 1]):
                    if isinstance(side, ast.Constant):
                        if side.value is None and not _is_noqa(noqa, node.lineno, "E711"):
                            violations.append(f"{path}:{node.lineno} E711 comparison to None")
                        elif isinstance(side.value, bool) and not _is_noqa(noqa, node.lineno, "E712"):
                            violations.append(f"{path}:{node.lineno} E712 comparison to bool")
                    elif (
                        isinstance(side, ast.Call)
                        and isinstance(side.func, ast.Name)
                        and side.func.id == "type"
                        and len(side.args) == 1
                        and not side.keywords
                        and not _is_noqa(noqa, node.lineno, "E721")
                    ):
                        violations.append(f"{path}:{node.lineno} E721 type comparison")
        if not allow_torch:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" or alias.name.startswith("torch."):
                        violations.append(f"{path}:{node.lineno} AGENTS disallowed torch import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "torch" or node.module.startswith("torch."):
                    violations.append(f"{path}:{node.lineno} AGENTS disallowed torch import {node.module}")

    analyzer = _ScopeLintAnalyzer(is_init=(path.name == "__init__.py"), noqa=noqa)
    analyzer.visit(tree)
    f821, f401 = analyzer.analyze()
    for lineno, name in f821:
        violations.append(f"{path}:{lineno} F821 undefined name {name!r}")
    for lineno, imp_name, full_name in f401:
        violations.append(f"{path}:{lineno} F401 unused import {full_name!r} (bound as {imp_name!r})")
    return violations


# =============================================================================
# F1: Correctness inventory & system doc sync
# =============================================================================


@pytest.mark.tier1
def test_f1_t1_correctness_inventory_pytest_passes(repo_root: Path, python_bin: str):
    proc = subprocess.run(
        [python_bin, "-m", "pytest", str(repo_root / "tests" / "test_correctness_inventory.py"), "-v"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"test_correctness_inventory.py failed (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert re.search(r"\b[1-9]\d* passed\b", proc.stdout), f"Unexpected pytest output:\n{proc.stdout}"
    assert "failed" not in proc.stdout.lower()
    assert "skipped" not in proc.stdout.lower()


@pytest.mark.tier1
def test_f1_t1_r1_system_functions_registered_in_correctness_coverage(repo_root: Path):
    reference = (repo_root / "docs" / "system-functions.md").read_text(encoding="utf-8")
    inventory = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")

    documented = set(re.findall(r"^### `(\.[^`]+)`", reference, re.M))
    mapped = set(re.findall(r"`(\.[\w.]+)`", _section(inventory, "System interfaces and effects")))

    missing_from_inventory = sorted(documented - mapped)
    assert not missing_from_inventory, (
        f"System functions in docs/system-functions.md missing from docs/correctness-coverage.md: {missing_from_inventory}"
    )
    for fn_name in R1_NEW_SYSTEM_FUNCTIONS:
        assert fn_name in documented, f"{fn_name} missing from docs/system-functions.md"
        assert fn_name in mapped, f"{fn_name} missing from docs/correctness-coverage.md"


@pytest.mark.tier1
def test_f1_t1_gen_system_functions_pytest_passes(repo_root: Path, python_bin: str):
    proc = subprocess.run(
        [python_bin, "-m", "pytest", str(repo_root / "tests" / "test_gen_system_functions.py"), "-v"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"test_gen_system_functions.py failed (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "skipped" not in proc.stdout.lower()


@pytest.mark.tier1
def test_f1_t1_interpreter_dot_functions_match_help_and_docs(repo_root: Path, klong_interp):
    k = klong_interp()
    registered = {name for name in k.names() if name.startswith(".")} - NON_FUNCTION_DOT_VARS

    reference = (repo_root / "docs" / "system-functions.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"^### `(\.[^`]+)`", reference, re.M))
    help_json = json.loads((repo_root / "klongpy" / "data" / "system_function_help.json").read_text(encoding="utf-8"))

    for fn_name in R1_NEW_SYSTEM_FUNCTIONS:
        assert fn_name in registered, f"{fn_name} not registered in KlongInterpreter().names()"
        assert fn_name in documented, f"{fn_name} not documented in docs/system-functions.md"
        assert fn_name in help_json, f"{fn_name} not present in system_function_help.json"

    undocumented = sorted(registered - documented)
    assert not undocumented, f"Registered system functions missing from docs/system-functions.md: {undocumented}"


@pytest.mark.tier1
def test_f1_t1_gen_system_functions_script_matches_docs(repo_root: Path, python_bin: str):
    proc = subprocess.run(
        [python_bin, str(repo_root / "scripts" / "gen_system_functions.py")],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"scripts/gen_system_functions.py exited {proc.returncode}:\n"
        f"stderr:\n{proc.stderr}"
    )
    generated_headings = set(re.findall(r"^### `(\.[^`]+)`", proc.stdout, re.M))
    docs_text = (repo_root / "docs" / "system-functions.md").read_text(encoding="utf-8")
    docs_headings = set(re.findall(r"^### `(\.[^`]+)`", docs_text, re.M))

    assert generated_headings, "gen_system_functions.py emitted no system function headings"
    assert generated_headings == docs_headings, (
        f"docs/system-functions.md out of sync with scripts/gen_system_functions.py: "
        f"extra_in_docs={sorted(docs_headings - generated_headings)} "
        f"missing_in_docs={sorted(generated_headings - docs_headings)}"
    )
    for fn_name in R1_NEW_SYSTEM_FUNCTIONS:
        assert fn_name in generated_headings


@pytest.mark.tier2
def test_f1_t2_correctness_coverage_no_duplicate_rows_and_valid_proof_table(repo_root: Path):
    inventory = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")
    for section_name in ("Primitive inventory", "Adverbs"):
        rows = re.findall(r"^\| `([^`]+)` \| (.*) \|$", _section(inventory, section_name), re.M)
        seen = set()
        for glyph, _ in rows:
            glyph = glyph.replace(r"\|", "|")
            assert glyph not in seen, f"Duplicate inventory row {glyph!r} in {section_name}"
            seen.add(glyph)

    lean_files = {p.name for p in (repo_root / "docs" / "assets" / "verification").glob("*.lean")}
    listed = re.findall(
        r"^\| \[[^\]]+\]\(assets/verification/([^/)]+\.lean)\)",
        _section(inventory, "Proof coverage"),
        re.M,
    )
    assert len(listed) == len(set(listed)), "Duplicate Lean modules listed in Proof coverage"
    assert set(listed) == lean_files


@pytest.mark.tier2
def test_f1_t2_system_function_help_json_schema_and_r1_entries(repo_root: Path):
    help_path = repo_root / "klongpy" / "data" / "system_function_help.json"
    data = json.loads(help_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and len(data) > 0
    for key, val in data.items():
        assert isinstance(key, str) and key.startswith("."), f"Invalid help key {key!r}"
        assert isinstance(val, str) and val.strip(), f"Empty help docstring for {key!r}"

    for fn_name in R1_NEW_SYSTEM_FUNCTIONS:
        assert fn_name in data
        lines = [ln.strip() for ln in data[fn_name].splitlines() if ln.strip()]
        assert lines and re.search(r"\[[^\]]+\]$", lines[0]), f"Malformed help header for {fn_name}: {lines[:1]}"
        assert len(lines) >= 2, f"Missing description body in system_function_help.json for {fn_name}"
        resolved = help_text(fn_name)
        assert not resolved.startswith("no help for"), f"help_text({fn_name!r}) failed: {resolved}"
        assert fn_name in resolved


@pytest.mark.tier2
def test_f1_t2_cli_help_and_unknown_topic_handling(run_kgpy):
    help_root = run_kgpy(["help"], check=True)
    assert "usage:" in help_root.stdout.lower()

    help_median = run_kgpy(["help", "median"], check=True)
    assert "median" in help_median.stdout.lower()

    help_missing = run_kgpy(["help", "__nonexistent_topic_xyz__"])
    assert help_missing.returncode == 1
    assert "no match" in help_missing.stderr.lower()
    assert "Traceback" not in help_missing.stderr


@pytest.mark.tier2
def test_f1_t2_non_function_hooks_excluded_from_headings_but_covered(repo_root: Path, klong_interp):
    k = klong_interp()
    names = set(k.names())
    reference = (repo_root / "docs" / "system-functions.md").read_text(encoding="utf-8")
    inventory = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")
    mapped = set(re.findall(r"`(\.[\w.]+)`", _section(inventory, "System interfaces and effects")))

    for hook in (".srv.o", ".srv.c", ".srv.e", ".srv.auth"):
        assert hook in names, f"{hook} should be registered as an interpreter global"
        assert f"### `{hook}`" not in reference, f"Non-function hook {hook} should not have a ### heading"
        assert hook in mapped, f"Hook {hook} should still be covered in correctness-coverage.md"


@pytest.mark.tier2
def test_f1_t2_cited_oracles_resolve_to_conformance_cases(repo_root: Path):
    cases = set()
    for path in (repo_root / "conformance" / "cases").glob("*.cases"):
        cases.update(re.findall(r"^@ (\S+)", path.read_text(encoding="utf-8"), re.M))
    assert cases, "No conformance cases found"
    inventory = (repo_root / "docs" / "correctness-coverage.md").read_text(encoding="utf-8")
    cited = set(re.findall(r"`([a-z][\w-]*\.[\w-]+)`", _section(inventory, "Primitive inventory")))
    missing = sorted(cited - cases)
    assert not missing, f"Oracles cited in Primitive inventory missing from conformance cases: {missing}"


# =============================================================================
# F2: Clean Python syntax & CI gates
# =============================================================================


@pytest.mark.tier1
def test_f2_t1_py_compile_zero_syntax_warnings_across_repo(repo_root: Path, python_bin: str, tmp_path: Path):
    targets = _iter_python_files(repo_root, ("tests/*.py", "tests/e2e/*.py", "klongpy/**/*.py"))
    assert targets
    script = (
        "import pathlib, py_compile, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "for i, raw in enumerate(sys.argv[2:]):\n"
        "    p = pathlib.Path(raw)\n"
        "    py_compile.compile(str(p), cfile=str(out / f'{i}.pyc'), doraise=True)\n"
    )
    proc = subprocess.run(
        [python_bin, "-W", "error::SyntaxWarning", "-B", "-c", script, str(tmp_path), *[str(p) for p in targets]],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"py_compile with -W error::SyntaxWarning failed (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "SyntaxWarning" not in proc.stderr


@pytest.mark.tier1
def test_f2_t1_suite_tests_pass_under_error_syntax_warning(repo_root: Path, python_bin: str):
    proc = subprocess.run(
        [
            python_bin,
            "-W",
            "error::SyntaxWarning",
            "-m",
            "pytest",
            "tests/test_suite.py",
            "tests/test_extra_suite.py",
            "tests/test_suite_file.py",
            "-q",
        ],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=90,
    )
    assert proc.returncode == 0, (
        f"Suite tests failed under -W error::SyntaxWarning (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@pytest.mark.tier1
def test_f2_t1_klongpy_static_lint_and_ci_rules(repo_root: Path):
    py_files = _iter_python_files(repo_root, ("klongpy/**/*.py",))
    assert py_files

    torch_backend = str((repo_root / "klongpy" / "backends" / "torch_backend.py").as_posix())
    violations: list[str] = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            allow_torch = path.as_posix() == torch_backend
            violations.extend(_collect_klongpy_lint_violations(path, source, allow_torch=allow_torch))

    assert not violations, "Static lint / AGENTS violations found:\n" + "\n".join(violations)

    flake8_bin = shutil.which("flake8")
    if flake8_bin:
        proc = subprocess.run(
            [
                flake8_bin,
                "klongpy/",
                "--indent-size=2",
                "--select=F,E112,E113,E304,E502,E702,E703,E71,E72,W191,W6,W605",
                "--ignore=E731,W605,F405,F403",
                "--statistics",
                "-j4",
            ],
            cwd=str(repo_root),
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"flake8 failed:\n{proc.stdout}\n{proc.stderr}"


@pytest.mark.tier1
def test_f2_t1_mkdocs_build_strict_succeeds(mkdocs_build_strict, tmp_path: Path):
    site_dir = tmp_path / "site"
    proc = mkdocs_build_strict(site_dir)
    assert proc.returncode == 0, (
        f"mkdocs build --strict failed (exit {proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    for rel in ("index.html", "system-functions/index.html", "correctness-coverage/index.html"):
        built = site_dir / rel
        assert built.is_file() and built.stat().st_size > 0, f"Missing built doc page: {built}"


@pytest.mark.tier1
def test_f2_t1_agents_md_stale_r1_notes_cleaned(repo_root: Path):
    agents_text = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    lower = agents_text.lower()

    assert "never use embedded imports" in lower
    assert "don't reference torch outside" in lower
    assert ".system" in agents_text

    stale_markers = (
        "logging format bug",
        "np.inf sentinel",
        "not all arguments converted",
        "syntaxwarning",
        "sys_fn_web.py` logging",
    )
    for marker in stale_markers:
        assert marker not in lower, f"AGENTS.md still contains stale R1 note matching {marker!r}"


@pytest.mark.tier2
def test_f2_t2_escaped_klong_strings_in_test_suites_under_py312(repo_root: Path, python_bin: str):
    suite_files = [
        repo_root / "tests" / "test_suite.py",
        repo_root / "tests" / "test_extra_suite.py",
        repo_root / "tests" / "test_suite_file.py",
    ]
    for path in suite_files:
        assert path.is_file()
    compile_script = (
        "import pathlib, sys\n"
        "for raw in sys.argv[1:]:\n"
        "    p = pathlib.Path(raw)\n"
        "    compile(p.read_text(encoding='utf-8'), str(p), 'exec')\n"
    )
    proc_compile = subprocess.run(
        [python_bin, "-W", "error::SyntaxWarning", "-c", compile_script, *[str(p) for p in suite_files]],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert proc_compile.returncode == 0, f"Suite compile emitted SyntaxWarning:\n{proc_compile.stderr}"

    proc_reg = subprocess.run(
        [python_bin, "-W", "error::SyntaxWarning", "-m", "pytest", "tests/test_suite.py", "-k", "test_regression_tests", "-q"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert proc_reg.returncode == 0, f"Regression suite failed:\n{proc_reg.stdout}\n{proc_reg.stderr}"


@pytest.mark.tier2
def test_f2_t2_mkdocs_build_strict_fails_on_broken_doc_link(repo_root: Path, mkdocs_build_strict, tmp_path: Path):
    work_dir = tmp_path / "broken_docs_repo"
    work_dir.mkdir()
    shutil.copy2(repo_root / "mkdocs.yml", work_dir / "mkdocs.yml")
    shutil.copytree(repo_root / "docs", work_dir / "docs")

    target_md = work_dir / "docs" / "index.md"
    target_md.write_text(
        target_md.read_text(encoding="utf-8") + "\n\nBroken link: [missing](definitely-missing-page-xyz.md)\n",
        encoding="utf-8",
    )
    proc = mkdocs_build_strict(tmp_path / "broken_site", cwd=work_dir)
    assert proc.returncode != 0, "mkdocs build --strict unexpectedly succeeded with a broken internal link"


@pytest.mark.tier2
def test_f2_t2_default_pytest_discovery_isolates_e2e_tests(repo_root: Path, python_bin: str):
    proc_default = subprocess.run(
        [python_bin, "-m", "pytest", "tests/", "--collect-only", "-q"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc_default.returncode == 0, f"pytest tests/ --collect-only failed:\n{proc_default.stderr}"
    assert "e2e_" not in proc_default.stdout, "Default pytest tests/ collected E2E modules"

    proc_e2e = subprocess.run(
        [python_bin, "-m", "pytest", "-c", "tests/e2e/pytest.ini", "--collect-only", "-q"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc_e2e.returncode == 0, f"pytest -c tests/e2e/pytest.ini --collect-only failed:\n{proc_e2e.stderr}"
    assert "e2e_r1_ci_cleanup.py" in proc_e2e.stdout


@pytest.mark.tier2
def test_f2_t2_py_compile_rejects_invalid_escape_under_syntax_warning_error(python_bin: str, tmp_path: Path):
    bad_file = tmp_path / "bad_escape.py"
    bad_file.write_text('x = "\\["\n', encoding="utf-8")
    proc = subprocess.run(
        [
            python_bin,
            "-W",
            "error::SyntaxWarning",
            "-B",
            "-c",
            "import pathlib, py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
            str(bad_file),
            str(tmp_path / "bad_escape.pyc"),
        ],
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert proc.returncode != 0
    assert "SyntaxWarning" in proc.stderr or "invalid escape" in proc.stderr


@pytest.mark.tier2
def test_f2_t2_e2e_harness_obeys_agents_no_embedded_imports_no_torch(repo_root: Path):
    e2e_files = _iter_python_files(repo_root, ("tests/e2e/*.py",))
    assert e2e_files
    disallowed_tmp = "/" + "tmp"
    for path in e2e_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, str(path))
        embedded = _is_embedded_import(tree)
        assert not embedded, f"Embedded imports found in {path}: {embedded}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "torch" not in alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "torch" not in node.module
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert disallowed_tmp not in node.value, f"Hardcoded temp dir path in {path}:{node.lineno}"


# =============================================================================
# F3: Web logging & IPC/WS KLONG_UNDEFINED sentinels
# =============================================================================


@pytest.mark.tier1
@pytest.mark.network
def test_f3_t1_web_server_get_post_and_shutdown_clean_logging(free_tcp_port):
    klong, loops = create_repl()
    port = free_tcp_port()
    handle = None
    try:
        with _capture_root_logs() as logs:
            klong('.py("klongpy.web")')
            klong('hello::{[name];name::x?"name";:[~:_name;"hi ",name;"hi world"]}')
            klong('echo::{x?"k"}')
            klong('get:::{;"/hello";hello}')
            klong('post:::{;"/echo";echo}')
            handle = klong(f'wh::.web("127.0.0.1:{port}";get;post)')
            _wait_tcp_listening(port)

            st_get, _, body_get = _http_request("GET", port, "/hello?name=klong")
            assert st_get == 200
            assert body_get == "hi klong"

            st_default, _, body_default = _http_request("GET", port, "/hello")
            assert st_default == 200
            assert body_default == "hi world"

            st_post, _, body_post = _http_request("POST", port, "/echo", data=b"k=pong")
            assert st_post == 200
            assert body_post == "pong"

            assert klong(".webc(wh)") == 1
            assert klong(".webc(wh)") == 0
            handle = None

        assert logs.errors == [], f"Logging formatting errors observed: {logs.errors}"
        assert any("web server start" in msg for msg in logs.messages)
        assert any("shutting down web server" in msg for msg in logs.messages)
    finally:
        if handle is not None and getattr(handle, "runner", None) is not None:
            with contextlib.suppress(Exception):
                handle.close()
        cleanup_repl(loops)


@pytest.mark.tier1
def test_f3_t1_ipc_and_ws_srv_hooks_initialize_to_klong_undefined(klong_interp):
    k = klong_interp()
    for name in (".srv.o", ".srv.c", ".srv.e", ".srv.auth"):
        assert k[name] is KLONG_UNDEFINED, f"{name} initialized to {k[name]!r}, expected KLONG_UNDEFINED"
        assert k(f":_({name})") == 1
        assert not (isinstance(k[name], float) and math.isinf(k[name]))

    ipc_vars = create_system_var_ipc()
    assert set(ipc_vars) == {".srv.o", ".srv.c", ".srv.e", ".srv.auth"}
    for name, val in ipc_vars.items():
        assert val is KLONG_UNDEFINED, f"IPC {name} is {val!r}"

    ws_vars = create_system_var_websockets()
    assert set(ws_vars) == {".srv.o", ".srv.c", ".srv.e"}
    for name, val in ws_vars.items():
        assert val is KLONG_UNDEFINED, f"WS {name} is {val!r}"


@pytest.mark.tier1
@pytest.mark.network
def test_f3_t1_ipc_live_undefined_round_trip(free_tcp_port):
    with _repl_pair(free_tcp_port) as (server, client, _port):
        _bounded_call(lambda: server("echo::{x}"))
        assert _bounded_call(lambda: client('c(":undefined")')) is KLONG_UNDEFINED
        assert _bounded_call(lambda: client('c("1%0")')) is KLONG_UNDEFINED
        assert _bounded_call(lambda: client("c(:echo,,:undefined)")) is KLONG_UNDEFINED
        assert _bounded_call(lambda: client(".clic(c)")) == 1
        assert _bounded_call(lambda: server(".srv(0)")) == 1


@pytest.mark.tier1
@pytest.mark.network
def test_f3_t1_ipc_live_niladic_call_and_dict_undefined(free_tcp_port):
    with _repl_pair(free_tcp_port) as (server, client, _port):
        _bounded_call(lambda: server("ping::{1%0}"))
        assert _bounded_call(lambda: client("p::c(:ping); p()")) is KLONG_UNDEFINED
        assert _bounded_call(lambda: client("c([;:ping;:undefined])")) is KLONG_UNDEFINED

        _bounded_call(lambda: client("d::.clid(c)"))
        _bounded_call(lambda: client("d,:emptyslot,:undefined"))
        assert _bounded_call(lambda: server("emptyslot")) is KLONG_UNDEFINED
        assert _bounded_call(lambda: client("d?:emptyslot")) is KLONG_UNDEFINED
        assert _bounded_call(lambda: client(".clic(d)")) == 1


@pytest.mark.tier1
@pytest.mark.network
def test_f3_t1_ws_live_client_server_round_trip_and_clean_close(free_tcp_port):
    klong, loops = create_repl()
    ioloop = loops[0]
    port = free_tcp_port()
    server_received: list[list] = []

    async def _ws_handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            server_received.append(msg)
            await ws.send(json.dumps({"ack": msg[0], "px": msg[1]}))

    async def _start_ws_server():
        return await websockets.serve(_ws_handler, "127.0.0.1", port)

    async def _stop_ws_server(srv):
        srv.close()
        await srv.wait_closed()

    ws_server = asyncio.run_coroutine_threadsafe(_start_ws_server(), ioloop).result(timeout=5.0)
    ws_handle = None
    try:
        with _capture_root_logs() as logs:
            klong('.py("klongpy.ws")')
            for hook in (".srv.o", ".srv.c", ".srv.e"):
                assert klong[hook] is KLONG_UNDEFINED
            klong("received::[]")
            klong('.ws.m::{received::received,,y;0}')
            ws_handle = klong(f'w::.ws("ws://127.0.0.1:{port}")')
            klong('w([;"AAPL";100])')

            _wait_until(
                lambda: len(server_received) == 1 and len(klong("received")) == 1,
                timeout=5.0,
                desc="WebSocket round-trip delivery",
            )
            assert server_received[0] == ["AAPL", 100]
            assert klong("received") == [{"ack": "AAPL", "px": 100}]

            assert klong(".wsc(w)") == 1
            assert klong(".wsc(w)") == 0
            ws_handle = None

        assert logs.errors == [], f"Logging formatting errors observed: {logs.errors}"
    finally:
        if ws_handle is not None and ws_handle.is_open():
            with contextlib.suppress(Exception):
                ws_handle.close()
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(_stop_ws_server(ws_server), ioloop).result(timeout=5.0)
        cleanup_repl(loops)


@pytest.mark.tier2
@pytest.mark.network
def test_f3_t2_web_invalid_response_dicts_log_cleanly_and_return_500(free_tcp_port):
    klong, loops = create_repl()
    port = free_tcp_port()
    handle = None
    try:
        with _capture_root_logs() as logs:
            klong('.py("klongpy.web")')
            klong('badstatus(q)::{:{;"status";99}}')
            klong('badkey(q)::{:{;"unknown";1}}')
            klong('badtype(q)::{:{;"type";123}}')
            klong('get:::{;"/status";badstatus;"/key";badkey;"/type";badtype}')
            handle = klong(f'wh::.web("127.0.0.1:{port}";get;:{{}})')
            _wait_tcp_listening(port)

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                for route in ("/status", "/key", "/type"):
                    status, ctype, body = _http_request("GET", port, route)
                    assert status == 500, f"{route} returned {status}"
                    assert body == "handler failed"
                    assert ctype.startswith("text/plain")

            err_lines = [ln for ln in stderr_buf.getvalue().splitlines() if ln.strip()]
            assert len(err_lines) == 3, f"Expected 3 error lines, got: {err_lines}"
            for route, line in zip(("/status", "/key", "/type"), err_lines):
                assert f"web GET {route}: handler failed:" in line

            klong(".webc(wh)")
            handle = None

        assert logs.errors == [], f"Logging errors during 500 handling: {logs.errors}"
    finally:
        if handle is not None and getattr(handle, "runner", None) is not None:
            with contextlib.suppress(Exception):
                handle.close()
        cleanup_repl(loops)


@pytest.mark.tier2
@pytest.mark.network
def test_f3_t2_web_malformed_post_body_returns_400_and_logs_cleanly(free_tcp_port):
    klong, loops = create_repl()
    port = free_tcp_port()
    handle = None
    try:
        with _capture_root_logs() as logs:
            klong('.py("klongpy.web")')
            klong('p::{x;"ok"}')
            klong('post:::{;"/p";p}')
            handle = klong(f'wh::.web("127.0.0.1:{port}";:{{}};post)')
            _wait_tcp_listening(port)

            status, _, body = _http_request(
                "POST",
                port,
                "/p",
                data=b"not-a-valid-multipart-payload",
                headers={"Content-Type": "multipart/form-data; boundary=missingboundary"},
            )
            assert status == 400
            assert body == "Invalid request"

            klong(".webc(wh)")
            handle = None

        assert logs.errors == [], f"Logging errors on 400 bad request: {logs.errors}"
        assert any("web POST /p: bad request:" in msg for msg in logs.messages)
    finally:
        if handle is not None and getattr(handle, "runner", None) is not None:
            with contextlib.suppress(Exception):
                handle.close()
        cleanup_repl(loops)


@pytest.mark.tier2
def test_f3_t2_web_and_ipc_without_system_raise_cleanly(klong_interp):
    k = klong_interp()
    with pytest.raises(KlongSystemError, match=r"\.system"):
        k('.srv("127.0.0.1:0")')
    with pytest.raises(KlongSystemError, match=r"\.system"):
        k('.cli("127.0.0.1:1")')
    with pytest.raises(KlongError, match=r"\.system"):
        k('.py("klongpy.web");.web("127.0.0.1:0";:{};:{})')


@pytest.mark.tier2
@pytest.mark.network
def test_f3_t2_ipc_nested_undefined_array_and_dict_round_trip(free_tcp_port):
    with _repl_pair(free_tcp_port) as (server, client, _port):
        _bounded_call(lambda: server("echo::{x}"))

        arr_res = _bounded_call(lambda: client("c(:echo,,[;:undefined;1;:undefined])"))
        assert len(arr_res) == 3
        assert arr_res[0] is KLONG_UNDEFINED
        assert arr_res[1] == 1
        assert arr_res[2] is KLONG_UNDEFINED
        assert not any(isinstance(v, float) and math.isinf(v) for v in arr_res)

        mixed_res = _bounded_call(lambda: client('c(:echo,,[;1;:undefined;"abc";:undefined])'))
        assert len(mixed_res) == 4
        assert mixed_res[0] == 1
        assert mixed_res[1] is KLONG_UNDEFINED
        assert mixed_res[2] == "abc"
        assert mixed_res[3] is KLONG_UNDEFINED

        dict_res = _bounded_call(lambda: client('c(:echo,,:{;"ok";42;"missing";:undefined})'))
        assert dict_res["ok"] == 42
        assert dict_res["missing"] is KLONG_UNDEFINED


@pytest.mark.tier2
@pytest.mark.network
def test_f3_t2_ws_closed_port_and_closed_handle_edges(free_tcp_port):
    klong, loops = create_repl()
    unused_port = free_tcp_port()
    try:
        klong('.py("klongpy.web")')
        assert klong(".webc(0)") == 0

        klong('.py("klongpy.ws")')
        assert klong(".wsc(0)") == 0

        closed_ws = klong(f'badws::.ws("ws://127.0.0.1:{unused_port}")')
        assert not closed_ws.is_open()
        assert klong(".wsc(badws)") == 0
        with pytest.raises(KlongError, match="connection not established"):
            klong("badws(1)")
    finally:
        cleanup_repl(loops)
