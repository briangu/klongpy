"""Shared opaque-box fixtures and helpers for the isolated E2E test suite."""
import os
import shlex
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from klongpy import KlongInterpreter


def _repo_root_path() -> Path:
    return Path(__file__).resolve().parents[2]


def _python_env(root: Path, extra_env=None) -> dict:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    root_str = str(root)
    if existing:
        parts = existing.split(os.pathsep)
        if root_str not in parts:
            env["PYTHONPATH"] = os.pathsep.join([root_str, existing])
    else:
        env["PYTHONPATH"] = root_str
    if extra_env:
        env.update(extra_env)
    return env


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return _repo_root_path()


@pytest.fixture(scope="session")
def kg_bin(repo_root: Path) -> Path:
    env_bin = os.environ.get("KLONG_NATIVE")
    if env_bin:
        candidate = Path(env_bin)
    else:
        exe = "kg.exe" if os.name == "nt" else "kg"
        local_bin = repo_root / "native" / "target" / "release" / exe
        if local_bin.is_file():
            candidate = local_bin
        else:
            found = shutil.which("kg")
            candidate = Path(found) if found else local_bin
    if not candidate.is_file():
        pytest.fail(f"Native kg binary not found at {candidate} (set KLONG_NATIVE or build native/target/release/kg)")
    if not os.access(candidate, os.X_OK):
        pytest.fail(f"Native kg binary is not executable: {candidate}")
    return candidate.resolve()


@pytest.fixture(scope="session")
def kgpy_cmd() -> list[str]:
    override = os.environ.get("KLONG_V2_KGPY")
    if override:
        return shlex.split(override)
    return [sys.executable, "-m", "klongpy.cli"]


@pytest.fixture(scope="session")
def python_bin() -> str:
    return sys.executable


@pytest.fixture(scope="session")
def node_bin() -> str:
    found = shutil.which("node")
    if not found:
        pytest.fail("Node.js executable ('node') not found on PATH")
    return found


@pytest.fixture
def run_kg(kg_bin: Path, repo_root: Path):
    def _run(args_or_expr, *, cwd=None, env=None, timeout=30, check=False):
        if isinstance(args_or_expr, str):
            cmd = [str(kg_bin), "-e", args_or_expr]
        else:
            cmd = [str(kg_bin), *[str(a) for a in args_or_expr]]
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or repo_root),
            env=run_env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if check and proc.returncode != 0:
            pytest.fail(
                f"kg failed (exit {proc.returncode}): {' '.join(cmd)}\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        return proc

    return _run


@pytest.fixture
def run_kgpy(kgpy_cmd: list[str], repo_root: Path):
    def _run(args, *, cwd=None, env=None, timeout=30, check=False):
        if isinstance(args, str):
            cli_args = ["-e", args]
        else:
            cli_args = [str(a) for a in args]
        cmd = [*kgpy_cmd, *cli_args]
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or repo_root),
            env=_python_env(repo_root, env),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if check and proc.returncode != 0:
            pytest.fail(
                f"kgpy failed (exit {proc.returncode}): {' '.join(cmd)}\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
            )
        return proc

    return _run


@pytest.fixture
def klong_interp():
    def _make(strict=None):
        if strict is not None:
            return KlongInterpreter(strict=strict)
        return KlongInterpreter()

    return _make


@pytest.fixture
def mkdocs_build_strict(repo_root: Path, python_bin: str):
    def _build(out_dir, *, cwd=None, timeout=120):
        cmd = [python_bin, "-m", "mkdocs", "build", "--strict", "-d", str(out_dir)]
        return subprocess.run(
            cmd,
            cwd=str(cwd or repo_root),
            text=True,
            capture_output=True,
            timeout=timeout,
        )

    return _build


@pytest.fixture
def free_tcp_port():
    def _port() -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])
        finally:
            sock.close()

    return _port
