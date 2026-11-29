"""Extract a CPU cache slice and compare native kg with and without that topology."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .benchmark import ROOT, digest

PROGRAM = ROOT / "native/scripts/bench_exposure.kg"
POSITIONS = (3.125, 0.25, -17.125, 0.5)
SENSITIVITIES = (0.75, -1.5, 0.25, 5.0, 2.0)


def system_source(system):
    def literal(value, depth=0):
        if isinstance(value, dict):
            separator = ";\n  " if depth == 0 else ";"
            entries = [literal(k) + ";" + literal(v, depth + 1) for k, v in value.items()]
            return ":{;" + separator.join(entries) + "}" if entries else ":{}"
        if isinstance(value, list):
            return "[;" + ";".join(literal(v, depth + 1) for v in value) + "]" if value else "[]"
        if isinstance(value, str):
            return '"' + value.replace('"', '""') + '"'
        if type(value) is int:
            return str(value)
        # Preserve the runtime JSON decoder's conventions for floats, booleans and null.
        return ".unjson(" + literal(json.dumps(value, allow_nan=False)) + ")"

    return literal(system) + "\n"


def run(kg, n, path, use_model):
    env = dict(os.environ, KLONG_NUM_THREADS="8")
    env.pop("KLONG_DOT_PROFILE", None)
    result = subprocess.run([kg, "--system-config", path, "--strict", "2", "--stats", PROGRAM, str(n)],
                            env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    if ("dot policy: CPU cache topology" in result.stderr) != use_model:
        raise ValueError("kg did not select the expected dot policy")
    row = json.loads(result.stdout)
    cycle = [POSITIONS[i % 4] * SENSITIVITIES[i % 5] for i in range(20)]
    cycles, tail = divmod(n, len(cycle))
    if row["exposure"] != cycles * sum(cycle) + sum(cycle[:tail]):
        raise ValueError("wrong portfolio exposure")
    pool = int(re.search(r"^dot pool: (\d+) workers$", result.stderr, re.M)[1])
    tasks = re.search(r"^dot workers on last call: (\d+)$", result.stderr, re.M)

    return dict(**row, pool=pool, tasks=int(tasks[1]) if tasks else max(1, pool))


def extract(args):
    entity = dict(kind="internal_component", owner_path=args.owner, component_id=args.cache_component)
    result = subprocess.check_output([args.computwin, "target", "inspect", args.model,
                                      "--entity", json.dumps(entity), "--json"], text=True)
    record = json.loads(result)
    if record["status"] != "ok" or record["detail"]["entity"] != entity:
        raise ValueError("model did not return the requested cache component")
    fact = record["detail"]["properties"]["capacity_bytes"]
    if fact["state"] != "known" or fact["unit"] != "bytes" or int(fact["value"]) <= 0:
        raise ValueError("cache must have a known positive capacity in bytes")
    if args.output.suffix != ".kg":
        raise ValueError("the model output must be a .kg file")
    if not (1 <= args.cache_level <= 255 and args.shared_cores > 0 and args.cache_scope.strip()):
        raise ValueError("specify a valid cache level, sharing scope and physical core count")
    cache = dict(component_id=args.cache_component, level=args.cache_level, kind=args.cache_kind,
                 scope=args.cache_scope, shared_by_cores=args.shared_cores,
                 capacity_bytes=int(fact["value"]))
    system = dict(format="kg.system.v1", model_snapshot=record["snapshot"]["fingerprint"],
                  facts=dict(cpu=dict(caches=[cache])))
    with args.output.open("x") as out:
        out.write(system_source(system))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    extract_args = actions.add_parser("extract", help="read one cache from a sealed system model")
    extract_args.add_argument("--computwin", default="computwin")
    extract_args.add_argument("--model", type=Path, required=True)
    extract_args.add_argument("--owner", default="host")
    extract_args.add_argument("--cache-component", required=True)
    extract_args.add_argument("--cache-level", type=int, required=True, help="observed level, e.g. 2 for L2")
    extract_args.add_argument("--cache-kind", required=True, choices=["instruction", "data", "unified"])
    extract_args.add_argument("--cache-scope", required=True, help="physical sharing domain, e.g. core_complex")
    extract_args.add_argument("--shared-cores", type=int, required=True, help="physical cores sharing one instance")
    extract_args.add_argument("--output", type=Path, required=True, help="new .kg system model")
    calibrate = actions.add_parser("compare", aliases=["calibrate"], help="compare the runtime policy with its default")
    calibrate.add_argument("--kg", type=Path, required=True)
    calibrate.add_argument("--target", type=Path, required=True)
    calibrate.add_argument("--also-pairs", nargs="*", type=int, default=[])
    calibrate.add_argument("--output-dir", type=Path, required=True, help="new directory for samples and model slice")
    args = parser.parse_args()
    if args.action == "extract":
        extract(args)
        return
    kg = args.kg.resolve()
    if args.target.suffix != ".kg":
        parser.error("the comparison requires a .kg model slice identifying the CPU cache domains")
    env = os.environ.copy()
    env.pop("KLONG_DOT_PROFILE", None)
    output = subprocess.check_output([kg, "--system-config", args.target, "-e",
                                      ".p(.json(.sysconfig));.x(0)"], text=True, env=env)
    system = json.loads(output.splitlines()[-1])
    caches = system.get("facts", {}).get("cpu", {}).get("caches", [])
    capacities = [cache["capacity_bytes"] for cache in caches if cache["kind"] in ("data", "unified")]
    if not capacities or "dot" in system.get("runtime", {}):
        parser.error("supply CPU cache facts without a preselected dot policy")
    sizes = set(args.also_pairs)
    for capacity in capacities:
        pairs = capacity // 16  # two float64 vectors
        sizes.update(max(1, pairs // divisor) for divisor in (8, 4, 2, 1))
        sizes.add(max(1, pairs * 2))
    sizes = sorted(sizes)
    if sizes[0] < 1:
        parser.error("pair counts must be positive")
    args.output_dir.mkdir()
    path = args.output_dir / "system.kg"
    path.write_text(system_source(system))
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "default.kg"
        baseline.write_text(system_source(dict(format="kg.system.v1", runtime=system.get("runtime", {}))))
        for trial in range(4):
            policies = ["default", "model"] if trial in (0, 3) else ["model", "default"]
            for n in sizes if trial % 2 == 0 else reversed(sizes):
                for policy in policies:
                    row = run(kg, n, path if policy == "model" else baseline, use_model=policy == "model")
                    samples.append(dict(trial=trial, policy=policy, **row))
    report = dict(model=system, kg_sha256=digest(kg), program_sha256=digest(PROGRAM), samples=samples)
    (args.output_dir / "samples.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
