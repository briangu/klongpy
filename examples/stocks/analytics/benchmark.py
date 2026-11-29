"""Model-sized resident trade reductions. See README.md for timing boundaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KG_CASES = ("notional", "vwap", "grouped", "grouped_cached_indices", "grouped_symbols")
RUST_CASES = ("notional_materialized", "notional_single_pass", "vwap_single_pass", "grouped_single_pass",
              "grouped_by_runs")


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local_model(cli, directory):
    """Build a partial target from this host's observed performance-cluster L2."""
    cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
    if output("sysctl", "-n", "hw.perflevel0.name") != "Performance":
        raise ValueError("expected perflevel0 to describe the performance cores")
    capacity = int(output("sysctl", "-n", "hw.perflevel0.l2cachesize"))
    source = dict(title=cpu, reference="sysctl hw.perflevel0.l2cachesize",
                  revision=platform.mac_ver()[0])
    design = directory / "design.v"
    design.write_text('''(* blackbox, rt_spec="finance.l2" *) module cluster_cache; endmodule
(* rt_spec="finance.host" *) module benchmark_host;
    cluster_cache performance_cluster_l2();
endmodule
module design;
    benchmark_host host();
endmodule
''')
    (directory / "design.json").write_text(json.dumps({
        "format": "computwin.design.v1", "top": "design", "sources": ["design.v"],
        "specifications": ["specifications.json"]}))
    components = [
        dict(id="finance.l2", kind="memory", revision="1", source=source,
             facts=dict(capacity=dict(unit="bytes", value=dict(literal=capacity)))),
        dict(id="finance.host", kind="computer", revision="1", source=source),
    ]
    (directory / "specifications.json").write_text(json.dumps({
        "format": "computwin.specifications.v1", "components": components}))
    model = directory / "graph"
    output(cli, "build", design, "-o", model)
    return model, cpu


def cache_fact(cli, model, directory, owner, component):
    records = directory / "components.jsonl"
    receipt = json.loads(output(cli, "target", "export", model, "--kind", "internal_component",
                                "--output", records))
    if not receipt["complete"] or digest(records) != receipt["sha256"]:
        raise ValueError("incomplete or damaged CompuTwin export")
    entity = dict(kind="internal_component", owner_path=owner, component_id=component)
    matches = [r for r in map(json.loads, records.read_text().splitlines()) if r["entity"] == entity]
    if len(matches) != 1:
        raise ValueError("expected exactly one cache component at the specified owner")
    fact = matches[0]["properties"]["capacity_bytes"]
    if fact["state"] != "known" or fact["unit"] != "bytes" or int(fact["value"]) <= 0:
        raise ValueError("the selected cache must have a known positive capacity in bytes")
    return dict(entity=entity, bytes=int(fact["value"]), snapshot=receipt["snapshot_fingerprint"],
                computwin=output(cli, "--version"))


def reference(rows, layout):
    # Independent exact integer aggregation in eighths of the price unit.
    values = [0] * 32
    volumes = [0] * 32
    for i in range(rows):
        size = 1 + 13*i % 31
        key = 0 if layout == "skewed" and i % 64 >= 32 else i % 32
        values[key] += (800 + 17*i % 257) * size
        volumes[key] += size
    total = sum(values) / 8
    grouped = [v / (8*q) for v, q in zip(values, volumes, strict=True)]
    return total, total / sum(volumes), grouped


def measure(command, cases, expected, rows, samples, layout):
    lines = output(*command, str(rows), str(samples), layout).splitlines()
    results = {}
    for name, line, answer in zip(cases, lines, expected, strict=True):
        record = json.loads(line)
        if record["answer"] != answer:
            raise ValueError(f"{name} at {rows} rows disagrees with the integer reference")
        seconds = record["seconds"]
        if len(seconds) != samples or not all(math.isfinite(s) and s > 0 for s in seconds):
            raise ValueError(f"invalid samples for {name}")
        results[name] = dict(repetitions=record["reps"], seconds=seconds,
                             median_seconds=statistics.median(seconds))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--computwin", default="computwin")
    parser.add_argument("--model", type=Path, help="sealed model for this benchmark host")
    parser.add_argument("--owner", default="host")
    parser.add_argument("--cache-component", default="performance_cluster_l2")
    parser.add_argument("--kg", type=Path, default=ROOT / "native/target/release/kg")
    parser.add_argument("--baseline-kg", type=Path, help="run the same query on a second binary in alternating order")
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if not args.model and platform.system() != "Darwin":
        parser.error("supply --model, --owner and --cache-component on this host")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.model:
            model, cpu = args.model, platform.machine()
        else:
            model, cpu = local_model(args.computwin, directory)
        cache = cache_fact(args.computwin, model, directory, args.owner, args.cache_component)
        # Two f64 input columns and one f64 product buffer, rounded down to whole symbol sets.
        unit = cache["bytes"] // (24 * 32)
        sizes = sorted({32, *(max(1, unit * factor // 16) * 32 for factor in (1, 4, 16, 64))})
        control = directory / "controls"
        source = HERE / "controls.rs"
        program = HERE / "reductions.kg"
        subprocess.run(["rustc", "--edition=2021", "-O", source, "-o", control], check=True)
        report = dict(machine=cpu, os=platform.system(), os_release=platform.release(), cache=cache,
                      kg_version=output(args.kg, "--version"), kg_sha256=digest(args.kg),
                      computwin_sha256=digest(shutil.which(args.computwin)), rustc=output("rustc", "-V"),
                      kg_source_sha256=digest(program), rust_source_sha256=digest(source),
                      control_sha256=digest(control), driver_sha256=digest(__file__), results=[])
        if args.baseline_kg:
            report["baseline_kg_sha256"] = digest(args.baseline_kg)
            report["baseline_kg_version"] = output(args.baseline_kg, "--version")
        for i, rows in enumerate(sizes):
            layouts = ("interleaved", "clustered", "skewed")
            for j, layout in enumerate(layouts if i % 2 == 0 else reversed(layouts)):
                total, vwap, grouped = reference(rows, layout)
                answers = (total, vwap, grouped, grouped, grouped)
                runs = [("kg", [args.kg, "--strict", "2", program], KG_CASES, answers)]
                if args.baseline_kg:
                    runs.append(("baseline_kg", [args.baseline_kg, "--strict", "2", program], KG_CASES, answers))
                runs.append(("rust", [control], RUST_CASES, (total, total, vwap, grouped, grouped)))
                result = dict(rows=rows, layout=layout)
                for engine, command, cases, answers in (runs if (i+j) % 2 == 0 else reversed(runs)):
                    result[engine] = measure(command, cases, answers, rows, args.samples, layout)
                report["results"].append(result)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
