"""Verify one scheduling step from the production reduction source."""

import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


VERIFY = Path(__file__).resolve().parent
NATIVE = VERIFY.parents[1] / "native"


def definition(source, name):
    """Extract a top-level function with a closing brace on its own line."""
    starts = list(re.finditer(rf"^(?:pub )?fn {name}\(", source, re.MULTILINE))
    if len(starts) != 1:
        raise ValueError(f"expected one top-level {name} definition")
    start = starts[0].start()
    closing = re.search(r"^}", source[starts[0].end():], re.MULTILINE)
    if closing is None:
        raise ValueError(f"missing closing brace for {name}")
    return source[start:starts[0].end() + closing.end()]


def check(source, split_source):
    # Keep the entire function body. Give the outer entry a separate name
    # so calls to `partial` below that boundary are checked by the observer.
    partial = definition(source, "partial").replace("fn partial(", "fn actual_partial(", 1)
    split = definition(split_source, "split")
    with TemporaryDirectory() as directory:
        work = Path(directory)
        production = work / "production.rs"
        production.write_text(f"mod native_split {{\n{split}\n}}\n{partial}\n")
        for tagged in (False, True):
            flags = "--edition=2021 --check-cfg=cfg(dot_verify_tagged)"
            if tagged:
                flags += " --cfg dot_verify_tagged"
            subprocess.run(
                ["kani", str(VERIFY / "dot_scheduling.rs"),
                 "--target-dir", str(work / ("tagged" if tagged else "lengths")),
                 "--default-unwind", "5", "--output-format", "terse"],
                env={**os.environ, "RUSTFLAGS": flags, "KLONG_DOT_PARTIAL_SOURCE": str(production)},
                check=True,
            )


if __name__ == "__main__":
    check((NATIVE / "klong-cli/src/dot.rs").read_text(),
          (NATIVE / "klong-core/src/reduce.rs").read_text())
