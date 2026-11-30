"""Lock the emitted constant-power calls to the reviewed kg_ipow loop."""

from pathlib import Path
import re
import sys


def body(source: str, signature: str) -> str:
    start = source.find(signature)
    if start < 0:
        raise AssertionError(f"missing {signature}")
    opening = source.find("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[start:index + 1]
    raise AssertionError(f"unterminated {signature}")


def main(emitted_path: str) -> None:
    runtime = Path(emitted_path).with_name("klong_rt.h").read_text()
    helper = body(runtime, "static inline KG_UNUSED kg_int kg_ipow")
    expected = """
        static inline KG_UNUSED kg_int kg_ipow(kg_int a, kg_int n) {
            kg_uint r = 1, b = (kg_uint)a;
            while (n > 0) {
                if (n & 1) {
                    r *= b;
                }
                b *= b;
                n >>= 1;
            }
            return (kg_int)r;
        }
    """
    if helper.split() != expected.split():
        raise AssertionError("emitted kg_ipow changed; review the Lean squaring loop")

    emitted = Path(emitted_path).read_text()
    for name, exponent in (("powerZero", 0), ("powerOne", 1), ("powerSix", 6),
                           ("powerThirteen", 13)):
        match = re.search(rf"static kg_int kg_{name}__\d+\([^;{{]*\)\s*{{", emitted)
        if match is None:
            raise AssertionError(f"missing emitted body for {name}")
        function = body(emitted, match.group())
        if not re.search(rf"kg_ipow\([^,]+,\s*{exponent}\)", function):
            raise AssertionError(f"{name} does not call kg_ipow with {exponent}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check-static-power.py EMITTED_C")
    main(sys.argv[1])
