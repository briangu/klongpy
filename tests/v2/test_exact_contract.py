"""Compare the bigint desktop contract with an independent integer oracle."""
import operator
import struct
import subprocess

from .runtime import environment


def integral_quotient(a, b):
    if b == 0:
        return "range"
    quotient, remainder = divmod(a, b)
    return quotient if remainder == 0 else "range"


def test_exact_scalar_contract(host, tmp_path):
    # Cover normalization, signed-width overflow and loss of one unit if a path uses float64.
    bounds = (1 << 53, 1 << 63)
    operands = sorted({-2, -1, 0, 1, 2} | {
        sign * (bound + offset)
        for bound in bounds for sign in (-1, 1) for offset in (-1, 0, 1)
    })
    operations = {".exactadd": operator.add, ".exactsub": operator.sub,
                  ".exactmul": operator.mul, ".exactdiv": integral_quotient}
    cases = []
    program = ['report(r)::{.p(:[r@0;.json(r@1);(r@1)@"kind"])}']
    for name, operation in operations.items():
        for a in operands:
            for b in operands:
                call = f".try({name};[{a} {b}])"
                program.append(f"report({call})")
                cases.append((call, str(operation(a, b))))

    path = tmp_path / "exact.kg"
    path.write_text("\n".join(program) + "\n", encoding="utf-8")
    result = subprocess.run([*host, "--strict", "2", path], env=environment(),
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(cases), result.stderr
    for actual, (call, expected) in zip(lines, cases):
        assert actual == expected, call


def test_promoted_quotient_and_remainder(host, tmp_path):
    # Build the quotient from nonnegative Python integers so negative inputs
    # are checked against truncation toward zero, including beyond binary64.
    commands = []
    expected = []
    for magnitude in ((1 << 64) + 3, 10**400 + 1):
        for a in (magnitude, -magnitude):
            for b in (-magnitude, -(1 << 63) - 1, -19, -1, 1, 19, (1 << 63) + 1, magnitude):
                q = abs(a) // abs(b)
                if (a < 0) != (b < 0):
                    q = -q
                for op, value in ((":%", q), ("!", a - b * q)):
                    commands.append(f".p($(({a}){op}({b})))")
                    expected.append(str(value))

    path = tmp_path / "quotient_remainder.kg"
    path.write_text("\n".join(commands) + "\n", encoding="utf-8")
    result = subprocess.run([*host, "--strict", "2", path], env=environment(),
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == expected


def test_promoted_real_division_rounds_once(host, tmp_path):
    # Python's integer true division is the independent binary64 oracle.
    # Each odd numerator lands just above or below an exact midpoint.
    midpoints = [
        (1 << 100, 1 << 1175),  # zero / first subnormal
        (3 << 100, 1 << 1175),  # first / second subnormal
        (((1 << 53) - 1) << 100, 1 << 1175),  # largest subnormal / smallest normal
        (((1 << 53) + 1) << 100, 1 << 153),  # one / next normal
        (((1 << 53) + 3) << 100, 1 << 153),
        ((1 << 1024) - (1 << 970), 1),  # largest finite / overflow
    ]
    magnitudes = [(a + delta, b) for a, b in midpoints for delta in (-1, 0, 1)]
    magnitudes += [(0, 1 << 2000), (1, 1 << 4000), (1 << 4000, 1)]
    operands = [(sa * a, sb * b) for a, b in magnitudes for sa in (-1, 1) for sb in (-1, 1)]
    commands = ['report(r)::{.p(:[r@0;$(r@1);(r@1)@"kind"])}']
    expected = []
    for a, b in operands:
        commands.append(f"report(.try({{({a})%({b})}};[]))")
        try:
            expected.append(struct.pack(">d", a / b))
        except OverflowError:
            expected.append("range")

    path = tmp_path / "real_quotient.kg"
    path.write_text("\n".join(commands) + "\n", encoding="utf-8")
    result = subprocess.run([*host, "--strict", "2", path], env=environment(),
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == len(operands)
    for actual, bits, (a, b) in zip(lines, expected, operands):
        if bits == "range":
            assert actual == bits, (a, b)
        else:
            assert struct.pack(">d", float(actual)) == bits, (a, b)
