"""Keep the public correctness inventory in step with the language and reference."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CORE = ROOT / "native" / "klong-core" / "src"
INVENTORY = (DOCS / "correctness-coverage.md").read_text(encoding="utf-8")


def section(title):
    return INVENTORY.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def glyph_rows(title):
    rows = {}
    for glyph, columns in re.findall(r"^\| `([^`]+)` \| (.*) \|$", section(title), re.M):
        glyph = glyph.replace(r"\|", "|")
        assert glyph not in rows, f"Duplicate inventory row for {glyph}"
        rows[glyph] = columns.split(" | ")
    return rows


def rust_glyph(text):
    return re.sub(r"\\u\{([0-9a-fA-F]+)\}", lambda m: chr(int(m[1], 16)), text)


def test_operator_valences_have_contracts():
    source = (CORE / "ops.rs").read_text(encoding="utf-8")
    # The two names in op!(glyph, monad_name, handler, dyad_name, ...) describe its valences.
    registry = re.findall(r'op!\(\s*"([^"]+)",\s*"([^"]*)",\s*[^,]+,\s*"([^"]*)"', source)
    expected = {rust_glyph(g): (bool(m), bool(d)) for g, m, d in registry}
    track = re.search(r'pub const TRACK: &str = "([^"]+)"', source)
    expected[rust_glyph(track[1])] = (True, False)
    observed = {g: (m != "—", d != "—") for g, (m, d, _) in glyph_rows("Primitive inventory").items()}
    assert observed == expected


def test_adverb_dispatch_has_contracts():
    source = (CORE / "adverbs.rs").read_text(encoding="utf-8")
    # Match the actual adverb arms, including the two-operand forms.
    implementations = "\n".join(re.findall(
        r"pub\(crate\) fn adverb[12]\(.*?^    \}", source, re.M | re.S
    ))
    glyphs = {g.replace("\\\\", "\\") for g in re.findall(r'^\s*"([^"]+)" =>', implementations, re.M)}
    assert set(glyph_rows("Adverbs")) == glyphs


def test_public_system_reference_has_oracles():
    reference = (DOCS / "system-functions.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"^### `(\.[^`]+)`", reference, re.M))
    mapped = set(re.findall(r"`(\.[\w.]+)`", section("System interfaces and effects")))
    assert not documented - mapped, sorted(documented - mapped)


def test_cited_examples_resolve_to_conformance_cases():
    cases = set()
    for path in (ROOT / "conformance" / "cases").glob("*.cases"):
        cases.update(re.findall(r"^@ (\S+)", path.read_text(encoding="utf-8"), re.M))
    cited = set(re.findall(r"`([a-z][\w-]*\.[\w-]+)`", section("Primitive inventory")))
    assert not cited - cases, sorted(cited - cases)


def test_proof_table_covers_every_checked_lean_module():
    checked = {path.name for path in (DOCS / "assets" / "verification").glob("*.lean")}
    listed = re.findall(r"^\| \[[^\]]+\]\(assets/verification/([^/)]+\.lean)\)", section("Proof coverage"), re.M)
    assert sorted(listed) == sorted(checked)
