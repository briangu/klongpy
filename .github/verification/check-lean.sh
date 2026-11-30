#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export LEAN_PATH="$work"
shopt -s nullglob
sources=(docs/assets/verification/*.lean)
if (( ${#sources[@]} == 0 )); then
  echo "No Lean verification sources found" >&2
  exit 1
fi

# Ask Lean which local source modules each proof imports, then build their oleans first.
LEAN_SRC_PATH="$PWD/docs/assets/verification" python3 - "${sources[@]}" > "$work/order" <<'PYORDER'
from graphlib import TopologicalSorter
from pathlib import Path
import subprocess
import sys

sources = {Path(name).resolve(): name for name in sys.argv[1:]}
graph = TopologicalSorter()
for path in sources:
    dependencies = subprocess.check_output(["lean", "--src-deps", str(path)], text=True)
    local_imports = [Path(line).resolve() for line in dependencies.splitlines()]
    graph.add(path, *(dep for dep in local_imports if dep in sources))
for path in graph.static_order():
    print(sources[path])
PYORDER

while IFS= read -r source; do
  module=${source##*/}
  module=${module%.lean}
  echo "Checking $source"
  lean -DwarningAsError=true -o "$work/$module.olean" "$source"
  {
    printf 'import Lean\nimport %s\n' "$module"
    cat .github/verification/AuditAxioms.lean
    printf '\n#audit_axioms %s\n' "$module"
  } > "$work/Audit.lean"
  lean -DwarningAsError=true "$work/Audit.lean"
done < "$work/order"

echo "Checking the native installed definitions against the Lean program"
KLONG_NOTIONAL_INSTALLED_CERTIFICATE="$work/runtime-installed.typed" \
  cargo test --locked --manifest-path native/Cargo.toml -p klong-core \
    --test exact_notional_ast exact_notional_runtime_emits_installed_certificate

for width in 64 32; do
  features=(--no-default-features)
  if [[ $width == 32 ]]; then features+=(--features int32); fi
  KLONG_NOTIONAL_BINDINGS_CERTIFICATE="$work/native-bindings-$width" \
    cargo test --locked --manifest-path native/Cargo.toml -p klong-rt \
      "${features[@]}" --test exact_notional_eval \
      runtime_boot_links_the_written_calls_to_distinct_native_dyads
done

cat > "$work/InstalledFold.lean" <<'EOF'
import OrderedFold

set_option maxRecDepth 4096 in
theorem installed_definitions_match :
    KlongSpec.OrderedFold.source.installed = include_str "runtime-installed.typed" := by
  decide

theorem runtime_binds_written_primitives :
    KlongSpec.OrderedFold.source.step.nativeBindings = (include_str "native-bindings-64") ∧
    KlongSpec.OrderedFold.source.step.nativeBindings = (include_str "native-bindings-32") := by
  decide
EOF
lean -DwarningAsError=true "$work/InstalledFold.lean"
