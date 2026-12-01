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
  KLONG_NOTIONAL_STEP_CERTIFICATE="$work/step-trace-$width" \
    cargo test --locked --manifest-path native/Cargo.toml -p klong-rt \
      "${features[@]}" --test exact_notional_eval \
      runtime_step_loop_emits_slot_and_fold_certificate
done

cat > "$work/InstalledFold.lean" <<'EOF'
import OrderedFold
import SlotFold

set_option maxRecDepth 65536 in
set_option maxHeartbeats 400000 in
theorem installed_definitions_match :
    KlongSpec.OrderedFold.source.installed = include_str "runtime-installed.typed" := by
  decide

theorem runtime_binds_written_primitives :
    KlongSpec.OrderedFold.source.step.nativeBindings = (include_str "native-bindings-64") ∧
    KlongSpec.OrderedFold.source.step.nativeBindings = (include_str "native-bindings-32") := by
  decide

set_option maxRecDepth 65536 in
set_option maxHeartbeats 800000 in
theorem slotfold_step_traces_match_runtime_64 :
    KlongSpec.SlotFold.renderTraceCertificate KlongSpec.SlotFold.i64Bounds KlongSpec.SlotFold.certificateBatches64 =
      (include_str "step-trace-64") := by
  decide

set_option maxRecDepth 65536 in
set_option maxHeartbeats 800000 in
theorem slotfold_step_traces_match_runtime_32 :
    KlongSpec.SlotFold.renderTraceCertificate KlongSpec.SlotFold.i32Bounds KlongSpec.SlotFold.certificateBatches32 =
      (include_str "step-trace-32") := by
  decide

theorem slotfold_step_traces_match_runtime :
    KlongSpec.SlotFold.renderTraceCertificate KlongSpec.SlotFold.i64Bounds KlongSpec.SlotFold.certificateBatches64 = (include_str "step-trace-64") ∧
    KlongSpec.SlotFold.renderTraceCertificate KlongSpec.SlotFold.i32Bounds KlongSpec.SlotFold.certificateBatches32 = (include_str "step-trace-32") :=
  ⟨slotfold_step_traces_match_runtime_64, slotfold_step_traces_match_runtime_32⟩
EOF
lean -DwarningAsError=true "$work/InstalledFold.lean"

echo "Checking recovery WAL and HDB seal certificates against Recovery.lean"
KLONG_RECOVERY_JOURNAL_CERTIFICATE="$work/recovery-journal.ast" \
KLONG_RECOVERY_HDB_CERTIFICATE="$work/recovery-hdb.ast" \
  cargo test --locked --manifest-path native/Cargo.toml -p klong-core \
    --test recovery_wal_ast

cat > "$work/RecoveryBridge.lean" <<'EOF'
import Kgt2Header
import Archive
import Recovery

theorem recovery_journal_certificate_matches :
    KlongSpec.Recovery.journalControlSource = include_str "recovery-journal.ast" := rfl

theorem recovery_hdb_certificate_matches :
    KlongSpec.Recovery.hdbSealSource = include_str "recovery-hdb.ast" := rfl

theorem recovery_certificates_match :
    (KlongSpec.Recovery.journalControlSource = include_str "recovery-journal.ast") ∧
    (KlongSpec.Recovery.hdbSealSource = include_str "recovery-hdb.ast") :=
  ⟨recovery_journal_certificate_matches, recovery_hdb_certificate_matches⟩

private def bridgePayload : List UInt8 :=
  KlongSpec.Kgt2Header.encodedTradeWords [1, 10, 500, 2]

private def bridgeBatch : KlongSpec.Kgt2Header.EncodedBatch :=
  ⟨1, bridgePayload⟩

private def bridgeFrame : List Nat :=
  KlongSpec.Kgt2Header.fullFrame 0 0 1 bridgePayload

private theorem bridgePayload_len : bridgePayload.length = KlongSpec.JournalFrames.payloadBytes 1 := by
  decide

private theorem bridgeFrame_len : bridgeFrame.length = KlongSpec.JournalFrames.frameBytes 1 := by
  rw [bridgeFrame, KlongSpec.Kgt2Header.full_frame_length, bridgePayload_len, KlongSpec.JournalFrames.frameBytes]

private theorem bridgeDay_fits : KlongSpec.Kgt2Header.fitsWord 8 0 := by
  unfold KlongSpec.Kgt2Header.fitsWord; decide

private theorem bridgeStream_valid : KlongSpec.Kgt2Header.ValidStream 0 0 [bridgeBatch] := by
  refine ⟨⟨by decide, by decide, bridgePayload_len⟩, bridgeDay_fits, ?_, bridgeDay_fits, ?_⟩
  · unfold KlongSpec.Kgt2Header.maxSigned64 bridgeBatch; decide
  · unfold KlongSpec.Kgt2Header.fitsWord bridgeBatch; decide

private theorem bridgeFrame_eq_stream :
    KlongSpec.Kgt2Header.encodedStream 0 0 [bridgeBatch] = bridgeFrame := by
  simp [KlongSpec.Kgt2Header.encodedStream, bridgeBatch, bridgeFrame]

theorem recovery_open_torn_truncates_pending :
    let openCp : KlongSpec.Recovery.SessionCheckpoint := ⟨0, 0, none, true, true⟩
    KlongSpec.Recovery.recoverWal openCp (bridgeFrame.take (bridgeFrame.length - 1)) =
      .ready [] [] 0 true := by
  have h := KlongSpec.Recovery.open_day_torn_tail_truncates_only_pending
    ⟨0, 0, none, true, true⟩ [] bridgeBatch (bridgeFrame.length - 1) rfl bridgeDay_fits
    bridgeStream_valid ⟨bridgeDay_fits, bridgeDay_fits⟩
    (by rw [bridgeFrame_len]; decide) (by rw [bridgeFrame_len]; decide)
  simpa [KlongSpec.Kgt2Header.encodedStream, KlongSpec.Kgt2Header.expectedBatches,
    KlongSpec.Kgt2Header.streamRows, bridgeBatch, bridgeFrame] using h

theorem recovery_closing_torn_rejected_and_preserved :
    let closeCp : KlongSpec.Recovery.SessionCheckpoint := ⟨0, 0, some 1, true, true⟩
    KlongSpec.Recovery.recoverWal closeCp (bridgeFrame.take (bridgeFrame.length - 1)) =
      .rejected .incompleteClosingJournal (bridgeFrame.take (bridgeFrame.length - 1)) := by
  have hScan := KlongSpec.Kgt2Header.scanBytes_encodedStream_cut 0 0 [bridgeBatch] (bridgeFrame.length - 1)
    bridgeDay_fits bridgeStream_valid (by rw [bridgeFrame_eq_stream]; omega)
  rw [bridgeFrame_eq_stream] at hScan
  have hTorn : (KlongSpec.Kgt2Header.scanBytes 0 0 (bridgeFrame.take (bridgeFrame.length - 1))).status = .torn := by
    rw [hScan]
    have hLt : bridgeFrame.length - 1 < KlongSpec.JournalFrames.frameBytes 1 := by rw [bridgeFrame_len]; decide
    have hNe : bridgeFrame.length - 1 ≠ 0 := by rw [bridgeFrame_len]; decide
    simp [KlongSpec.Kgt2Header.streamCut, bridgeBatch, hLt, hNe]
  exact KlongSpec.Recovery.torn_closing_journal_rejected_and_preserved
    ⟨0, 0, some 1, true, true⟩ 1 _ rfl hTorn

theorem recovery_closing_short_watermark_rejected_and_preserved :
    let shortCloseCp : KlongSpec.Recovery.SessionCheckpoint := ⟨0, 0, some 2, true, true⟩
    KlongSpec.Recovery.recoverWal shortCloseCp bridgeFrame =
      .rejected (.shortClosingWatermark 2 1) bridgeFrame := by
  have hScan := KlongSpec.Kgt2Header.scanBytes_encodedStream_cut 0 0 [bridgeBatch] bridgeFrame.length
    bridgeDay_fits bridgeStream_valid (by rw [bridgeFrame_eq_stream]; exact Nat.le_refl _)
  rw [bridgeFrame_eq_stream, List.take_length] at hScan
  have hClean : (KlongSpec.Kgt2Header.scanBytes 0 0 bridgeFrame).status = .clean := by
    rw [hScan]
    simp [KlongSpec.Kgt2Header.streamCut, bridgeBatch, bridgeFrame_len]
  have hNext : (KlongSpec.Kgt2Header.scanBytes 0 0 bridgeFrame).nextSeq = 1 := by
    rw [hScan]
    simp [KlongSpec.Kgt2Header.streamCut, bridgeBatch, bridgeFrame_len]
  have hRes := KlongSpec.Recovery.short_clean_closing_journal_rejected_and_preserved
    ⟨0, 0, some 2, true, true⟩ 2 bridgeFrame rfl hClean (by rw [hNext]; decide)
  simpa [hNext] using hRes

theorem recovery_closing_and_open_decisions :
    let payload := KlongSpec.Kgt2Header.encodedTradeWords [1, 10, 500, 2]
    let frame := KlongSpec.Kgt2Header.fullFrame 0 0 1 payload
    let openCp : KlongSpec.Recovery.SessionCheckpoint := ⟨0, 0, none, true, true⟩
    let closeCp : KlongSpec.Recovery.SessionCheckpoint := ⟨0, 0, some 1, true, true⟩
    let shortCloseCp : KlongSpec.Recovery.SessionCheckpoint := ⟨0, 0, some 2, true, true⟩
    KlongSpec.Recovery.recoverWal openCp (frame.take (frame.length - 1)) =
      .ready [] [] 0 true ∧
    KlongSpec.Recovery.recoverWal closeCp (frame.take (frame.length - 1)) =
      .rejected .incompleteClosingJournal (frame.take (frame.length - 1)) ∧
    KlongSpec.Recovery.recoverWal shortCloseCp frame =
      .rejected (.shortClosingWatermark 2 1) frame :=
  ⟨recovery_open_torn_truncates_pending,
   recovery_closing_torn_rejected_and_preserved,
   recovery_closing_short_watermark_rejected_and_preserved⟩
EOF
lean -DwarningAsError=true "$work/RecoveryBridge.lean"
