#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../native"

for width in 64 32; do
  features=(--no-default-features)
  if [[ $width == 32 ]]; then features+=(--features int32); fi
  echo "Verifying signed i$width arithmetic and fixed-width error mapping"
  cargo kani -Z stubbing -p klong-rt "${features[@]}" \
    --harness checked_add_refines_integer_add --harness checked_mul_refines_integer_mul \
    --harness checked_sub_refines_integer_sub --harness apply_maps_checked_result \
    --harness range_constructor_sets_range_kind --harness routes_each_machine_outcome \
    --harness fixed_profile_notional_preserves_operation_order \
    --harness arbitrary_notional_success_preserves_both_operands_and_order \
    --harness arbitrary_notional_multiply_failure_stops_before_add \
    --harness arbitrary_notional_add_failure_follows_product \
    --harness visited_multiply_handoff_preserves_operands_and_outcome \
    --harness visited_add_handoff_preserves_operands_and_outcome --output-format terse
  cargo kani -Z stubbing -p klong-rt "${features[@]}" \
    --harness joint_interp_step_call_and_unwind_preserve_outer_slots \
    --default-unwind 20 --output-format terse
  cargo kani -Z stubbing -p klong-core "${features[@]}" \
    --harness one_history_row_field_binds_collects_and_restores_real_slots \
    --default-unwind 6 --output-format terse
  cargo kani -Z stubbing -p klong-core "${features[@]}" \
    --harness field_zero_binds_price_above_total \
    --default-unwind 6 --output-format terse
  cargo kani -Z stubbing -p klong-core "${features[@]}" \
    --harness field_one_binds_quantity_above_total_price \
    --default-unwind 6 --output-format terse
  cargo kani -Z unstable-options -p klong-rt "${features[@]}" \
    --harness checked_div_refines_integral_quotient --output-format terse --cbmc-args --z3
  echo "Verifying signed i$width dispatch into arbitrary precision"
  cargo kani -Z stubbing -p klong-rt "${features[@]}" \
    --features bigint --harness exact::proofs::apply_maps_checked_result \
    --harness routes_each_machine_outcome --harness promotion_preserves_widened_operands_and_operation \
    --output-format terse
done

for features in "" float32 int32 int32,float32; do
  cargo kani -Z stubbing -p klong-rt --no-default-features --features "$features" \
    --harness named_binding_calls_exact_operation --default-unwind 16 --output-format terse
done

for features in "" float32 int32 int32,float32 host,speed,diag; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness exact_call_result_survives_eval_context --default-unwind 5 --output-format terse
done

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
kani ../.github/verification/expression_eval.rs --default-unwind 24 --target-dir "$work" --output-format terse
kani ../.github/verification/exact_row_binding.rs \
  --harness symbolic_row_fields_reach_nested_exact_calls_or_preserve_slot_prefix \
  --default-unwind 12 --target-dir "$work/exact-row-binding" --output-format terse
for profile in portable speed; do
  flags='--edition=2021 --check-cfg=cfg(feature,values("speed","wide-args","ram-hot"))'
  if [[ $profile == speed ]]; then
    flags+=' --cfg feature="speed" --cfg feature="wide-args"'
  fi
  RUSTFLAGS="$flags" kani -Z unstable-options ../.github/verification/written_native_call.rs \
    --harness written_exact_call_routes_the_resolved_dyad_and_arguments \
    --target-dir "$work/written-native-$profile" --output-format terse \
    --cbmc-args --unwind 6 --unwindset memcmp.0:96
  RUSTFLAGS="$flags" kani -Z unstable-options -Z stubbing ../.github/verification/written_native_call.rs \
    --harness written_exact_call_rejects_named_shortcut_and_recycles_layers \
    --target-dir "$work/written-selection-$profile" --output-format terse \
    --cbmc-args --unwind 4 --unwindset memcmp.0:96
  runner_flags='--edition=2021 --check-cfg=cfg(feature,values("host","ram-hot"))'
  if [[ $profile == speed ]]; then runner_flags+=' --cfg feature="host"'; fi
  RUSTFLAGS="$runner_flags" kani -Z unstable-options ../.github/verification/run_native_arm.rs \
    --harness run_fn_observes_native_dyad_handoff --target-dir "$work/native-arm-$profile" \
    --output-format terse --cbmc-args --unwind 4 --unwindset memcmp.0:48
  resolver_flags='--edition=2021 --check-cfg=cfg(feature,values("host","speed","ram-hot","kgpy-only"))'
  if [[ $profile == speed ]]; then resolver_flags+=' --cfg feature="host" --cfg feature="speed"'; fi
  RUSTFLAGS="$resolver_flags" kani -Z unstable-options ../.github/verification/exact_resolver.rs \
    --harness exact_resolver_keeps_callback_and_argument_layer --target-dir "$work/exact-resolver-$profile" \
    --output-format terse --cbmc-args --unwind 4 --unwindset memcmp.0:48
done
RUSTFLAGS='--edition=2021 --check-cfg=cfg(feature,values("host"))' \
  kani ../.github/verification/operand_leaf.rs --default-unwind 24 \
  --target-dir "$work/operand-leaf" --output-format terse
RUSTFLAGS='--edition=2021 --cfg feature="host" --check-cfg=cfg(feature,values("host"))' \
  kani ../.github/verification/operand_leaf.rs --default-unwind 24 \
  --target-dir "$work/operand-leaf-host" --output-format terse
kani klong-core/src/interp/ready_apply.rs --default-unwind 12 \
  --target-dir "$work/named-ready-dispatch" --output-format terse
kani klong-core/src/interp/resident_resolve.rs --default-unwind 12 \
  --target-dir "$work/named-resident-resolution" --output-format terse
RUSTFLAGS='--edition=2021' kani klong-core/src/interp/body_call.rs --default-unwind 8 \
  --target-dir "$work/named-body-call" --output-format terse
RUSTFLAGS='--edition=2021 --check-cfg=cfg(feature,values("host","speed"))' \
  kani ../.github/verification/seeded_dispatch.rs --default-unwind 24 \
  --target-dir "$work/seeded-dispatch" --output-format terse
RUSTFLAGS='--edition=2021 --cfg feature="host" --cfg feature="speed" --check-cfg=cfg(feature,values("host","speed"))' \
  kani ../.github/verification/seeded_dispatch.rs --default-unwind 24 \
  --target-dir "$work/seeded-dispatch-host" --output-format terse
cargo kani -Z stubbing -p klong-core --no-default-features --features host,speed \
  --harness named_fold_verb_has_no_literal_body_fast_path \
  --harness named_verb_fast_fallback_preserves_two_ready_arguments \
  --harness named_body_exposes_two_parameter_ids_in_order \
  --harness named_step_sequence_evaluates_one_statement_in_installed_frame --default-unwind 8 --output-format terse
cargo kani -Z stubbing -p klong-core --no-default-features --features int32,float32,speed \
  --harness named_step_sequence_evaluates_one_statement_in_installed_frame --default-unwind 8 --output-format terse
cargo kani -Z stubbing -p klong-core --no-default-features --features host,speed \
  --harness ready_step_lookup_respects_visible_shadow_and_missing_binding \
  --harness missing_unqualified_step_fails_resolution_before_binding \
  --harness named_body_node_value_preserves_warm_cache_entry \
  --default-unwind 4 --output-format terse
cargo kani -Z stubbing -p klong-core --no-default-features --features host,speed \
  --harness named_body_node_value_keeps_identity_on_cache_fill_and_hit \
  --default-unwind 10 --output-format terse
RUSTFLAGS='--cfg klong_verify_fold --check-cfg=cfg(klong_verify_fold)' \
  kani -Z loop-contracts ../.github/verification/seeded_fold.rs \
  --target-dir "$work" --output-format terse


RUSTFLAGS='--check-cfg=cfg(feature,values("wide-args"))' \
  kani ../.github/verification/native_call.rs --harness native_dyad_propagates_and_releases_slots \
  --target-dir "$work/native-call" --output-format terse
RUSTFLAGS='--cfg feature="wide-args" --check-cfg=cfg(feature,values("wide-args"))' \
  kani -Z stubbing ../.github/verification/native_call.rs --harness wide_prefix_matches_collector \
  --harness wide_callback_consumes_its_extra_arguments \
  --target-dir "$work/native-call-wide" --output-format terse
