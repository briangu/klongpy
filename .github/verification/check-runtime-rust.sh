#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../native"

cargo kani -p klong-core --no-default-features --features std \
  --harness evaluation_scope_restores_owned_state_on_return --default-unwind 8 --output-format terse

cargo kani -p klong-core --no-default-features \
  --harness symbol_id_matches_index_below_link_sentinel \
  --harness qualified_name_metadata_round_trips --default-unwind 7 --output-format terse

cargo kani -p klong-core --no-default-features \
  --harness packed_pair_row_bounds --default-unwind 6 --output-format terse

# This conversion always works in binary64, including on the float32 profile.
cargo kani -p klong-core --no-default-features \
  --harness ieee_fields_classify_exact_signed_integer --default-unwind 4 --output-format terse
for features in "" int32 int32,float32 float32; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness equal_machine_and_real_keys_share_hash --harness nan_has_no_integer_classification \
    --default-unwind 4 --output-format terse
done
for features in "" float32 int32 int32,float32; do
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness collect_two_machine_arguments_in_order --harness grade_compares_integer_to_exact_real \
    --default-unwind 5 --output-format terse
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness registered_native_dyad_survives_global_lookup --default-unwind 4 --output-format terse
done
for features in "" int32; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness normalized_index_is_in_bounds --default-unwind 5 --output-format terse
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness packed_history_field_survives_registered_at \
    --harness generic_history_field_survives_registered_at --default-unwind 4 --output-format terse
done
for features in "" float32 int32 int32,float32; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness integer_pair_field_lookup --harness list_of_trade_rows_retains_both_fields \
    --default-unwind 6 --output-format terse
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness at_dispatch_routes_packed_integer_field_to_index --default-unwind 6 --output-format terse
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness copied_packed_integer_pair_retains_fields --harness packed_notional_row_retains_both_fields \
    --default-unwind 6 --output-format terse
done
for features in speed speed,float32 speed,int32 speed,int32,float32; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness integer_pair_field_lookup --default-unwind 5 --output-format terse
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness packed_float_gather_preserves_selected_bits --default-unwind 7 --output-format terse
done
cargo kani -Z stubbing -p klong-core --no-default-features --features speed,host \
  --harness at_dispatch_routes_packed_integer_field_to_index --default-unwind 6 --output-format terse
for features in tables tables,int32; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness colliding_composite_keys_reject_only_equal_rows \
    --harness indexed_update_replaces_matching_row_or_appends \
    --harness probe_key_index_matches_linear_lookup_under_collisions --default-unwind 6 --output-format terse
done
for features in speed speed,int32; do
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness scalar_integer_arithmetic --harness scalar_integer_order \
    --harness signed_quotient_and_remainder_boundaries --default-unwind 4 --output-format terse
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness dense_integer_span_three_keys --default-unwind 26 --output-format terse
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness dense_integer_slot_exact_in_valid_span --harness dense_run_update_keeps_first_seen_order \
    --harness dense_row_update_writes_only_the_reserved_slot --default-unwind 6 --output-format terse
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness dispatches_signed_division --default-unwind 4 --output-format terse
  cargo kani -Z unstable-options -p klong-core --no-default-features --features "$features" \
    --harness wrapping_division_and_remainder --output-format terse --cbmc-args --z3
done
for features in bigint bigint,float32 bigint,int32 bigint,int32,float32; do
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness normalize_signed_i128 --harness ratio_encodes_exact_scaled_significand \
    --harness ratio_spacing_matches_minimum_unit_grid --default-unwind 6 --output-format terse
done
for features in speed speed,float32; do
  cargo kani -p klong-core --no-default-features --features "$features" \
    --harness reduce::proofs:: --default-unwind 12 --output-format terse
done
python3 ../.github/verification/check-dot-scheduling.py
cargo kani -p klong-host --no-default-features --features binary-files \
  --harness binary_files::proofs --default-unwind 4 --output-format terse
cargo kani -p klong-host --no-default-features --features binary-files \
  --harness journal_metadata_delivers_all_28_octets_to_checksum --default-unwind 30 --output-format terse
cargo kani -p klong-host --no-default-features --features binary-files \
  --harness journal_payload_chunks_follow_column_wire_order --default-unwind 6 --output-format terse
cargo kani -p klong-host --no-default-features --features binary-files \
  --harness portable_crc_octet_matches_bit_oracle --harness portable_crc_short_update_matches_bit_oracle \
  --default-unwind 10 --output-format terse
for features in "" int32; do
  cargo kani -Z stubbing -p klong-ipc --no-default-features --features "$features" \
    --harness signed_long_atom_keeps_wire_value_or_reports_range \
    --harness signed_long_vector_keeps_both_wire_values_or_reports_range \
    --harness integer_atom_writes_machine_tag_and_little_endian_bytes \
    --default-unwind 4 --output-format terse
done
cargo kani -p klong-ipc --no-default-features \
  --harness session::response_proofs:: --output-format terse
