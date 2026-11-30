#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../native"

for features in "" float32 int32 int32,float32; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness bind_two_named_step_arguments --harness release_of_two_argument_frame_restores_shadow_counts \
    --harness frame_range_preserves_all_fitting_bounds --harness two_frame_local_lookup_matches_visibility \
    --default-unwind 8 --output-format terse
done

for features in "" host,speed; do
  cargo kani -Z stubbing -p klong-core --no-default-features --features "$features" \
    --harness named_frame_lookup_retains_registered_native_identity --default-unwind 5 --output-format terse
done
