# Resident trade analytics with CompuTwin

Given price, size and symbol columns already in memory, how much does it cost to compute traded notional, volume-weighted average price (VWAP), and VWAP per symbol? The benchmark times native Klong and standalone Rust controls. The corresponding q queries on a table named `trade` are below. The results file records Klong and Rust timings only. [KX weighted sum](https://code.kx.com/q/ref/sum/#wsum) · [KX weighted average](https://code.kx.com/q/ref/avg/#wavg)

```q
exec size wsum price from trade
exec size wavg price from trade
select vwap:size wavg price by sym from trade
```

## Reproduce

The driver requires Python 3.10+, rustc, a release build of native kg, and a CompuTwin CLI supporting the v1 design manifest, SQLite model and target export. On an Apple Silicon Mac it reads the performance-cluster L2 capacity with sysctl, builds a partial model in a temporary directory, exports the component and sizes the sweep from its known capacity. Use the pinned Yosys shipped with or required by your CompuTwin build.

```sh
cargo build --locked --release --manifest-path native/Cargo.toml -p klong-cli
python3 examples/stocks/analytics/benchmark.py --computwin /path/to/computwin --output results.json
```

On a second host, use its own sealed model and select the cache that the benchmark worker is expected to use. The output records the component identity, queried capacity, model fingerprint, binary and source digests, repetition counts and individual batch means.

```sh
python3 examples/stocks/analytics/benchmark.py --model /path/to/host.graph \
    --owner path/to/worker --cache-component l2 --output second-host.json
```

## Experiment

The sizing hypothesis uses 24 bytes per trade for notional (two float64 input columns and a product temporary). The driver chooses sizes near 1/16, 1/4, 1 and 4 times the modeled cache capacity, plus 32 rows for call overhead. For grouped VWAP, symbol codes, indices and gathered columns add to the footprint. The cache fact describes a shared cluster cache. Core placement, cache misses and DRAM traffic were unobserved.

The interleaved and clustered layouts contain the same trades at each size. One cycles through 32 dense symbol codes, the other lays out all rows for each symbol contiguously. The skewed workload assigns every second block of 32 consecutive trades to symbol zero, giving it about 52% of the tape. It exercises uneven group lengths and short runs. Price varies in eighths and every trade has positive integer size. Both columns are stored as float64. A Python oracle accumulates integer notionals and quantities and checks the scalar results and all 32 group outputs exactly on these fixtures. The workload excludes nulls, empty groups, symbol interning and sorting cost.

Klong times the ordinary expressions, rebuilding group indices on every grouped query. A second timing reuses indices prepared once. Rust compares materialized and single-pass notional, single-pass VWAP, and two grouped scans. The first grouped scan updates a pair of accumulators indexed by symbol at every trade. The other accumulates a consecutive run in local variables before updating that symbol's totals. Both handle interleaved and clustered trades.

Each executable constructs resident columns before timing. Each operation calibrates batches to at least 5 ms and reports seven batch means by default. Engine and layout execution order alternate across the sweep. The scalar Rust reductions accumulate in row order. Klong uses pairwise float summation. The fixture makes the numerator and denominator exact in either order. A production optimization would also need to preserve the runtime's rounding behavior on other inputs.

## M2 Ultra baseline

The queried L2 capacity was 16 MiB. At the largest size, the two input columns and product temporary total about 64 MiB. Grouping benefited from contiguous symbol rows even with indices already prepared. The Klong result includes the cost of reading and gathering the selected prices and quantities. Times below are resident medians in milliseconds for 2,796,160 trades. [Full size sweep and samples](results/m2-ultra.json)

| Operation | Interleaved | Clustered |
|---|---:|---:|
| Klong notional | 1.37 | 1.40 |
| Klong VWAP | 1.85 | 1.87 |
| Klong VWAP by symbol, including grouping | 36.28 | 15.90 |
| Klong VWAP by symbol, indices ready | 21.11 | 8.96 |
| Rust grouped scan updating per-symbol totals each row | 2.01 | 9.82 |
| Rust grouped scan accumulating consecutive runs locally | 2.33 | 2.46 |

At 43,680 rows, clustering reduced the full grouped query from 0.323 to 0.275 ms. At 2,796,160 rows the reduction was 36.28 to 15.90 ms (2.28×). The controls give a reason to investigate a grouped reduction in the runtime. Updating the same indexed totals on every clustered row made the first Rust scan slower. Keeping the current run's totals in local variables recovered that time. The runs establish the effect of changing the implementation and input order. Hardware counters would help distinguish cache effects from instruction dependencies.

## Comparing two runtimes

Supply a release executable from before the change to run identical queries, in alternating executable order, at every size and layout. The `grouped` measurement includes index construction. The `grouped_cached_indices` measurement starts with the index already built. The `grouped_symbols` measurement repeats the full query with an interned symbol column. Constructing that column happens outside the timer.

```sh
python3 examples/stocks/analytics/benchmark.py --computwin /path/to/computwin \
    --baseline-kg /path/to/prior/kg --output comparison.json
```

The optimized runtime counts dense integer keys and closely spaced interned symbol IDs by run and builds equally populated groups directly as a packed index matrix. Unequal groups reserve their exact row counts. Gathering a verified consecutive range copies a slice of the source column. These changes apply to ordinary `=` and `@`, so both executables run the same Klong query and floating-point reduction.

For 262,144 keys divided evenly among four groups, the runtime's peak heap fell from 6,313,220 to 4,215,668 bytes. The input and the final index matrix each contain 2 MiB of int64 data. The regression runs the original expression under a 5 MiB heap limit. [Klong regression](../../../tests/v2/programs/group_vwap.kg)

```sh
kg -e 'keys::262144#[7 -2 4 1];groups::=keys;.mem()'
```


At 2,796,160 trades on the same M2 Ultra, the paired medians below include building the groups and computing all 32 VWAPs. The Klong query and inputs were identical between binaries. The timing excludes key construction and sorting. All 225 results across five input sizes, three distributions and the three executables matched the integer oracle. [Paired samples, model fingerprint and binary digests](results/m2-ultra-grouped.json)

| Key column | Tape order | Before (ms) | After (ms) | Speedup |
|---|---|---:|---:|---:|
| Interned symbols | Interleaved | 55.15 | 26.88 | 2.05× |
| Interned symbols | Clustered | 39.85 | 9.50 | 4.20× |
| Interned symbols | Skewed | 40.37 | 24.71 | 1.63× |
| Integer codes | Interleaved | 36.75 | 25.13 | 1.46× |
| Integer codes | Clustered | 15.25 | 7.38 | 2.07× |
| Integer codes | Skewed | 24.35 | 22.59 | 1.08× |

With integer group indices already prepared, the interleaved query still took 18.81 ms of the 25.13 ms full-query time in separate measurements. Gathering the price and size columns and reducing each group remain the main opportunity on this tape. At 32 trades both versions took about 0.02 ms for the full query. The largest relative gain came from data already grouped by symbol.

## Portfolio exposure from a hardware model

Pass one of the tiny standalone models directly to the CLI. Each describes the cache used in the benchmark placement. The M2 Ultra model supplies a 16 MiB unified L2 shared by four physical performance cores. The Milan model supplies a 96 MiB unified L3 shared by eight physical cores in one core complex. The M2 facts can be checked with `sysctl hw.perflevel0.l2cachesize hw.perflevel0.cpusperl2`. On Milan use the level, type, size and shared CPU list under Linux CPU cache sysfs and the physical core IDs. [M2 Ultra](models/m2-ultra.kg) · [Milan](models/milan.kg)

```sh
kg --system-config examples/stocks/analytics/models/m2-ultra.kg --stats native/scripts/bench_exposure.kg 524288
python3 -m examples.stocks.analytics.calibrate_dot compare --kg native/target/release/kg \
    --target examples/stocks/analytics/models/m2-ultra.kg --output-dir comparison
```

The model is sufficient for deployment. The optional comparison measures the runtime against the default scheduler at the same resource budget across four fresh processes per setting. It checks each result against both a materialized Klong sum and an independent periodic reference. Raw trials are in `samples.json`.

For an existing partial CompuTwin model, `extract` reads the exact component's capacity and snapshot. The current finance models record the capacity. Supply the observed level, kind, scope and physical core count when exporting their records.

```sh
python3 -m examples.stocks.analytics.calibrate_dot extract --model /path/to/host.graph \
    --owner host --cache-component performance_cluster_l2 --cache-level 2 --cache-kind unified \
    --cache-scope performance_cluster --shared-cores 4 --output host.kg
```

### Facts-only comparison

The same portfolio expression ran on both machines with the input vectors resident. Times are warm medians from four processes per setting with nine timing batches each. Milan ran on eight physical cores sharing one L3. macOS managed placement on the M2 Ultra.

| Host | Pairs | Default → model workers | Default → model time |
|---|---:|---:|---:|
| M2 Ultra | 262,144 | 1 → 4 | 51.8 → 33.7 µs |
| Milan | 262,144 | 1 → 4 | 58.8 → 24.5 µs |
| M2 Ultra | 524,288 | 8 → 4 | 75.8 → 47.8 µs |
| Milan | 524,288 | 8 → 8 | 32.2 → 32.2 µs |

At 2,097,152 pairs the model and default both chose eight workers on both machines. Warm times were 310.3 and 312.7 µs on the M2, and 92.7 and 94.0 µs on Milan, for default and model respectively. The policy estimates useful parallelism. It has no timing samples from the running application and makes no guarantee that its width is optimal.

### Earlier exact-size calibration experiment

The same Klong exposure program ran on an M2 Ultra using the 16 MiB performance-cluster L2 model, and on an EPYC 7773X using its 96 MiB L3 model. Milan used eight physical cores in one cache domain. macOS handled thread placement on the M2. At 262,144 positions both machines returned exactly `-1128840.1875`. The table reports held-out warm medians over four fresh processes per configuration, each timing nine batches.

| Host | Positions | Default workers → calibrated | Default → calibrated |
|---|---:|---:|---:|
| M2 Ultra | 262,144 | 1 → 4 | 53.8 → 34.6 µs |
| Milan | 262,144 | 1 → 8 | 58.8 → 22.7 µs |
| M2 Ultra | 524,288 | 8 → 4 | 74.2 → 51.3 µs |
| Milan | 524,288 | 8 → 8 | 32.3 → 32.4 µs |

A second calibration using only the portable target reproduced every worker choice on both hosts. In the original JSON format, the target files occupied 157 bytes on M2 and 158 bytes on Milan. The corresponding dot-only profiles occupied 400 and 545 bytes. At 262,144 positions the repeat measured 55.7 → 37.5 µs on M2 and 61.2 → 23.3 µs on Milan.

For a separate process running only `kg -e 1`, loading and checking the profile increased median wall time from 13.7 to 48.8 ms on M2 and from 1.6 to 8.3 ms on Milan. A long-lived process pays this once. These measurements cover repeated resident CPU queries under the specified placement.
