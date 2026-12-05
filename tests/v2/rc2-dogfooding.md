# Using kg to develop kg — RC2 notes

Record friction encountered while doing real development work in `kg`. Include the command or small program, the observed result, any workaround, and a check that would demonstrate an improvement. Update an existing entry when it recurs or gets fixed. The open entries are candidates for RC2.

## Loading the standard library through the debug C console

With `cargo test --workspace`, the unoptimized C console hit its native stack budget while `.l("nstat");nstat.mu([1 2 3 4])` loaded `math`. An isolated `klong-ffi` test passed at the same 256 KiB task stack. In the workspace build, forced inlining reserved a fresh evaluator's temporaries for each operand evaluation inside its caller. Keeping that evaluator out of line in standard-library builds with debug assertions reduced the ARM64 adverb frame from 5,584 to 2,176 bytes, with a separate 736-byte evaluator frame. The workspace C console now gives 2.5 at its original budget, and its runaway recursion still raises a range error. Optimized and bare-metal builds keep the existing inlining. [C console transcript test](../../native/klong-ffi/tests/host.c)

## Matching machine integers in generated C

Native `kg` returned 0 for `100000~100001`, but `kg compile c` emitted a float conversion and tolerant match for `.entry("im";"int int -> int")` on `im::{x~y}`. The rebuilt compiler emits integer equality, and the same generated C now returns 0. The differential regression also checks adjacent values at both signed bounds across all four integer and floating-width combinations.

The same probe separated two specified profile differences. It binds `nan::0.0*(1e308*1e308)`. Native `kg` returns 1000.0 for `1000.0|nan` and `1000.0&nan`, while generated C propagates NaN. On `[1.0 -1e30 1e30 1e-30]`, native packed `+/` gives 1.0 and generated C gives approximately `1e-30`. An explicit `{x+y}/` gives approximately `1e-30` in both. The tests assert each outcome separately. [Static profile](../../docs/static-profile.md) · [Differential tests](../static/test_differential.py)

The Rust IR comparison also expected `_x` with `1e30` and `-1e30` in an array to match the interpreter under an `int[4]` result declaration. Native `kg` floors those values to exact promoted integers, so an array with those cells cannot satisfy that declaration. The agreement fixture now checks representable values up to the signed limits, and separate tests check static saturation, native promotion, and the native range error for nonfinite inputs.

## Dividing promoted integers near zero

On a binary64 build, strict `kg` originally printed 0 for `0<((1+2^100)%(2^1175))`. The exact ratio is just above the midpoint between zero and the smallest subnormal. The same program now prints 1. Division rounds once at the build's floating precision, and a negative quotient that rounds to zero keeps its sign. The Klong fixture checks the midpoint and a ratio just above it using the exponent for each width. [Klong regression](programs/aoc_exact.kg) · [Desktop oracle](test_exact_contract.py)

The full fixture initially stopped on the narrow build when a 64-bit wrap expectation supplied operands that were already promoted on an int32 build. The promotion cases now use signed limits from `.ver()`, and the ordinary multiplication checks the known wrap result at each width. The full fixture passes at strict level 2 on both the default and int32/float32 bigint builds.

## Preserving qualified names in modules

A small strict `kg` program assigned `metadataDict.nested.value::23` in a classic module and read the value back. It printed 23 before and after rebuilding. The width bug required a separate Rust regression using the real qualified metadata API with a synthetic high base ID. The old table dropped the high eight bits of the base and let them change the key count. **Fixed** by storing the full base ID and the key count separately. The language suite keeps the module read and write check, and the metadata regression exercises the ID boundary without building a large symbol table. [Klong regression](programs/test_language.kg) · [Metadata checks](../../native/klong-core/src/sym.rs)

## Keeping deferred evaluation errors with their interpreter

Two native host interpreters lost a pending memory error when the second interpreter began evaluating. The first also inherited the second interpreter's nesting limit. Both failures reproduced with synchronized Rust threads. A first thread-local implementation also lost the pending error when a callback lent the suspended interpreter to another thread. **Fixed** by giving each hosted interpreter its own state and selecting it separately on each thread. The strict language suite passed on `kg` before and after rebuilding, including nested `.l` calls. Python callback regressions cover switching into another interpreter and reentering a suspended interpreter from a worker before returning to the caller. [Rust regression](../../native/klong-core/tests/deferred_eval.rs) · [Python regressions](../test_reentrant_interpreters.py)

## Calling board hooks from a loaded management module

An exported function calling `.E("node")` read its file module's private `node` rather than the program global. A strict native program printed `"private"` before the fix and `"global"` afterwards. `.E` now suspends the private module along with the caller's frames. The language suite checks global reads and writes, ordinary private reads and restoration after an error. `mgmt.reset` and `mgmt.power` also used Atom to reject non-dictionaries. Atom returns 1 for a dictionary, so that guard rejected real hooks. The library now uses Find and rejects position lists. The strict CLI returns the missing-hook diagnostic before a hook exists and calls a populated hook. The native cluster test checks both hooks, their effects and an invalid `node` binding. [Language regression](programs/test_language.kg) · [Management regression](../test_native_mgmt.py)

## Reading comments in evaluated expressions

A two-line evaluated list with a comment before its closing bracket read the bracket as a string at strict level 0. A repeated non-ASCII `.comment` terminator left the second marker in the expression. Fixed in the native parser. The same Klong program now prints `[1]` and `42` after rebuilding `kg`. The conformance cases exercise the list and the repeated marker, and strict-level-1 conformance checks that separate list elements require semicolons. [List syntax](../../conformance/cases/12-syntax.cases) [Comment markers](../../conformance/cases/10-lexical.cases) [Strict separators](../../conformance/cases/95-strict1.cases)

## Summing negative zero and catching a dictionary error on a hosted provider

Native `kg` printed `-0.0` for `+/[-0.0 -0.0]` and reported a range error when inserting NaN as a dictionary key. The CPU tensor provider originally printed `0.0` and reported the insertion as an internal error. The same program now prints `-0.0` and reads `"range"` from the error returned by `.try` on both hosts. The CPU check also verified that each input contributes a unit gradient to a short floating sum. Reductions over more than eight inputs continue to use the provider's vectorized sum. [Adverb conformance](../../conformance/cases/50-adverbs.cases) [Dictionary regression](../test_runtime_audit.py)

## Reading across input chunks and formatting within the CLI heap limit

`.r` originally returned the 255-character prefix of a 5,001-character quoted string on a file channel. The reader now waits for the closing quote and can distinguish a closing quote from a doubled quote split across chunks. The parser now applies its depth budget when successive newline adverbs wrap the left operand. A short continuation still returns 6, and Index-in-Depth on a dyad returns 7 through both the native and hosted paths. The CLI now keeps the heap limit active during result formatting, and the checked formatter stops walking a shared value as soon as its output allocation fails. [Runtime regressions](../test_runtime_audit.py)


## Replacing a live SQL staging table during durable ingestion

The first ticker-plant prototype opened a new in-memory database and attached the same RDB file whenever the batch length changed. A three-row batch followed by a single-row batch was visible in SQL before the head was killed. Reopening the file recovered zero rows on one run. Explicitly detaching the file before replacing the connection passed the crash test, but alternating batch sizes repeatedly reopened the database. The example now keeps one connection and stages incoming columns in reusable tables of different widths. The restart test kills the head during a failed handoff and kills the HDB after its commit. Another test injects a null into the second chunk of a large batch and verifies that the first chunk rolls back. [Regression tests](test_tickerplant.py)

## Alveo U250 strategy replay

On November 27, 2026, desktop `kg` generated 1,024 parameter triples and compiled the strategy to reference C. The [Klong sweep](../../examples/hardware/crossover_sweep.kg) ran the same ten million ticks for each set on 32 physical lanes. Each of three runs matched the C output byte for byte. Desktop `kg` accepts script arguments in `.a`. The card binding runs in `kgpy`, whose file-mode CLI accepts only the script name. The example sets its input paths in the session before loading the script. [Commands and timings](../../docs/hardware.md#reusing-one-history-across-1024-strategies)

Running the CLI build-status test with a real build host configured exposed an environment-dependent assertion. Its unconfigured-host case now removes the inherited setting for the subprocess. The CLI case passed with the real host set, and the 20 physical-board tests passed.

The 64-lane synthesis report originally attributed 192 output words to every tick. Inspecting the generated kernel and Vitis loop reports showed a single summary write per replay and one input tick per cycle per lane. The synthesis reporter now distinguishes the per-tick loops from initialization and the final write. The two-word trade-bar input reports two cycles per trade.

## Reading a Parquet tape from Klong

Originally `t::.table("trades.parquet")` raised a type error requiring column definitions. Fixed for the built-in desktop table constructor. The [Parquet regression](programs/parquet_table.kg) reads named columns, computes VWAP by symbol in Klong, checks caching and file replacement, and tries writes through an alias. The same program runs on both desktop hosts.

## Dot product under a heap limit

Two resident float64 vectors of length 131,072 fit in a 2,304 KiB Klong heap. Computing `+/a*b` used to fail at the multiplication when it tried to allocate another MiB. Fixed for equal-length packed float vectors in the native speed build. Run `native/target/release/kg --heap-limit 2304K tests/v2/programs/dot_product.kg`. The [Klong regression](programs/dot_product.kg) also checks evaluation order and the materialized-product result across reduction boundaries. [Timings and worker experiment](../../docs/performance.md#dot-product-and-memory-bandwidth)

The [worker-boundary regression](programs/dot_threads.kg) compares JSON digits against the materialized sum across the serial and parallel cutoffs. It runs with thread caps of one, three and eight. An early eight-worker policy took 65.5 µs for 262,144 pairs on the M2 Ultra, where serial took 52.7 µs. Requiring enough input for the whole configured pool keeps this size serial on eight-core allocations. [Measurements](../../docs/performance.md#size-dependent-threading-in-standalone-kg)

## Grouped VWAP under a heap limit

Grouping 262,144 trades evenly across four integer symbol codes raised a memory error at `groups::=keys` under `--heap-limit 5242880`. The input and its packed index matrix occupy 2 MiB each. The old runtime also retained the individual index vectors while packing the matrix. Fixed on the desktop speed path. The same [Klong reproducer](programs/group_vwap.kg) now passes under that limit, then checks group order, unequal group lengths, cancellation-sensitive VWAPs, and zero total weight. Grouping real symbols also packed a second copy of the indices. The [symbol regression](programs/group_symbol_memory.kg) now passes under 7 MiB and checks that a symbol and string with the same spelling form separate groups.

## Timing reductions under strict level 2

The [trade analytics driver](../../examples/stocks/analytics/reductions.kg) passes operations through a strict-level-2 timing helper. An initial calibration loop used a predicate and body that closed over local bindings and mentioned no argument. The loop passed one argument and raised an arity error. Referencing `x` in each callback fixed the driver. Running `native/target/release/kg --strict 2 examples/stocks/analytics/reductions.kg 32 1 interleaved` exercises the loop and prints timing records for the benchmark driver to check.

## Open

### Passing a benchmark operation through a helper

`call(f)::{f()};forward(f)::{call(f)};forward({[1 2]+[3 4]})` tried to call the already computed list. The diagnostic identified the list and suggested indexing it. The NumPy benchmark passes a one-argument function instead. With `call(f)::{f(0)};forward(f)::{call(f)};forward({x;[1 2]+[3 4]})` the same path returns `[4 6]`. An example explaining when a reference to a zero-argument function evaluates would help when writing timing and callback helpers.

### Passing file arguments to both desktop commands

While porting the weather example, `kg args.kg sample.txt` put the arguments in `.a`, and `kgpy args.kg -- sample.txt` put them in `.os.argv`. With a file containing only `.p(.a)`, hosted execution printed the unbound symbol `.a` in default mode and reported a name error at strict level 2. Comparing the value to `:undefined` therefore missed the absent binding. The weather example tests whether a guarded read of `.a` returned a list and uses `.os.argv` on the hosted path. The RC2 check is whether a single file-arguments variable works in a script on both hosts, including under strict mode.

### Checking a numeric threshold in a generated program

While measuring batched SQL publication after the RC1 source freeze, an agent wrote `full(n)::{n>=2048}`. `kg lint` returned zero errors and zero warnings. Calling `full(2048)` failed with `=: group needs a list`. The AST showed the actual interpretation as a greater-than comparison whose right operand groups the integer literal. In Klong, `full(n)::{~n<2048}` expresses this threshold. Checking 2047, 2048 and 2049 returns 0, 1 and 1. Fixed in RC2. Lint warning W024 now points at the adjacent operators and suggests the inclusive comparison.

The [CLI regression tests](test_cli_automation.py) check the diagnostic on both hosts and exercise the corrected predicate immediately below, at, and above the threshold. The control also checks that intentional grouping of a list stays lint-clean.

### Identifying a locally rebuilt executable

On 2026-11-19 two macOS arm64 desktop executables reported the same `kg --version` and identical `kg --capabilities` JSON. Both said `2.0.0-rc.1`. One failed the rollback regression below and the other passed. When running workers from the same dirty checkout, the repository revision alone could not tell us which binary a report used.

Acceptance JUnit reports now record the SHA-256 of the selected `kg` command and the extension loaded by the test interpreter. The same CLI tests produced different command digests for two builds that both reported `2.0.0-rc.1`, and the same digest for their shared Python extension. When using a wrapper or an external `kgpy` environment, also record the binary and extension it actually launches.

We also saw a Python-hosted test start in the checkout and launch a child from a temporary directory. The child imported an older installed copy of `klongpy` and emitted a different diagnostic. Running `python -c 'import klongpy; print(klongpy.__file__)'` from both directories exposed the mismatch. An editable install or an explicit checkout `PYTHONPATH` gave the child the intended Python code.

On the same Mac, a worker tried `cargo build --release --manifest-path native/klong-py/Cargo.toml` from the repo root to rebuild the comparison host. Linking failed with unresolved Python symbols. Running `(cd native/klong-py && cargo build --release)` picked up the crate-local Cargo configuration and succeeded. Keep the working directory in copyable build commands and check them from a fresh shell.

### Building both desktop commands on a fresh worker

On a six-CPU Linux worker, we built `klong-cli` and then `native/klong-py` with the same absolute `CARGO_TARGET_DIR`. Each Cargo workspace built 305 DuckDB C++ objects in its own output directory. This made a small test-runner correction expensive to verify. On the replacement worker we set `CXX="ccache g++"` and used the same writable `CCACHE_DIR` for both builds. The CLI build took 7 minutes 16 seconds. The extension built in 42 seconds and `ccache -s` confirmed it reused all 305 objects. For RC2, document a tested cold-build command for the pair and how agents can reuse the C++ compilation between them.

### Running a file of named regression cases

On 2026-11-19, `kg tests/v2/programs/sql_cases.kg` exited successfully with empty stdout. The file defines functions. The Python harness discovers and invokes each one. For a direct red/green cycle I had to find the case name and invoke it explicitly from the repo root.

```sh
kg -e '.l("tests/v2/programs/sql_cases.kg");caseRollbackWithUnreadableView()'
```

The old binary stopped at `d("ROLLBACK")` with a type error. The fixed binary printed `1`. For RC2, give contributors an obvious command to run the whole case file with native `kg`, identify the cases that ran, and return a failing exit status when an assertion fails.

### Reading the heap limit after an allocation is refused

While checking that a rejected batch leaves its table intact on 2026-11-19, we ran this with both the desktop and table-only binaries.

```sh
kg --heap-limit 72K --stats -e 't::.table(:{;"sym";,:start;"n";,7});b::1024#,[;:next;17];r::.try({.insert(t;b)};[]);[;r@0;#t;+/t@"n"]'
```

Both printed `[0 1 7]`, confirming failure with the original row intact. The heap summary on stderr included `limit 0, refused 1`. We had to retain the command to know the configured budget. The RC2 check is that the diagnostic identifies the 72 KiB user budget alongside the refusal count.

### Inspecting invisible characters in a returned string

On 2026-11-19 we needed to distinguish embedded NUL from truncation in a SQL result. In `kg -e 'd::.db(:{});d("SELECT concat(chr(97),chr(0),chr(98))")'`, the displayed string contains a literal zero byte between `a` and `b`. A terminal makes that byte easy to miss. Piping the output through `od -An -tx1` showed `22 61 00 62 22 0a`. In a Klong script, `.p(.json(value))` makes the NUL visible as `\u0000`. For RC2, document how to inspect such values from the CLI and verify the example with a three-byte string.

We hit a similar display ambiguity when debugging IPC. A vector containing `1 2 3` still showed the expected numbers after a 32-bit vector had been widened to 64 bits. Asking the receiving q process for its type exposed the change from type 6 to type 7. Use the live peer check when the wire representation matters. [Vector round-trip regression](../test_ipc_peachq.py)

An empty q table exposed a related trap in the Python test harness. The table ``([]a:`long$();b:`symbol$())`` has zero rows and two columns. The default Python mapping reports two from `len()`; the optional pandas-backed table reports zero. The same test therefore gave different answers depending on which adapter was loaded. Check the ordered column names and the number of rows separately when verifying a table round-trip.

### Multiple agents testing on one machine

On 2026-11-19 we ran the legacy NumPy, Torch CPU, and custom-provider suites concurrently on one Mac. The simulated FPGA build tests reported another vendor build in progress, and a management test reported its TCP address was already in use. All seven build-flow cases and the management fan-out passed in serial replay with their original assertions. The FPGA fixture now supplies the process list of its simulated build machine. A separate regression exercises refusal when that list contains a vendor tool. Four concurrent copies of the entire 18-test module passed after the fixture waited for the actual lock and the status command read the finish marker after checking the PID. The latter fixes a real race where a successful build could briefly report `stopped`.

Sharing the machine also complicated the live feed benchmark. On one run the as-of client started its request 169 ms late at p99. A runtime query profile cannot account for time before the request starts. The benchmark now records the pre-request delay and round-trip p99 alongside the end-to-end latency used for acceptance. Use a quiet host for RC2 performance evidence. [Performance test](test_performance.py)

We reran the unchanged test in a six-CPU Linux pod on an AMD EPYC 7773X with PeachQ 0.92. All 20 reference cases passed. A second run of the performance case, scheduled before the first run, also passed. Across the three paired trials in each run, the median `kg`/PeachQ ingestion ratios were 1.665 and 1.664. The corresponding end-to-end p99 ratios were 0.923 and 0.869 for latest price, and 0.890 and 0.946 for as-of bid. Native `kg` computed the medians from the individual trial reports with `nstat.M(kgSamples%qSamples)`. The Linux executable's SHA-256 was `f22de863361f8993253b7e8b08f4940da9c7c27585e01c17180f3a7d6541d166`.

### Running the Python-hosted feed on Linux

In the same pod, `pytest tests/v2/test_performance.py::test_tick_service_under_load` measured 14 ms worst ingest lag for `kg` and 228 ms for `kgpy` with default CPU placement. The acceptance limit is 100 ms. Additional hosted runs reproduced the backlog. The late requests accumulated over the feed. Per-request timings and cgroup counters showed no CPU quota throttling during the three instrumented runs.

On the earlier build we prefixed the server commands with `taskset -c 8` and left the client free to run on other CPUs. The original two workload tests and the three-pair reference comparison passed with that placement. Worst ingest lag was 6.7 ms for `kg` and 8.5 ms for `kgpy`. A separate hosted run on CPU 16 gave 9.1 ms.

The later build with dictionary-backed pages for repeated text in live SQL scans passed three consecutive runs at default CPU placement. Worst ingest lag was 20.23, 17.28 and 10.71 ms for `kg`, and 24.28, 23.95 and 33.62 ms for `kgpy`. The highest query p99 across both commands was 27.30 ms. The same build passed all 20 live PeachQ reference tests. We verified the new scan directly with `kg -e '.l("tests/v2/programs/sql_cases.kg");caseLiveTextPages()'`, which returned `1`, and recorded both binaries' SHA-256 hashes alongside the reports.

For the relative PeachQ comparison, we timed both query bodies with `.now()` in a private copy of `stream.kg`. In three unrestricted trials the first last-price query ran for 10.24–11.51 ms before the as-of body could start. The as-of body took another 9.90–10.69 ms. Recording only aggregate client percentiles had obscured this ordering. The original scheduled p99 criterion and unrestricted result remain in the [performance measurements](../../docs/performance.md#streaming-tables-and-queries).

An earlier Linux rebuild had extracted changed Rust files from a tar archive with source modification times older than the cached Cargo build. Cargo reused an old artifact. We refreshed the changed files' timestamps before rebuilding the CLI and extension, and checked that both SHA-256 hashes differed from their baselines before collecting results. Use a fresh Cargo target directory for an independent release build when practical. When testing an overlay with a reused target directory, check the source timestamps, run the new regression against the built command and record the artifact hashes.

### Emitting one JSON record from `kg`

While checking benchmark maxima with RC2, `kg -e '.p(.json(:{;"max";|/[1 2 3]}))'` emitted two lines. The first was the JSON record printed by `.p` and the second was the REPL representation of the expression's return value. I put the same expression in a file and ran `kg result.kg`. That produced only `{"max":3}` and an independent JSON parser read it successfully. Use script mode for machine-readable stdout.

### Building the simulator for the executable docs

An RC2 build of `klong-sim` on its own changed the expected source spans in the console transcripts and silently accepted the fourth argument to `.param("n";"int";1;2)`. The diagnostic feature restored the spans. The wide-argument feature let `.param` see all four arguments and return the required `arity` error. The workspace build enables both through its desktop targets. The equivalent simulator-only command is `cargo build --locked --release --manifest-path native/Cargo.toml -p klong-sim --features klong-console/diag,klong-core/wide-args`. [Serial console build instructions](../../docs/native/console.md)

### A named parameter with the spelling `x`

While writing a Linux latency probe, `kg -e 'foo(x)::{x};foo(1)'` reported an undefined function at the call. Running the same expression with `--strict 1` located the definition and explained the reserved parameter names. Both `foo(a)::{a};foo(1)` and `foo::{x};foo(1)` return 1. Fixed in RC2. At every strict level the parser now points to the reserved name in the malformed definition. [Named parameter rules](../../docs/language-additions.md#named-parameters)

If the function already exists, the same mistake can return a plausible answer. In a file containing `bump(n)::{n+1};bump(x)::{x+10};.p(bump(1))`, both commands printed 2 and exited successfully at level 0. Only `kgpy` printed the warning that the second definition had been ignored. After the fix, both hosts stop with a syntax error on the second definition at levels 0, 1 and 2. The regression checks that the final print never runs. [CLI regression](test_cli_automation.py)

### Checking the Pico version after a flash

On November 20 the bench supervisor verified the RC1 flash on node 2, but `klong_bench.py status` still showed its earlier `0.0.1` greeting. The firmware answered `2.0.0-rc.1` when asked directly. After a flash, use `python3 native/tools/klong_bench.py --host HOST eval --node 2 '.ver()?"version"'` and keep the supervisor's readback receipt to identify the exact image. The bridge caches the greeting between polls.

## Fixed in the working tree

### Summing a resident float matrix within a heap budget

Running `kg --heap-limit 3328K tests/v2/programs/float_reductions.kg` originally failed at the column sum of a 2 × 131,072 float64 matrix. The two input rows occupy 2 MiB, and the result requires 1 MiB. The runtime copied the rows into intermediate vectors. The same [reproducer](programs/float_reductions.kg) now prints `PASS float reductions` under that budget. It also checks the order of additions using cancellation-sensitive rows.

### Finding a standard library function by what it does

Looking up the median previously required reading the library source. The [Klong reproducer](programs/help_median.kg) now prints `nstat.M(D)` and an example. From the shell, `kg help median` and `kgpy help median` find the same entry without loading a project. Running the advertised expression returns `3` on both hosts. [CLI regression](test_cli_automation.py)

### Retaining private state through a projection

A projection returned by `tiny.make(10)` formerly lost its private helper when the caller rebound `tiny`. The module now stays available through the projection, including when the caller loaded it into a local variable. Repeated calls to a private counter return 13 and 14. Releasing the last handle and loading the module again resets the count. On a constrained heap, the runtime can defer collecting a module until space is available. [Desktop and heap-limit regressions](test_language_regressions.py)

### Recovering from a failed multi-name binding

At strict level 2, `a::42;f()::{0;[a b]::[8 9]};r::.try(f;[]);[;r@0;a]` previously gave `[0 8]`. It now gives `[0 42]`. Importing a valid export followed by an invalid binding name likewise restores the original value. Interpreter-owned local names, globals and dictionary fields retain their previous values when a binding fails. Writes to externally owned fields begin after local validation. If an external service rejects a later write, the service determines the outcome of its earlier writes. [Desktop binding regressions](test_language_regressions.py)

### Loading assertions from a script

Both desktop commands load `.l("checks")` at strict level 2. `checks.require(1;"range";"bad width")` returns 1, and a zero condition raises the supplied error kind and message. [Language program](programs/test_language.kg)

### Reading verified trades from a damaged WAL

The head's replay interface reported checksum failures, but opening a journal for replay could also truncate an incomplete tail. We needed to inspect an offline copy and recover its intact batches. The [Klong scan fixture](programs/tickerplant_scan.kg) initially failed at `.tickerwal` with `expected [directory day first-sequence]`. With the rebuilt runtime it streams the valid prefix and reports its ending byte offset and next sequence. The recovery tests compare the damaged file byte for byte after scanning and reconstruct the original WAL from the verified prefix and the publisher's feed.

### Interpreting the benchmark clock

While timing table corrections, the engine benchmark described `.pc()` as CPU time. Starting the clock before reading from a named pipe and delaying its writer by 250 ms produced 253 ms in `kg` and 252 ms in `kgpy` on the M2 Ultra. Both include time spent waiting. The benchmark instructions and performance guide now identify the desktop clock as monotonic elapsed time.

- **Importing variadic Python functions.** A `.kg` script run with `kgpy` on CPython 3.14 got `0.0` from both `.pyc("hypot";[3 4];:{})` and `hypot(3;4)` after `.pyf("math";"hypot")`. Python now exposes the function's variadic parameter as `*coordinates`. The importer checks the parameter kind, and both calls return `5.0`. [Variadic import regression](../test_webc_kvs_db_pyc.py)
- **Reopening a database after a hosted session ends.** On 2026-11-19 six discarded Python sessions survived garbage collection. A separate `kg` process could reopen a DuckDB writer’s file only after its Python process exited or explicitly cleared the last database binding. On the fixed bridge, an escaped Klong function still reads the table after its interpreter variable is dropped. After the final handle is released, a native child opens the file and reads `42`. The shared-value tests also cover callbacks installed after transfer, Python finalizers, and an unrelated interpreter blocked in a callback. [Database reproducer](test_storage.py) · [Shared-value tests](test_host_lifetime.py)
- **Parking shared host values and reading metadata.** Three groups of 96 short-lived consumers imported a dictionary while its source waited in a Python callback. The consumer weak references cleared, and parking released their pending Python references, but 288 numeric group entries survived after the source was dropped. The bridge now removes those entries once it has assigned pending references to the correct group for publication. On Apple Arm64, symbol membership and warning retrieval also rebuilt unchanged roots. Giving those two calls a scope that preserves active-interpreter tracking without marking roots dirty lowered CPU time for a predecoded 256-row ingest batch by about 7% in the local probe. [Ownership tests](../../native/klong-py/src/graph.rs) · [Feed workload](test_performance.py)
- **Loading sibling modules on Windows.** An installed `kg` and `kgpy` tested under Wine each failed a small `.kg` script whose module loaded `./child`; the diagnostic searched the working directory. Drive-qualified entries with spaces in `KLONGPATH` also failed. The loader now uses the canonical importing directory and Windows path-list separators. The rebuilt Windows `kg` passed the sibling reproducer and all 340 module cases, and macOS passed both complete conformance runs. [Load-order regression](../test_load_order.py)
- **Incomplete parser snapshots in an installed-wheel check.** Copying only `tests/golden` and running `conformance/run.py --trees --cmd kg` reported 139 matches. The language and library source files were missing, while their expected trees were present. The runner now reports which snapshots lack source files and exits nonzero. Staging `tests/kgtests/language` and `klongpy/lib` alongside the fixtures let the installed Linux wheel check all 169 trees. [Runner regression](../test_conformance.py)
- **Checking the commands installed by a wheel.** A fresh wheel environment still imported the checkout's `klongpy` when run from the checkout root. The conformance runner also adds its own parent directory to the import path. Run the installed `kg` and `kgpy` from a temporary directory with the native override unset, and copy the conformance directory there before testing the Python host. The [wheel workflow](../../.github/workflows/wheels.yml) now does both and verifies the package import is inside the fresh environment. We verified live SQL and both conformance runs from an installed macOS wheel.
- **Finding the evaluator from the agent instructions.** On 2026-11-19 the architecture map pointed to `klongpy/parser.py` and three Python verb and adverb files that no longer exist. Following the public interpreter import led to `rust_engine.py`. The [agent instructions](../../AGENTS.md) now name the shared Rust parser and evaluator and the Python provider hooks.
- **Arguments after the script name.** On 2026-11-19 passing `--stats` to a script enabled interpreter statistics and removed it from `.a`. Options following the filename now reach the script verbatim. The regression also covers an empty argument and a filename containing spaces. [CLI regression tests](test_cli_automation.py)
- **Discovering compile-time features.** To choose a compatible job, an agent previously needed to know the Klong expression for reading capabilities as JSON. `kg --help` now lists `--capabilities`, which works with stdin closed and returns the same data as `.ver()`. [CLI regression tests](test_cli_automation.py)

### Building Pico examples with the checkout's kg

On 2026-11-19, `native/boards/pico-bench/build.sh` built the Rust archive and then stopped in `gen_c_examples.py` with `ModuleNotFoundError: No module named 'numpy'`. The generator used native `kg compile c` for the example sources, then used NumPy and the Python extension to compute expected values. Selecting the project Python environment with `KLONG_PYTHON` and the matching extension with `KLONGPY_NATIVE_PATH` produced the UF2 and passed the memory layout check.

The generator now evaluates the examples and all 18 pinned results through standalone `kg`. It uses a private copy of the board module for PID's ADC and PWM stand-ins. We ran the generator with `python3 -S`, verified that all nine generated files matched the previous hosted output byte for byte, and linked the Pico firmware. Changing any one pin made generation fail. [Pico example generator](../../native/boards/pico-bench/tools/gen_c_examples.py)

### Grouping resident station and zone labels

The weather and taxi work prompted a standalone `kg` probe of `?` and `=`. On 200,000 resident rows cycling through 413 station strings, median time on the local Mac fell from 160 to 4.2 ms for distinct values and from 161 to 4.7 ms for group positions. Cycling through 265 symbols gave 50 to 1.6 ms and 51 to 2.2 ms respectively. These are synthetic operator timings. The probe builds its labels before the timer. The new path uses a dictionary index for string and symbol lists and preserves first-seen order. [Grouping cases](programs/group_keys.kg)

The first probe used positional script arguments. In `kg`, the first argument is `.a@0`. Passing the same argument list after the filename to `kgpy` gave an unrecognized-arguments error. For both commands we could load the probe with `.l` in `-e` and pass values to a Klong function.

### Closing the last hosted IPC client from a timer

Fixed during RC1 qualification. A timer callback that printed `"closing"` and called `.clic(c)` occasionally took five seconds to exit and printed an IPC timeout. The file runner saw the last connection disappear while the I/O loop was still closing it. Calling `close()` on that I/O loop could also block the loop that needed to finish the close. The regression tests hold the transport open until the test releases it and check that the file runner stays alive until the close completes. The original subprocess example then exited with only `closing` on all 25 runs. [IPC lifecycle tests](../test_ipc_lifecycle.py)

### Receiving a reply as an IPC call times out

Fixed during RC1 qualification. Two Python threads issued blocking calls through the same Klong connection after setting `.clit(c;0.5)`. If both callers resumed after their deadlines, each could raise a distinct timeout. A caller could also discard a reply or disconnect that the I/O thread had already delivered. The regression checks synchronize both calls after registration and delay a caller until a terminal result is available. Both callers now receive the same terminal error on timeout, and a delivered reply survives a scheduling delay. [Blocking-call regressions](../test_ipc_endpoint.py)

### Sending a journal operation over native IPC

While testing ticker plant rollover, the request `wal([;:closing;dayNo;nextSeq])` reached the journal with the integer `0` as its operation. The head already bound `closing` to its local session flag. Using the unbound operation symbol `:beginClose` preserved the name on the wire. The pending-rollover test restarts the head with the HDB offline and checks that the journal retained the close intent. [Ticker plant regression](test_tickerplant.py)

A direct native probe initially failed with `undefined function: .tickerwal`. The original desktop build registered this optional writer. The current example loads its writer from `journal.kg`. The probe opens a local directory, appends a batch, rewinds, and checks every replayed field in Klong. [Native WAL probe](programs/tickerplant_native_wal.kg)

On the first launch of one freshly linked arm64 macOS build, three checks exceeded their startup deadlines. A simultaneous standalone WAL probe sampled entirely at `_dyld_start`, with only the executable and loader mapped. Once that probe finished, the same binary passed all 28 ticker-plant and rate-search checks in 6.45 seconds. The startup timeouts stayed in place.

The first native benchmark publisher wrote `>=` in a timer predicate. The runtime read two verbs, reported a group operation on a scalar, cancelled the timer, and the CLI then exited successfully. The publisher now spells the condition with Klong's negated less-than. The harness requires the terminal acknowledgment event as well as a successful exit, and rejects timer or asynchronous-call diagnostics. [Native benchmark clients](../../examples/stocks/tickerplant/native_clients.kg)

### Restarting successive ticker plant profiles on the same port

On the 100 GbE hosts, stopping one benchmark profile and immediately starting a fresh HDB twice produced an `address in use` error from `.srv`. A TCP connection check alone briefly succeeded during one handoff, but the new server had exited by the time the native client queried it. For sequential runs, check that the new process stays alive and answers an authenticated application request before starting the timer. Fresh ports on the same benchmark interfaces let the strict-deadline profile start immediately.

### Timing small native feed messages

The load generator and both subscriber processes ran on Tinkara. Each process had its own origin for `.pc()`. Subtracting those values across processes would give the wrong delivery latency. The benchmark uses a common host epoch to join subscriber receipts by watermark, and monotonic elapsed time for batch formation and acknowledgment within the publisher. Across Milan and Tinkara it records a short round-trip clock calibration before and after the sample. See the [native feed](../../examples/stocks/tickerplant/native_feed.kg) and [trace reader](../../examples/stocks/tickerplant/profile_report.py).

A 1 ms native timer can observe a 2 ms flush threshold late. One outstanding durable write can also delay sending an already sealed batch. The feed records sealing and sending separately, alongside scheduled arrival. This makes backpressure visible when a timer-based batching policy is used.

When loaded directly, the small-message feed lacked the clock and IPC helpers that the Python harness supplied. Running `kg lint examples/stocks/tickerplant/native_feed.kg` exposed 13 undefined-name warnings. The feed now loads its sibling client library, and the harness sets the password file after that load. Verified with standalone lint, a strict-level-2 load and the native feed credential regression.

### Moving the ticker journal into Klong

Ordinary channels could append text, but the desktop flush operation did not issue a disk sync. The [primitive regression](programs/tickerplant_files.kg) checks binary writes, sync, signed integer encoding and the standard CRC32 test vector. The [journal](../../examples/stocks/tickerplant/journal.kg) implements framing, replay, prefix scanning, writer locking and rollover in Klong and opens existing daily files and session checkpoints.

The [journal timing script](../../native/scripts/bench_ticker_journal.kg) initially loaded the module inside an anonymous function. The returned writer then failed to resolve `rewindLog` on its first request. Loading the module at script scope made the same request succeed. A helper named `append` also collided with the `:append` operation. The script uses `timeBatch` and checks the durable watermark and every replayed column for both implementations.

The native recovery checks inject `.x(1)` after the journal sync, after the HDB commit, and after the WAL checkpoint advances. A probe with `kg -e '.x(73)'` returned exit status 1, so the checks use the same status at each boundary and distinguish the cuts by inspecting the recovered state. A second head returns a publish receipt while bypassing one WAL append. The same prefix check detects the missing rows after restart. [Ticker plant recovery checks](test_tickerplant.py)

### Checking system-call arity on the simulated board

The standalone simulator returned `"int"` from `.param("n";"int";1;2)` because the board build dropped the fourth argument before dispatch. Desktop `kg` passed all four arguments to `.param` and reported an arity error. **Fixed** in the shared interpreter's dispatch for builds without `wide-args`. The rebuilt simulator reports arity for both the written call and `.param@["n" "int" 1 2]`. A three-argument declaration still works, and `.fmt("{} {} {}";[1 2 3])` formats all three values from one list argument. [Static conformance cases](../../conformance/cases/97-static.cases) · [Board console](../../docs/native/console.md)

## Advent of Code language findings

The 2022–2025 ports exercise named functions, projections, multi-name binding, each, fold and conditional iteration in strict mode on both desktops. Three findings now have fixes and executable regression checks. [Benchmarks and measurements](../../examples/aoc/README.md#runtime-improvements-on-the-apple-m2-ultra)

1. **Fixed repetitive packed-vector updates and mixed-record appends on the desktop speed profile.** On the original runtime, doubling a module-local workload from 256 to 512 elements grew allocations from 1.64 MB to 6.42 MB for amend and from 0.60 MB to 2.25 MB for record append. The same probes now allocate about 57 KB and 110 KB for amend, and 73 KB and 142 KB for append. The tests check allocation growth independently of machine speed. At 4,000 integer updates, the original loop returning every snapshot took 96.1 ms before the fixes and 20.9 ms with direct packed copies (medians of seven runs). Returning zero from the loop body took 69.8 ms before and 0.80 ms after. Keeping all 4,000 vectors still requires space for 16 million integers. Reusing a bound vector requires unique ownership. In the example below, returning zero from each iteration lets the previous vector go. Returning the updated vector would retain the snapshots in the result of each. The semantic regressions cover retained values, errors partway through a list of indices, shadowing, and an operand that rebinds the target. When a host object implements join or amend, the assignment now binds the value its callback returns. [Allocation checks](../../native/klong-core/tests/allocs.rs) · [Klong cases](programs/aoc_collections.kg)

   ```klong
   update(n)::{[v];v::n#0;{v::v:=1,x;0}'!n;+/v}
   update(4096)
   ```

2. **Fixed whole-word XOR.** The VM used to walk the bits, and the market generator expanded every word into 24 bit positions three times per iteration. The ports now call `.bitxor`. Tests cover signed words, scalars, vectors, matrices, empty inputs, shape agreement and invalid types. [Klong cases](programs/aoc_bitxor.kg) · [VM](../../examples/aoc/2024/day17.kg) · [Market generator](../../examples/aoc/2024/day22.kg)

3. **Fixed exact scalar arithmetic in the hailstone solver.** The earlier solver manufactured a large operand to get exact products and used integer doubling and subtraction for division. It still wrapped when summing three valid machine-width coordinates. A generated trajectory now returns 13835958055282163726 using `.exactadd`, `.exactsub`, `.exactmul` and `.exactdiv`. The exact operations promote on bigint builds and report out-of-range results on fixed-width builds. Regression cases exercise both sides of the signed limit, division beyond floating-point precision, cancellation back to a small integer, nonintegral division and division by zero. [Arithmetic cases](programs/aoc_exact.kg) · [Trajectory regression](test_aoc.py) · [Port](../../examples/aoc/2023/day24.kg)

The antenna and claw solvers needed GCD. Native `kg` previously stopped in `help.kg` because the help table had no initial value. A fresh strict interpreter now loads `.l("math")` and returns 6 from `gcd(12;18)` on both desktop hosts. The recursive 45-bit adder search also exposed an ambiguous depth diagnostic. Running `f(n)::{:[n;f(n-1);0]};f(255)` on native `kg` now identifies the evaluation depth limit. A separate hint identifies the native stack budget when it is reached. The iterative solver used evaluation depth 34. [Language checks](programs/test_language.kg) · [CLI diagnostic](test_cli_automation.py) · [Adder regression](test_aoc_search.py)

**Keep the current loop forms.** For a fixed count the market generator uses `2000 next:*x`. For early exit the marker search uses `condition step:~initial`. The hill-climbing solver processes a frontier with each until it is empty. Each-Pair and scan already cover adjacent values and prefix totals. For a fixed-width window, gather `signal@(index+offsets)` with `offsets::!width`. Against an earlier version taking a window from each dropped suffix, the gather cut warm times from 44.0 to 20.3 ms for four characters and from 47.1 to 29.1 ms for fourteen on the same generated signal and executable. Try fusing take-after-drop for strings if profiling other workloads shows the same pattern. [Marker search](../../examples/aoc/2022/day06.kg) · [Frontier traversal](../../examples/aoc/2022/day12.kg)

## Calibrated workers for portfolio exposure

Running `native/scripts/bench_exposure.kg 131072` with the original CLI and a profile requesting two workers gave the correct value on the M2 Ultra, but `--stats` showed a serial call. The first profiled kernel split a dot into four tasks inside an eight-thread pool. That missed the smaller pool's benefit on the Mac. The verified implementation reuses a pool of the selected width. The CLI regression switches widths in one process, checks the digits against a materialized reduction and exercises an unmeasured length and a thread cap of one. [CLI regression](../../native/klong-cli/tests/dot.rs)

## A shared startup configuration

The original CLI returned usage status 2 for `kg --system-config host.kg tests/v2/programs/system_config.kg portfolio`. Running the same command after rebuilding printed `[16777216,"portfolio"]` for a configuration that computes a 16 MiB cache size. The acceptance tests load a sibling Klong module, read the fact from the application and check both a CPU dot and a DuckDB connection under a one-worker setting. [Regression program](programs/system_config.kg)

A bare capacity conflated the M2 performance-cluster L2 and the Milan core-complex L3. The tiny models now describe individual cache levels and their sharing domains. The same dot expression uses the model at measured and intermediate lengths. The [regression program](programs/dot_model.kg) checks reduction order on both sides of a cache boundary.

### Correctness oracles for integer amounts and library math

The checkout's native `kg` returned `-7`, `-7` and `0` when adding opposite signs near `10^80` in both operand orders and then adding equal opposite magnitudes. The exact-integer program now checks those cases, zero, and a same-sign sum through the desktop and Python hosts. The source-linked check also changes the larger-left branch to return the other operand's sign and verifies that the signed oracle detects it. [Exact-integer program](programs/aoc_exact.kg)

On both desktop commands, two adjacent promoted integers previously matched with `~`. **Fixed** by comparing two integer operands exactly. The regression distinguishes a one-unit difference above the machine width. With `.l("math")`, complex division of `[3 4]` by `[1 -2]` returned `[1.8 2.0]` where conjugate multiplication gives `[-1.0 2.0]`. **Fixed** in the shared math library and checked by `arith.math-complex-division` in the [ordinary conformance corpus](../../conformance/cases/30-arith.cases). Exact halves in `rnd` and `rndn` rounded away from zero. **Fixed** by truncating and adjusting only if the signed remainder goes past a half. The rebuilt CLI returned `[0,0,1,0,0,-1]` on the ties at `0.5` and `-0.5` and the nearest representable values toward and away from zero. [Rounding cases](../../conformance/cases/30-arith.cases)

The original CLI also returned a one-character string from First, left a list unchanged when indexed by a scalar real, and raised range errors for Reciprocal and Where on a string. **Fixed** in the shared engine. The protocol checks verify the printed character, since `~` treats the character and one-character string as equal. Running the [language program](programs/test_language.kg) in the rebuilt CLI at strict level 2 passed the language and math regressions.

The runtime audit found that a classic call inside a named function could reach an older caller's locals. **Fixed** by preserving the named lookup boundary while allowing a passed callback to use the scope of its still-active author. The strict language suite checks an active author and a returned callback whose former frame position has been reused. It also checks that an assignment from a function updates its resolved classic module global, and that `@` can fill a named projection in stages. [Language program](programs/test_language.kg)

A standalone follow-up probe showed that partial applications of an inline callback or a locally named function lost the callee's scope, and an unresolved projection tried to call a name visible only in an older frame. **Fixed** by retaining the local callee or the inline callback's live author and using the same frame visibility for name tests and reads. A file module's increment function also left a counter defined inside a classic module block at 0. With an explicit valid import name, the rebuilt CLI returned 1 from the counter after one increment. [Projection cases](../../conformance/cases/63-named.cases) · [Module case](../../conformance/cases/87-modules.cases)

Completing a three-layer classic projection returned the underlying function value instead of the bound results. An empty call on the projection already retained its identity. **Fixed** by committing the deeper resolution when it settles on an executable body, including an operator or call expression. The rebuilt CLI returned `[1 2 3]` at every strict level. The language suite checks identity across the empty call, deferred evaluation of top-level argument expressions, and retention of locally captured argument values. [Function conformance case](../../conformance/cases/60-functions.cases) · [Language program](programs/test_language.kg)

The same standalone probe showed that `:@` attempted to index functions, packed reshape flattened a matrix used as a shape, a nonfinite amend coordinate became an integer, and grade lost a key after a leading empty child or rejected a NaN row. **Fixed** in the shared operators. The rebuilt CLI also reports type for minimum and maximum over a multi-character string and returns an undefined element from the reciprocal of a native list containing zero. [Primitive cases](../../conformance/cases/20-monads.cases) · [List cases](../../conformance/cases/40-lists.cases) · [Adverb cases](../../conformance/cases/50-adverbs.cases)

Grade also rounded the integer row maximum `9007199254740993` to compare it with `9007199254740992.0`. The simulator showed the same problem at `16777217` with 32-bit reals. **Fixed** by comparing integer and real sort keys exactly, with equal keys still ordered by their original positions. [Grade cases](../../conformance/cases/20-monads.cases)

The first tie-rounding fix exposed a range error from `!` on promoted integers. **Fixed** in the remainder primitive. With exact integer quotient and remainder, `rnd` can use the same expression on ordinary integers, promoted integers and lists of reals. The native and Python-hosted commands verified both signs of `(2^64)+1`, an integer beyond the finite float range, and a list mixing integers and real values. [Promoted integer case](../../conformance/cases/32-bigint.cases)

The original exact-notional fixture built a single cancellation example internally. It could not accept an empty batch or arbitrary rows. The fixture now exposes `foldNotional(rows)`. The strict CLI returned 0 for the empty batch and 18 for `[[2 3] [-1 8] [4 5]]`. Its parser dump is also checked against the expression used by the ordered-fold proof. [Klong regression](programs/aoc_exact.kg) · [Parser snapshot](../../docs/assets/verification/OrderedFold.ast)

Before and after sharing the seeded adverb routing with the verifier, strict `kg` returned 21 for `foldNotional([[3 2] [3 -2] [7 3]])`. After rebuilding, the strict exact-integer suite also passed its empty input, signed rows and cancelling promoted products checks. [Seeded dispatch checks](../../docs/correctness-coverage.md#exact-arithmetic-in-rust)

The rebuilt strict `kg` passed the exact-integer suite after sharing the packed row slice between integer and real arrays and after extracting the integer row copy for verification. The suite includes the three-row batch whose signed price–quantity products total 18. [Klong regression](programs/aoc_exact.kg) · [Packed reader theorem](../../docs/assets/verification/OrderedFold.lean)

While sharing evaluator sequencing with the verifier, an inline-helper trial increased the debug stack used by a short recursive call. The final shared macros expand in the original evaluator stack frame. The same `foldNotional` program returns the same results before and after the change, and the 64 KiB debug stack regression passes. [Evaluator sequencing checks](../../docs/correctness-coverage.md#exact-arithmetic-in-rust)

The historical service sealed four rows with sequences `100, 101, 101, 103` and returned 104. **Fixed** by checking distinct sequences and nonnull trade fields in the archive transaction and again on an existing receipt. The regression rejects the damaged batch, seals the corrected transfer, and checks that retrying returns the original watermark. A journal read also accepted the real cursor `90.000001` for position 90, and the head acknowledged `roll(1.000001)` as a retry for day 1. **Fixed** by using exact integer comparisons at the state transitions. Both Klong reproducers passed against the updated services. [Archive regression](programs/tickerplant_seal.kg) · [Journal coordinates](programs/tickerplant_native_wal.kg)

The HDB also issued a receipt after DuckDB rounded a Parquet decimal price of 11.5 to 12. **Fixed** by admitting only integral physical columns whose values fit the signed storage type. The corrected batch retains 9007199254740993 ticks through seal and retry. The external Python journal previously truncated fractional cursors with `int()`. Its regression now checks exact coordinates and confirms an overflowing exclusive end leaves the WAL bytes unchanged. [Seal regression](programs/tickerplant_seal.kg) · [External writer regression](test_tickerplant.py)

Both journal writers accepted `beginClose` on day 9223372036854775807, whose successor cannot be stored. **Fixed** by checking the successor before persisting intent. The head checks before disabling publication. The native writer, external writer and head each accept the next trade after rejecting the rollover. [Klong regression](programs/tickerplant_native_wal.kg) · [Head and external writer tests](test_tickerplant.py)

### Inserting rows with list cells and formatting promoted integers

The original CLI read `.insert(t;[[5 6] [7 8]])` as two rows even when both existing columns held lists. It rejected a row with a leading list and a scalar, and it rejected an empty batch. **Fixed** using the stored cell shapes to recognize a single nested row. Wrapping the row in a one-element batch also works for an empty table. The rebuilt CLI preserved both list-valued cells, retained batch order and treated the empty batch as a no-op. It also rejected duplicate existing composite keys before changing what an alias sees. [Table cases](programs/table_cases.kg)

A follow-up probe found that a column replacement could reintroduce duplicate index keys and that an upsert could round adjacent integer keys above 2⁵³ to one real value. Indexed writes now validate key cells before committing and keep exact integer values when a packed real column would change their key identity. The same checks reject list and NaN keys, which cannot be matched by the upsert lookup. [Table cases](programs/table_cases.kg) · [Wide key regression](../test_runtime_audit.py)

`.fmt("{:10.2}";2^100)` reported a type error even though the equivalent real literal produced a fixed-decimal string. **Fixed** by allowing the promoted integer to follow the same conversion to a real as a machine integer. The rebuilt CLI returned `"1267650600228229401496703205376.00"`. [String conformance](../../conformance/cases/70-strings.cases)

Ordinary `((2^64)+3):%1` lost its low bits through a floating quotient. A nine-entry dictionary also gave a different lookup result from a single-entry dictionary for the same integer and real key near 2^53. **Fixed** by performing integer division and remainder on the integer operands and using a common exact classification for numeric dictionary keys. The native audit also checks negative promoted exponent parity and preserves the type of wide real powers. [Integer cases](../../conformance/cases/32-bigint.cases) · [Dictionary cases](../../conformance/cases/80-dicts.cases) · [Runtime audit](../test_runtime_audit.py)

### Checking every byte cut of a journal history

A strict native scan loaded the production journal and read all 161 prefixes of two independently encoded KGT2 records. It reported clean at the three record boundaries and torn at every interior cut, emitted the complete batches in order and left every file unchanged. The final cursor was the signed 64-bit maximum. A separate header-only probe distinguished the maximum admitted row count from invalid counts and an overflowing sequence. In a scratch copy, weakening the payload length check by one byte caused the native scanner to fail on a partial integer. [Scanner regression](test_journal_frames.py) · [Length model](../../docs/assets/verification/JournalFrames.lean)

A temporary journal copy raised an error at the second batch's sync call after writing a complete frame. The native head kept the previous cursor and rolled back its live insertion. After loss of the suffix or its last byte, the unmodified head recovered the acknowledged row and accepted the pending batch at the same cursor. With the complete suffix intact, it recovered both batches and rejected a retry at the old sequence. Swallowing the sync error issued a higher receipt whose rows failed the same recovery check. [Native sync regression](test_tickerplant.py) · [Recovery model](../../docs/assets/verification/Recovery.lean)

The table follow-up found that a leading list and a scalar still needed an existing list cell in the first row. A native probe rejected that form on an empty table, in a scalar column and after an undefined first cell. **Fixed** by reading mixed top-level cells as a single row. The rebuilt CLI preserved the prior values and appended the exact list and scalar in all three cases. All-list input can still be ambiguous, and an outer list spells a one-row batch explicitly. [Table cases](programs/table_cases.kg)

Before and after extracting the dense grouping steps for formal checks, strict native `kg` returned identical row positions for ragged, rectangular, already clustered and symbol-key groups. An independent reference grouped the same inputs by first appearance and confirmed every emitted position. [Grouping checks](../../docs/correctness-coverage.md#native-indexing-and-reductions)

The native archive verifier accepted a reversed interval from the signed maximum to the signed minimum after a test inserted a row at the maximum. **Fixed** by sharing the seal's signed interval guard with the verifier. The strict Klong fixture rejects the wrapped and empty ranges and accepts a nonempty interval ending at the signed maximum. It also checks unsigned overflow, whole-value real columns and null sequences. A scratch query with the distinct count removed admits the duplicated sequence and fails the fixture. [Archive fixture](programs/tickerplant_seal.kg) · [Admission theorem](../../docs/assets/verification/Archive.lean)

The native HDB acknowledged a transfer into a pre-existing table with reordered fields and another with a floating price column. The former swapped payload fields and the latter rounded 9007199254740997 to 9007199254740996. **Fixed** by naming the insert destinations and checking their integer types before issuing a receipt. The native fixture preserved every field across a retry and reopen and confirmed a floating destination rolled back. A swapped projection and a binary64 intermediate both failed the same exact field comparison despite successful receipts. [Transfer fixture](programs/tickerplant_archive_payload.kg) · [Field proof](../../docs/assets/verification/Archive.lean)

The native KGT2 fixture accepted a frame with the high bit set in both CRC words. It rejected a change to the header CRC and separately rejected a changed payload CRC under a recomputed valid header CRC. Shifting the payload CRC read from byte 24 to byte 23 in a temporary decoder copy made the original frame fail. The strict parser's field and read subtrees now match the wire model's layouts. [Native header cases](test_journal_frames.py) · [Header model](../../docs/assets/verification/Kgt2Header.lean)

The native scanner fixture passed again after checking the byte chunks that feed both `.crc32` and the writer. The verification covers one 28-byte metadata buffer and the packed and generic encodings of four columns with two rows. Reversing the generic columns in a temporary native copy failed the wire-byte assertion. [Scanner regression](test_journal_frames.py) · [CRC coverage](../../docs/correctness-coverage.md)

The follow-on numeric audit found that `_(2.0^63)` and `(2.0^100):%1.0` both returned the signed machine maximum. The bigint runtime now converts a finite whole real outside the machine range to its exact integer value, including elements of packed arrays. Mixed real remainder and division check whether the promoted operand itself fits the real format. For example, `(2^64)!2.5` gives 1.0, and a finite representable numerator divided by a tiny real may produce IEEE infinity. Convergence compares the seed to the first callback result, including exactly equal bigint and real values, and recognizes NaNs at corresponding array positions. [Audit regressions](../test_runtime_audit.py) · [Bigint conformance](../../conformance/cases/32-bigint.cases)

The strict exact-arithmetic probe squared the signed machine minimum, divided it by −1, and crossed both addition and subtraction bounds. The original and rebuilt desktop CLI printed the same exact integers, including the square `2^126`. The exact suite derives the signed minimum from the build width so the same square check runs on 32-bit and 64-bit integer builds. [Exact arithmetic suite](programs/aoc_exact.kg)

A native ratio probe returned 0.5 for `(2^63)%(2^64)`, the smallest normal binary64 for `(2^53)%(2^1075)`, and 2.0 at the tie `((2^54)-1)%(2^53)`. Rebuilding with the verified spacing and bit-encoding functions reproduced all three outputs. The corresponding tie with both operands promoted, `((2^120)-(2^66))%(2^119)`, also produced 2.0. [Ratio boundary checks](test_exact_contract.py)

The shared desktop language suite now runs its private-module lookup check at strict levels 0, 1 and 2. At level 0, an unbound private name produces its symbol even when a program global has the same spelling. Levels 1 and 2 raise a name error. A quoted name in a level-0 comparison picked up the program binding, so the check inspects the returned symbol’s printed form. [Language fixture](programs/test_language.kg)


### Fixed-width CLI promoted an overflowing product

Building `klong-cli --no-default-features` still enabled bigint through the lint, static and source tools. The int64 CLI returned `18446744073709551614` for `.exactmul(9223372036854775807;2)`. The CLI now controls promotion and includes `bigint` in its reported features when enabled. The [width regression](programs/exact_width.kg) checks the profile name, the exact doubled maximum on a promoting build, and the range error on a fixed-width build.

The fixed-width CLIs then exposed a separate reader bug. `[-2147483648]` on int32 and `[-9223372036854775808]` on int64 reported malformed numbers, even though `.w` printed those spellings for values produced by arithmetic. The data reader now checks the joined sign and digits when the magnitude alone exceeds the machine width. Both rebuilt CLIs read a `.w` list back through `.r`, accept the minimum through `.rs`, and reject the decimal values just beyond both ends of the signed interval. `-3+5` still evaluates to −8. [Width regression](programs/exact_width.kg) · [Raw data round trip](../../native/klong-core/tests/full.rs)

The expanded monad cases on the custom Python provider returned infinity for a reciprocal of zero inside a list, rounded mixed integer/float grade keys before comparing them, and clamped large floor results to int64. **Fixed.** The provider now preserves an undefined element and arbitrary-size floor results. The grade comparison preserves integer keys at the binary64 precision boundary. The same provider suite checks the sign of a floating zero sum and the row values passed by Each. A separate tensor test differentiates each row inside the callback and checks the gradient on the original matrix.

A Python 3.11 file run that started an IPC server and stopped it from a timer sometimes printed a shutdown warning after the timer printed its last line. **Fixed.** The file runner now waits for the listener’s close to finish. A test holds the close operation open and verifies that a timeout or a duplicate shutdown cannot end the run early.

### Ergonomics and safety additions (`&&`, `||`, `.dget`, `:<`, adverb traces, `W025`/`W026`)

Building `atlas-quant` in Klong surfaced recurring friction around eager `&`/`|`, falsy-value defaults on dictionary lookups, undeclared local mutation leaking into globals, opaque adverb stack traces, and parameter shadowing. **Fixed** in the shared engine and linter:

- **Short-circuiting `&&` and `||`**: Recognized in dyadic position only (when not followed by an adverb) so classic prefix forms such as `||'x` in `klongpy/lib/math.kg` remain intact; evaluates the right operand lazily and treats `0`, `0.0`, `""`, `[]`, and `:undefined` as falsy.
- **Native `.dget(d;k;default)`**: Preserves falsy values (`0`, `0.0`, `""`, `[]`) and returns `default` only when the key is missing or the entry/dictionary is `:undefined`.
- **Block-local binding `:<`**: Binds strictly in the current function frame without mutating globals or requiring `[locals]` pre-declaration (including destructuring `[p q]:<[10 20]`), leaving classic `:=` (Amend) unchanged.
- **Adverb call-stack traces**: `Error::render()` now appends up to 8 `called from file:line:col: <snippet>` frames across function calls and adverbs (`'`, `/`, etc.).
- **Linter rules `W025` and `W026`**: `W025` flags undeclared `tmp::...` assignments inside functions that would leak to global scope (while recognizing `:<` as local), and `W026` flags named parameters or `[locals]` that shadow implicit `x`, `y`, or `z`.

Verified with `native/target/release/kg --strict 2 tests/v2/programs/test_ergonomics.kg`, `native/target/release/kg lint tests/v2/programs/test_ergonomics.kg` (0 errors, 0 warnings), `native/target/release/kg tests/v2/programs/test_language.kg`, and the Rust suites. [Ergonomics suite](programs/test_ergonomics.kg) · [Core tests](../../native/klong-core/tests/ergonomics.rs) · [Lint tests](../../native/klong-lint/tests/ergonomics_lint.rs)

### `asin`, `acos` and `atan` returned functions

The first run of the new lint rule `W026` over the bundled library flagged `klongpy/lib/math.kg`, where `asin`, `acos` and `atan` were written as `{[y];y::x;regf({sin(x)-y};0;1-.e)}`. A function's arity comes from the implicit arguments its body mentions, so naming the local `y` made both the outer function and the inner `{sin(x)-y}` dyads; the inner `y` was its own second argument, not the outer local. `kg -e '.l("math");[;asin(0.5);acos(0.5);atan(0.5)]'` printed `[:monad :monad :monad]`: each call returned a projection instead of a number. The golden parse tree had recorded the bug faithfully as `(fn 2 (locals y) ...)`. **Fixed** by renaming the local to `t`, so the inner function is a monad that reads `t` from the caller. The rebuilt CLI returns `[0.5235963131795991 1.0472000136152957 0.7853981633974483]` for `asin(0.5)`, `acos(0.5)` and `atan(1)`, and the regenerated golden shows `(fn 1 (locals t) ...)`. The new language checks compare each result against π/6, π/3 and π/4; they fail on the previous library with a type error. [Language program](programs/test_language.kg) · [Library source](../../klongpy/lib/math.kg)
