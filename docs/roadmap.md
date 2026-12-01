# Roadmap

This page lists what version 2 delivers, what is experimental, the limits you meet today and what is planned. Nothing under "Planned" exists, and none of it has a date.

## Delivered in version 2

* [Start Here](getting-started.md), [what's new in v2](whats-new-v2.md) and [migrating to v2](migrating-to-v2.md)
* One interpreter, written in Rust, behind the `kgpy` and `kg` commands ([What Runs Where](what-runs-where.md))
* [Language Additions](language-additions.md), including [modules](language-additions.md#modules); [strict mode](strict.md) and [lint](lint.md)
* [Errors with positions and kinds](errors.md) and the [REPL](repl.md)
* [Compiling Klong to C](embedded.md) for the [static profile](static-profile.md), a subset of the language. It has run with desktop C compilers and, for three examples, on two Raspberry Pi Picos, and targets WebAssembly via `kg compile wasm`
* [Browser Playground (WebAssembly)](playground.md): interactive Klong evaluator (`klong_wasm.wasm`) plus precompiled static-profile WebAssembly modules (`mavg`, `fir`, `pid`) running offline in the docs site
* [The conformance suite](conformance.md)
* The interpreter for boards and its tools ([Native Runtime](native/index.md)): [building](native/building.md), the [serial console](native/console.md), [IPC and timers](native/ipc.md), the [management node](native/management-node.md) and [porting to a board](native/porting.md)
* [kdb+ IPC](ipc_capabilities.md) and [timers](timer.md)
* [Contributing](contributing.md)

## Experimental

* [FPGA kernels](hardware.md): Klong functions compiled to hardware. The U250 runs the moving average, FIR filter, trap, and 32-lane strategy replay (20/20 differential card tests passing on physical Alveo U250 hardware).
* [The interpreter on boards](native/index.md): it passes the conformance suite on a desktop and has run the console suite on one ESP32-P4 board ([ESP32-P4](native/esp32-p4.md)). Two Raspberry Pi Picos have run it with IPC between them ([two Picos calling each other](native/pico-bench.md)). The [status table](native/index.md#status-what-has-and-has-not-been-proven) has the detail.

## Known limits

### Language

Known bugs, where KlongPy's answer is wrong and the right one is known, are listed once, in [Differences from Klong](differences.md#known-bugs). The same page lists the limits of integer power on lists.

Known limit: a Klong function that calls itself is bounded by the stack of the thread that runs it. Under `kgpy`, `f::{:[x;f(x-1);0]};f(6000)` runs and `f(8000)` gives `range error: expression nested too deeply`. Under `kg` the bound is 512 nested evaluations, so `f(254)` runs and `f(255)` gives that error; see the section on the interpreter on boards below.

### PyTorch backend

Details are in [PyTorch Backend and Autograd](torch_backend.md).

* Floats are float32 on every device, so results differ from the numpy backend in the last digits.
* A tensor cannot hold `:undefined`, so an `:undefined` inside a list differs from the numpy backend.
* MPS has no float64.
* `.gradcheck` needs the CPU device and raises on MPS.
* `.export` does not complete for some Klong functions, those that branch on a tensor's value; check the `export_error` entry of its result.

### The interpreter on boards and under `kg`

* **Recursion depth on small stacks.** The interpreter bounds the depth of nested evaluation and the stack it uses, and reports a range error when either is exceeded. `kg` allows 512 nested evaluations (`--max-depth` changes it): `f::{:[x;f(x-1);0]};f(240)` runs and `f(255)` gives a range error. The two RP2040 Picos had a 112 KiB stack on RC1. In the board test `f::{:[x;1+f(x-1);0]}`, both returned 113 for `f(113)` and a range error for `f(114)`. [RP2040 measurements](native/pico-bench.md#rc1-on-two-rp2040-boards)
* **Heap needed to load large libraries.** A load reads one statement at a time and keeps functions as their text. On the 64-bit host the management library (`.l("mgmt")`) needs a heap of about 43 KiB to load; `.l("nstat")` peaks at about 322 KB. On the RC1 serving Pico, the largest contiguous integer vector measured 6,826 elements after boot and 5,060 after a management call followed by two seconds idle. [RP2040 memory measurements](native/pico-bench.md#rc1-on-two-rp2040-boards)
* **IPC on a device has run only on two Picos.** IPC between nodes and management-library calls have run on two Raspberry Pi Picos. The ESP32-P4 has run the console conformance suite only (the firmware has no IPC). The host build is tested against an open-source q implementation (PeachQ).
* The default build of `kg` does not declare the conformance tags `bigint`, `timers`, `ipc` or `desktop`, so the suite does not test those areas for it.

### Interop

* IPC has been tested against PeachQ, not against kdb+. The tests that use PeachQ are opt-in (see [Contributing](contributing.md#tests-that-skip-without-a-tool)).

## Implementing the correctness specification

The first implementation pass follows a calculation someone could book. Multiply integer prices by signed quantities and add the products without losing a unit. The Lean model specifies success and errors. The Rust verifier and the executable comparisons cover different parts of that calculation. [Correctness coverage](correctness-coverage.md#proof-coverage)

The completion goal is an implementation proof for each behavior claimed on each named profile. Start with a strict native program that totals signed price and quantity pairs, including its first failing row. Extend the proof to the language and numeric primitives, optimized execution paths, host effects and journal recovery. For each claim record the admitted inputs, build, observable outcome, checked implementation and external assumptions. A proposed payment ledger needs an application contract before it can acquire an implementation claim. [Open obligations and financial boundary](correctness.md#remaining-proof-obligations)

### Implemented checks

| Area | Evidence |
|---|---|
| Reproducible CI | The correctness workflow builds the checkout CLI, runs native conformance, exercises both desktop hosts and both integer widths, and checks the Lean sources and their axioms. [Workflow](https://github.com/briangu/klongpy/blob/main/.github/workflows/correctness.yml) |
| Exact arithmetic | Lean proves the scalar contract and that the widened reference fits. Kani checks machine addition, subtraction and multiplication against that reference and verifies the machine division branch against signed quotient and remainder. Runtime tests check both outcomes of overflow and the bigint result after cancellation. [Arithmetic proof boundary](correctness-coverage.md#exact-arithmetic-in-rust) |
| Ordered notional | The strict parser and Lean check one syntax snapshot. Lean proves success or first overflow for all finite modeled inputs, instantiates `ConcreteInterp` (`rustConcreteInterp`) over `RustInterpState` (`rustStepCall_refines_step`, `rust_interp_step_and_fold_refine_contract` at 32 and 64 bits), and cross-checks `SlotFold.renderTraceCertificate` against live `klong-rt` (`exact_notional_eval`) traces in `check-lean.sh`. Kani checks traversal in the real seeded loop and the slot binder/collector paths, while `check-exact-rust.sh` runs the joint `Interp::apply` / `exact::register` step-and-unwind check (`joint_interp_step_call_and_unwind_preserve_outer_slots_smoke`) at both widths. [Ordered fold obligation](correctness.md#proving-the-fixed-width-notional-fold-end-to-end) |
| Conformance | Both desktop commands satisfy the seven formerly pending primitive and library cases, including character identity and half-toward-zero rounding. [Reconciled cases](correctness-coverage.md#reconciled-language-and-library-cases) |
| Journal | Lean checks ordered-prefix preservation across lost replies, crash and rollover, models physical WAL frame decoding (`Kgt2Header.lean`: `decodeFrame`, `scanBytes`, `.corrupt`/`.torn` rejections) and `PhysicalStep`/`recoverWal` transitions (`Recovery.lean`: `physical_step_refines_recovery`, `open_day_torn_tail_truncates_only_pending`, `torn_closing_journal_rejected_and_preserved`, `short_clean_closing_journal_rejected_and_preserved`, `hdb_seal_refines_commit`), and cross-checks all 7 `journal.kg`/`hdb.kg` AST snapshots (`recovery_wal_ast.rs`, `RecoveryBridge.lean` in `check-lean.sh`). Kani checks journal field encoding and decoding at bounded lengths. Native tests verify `File::sync_data()`, SQLite `PRAGMA synchronous=FULL`/`locking_mode=EXCLUSIVE` (`wal_durability.rs`), process-exit restart recovery (`test_tickerplant.py`), and torn/short closing journal preservation (`test_journal_frames.py`). [Durable tickerplant contract](correctness.md#durable-tickerplant-contract) |
| Runtime and host boundaries | Automated Rust and Python tests verify construction-time allocation-failure injection (`Counting::fail_after`, `fail_every`, `--heap-limit`) across `Interner::try_new` (with fallible byte-arena storage including 511-byte module-qualified symbols), `Interp::try_new`, `Runtime::try_new`, `klong-console` (`syntax_of`), `klong-py` (`Klong::new`), parser, lexer, bignums, collections, `interp*` wide calls, `collect` and tables with clean `Kind::Memory` unwind and post-failure evaluation (`alloc_failure.rs`, `klong-sim/tests/memory.rs`, `test_runtime_audit.py`; `klong-wasm` `kg_init`/`kg_reset` and `klong-board` `start`/`klong_init` still arm `HEAP` before `Runtime::new` and remain separate obligations if tightened below startup size), SQL `NULL` -> `:undefined` across 2048-row DuckDB chunks and `DUCKDB_TYPE_DECIMAL` exact/rounded conversion (`database_hardening.rs`, `sql_cases.kg`), and read-only Parquet alias column alignment, reordered projections, lazy loading and stale `FileVersion` rejection (`table_hardening.rs`, `parquet_table.kg`, `test_storage.py`). [Runtime boundaries](correctness.md#runtime-boundaries) |

### Subsequent milestones

| Milestone | Work and acceptance criterion |
|---|---|
| Language evaluation and collections | Map each rule to a capability-tagged conformance case or a named open discrepancy. Add strict-level, projection and effect-order cases, including a skipped branch that would raise. Compare packed and general representations for shape, value, group order, repeated indices and errors. A deliberately reordered effect or a dropped duplicate index must fail the relevant test. |
| Optimized reductions | Use materialized products followed by the native packed sum as the float-dot reference. Exercise serial and threaded paths on both sides of each dispatch boundary, with cancellation and signed zero. Compare result bits for the stated finite-input domain, including the sign of zero. Specify behavior for nonfinite inputs separately. Qualify each CPU, board or FPGA path for its declared widths before extending the equivalence claim to it. [Reduction contract](correctness.md#arrays-collections-and-reductions) |
| Runtime and host boundaries (remaining) | Exercise timer and IPC callback ordering, and track native allocation and foreign-interface safety proof obligations by the code paths exercised (note: construction-time OOM injection, SQL `NULL`/decimal conversion, and Parquet alias alignment are implemented above). [Runtime boundaries](correctness.md#runtime-boundaries) |
| Monetary postings | This is a separate application decision. Before implementation, agree on transaction identity, authorization, currency units and rounding with the intended ledger owner. Acceptance requires balanced postings per currency, unchanged balances after rejection, one posting for a retried identity, and independent reconciliation after restart. [Proposed posting contract](correctness.md#financial-postings-as-a-proposed-application-contract) |

For each milestone, keep the contract, target profile, assumptions, reproducible check and remaining gaps together. When a counterexample appears, reduce it to a Klong regression program, reproduce it on the current binary, then fix the runtime and rerun the same program. A release claim should state whether its evidence is a regression test, a bounded model check, a theorem about a model, or a proof about the implementation.

## Planned

None of the following exists.

* **Testing against real kdb+.** The IPC code would be run against a kdb+ server and client, which has not been done (requires a licensed kdb+ installation).
* **Broader native CI.** The correctness workflow exercises the desktop CLI and the runtime arithmetic crate. The full Rust workspace, firmware builds and physical boards have separate qualification procedures. [Contributing](contributing.md#what-ci-runs)
