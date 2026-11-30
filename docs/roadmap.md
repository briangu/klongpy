# Roadmap

This page lists what version 2 delivers, what is experimental, the limits you meet today and what is planned. Nothing under "Planned" exists, and none of it has a date.

## Delivered in version 2

* [Start Here](getting-started.md), [what's new in v2](whats-new-v2.md) and [migrating to v2](migrating-to-v2.md)
* One interpreter, written in Rust, behind the `kgpy` and `kg` commands ([What Runs Where](what-runs-where.md))
* [Language Additions](language-additions.md), including [modules](language-additions.md#modules); [strict mode](strict.md) and [lint](lint.md)
* [Errors with positions and kinds](errors.md) and the [REPL](repl.md)
* [Compiling Klong to C](embedded.md) for the [static profile](static-profile.md), a subset of the language. It has run with desktop C compilers and, for three examples, on two Raspberry Pi Picos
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
| Ordered notional | The strict parser and Lean check one syntax snapshot. Lean proves success or first overflow for all finite modeled inputs. Kani checks traversal in the real seeded loop with a symbolic callback. Native evaluator refinement remains open. [Ordered fold obligation](correctness.md#proving-the-fixed-width-notional-fold-end-to-end) |
| Conformance | Both desktop commands satisfy the seven formerly pending primitive and library cases, including character identity and half-toward-zero rounding. [Reconciled cases](correctness-coverage.md#reconciled-language-and-library-cases) |
| Journal | Lean checks ordered-prefix preservation across lost replies, crash and rollover. Kani checks journal field encoding and decoding at bounded lengths. Lean proves the stored sequence interval is complete under the archive’s distinct-count and bounds checks. On the native journal, process-exit tests compare the sequence and payload after restart at the sync, historical commit and checkpoint boundaries. A premature acknowledgment fails the same recovery check. [Durable tickerplant contract](correctness.md#durable-tickerplant-contract) |

### Subsequent milestones

| Milestone | Work and acceptance criterion |
|---|---|
| Language evaluation and collections | Map each rule to a capability-tagged conformance case or a named open discrepancy. Add strict-level, projection and effect-order cases, including a skipped branch that would raise. Compare packed and general representations for shape, value, group order, repeated indices and errors. A deliberately reordered effect or a dropped duplicate index must fail the relevant test. |
| Optimized reductions | Use materialized products followed by the native packed sum as the float-dot reference. Exercise serial and threaded paths on both sides of each dispatch boundary, with cancellation and signed zero. Compare result bits for the stated finite-input domain, including the sign of zero. Specify behavior for nonfinite inputs separately. Qualify each CPU, board or FPGA path for its declared widths before extending the equivalence claim to it. [Reduction contract](correctness.md#arrays-collections-and-reductions) |
| Runtime and host boundaries | Inject allocation failure during construction, then evaluate another expression in the same interpreter. Exercise timer and IPC callback ordering, SQL NULL and decimal conversion, and Parquet column alignment through aliases. Compare the resulting state, type and effects as well as the value or error kind. Track native allocation and foreign-interface safety obligations by the code paths exercised. [Runtime boundaries](correctness.md#runtime-boundaries) |
| Journal implementation refinement | Relate the parser for physical WAL frames, filesystem sync and historical database commit to their abstract transitions, including the recovery decision for a malformed closing journal. [Recovery model](assets/verification/Recovery.lean) |
| Monetary postings | This is a separate application decision. Before implementation, agree on transaction identity, authorization, currency units and rounding with the intended ledger owner. Acceptance requires balanced postings per currency, unchanged balances after rejection, one posting for a retried identity, and independent reconciliation after restart. [Proposed posting contract](correctness.md#financial-postings-as-a-proposed-application-contract) |

For each milestone, keep the contract, target profile, assumptions, reproducible check and remaining gaps together. When a counterexample appears, reduce it to a Klong regression program, reproduce it on the current binary, then fix the runtime and rerun the same program. A release claim should state whether its evidence is a regression test, a bounded model check, a theorem about a model, or a proof about the implementation.

## Planned

None of the following exists.

* **A WebAssembly build of the emitted C.** `kg compile wasm` emits freestanding C99 plus a `.mjs` loader (`--emit-only`) and invokes `clang --target=wasm32` (`KLONG_WASM_CC`) when an LLVM `wasm-ld` toolchain is available. The WebAssembly import module name of an extern is reserved for it (see [Compiling Klong to C](embedded.md)).
* **Testing against real kdb+.** The IPC code would be run against a kdb+ server and client, which has not been done (requires a licensed kdb+ installation).
* **Broader native CI.** The correctness workflow exercises the desktop CLI and the runtime arithmetic crate. The full Rust workspace, firmware builds and physical boards have separate qualification procedures. [Contributing](contributing.md#what-ci-runs)
