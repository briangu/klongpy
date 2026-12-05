# Building and Running

This page covers building the native Klong runtime from source on a desktop computer, running the `kg` program (a REPL, `-e`, and files), the build options, and running the shared conformance suite against it. It is for anyone who wants to try the native runtime before putting it on a board. For what the runtime is, start with the [overview](index.md).

Conditions for the measured figures: an Apple M2 Ultra desktop, 2026-11-16, `cargo build --release`. Paths are relative to the root of the KlongPy repository.

## Install for everyday use

From the repository root, install the desktop command into Cargo's binary directory (usually `~/.cargo/bin`). With that directory on your `PATH`, the following commands work from any directory.

```sh
cargo install --locked --path native/klong-cli
kg -e '+/!100'
kg
```

The expression prints `4950`. The last command opens the REPL. Use `kg trades.kg` to run a file. At the prompt, `.ver()` shows the platform, integer and float widths, and the features the runtime advertises. For Python packages, callbacks or data frames, use `kgpy` from your Python environment.

### Build for a board

For the repository's Raspberry Pi Pico (RP2040) firmware, install the Pico SDK and Arm toolchain as described in `native/boards/pico-bench/README.md`, then run one command from the repository root.

```sh
native/boards/pico-bench/build.sh
```

The script links the firmware, writes `native/boards/pico-bench/build/klong_pico_bench.uf2`, and reports flash use and the RAM available for the heap.

For your own firmware, build `klong-ffi` for the processor and link the static library into your SDK application. These commands select the Pico and enable its C driver interface.

```sh
rustup +stable target add thumbv6m-none-eabi
cargo +stable build --manifest-path native/Cargo.toml --locked --release -p klong-ffi --target thumbv6m-none-eabi --no-default-features --features pico,cfun
```

The archive is `native/target/thumbv6m-none-eabi/release/libklong_ffi.a`. The board SDK supplies the clock, console and allocator. Other boards provide the same platform interface and select the Rust target for their processor. [Porting guide](porting.md)

### An FPGA attached to a board

The Pico runs Klong and owns its data. A board driver can supply a fixed-shape operation through `klong_extern_register`; a Klong program binds that symbol with `.extern`. The driver knows the physical connection and the bitstream's kernel signatures. A capability probe can select the CPU implementation when the board is alone or the loaded image lacks the kernel. Once the driver submits a request, a completion error must reach the caller before it decides whether retrying is safe.

The executable example in `tests/v2/programs/attached/` routes one four-integer block in `route.kg`. The reduction in `energy.kg` runs on the CPU and compiles to an HLS kernel. The build test links the real board C ABI to the generated kernel in C simulation and counts submissions. A physical deployment supplies the board-specific transport and matching bitstream. The current `cfun` interface in `native/klong-ffi/include/klong.h` requires the default 64-bit Klong numeric widths.

### Choosing features

| Product | Table operations | SQL and persistence | Attached accelerator |
|---|---|---|---|
| Desktop `kg` | Included by default | DuckDB included by default | Optional driver and compatible kernel |
| Table-only build | Portable in-memory columns and keyed updates | Omitted | Independent of tables |
| Small firmware | Opt in when RAM permits | Omitted | Link only drivers the board uses |
| FPGA kernel | Fixed-size numeric inputs from the host | Host handles queries | Synthesized entry point |

A desktop install includes `duckdb`, which enables `tables`. Build a portable table CLI from the repository root with `cargo build --locked --manifest-path native/Cargo.toml --release -p klong-cli --no-default-features --features tables`. For a Pico with tables and C driver callbacks, select `--no-default-features --features pico,tables,cfun` on the `klong-ffi` build above. The same column lookup, insertion, and key-update operations run on both targets. On macOS, the desktop default also enables `metal` for native GPU arithmetic. [Other build flags](#feature-flags)

### Running kg from a coding agent or CI job

Run `kg --capabilities` on the executable your job will invoke. It writes one JSON object with the runtime version, platform, numeric widths, and compiled features. In a Klong program, `.ver()` returns the same data as a dictionary. A driver can probe attached devices separately.

The `int` field gives the machine width. The `bigint` entry in `features` tells you whether exact integer arithmetic can promote beyond that width. For example, on an int64 build, `.exactmul(9223372036854775807;2)` returns `18446744073709551614` with bigint and raises `range` on a fixed-width build.

Pass a file and its arguments as an argument vector. For example, `["kg", "report.kg", "--date", "2026-11-19"]` makes `.a` equal to `["--date" "2026-11-19"]` in the script. Use `.p(.json(result))` in the file for output a caller can parse. Scripts and `-e` run without a terminal. The process exits with status 0 on success, 1 for a language error, and 2 for an unknown option. Runtime errors with a source location go to standard error.

An editor or agent can send an unsaved buffer to `kg lint -` over standard input. The linter writes findings and a summary to standard output. A warning can accompany exit status 0. Use `kg ast -e EXPR` to see how the parser groups an expression. For example, a leading minus applies to the sum in `-1+2`.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ printf '%s\n' '-1+2' | kg lint -
<stdin>:1:1: W010 a leading - negates everything to its right: -1+... is -(1+...)
0 errors, 1 warning in 1 file
$ kg ast -e '-1+2'
(m "-" (d "+" (num 1) (num 2)))
$ printf '%s\n' '.p(.json(.a))' > args.kg
$ kg args.kg --date 'two words'
["--date","two words"]
```

Use `kg check FILE` when a program needs to compile to C or an FPGA kernel. It checks the static profile. For general Klong code, run the relevant program or test after linting. [Lint rules and exit codes](../lint.md) · [Static profile](../static-profile.md)

## Prerequisites

The standalone desktop build needs a Rust toolchain with Cargo, a C++ compiler, and a native linker for the bundled DuckDB build. Cargo resolves the dependencies from the workspace lockfile. Python is used by the conformance runner, the scripts that talk to a board, and the tests that connect the runtime to KlongPy.

## Build

```sh
cargo build --manifest-path native/Cargo.toml --locked --release
```

This builds the native workspace. Its programs in `native/target/release/` include the following.

| Program | What it is |
|---|---|
| `kg` | the runtime on the desktop: a REPL, `-e EXPR`, and running a file |
| `klong-sim` | a simulated board with the serial console, see [Serial Console and Upload](console.md) |

The examples on this page, and on the other pages of this section, use `kg` and `klong-sim` by name. Put the release directory on your `PATH` for the shell you work in:

```sh
export PATH="$PWD/native/target/release:$PATH"
```

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg -e '1+1'
2
$ kg -e '+/!100'
4950
```

## Running

`kg` takes one of these forms.

| Form | What it does |
|---|---|
| `kg` | read-eval-print loop on standard input |
| `kg -e EXPR` | evaluate `EXPR`, print its value |
| `kg FILE [ARG ...]` | run a file with verbatim arguments available in `.a` |
| `kg help TOPIC` | look up a bundled operator or library function offline (source builds after RC1) |
| `kg --capabilities` | print the installed features as JSON |
| `kg --system-config host.kg FILE [ARG ...]` | run a startup configuration, then the application |
| `kg --dump-ast FILE` | print the canonical parse tree of a file and exit |
| `kg --conformance` | the runner protocol of the conformance suite: the program is read from standard input |

Start with `kg help median` if you know what you want to calculate. It searches operator glyphs and titles, the desktop Parquet table constructor, and the signatures and descriptions from the bundled math, statistics, and eigenvalue libraries. Matching uses case-sensitive substrings. Quote topics containing spaces or shell metacharacters. Search again by qualified name to narrow the results.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg help 'nstat.M(D)'
nstat.M(D)
    median of data set D
    .l("nstat");nstat.M([1 9 3])  -->  3
$ kg -e '.l("nstat");nstat.M([1 9 3])'
3
```

Use the REPL when several expressions share data. Each `kg -e` invocation starts a fresh session. A file keeps the whole calculation together. For example, save `trades::.table(.a@0)` and `.p(+/trades@"qty")` on separate lines in `volume.kg`. Run `kg volume.kg trades.parquet` to print total volume for a tape with a numeric `qty` column. [Create a sample Parquet tape](../fast_columnar_database.md#open-a-read-only-parquet-table)

`kg --help` (or `-h`) prints the forms and every option and exits with status 0; `kg --version` prints the version. An option that `kg` does not know prints the same text on standard error and exits with status 2. The output:

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg --help | head -n 1
usage: kg [OPTIONS] [FILE [ARG ...] | -e EXPR | --conformance | --dump-ast FILE]
$ kg --version | cut -d. -f1
kg 2
```

`klong-sim` has the same two options:

<!-- check-docs: requires-file native/target/release/klong-sim; path native/target/release -->
```console
$ klong-sim --help
usage: klong-sim [OPTIONS]

A simulated board: the real serial console on standard input and output.
  --pty                 serve a pseudo-terminal instead; the first output line is `pty: DEVICE`
  --check-complete      read one entry per line as hex digits, answer complete, incomplete or error
  --dumb                no echo, no editing
  --crlf                end output lines with CR LF
  --no-fs               a board without a file system
  --fs-bytes N          size of the RAM file system (default 8M)
  --heap-limit N        heap budget of the program (default: none)
  --stack-budget N      set the limits as a board with a task stack of N bytes would
  --stack N             native stack of the evaluating thread (default 64M)
  --strict N            strict level 0, 1 or 2
  --max-line N          longest input line
  --max-entry N         longest multi-line entry
  --max-run N           longest program sent with ^A run
  --max-file N          longest file sent with ^A put or ^A hex
  --timeout-ms N        a transfer with no byte for this long is abandoned
  -h, --help            print this text and exit
  --version             print the version and exit
Sizes take the suffixes K and M. End of input ends the program.
```

### `-e`

`-e` evaluates an expression and prints its value in the form the REPL uses, so a string is shown with its quotes. Output that the program writes with `.p`, `.d` and `.w` comes first. An error is printed to standard error, with the position and the source line, and the exit status is 1.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg -e '.p("sum of squares");+/{x*x}'"'"'!10'
sum of squares
285
$ kg -e '1+"a"'
1:2: type error: cannot apply + (Plus) to integer and string
  1+"a"
   ^
$ kg -e '1+"a"' 2>/dev/null; echo $?
1
```

### The REPL

With no argument `kg` reads one line at a time from standard input and evaluates each line as a program. The prompt is two blanks. A value is printed after the prompt, an error goes to standard error and the loop continues. The line `]q` or the end of input leaves.

There is no line editing, no history and no continuation: a definition has to fit on one line. (The [serial console](console.md) of a board has all three.) While the REPL waits for a line it still runs timers and serves IPC connections, so a `kg` that was told `.srv(...)` is a working server.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ printf 'x::5\nx*x\n"abc"\n1%%0\n]q\n' | kg | grep -v '^ *$'
  5
  25
  "abc"
  :undefined
```

The two leading blanks are the prompt. The last prompt, before `]q`, is removed by the `grep`.

### System configuration

Pass a trusted Klong program with `--system-config FILE`. It runs once in the application interpreter before a script, expression or REPL. Its last expression must return a dictionary with `"format"` set to `"kg.system.v1"`. The CLI binds that dictionary to `.sysconfig`. With no startup file, `.sysconfig` is an empty dictionary. A syntax error, an unsupported format or an invalid setting stops startup before the application runs.

A tiny system model can describe the caches accessible from the cores running the program. This example describes one M2 Ultra performance cluster.

```klong
l2:::{;"level";2;"kind";"unified";"scope";"performance_cluster";"capacity_bytes";16*1048576;"shared_by_cores";4}
:{;"format";"kg.system.v1";"facts";:{;"cpu";:{;"caches";[;l2]}}}
```

```sh
kg --system-config host.kg analytics.kg trades.parquet
```

Each entry in `facts.cpu.caches` describes **one cache instance**. Supply its level, kind (`data`, `instruction` or `unified`), sharing scope, byte capacity and count of physical cores that share it. For the benchmark on Milan the corresponding instance is a 96 MiB unified L3 shared by eight cores in one core complex. Supply one data or unified cache per known level on the selected execution path. Levels can be omitted when unknown. Placement and affinity remain under OS control.

The standalone CPU dot kernel uses the combined input size, the sharing-core count of the lowest data-capable level that fits, the CPU budget and an internal minimum of 65,536 pairs per worker. An optional deployment constraint, `runtime.threads`, caps CPU dot workers and sets the initial DuckDB thread count for new databases and Parquet readers. Heap-limited and fault-injected sessions keep the serial dot kernel. [Worker-count formula and measured crossover examples](../performance.md#how-kg-chooses-dot-workers-from-a-cache-model)

Other code can query additional facts in `.sysconfig`. A producer may include a `model_snapshot` SHA-256 fingerprint. The model runs as Klong code and relative `.l("./...")` imports resolve from its directory. A future CompuTwin adapter can supply these facts to the same runtime policy. Earlier explicit dot profiles remain supported for compatibility. [Two model examples and benchmark](https://github.com/briangu/klongpy/tree/main/examples/stocks/analytics#portfolio-exposure-from-a-hardware-model)

### Running a file

`kg FILE` runs the file and prints only what the program writes. It does not print the value of the last statement. The remaining arguments are available as the list of strings `.a`. After the file has run, `kg` keeps going while there is something to wait for: a timer, a server that listens, a queued call. It exits when there is not.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ cat > hello.kg <<'EOF'
> greet::{.p("hello, ",x)}
> greet'.a
> EOF
$ kg hello.kg world klong
hello, world
hello, klong
```

An error stops the file, is printed in the same form as above, and the status is 1. The line and column are those of the file.

### Strict levels

`--strict N` (0, 1 or 2) sets the [strict level](../strict.md) before the program is parsed, as `.strict(N)` does.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg -e 'zz'
:zz
$ kg --strict 2 -e 'zz'
1:1: name error: undefined: zz
  zz
  ^^
```

## Options

Options go before `FILE` or `-e`. Sizes accept the suffixes `K` and `M` (1024 and 1048576).

| Option | Meaning |
|---|---|
| `--strict N` | strict level 0, 1 or 2 |
| `--heap-limit BYTES` | the program may allocate at most this much above the interpreter's own state; going over is a `memory` error. The default is no limit. 16 KiB are held back so that the error can be reported |
| `--max-depth N` | the most nested evaluations (one Klong call is two or three) before a `range` error. The default is 512 |
| `--steps N` | stop after about `N` function calls and adverb iterations with an `interrupt` error (a guard against a runaway loop) |
| `--stack BYTES` | the native stack of the thread that evaluates. The default is 64M. Three quarters of it can be used before a `range` error |
| `--stack-budget BYTES` | configure the limits as a board whose task has a stack of this size would, see [memory and stack](#memory-and-stack) |
| `--max-nest N` | the most levels of nested lists. The default is 128 |
| `--stats` | after the run, print the peak heap, dot pool size, deepest nesting and stack use on standard error |
| `--bench N` | with `-e`: time `N` runs of the expression and print the best on standard error, in nanoseconds |
| `--memfs` | the file functions work on an empty file system in memory, not on the real files (for fuzzing) |
| `--fail-every N` | make every `N`th large allocation fail, to test out-of-memory handling |
| `-h`, `--help` | print the usage and exit with status 0 |
| `--version` | print the version and exit |

For native CPU dot products, `KLONG_NUM_THREADS` caps the worker pool at 1–8 available CPUs. With eight CPUs, `+/a*b` first uses the pool at 524,288 float pairs. A value of 1 keeps the calculation on the calling thread. [Threading policy and timings](../performance.md#size-dependent-threading-in-standalone-kg)

`.l` looks first beside the file containing the load, or in the working directory at the prompt. It then searches the directories in `KLONGPATH` followed by the bundled library. `KLONGPATH` defaults to `.:lib` on Unix and `.;lib` on Windows. Separate entries with colons on Unix and semicolons on Windows.

## The embedded library

The thirteen library files of `klongpy/lib` (`checks`, `csv`, `edt`, `eigenv`, `help`, `huffman`, `math`, `nstat`, `print`, `set`, `spline`, `time`, `util`) are part of the program as text, and `.l` loads them by name. A file of the same name on the load path is used in preference. In a build with IPC the management library `mgmt` is carried too, see [Management Node](management-node.md).

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg -e '.l("nstat");.p(nstat.mu([1 2 3 4]));.p(nstat.sd([1 2 3 4]))'
2.5
1.1180339889579018
"1.1180339889579018"
$ kg -e '.l("nosuch")' 2>&1 | sed -n '1s/ (looked for.*//p'
1:1: system error: file does not exist: nosuch
```

(The message goes on to list the places `.l` looked in; the example cuts it after the name.)

(The third line is the value of the expression, which `-e` prints.) Loading costs heap, because parsed code takes 20 to 30 bytes per byte of source, but a load reads one statement at a time, so the peak is about what stays: `.l("csv")` peaks at about 35 KB, `.l("math")` at about 141 KB and `.l("nstat")`, which loads `math`, at about 281 KB (a whole-file load needed 50 KiB, 495 KiB and 1.04 MiB): the functions of a loaded file are kept as the place of their text and parsed when called. `.mem()` returns `[in use, peak, limit]` in bytes. The desktop interpreter uses about 20 KiB after start-up, and `nstat` takes the peak over 250 KB. The exact numbers change a little from run to run and between builds, so the transcript tests them:

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg -e '(.mem()@0)<(24*1024)'
1
$ kg -e '.l("nstat");(.mem()@1)>250000'
1
```

## Feature flags

The workspace has these cargo features. They are chosen when you build, for example `cargo build --release --features int32,float32` in `native/klong-cli`.

| Feature | Crates | Effect |
|---|---|---|
| `int32` | `klong-cli`, `klong-sim`, `klong-board`, `klong-ffi` | integers are 32 bits wide and wrap at that width |
| `float32` | the same | floats are 32 bits wide and print with the digits of a 32-bit float |
| `files` | `klong-rt`, `klong-board`, `klong-ffi` (default on) | channels, `.l` of files and the file functions; needs a file system from the platform |
| `lib` | the same (default on) | the thirteen library files as text in the program (about 42 KiB) |
| `timers` | `klong-rt`, `klong-ffi` (default on in `klong-ffi`) | `.timer` and `.timerc` |
| `ipc` | `klong-rt` | `.cli .clid .clic .clit .srv .async` and the `.srv.*` hooks, and the `mgmt` library |
| `binary-files` | `klong-cli` (default on), `klong-host` | local binary file I/O, durable sync, little-endian integer encoding and CRC32 |
| `sqlite` | `klong-cli` (default on), `klong-host` | bundled SQLite for local SQL databases |
| `compress` | `klong-rt`, `klong-ipc` | compress large messages when sending (decompression is always there) |

`klong` and `klong-sim` are built with `timers`, `ipc` and `compress` always on, and with `files` and `lib` on. The two width features are the ones you switch: `klong-cli` and `klong-sim` pass them down, so a narrow host build is

```sh
cd native
cargo build --release -p klong-cli --features int32,float32 --target-dir target/narrow
```

A narrow build wraps integers at 32 bits and computes floats in 32 bits:

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg -e '2147483647+1'
2147483648
$ kg -e '9223372036854775807+1'
-9223372036854775808
$ kg -e '.ver()@"int"'
64
```

The default build is 64 bits wide, as the first two lines show: `2147483647+1` is an ordinary number and `9223372036854775807+1` wraps. In the narrow build `.ver()` reports `["int" 32] ["float" 32]`, `2147483647+1` is `-2147483648`, and `1%3` prints `0.33333334`. (This paragraph is not a checked transcript: only the default build is run for the examples.)

Two integers within the build width wrap at it, with no error. As in KlongPy, an integer beyond 64 bits is exact: a long literal, a scalar `^` of two integers, and an operand beyond 64 bits in `+ - * < > = | &`. For two integers with a bigint operand, `:%` truncates the exact quotient toward zero and `!` returns the signed remainder. Use `.exactdiv(a;b)` for an exactly divisible integer pair. The native runtime implements big integers with the `num-bigint` crate behind the cargo feature `bigint`, which is on for `klong-cli` (the `kg` binary) and the Python extension. A result that fits goes back to an ordinary integer; ordinary integers stay machine integers, and the feature costs `fib(24)` about 2 percent. A board build leaves the feature off (it adds 22 KB of flash on `thumbv6m-none-eabi` and `thumbv7em-none-eabihf` and 32 KB on `riscv32imac-unknown-none-elf`), and there an integer literal that does not fit the build is a `syntax` error (`malformed number`); `klong-board` and `klong-ffi` have the feature `bigint` for a build that has the flash. See [How it relates to KlongPy](index.md#how-it-relates-to-klongpy).

`strings` and `dicts` exist as features of `klong-core` but do not remove anything yet.

## Memory and stack

The runtime recurses on the native stack of the thread that evaluates, and it allocates from one heap. Both are bounded so that running out is an error at the prompt and not a crash.

* **Heap.** `--heap-limit BYTES` gives the program a budget. A program that goes over it fails with `memory error: out of memory`, and the interpreter stays usable.
* **Recursion.** Without `--stack-budget` the limit is `--max-depth`, 512 nested evaluations. A Klong call is two or three evaluations, so a function can call itself about 160 times deep with the defaults. `--max-depth` and `--stack` raise it.
* **Stack budget.** `--stack-budget BYTES` sets the limits the way a board with a task stack of that size would: recursion is checked against the real stack address and a quarter of the budget is kept for leaf work. This is how you check on the desktop whether a program fits a board.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg --heap-limit 100K -e '!1000000'
1:1: memory error: out of memory
  !1000000
  ^^^^^^^^
$ kg -e 'f::{:[x<1;0;1+f(x-1)]};f(150)'
150
$ kg -e 'f::{:[x<1;0;1+f(x-1)]};f(200)'
1:17: range error: expression nested too deeply
  f::{:[x<1;0;1+f(x-1)]};f(200)
                  ^^^
  called from 1:15: f::{:[x<1;0;1+f(x-1)]};f(200)
  called from 1:24: f::{:[x<1;0;1+f(x-1)]};f(200)
  hint: the evaluation depth limit was reached
$ kg --max-depth 100000 -e 'f::{:[x<1;0;1+f(x-1)]};f(5000)'
5000
$ kg --stack-budget 64K -e 'f::{:[x<1;0;1+f(x-1)]};f(20)'
20
$ kg --stack-budget 64K -e 'f::{:[x<1;0;1+f(x-1)]};f(40)' 2>&1 | tail -1
  hint: the native stack budget of this build is used up
$ kg --steps 1000 -e '{1}{x+1}:~0'
1:1: interrupt error: interrupted
  {1}{x+1}:~0
  ^^^^^^^^^^^
```

The figures in the stack-budget lines are for this 64-bit host. The span of a stack-budget error marks the evaluation that crossed the limit, and which one that is depends on how much stack each step of the build uses, so the example shows only the last line of the error, which is the same `range error: expression nested too deeply` as above with the position that this build reached; the span of a `--max-depth` error does not depend on the build. On a 32-bit board a level of Klong recursion costs about 0.85 KiB: 864 bytes by the frames of the thumbv6m image, against about 0.8 to 2 KiB on the host. The stack budget is used as `bytes` less what is kept below the deepest level (a quarter by default; a board can say, `Config::for_stack_keep`: the Pico keeps 16 KiB of a 108 KiB budget), so 64 KiB gives about 57 levels and 256 KiB about 228 at the default.

With `--stats` the program reports what it used, on standard error: the peak heap, the heap in use, the limit and the number of refused allocations (`heap: peak 23174 bytes, in use 15679 bytes, limit 0, refused 0` for the program below; the heap numbers vary a little), the deepest nesting of evaluations and the native stack. The heap figures are bytes requested from the allocator and include the interpreter's own state of about 15 KiB on the desktop.

<!-- check-docs: requires-file native/target/release/kg; path native/target/release -->
```console
$ kg --stats -e '+/!1000' 2>&1 | grep -v -e '^heap' -e '^stack'
499500
dot pool: 0 workers
depth: 3 nested evaluations at most
```

The last line it prints is the native stack, such as `stack: 768 bytes of native stack at most`. The number depends on how `kg` was built.

## Running the conformance suite

The language is checked by the cases in `conformance/cases`, which KlongPy and the native runtime both run (see the repository's `conformance/README.md` for the case format). Each case runs a program in a fresh interpreter and compares the printed value, the console output and the kind of the error. `native/scripts/conformance.py` runs the cases that the default build declares, with the `kg --conformance` protocol, one process per case, and prints counts per file and a total.

In the commands below, `python` is the interpreter you use for KlongPy, and the scripts are in the repository.

<!-- check-docs: requires-file native/target/release/kg; link native conformance -->
```console
$ python native/scripts/conformance.py | tail -1 | cut -c1-40
total                         2296  2296
```

Run it without `tail` to see the count for each file. The desktop passed all 2296 cases on 2026-11-29. `--narrow` runs the cases that a build with `int32,float32` declares, and `KLONG_NATIVE` names the binary to test:

```sh
KLONG_NATIVE=native/target/narrow/release/kg python native/scripts/conformance.py --narrow
```

The narrow build passed all 1561 applicable cases on 2026-11-29. The parse trees of the golden files match too: `python conformance/run.py --trees --cmd native/target/release/kg` reported `170 of 170 trees match`. The same suite runs through the serial console of a simulated board and of a real one, see [Serial Console and Upload](console.md).

Not every case runs on every build. A case carries tags, and a build runs the cases whose tags it declares. The desktop binary declares `bigint`; a build without the feature leaves it out (it wraps), and so do all builds leave out `torch-only` and `kgpy-only` (KlongPy's own), `desktop` (Python interop, databases, web) and the `timers` and `ipc` tiers, which have no cases. The narrow build also leaves out `float`, `string-fmt` and `width64`, the cases that pin 64-bit results.

The native tests that need KlongPy (`tests/test_native_conformance.py`, `tests/test_native_ipc.py`, `tests/test_native_mgmt.py`) skip themselves when `native/target/release/kg` does not exist, so building the binary turns them on. On the machine of the conditions above 96 passed and 11 were skipped; the 11 need a PeachQ executable (a kdb+-compatible q implementation), see [IPC and Timers](ipc.md). `cargo test --release --workspace` in `native/` runs the Rust tests.

## Sizes and speed

Conditions: an Apple M2 Ultra desktop, 2026-11-16, nightly `rustc` 1.90.

**Programs on the desktop** (`ls -l`; the `release` profile, and the `min-size` profile that `cargo build --profile min-size -p klong-cli` selects: opt-level `z`, LTO, one code generation unit, `panic = "abort"`, stripped):

| Build | `kg` size |
|---|---|
| `release` | 1,566,816 bytes |
| `min-size` | 753,808 bytes |
| `min-size`, `int32,float32` | 753,824 bytes |

The width features do not change the size of a 64-bit program in any useful way. They matter on 32-bit targets, where they halve the size of a value (16 to 8 bytes) and remove the 64-bit arithmetic.

**Images for boards** (`sh native/scripts/measure.sh` builds these; the numbers here are from `cargo +stable build -p klong-board --profile min-size --target TARGET` and `native/scripts/sections.py`, bytes; `klong-board-image` is the board skeleton with the console, linked but not bootable):

| Target | Features | `.text` | `.rodata` | flash |
|---|---|---|---|---|
| `thumbv7em-none-eabihf` | `files`, `lib` | 176,788 | 72,656 | 249,464 |
| | `files`, `lib`, `int32`, `float32` | 162,564 | 72,440 | 235,024 |
| | none | 167,188 | 29,676 | 196,884 |
| `riscv32imac-unknown-none-elf` | `files`, `lib` | 218,990 | 109,092 | 328,102 |
| | `files`, `lib`, `int32`, `float32` | 205,518 | 107,984 | 313,522 |
| | none | 207,056 | 63,664 | 270,740 |

Two cargo features of `klong-core` are on for the desktop binary (`klong-cli`, and the Python extension) and off for these images. `bigint` (exact integers beyond 64 bits, with the `num-bigint` crate) adds 22.6 KB of flash on `thumbv6m-none-eabi`, 22.3 KB on `thumbv7em-none-eabihf` and 32.4 KB on `riscv32imac-unknown-none-elf`, more than a board is given for it, so the boards keep the range error (`klong-board` has the feature `bigint` for a build with the flash). `diag` (the parser's warnings and the hints of its errors, the whole-operand text of an operator's error, the description of a function value) is left out for flash too. Measured on 2026-11-18, `klong-board-image` without either: 309,092 bytes on `thumbv6m-none-eabi`, 299,168 on `thumbv7em-none-eabihf` and 395,220 on `riscv32imac-unknown-none-elf`, which is 5.7, 6.0 and 7.5 KB more than before the behaviours that KlongPy's tests found (`.fmt` with a template alone, an index vector that holds a float, and the like) and the messages.

These images have no IPC and no timers. IPC adds about 42 KB on `thumbv7em` and 59 KB on `riscv32imac`, timers 1.7 and 2.5 KB, and the `mgmt` library 12.6 KB. The firmware for the [ESP32-P4](esp32-p4.md) is 692 KB (691,328 bytes flashed), but it is built with `opt-level` 3 and carries ESP-IDF.

**Speed.** `kg --bench N -e PROGRAM` times repeated execution in one process. The [Performance guide](../performance.md) records the workloads, builds and hardware used in desktop comparisons. On an ESP32-P4 image tested during development, `fib(24)` took 4.2 seconds. [ESP32-P4](esp32-p4.md)
