# Browser Playground (WebAssembly)

Run Klong directly in your browser with zero server round-trips. Everything runs locally in WebAssembly on two complementary paths:

1. **Interactive Klong Evaluator (`klong_wasm.wasm`)** — the full Rust `klong-core` and `klong-rt` interpreter compiled to `wasm32-unknown-unknown` with persistent session state, in-memory `MemFs`, columnar tables (`.table`, `.aj`), exact arithmetic (`.exactdot`, `.exactround`), heap tracking (`.mem()`), and the bundled standard library (`nstat`, `math`, `csv`, `set`, `spline`, `util`).
2. **Static Profile Ahead-of-Time Compilation (`kg compile wasm`)** — Klong kernels in the [static profile](static-profile.md) compiled to freestanding C99 and linked to standalone `.wasm` modules with `clang --target=wasm32` and `wasm-ld`.

<div id="klong-playground" class="kg-playground-root">
  <p>Loading the offline WebAssembly playground… (Requires a browser with WebAssembly ES modules enabled.)</p>
</div>

## Using the interactive session

- Type or select a preset expression in the editor and press **Ctrl+Enter** (or **Cmd+Enter** on macOS) or click **Run**.
- Definitions (`a::...`, `f::{...}`) and `.l(...)` module loads persist across runs until you click **Reset Session**.
- Switch to the **Static Profile (`kg compile wasm`)** tab to execute precompiled `mavg.wasm`, `fir.wasm`, and `pid.wasm` modules side by side with their generated freestanding C99 source.

## Compiling your own Klong module to WebAssembly

Programs inside the [static profile](static-profile.md) compile directly to standalone `.wasm` binaries and ES module loaders:

```bash
kg compile wasm -o dist/ examples/embedded/mavg.kg
kgpy compile wasm -o dist/ examples/embedded/fir.kg
```

Each invocation writes `<name>.c`, `<name>.h`, `klong_rt.h`, `<name>.mjs`, and (when a `wasm32`-capable `clang` + `wasm-ld` toolchain is available) `<name>.wasm`. Use `--emit-only` to generate the freestanding C99 and `<name>.mjs` loader without invoking `clang`.

From JavaScript (browser or Node.js), import the generated `<name>.mjs` module:

```javascript
import { instantiate } from "./mavg.mjs";

const mavg = await instantiate(new URL("./mavg.wasm", import.meta.url));
console.log(mavg.step(4.0));   // 1
console.log(mavg.step(8.0));   // 3
console.log(mavg.step(12.0));  // 6
```

Programs with `.extern` declarations import their functions from the WebAssembly `"env"` module:

```javascript
import { instantiate } from "./pid.mjs";

const pid = await instantiate(new URL("./pid.wasm", import.meta.url), {
  env: {
    read_adc: (channel) => 0.3,
    write_pwm: (channel, duty) => 0,
  },
});
console.log(pid.step(0.31));
```

## Rebuilding the playground assets from source

```bash
.venv/bin/python3.12 native/klong-wasm/build_assets.py
```

See [Compiling Klong to C](embedded.md) and [Native Runtime](native/index.md) for details on the underlying static compiler and runtime.
