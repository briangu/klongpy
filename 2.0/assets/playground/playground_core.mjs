// Pure ES module shared by the klongpy.org browser playground and Node.js tests.
// Zero external dependencies; resolves local assets relative to import.meta.url or a supplied baseUrl.

export const PRESETS = [
  {
    id: "basics",
    label: "Array Basics (+/1+!5)",
    code: "a::1+!5;\n[;a;+/a;a*a]",
    description: "Build a 1..5 vector, sum with +/, and square elementwise.",
  },
  {
    id: "fibonacci",
    label: "Fibonacci Recursion",
    code: "fib::{:[x<2;x;fib(x-1)+fib(x-2)]};\nfib(20)",
    description: "Recursive Klong function evaluated in the native Rust engine.",
  },
  {
    id: "nstat",
    label: "Statistics (.l(\"nstat\"))",
    code: ".l(\"nstat\");\nx::[12.5 14.0 11.8 15.2 13.7 16.1 14.8];\n[;nstat.mu(x);nstat.sd(x);nstat.M(x)]",
    description: "Load the bundled nstat module from MemFs and compute mean, stddev, and median.",
  },
  {
    id: "tables_aj",
    label: "Tables & As-Of Join (.aj)",
    code: "trades::.table(:{[\"sym\" [\"AAPL\" \"MSFT\" \"AAPL\" \"AAPL\" \"GOOG\"]] [\"ts\" [100 105 120 150 200]] [\"qty\" [10 20 30 40 50]]});\nquotes::.table(:{[\"sym\" [\"AAPL\" \"AAPL\" \"AAPL\" \"MSFT\"]] [\"ts\" [110 120 120 100]] [\"bid\" [150 151 152 300]]});\nj::.aj(trades; quotes; [\"sym\" \"ts\"]);\n[;(#j);(j@\"sym\");(j@\"bid\")]",
    description: "Construct columnar tables and run an as-of join (.aj) across symbol and timestamp.",
  },
  {
    id: "exact_quant",
    label: "Exact Quant (.exactdot / .exactround)",
    code: "p::[100025 99980 100110];\nq::[250 -100 150];\n[;.exactdot(p;q);.exactround(2675; 10; :even);.exactround(-2675; 10; :even)]",
    description: "Zero-overflow integer dot product and banker's rounding.",
  },
  {
    id: "mavg",
    label: "Moving Average (mavg.kg)",
    code: "buf::[0.0 0.0 0.0 0.0];\npos::0;\nstep::{buf::buf:=x,pos;pos::(pos+1)!#buf;(+/buf)%#buf};\nstep'[4.0 8.0 12.0 16.0 20.0]",
    description: "Stateful 4-sample moving average matching examples/embedded/mavg.kg.",
  },
  {
    id: "math_mem",
    label: "Math & Memory (.mem / .now)",
    code: ".l(\"math\");\n[;sin(0.5);.mem()]",
    description: "Load bundled math library and inspect live WASM dlmalloc heap stats.",
  },
];

export const STATIC_DEMOS = {
  mavg: {
    id: "mavg",
    label: "mavg.kg (Stateful 4-sample moving average)",
    klongSource: "examples/embedded/mavg.kg",
    description: "Compiled ahead of time via `kg compile wasm` to freestanding C99 + mavg.wasm (20-byte state struct).",
  },
  fir: {
    id: "fir",
    label: "fir.kg (16-tap FIR filter, 256 -> 241 floats)",
    klongSource: "examples/embedded/fir.kg",
    description: "Compiled ahead of time via `kg compile wasm` with array marshalling via Float32Array.",
  },
  pid: {
    id: "pid",
    label: "pid.kg (PID controller with .extern imports)",
    klongSource: "examples/embedded/pid.kg",
    description: "Compiled ahead of time via `kg compile wasm` with WebAssembly `env` imports for read_adc / write_pwm.",
  },
};

export async function readBinary(bytesOrUrl) {
  if (bytesOrUrl instanceof Uint8Array) return bytesOrUrl;
  if (bytesOrUrl instanceof ArrayBuffer) return new Uint8Array(bytesOrUrl);
  if (typeof bytesOrUrl === "string" || bytesOrUrl instanceof URL) {
    if (typeof process !== "undefined" && process.versions && process.versions.node) {
      const isFileUrl = bytesOrUrl instanceof URL && bytesOrUrl.protocol === "file:";
      const isPlainPath = typeof bytesOrUrl === "string" && !/^https?:/i.test(bytesOrUrl);
      if (isFileUrl || isPlainPath) {
        const { readFile } = await import("node:fs/promises");
        return new Uint8Array(await readFile(bytesOrUrl));
      }
    }
    const res = await fetch(bytesOrUrl);
    if (!res.ok) {
      throw new Error(`Failed to fetch ${bytesOrUrl}: ${res.status}`);
    }
    return new Uint8Array(await res.arrayBuffer());
  }
  throw new TypeError("readBinary expects Uint8Array, ArrayBuffer, URL, or path");
}

export async function readTextAsset(pathOrUrl) {
  if (typeof process !== "undefined" && process.versions && process.versions.node) {
    const isFileUrl = pathOrUrl instanceof URL && pathOrUrl.protocol === "file:";
    const isPlainPath = typeof pathOrUrl === "string" && !/^https?:/i.test(pathOrUrl);
    if (isFileUrl || isPlainPath) {
      const { readFile } = await import("node:fs/promises");
      return await readFile(pathOrUrl, "utf8");
    }
  }
  const res = await fetch(pathOrUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${pathOrUrl}: ${res.status}`);
  }
  return await res.text();
}

export async function createKlongSession(wasmSource = new URL("./klong_wasm.wasm", import.meta.url), options = {}) {
  const bytes = await readBinary(wasmSource);
  const module = await WebAssembly.compile(bytes);
  const encoder = new TextEncoder();
  const decoder = new TextDecoder("utf-8");

  const stackBytes = options.stackBytes ?? 256 * 1024;
  const heapLimit = options.heapLimit ?? 64 * 1024 * 1024;

  const instance = await WebAssembly.instantiate(module, {
    env: {
      host_now_ms: () => Date.now(),
      host_perf_us: () => (typeof performance !== "undefined" ? performance.now() * 1000 : Date.now() * 1000),
    },
  });
  const ex = instance.exports;
  ex.kg_init(stackBytes, heapLimit);

  function readSlice(ptr, len) {
    if (!len) return "";
    return decoder.decode(new Uint8Array(ex.memory.buffer, ptr, len));
  }

  return {
    exports: ex,
    eval(source) {
      const srcBytes = encoder.encode(String(source));
      const ptr = ex.kg_alloc(srcBytes.length);
      if (ptr === 0) {
        throw new Error("kg_alloc returned null");
      }
      let exitCode;
      try {
        new Uint8Array(ex.memory.buffer, ptr, srcBytes.length).set(srcBytes);
        exitCode = ex.kg_eval(ptr, srcBytes.length);
      } finally {
        ex.kg_free(ptr, srcBytes.length);
      }
      const stdout = readSlice(ex.kg_stdout_ptr(), ex.kg_stdout_len());
      const result = readSlice(ex.kg_result_ptr(), ex.kg_result_len());
      return {
        ok: exitCode === 0,
        exitCode,
        stdout,
        result: exitCode === 0 ? result : "",
        error: exitCode === 0 ? "" : result,
        memUsed: ex.kg_mem_used(),
        memPeak: ex.kg_mem_peak(),
        memLimit: ex.kg_mem_limit(),
      };
    },
    reset() {
      ex.kg_reset();
      return {
        memUsed: ex.kg_mem_used(),
        memPeak: ex.kg_mem_peak(),
        memLimit: ex.kg_mem_limit(),
      };
    },
    setFile(path, content) {
      const pathBytes = encoder.encode(String(path));
      const dataBytes = content instanceof Uint8Array ? content : encoder.encode(String(content));
      const pPtr = ex.kg_alloc(pathBytes.length);
      if (pPtr === 0) {
        throw new Error("kg_alloc returned null");
      }
      let dPtr = 0;
      try {
        dPtr = ex.kg_alloc(dataBytes.length);
        if (dPtr === 0) {
          throw new Error("kg_alloc returned null");
        }
        new Uint8Array(ex.memory.buffer, pPtr, pathBytes.length).set(pathBytes);
        new Uint8Array(ex.memory.buffer, dPtr, dataBytes.length).set(dataBytes);
        return ex.kg_set_file(pPtr, pathBytes.length, dPtr, dataBytes.length) === 0;
      } finally {
        if (dPtr !== 0) {
          ex.kg_free(dPtr, dataBytes.length);
        }
        ex.kg_free(pPtr, pathBytes.length);
      }
    },
    memoryStats() {
      return {
        memUsed: ex.kg_mem_used(),
        memPeak: ex.kg_mem_peak(),
        memLimit: ex.kg_mem_limit(),
      };
    },
  };
}

export async function runStaticDemo(name, baseUrl = new URL("./static/", import.meta.url)) {
  const base = baseUrl instanceof URL ? baseUrl : new URL(baseUrl);
  const mjsUrl = new URL(`./${name}.mjs`, base);
  const wasmUrl = new URL(`./${name}.wasm`, base);
  const cUrl = new URL(`./${name}.c`, base);
  const hUrl = new URL(`./${name}.h`, base);

  const [mod, cSource, hSource] = await Promise.all([
    import(mjsUrl.href),
    readTextAsset(cUrl),
    readTextAsset(hUrl),
  ]);

  if (name === "mavg") {
    const inst = await mod.instantiate(wasmUrl);
    const inputs = [4.0, 8.0, 12.0, 16.0, 20.0];
    const outputs = inputs.map((v) => inst.step(v));
    return { name, inputs, outputs, cSource, hSource, meta: mod.META };
  }
  if (name === "fir") {
    const inst = await mod.instantiate(wasmUrl);
    const ones = new Float32Array(256).fill(1.0);
    const onesOut = inst.run(ones);
    const ramp = new Float32Array(256);
    for (let i = 0; i < 256; i++) ramp[i] = i * 0.5;
    const rampOut = inst.run(ramp);
    return {
      name,
      onesLen: onesOut.length,
      onesFirst: onesOut[0],
      onesLast: onesOut[onesOut.length - 1],
      rampFirst: rampOut[0],
      rampLast: rampOut[rampOut.length - 1],
      cSource,
      hSource,
      meta: mod.META,
    };
  }
  if (name === "pid") {
    const pwmWrites = [];
    const inst = await mod.instantiate(wasmUrl, {
      env: {
        read_adc: () => 0.3,
        write_pwm: (channel, duty) => {
          pwmWrites.push({ channel, duty });
          return 0;
        },
      },
    });
    const setpoints = [0.31, 0.31, 0.5];
    const outputs = setpoints.map((sp) => inst.step(sp));
    return { name, setpoints, outputs, pwmWrites, cSource, hSource, meta: mod.META };
  }
  throw new Error(`Unknown static demo: ${name}`);
}
