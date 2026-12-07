/* Port of src/will_it_fit/engine.py. Keep the two in sync.
   The browser build is this file. CI compares it with the Python engine. */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.WillItFit = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const VERSION = "0.1.0";
  const GIB = 1024 ** 3;
  const RUNTIME_FIXED_BYTES = 512 * 1024 * 1024;
  const RUNTIME_WEIGHT_FRACTION = 0.05;
  const HEURISTIC_ID = "gqa8-h128";
  const HEURISTIC_LAYER_COEF = 20;
  const HEURISTIC_LAYER_EXP = 0.32;
  const HEURISTIC_KV_HEADS = 8;
  const HEURISTIC_HEAD_DIM = 128;
  const DEFAULT_CONTEXT = 4096;
  const DEFAULT_BYTES_PER_TOKEN_FP16 = 262144;
  const DEFAULT_SPATIAL_SCALE = 8;
  const DEFAULT_TEMPORAL_SCALE = 1;
  const GGUF_TABLE =
    "Whole-model bits/weight published by llama.cpp for Llama-3.1-8B. " +
    "Other models differ by a few percent because some tensors stay in a wider type.";
  const BLOCK =
    "Exact block size. A real GGUF is slightly larger when some tensors are left wider.";
  const ROLES = ["denoiser", "text", "vae", "other"];

  const PRECISIONS = {
    fp32: { id: "fp32", label: "FP32", bits_per_weight: 32, family: "float", note: "32-bit float. 4 bytes per parameter." },
    fp16: { id: "fp16", label: "FP16", bits_per_weight: 16, family: "float", note: "16-bit float. 2 bytes per parameter." },
    bf16: { id: "bf16", label: "BF16", bits_per_weight: 16, family: "float", note: "bfloat16. 2 bytes per parameter, same storage as FP16." },
    fp8: { id: "fp8", label: "FP8", bits_per_weight: 8, family: "float", note: "8-bit float. 1 byte per parameter. Scale metadata is not added." },
    int8: { id: "int8", label: "INT8", bits_per_weight: 8, family: "integer", note: "8-bit integer. 1 byte per parameter. Scale metadata is not added." },
    q8_0: { id: "q8_0", label: "GGUF Q8_0", bits_per_weight: 8.5, family: "gguf", note: "Block quant: 32 weights and one 16-bit scale take 34 bytes (8.5 bits/weight). " + BLOCK },
    q6_k: { id: "q6_k", label: "GGUF Q6_K", bits_per_weight: 6.5625, family: "gguf", note: "K-quant block: 256 weights take 210 bytes (6.5625 bits/weight). " + BLOCK },
    q5_k_m: { id: "q5_k_m", label: "GGUF Q5_K_M", bits_per_weight: 5.7036, family: "gguf", note: GGUF_TABLE },
    q5_0: { id: "q5_0", label: "GGUF Q5_0", bits_per_weight: 5.5, family: "gguf", note: "Block quant: 32 weights and one 16-bit scale take 22 bytes (5.5 bits/weight). " + BLOCK },
    q4_k_m: { id: "q4_k_m", label: "GGUF Q4_K_M", bits_per_weight: 4.8944, family: "gguf", note: GGUF_TABLE },
    q4_k_s: { id: "q4_k_s", label: "GGUF Q4_K_S", bits_per_weight: 4.6672, family: "gguf", note: GGUF_TABLE },
    q4_0: { id: "q4_0", label: "GGUF Q4_0", bits_per_weight: 4.5, family: "gguf", note: "Block quant: 32 weights and one 16-bit scale take 18 bytes (4.5 bits/weight). " + BLOCK },
    q3_k_m: { id: "q3_k_m", label: "GGUF Q3_K_M", bits_per_weight: 3.996, family: "gguf", note: GGUF_TABLE },
    q2_k: { id: "q2_k", label: "GGUF Q2_K", bits_per_weight: 3.1593, family: "gguf", note: GGUF_TABLE },
    iq4_xs: { id: "iq4_xs", label: "GGUF IQ4_XS", bits_per_weight: 4.4597, family: "gguf", note: GGUF_TABLE },
    iq3_xxs: { id: "iq3_xxs", label: "GGUF IQ3_XXS", bits_per_weight: 3.2548, family: "gguf", note: GGUF_TABLE },
    iq2_xs: { id: "iq2_xs", label: "GGUF IQ2_XS", bits_per_weight: 2.5882, family: "gguf", note: GGUF_TABLE },
  };

  const ALIASES = {
    bfloat16: "bf16",
    float16: "fp16",
    f16: "fp16",
    half: "fp16",
    float32: "fp32",
    f32: "fp32",
    float8: "fp8",
    e4m3: "fp8",
    e5m2: "fp8",
    q4km: "q4_k_m",
    q4ks: "q4_k_s",
    q5km: "q5_k_m",
    q6: "q6_k",
    q8: "q8_0",
    q4: "q4_k_m",
    q5: "q5_k_m",
    q3: "q3_k_m",
    q2: "q2_k",
  };

  class FitError extends Error {
    constructor(message) {
      super(message);
      this.name = "FitError";
    }
  }

  function roundHalfUp(value) {
    if (value >= 0) return Math.floor(value + 0.5);
    return Math.ceil(value - 0.5);
  }

  function fmtNumber(value) {
    const number = Number(value);
    if (Number.isFinite(number) && Math.abs(number - Math.round(number)) < 1e-9) {
      return String(Math.round(number));
    }
    return number.toFixed(6).replace(/0+$/, "").replace(/\.$/, "");
  }

  function formatGib(nBytes) {
    const gib = nBytes / GIB;
    const decimals = Math.abs(gib) >= 100 ? 1 : 2;
    const scale = 10 ** decimals;
    const rounded = roundHalfUp(gib * scale) / scale;
    return rounded.toLocaleString("en-US", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    }) + " GiB";
  }

  function formatCount(params) {
    const number = Number(params);
    const render = (divisor, suffix) => {
      const text = (number / divisor).toFixed(2);
      return (text.endsWith(".00") ? text.slice(0, -3) : text) + suffix;
    };
    if (number >= 1e9) return render(1e9, "B");
    if (number >= 1e6) return render(1e6, "M");
    if (number >= 1e3) return render(1e3, "K");
    return fmtNumber(number);
  }

  function missing(value) {
    return value === undefined || value === null || value === "";
  }

  function parseCount(text) {
    let raw = String(text).trim().toLowerCase().replace(/_/g, "").replace(/,/g, "").replace(/ /g, "");
    if (!raw) throw new FitError("Parameter count is empty.");
    let mult = 1;
    const suffix = raw[raw.length - 1];
    if (suffix === "b" || suffix === "m" || suffix === "k") {
      mult = { b: 1e9, m: 1e6, k: 1e3 }[suffix];
      raw = raw.slice(0, -1);
    }
    const value = Number(raw) * mult;
    if (!Number.isFinite(value) || value <= 0) {
      if (Number.isNaN(value)) throw new FitError("Could not read parameter count '" + text + "'.");
      throw new FitError("Parameter count has to be a positive number.");
    }
    return roundHalfUp(value);
  }

  function parseContext(text) {
    if (typeof text === "number" && Number.isInteger(text)) {
      if (text < 1) throw new FitError("Context length has to be at least 1.");
      return text;
    }
    let raw = String(text).trim().toLowerCase().replace(/_/g, "").replace(/,/g, "").replace(/ /g, "");
    if (!raw) throw new FitError("Context length is empty.");
    let mult = 1;
    const suffix = raw[raw.length - 1];
    if (suffix === "m") {
      mult = 1024 ** 2;
      raw = raw.slice(0, -1);
    } else if (suffix === "k") {
      mult = 1024;
      raw = raw.slice(0, -1);
    } else if (suffix === "b") {
      throw new FitError("Context length uses k or m (32k, 1m), not b.");
    }
    const value = Number(raw) * mult;
    if (!Number.isFinite(value) || value < 1) {
      if (Number.isNaN(value)) throw new FitError("Could not read context length '" + text + "'.");
      throw new FitError("Context length has to be at least 1.");
    }
    return roundHalfUp(value);
  }

  function parseGib(text) {
    if (text === undefined || text === null || typeof text === "boolean") {
      throw new FitError("Memory amount is missing.");
    }
    const value = Number(text);
    if (!Number.isFinite(value) || value < 0) {
      if (Number.isNaN(value)) throw new FitError("Could not read memory amount '" + text + "'.");
      throw new FitError("Memory amount cannot be negative.");
    }
    return value;
  }

  function normalizePrecision(name) {
    let key = String(name).trim().toLowerCase().replace(/-/g, "_").replace(/ /g, "");
    key = ALIASES[key] || key;
    if (!PRECISIONS[key]) {
      throw new FitError("Unknown precision '" + name + "'. Known values: " + Object.keys(PRECISIONS).join(", ") + ".");
    }
    return key;
  }

  function precisionById(name) {
    return PRECISIONS[normalizePrecision(name)];
  }

  function bytesPerParam(precision) {
    return precision.bits_per_weight / 8;
  }

  function positiveInt(value, label) {
    const number = Number(value);
    if (!Number.isInteger(number)) throw new FitError(label + " has to be a whole number.");
    if (number < 1) throw new FitError(label + " has to be at least 1.");
    return number;
  }

  function heuristicLayers(params) {
    const billions = params / 1e9;
    const raw = HEURISTIC_LAYER_COEF * Math.pow(billions, HEURISTIC_LAYER_EXP);
    return Math.min(256, Math.max(4, roundHalfUp(raw)));
  }

  function heuristicArchitecture(params) {
    return {
      layers: heuristicLayers(params),
      kv_heads: HEURISTIC_KV_HEADS,
      head_dim: HEURISTIC_HEAD_DIM,
      source: "heuristic",
      heuristic_id: HEURISTIC_ID,
    };
  }

  function kvTokenLayers(layers, context, kvGroups) {
    if (!kvGroups) return { weighted: layers * context, fragment: fmtNumber(layers) + " * " + fmtNumber(context) };
    let totalLayers = 0;
    let weighted = 0;
    const parts = [];
    for (const group of kvGroups) {
      const count = positiveInt(group.layers, "KV group layer count");
      if (group.window === undefined || group.window === null) {
        weighted += count * context;
        parts.push(fmtNumber(count) + " * " + fmtNumber(context));
      } else {
        const windowN = positiveInt(group.window, "Attention window");
        weighted += count * Math.min(context, windowN);
        parts.push(fmtNumber(count) + " * min(" + fmtNumber(context) + ", " + fmtNumber(windowN) + ")");
      }
      totalLayers += count;
    }
    if (totalLayers !== layers) {
      throw new FitError("Attention windows cover " + totalLayers + " layers, but the model has " + layers + ".");
    }
    return { weighted, fragment: parts.join(" + ") };
  }

  function kvCacheBytes(layers, kvHeads, headDim, context, bytesPerElement, kvGroups) {
    const tokenLayers = kvTokenLayers(layers, context, kvGroups);
    const total = 2 * kvHeads * headDim * bytesPerElement * tokenLayers.weighted;
    const formula =
      "2 * " + fmtNumber(kvHeads) + " * " + fmtNumber(headDim) + " * " +
      fmtNumber(bytesPerElement) + " * (" + tokenLayers.fragment + ")";
    return { total, formula };
  }

  function runtimeOverhead(weightBytes) {
    const total = RUNTIME_FIXED_BYTES + RUNTIME_WEIGHT_FRACTION * weightBytes;
    const formula = fmtNumber(RUNTIME_FIXED_BYTES) + " + " + fmtNumber(RUNTIME_WEIGHT_FRACTION) + " * " + fmtNumber(weightBytes);
    return { total, formula };
  }

  function diffusionTokens(width, height, frames, spatialScale, temporalScale, causalTime) {
    const gridW = Math.ceil(width / spatialScale);
    const gridH = Math.ceil(height / spatialScale);
    let gridT;
    let timeFormula;
    if (causalTime) {
      gridT = 1 + Math.floor((frames - 1) / temporalScale);
      timeFormula = "1 + floor((" + fmtNumber(frames) + " - 1) / " + fmtNumber(temporalScale) + ")";
    } else {
      gridT = Math.ceil(frames / temporalScale);
      timeFormula = "ceil(" + fmtNumber(frames) + " / " + fmtNumber(temporalScale) + ")";
    }
    const tokens = gridW * gridH * gridT;
    const formula =
      "ceil(" + fmtNumber(width) + " / " + fmtNumber(spatialScale) + ")" +
      " * ceil(" + fmtNumber(height) + " / " + fmtNumber(spatialScale) + ")" +
      " * " + timeFormula;
    return { tokens, formula };
  }

  function activationBytes(tokens, bytesPerTokenFp16, activationBits) {
    const total = tokens * bytesPerTokenFp16 * (activationBits / 16);
    const formula = fmtNumber(tokens) + " * " + fmtNumber(bytesPerTokenFp16) + " * (" + fmtNumber(activationBits) + " / 16)";
    return { total, formula };
  }

  function place(total, vram, ram, unified) {
    if (unified) {
      const pool = vram + ram;
      if (total <= pool) {
        return { verdict: "full_gpu", gpu_bytes: total, spill_bytes: 0, shortfall_bytes: 0, headroom_bytes: pool - total };
      }
      return { verdict: "wont_fit", gpu_bytes: pool, spill_bytes: 0, shortfall_bytes: total - pool, headroom_bytes: 0 };
    }
    if (total <= vram) {
      return { verdict: "full_gpu", gpu_bytes: total, spill_bytes: 0, shortfall_bytes: 0, headroom_bytes: vram - total };
    }
    if (total <= vram + ram) {
      const spill = total - vram;
      return { verdict: "offload", gpu_bytes: vram, spill_bytes: spill, shortfall_bytes: 0, headroom_bytes: ram - spill };
    }
    return { verdict: "wont_fit", gpu_bytes: vram, spill_bytes: ram, shortfall_bytes: total - vram - ram, headroom_bytes: 0 };
  }

  function verdictLabel(verdict, unified) {
    if (verdict === "full_gpu" && unified) return "Fits in unified memory";
    if (verdict === "full_gpu") return "Fits fully on GPU";
    if (verdict === "offload") return "Fits with CPU offload";
    return "Will not fit";
  }

  function baseAssumptions() {
    return [
      "Figures are GiB: 1 GiB = 1024^3 bytes. A tool that reports 24576 MiB is showing 24 GiB.",
      "The VRAM and RAM you entered are treated as fully usable. Nothing is set aside for the operating system or other programs.",
      "Batch size is 1. Speculative decoding, LoRA adapters, and vision towers are not included.",
      "Runtime overhead is a fixed 512 MiB plus 5% of the weight bytes, for allocator waste and scratch space. It is not a measurement of any framework.",
    ];
  }

  function resolveLlmArchitecture(params, presetArch, overrides) {
    const assumptions = [];
    const warnings = [];
    const arch = Object.assign({}, presetArch || {});
    const userKeys = ["layers", "hidden", "heads", "kv_heads", "head_dim", "kv_groups"];
    let userTouched = false;
    for (const key of userKeys) {
      if (!missing(overrides[key]) && !(Array.isArray(overrides[key]) && overrides[key].length === 0)) {
        arch[key] = overrides[key];
        userTouched = true;
      }
    }
    if (missing(arch.head_dim) && arch.hidden && arch.heads) {
      const hidden = positiveInt(arch.hidden, "Hidden size");
      const heads = positiveInt(arch.heads, "Head count");
      if (hidden % heads !== 0) {
        throw new FitError("Hidden size is not divisible by the head count. Pass head dim explicitly.");
      }
      arch.head_dim = hidden / heads;
    }
    const complete = ["layers", "kv_heads", "head_dim"].every((key) => !missing(arch[key]));
    const provided = userKeys.some((key) => !missing(arch[key]) && !(Array.isArray(arch[key]) && arch[key].length === 0));
    if (complete) {
      arch.layers = positiveInt(arch.layers, "Layer count");
      arch.kv_heads = positiveInt(arch.kv_heads, "KV head count");
      arch.head_dim = positiveInt(arch.head_dim, "Head dim");
      if (userTouched || !presetArch) arch.source = userTouched ? "user" : "request";
      else arch.source = "preset";
      arch.heuristic_id = null;
      return { arch, assumptions, warnings };
    }
    if (provided) {
      throw new FitError(
        "KV cache needs layer count, KV heads, and head dim (or hidden size and head count). " +
        "Pass the full set, or pass none of them to use the rough heuristic."
      );
    }
    const guessed = heuristicArchitecture(params);
    warnings.push("KV cache uses a guessed architecture because layers and KV heads were not provided.");
    assumptions.push(
      "Architecture was not provided. KV cache uses the gqa8-h128 heuristic: " +
      guessed.kv_heads + " KV heads, head dim " + guessed.head_dim + ", and " +
      "layers = round(" + fmtNumber(HEURISTIC_LAYER_COEF) + " x (params/1e9)^" + fmtNumber(HEURISTIC_LAYER_EXP) + "), " +
      "clamped to 4..256. The guess is aimed at Llama-like grouped-query models and is a poor fit " +
      "for multi-head models and for multi-latent attention."
    );
    return { arch: guessed, assumptions, warnings };
  }

  function componentPrecision(role, main, text, vae) {
    if (role === "text") return text;
    if (role === "vae") return vae;
    return main;
  }

  function summary(placed, total, vram, unified, layersOnGpu, layerCount) {
    const totalText = formatGib(total);
    if (placed.verdict === "full_gpu" && unified) return "The estimate is " + totalText + ", inside the unified pool.";
    if (placed.verdict === "full_gpu") return "The estimate is " + totalText + ", inside the " + formatGib(vram) + " GPU.";
    if (placed.verdict === "offload") {
      let text = "The estimate is " + totalText + ". About " + formatGib(placed.spill_bytes) + " spills into system RAM.";
      if (layersOnGpu !== null && layersOnGpu !== undefined && layerCount) {
        text += " About " + layersOnGpu + " of " + layerCount + " layers of weights stay on the GPU.";
      }
      return text;
    }
    return "The estimate is " + totalText + ". That is " + formatGib(placed.shortfall_bytes) + " over the memory you entered.";
  }

  function estimate(request) {
    const kind = request.kind;
    if (kind !== "llm" && kind !== "diffusion") throw new FitError("Kind has to be llm or diffusion.");
    const precision = precisionById(request.precision);
    const vram = Number(request.vram_bytes);
    const ram = Number(request.ram_bytes);
    if (vram < 0 || ram < 0) throw new FitError("Memory amounts cannot be negative.");
    const unified = Boolean(request.unified);
    const assumptions = baseAssumptions();
    const warnings = [];
    const formula = {};
    let items;
    let otherBytes;
    let layerCount;
    let metaArch;
    let shapeDetail;
    let params;

    if (kind === "llm") {
      params = positiveInt(request.params, "Parameter count");
      const context = positiveInt(request.context === undefined ? DEFAULT_CONTEXT : request.context, "Context length");
      const kvPrecision = precisionById(request.kv_precision || "fp16");
      const resolved = resolveLlmArchitecture(params, request.architecture, request.architecture_overrides || {});
      assumptions.push(...resolved.assumptions);
      warnings.push(...resolved.warnings);
      const arch = resolved.arch;
      const weight = params * bytesPerParam(precision);
      formula.weights = fmtNumber(params) + " * " + fmtNumber(precision.bits_per_weight) + " / 8";
      const kv = kvCacheBytes(arch.layers, arch.kv_heads, arch.head_dim, context, bytesPerParam(kvPrecision), arch.kv_groups);
      formula.kv_cache = kv.formula;
      const overhead = runtimeOverhead(weight);
      formula.overhead = overhead.formula;
      items = [
        { id: "weights", label: "Weights", bytes: weight, detail: formatCount(params) + " parameters at " + precision.label },
        {
          id: "kv_cache",
          label: "KV cache",
          bytes: kv.total,
          detail: arch.layers + " layers, " + arch.kv_heads + " KV heads, head dim " + arch.head_dim + ", " + context + " tokens, " + kvPrecision.label,
        },
        { id: "overhead", label: "Runtime overhead", bytes: overhead.total, detail: "512 MiB plus 5% of the weight bytes" },
      ];
      assumptions.push(
        "KV cache elements use " + kvPrecision.label + " (" + fmtNumber(kvPrecision.bits_per_weight) + " bits each). " +
        "Quantising the weights does not shrink the cache."
      );
      if (precision.family === "gguf") assumptions.push(precision.note);
      if (kvPrecision.family === "gguf" && kvPrecision.id !== precision.id) assumptions.push(kvPrecision.note);
      if (arch.kv_groups) {
        assumptions.push(
          "Some layers use a shorter attention window. The cache length for those layers " +
          "is the smaller of the context and that window. A runtime that allocates the full " +
          "context anyway will use more."
        );
      }
      if (request.published_context && context > Number(request.published_context)) {
        warnings.push(
          "The context you entered is longer than the context length published for this preset (" +
          Number(request.published_context) + " tokens)."
        );
      }
      if (request.moe) {
        assumptions.push(
          "This is a mixture-of-experts model (" + request.moe.experts + " experts, " +
          request.moe.active + " active on a token). Weight memory counts every expert, " +
          "because the full set is loaded. Active parameters are a compute figure, not a memory figure."
        );
      }
      otherBytes = kv.total + overhead.total;
      layerCount = arch.layers;
      metaArch = {
        layers: arch.layers,
        kv_heads: arch.kv_heads,
        head_dim: arch.head_dim,
        hidden: arch.hidden == null ? null : arch.hidden,
        heads: arch.heads == null ? null : arch.heads,
        source: arch.source,
        heuristic_id: arch.heuristic_id == null ? null : arch.heuristic_id,
        kv_groups: arch.kv_groups || null,
      };
      shapeDetail = { params, context, kv_precision: kvPrecision.id };
    } else {
      const components = request.components || [];
      if (!components.length) throw new FitError("A diffusion estimate needs at least one component.");
      const textPrecision = precisionById(request.text_precision || precision.id);
      const vaePrecision = precisionById(request.vae_precision || precision.id);
      const activationPrecision = precisionById(request.activation_precision || "fp16");
      const width = positiveInt(request.width === undefined ? 1024 : request.width, "Width");
      const height = positiveInt(request.height === undefined ? 1024 : request.height, "Height");
      const frames = positiveInt(request.frames === undefined ? 1 : request.frames, "Frame count");
      const spatialScale = positiveInt(request.spatial_scale === undefined ? DEFAULT_SPATIAL_SCALE : request.spatial_scale, "Spatial scale");
      const temporalScale = positiveInt(request.temporal_scale === undefined ? DEFAULT_TEMPORAL_SCALE : request.temporal_scale, "Temporal scale");
      const causalTime = Boolean(request.causal_time);
      let perToken = request.bytes_per_token_fp16;
      if (missing(perToken)) {
        perToken = DEFAULT_BYTES_PER_TOKEN_FP16;
        warnings.push("No activation calibration was provided. Using 256 KiB per token at FP16, which is only a placeholder.");
      }
      perToken = Number(perToken);
      if (perToken <= 0) throw new FitError("Activation bytes per token has to be positive.");
      const parts = [];
      let weight = 0;
      const weightFormula = [];
      let approximate = false;
      for (const component of components) {
        const role = component.role || "other";
        if (!ROLES.includes(role)) throw new FitError("Unknown component role '" + role + "'.");
        const count = positiveInt(component.params, "Parameter count for " + (component.name || "component"));
        const chosen = componentPrecision(role, precision, textPrecision, vaePrecision);
        const partBytes = count * bytesPerParam(chosen);
        weight += partBytes;
        const name = String(component.name || role);
        parts.push({
          id: name,
          label: String(component.label || name),
          role,
          bytes: partBytes,
          params: count,
          precision: chosen.id,
          approximate: Boolean(component.approximate),
          note: component.note || "",
        });
        weightFormula.push(fmtNumber(count) + " * " + fmtNumber(chosen.bits_per_weight) + " / 8");
        if (component.approximate) approximate = true;
      }
      formula.weights = weightFormula.join(" + ");
      const tokens = diffusionTokens(width, height, frames, spatialScale, temporalScale, causalTime);
      formula.tokens = tokens.formula;
      const act = activationBytes(tokens.tokens, perToken, activationPrecision.bits_per_weight);
      formula.activations = act.formula;
      const overhead = runtimeOverhead(weight);
      formula.overhead = overhead.formula;
      items = [
        { id: "weights", label: "Weights", bytes: weight, detail: parts.length + " components", parts },
        {
          id: "activations",
          label: "Activations",
          bytes: act.total,
          detail: width + "x" + height + ", " + frames + " frame" + (frames === 1 ? "" : "s") + ", " + tokens.tokens + " tokens",
        },
        { id: "overhead", label: "Runtime overhead", bytes: overhead.total, detail: "512 MiB plus 5% of the weight bytes" },
      ];
      assumptions.push("Activation memory is the least certain line. It scales from a per-token constant and does not model a particular runtime's workspace.");
      assumptions.push("Activations are counted at " + activationPrecision.label + ". Quantising the weights does not change that term unless you pick another activation dtype.");
      assumptions.push(
        "Token count is ceil(width / spatial scale) x ceil(height / spatial scale) x time. " +
        "Time is ceil(frames / temporal scale), or 1 + floor((frames - 1) / temporal scale) " +
        "when causal time is set (the first frame is not packed with the ones after it)."
      );
      assumptions.push("Runtimes that store the full attention matrix can use much more than this activation term, especially on long video. The estimate assumes a flash-attention style workspace.");
      if (textPrecision.id === precision.id && vaePrecision.id === precision.id) {
        assumptions.push("Every component is counted at the selected precision. Text encoders and VAEs are often left at FP16 or BF16 while the denoiser is quantised.");
      }
      if (request.activation_calibration) assumptions.push(String(request.activation_calibration));
      if (approximate) warnings.push("At least one component size is marked approximate in the preset.");
      if (request.activation_defaults_used) {
        warnings.push("Spatial scale, temporal scale, or the per-token constant came from the built-in defaults.");
      }
      otherBytes = act.total + overhead.total;
      layerCount = null;
      metaArch = null;
      shapeDetail = {
        width, height, frames, tokens: tokens.tokens, spatial_scale: spatialScale, temporal_scale: temporalScale,
        causal_time: causalTime, bytes_per_token_fp16: perToken, activation_precision: activationPrecision.id,
        text_precision: textPrecision.id, vae_precision: vaePrecision.id,
      };
      params = parts.reduce((sum, part) => sum + part.params, 0);
    }

    const total = items.reduce((sum, item) => sum + item.bytes, 0);
    const placed = place(total, vram, ram, unified);
    let layersOnGpu = null;
    if (kind === "llm" && placed.verdict === "offload" && layerCount && items[0].bytes > 0) {
      const room = Math.max(0, vram - otherBytes);
      const onGpu = Math.min(items[0].bytes, room);
      layersOnGpu = Math.min(layerCount, roundHalfUp(onGpu / items[0].bytes * layerCount));
      assumptions.push(
        "The layer split assumes weights spill before the KV cache when the cache and the " +
        "overhead fit in VRAM, and that every layer is the same size. Embeddings make that inexact."
      );
    }
    if (placed.verdict === "full_gpu" && placed.headroom_bytes < RUNTIME_FIXED_BYTES && !unified) {
      warnings.push("Headroom on the GPU is under 512 MiB. Fragmentation can push this over the edge.");
    }
    if (unified) {
      assumptions.push("Unified memory is one pool: the GPU and system figures are added together, and a fit is reported as fitting in that pool rather than as CPU offload.");
    }
    return {
      tool: "will-it-fit",
      version: VERSION,
      rough_estimate: true,
      kind,
      verdict: placed.verdict,
      verdict_label: verdictLabel(placed.verdict, unified),
      summary: summary(placed, total, vram, unified, layersOnGpu, kind === "llm" ? layerCount : null),
      items,
      total_bytes: total,
      vram_bytes: vram,
      ram_bytes: ram,
      unified,
      gpu_bytes: placed.gpu_bytes,
      spill_bytes: placed.spill_bytes,
      shortfall_bytes: placed.shortfall_bytes,
      headroom_bytes: placed.headroom_bytes,
      layers_on_gpu: layersOnGpu,
      layer_count: kind === "llm" ? layerCount : null,
      assumptions,
      warnings,
      formula,
      architecture: metaArch,
      precision: { id: precision.id, label: precision.label, bits_per_weight: precision.bits_per_weight },
      shape: shapeDetail,
      params,
    };
  }

  function indexPresets(presets) {
    const found = {};
    for (const preset of presets.presets || []) found[preset.id] = preset;
    return found;
  }

  function parseComponentSpec(text) {
    const raw = String(text).trim();
    if (!raw.includes("=")) {
      throw new FitError("Component '" + text + "' should look like name=2.6b or name=2.6b:denoiser.");
    }
    const eq = raw.indexOf("=");
    const name = raw.slice(0, eq).trim();
    if (!name) throw new FitError("Component '" + text + "' is missing a name.");
    let role = "other";
    let countText = raw.slice(eq + 1).trim();
    if (countText.includes(":")) {
      const colon = countText.indexOf(":");
      role = countText.slice(colon + 1).trim().toLowerCase();
      countText = countText.slice(0, colon);
    }
    if (!ROLES.includes(role)) throw new FitError("Unknown component role '" + role + "'. Use denoiser, text, vae, or other.");
    return { name, label: name, role, params: parseCount(countText), approximate: false, note: "" };
  }

  function resolve(spec, presets) {
    const index = indexPresets(presets);
    const presetId = spec.preset || null;
    let preset = null;
    if (presetId) {
      preset = index[String(presetId)];
      if (!preset) throw new FitError("Unknown preset '" + presetId + "'. Use --list-presets to see the ids.");
    }
    let kind = spec.kind || (preset ? preset.kind : null);
    let componentSpecs = spec.components || [];
    if (typeof componentSpecs === "string") componentSpecs = [componentSpecs];
    const parsedComponents = componentSpecs.filter((item) => String(item).trim()).map(parseComponentSpec);
    const paramsText = spec.params;
    if (preset && !missing(paramsText) && parsedComponents.length) {
      throw new FitError("Pass a preset, a parameter count, or components, not all of them.");
    }
    if (preset && !missing(paramsText) && preset.kind === "llm") {
      throw new FitError("Pass a preset or a parameter count, not both.");
    }
    if (preset && parsedComponents.length) throw new FitError("Pass a preset or your own components, not both.");
    if (!kind) kind = parsedComponents.length ? "diffusion" : "llm";
    if (kind === "llm" && parsedComponents.length) {
      throw new FitError("Components are for diffusion models. Drop them, or set kind to diffusion.");
    }
    if (preset && spec.kind && spec.kind !== preset.kind) {
      throw new FitError("Preset " + presetId + " is a " + preset.kind + " model, not " + spec.kind + ".");
    }
    if (missing(spec.precision)) throw new FitError("Precision is required.");
    const precision = normalizePrecision(spec.precision);
    if (missing(spec.vram_gib) || missing(spec.ram_gib)) throw new FitError("VRAM and system RAM are both required.");
    const vramGib = parseGib(spec.vram_gib);
    const ramGib = parseGib(spec.ram_gib);
    const request = {
      kind,
      precision,
      vram_bytes: vramGib * GIB,
      ram_bytes: ramGib * GIB,
      unified: Boolean(spec.unified),
    };
    const meta = {
      name: kind === "llm" ? "Custom LLM" : "Custom diffusion model",
      preset_id: preset ? preset.id : null,
      source: preset ? preset.source : null,
      params_note: preset ? preset.params_note || null : null,
    };
    if (kind === "llm") {
      let params;
      if (preset) {
        params = Number(preset.params);
        meta.name = preset.name;
        meta.params_note = preset.params_note || null;
        request.architecture = preset.architecture;
        request.published_context = preset.context_length;
        request.moe = preset.moe;
      } else if (!missing(paramsText)) {
        params = typeof paramsText === "string" ? parseCount(paramsText) : positiveInt(paramsText, "Parameter count");
        request.architecture = null;
      } else {
        throw new FitError("An LLM estimate needs a preset or a parameter count.");
      }
      let context;
      if (missing(spec.context)) {
        context = DEFAULT_CONTEXT;
        meta.context_defaulted = true;
      } else {
        context = parseContext(spec.context);
        meta.context_defaulted = false;
      }
      request.params = params;
      request.context = context;
      request.kv_precision = normalizePrecision(spec.kv_precision || "fp16");
      request.architecture_overrides = {
        layers: spec.layers || null,
        hidden: spec.hidden || null,
        heads: spec.heads || null,
        kv_heads: spec.kv_heads || null,
        head_dim: spec.head_dim || null,
      };
      for (const key of Object.keys(request.architecture_overrides)) {
        if (!missing(request.architecture_overrides[key])) {
          request.architecture_overrides[key] = positiveInt(request.architecture_overrides[key], key);
        }
      }
    } else {
      let components;
      let activation;
      let defaults;
      if (preset) {
        meta.name = preset.name;
        components = preset.components;
        activation = preset.activation || {};
        defaults = preset.defaults || {};
      } else if (parsedComponents.length) {
        components = parsedComponents;
        activation = {};
        defaults = {};
      } else {
        throw new FitError("A diffusion estimate needs a preset or at least one --component.");
      }
      request.components = components;
      request.text_precision = spec.text_precision ? normalizePrecision(spec.text_precision) : null;
      request.vae_precision = spec.vae_precision ? normalizePrecision(spec.vae_precision) : null;
      request.activation_precision = normalizePrecision(spec.activation_precision || "fp16");
      const pickDim = (key, fallback) => {
        if (!missing(spec[key])) return positiveInt(spec[key], key);
        if (!missing(defaults[key])) return positiveInt(defaults[key], key);
        return fallback;
      };
      request.width = pickDim("width", 1024);
      request.height = pickDim("height", 1024);
      request.frames = pickDim("frames", 1);
      let defaultsUsed = false;
      if (!missing(spec.spatial_scale)) request.spatial_scale = positiveInt(spec.spatial_scale, "Spatial scale");
      else if (activation.spatial_scale) request.spatial_scale = Number(activation.spatial_scale);
      else {
        request.spatial_scale = DEFAULT_SPATIAL_SCALE;
        defaultsUsed = true;
      }
      if (!missing(spec.temporal_scale)) request.temporal_scale = positiveInt(spec.temporal_scale, "Temporal scale");
      else if (activation.temporal_scale) request.temporal_scale = Number(activation.temporal_scale);
      else {
        request.temporal_scale = DEFAULT_TEMPORAL_SCALE;
        defaultsUsed = true;
      }
      if (!missing(spec.causal_time)) request.causal_time = Boolean(spec.causal_time);
      else request.causal_time = Boolean(activation.causal_time);
      if (!missing(spec.bytes_per_token_fp16)) request.bytes_per_token_fp16 = Number(spec.bytes_per_token_fp16);
      else if (activation.bytes_per_token_fp16) request.bytes_per_token_fp16 = Number(activation.bytes_per_token_fp16);
      else {
        request.bytes_per_token_fp16 = null;
        defaultsUsed = true;
      }
      request.activation_calibration = activation.calibration;
      const activationPresent = activation && Object.keys(activation).length > 0;
      request.activation_defaults_used = defaultsUsed && !activationPresent;
    }
    meta.vram_gib = vramGib;
    meta.ram_gib = ramGib;
    return { request, meta };
  }

  function run(spec, presets) {
    const resolved = resolve(spec, presets);
    const result = estimate(resolved.request);
    result.name = resolved.meta.name;
    result.preset_id = resolved.meta.preset_id;
    result.source = resolved.meta.source;
    result.params_note = resolved.meta.params_note || null;
    if (resolved.meta.context_defaulted) {
      result.assumptions.push("Context defaulted to " + DEFAULT_CONTEXT + " tokens because none was entered.");
      result.warnings.push("Context defaulted to " + DEFAULT_CONTEXT + " tokens.");
    }
    result.inputs = {
      preset: result.preset_id,
      kind: result.kind,
      precision: result.precision.id,
      vram_gib: resolved.meta.vram_gib,
      ram_gib: resolved.meta.ram_gib,
      unified: result.unified,
      shape: result.shape,
    };
    return result;
  }

  return {
    VERSION,
    GIB,
    PRECISIONS,
    FitError,
    formatGib,
    formatCount,
    parseCount,
    parseContext,
    estimate,
    run,
  };
});
