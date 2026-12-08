# will-it-fit

A rough planner for the question "will this model run on my machine?"

You give it a model (a parameter count, or a bundled preset), a precision, and how much GPU memory and system RAM you can use. It estimates the memory and answers with one of three results:

- fits fully on GPU
- fits with CPU offload, and about how much spills into system RAM
- will not fit

It covers language models (weights, a KV cache, and a small overhead) and diffusion image or video models (weights per component, plus an activation term from resolution and frame count). Every result is labelled as a rough estimate, and the assumptions are printed with it. It does not claim to be exact.

The same arithmetic ships as a Python CLI and as a static web page. The page is a port of the Python engine; the tests check that the two agree. There is no backend, no telemetry, and no paid API.

## Install

Python 3.10 or newer. No runtime dependencies.

```bash
pip install .
will-it-fit --help
```

From a checkout, `pip install -e ".[dev]"` also installs pytest.

## Examples

Memory figures below are GiB (1024³ bytes). `32k` context means 32768 tokens. The hardware in the examples is generic: a 24 GiB GPU with 64 GiB RAM, and smaller amounts where the model is small.

A 27B model in BF16, with no architecture given, so the KV cache is the labelled `gqa8-h128` guess:

```bash
will-it-fit --params 27b --precision bf16 --vram 24 --ram 64 --context 32k
```

```text
will-it-fit 0.1.0
Rough estimate. Not a measurement.

Custom LLM
Parameters              27,000,000,000 (27B)
Precision               BF16 (16 bits/weight)
Context                 32,768 tokens
KV cache                57 layers, 8 KV heads, head dim 128 (heuristic gqa8-h128)

Weights                  50.29 GiB   27B parameters at BF16
KV cache                  7.13 GiB   57 layers, 8 KV heads, head dim 128, 32768 tokens, FP16
Runtime overhead          3.01 GiB   512 MiB plus 5% of the weight bytes
Total                    60.43 GiB

Usable GPU               24.00 GiB
Usable RAM               64.00 GiB

Fits with CPU offload
The estimate is 60.43 GiB. About 36.43 GiB spills into system RAM. About 16 of 57 layers of weights stay on the GPU.
On GPU                   24.00 GiB
Spills to RAM            36.43 GiB
RAM left                 27.57 GiB

Warnings
- KV cache uses a guessed architecture because layers and KV heads were not provided.

Assumptions
- Figures are GiB: 1 GiB = 1024^3 bytes. A tool that reports 24576 MiB is showing 24 GiB.
- The VRAM and RAM you entered are treated as fully usable. Nothing is set aside for the operating system or other programs.
- Batch size is 1. Speculative decoding, LoRA adapters, and vision towers are not included.
- Runtime overhead is a fixed 512 MiB plus 5% of the weight bytes, for allocator waste and scratch space. It is not a measurement of any framework.
- Architecture was not provided. KV cache uses the gqa8-h128 heuristic: 8 KV heads, head dim 128, and layers = round(20 x (params/1e9)^0.32), clamped to 4..256. The guess is aimed at Llama-like grouped-query models and is a poor fit for multi-head models and for multi-latent attention.
- KV cache elements use FP16 (16 bits each). Quantising the weights does not shrink the cache.
- The layer split assumes weights spill before the KV cache when the cache and the overhead fit in VRAM, and that every layer is the same size. Embeddings make that inexact.

This is a rough estimate. It is not an exact prediction.
Formulas: docs/formulas.md
```

About 16 of 57 layers is a hint, not a promise about which tensors a runtime will move.

Llama 3.1 8B at Q4_K_M, 8192 tokens, on 8 GiB of VRAM and 16 GiB of RAM. The cache is computed from the published configuration, and at this length it is exactly 1 GiB. The memory lines are:

```bash
will-it-fit --preset llama-3.1-8b --precision q4_k_m --vram 8 --ram 16 --context 8k
```

```text
Weights                   4.58 GiB
KV cache                  1.00 GiB
Runtime overhead          0.73 GiB
Total                     6.30 GiB

Fits fully on GPU
Headroom                  1.70 GiB
```

Stable Diffusion XL at FP16, 1024×1024, on 12 GiB of VRAM and 32 GiB of RAM. The 2.5 GiB activation line is a calibration target, not a trace. The memory lines are:

```bash
will-it-fit --preset sdxl-base --precision fp16 --vram 12 --ram 32
```

```text
Weights                   6.52 GiB
Activations               2.50 GiB
Runtime overhead          0.83 GiB
Total                     9.85 GiB

Fits fully on GPU
Headroom                  2.15 GiB
```

The same 24 GiB GPU and 64 GiB of RAM do not hold Llama 3.1 70B in BF16 at 8192 tokens. The estimate is 141.0 GiB, which is 52.99 GiB over the memory you entered:

```bash
will-it-fit --preset llama-3.1-70b --precision bf16 --vram 24 --ram 64 --context 8k
```

Other entry points: `--list-presets`, `--json`, and `--unified` when GPU and system memory are one pool. Diffusion text encoders and VAEs can use a wider type than the denoiser, for example `--precision fp8 --text-precision bf16 --vae-precision bf16`.

## Web page

The static site lives in `web/`. It has no build step. After GitHub Pages is enabled, it is published at:

<https://deconstruct2021.github.io/will-it-fit/>

That address is a placeholder until Pages is turned on. To preview locally:

```bash
python -m http.server -d web
```

Opening `web/index.html` from `file://` leaves the preset list empty; use the live site or a local HTTP server.

### Enable GitHub Pages

1. In the repository settings, open Pages.
2. Under Build and deployment, set Source to **GitHub Actions**.
3. Merge `.github/workflows/pages.yml` to the default branch. The workflow uploads the `web/` directory and deploys it.
4. If the first run failed because Pages was not enabled yet, rerun the `pages` workflow from the Actions tab.

The workflow does not run on pull requests. It runs on a push to `main`, or when you start it by hand.

## How the estimate works

Weights are `parameters × bits_per_weight / 8`. FP16 and BF16 are 2 bytes. Common GGUF types use either the exact block size (Q4_0 is 4.5 bits per weight) or the whole-model rate llama.cpp publishes for Llama 3.1 8B (Q4_K_M is 4.8944 bits per weight).

The KV cache is `2 × layers × kv_heads × head_dim × context × bytes_per_element`, with FP16 elements unless you change that. Windowed models use the shorter of the context and the published window. Without an architecture, a guess called `gqa8-h128` fills in 8 KV heads, head dim 128, and a layer count from the parameter total. The result says when that guess is in use.

Overhead is a fixed 512 MiB plus 5% of the weight bytes. There is no second fudge factor.

Diffusion models add each component, then an activation term that scales with token count. Tokens come from the resolution, the frame count, and the preset's spatial and temporal scale. The per-token constant is chosen so a stated canvas lands on a stated activation size. That constant is the weak part of the estimate.

The formulas, the precision table, and a fully worked Llama 3.1 8B cache (1 GiB at 8192 tokens) are in [docs/formulas.md](docs/formulas.md). The same notes are on the site as `formulas.html`.

## Limitations

- This is not a profiler. A framework can sit well above or below the total.
- Batch size is 1. One sequence. No speculative decoding, LoRA, or vision tower.
- The operating system is not subtracted. Type the memory you can give the process.
- K-quant bits per weight are the Llama 3.1 8B whole-model rates. Other models differ by a few percent.
- The architecture guess is aimed at Llama-like grouped-query models. Multi-head and multi-latent models need a preset or explicit dimensions.
- Mixture-of-experts memory counts every expert. Active parameters are not the memory figure.
- Diffusion activations assume a flash-attention style workspace. Materialising the attention matrix, especially for long video, can cost much more. Classifier-free guidance is not doubled in.
- Headroom under 512 MiB is close enough that fragmentation can flip the verdict.
- State-space models, multi-GPU splits, and training memory are out of scope for 0.1.

## Roadmap

- More presets, added the way [CONTRIBUTING.md](CONTRIBUTING.md) describes.
- Batch size and more than one sequence.
- A multi-GPU split that still states its assumptions.
- Training memory, kept clearly separate from inference.
- Multi-latent and state-space cache formulas, instead of stretching the current guess.
- An offline read of a local GGUF header, so the weight term can be the file's real size.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Continuous integration runs that test on Windows, macOS, and Linux, on Python 3.10 and 3.12. Node is installed in CI only to check that `web/engine.js` matches the Python engine.

## License

[MIT](LICENSE). Copyright 2026 Deconstruct.
