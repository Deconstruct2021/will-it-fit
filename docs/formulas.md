# How the estimate is calculated

will-it-fit adds up a few explicit terms and compares the total with the memory you typed in. Every term is a model of a published formula or a stated calibration, not a reading from a running process. Real frameworks disagree with this page, sometimes by a lot. The assumptions printed with each result are part of the answer.

The browser uses a port of `src/will_it_fit/engine.py`. The test suite checks that the two agree.

## Units

Inputs that look like gigabytes are **GiB**: 1 GiB = 1024^3 bytes. A GPU tool that prints `24576 MiB` is showing 24 GiB. Parameter counts use decimal units: `7b` is 7×10^9 and `123m` is 123×10^6. Context lengths use binary units: `32k` is 32768 and `1m` is 1048576.

The VRAM and RAM figures are treated as fully usable. Nothing is subtracted for the operating system or other programs. If you have unified memory, add the two numbers together with `--unified` (or the checkbox). A fit is then reported against that one pool.

## Weights

```
weight_bytes = parameters × bits_per_weight / 8
```

| Precision | Bits per weight | Where the number comes from |
| --- | ---: | --- |
| FP32 | 32 | 4 bytes |
| FP16, BF16 | 16 | 2 bytes. BF16 uses the same storage as FP16. |
| FP8, INT8 | 8 | 1 byte. Scale metadata is not added. |
| GGUF Q8_0 | 8.5 | 32 weights plus one 16-bit scale take 34 bytes. |
| GGUF Q6_K | 6.5625 | 256 weights take 210 bytes. |
| GGUF Q5_0 | 5.5 | 32 weights plus one 16-bit scale take 22 bytes. |
| GGUF Q5_K_M | 5.7036 | Whole-model figure llama.cpp publishes for Llama 3.1 8B. |
| GGUF Q4_K_M | 4.8944 | Same Llama 3.1 8B table. This is the usual "4-bit" file. |
| GGUF Q4_K_S | 4.6672 | Same table. |
| GGUF Q4_0 | 4.5 | 32 weights plus one 16-bit scale take 18 bytes. |
| GGUF Q3_K_M | 3.9960 | Same Llama 3.1 8B table. |
| GGUF Q2_K | 3.1593 | Same table. |
| GGUF IQ4_XS | 4.4597 | Same table. |
| GGUF IQ3_XXS | 3.2548 | Same table. |
| GGUF IQ2_XS | 2.5882 | Same table. |

Source for the whole-model K-quant and IQ rates: the Llama 3.1 8B table in [llama.cpp `tools/quantize/README.md`](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md). A different architecture changes those rates by a few percent, because some tensors stay in a wider type. Block quants (Q4_0, Q5_0, Q6_K, Q8_0) use the exact block size; a real file is slightly larger when embeddings are left wider.

For a diffusion model the same formula is applied to each component. Text encoders use `--text-precision` and the VAE uses `--vae-precision`. When those flags are omitted, every component uses `--precision`. In practice the text encoder and VAE often stay at FP16 or BF16.

Mixture-of-experts models count **every** expert. Active parameters are a compute figure. They are not the memory figure, because the inactive experts still have to be stored.

## KV cache

For a decoder with grouped-query attention, one token stores K and V:

```
kv_bytes = 2 × layers × kv_heads × head_dim × context × bytes_per_element
```

`bytes_per_element` comes from the KV dtype, which defaults to FP16 (2 bytes). Quantising the weights does not shrink the cache. This is the standard inference KV term; a write-up of the same shape is in [EleutherAI's transformer math notes](https://blog.eleuther.ai/transformer-math/). Head dim is `hidden / query heads` when you pass both and do not pass head dim directly. Some models publish a head dim that does not equal that ratio, so a preset stores the published head dim.

Worked example, Llama 3.1 8B, 8192 tokens, FP16 cache, from the published configuration (32 layers, 8 KV heads, head dim 128):

```
2 × 32 × 8 × 128 × 8192 × 2 = 1,073,741,824 bytes = 1 GiB
```

At 32768 tokens the same model is 4 GiB of cache.

If a preset publishes attention windows, each group contributes `layers_in_group × min(context, window)` instead of `layers × context`. Gemma 2 alternates a 4096-token window and an 8192-token span, half the layers each (see the [Gemma 2 paper](https://arxiv.org/abs/2408.00118)). Phi-3 Mini 4K's published config sets `sliding_window` to 2047, so the cache does not grow past that. A runtime that allocates the full context anyway will use more than this estimate.

### When the architecture is missing

If you pass only a parameter count, the cache uses the `gqa8-h128` guess:

```
layers   = clamp(round(20 × (parameters / 1e9) ^ 0.32), 4, 256)
kv_heads = 8
head_dim = 128
```

`round` is half up, so 0.5 rounds away from zero. For 27 billion parameters the raw value is about 57.42, which rounds to 57 layers. The guess is aimed at Llama-like grouped-query models. It is a poor fit for multi-head models (a small Phi-style model) and for multi-latent attention. Pass `--layers`, `--kv-heads`, and `--head-dim`, or use a preset.

## Runtime overhead

```
overhead_bytes = 512 MiB + 0.05 × weight_bytes
```

512 MiB is 536,870,912 bytes. The 5% is an allowance for allocator waste and scratch space. It is not a measurement of any framework. There is no second, hidden multiplier.

## What "fits" means

Let `total` be weights + KV cache (or activations) + overhead.

- `total <= VRAM`: **fits fully on GPU**. Headroom is `VRAM - total`.
- `total <= VRAM + RAM`: **fits with CPU offload**. The spill is `total - VRAM`. RAM left is `RAM - spill`.
- otherwise: **will not fit**. The shortfall is `total - VRAM - RAM`.

With `--unified`, VRAM and RAM are one pool. A fit is reported as fitting in that pool, not as CPU offload.

On an offload result for a language model, the layer count assumes the KV cache and the overhead stay on the GPU when they fit, and that every layer weighs the same. Embeddings make that split inexact. The spill itself does not depend on the split: it is just the bytes over the VRAM figure.

## Diffusion activations

Weights are the sum of the components. Activations are separate, and they are the least certain line.

```
tokens = ceil(width / spatial_scale) × ceil(height / spatial_scale) × time
activation_bytes = tokens × bytes_per_token_fp16 × (activation_bits / 16)
```

`time` is `ceil(frames / temporal_scale)`. With causal time, used for Wan's VAE, it is `1 + floor((frames - 1) / temporal_scale)`, because the first frame is not packed with the later ones. The Wan paper writes the token count as `(1 + T/4) × H/16 × W/16`.

`bytes_per_token_fp16` is a calibration constant, not a count of live tensors. Activations stay at FP16 unless you pick another activation dtype. Quantising the weights does not change them. The estimate assumes a flash-attention style workspace. A runtime that stores the full attention matrix can use much more, and the extra grows with the square of the token count. That shows up first on long video.

Reference points baked into the presets:

| Preset | Canvas | Activation at FP16 |
| --- | --- | --- |
| Stable Diffusion 1.5 | 512×512 | 2 GiB (`4096 × 524288`) |
| Stable Diffusion XL | 1024×1024 | 2.5 GiB (`16384 × 163840`) |
| SD3 Medium, FLUX.1 dev | 1024×1024, scale 16 | 2 GiB |
| Wan 2.1 1.3B | 832×480, 81 frames | 4,293,918,720 bytes (about 4.00 GiB) |
| Wan 2.1 14B | 1280×720, 81 frames | about 13.84 GiB |

These are calibration targets so the line has a stated scale. They are not profiler traces. If you enter your own components and do not set a per-token constant, the tool uses 256 KiB per token at FP16 and says that it did.

## What is left out

Batch size is 1. One sequence. No speculative decoding, LoRA, vision tower, classifier-free guidance doubling, or CUDA graphs. Paged-attention fragmentation beyond the 5% allowance is not modelled. Training memory is not modelled. Multi-GPU splits are not modelled. State-space and multi-latent architectures are not in the presets; using the heuristic on them will be wrong. Diffusion text-encoder and VAE activations are not itemised on their own; they are absorbed into the overhead and the calibration constant.

If the total lands within about 512 MiB of the GPU limit, treat "fits" as "maybe". Fragmentation is enough to flip it.
