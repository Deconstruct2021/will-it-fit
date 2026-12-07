# Contributing

will-it-fit is a public estimate. Pull requests for presets, formula corrections, and small fixes are welcome.

## Add a preset

1. Edit `src/will_it_fit/data/presets.json`. Keep the file as JSON, version `1`.
2. Copy it into the static site:

   ```bash
   python scripts/sync_web_presets.py
   ```

   `tests/test_presets.py` fails if the two copies diverge.
3. Run `python -m pytest`.

### Language model

```json
{
  "id": "example-7b",
  "name": "Example 7B",
  "kind": "llm",
  "source": "https://example.com/model-card",
  "params": 7000000000,
  "params_note": "Where the integer comes from, in one or two sentences.",
  "context_length": 8192,
  "architecture": {
    "layers": 32,
    "hidden": 4096,
    "heads": 32,
    "kv_heads": 8,
    "head_dim": 128
  }
}
```

`source` has to be a public model card, paper, or config. `params` is the weight-memory count: every expert, untied heads included when the publisher counts them. Say in `params_note` whether the integer is counted from a published config or rounded from a model-card figure such as "7.61B" (stored as `7.61 × 10^9`).

If some layers use a shorter attention window, add `kv_groups`. The layer counts must sum to `architecture.layers`:

```json
"kv_groups": [
  {"layers": 16, "window": 4096},
  {"layers": 16, "window": 8192}
]
```

For a mixture of experts, add `moe` with `experts`, `active`, and `active_params`. Memory still uses `params`, the full count.

Do not invent an architecture. If the card does not publish layers and KV heads, leave the preset out, or omit the unknown fields only when you are not claiming them. The estimator will not accept a half-specified architecture.

### Diffusion model

```json
{
  "id": "example-image",
  "name": "Example Image",
  "kind": "diffusion",
  "task": "image",
  "source": "https://example.com/model-card",
  "components": [
    {"name": "denoiser", "label": "Denoiser", "role": "denoiser", "params": 2000000000, "note": "Model card: 2B."},
    {"name": "text", "label": "Text encoder", "role": "text", "params": 123000000, "note": "About 123 million."}
  ],
  "defaults": {"width": 1024, "height": 1024, "frames": 1},
  "activation": {
    "spatial_scale": 8,
    "temporal_scale": 1,
    "causal_time": false,
    "bytes_per_token_fp16": 163840,
    "calibration": "State the canvas this constant was chosen for, and say it is a calibration target."
  }
}
```

Roles are `denoiser`, `text`, `vae`, and `other`. Set `"approximate": true` when the integer is not printed by the publisher. The calibration note has to say which resolution or clip it was aimed at. It is not a profiler result.

Video models that pack time the way Wan does set `causal_time` to true and `temporal_scale` to the published factor.

## Formula changes

Change `src/will_it_fit/engine.py` and `web/engine.js` together. `tests/test_js_parity.py` runs both on the same cases. Update `docs/formulas.md` and `web/formulas.html` in the same change, including any worked example whose number moved.

## What not to add

This is a public community project.

- No private information: no machine names, personal hardware setups, internal project names, private paths, prompts, or email addresses.
- No telemetry, accounts, or network calls in the library, the CLI, or the page.
- No paid APIs and no runtime dependencies beyond the Python standard library. Tests may use pytest.
- Author line stays "Deconstruct".

Examples use generic memory sizes, such as a 24 GiB GPU with 64 GiB RAM.
