"""Command-line interface. No network, no telemetry."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from will_it_fit import __version__
from will_it_fit.engine import PRECISIONS, FitError, run
from will_it_fit.format import render_preset_list, render_text
from will_it_fit.presets import load_presets


def build_parser() -> argparse.ArgumentParser:
    precision_help = ", ".join(PRECISIONS)
    parser = argparse.ArgumentParser(
        prog="will-it-fit",
        description=(
            "Roughly estimate whether a local AI model fits in GPU memory and system RAM. "
            "The result is an estimate, not a measurement."
        ),
    )
    parser.add_argument("--version", action="store_true", help="Print the version and exit.")
    parser.add_argument("--list-presets", action="store_true", help="Print bundled presets and exit.")
    parser.add_argument("--json", action="store_true", help="Print the estimate as JSON.")
    parser.add_argument("--preset", help="Preset id from --list-presets.")
    parser.add_argument("--params", help="LLM parameter count, such as 27b, 7.61b, or 123m.")
    parser.add_argument("--kind", choices=("llm", "diffusion"), help="Model kind. Inferred from the preset when omitted.")
    parser.add_argument("--precision", help=f"Weight precision. One of: {precision_help}.")
    parser.add_argument("--text-precision", help="Precision for diffusion text encoders. Defaults to --precision.")
    parser.add_argument("--vae-precision", help="Precision for the VAE. Defaults to --precision.")
    parser.add_argument("--activation-precision", default=None, help="Precision for diffusion activations. Default: fp16.")
    parser.add_argument("--vram", type=float, help="Usable GPU memory in GiB. 24 means 24 x 1024^3 bytes.")
    parser.add_argument("--ram", type=float, help="Usable system RAM in GiB.")
    parser.add_argument(
        "--unified",
        action="store_true",
        help="Treat VRAM and RAM as one pool, for machines with unified memory.",
    )
    parser.add_argument("--context", help="LLM context length. 32k means 32768. Default: 4096.")
    parser.add_argument("--kv-precision", help="KV cache precision. Default: fp16.")
    parser.add_argument("--layers", type=int, help="Transformer layer count.")
    parser.add_argument("--hidden", type=int, help="Hidden size.")
    parser.add_argument("--heads", type=int, help="Query head count.")
    parser.add_argument("--kv-heads", type=int, help="KV head count.")
    parser.add_argument("--head-dim", type=int, help="Head dimension.")
    parser.add_argument(
        "--component",
        action="append",
        default=[],
        metavar="NAME=COUNT[:ROLE]",
        help="Diffusion component, for example unet=2.6b:denoiser. Repeat for each component.",
    )
    parser.add_argument("--width", type=int, help="Image or video width in pixels.")
    parser.add_argument("--height", type=int, help="Image or video height in pixels.")
    parser.add_argument("--frames", type=int, help="Frame count. Use 1 for a still image.")
    parser.add_argument("--spatial-scale", type=int, help="Pixels per token along width and height.")
    parser.add_argument("--temporal-scale", type=int, help="Frames packed into one temporal latent step.")
    parser.add_argument(
        "--causal-time",
        action="store_true",
        help="Use 1 + floor((frames-1) / temporal scale), as in causal video VAEs.",
    )
    parser.add_argument(
        "--act-bytes-per-token",
        type=float,
        help="FP16 activation bytes budgeted per diffusion token.",
    )
    return parser


def spec_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "preset": args.preset,
        "params": args.params,
        "kind": args.kind,
        "precision": args.precision,
        "text_precision": args.text_precision,
        "vae_precision": args.vae_precision,
        "activation_precision": args.activation_precision,
        "vram_gib": args.vram,
        "ram_gib": args.ram,
        "unified": args.unified,
        "context": args.context,
        "kv_precision": args.kv_precision,
        "layers": args.layers,
        "hidden": args.hidden,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "components": args.component,
        "width": args.width,
        "height": args.height,
        "frames": args.frames,
        "spatial_scale": args.spatial_scale,
        "temporal_scale": args.temporal_scale,
        "causal_time": True if args.causal_time else None,
        "bytes_per_token_fp16": args.act_bytes_per_token,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        sys.stdout.write(f"will-it-fit {__version__}\n")
        return 0
    presets = load_presets()
    if args.list_presets:
        sys.stdout.write(render_preset_list(presets))
        return 0
    try:
        result = run(spec_from_args(args), presets)
    except FitError as exc:
        sys.stderr.write(f"will-it-fit: {exc}\n")
        return 2
    if args.json:
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    else:
        sys.stdout.write(render_text(result))
    return 0
