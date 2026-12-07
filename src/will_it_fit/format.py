"""Plain-text rendering of an estimate."""

from __future__ import annotations

from typing import Any

from will_it_fit.engine import fmt_number, format_count, format_gib


def _row(label: str, value: str, detail: str = "", indent: int = 0) -> str:
    pad = " " * indent
    text = f"{pad}{label:<22}{value:>12}"
    if detail:
        text += f"   {detail}"
    return text


def render_text(result: dict[str, Any]) -> str:
    lines: list[str] = [
        f"will-it-fit {result['version']}",
        "Rough estimate. Not a measurement.",
        "",
        result["name"],
    ]
    if result.get("preset_id"):
        lines.append(f"Preset                  {result['preset_id']}")
    if result.get("source"):
        lines.append(f"Source                  {result['source']}")
    precision = result["precision"]
    lines.append(
        f"Parameters              {result['params']:,} ({format_count(result['params'])})"
    )
    lines.append(
        f"Precision               {precision['label']} "
        f"({fmt_number(precision['bits_per_weight'])} bits/weight)"
    )
    shape = result.get("shape") or {}
    if result["kind"] == "llm":
        lines.append(f"Context                 {shape['context']:,} tokens")
        arch = result.get("architecture") or {}
        origin = arch.get("source") or "request"
        if origin == "heuristic":
            origin = f"heuristic {arch.get('heuristic_id')}"
        lines.append(
            "KV cache                "
            f"{arch.get('layers')} layers, {arch.get('kv_heads')} KV heads, "
            f"head dim {arch.get('head_dim')} ({origin})"
        )
    else:
        frame_word = "frame" if shape["frames"] == 1 else "frames"
        lines.append(
            f"Canvas                  {shape['width']}x{shape['height']}, "
            f"{shape['frames']} {frame_word}, {shape['tokens']} tokens"
        )
    lines.append("")
    for item in result["items"]:
        lines.append(_row(item["label"], format_gib(item["bytes"]), item.get("detail") or ""))
        for part in item.get("parts") or []:
            note = part["precision"]
            if part.get("approximate"):
                note += ", approximate"
            lines.append(_row(part["label"], format_gib(part["bytes"]), note, indent=2))
    lines.append(_row("Total", format_gib(result["total_bytes"])))
    lines.append("")
    if result["unified"]:
        pool = result["vram_bytes"] + result["ram_bytes"]
        lines.append(_row("Unified pool", format_gib(pool)))
    else:
        lines.append(_row("Usable GPU", format_gib(result["vram_bytes"])))
        lines.append(_row("Usable RAM", format_gib(result["ram_bytes"])))
    lines.append("")
    lines.append(result["verdict_label"])
    lines.append(result["summary"])
    if result["verdict"] == "full_gpu":
        lines.append(_row("Headroom", format_gib(result["headroom_bytes"])))
    elif result["verdict"] == "offload":
        lines.append(_row("On GPU", format_gib(result["gpu_bytes"])))
        lines.append(_row("Spills to RAM", format_gib(result["spill_bytes"])))
        lines.append(_row("RAM left", format_gib(result["headroom_bytes"])))
    else:
        lines.append(_row("Shortfall", format_gib(result["shortfall_bytes"])))
    if result.get("params_note"):
        lines.append("")
        lines.append("Parameter note")
        lines.append(result["params_note"])
    if result.get("warnings"):
        lines.append("")
        lines.append("Warnings")
        for warning in result["warnings"]:
            lines.append(f"- {warning}")
    lines.append("")
    lines.append("Assumptions")
    for assumption in result["assumptions"]:
        lines.append(f"- {assumption}")
    lines.append("")
    lines.append("This is a rough estimate. It is not an exact prediction.")
    lines.append("Formulas: docs/formulas.md")
    return "\n".join(lines) + "\n"


def render_preset_list(presets: dict[str, Any]) -> str:
    lines = ["Presets", ""]
    current = None
    for preset in presets["presets"]:
        if preset["kind"] != current:
            current = preset["kind"]
            lines.append(current)
        if preset["kind"] == "llm":
            size = format_count(preset["params"])
        else:
            total = sum(component["params"] for component in preset["components"])
            size = format_count(total)
        lines.append(f"  {preset['id']:<22} {size:<8} {preset['name']}")
        lines.append(f"  {'':<22} {preset['source']}")
    lines.append("")
    lines.append("Sizes are published parameter counts (decimal billions), not file sizes.")
    return "\n".join(lines) + "\n"
