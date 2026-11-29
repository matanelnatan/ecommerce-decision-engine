"""Unified Data Lineage recorder and automatic Mermaid flowchart generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LINEAGE_DIR = PROJECT_ROOT / "artifacts" / "lineage"


def record_step_lineage(
    step_id: str,
    step_name: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    metrics: dict[str, Any],
    lineage_dir: Path = LINEAGE_DIR,
) -> Path:
    """Persist structured metadata for a pipeline step and refresh the Mermaid diagram."""
    lineage_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step_id": step_id,
        "step_name": step_name,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs,
        "outputs": outputs,
        "metrics": metrics,
    }
    out_path = lineage_dir / f"{step_id}.json"
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    render_mermaid_lineage(lineage_dir=lineage_dir)
    return out_path


def render_mermaid_lineage(lineage_dir: Path = LINEAGE_DIR) -> Path:
    """Generate a Markdown document with a Mermaid flowchart from recorded step JSONs."""
    lineage_dir.mkdir(parents=True, exist_ok=True)
    step_files = sorted(lineage_dir.glob("step*.json"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in step_files]

    lines: list[str] = [
        "# Pipeline Data Lineage & Funnel",
        "",
        "Auto-generated from `artifacts/lineage/*.json`. Do not edit manually.",
        "",
        "```mermaid",
        "flowchart TD",
    ]

    for idx, rec in enumerate(records):
        node_id = rec["step_id"].upper()
        title = rec["step_name"]
        m = rec.get("metrics", {})

        detail_parts: list[str] = []
        if "clean_rows" in m:
            detail_parts.append(f"Clean Rows: {m['clean_rows']:,}")
        if "dropped_rows" in m:
            detail_parts.append(f"Dropped/Deduped: {m['dropped_rows']:,}")
        if "unique_products" in m:
            detail_parts.append(f"Products: {m['unique_products']:,}")
        if "train_rows" in m:
            detail_parts.append(
                f"Train: {m['train_rows']:,} | Val: {m['val_rows']:,} | Test: {m['test_rows']:,}"
            )
        if "negative_rate_pct" in m:
            detail_parts.append(f"Defect/Neg Rate: {m['negative_rate_pct']}%")

        label = f"{rec['step_id']}: {title}"
        if detail_parts:
            label += "<br/>" + "<br/>".join(detail_parts)

        lines.append(f'    {node_id}["{label}"]')
        if idx > 0:
            prev_id = records[idx - 1]["step_id"].upper()
            lines.append(f"    {prev_id} --> {node_id}")

    lines.extend(["```", ""])

    md_path = lineage_dir / "pipeline_lineage.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path