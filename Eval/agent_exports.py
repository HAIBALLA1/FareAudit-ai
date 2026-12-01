"""Persist evaluation results and apply optional offline human judgments."""

import csv
import json
from pathlib import Path

from .agent_metrics import aggregate

QUALITATIVE_METRICS = ("faithfulness", "answer_relevance")
SCORE_FIELDS = ("scenario_id", "system", *QUALITATIVE_METRICS)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apply_human_scores(results: dict, scores_file: Path) -> None:
    rows = {(row["scenario_id"], row["system"]): row for row in results["cases"]}
    reviewed_cases: set[tuple[str, str]] = set()
    with scores_file.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(SCORE_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("The review CSV is missing required score columns.")
        for record in reader:
            key = record["scenario_id"], record["system"]
            if key not in rows or key in reviewed_cases:
                raise ValueError(f"Unknown or duplicate case and system in review CSV: {key}")
            reviewed_cases.add(key)
            for metric in QUALITATIVE_METRICS:
                field = record[metric].strip()
                if not field:
                    continue
                value = float(field)
                if value not in (0, 0.5, 1):
                    raise ValueError(f"Review score must be 0, 0.5, or 1 for {key} / {metric}")
                if not rows[key]["metrics"]["structured_output_validity"]:
                    raise ValueError(f"An unavailable report cannot be graded: {key}")
                rows[key]["metrics"][metric] = value


def display(value: float | int | None) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.4f}"


def export_results(results: dict, output: Path) -> None:
    summary = {
        system: aggregate([row for row in results["cases"] if row["system"] == system])
        for system in sorted({row["system"] for row in results["cases"]})
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(
        json.dumps({**results, "summary": summary}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_csv(output / "results.csv", [
        {
            **{name: value for name, value in row.items()
               if name not in ("response", "metrics", "tools", "successful_tools")},
            "tools": ", ".join(row["tools"]),
            "successful_tools": ", ".join(row.get("successful_tools", [])),
            **row["metrics"],
        }
        for row in results["cases"]
    ])
    write_csv(output / "human_scores.csv", [
        {key: row.get(key, row["metrics"].get(key)) for key in SCORE_FIELDS}
        for row in results["cases"]
        if row["metrics"]["structured_output_validity"]
    ] or [dict.fromkeys(SCORE_FIELDS, "")])

    headers = ["Metric", *summary]
    rows = [
        [metric, *(display(summary[name][metric]) for name in summary)]
        for metric, value in next(iter(summary.values())).items()
        if not isinstance(value, dict)
    ]
    table = "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [headers, ["---"] * len(headers), *rows]
    )
    (output / "results.md").write_text(
        f"# FareAudit evaluation\n\n"
        f"Split `{results['split']}`, mode `{results['mode']}`, model `{results['model']}`."
        f"\n\n{table}\n\n"
        "A dash indicates an unavailable measurement. Qualitative scores require human review. "
        "See results.json for the selected cases, error codes, and individual reports.\n",
        encoding="utf-8",
    )
