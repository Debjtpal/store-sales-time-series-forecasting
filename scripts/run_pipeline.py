"""CLI runner for the Store Sales Medallion MLOps Pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.config import SAMPLE_EXCEL_DIR
from src.pipeline import run_mlops_pipeline_from_paths

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Store Sales Medallion MLOps Pipeline")
    parser.add_argument(
        "--file",
        type=str,
        default=str(SAMPLE_EXCEL_DIR / "store_sales_raw.xlsx"),
        help="Path to raw Excel (.xlsx/.xls) or CSV file",
    )
    args = parser.parse_args()
    path = Path(args.file)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    result = run_mlops_pipeline_from_paths([path])
    if result.get("duplicate"):
        print(json.dumps({
            "status": result["status"],
            "duplicate": True,
            "run_id": result["run_id"],
            "message": "This input was already queued; no duplicate pipeline run was started.",
        }, indent=2))
        return
    summary = {
        "run_id": result["run_id"],
        "duration_seconds": result["duration_seconds"],
        "cleaning": {
            "raw_rows": result["cleaning_report"]["raw_rows"],
            "cleaned_rows": result["cleaning_report"]["cleaned_rows"],
            "total_removed_rows": result["cleaning_report"]["total_removed_rows"],
            "breakdown": result["cleaning_report"]["removal_breakdown"],
        },
        "bronze_cosmos_docs": result["bronze_stats"]["cosmos_docs_written"],
        "silver_cosmos_docs": result["silver_stats"]["cosmos_docs_written"],
        "gold_cosmos_docs": result["gold_stats"]["cosmos_docs_written"],
        "metrics": result["training_output"]["metrics"],
        "cosmos_ui_url": result["cosmos_ui_url"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
