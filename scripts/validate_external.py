#!/usr/bin/env python
"""Run locked inference and calculate pooled/per-center external metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from runtime.bmd_pipeline import (  # noqa: E402
    configure_logger,
    evaluate_external_predictions,
    json_safe_records,
    predict_manifest,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="External validation for the locked 0917 BMD model"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Use 32 for exact reproduction of the locked CUDA feature extraction",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def prepare_output_directory(path: Path) -> Path:
    output = path.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protected = (
        "predictions.csv",
        "metrics.csv",
        "metrics.json",
        "run_provenance.json",
        "external_validation.log",
    )
    existing = [name for name in protected if (output / name).exists()]
    if existing:
        raise FileExistsError(
            f"output directory already contains run artifacts: {existing}; use a new directory"
        )
    return output


def main() -> None:
    args = parse_args()
    if args.bootstrap_iterations < 0:
        raise ValueError("bootstrap-iterations must be non-negative")
    output = prepare_output_directory(args.output_dir)
    logger = configure_logger(
        output / "external_validation.log", name="0917_external_validation"
    )
    predictions, provenance = predict_manifest(
        args.manifest,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        logger=logger,
    )
    if "target_bmd" not in predictions or predictions["target_bmd"].isna().any():
        raise ValueError("external validation manifest must provide BMD for every case")
    metrics = evaluate_external_predictions(
        predictions,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
        logger=logger,
    )
    predictions.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(output / "metrics.csv", index=False, encoding="utf-8-sig")
    save_json(json_safe_records(metrics), output / "metrics.json")
    provenance["evaluation"] = {
        "icc": "two-way mixed, single-measure, absolute-agreement ICC(A,1)",
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": args.seed,
        "pooled_external_method": "concatenate cases before metric calculation",
    }
    provenance["outputs"] = {
        "predictions": str((output / "predictions.csv").resolve()),
        "metrics_csv": str((output / "metrics.csv").resolve()),
        "metrics_json": str((output / "metrics.json").resolve()),
        "log": str((output / "external_validation.log").resolve()),
    }
    save_json(provenance, output / "run_provenance.json")
    logger.info("external validation outputs written to %s", output)


if __name__ == "__main__":
    main()
