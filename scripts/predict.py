#!/usr/bin/env python
"""Predict BMD for labeled or unlabeled cases with the locked 0917 package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from runtime.bmd_pipeline import (  # noqa: E402
    configure_logger,
    json_safe_records,
    predict_manifest,
    save_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locked BioMedCLIP→dual-ResNet18→Ridge BMD prediction"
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
    return parser.parse_args()


def prepare_output_directory(path: Path) -> Path:
    output = path.resolve()
    output.mkdir(parents=True, exist_ok=True)
    protected = ("predictions.csv", "run_provenance.json", "prediction.log")
    existing = [name for name in protected if (output / name).exists()]
    if existing:
        raise FileExistsError(
            f"output directory already contains run artifacts: {existing}; use a new directory"
        )
    return output


def main() -> None:
    args = parse_args()
    output = prepare_output_directory(args.output_dir)
    logger = configure_logger(output / "prediction.log", name="0917_predict")
    frame, provenance = predict_manifest(
        args.manifest,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        logger=logger,
    )
    frame.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
    provenance["outputs"] = {
        "predictions": str((output / "predictions.csv").resolve()),
        "log": str((output / "prediction.log").resolve()),
    }
    provenance["preview"] = json_safe_records(frame.head(5))
    save_json(provenance, output / "run_provenance.json")
    logger.info("outputs written to %s", output)


if __name__ == "__main__":
    main()
