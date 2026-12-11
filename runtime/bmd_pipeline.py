"""Portable inference and external-validation runtime for the locked BMD model.

The implementation intentionally reproduces the audited V4 Original-512 contract:
aspect-ratio-preserving letterbox, ImageNet normalization, two independent
BioMedCLIP-transferred ResNet-18 backbones, 17-hook/3,904-dimensional features
per route, concatenation to 7,808 dimensions, train-only StandardScaler, and
the locked Ridge regressor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from PIL import Image
from scipy import stats
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from tqdm.auto import tqdm


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 512
FEATURE_DIMENSION = 3904
CONCATENATED_DIMENSION = 7808
REFERENCE_BATCH_SIZE = 32
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).resolve().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_logger(log_path: str | Path, *, name: str) -> logging.Logger:
    path = Path(log_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def progress_iterator(
    iterable: Iterable[Any],
    *,
    total: int,
    description: str,
    logger: logging.Logger,
) -> Iterator[Any]:
    """Display one tqdm bar and retain coarse progress in the run log."""
    if total <= 0:
        raise ValueError("progress total must be positive")
    next_log = 0.1
    with tqdm(iterable, total=total, desc=description, unit="batch", dynamic_ncols=True) as bar:
        for completed, item in enumerate(bar, start=1):
            yield item
            fraction = completed / total
            if completed == 1 or completed == total or fraction + 1e-12 >= next_log:
                logger.info(
                    "%s progress=%d/%d (%.1f%%)",
                    description,
                    completed,
                    total,
                    100.0 * fraction,
                )
                while next_log <= fraction + 1e-12:
                    next_log += 0.1


class ResNet18BMD(nn.Module):
    """Exact target architecture used by the locked Stage-1 checkpoints."""

    def __init__(self) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(int(backbone.fc.in_features), 1)

    def forward(self, inputs: Tensor) -> Tensor:
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))

    def feature_hook_modules(self) -> Iterator[nn.Conv2d]:
        yield self.conv1
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                yield block.conv1
                yield block.conv2


@torch.inference_mode()
def extract_multilayer_features(model: ResNet18BMD, inputs: Tensor) -> Tensor:
    collected: list[Tensor] = []
    handles = [
        module.register_forward_hook(
            lambda _module, _arguments, output: collected.append(output)
        )
        for module in model.feature_hook_modules()
    ]
    model.eval()
    try:
        model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    if len(collected) != 17:
        raise RuntimeError(f"expected 17 hook outputs, got {len(collected)}")
    features = torch.cat([item.mean(dim=(2, 3)) for item in collected], dim=1)
    if features.ndim != 2 or features.shape[1] != FEATURE_DIMENSION:
        raise RuntimeError(f"expected feature shape [B,3904], got {tuple(features.shape)}")
    return features


def _letterbox_geometry(width: int, height: int, target_size: int = IMAGE_SIZE) -> dict[str, int]:
    if width <= 0 or height <= 0 or target_size <= 0:
        raise ValueError("image width, height and target size must be positive")
    scale = min(target_size / width, target_size / height)
    resized_width = min(target_size, max(1, int(round(width * scale))))
    resized_height = min(target_size, max(1, int(round(height * scale))))
    width_padding = target_size - resized_width
    height_padding = target_size - resized_height
    return {
        "resized_width": resized_width,
        "resized_height": resized_height,
        "pad_left": width_padding // 2,
        "pad_top": height_padding // 2,
    }


def _letterbox(
    image: Image.Image,
    *,
    geometry: dict[str, int],
    resample: Image.Resampling,
    padding_value: int,
) -> np.ndarray:
    resized = image.resize(
        (geometry["resized_width"], geometry["resized_height"]),
        resample=resample,
        reducing_gap=3.0 if resample != Image.Resampling.NEAREST else None,
    )
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=int(padding_value))
    canvas.paste(resized, (geometry["pad_left"], geometry["pad_top"]))
    return np.asarray(canvas, dtype=np.uint8).copy()


def preprocess_png_pair(
    image_path: str | Path,
    thoracic_mask_path: str | Path,
) -> tuple[np.ndarray, np.ndarray]:
    image_path = Path(image_path).resolve()
    mask_path = Path(thoracic_mask_path).resolve()
    with Image.open(image_path) as opened_image:
        if opened_image.format != "PNG" or opened_image.mode != "L":
            raise ValueError(f"CXR must be an 8-bit grayscale PNG: {image_path}")
        image = opened_image.copy()
    with Image.open(mask_path) as opened_mask:
        if opened_mask.format != "PNG":
            raise ValueError(f"thoracic mask must be PNG: {mask_path}")
        mask = opened_mask.convert("L")
    if mask.size != image.size:
        raise ValueError(
            f"CXR/mask size mismatch: {image_path}={image.size}, {mask_path}={mask.size}"
        )
    geometry = _letterbox_geometry(image.width, image.height)
    cached_image = _letterbox(
        image,
        geometry=geometry,
        resample=Image.Resampling.BILINEAR,
        padding_value=0,
    )
    cached_mask = (
        _letterbox(
            mask,
            geometry=geometry,
            resample=Image.Resampling.NEAREST,
            padding_value=0,
        )
        > 0
    ).astype(np.uint8)
    if int(cached_mask.sum()) <= 0:
        raise ValueError(f"thoracic mask is empty after resize: {mask_path}")
    return cached_image, cached_mask


def load_cached_pair(cache_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(cache_path).resolve()
    with np.load(path, allow_pickle=False) as cached:
        if "image" not in cached.files or "masks" not in cached.files:
            raise ValueError(f"cache missing image/masks: {path}")
        image = cached["image"].copy()
        masks = cached["masks"].copy()
    if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or image.dtype != np.uint8:
        raise ValueError(f"cache image contract mismatch: {path}")
    if masks.shape != (4, IMAGE_SIZE, IMAGE_SIZE) or masks.dtype != np.uint8:
        raise ValueError(f"cache mask contract mismatch: {path}")
    thoracic = (masks[3] > 0).astype(np.uint8)
    if int(thoracic.sum()) <= 0:
        raise ValueError(f"cache thoracic mask is empty: {path}")
    return image, thoracic


def _resolve_path(value: str, *, parent: Path) -> str:
    path = Path(str(value).strip()).expanduser()
    if not path.is_absolute():
        path = parent / path
    return str(path.resolve())


def load_prediction_manifest(path: str | Path) -> pd.DataFrame:
    manifest_path = Path(path).resolve()
    frame = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    required = {"patient_id", "center"}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"manifest missing columns: {missing}")
    if frame.empty:
        raise ValueError("manifest is empty")
    for column in ("patient_id", "center"):
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"manifest contains empty {column}")
    if "case_uid" not in frame:
        frame["case_uid"] = frame["center"] + "::" + frame["patient_id"]
    else:
        frame["case_uid"] = frame["case_uid"].astype(str).str.strip()
    if frame["case_uid"].eq("").any() or frame["case_uid"].duplicated().any():
        raise ValueError("case_uid must be non-empty and unique")

    has_cache = "cache_path" in frame and frame["cache_path"].str.strip().ne("").any()
    has_raw = {"image_path", "mask_thoracic_spine_path"}.issubset(frame.columns)
    if not has_cache and not has_raw:
        raise ValueError(
            "manifest must provide cache_path, or image_path + mask_thoracic_spine_path"
        )
    for column in ("cache_path", "image_path", "mask_thoracic_spine_path"):
        if column in frame:
            frame[column] = [
                _resolve_path(value, parent=manifest_path.parent) if str(value).strip() else ""
                for value in frame[column]
            ]
    for row in frame.itertuples(index=False):
        row_data = row._asdict()
        cache_path = str(row_data.get("cache_path", "")).strip()
        if cache_path:
            if not Path(cache_path).is_file():
                raise FileNotFoundError(f"cache not found: {cache_path}")
            continue
        image_path = str(row_data.get("image_path", "")).strip()
        mask_path = str(row_data.get("mask_thoracic_spine_path", "")).strip()
        if not image_path or not mask_path:
            raise ValueError(f"{row_data['case_uid']} lacks cache or raw image/mask paths")
        if not Path(image_path).is_file() or not Path(mask_path).is_file():
            raise FileNotFoundError(
                f"raw input not found for {row_data['case_uid']}: {image_path}, {mask_path}"
            )

    if "bmd" in frame:
        numeric = pd.to_numeric(frame["bmd"].replace("", np.nan), errors="coerce")
        frame["bmd"] = numeric.astype(float)
    else:
        frame["bmd"] = np.nan
    return frame.reset_index(drop=True)


class PredictionDataset(Dataset[dict[str, Any]]):
    def __init__(self, manifest: pd.DataFrame) -> None:
        self.frame = manifest.reset_index(drop=True).copy()

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        cache_path = str(row.get("cache_path", "")).strip()
        if cache_path:
            image, thoracic_mask = load_cached_pair(cache_path)
        else:
            image, thoracic_mask = preprocess_png_pair(
                row["image_path"], row["mask_thoracic_spine_path"]
            )
        base = torch.from_numpy(image).float().div_(255.0).unsqueeze(0)
        thoracic = base * torch.from_numpy(thoracic_mask).float().unsqueeze(0)
        base = (base.repeat(3, 1, 1) - IMAGENET_MEAN) / IMAGENET_STD
        thoracic = (thoracic.repeat(3, 1, 1) - IMAGENET_MEAN) / IMAGENET_STD
        return {
            "base": base,
            "thoracic": thoracic,
            "case_uid": str(row["case_uid"]),
            "center": str(row["center"]),
            "patient_id": str(row["patient_id"]),
            "bmd": torch.tensor(float(row["bmd"]), dtype=torch.float64),
        }


def _expected_paths(route: str) -> tuple[Path, Path]:
    if route == "base":
        return (
            PACKAGE_ROOT / "models/base_best.ckpt",
            PACKAGE_ROOT / "configs/base_training_resolved.yaml",
        )
    if route == "thoracic":
        return (
            PACKAGE_ROOT / "models/thoracic_best.ckpt",
            PACKAGE_ROOT / "configs/thoracic_training_resolved.yaml",
        )
    raise ValueError(f"unknown route: {route}")


def load_target_model(route: str, *, device: torch.device) -> tuple[ResNet18BMD, dict[str, Any]]:
    checkpoint_path, resolved_path = _expected_paths(route)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if sha256_file(resolved_path) != str(checkpoint.get("config_sha256", "")):
        raise ValueError(f"{route} checkpoint/resolved config SHA mismatch")
    audit = checkpoint.get("audit_metadata")
    if not isinstance(audit, dict):
        raise ValueError(f"{route} checkpoint lacks audit_metadata")
    source = audit.get("source_model", {})
    route_audit = audit.get("route", {})
    variant = audit.get("variant", {})
    if source.get("name") != "biomedclip_vit_b16_224":
        raise ValueError(f"{route} source model mismatch: {source.get('name')}")
    if route_audit.get("name") != route:
        raise ValueError(f"{route} route audit mismatch")
    if variant.get("name") != "original_512":
        raise ValueError(f"{route} variant audit mismatch: {variant.get('name')}")
    if audit.get("imagenet_normalize") is not True:
        raise ValueError(f"{route} checkpoint did not lock ImageNet normalization")
    model = ResNet18BMD()
    model.load_state_dict(checkpoint["target_model_state"], strict=True)
    del checkpoint
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, {
        "route": route,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "resolved_config_path": str(resolved_path),
        "resolved_config_sha256": sha256_file(resolved_path),
    }


def load_locked_regressor() -> tuple[dict[str, Any], dict[str, Any]]:
    path = PACKAGE_ROOT / "models/ridge_model.joblib"
    payload = joblib.load(path)
    expected = {
        "schema_version": 1,
        "representation": "biomedclip_vit_b16_224",
        "variant": "original_512",
        "feature_set": "base_thoracic",
        "regressor": "ridge",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"regressor metadata mismatch: {key}")
    if payload.get("best_parameters") != {"alpha": 10000.0}:
        raise ValueError(f"unexpected Ridge parameters: {payload.get('best_parameters')}")
    names = np.asarray(payload.get("feature_names"))
    if names.shape != (CONCATENATED_DIMENSION,) or len(set(names.tolist())) != len(names):
        raise ValueError("regressor feature-name contract mismatch")
    if int(payload["scaler"].n_features_in_) != CONCATENATED_DIMENSION:
        raise ValueError("scaler feature dimension mismatch")
    if int(payload["model"].n_features_in_) != CONCATENATED_DIMENSION:
        raise ValueError("Ridge feature dimension mismatch")
    return payload, {
        "path": str(path),
        "sha256": sha256_file(path),
        "best_parameters": payload["best_parameters"],
        "feature_dimension": CONCATENATED_DIMENSION,
        "scaler_fit_cases": int(np.asarray(payload["scaler"].n_samples_seen_).max()),
    }


def resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)
    return device


def predict_manifest(
    manifest_path: str | Path,
    *,
    device_name: str,
    batch_size: int,
    num_workers: int,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    started = time.time()
    manifest_path = Path(manifest_path).resolve()
    manifest = load_prediction_manifest(manifest_path)
    device = resolve_device(device_name)
    logger.info(
        "prediction started cases=%d device=%s batch_size=%d workers=%d",
        len(manifest),
        device,
        batch_size,
        num_workers,
    )
    base_model, base_provenance = load_target_model("base", device=device)
    thoracic_model, thoracic_provenance = load_target_model("thoracic", device=device)
    regression_payload, regression_provenance = load_locked_regressor()

    loader = DataLoader(
        PredictionDataset(manifest),
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    rows: list[dict[str, Any]] = []
    iterator = progress_iterator(
        loader,
        total=len(loader),
        description="BMD prediction",
        logger=logger,
    )
    for batch in iterator:
        base_inputs = batch["base"].to(device, non_blocking=True)
        thoracic_inputs = batch["thoracic"].to(device, non_blocking=True)
        base_features = extract_multilayer_features(base_model, base_inputs)
        thoracic_features = extract_multilayer_features(thoracic_model, thoracic_inputs)
        features = torch.cat([base_features, thoracic_features], dim=1)
        if features.shape[1] != CONCATENATED_DIMENSION:
            raise RuntimeError(f"unexpected concatenated feature shape: {tuple(features.shape)}")
        features_numpy = features.cpu().numpy().astype(np.float32, copy=False)
        predictions = np.asarray(
            regression_payload["model"].predict(
                regression_payload["scaler"].transform(features_numpy)
            ),
            dtype=np.float64,
        )
        labels = batch["bmd"].numpy().astype(np.float64, copy=False)
        for index, prediction in enumerate(predictions):
            if not np.isfinite(prediction):
                raise RuntimeError("prediction contains non-finite value")
            target = float(labels[index])
            row = {
                "case_uid": str(batch["case_uid"][index]),
                "center": str(batch["center"][index]),
                "patient_id": str(batch["patient_id"][index]),
                "predicted_bmd": float(prediction),
            }
            if np.isfinite(target):
                row["target_bmd"] = target
                row["absolute_error"] = abs(float(prediction) - target)
            rows.append(row)

    predictions_frame = pd.DataFrame(rows)
    if len(predictions_frame) != len(manifest):
        raise RuntimeError("prediction row count does not match manifest")
    if predictions_frame["case_uid"].duplicated().any():
        raise RuntimeError("prediction output contains duplicate case_uid")
    elapsed = time.time() - started
    provenance = {
        "schema_version": 1,
        "package": "0917_best_bmd_model",
        "input_manifest": str(manifest_path),
        "input_manifest_sha256": sha256_file(manifest_path),
        "cases": len(predictions_frame),
        "device": str(device),
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "elapsed_seconds": elapsed,
        "base": base_provenance,
        "thoracic": thoracic_provenance,
        "regression": regression_provenance,
        "feature_contract": {
            "hook_count_per_route": 17,
            "single_route_dimension": FEATURE_DIMENSION,
            "concatenated_dimension": CONCATENATED_DIMENSION,
            "imagenet_normalize": True,
            "image_size": IMAGE_SIZE,
            "reference_batch_size": REFERENCE_BATCH_SIZE,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    logger.info("prediction completed cases=%d elapsed_seconds=%.3f", len(rows), elapsed)
    return predictions_frame, provenance


def _paired_arrays(targets: Iterable[float], predictions: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    target = np.asarray(list(targets), dtype=np.float64)
    prediction = np.asarray(list(predictions), dtype=np.float64)
    if target.ndim != 1 or prediction.ndim != 1 or target.size == 0:
        raise ValueError("target/prediction must be non-empty 1D arrays")
    if target.size != prediction.size:
        raise ValueError("target/prediction lengths differ")
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("target/prediction contains non-finite values")
    return target, prediction


def icc_absolute_agreement_single(
    targets: Iterable[float], predictions: Iterable[float]
) -> float:
    target, prediction = _paired_arrays(targets, predictions)
    n = target.size
    if n < 2:
        return float("nan")
    ratings = np.column_stack([target, prediction])
    grand_mean = float(ratings.mean())
    row_means = ratings.mean(axis=1)
    column_means = ratings.mean(axis=0)
    ms_rows = 2.0 * float(np.square(row_means - grand_mean).sum()) / (n - 1)
    ms_columns = n * float(np.square(column_means - grand_mean).sum())
    residual = ratings - row_means[:, None] - column_means[None, :] + grand_mean
    ms_error = float(np.square(residual).sum()) / (n - 1)
    denominator = ms_rows + ms_error + 2.0 * (ms_columns - ms_error) / n
    if denominator == 0:
        return float("nan")
    return float((ms_rows - ms_error) / denominator)


def _bootstrap_icc(
    target: np.ndarray,
    prediction: np.ndarray,
    *,
    iterations: int,
    seed: int,
    description: str,
    logger: logging.Logger,
) -> tuple[float | None, float | None, int]:
    if iterations <= 0:
        return None, None, 0
    rng = np.random.default_rng(int(seed))
    values: list[float] = []
    iterator = progress_iterator(
        range(iterations),
        total=iterations,
        description=description,
        logger=logger,
    )
    for _ in iterator:
        indices = rng.integers(0, target.size, size=target.size)
        value = icc_absolute_agreement_single(target[indices], prediction[indices])
        if np.isfinite(value):
            values.append(float(value))
    if len(values) < 2:
        return None, None, len(values)
    lower, upper = np.quantile(np.asarray(values), [0.025, 0.975])
    return float(lower), float(upper), len(values)


def regression_metrics(
    frame: pd.DataFrame,
    *,
    cohort: str,
    bootstrap_iterations: int,
    seed: int,
    logger: logging.Logger,
) -> dict[str, Any]:
    target, prediction = _paired_arrays(frame["target_bmd"], frame["predicted_bmd"])
    residual = prediction - target
    denominator = float(np.square(target - target.mean()).sum())
    if target.size >= 2 and np.std(target) > 0 and np.std(prediction) > 0:
        pearson = float(stats.pearsonr(target, prediction).statistic)
        spearman = float(stats.spearmanr(target, prediction).statistic)
    else:
        pearson = spearman = None
    icc = icc_absolute_agreement_single(target, prediction)
    lower, upper, valid = _bootstrap_icc(
        target,
        prediction,
        iterations=bootstrap_iterations,
        seed=seed,
        description=f"ICC bootstrap {cohort}",
        logger=logger,
    )
    residual_sd = float(residual.std(ddof=1)) if target.size >= 2 else None
    bias = float(residual.mean())
    return {
        "cohort": cohort,
        "n": int(target.size),
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
        "r2": 1.0 - float(np.square(residual).sum()) / denominator if denominator > 0 else None,
        "pearson": pearson,
        "spearman": spearman,
        "icc_a_1": float(icc) if np.isfinite(icc) else None,
        "icc_ci95_lower": lower,
        "icc_ci95_upper": upper,
        "icc_bootstrap_valid": valid,
        "icc_bootstrap_requested": int(bootstrap_iterations),
        "bland_altman_bias": bias,
        "bland_altman_lower_loa": bias - 1.96 * residual_sd if residual_sd is not None else None,
        "bland_altman_upper_loa": bias + 1.96 * residual_sd if residual_sd is not None else None,
    }


def evaluate_external_predictions(
    frame: pd.DataFrame,
    *,
    bootstrap_iterations: int,
    seed: int,
    logger: logging.Logger,
) -> pd.DataFrame:
    required = {"case_uid", "center", "target_bmd", "predicted_bmd"}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"prediction frame lacks labels/columns: {missing}")
    if frame["target_bmd"].isna().any():
        raise ValueError("external validation requires BMD for every case")
    rows = [
        regression_metrics(
            frame,
            cohort="external_all_pooled",
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
            logger=logger,
        )
    ]
    for offset, center in enumerate(sorted(frame["center"].astype(str).unique()), start=1):
        rows.append(
            regression_metrics(
                frame.loc[frame["center"] == center],
                cohort=center,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed + offset,
                logger=logger,
            )
        )
    return pd.DataFrame(rows)


def save_json(payload: Any, path: str | Path) -> None:
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def json_safe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw in frame.to_dict(orient="records"):
        item: dict[str, Any] = {}
        for key, value in raw.items():
            if value is None or (isinstance(value, float) and math.isnan(value)):
                item[key] = None
            elif isinstance(value, np.generic):
                item[key] = value.item()
            else:
                item[key] = value
        records.append(item)
    return records
