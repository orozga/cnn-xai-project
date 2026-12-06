"""Perturbation & Noise Stability Analysis for XAI Attribution Maps.

Evaluates the robustness of attribution maps against controlled input image
perturbations:
- Gaussian noise (sigma = 0.05, 0.10)
- Gaussian blur (radius = 1.5, 3.0)
- Brightness changes (factor = 0.8, 1.2)
- Small spatial translations (dx, dy in pixels, with shift-aligned comparison)

Similarity metrics between original and perturbed attribution maps:
- Spearman rank correlation
- Cosine similarity
- Structural Similarity Index (SSIM)
- Model prediction consistency (% of perturbations preserving top-1 class)
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms
from tqdm import tqdm

from src.metrics import (
    compute_cosine_similarity,
    compute_spearman_correlation,
    compute_ssim,
)
from src.utils import get_sample_images_paths, load_and_preprocess_image
from src.xai_methods import AVAILABLE_METHODS, METHOD_LABELS, explain_image

IMAGENET_TENSOR_TRANSFORM = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


@dataclass(frozen=True)
class PerturbationSpec:
    name: str
    category: str
    params: dict[str, Any]
    shift_xy: tuple[int, int] = (0, 0)


DEFAULT_PERTURBATIONS: tuple[PerturbationSpec, ...] = (
    PerturbationSpec("gaussian_noise_0.05", "gaussian_noise", {"sigma": 0.05}),
    PerturbationSpec("gaussian_noise_0.10", "gaussian_noise", {"sigma": 0.10}),
    PerturbationSpec("gaussian_blur_1.5", "gaussian_blur", {"radius": 1.5}),
    PerturbationSpec("gaussian_blur_3.0", "gaussian_blur", {"radius": 3.0}),
    PerturbationSpec("brightness_0.8", "brightness", {"factor": 0.8}),
    PerturbationSpec("brightness_1.2", "brightness", {"factor": 1.2}),
    PerturbationSpec("shift_+6_+6", "shift", {"dx": 6, "dy": 6}, shift_xy=(6, 6)),
    PerturbationSpec("shift_-6_+6", "shift", {"dx": -6, "dy": 6}, shift_xy=(-6, 6)),
)


def apply_perturbation(
    image: Image.Image,
    spec: PerturbationSpec,
    seed: int = 42,
) -> Image.Image:
    """Apply a deterministic perturbation to a cropped RGB PIL image."""
    if spec.category == "gaussian_noise":
        sigma = float(spec.params.get("sigma", 0.05))
        rng = np.random.default_rng(seed)
        arr = np.asarray(image, dtype=np.float32) / 255.0
        noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape).astype(np.float32)
        perturbed = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((perturbed * 255.0).round().astype(np.uint8), mode="RGB")

    if spec.category == "gaussian_blur":
        radius = float(spec.params.get("radius", 1.5))
        return image.filter(ImageFilter.GaussianBlur(radius=radius))

    if spec.category == "brightness":
        factor = float(spec.params.get("factor", 1.0))
        return ImageEnhance.Brightness(image).enhance(factor)

    if spec.category == "shift":
        dx = int(spec.params.get("dx", 0))
        dy = int(spec.params.get("dy", 0))
        arr = np.asarray(image, dtype=np.uint8)
        h, w, _ = arr.shape
        # Pad with edge pixels to avoid artificial black borders
        pad_x = abs(dx)
        pad_y = abs(dy)
        padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
        # Shifting image content by (+dx, +dy) means reading from (pad_y - dy, pad_x - dx)
        y0 = pad_y - dy
        x0 = pad_x - dx
        shifted = padded[y0 : y0 + h, x0 : x0 + w]
        return Image.fromarray(shifted, mode="RGB")

    raise ValueError(f"Unsupported perturbation category: {spec.category}")


def _align_shifted_maps(
    orig_map: np.ndarray,
    pert_map: np.ndarray,
    shift_xy: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop overlapping regions of original and shifted attribution maps for equivariant comparison.

    If the image content was shifted by `(dx, dy)`, pixel `(y, x)` of the original image
    moves to `(y + dy, x + dx)` in the perturbed image. Comparing the overlapping sub-arrays
    measures stability without penalizing translation equivariance.
    """
    dx, dy = shift_xy
    if dx == 0 and dy == 0:
        return orig_map, pert_map

    h, w = orig_map.shape
    orig_y0 = max(0, -dy)
    orig_y1 = min(h, h - dy)
    orig_x0 = max(0, -dx)
    orig_x1 = min(w, w - dx)

    pert_y0 = max(0, dy)
    pert_y1 = min(h, h + dy)
    pert_x0 = max(0, dx)
    pert_x1 = min(w, w + dx)

    if orig_y1 <= orig_y0 or orig_x1 <= orig_x0:
        return orig_map, pert_map

    return (
        orig_map[orig_y0:orig_y1, orig_x0:orig_x1],
        pert_map[pert_y0:pert_y1, pert_x0:pert_x1],
    )


def _image_to_batch(image: Image.Image, device: torch.device) -> torch.Tensor:
    tensor = IMAGENET_TENSOR_TRANSFORM(image)
    return tensor.unsqueeze(0).to(device)


def _aggregate_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "minimum": 0.0, "maximum": 0.0}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {
        "mean": round(mean, 6),
        "std": round(math.sqrt(var), 6),
        "minimum": round(min(values), 6),
        "maximum": round(max(values), 6),
    }


def _plot_stability_summary(
    summary_by_method: dict[str, dict[str, Any]],
    save_path: Path,
) -> None:
    """Plot grouped bar chart of overall Spearman, Cosine, and SSIM per XAI method."""
    methods = list(summary_by_method.keys())
    if not methods:
        return

    labels = [METHOD_LABELS.get(m, m) for m in methods]
    spearman_means = [summary_by_method[m]["overall"]["spearman"]["mean"] for m in methods]
    cosine_means = [summary_by_method[m]["overall"]["cosine"]["mean"] for m in methods]
    ssim_means = [summary_by_method[m]["overall"]["ssim"]["mean"] for m in methods]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(methods)), 5))
    ax.bar(x - width, spearman_means, width, label="Spearman (↑)")
    ax.bar(x, cosine_means, width, label="Cosine (↑)")
    ax.bar(x + width, ssim_means, width, label="SSIM (↑)")

    ax.set_ylabel("Podobieństwo mapy atrybucji")
    ax.set_title("Stabilność metod XAI pod wpływem szumu i perturbacji")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _plot_stability_sample_grid(
    original_image: Image.Image,
    base_heatmap: np.ndarray,
    perturbed_entries: list[dict[str, Any]],
    method_key: str,
    image_name: str,
    save_path: Path,
) -> None:
    """Plot 2-row visual grid: perturbed images (row 1) and heatmaps with similarity (row 2)."""
    cols = len(perturbed_entries) + 1
    fig, axes = plt.subplots(2, cols, figsize=(3.2 * cols, 6.2))
    if cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title("Oryginał", fontsize=9)
    axes[0, 0].axis("off")

    axes[1, 0].imshow(original_image)
    axes[1, 0].imshow(base_heatmap, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(METHOD_LABELS.get(method_key, method_key), fontsize=9)
    axes[1, 0].axis("off")

    for col_idx, entry in enumerate(perturbed_entries, start=1):
        axes[0, col_idx].imshow(entry["image"])
        pred_mark = "✓" if entry["prediction_preserved"] else "✗"
        axes[0, col_idx].set_title(f"{entry['perturbation']}\nPred: {pred_mark}", fontsize=8)
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(entry["image"])
        axes[1, col_idx].imshow(entry["heatmap"], cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
        axes[1, col_idx].set_title(
            f"ρ={entry['spearman']:.2f} | cos={entry['cosine']:.2f}\nSSIM={entry['ssim']:.2f}",
            fontsize=8,
        )
        axes[1, col_idx].axis("off")

    fig.suptitle(f"Stabilność ({METHOD_LABELS.get(method_key, method_key)}) — {image_name}", fontsize=11)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def _save_stability_markdown(
    summary_by_method: dict[str, dict[str, Any]],
    perturbations: Sequence[PerturbationSpec],
    image_count: int,
    output_path: Path,
) -> None:
    """Write Polish Markdown report summarizing perturbation stability results."""
    lines = [
        "# Raport Analizy Stabilności Map Atrybucji (Szum i Perturbacje)",
        "",
        f"- **Liczba analizowanych obrazów:** `{image_count}`",
        f"- **Testowane perturbacje ({len(perturbations)}):** "
        + ", ".join(f"`{p.name}`" for p in perturbations),
        "- **Metryki podobieństwa:** Korelacja rangowa Spearmana (↑), Podobieństwo cosinusowe (↑), SSIM (↑)",
        "- **Uwaga dla przesunięć (`shift`):** Mapy są wyrównywane na części wspólnej przed pomiarem podobieństwa, aby badać stabilność bez karania ekwiwariantności translacyjnej.",
        "",
        "## Podsumowanie ogólne (średnia po wszystkich perturbacjach)",
        "",
        "| Metoda | Spearman (↑) | Cosine (↑) | SSIM (↑) | Zgodność predykcji (%) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for method_key, m_summary in summary_by_method.items():
        ov = m_summary["overall"]
        lines.append(
            f"| **{method_key}** | "
            f"{ov['spearman']['mean']:.4f} ± {ov['spearman']['std']:.4f} | "
            f"{ov['cosine']['mean']:.4f} ± {ov['cosine']['std']:.4f} | "
            f"{ov['ssim']['mean']:.4f} ± {ov['ssim']['std']:.4f} | "
            f"{m_summary['prediction_consistency_pct']:.1f}% |"
        )

    categories = sorted({p.category for p in perturbations})
    lines.extend(["", "## Wyniki w podziale na typ perturbacji (Spearman / Cosine / SSIM)", ""])
    header = "| Metoda | " + " | ".join(categories) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in categories) + " |"
    lines.extend([header, sep])

    for method_key, m_summary in summary_by_method.items():
        by_cat = m_summary["by_category"]
        cells = []
        for cat in categories:
            c = by_cat.get(cat)
            if c:
                cells.append(
                    f"{c['spearman']['mean']:.3f} / {c['cosine']['mean']:.3f} / {c['ssim']['mean']:.3f}"
                )
            else:
                cells.append("-")
        lines.append(f"| **{method_key}** | " + " | ".join(cells) + " |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stability_analysis(
    model_wrapper: Any,
    methods: Sequence[str] = AVAILABLE_METHODS,
    image_dir: str | Path = "data/sample_images",
    output_dir: str | Path = "results/stability",
    max_images: int = 30,
    perturbations: Sequence[PerturbationSpec] = DEFAULT_PERTURBATIONS,
    scorecam_max_channels: int | None = None,
    seed: int = 42,
    save_sample_grids: int = 2,
) -> dict[str, Any]:
    """Run perturbation & noise stability evaluation across specified XAI methods."""
    paths = sorted(get_sample_images_paths(str(image_dir)))
    if not paths:
        raise FileNotFoundError(
            f"No sample images found in {Path(image_dir).resolve()}"
        )
    if max_images > 0:
        paths = paths[:max_images]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = model_wrapper.device

    records_by_method: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}

    for img_idx, image_path in enumerate(
        tqdm(paths, desc="Stability analysis", unit="img")
    ):
        orig_image, orig_batch = load_and_preprocess_image(image_path)
        orig_batch = orig_batch.to(device)
        orig_logits = model_wrapper.predict(orig_batch)
        orig_class_idx = int(orig_logits.argmax(dim=1).item())

        # Precompute perturbed images & predictions once per image
        perturbed_inputs: list[tuple[PerturbationSpec, Image.Image, torch.Tensor, int, bool]] = []
        for p_idx, spec in enumerate(perturbations):
            pert_img = apply_perturbation(orig_image, spec, seed=seed + img_idx * 100 + p_idx)
            pert_batch = _image_to_batch(pert_img, device)
            pert_logits = model_wrapper.predict(pert_batch)
            pert_class_idx = int(pert_logits.argmax(dim=1).item())
            pred_preserved = pert_class_idx == orig_class_idx
            perturbed_inputs.append((spec, pert_img, pert_batch, pert_class_idx, pred_preserved))

        for method_key in methods:
            base_expl = explain_image(
                model_wrapper,
                orig_batch,
                method=method_key,
                target_class_idx=orig_class_idx,
                max_channels=scorecam_max_channels,
            )
            base_map = base_expl["heatmap"]
            sample_entries: list[dict[str, Any]] = []

            for spec, pert_img, pert_batch, pert_class_idx, pred_preserved in perturbed_inputs:
                pert_expl = explain_image(
                    model_wrapper,
                    pert_batch,
                    method=method_key,
                    target_class_idx=orig_class_idx,
                    max_channels=scorecam_max_channels,
                )
                pert_map = pert_expl["heatmap"]

                aligned_base, aligned_pert = _align_shifted_maps(
                    base_map, pert_map, spec.shift_xy
                )
                spearman = compute_spearman_correlation(aligned_base, aligned_pert)
                cosine = compute_cosine_similarity(aligned_base, aligned_pert)
                ssim = compute_ssim(aligned_base, aligned_pert)

                record = {
                    "image": image_path.name,
                    "method": method_key,
                    "perturbation": spec.name,
                    "category": spec.category,
                    "orig_class_idx": orig_class_idx,
                    "perturbed_class_idx": pert_class_idx,
                    "prediction_preserved": pred_preserved,
                    "spearman": round(spearman, 6),
                    "cosine": round(cosine, 6),
                    "ssim": round(ssim, 6),
                }
                records_by_method[method_key].append(record)

                if img_idx < save_sample_grids:
                    sample_entries.append(
                        {
                            "perturbation": spec.name,
                            "image": pert_img,
                            "heatmap": pert_map,
                            "prediction_preserved": pred_preserved,
                            "spearman": spearman,
                            "cosine": cosine,
                            "ssim": ssim,
                        }
                    )

            if img_idx < save_sample_grids and sample_entries:
                _plot_stability_sample_grid(
                    orig_image,
                    base_map,
                    sample_entries,
                    method_key=method_key,
                    image_name=image_path.name,
                    save_path=out_dir / f"stability_sample_{img_idx + 1}_{method_key}.png",
                )

    summary_by_method: dict[str, dict[str, Any]] = {}
    for method_key, recs in records_by_method.items():
        by_pert: dict[str, dict[str, Any]] = {}
        by_cat: dict[str, dict[str, Any]] = {}

        for spec in perturbations:
            p_recs = [r for r in recs if r["perturbation"] == spec.name]
            by_pert[spec.name] = {
                "spearman": _aggregate_stats([r["spearman"] for r in p_recs]),
                "cosine": _aggregate_stats([r["cosine"] for r in p_recs]),
                "ssim": _aggregate_stats([r["ssim"] for r in p_recs]),
                "prediction_consistency_pct": round(
                    100.0 * sum(1 for r in p_recs if r["prediction_preserved"]) / max(1, len(p_recs)),
                    2,
                ),
            }

        for cat in sorted({p.category for p in perturbations}):
            c_recs = [r for r in recs if r["category"] == cat]
            by_cat[cat] = {
                "spearman": _aggregate_stats([r["spearman"] for r in c_recs]),
                "cosine": _aggregate_stats([r["cosine"] for r in c_recs]),
                "ssim": _aggregate_stats([r["ssim"] for r in c_recs]),
                "prediction_consistency_pct": round(
                    100.0 * sum(1 for r in c_recs if r["prediction_preserved"]) / max(1, len(c_recs)),
                    2,
                ),
            }

        summary_by_method[method_key] = {
            "image_count": len(paths),
            "total_evaluations": len(recs),
            "prediction_consistency_pct": round(
                100.0 * sum(1 for r in recs if r["prediction_preserved"]) / max(1, len(recs)),
                2,
            ),
            "overall": {
                "spearman": _aggregate_stats([r["spearman"] for r in recs]),
                "cosine": _aggregate_stats([r["cosine"] for r in recs]),
                "ssim": _aggregate_stats([r["ssim"] for r in recs]),
            },
            "by_category": by_cat,
            "by_perturbation": by_pert,
        }

    (out_dir / "stability_results.json").write_text(
        json.dumps(records_by_method, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "stability_summary.json").write_text(
        json.dumps(summary_by_method, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _plot_stability_summary(summary_by_method, out_dir / "stability_comparison.png")
    _save_stability_markdown(
        summary_by_method,
        perturbations=perturbations,
        image_count=len(paths),
        output_path=out_dir / "RAPORT_STABILNOSC.md",
    )

    return summary_by_method
