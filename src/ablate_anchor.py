"""Ablation runner for Anchor Grad-CAM across (mad_k, sim_power) parameter grids.

Shares a single ResNet-50 forward+backward pass per image across baseline Grad-CAM
and all Anchor Grad-CAM hyperparameter combinations, evaluates faithfulness,
sparsity, optional BBox localization (Pointing Game & Energy in BBox), and
quantitative Adebayo cascading randomization sensitivity.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.bboxes import BBoxProvider
from src.metrics import (
    compute_deletion_curve,
    compute_energy_in_bbox,
    compute_insertion_curve,
    compute_normalized_entropy,
    compute_pointing_game_hit,
    compute_sparsity_gini,
    compute_spearman_correlation,
    compute_ssim,
    randomize_layers_cascading,
)
from src.model import XAIResNetModel
from src.utils import (
    get_sample_images_paths,
    load_and_preprocess_image,
    load_sample_metadata,
)
from src.xai_methods import _anchor_gradcam_from_tensors, _normalize_heatmap

DEFAULT_MAD_K: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)
DEFAULT_SIM_POWER: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)


def _gradcam_from_tensors(
    activations: torch.Tensor,
    gradients: torch.Tensor,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
    cam = F.relu(torch.sum(weights * activations, dim=1, keepdim=True))
    cam_upsampled = F.interpolate(
        cam, size=(target_h, target_w), mode="bilinear", align_corners=False
    )
    return _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy())


def _summarize(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {
        "mean": round(mean, 6),
        "std": round(math.sqrt(var), 6),
        "count": len(values),
    }


def _run_adebayo_grid(
    image_paths: Sequence[Path],
    mad_k_values: Sequence[float],
    sim_power_values: Sequence[float],
    limit: int = 5,
) -> dict[str, dict[str, float]]:
    """Compute mean Spearman & SSIM after randomizing fc and layer4 for each variant."""
    sample_paths = list(image_paths[:limit])
    if not sample_paths:
        return {}

    variant_keys = ["gradcam"] + [
        f"anchor_k{mk:g}_p{sp:g}" for mk in mad_k_values for sp in sim_power_values
    ]
    fc_spearman: dict[str, list[float]] = {k: [] for k in variant_keys}
    fc_ssim: dict[str, list[float]] = {k: [] for k in variant_keys}
    l4_spearman: dict[str, list[float]] = {k: [] for k in variant_keys}
    l4_ssim: dict[str, list[float]] = {k: [] for k in variant_keys}

    for img_path in tqdm(sample_paths, desc="Adebayo check", unit="img"):
        _, batch = load_and_preprocess_image(img_path)
        mw = XAIResNetModel()
        batch = batch.to(mw.device)
        _, _, h, w = batch.shape

        _, cidx, act0, grad0 = mw.forward_and_backward(batch)
        base_maps: dict[str, np.ndarray] = {
            "gradcam": _gradcam_from_tensors(act0, grad0, h, w)
        }
        for mk in mad_k_values:
            for sp in sim_power_values:
                key = f"anchor_k{mk:g}_p{sp:g}"
                base_maps[key], _ = _anchor_gradcam_from_tensors(
                    act0, grad0, h, w, mad_k=mk, sim_power=sp
                )

        # Randomize fc
        fc_names = [n for n, _ in mw.model.named_modules() if n.startswith("fc")]
        randomize_layers_cascading(mw.model, fc_names)
        _, _, act_fc, grad_fc = mw.forward_and_backward(batch, target_class_idx=cidx)

        fc_maps = {"gradcam": _gradcam_from_tensors(act_fc, grad_fc, h, w)}
        for mk in mad_k_values:
            for sp in sim_power_values:
                key = f"anchor_k{mk:g}_p{sp:g}"
                fc_maps[key], _ = _anchor_gradcam_from_tensors(
                    act_fc, grad_fc, h, w, mad_k=mk, sim_power=sp
                )

        for key in variant_keys:
            fc_spearman[key].append(compute_spearman_correlation(base_maps[key], fc_maps[key]))
            fc_ssim[key].append(compute_ssim(base_maps[key], fc_maps[key]))

        # Randomize layer4
        l4_names = [n for n, _ in mw.model.named_modules() if n.startswith("layer4")]
        randomize_layers_cascading(mw.model, l4_names)
        _, _, act_l4, grad_l4 = mw.forward_and_backward(batch, target_class_idx=cidx)

        l4_maps = {"gradcam": _gradcam_from_tensors(act_l4, grad_l4, h, w)}
        for mk in mad_k_values:
            for sp in sim_power_values:
                key = f"anchor_k{mk:g}_p{sp:g}"
                l4_maps[key], _ = _anchor_gradcam_from_tensors(
                    act_l4, grad_l4, h, w, mad_k=mk, sim_power=sp
                )

        for key in variant_keys:
            l4_spearman[key].append(compute_spearman_correlation(base_maps[key], l4_maps[key]))
            l4_ssim[key].append(compute_ssim(base_maps[key], l4_maps[key]))

        mw.remove_hooks()

    return {
        key: {
            "rand_fc_spearman": round(sum(fc_spearman[key]) / len(fc_spearman[key]), 4),
            "rand_fc_ssim": round(sum(fc_ssim[key]) / len(fc_ssim[key]), 4),
            "rand_l4_spearman": round(sum(l4_spearman[key]) / len(l4_spearman[key]), 4),
            "rand_l4_ssim": round(sum(l4_ssim[key]) / len(l4_ssim[key]), 4),
        }
        for key in variant_keys
    }


def _plot_ablation_grids(
    summary: dict[str, dict[str, Any]],
    mad_k_values: Sequence[float],
    sim_power_values: Sequence[float],
    save_path: Path,
) -> None:
    """Plot 2x2 heatmap grids of mad_k x sim_power for key metrics vs Grad-CAM baseline."""
    has_bbox = "energy_in_bbox" in summary["gradcam"]["metrics"]
    panels = [
        ("insertion_auc", "Insertion AUC (↑)", "YlGn"),
        ("deletion_auc", "Deletion AUC (↓)", "YlOrRd_r"),
        ("gini", "Gini Index (↑)", "YlGn"),
        (
            "energy_in_bbox" if has_bbox else "normalized_entropy",
            "Energy in BBox (↑)" if has_bbox else "Znorm. Entropia (↓)",
            "YlGn" if has_bbox else "YlOrRd_r",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (metric_key, title, cmap) in zip(axes.ravel(), panels):
        grid = np.zeros((len(mad_k_values), len(sim_power_values)), dtype=np.float32)
        for i, mk in enumerate(mad_k_values):
            for j, sp in enumerate(sim_power_values):
                key = f"anchor_k{mk:g}_p{sp:g}"
                grid[i, j] = summary[key]["metrics"][metric_key]["mean"]

        base_val = summary["gradcam"]["metrics"][metric_key]["mean"]
        im = ax.imshow(grid, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(sim_power_values)))
        ax.set_xticklabels([f"{sp:g}" for sp in sim_power_values])
        ax.set_yticks(range(len(mad_k_values)))
        ax.set_yticklabels([f"{mk:g}" for mk in mad_k_values])
        ax.set_xlabel("sim_power")
        ax.set_ylabel("mad_k")
        ax.set_title(f"{title}\n(Grad-CAM baseline: {base_val:.4f})", fontsize=10)

        for i in range(len(mad_k_values)):
            for j in range(len(sim_power_values)):
                val = grid[i, j]
                delta = val - base_val
                ax.text(
                    j,
                    i,
                    f"{val:.4f}\n({delta:+.4f})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Ablacja Anchor Grad-CAM: mad_k × sim_power", fontsize=13)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_ablation_markdown(
    summary: dict[str, dict[str, Any]],
    adebayo: dict[str, dict[str, float]],
    mad_k_values: Sequence[float],
    sim_power_values: Sequence[float],
    image_count: int,
    output_path: Path,
) -> None:
    has_bbox = "energy_in_bbox" in summary["gradcam"]["metrics"]
    has_adebayo = bool(adebayo)

    lines = [
        "# Raport Ablacji Anchor Grad-CAM (`mad_k` × `sim_power`)",
        "",
        f"- **Liczba obrazów:** `{image_count}`",
        f"- **Testowane `mad_k`:** `{list(mad_k_values)}`",
        f"- **Testowane `sim_power`:** `{list(sim_power_values)}`",
        "",
    ]

    cols = [
        "Wariant",
        "Deletion (↓)",
        "Insertion (↑)",
        "Gini (↑)",
        "Entropia (↓)",
    ]
    if has_bbox:
        cols.extend(["Pointing (↑)", "Energy BBox (↑)"])
    cols.extend(["Kanały Dom. / Wsp. / Odrz."])
    if has_adebayo:
        cols.append("Adebayo fc / l4 (ρ)")

    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in cols[1:]) + " |")

    def _row(key: str, label: str) -> str:
        m = summary[key]["metrics"]
        cells = [
            f"**{label}**",
            f"{m['deletion_auc']['mean']:.4f}",
            f"{m['insertion_auc']['mean']:.4f}",
            f"{m['gini']['mean']:.4f}",
            f"{m['normalized_entropy']['mean']:.4f}",
        ]
        if has_bbox:
            pg = m["pointing_game_hit"]["mean"] * 100.0
            eb = m["energy_in_bbox"]["mean"]
            cells.extend([f"{pg:.1f}%", f"{eb:.4f}"])
        ch = summary[key].get("channels")
        if ch:
            cells.append(
                f"{ch['dominant']:.0f} / {ch['support']:.0f} / {ch['rejected']:.0f}"
            )
        else:
            cells.append("2048 (wszystkie)")
        if has_adebayo and key in adebayo:
            a = adebayo[key]
            cells.append(f"{a['rand_fc_spearman']:.3f} / {a['rand_l4_spearman']:.3f}")
        elif has_adebayo:
            cells.append("-")
        return "| " + " | ".join(cells) + " |"

    lines.append(_row("gradcam", "gradcam (baseline)"))
    for mk in mad_k_values:
        for sp in sim_power_values:
            key = f"anchor_k{mk:g}_p{sp:g}"
            lines.append(_row(key, f"mad_k={mk:g}, sim_power={sp:g}"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_anchor_ablation(
    image_dir: str | Path = "data/sample_images",
    output_dir: str | Path = "results/anchor_ablation",
    mad_k_values: Sequence[float] = DEFAULT_MAD_K,
    sim_power_values: Sequence[float] = DEFAULT_SIM_POWER,
    steps: int = 100,
    max_images: int | None = None,
    bbox_dir: str | Path | None = None,
    adebayo_limit: int = 5,
) -> dict[str, Any]:
    paths = sorted(get_sample_images_paths(str(image_dir)))
    if not paths:
        raise FileNotFoundError(f"No images found in {Path(image_dir).resolve()}")
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_bbox_dir = bbox_dir
    if resolved_bbox_dir is None:
        default_bbox = Path(image_dir) / "bboxes"
        if default_bbox.exists() and any(default_bbox.glob("*.xml")):
            resolved_bbox_dir = default_bbox
            print(f"Auto-detected XML bounding boxes in {resolved_bbox_dir}.")

    bbox_provider = (
        BBoxProvider(bbox_dir=resolved_bbox_dir)
        if resolved_bbox_dir is not None
        else None
    )
    metadata = load_sample_metadata(image_dir)
    mw = XAIResNetModel()
    device = mw.device

    variant_keys = ["gradcam"] + [
        f"anchor_k{mk:g}_p{sp:g}" for mk in mad_k_values for sp in sim_power_values
    ]
    records: dict[str, list[dict[str, Any]]] = {k: [] for k in variant_keys}
    channel_stats: dict[str, dict[str, list[int]]] = {
        k: {"dominant": [], "support": [], "rejected": []}
        for k in variant_keys
        if k != "gradcam"
    }

    for img_path in tqdm(paths, desc="Anchor Grad-CAM ablation", unit="img"):
        orig_img, batch = load_and_preprocess_image(img_path)
        batch = batch.to(device)
        _, _, h, w = batch.shape

        _, target_class_idx, activations, gradients = mw.forward_and_backward(batch)
        meta_entry = metadata.get(img_path.name, {})
        synset = meta_entry.get("synset")

        bboxes: list[tuple[int, int, int, int]] = []
        if bbox_provider is not None:
            bboxes = bbox_provider.get_bboxes(
                img_path, cropped_image=orig_img, synset=synset
            )["bboxes"]

        heatmaps: dict[str, np.ndarray] = {
            "gradcam": _gradcam_from_tensors(activations, gradients, h, w)
        }
        for mk in mad_k_values:
            for sp in sim_power_values:
                key = f"anchor_k{mk:g}_p{sp:g}"
                hm, st = _anchor_gradcam_from_tensors(
                    activations, gradients, h, w, mad_k=mk, sim_power=sp
                )
                heatmaps[key] = hm
                channel_stats[key]["dominant"].append(st["dominant_channels"])
                channel_stats[key]["support"].append(st["support_channels"])
                channel_stats[key]["rejected"].append(st["rejected_outliers"])

        for key in variant_keys:
            hm = heatmaps[key]
            _, _, del_auc = compute_deletion_curve(
                mw.model, batch, hm, target_class_idx, steps=steps, device=device
            )
            _, _, ins_auc = compute_insertion_curve(
                mw.model, batch, hm, target_class_idx, steps=steps, device=device
            )
            rec: dict[str, Any] = {
                "image": img_path.name,
                "deletion_auc": del_auc,
                "insertion_auc": ins_auc,
                "gini": compute_sparsity_gini(hm),
                "normalized_entropy": compute_normalized_entropy(hm),
            }
            if bboxes:
                rec["pointing_game_hit"] = compute_pointing_game_hit(hm, bboxes)
                rec["energy_in_bbox"] = compute_energy_in_bbox(hm, bboxes)
            records[key].append(rec)

    mw.remove_hooks()

    summary: dict[str, dict[str, Any]] = {}
    metric_keys = (
        "deletion_auc",
        "insertion_auc",
        "gini",
        "normalized_entropy",
        "pointing_game_hit",
        "energy_in_bbox",
    )
    for key in variant_keys:
        recs = records[key]
        metrics_dict: dict[str, Any] = {}
        for mk_name in metric_keys:
            vals = [float(r[mk_name]) for r in recs if mk_name in r]
            agg = _summarize(vals)
            if agg is not None:
                metrics_dict[mk_name] = agg

        entry: dict[str, Any] = {
            "image_count": len(recs),
            "metrics": metrics_dict,
        }
        if key in channel_stats:
            cs = channel_stats[key]
            entry["channels"] = {
                "dominant": round(sum(cs["dominant"]) / len(cs["dominant"]), 1),
                "support": round(sum(cs["support"]) / len(cs["support"]), 1),
                "rejected": round(sum(cs["rejected"]) / len(cs["rejected"]), 1),
            }
        summary[key] = entry

    adebayo = (
        _run_adebayo_grid(paths, mad_k_values, sim_power_values, limit=adebayo_limit)
        if adebayo_limit > 0
        else {}
    )

    payload = {
        "mad_k_values": list(mad_k_values),
        "sim_power_values": list(sim_power_values),
        "summary": summary,
        "adebayo": adebayo,
    }
    (out_dir / "ablation_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _save_ablation_markdown(
        summary,
        adebayo,
        mad_k_values=mad_k_values,
        sim_power_values=sim_power_values,
        image_count=len(paths),
        output_path=out_dir / "RAPORT_ABLACJA_ANCHOR.md",
    )
    _plot_ablation_grids(
        summary,
        mad_k_values=mad_k_values,
        sim_power_values=sim_power_values,
        save_path=out_dir / "ablation_heatmaps.png",
    )
    print(f"Ablation report saved to {out_dir / 'RAPORT_ABLACJA_ANCHOR.md'}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Anchor Grad-CAM hyperparameter ablation across mad_k x sim_power."
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="data/sample_images",
        help="Directory with evaluation images.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/anchor_ablation",
        help="Directory for ablation report, JSON summary, and heatmap grids.",
    )
    parser.add_argument(
        "--mad-k",
        type=float,
        nargs="+",
        default=list(DEFAULT_MAD_K),
        help="4 values of mad_k for dominant channel selection (default: 2.0 3.0 4.0 5.0).",
    )
    parser.add_argument(
        "--sim-power",
        type=float,
        nargs="+",
        default=list(DEFAULT_SIM_POWER),
        help="4 values of sim_power for supporting channel weighting (default: 1.0 2.0 3.0 4.0).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=100,
        help="Number of Deletion/Insertion curve steps.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on the number of images.",
    )
    parser.add_argument(
        "--bbox-dir",
        type=str,
        default=None,
        help="Optional directory with XML bounding boxes (auto-detects <image-dir>/bboxes).",
    )
    parser.add_argument(
        "--adebayo-limit",
        type=int,
        default=5,
        help="Number of images for quantitative Adebayo check (0 = skip).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_anchor_ablation(
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        mad_k_values=args.mad_k,
        sim_power_values=args.sim_power,
        steps=args.steps,
        max_images=args.max_images,
        bbox_dir=args.bbox_dir,
        adebayo_limit=args.adebayo_limit,
    )
