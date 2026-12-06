"""Systematic Shortcut Learning & Misclassification Analysis.

Identifies cases where ResNet-50 relies on background context instead of the
foreground object ("Clever Hans" / shortcut learning) by combining multi-method
XAI localization metrics (`energy_in_bbox`, `pointing_game_hit`) with prediction
correctness (`is_correct`), and performs structured error analysis of
misclassifications.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from src.utils import load_and_preprocess_image, load_sample_metadata
from src.xai_methods import METHOD_LABELS, explain_image


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 6)


def _draw_bboxes(ax: plt.Axes, bboxes: list[list[int]] | list[tuple[int, int, int, int]]) -> None:
    for box in bboxes:
        xmin, ymin, xmax, ymax = box
        rect = patches.Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            linewidth=1.8,
            edgecolor="lime",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)


def _plot_case_gallery(
    cases: list[dict[str, Any]],
    image_dir: Path,
    title: str,
    save_path: Path,
    reference_method: str,
    heatmaps_by_image: dict[str, dict[str, np.ndarray]] | None = None,
    model_wrapper: Any | None = None,
    max_cases: int = 12,
) -> bool:
    """Plot a grid of diagnostic images with heatmap overlays and bounding boxes."""
    selected = cases[:max_cases]
    if not selected:
        return False

    cols = min(4, len(selected))
    rows = math.ceil(len(selected) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat[len(selected) :]:
        ax.axis("off")

    for ax, case in zip(axes_flat, selected):
        img_name = case["image"]
        img_path = image_dir / img_name
        if not img_path.exists():
            ax.set_title(f"Missing: {img_name}", fontsize=8)
            ax.axis("off")
            continue

        cropped_img, input_batch = load_and_preprocess_image(img_path)
        heatmap: np.ndarray | None = None
        if heatmaps_by_image and img_name in heatmaps_by_image:
            method_maps = heatmaps_by_image[img_name]
            heatmap = method_maps.get(reference_method) or next(
                iter(method_maps.values()), None
            )
        elif model_wrapper is not None:
            expl = explain_image(
                model_wrapper,
                input_batch.to(model_wrapper.device),
                method=reference_method,
                target_class_idx=case.get("target_class_idx"),
            )
            heatmap = expl["heatmap"]

        ax.imshow(cropped_img)
        if heatmap is not None:
            ax.imshow(heatmap, cmap="jet", alpha=0.5, vmin=0.0, vmax=1.0)
        if case.get("bboxes"):
            _draw_bboxes(ax, case["bboxes"])

        gt_label = case.get("ground_truth_label") or "?"
        pred_label = case.get("target_class_name") or "?"
        energy = case.get("mean_energy_in_bbox")
        pg_rate = case.get("pointing_game_hit_rate")

        line1 = (
            f"{pred_label}"
            if case.get("is_correct") is not False
            else f"GT: {gt_label} → {pred_label}"
        )
        metrics_parts = []
        if energy is not None:
            metrics_parts.append(f"E_bbox={energy:.2f}")
        if pg_rate is not None:
            metrics_parts.append(f"PG={pg_rate * 100:.0f}%")
        line2 = " | ".join(metrics_parts) if metrics_parts else img_name
        ax.set_title(f"{line1}\n{line2}", fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"{title} (mapa: {METHOD_LABELS.get(reference_method, reference_method)})",
        fontsize=12,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    return True


def _save_shortcut_markdown(
    report: dict[str, Any],
    output_path: Path,
) -> None:
    """Write Polish Markdown report for shortcut learning and misclassification analysis."""
    ov = report["overview"]
    lines = [
        "# Raport Wykrywania Zjawiska Shortcut Learning i Analizy Błędów",
        "",
        "## Podsumowanie ogólne",
        "",
        f"- **Liczba przeanalizowanych obrazów:** `{ov['total_images']}`",
        f"- **Obrazy z ramkami obiektów (BBox):** `{ov['images_with_bboxes']}`",
        f"- **Poprawne klasyfikacje:** `{ov['correct_count']}` | **Błędne klasyfikacje:** `{ov['misclassified_count']}`",
        f"- **Próg energii w ramce (shortcut learning):** `energy_in_bbox < {ov['energy_threshold']:.2f}` lub `Pointing Game Hit < 50%`",
        f"- **Wykryci kandydaci *shortcut learning* (poprawna klasa, uwaga na tle):** `{ov['shortcut_candidate_count']}` (`{ov['shortcut_rate_among_correct_with_bbox_pct']:.1f}%` poprawnych obrazów z BBox)",
        f"- **Błędne klasyfikacje z uwagą na tle:** `{ov['background_driven_misclassifications']}`",
        "",
    ]

    # Top shortcut learning candidates
    shortcuts = report["shortcut_candidates"]
    if shortcuts:
        lines.extend(
            [
                "## Najbardziej wyraźne przypadki *Shortcut Learning* (poprawna predykcja oparta na tle)",
                "",
                "| Obraz | Klasa | Śr. Energy in BBox | Pointing Game Hit | Metody wskazujące tło | Źródło BBox |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for item in shortcuts[:20]:
            energy_str = (
                f"{item['mean_energy_in_bbox']:.3f}"
                if item["mean_energy_in_bbox"] is not None
                else "-"
            )
            pg_str = (
                f"{item['pointing_game_hit_rate'] * 100:.0f}%"
                if item["pointing_game_hit_rate"] is not None
                else "-"
            )
            lines.append(
                f"| `{item['image']}` | {item['target_class_name']} | {energy_str} | "
                f"{pg_str} | {item['methods_flagging_shortcut']}/{item['methods_with_bbox']} | "
                f"{item['bbox_source']} |"
            )
        lines.append("")
    elif ov["images_with_bboxes"] == 0:
        lines.extend(
            [
                ("> **Uwaga:** Brak ramek obiektów (BBox) w analizowanych wynikach. "
                "Uruchom pipeline z `--bbox-dir <katalog_xml>` lub `--auto-bbox`, aby włączyć detekcję *shortcut learning* opartą o `Energy in BBox` i `Pointing Game`."),
                "",
            ]
        )

    # Per-class background reliance
    per_class = report["per_class_summary"]
    if per_class:
        lines.extend(
            [
                "## Podsumowanie w podziale na klasy (błędy i zależność od tła)",
                "",
                "| Klasa (Ground Truth) | Liczba obrazów | Accuracy (%) | Śr. Energy in BBox | Przypadki Shortcut Learning |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for cls_name, stats in per_class.items():
            e_str = (
                f"{stats['mean_energy_in_bbox']:.3f}"
                if stats["mean_energy_in_bbox"] is not None
                else "-"
            )
            lines.append(
                f"| **{cls_name}** | {stats['total']} | {stats['accuracy_pct']:.1f}% | "
                f"{e_str} | {stats['shortcut_count']} |"
            )
        lines.append("")

    # Misclassification confusion pairs
    confusions = report["confusion_pairs"]
    if confusions:
        lines.extend(
            [
                "## Najczęstsze pary pomyłek klasyfikatora (`Ground Truth → Predykcja`)",
                "",
                "| Klasa rzeczywista (GT) | Klasa przewidziana | Liczba wystąpień |",
                "| :--- | :--- | :---: |",
            ]
        )
        for pair in confusions[:20]:
            lines.append(
                f"| {pair['ground_truth']} | {pair['predicted']} | {pair['count']} |"
            )
        lines.append("")

    # Correct vs misclassified metrics per method
    split_metrics = report["correct_vs_misclassified_by_method"]
    if split_metrics:
        lines.extend(
            [
                "## Porównanie metryk XAI: klasyfikacje poprawne vs błędne",
                "",
                "| Metoda | Deletion AUC (Popr. / Błęd.) | Insertion AUC (Popr. / Błęd.) | Energy in BBox (Popr. / Błęd.) | Pointing Game (Popr. / Błęd.) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )

        def _fmt_pair(c_val: float | None, m_val: float | None, pct: bool = False) -> str:
            def _f(v: float | None) -> str:
                if v is None:
                    return "-"
                return f"{v * 100:.1f}%" if pct else f"{v:.3f}"

            return f"{_f(c_val)} / {_f(m_val)}"

        for method_key, m_stats in split_metrics.items():
            c = m_stats["correct"]
            m = m_stats["misclassified"]
            lines.append(
                f"| **{method_key}** | "
                f"{_fmt_pair(c['deletion_auc'], m['deletion_auc'])} | "
                f"{_fmt_pair(c['insertion_auc'], m['insertion_auc'])} | "
                f"{_fmt_pair(c['energy_in_bbox'], m['energy_in_bbox'])} | "
                f"{_fmt_pair(c['pointing_game_hit'], m['pointing_game_hit'], pct=True)} |"
            )
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_shortcut_learning(
    results_by_method: dict[str, list[dict[str, Any]]],
    image_dir: str | Path = "data/sample_images",
    output_dir: str | Path = "results/shortcut_analysis",
    energy_threshold: float = 0.5,
    reference_method: str = "gradcam",
    heatmaps_by_image: dict[str, dict[str, np.ndarray]] | None = None,
    model_wrapper: Any | None = None,
    top_k_gallery: int = 12,
) -> dict[str, Any]:
    """Systematically detect shortcut learning cases and analyze misclassifications."""
    img_dir = Path(image_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_sample_metadata(img_dir)

    if reference_method not in results_by_method and results_by_method:
        reference_method = next(iter(results_by_method.keys()))

    # Group records by image across all evaluated methods
    by_image: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for method_key, records in results_by_method.items():
        for rec in records:
            img_name = rec.get("image")
            if img_name:
                by_image[img_name][method_key] = rec

    per_image_cases: list[dict[str, Any]] = []
    shortcut_candidates: list[dict[str, Any]] = []
    misclassifications: list[dict[str, Any]] = []
    confusion_counter: Counter[tuple[str, str]] = Counter()
    class_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for img_name, method_recs in sorted(by_image.items()):
        first_rec = next(iter(method_recs.values()))
        meta_entry = metadata.get(img_name, {})
        gt_label = first_rec.get("ground_truth_label") or meta_entry.get(
            "ground_truth_label"
        )
        gt_idx = first_rec.get("ground_truth_idx", meta_entry.get("ground_truth_idx"))
        pred_label = first_rec.get("target_class_name", "Unknown")
        pred_idx = first_rec.get("target_class_idx")
        is_correct = first_rec.get("is_correct")
        bboxes = first_rec.get("bboxes") or []
        bbox_source = first_rec.get("bbox_source", "none")

        energies: list[float] = []
        pg_hits: list[float] = []
        methods_flagging = 0
        per_method_detail: dict[str, dict[str, Any]] = {}

        for method_key, rec in method_recs.items():
            e_val = rec.get("energy_in_bbox")
            pg_val = rec.get("pointing_game_hit")
            per_method_detail[method_key] = {
                "deletion_auc": rec.get("deletion_auc"),
                "insertion_auc": rec.get("insertion_auc"),
                "energy_in_bbox": e_val,
                "pointing_game_hit": pg_val,
            }
            if e_val is not None:
                energies.append(float(e_val))
            if pg_val is not None:
                pg_hits.append(1.0 if bool(pg_val) else 0.0)
            if (e_val is not None and float(e_val) < energy_threshold) or (
                pg_val is not None and not bool(pg_val)
            ):
                methods_flagging += 1

        mean_energy = _mean_or_none(energies)
        pg_rate = _mean_or_none(pg_hits)
        has_bbox = bool(bboxes) and len(energies) > 0

        is_background_focused = has_bbox and (
            (mean_energy is not None and mean_energy < energy_threshold)
            or (pg_rate is not None and pg_rate < 0.5)
        )

        case = {
            "image": img_name,
            "ground_truth_idx": gt_idx,
            "ground_truth_label": gt_label,
            "target_class_idx": pred_idx,
            "target_class_name": pred_label,
            "is_correct": is_correct,
            "bboxes": bboxes,
            "bbox_source": bbox_source,
            "mean_energy_in_bbox": mean_energy,
            "min_energy_in_bbox": round(min(energies), 6) if energies else None,
            "pointing_game_hit_rate": pg_rate,
            "methods_with_bbox": len(energies),
            "methods_flagging_shortcut": methods_flagging,
            "is_background_focused": is_background_focused,
            "methods": per_method_detail,
        }
        per_image_cases.append(case)

        if gt_label:
            class_buckets[gt_label].append(case)

        if is_correct is True and is_background_focused:
            shortcut_candidates.append(case)
        elif is_correct is False:
            misclassifications.append(case)
            if gt_label:
                confusion_counter[(gt_label, pred_label)] += 1

    # Rank shortcut candidates by lowest mean energy in bbox (strongest background reliance)
    shortcut_candidates.sort(
        key=lambda c: (
            c["mean_energy_in_bbox"] if c["mean_energy_in_bbox"] is not None else 1.0,
            c["pointing_game_hit_rate"]
            if c["pointing_game_hit_rate"] is not None
            else 1.0,
        )
    )
    misclassifications.sort(
        key=lambda c: (
            c["mean_energy_in_bbox"] if c["mean_energy_in_bbox"] is not None else 1.0
        )
    )

    # Per-class summary
    per_class_summary: dict[str, dict[str, Any]] = {}
    for cls_name, cases in sorted(class_buckets.items()):
        total = len(cases)
        correct = sum(1 for c in cases if c["is_correct"] is True)
        cls_energies = [
            float(c["mean_energy_in_bbox"])
            for c in cases
            if c["mean_energy_in_bbox"] is not None
        ]
        cls_shortcuts = sum(
            1 for c in cases if c["is_correct"] is True and c["is_background_focused"]
        )
        per_class_summary[cls_name] = {
            "total": total,
            "correct": correct,
            "misclassified": sum(1 for c in cases if c["is_correct"] is False),
            "accuracy_pct": round(100.0 * correct / max(1, total), 2),
            "mean_energy_in_bbox": _mean_or_none(cls_energies),
            "shortcut_count": cls_shortcuts,
        }

    # Correct vs misclassified metrics per method
    split_by_method: dict[str, dict[str, Any]] = {}
    metric_keys = (
        "deletion_auc",
        "insertion_auc",
        "gini",
        "normalized_entropy",
        "energy_in_bbox",
        "pointing_game_hit",
    )
    for method_key, records in results_by_method.items():
        correct_recs = [r for r in records if r.get("is_correct") is True]
        mis_recs = [r for r in records if r.get("is_correct") is False]

        def _summarize_subset(subset: list[dict[str, Any]]) -> dict[str, float | None]:
            out: dict[str, float | None] = {}
            for mk in metric_keys:
                vals = [
                    float(r[mk])
                    for r in subset
                    if mk in r and r[mk] is not None
                ]
                out[mk] = _mean_or_none(vals)
            return out

        split_by_method[method_key] = {
            "correct_count": len(correct_recs),
            "misclassified_count": len(mis_recs),
            "correct": _summarize_subset(correct_recs),
            "misclassified": _summarize_subset(mis_recs),
        }

    correct_with_bbox = sum(
        1
        for c in per_image_cases
        if c["is_correct"] is True and c["mean_energy_in_bbox"] is not None
    )
    bg_misclassifications = sum(
        1 for c in misclassifications if c["is_background_focused"]
    )

    report = {
        "overview": {
            "total_images": len(per_image_cases),
            "images_with_bboxes": sum(
                1 for c in per_image_cases if c["mean_energy_in_bbox"] is not None
            ),
            "correct_count": sum(1 for c in per_image_cases if c["is_correct"] is True),
            "misclassified_count": len(misclassifications),
            "energy_threshold": energy_threshold,
            "shortcut_candidate_count": len(shortcut_candidates),
            "shortcut_rate_among_correct_with_bbox_pct": round(
                100.0 * len(shortcut_candidates) / max(1, correct_with_bbox), 2
            ),
            "background_driven_misclassifications": bg_misclassifications,
        },
        "shortcut_candidates": shortcut_candidates,
        "misclassifications": misclassifications,
        "confusion_pairs": [
            {"ground_truth": gt, "predicted": pred, "count": cnt}
            for (gt, pred), cnt in confusion_counter.most_common()
        ],
        "per_class_summary": per_class_summary,
        "correct_vs_misclassified_by_method": split_by_method,
    }

    (out_dir / "shortcut_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _save_shortcut_markdown(report, out_dir / "RAPORT_SHORTCUT_LEARNING.md")

    _plot_case_gallery(
        shortcut_candidates,
        image_dir=img_dir,
        title="Kandydaci Shortcut Learning (poprawna klasa, uwaga poza obiektem)",
        save_path=out_dir / "shortcut_candidates_grid.png",
        reference_method=reference_method,
        heatmaps_by_image=heatmaps_by_image,
        model_wrapper=model_wrapper,
        max_cases=top_k_gallery,
    )
    _plot_case_gallery(
        misclassifications,
        image_dir=img_dir,
        title="Analiza błędnych klasyfikacji (GT → Predykcja)",
        save_path=out_dir / "misclassifications_grid.png",
        reference_method=reference_method,
        heatmaps_by_image=heatmaps_by_image,
        model_wrapper=model_wrapper,
        max_cases=top_k_gallery,
    )

    return report
