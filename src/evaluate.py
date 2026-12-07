from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.bboxes import BBoxProvider
from src.metrics import (
    compute_deletion_curve,
    compute_energy_in_bbox,
    compute_insertion_curve,
    compute_normalized_entropy,
    compute_pointing_game_hit,
    compute_sparsity_gini,
    randomize_layers_cascading,
)
from src.shortcut_analysis import analyze_shortcut_learning
from src.utils import (
    get_imagenet_mapping,
    get_sample_images_paths,
    load_and_preprocess_image,
    load_sample_metadata,
    save_comparison_report,
    save_metrics_results,
    save_metrics_summary,
)
from src.xai_methods import (
    AVAILABLE_METHODS,
    METHOD_LABELS,
    explain_image,
    plot_methods_comparison,
    plot_saliency_map,
)


def run_comparative_pipeline(
    model_wrapper,
    methods: Sequence[str] = AVAILABLE_METHODS,
    image_dir: str | Path = "data/sample_images",
    steps: int = 20,
    max_images: int | None = None,
    scorecam_max_channels: int | None = None,
    results_dir: str | Path = "results",
    comparison_dir: str | Path | None = None,
    bbox_provider: BBoxProvider | None = None,
    run_shortcut_analysis: bool = False,
    shortcut_energy_threshold: float = 0.5,
    skip_visualizations: bool = False,
) -> dict[str, dict]:
    """Run unified XAI evaluation across all specified methods and generate comparison reports."""
    paths = sorted(get_sample_images_paths(str(image_dir)))
    if not paths:
        raise FileNotFoundError(
            f"No sample images found in {Path(image_dir).resolve()}"
        )
    if max_images is not None and max_images > 0:
        paths = paths[:max_images]

    model = model_wrapper.model
    device = model_wrapper.device
    class_mapping = get_imagenet_mapping()
    sample_metadata = load_sample_metadata(image_dir)

    results_root = Path(results_dir)
    comparison_path = (
        Path(comparison_dir)
        if comparison_dir is not None
        else results_root / "comparison"
    )
    comparison_path.mkdir(parents=True, exist_ok=True)

    results_by_method: dict[str, list[dict]] = {m: [] for m in methods}
    done_per_method: dict[str, dict[str, int]] = {m: {} for m in methods}
    done_comparison: dict[str, int] = {}

    for image_path in tqdm(paths, desc="Evaluating XAI", unit="img"):
        original_image, input_batch = load_and_preprocess_image(image_path)
        input_batch = input_batch.to(device)

        with np.errstate(all="ignore"):
            logits = model_wrapper.predict(input_batch)
            target_class_idx = int(logits.argmax(dim=1).item())

        class_name = class_mapping.get(target_class_idx, "Unknown")
        meta_entry = sample_metadata.get(image_path.name)
        gt_idx = meta_entry["ground_truth_idx"] if meta_entry else None
        gt_label = meta_entry.get("ground_truth_label") if meta_entry else None
        synset = meta_entry.get("synset") if meta_entry else None
        is_correct = (
            (int(target_class_idx) == int(gt_idx)) if gt_idx is not None else None
        )

        bboxes: list[tuple[int, int, int, int]] = []
        bbox_source = "none"
        if bbox_provider is not None:
            bbox_info = bbox_provider.get_bboxes(
                image_path,
                cropped_image=original_image,
                synset=synset,
            )
            bboxes = bbox_info["bboxes"]
            bbox_source = bbox_info["source"]

        per_image_explanations: dict[str, dict] = {}

        for method_key in methods:
            explanation = explain_image(
                model_wrapper,
                input_batch,
                method=method_key,
                target_class_idx=target_class_idx,
                max_channels=scorecam_max_channels,
            )
            heatmap = explanation["heatmap"]
            compute_time_sec = explanation["compute_time_sec"]

            _, _, deletion_auc = compute_deletion_curve(
                model,
                input_batch,
                heatmap,
                target_class_idx,
                steps=steps,
                device=device,
            )
            _, _, insertion_auc = compute_insertion_curve(
                model,
                input_batch,
                heatmap,
                target_class_idx,
                steps=steps,
                device=device,
            )
            gini = compute_sparsity_gini(heatmap)
            entropy = compute_normalized_entropy(heatmap)

            pointing_hit: bool | None = None
            energy_bbox: float | None = None
            if bboxes:
                pointing_hit = compute_pointing_game_hit(heatmap, bboxes)
                energy_bbox = compute_energy_in_bbox(heatmap, bboxes)

            done_per_method[method_key][class_name] = (
                done_per_method[method_key].get(class_name, 0) + 1
            )
            idx_for_class = done_per_method[method_key][class_name]

            if not skip_visualizations:
                label = METHOD_LABELS.get(method_key, method_key)
                output_image = (
                    results_root
                    / method_key
                    / f"{method_key}_{class_name}_{idx_for_class}.png"
                )
                output_image.parent.mkdir(parents=True, exist_ok=True)
                title_extra = (
                    f" | E_bbox: {energy_bbox:.2f}" if energy_bbox is not None else ""
                )
                plot_saliency_map(
                    original_image,
                    heatmap,
                    title=(
                        f"{label}: {class_name} ({target_class_idx}) | "
                        f"Gini: {gini:.3f} | Entropy: {entropy:.3f}{title_extra}"
                    ),
                    save_path=str(output_image),
                    bboxes=bboxes or None,
                )

            record = {
                "image": image_path.name,
                "method": method_key,
                "target_class_idx": target_class_idx,
                "target_class_name": class_name,
                "ground_truth_idx": gt_idx,
                "ground_truth_label": gt_label,
                "is_correct": is_correct,
                "deletion_auc": deletion_auc,
                "insertion_auc": insertion_auc,
                "pointing_game_hit": pointing_hit,
                "energy_in_bbox": energy_bbox,
                "bboxes": [list(b) for b in bboxes] if bboxes else [],
                "bbox_source": bbox_source,
                "gini": gini,
                "normalized_entropy": entropy,
                "compute_time_sec": compute_time_sec,
            }
            results_by_method[method_key].append(record)
            per_image_explanations[method_key] = {
                "heatmap": heatmap,
                "deletion_auc": deletion_auc,
                "insertion_auc": insertion_auc,
                "pointing_game_hit": pointing_hit,
                "energy_in_bbox": energy_bbox,
                "gini": gini,
                "normalized_entropy": entropy,
                "compute_time_sec": compute_time_sec,
            }

        done_comparison[class_name] = done_comparison.get(class_name, 0) + 1
        if not skip_visualizations:
            comp_path = (
                comparison_path
                / f"comparison_{class_name}_{done_comparison[class_name]}.png"
            )
            plot_methods_comparison(
                original_image,
                per_image_explanations,
                class_name=class_name,
                class_idx=target_class_idx,
                save_path=str(comp_path),
                bboxes=bboxes or None,
            )

    if bbox_provider is not None:
        bbox_provider.save_cache(results_root / "resolved_bboxes.json")

    summaries_by_method: dict[str, dict] = {}
    for method_key, method_results in results_by_method.items():
        save_metrics_results(
            method_results, results_root / method_key / "metrics_results.json"
        )
        summary = save_metrics_summary(
            method_results, results_root / method_key / "metrics_summary.json"
        )
        summaries_by_method[method_key] = summary

    save_comparison_report(
        summaries_by_method,
        output_dir=comparison_path,
        results_by_method=results_by_method,
    )

    if run_shortcut_analysis:
        analyze_shortcut_learning(
            results_by_method=results_by_method,
            image_dir=image_dir,
            output_dir=results_root / "shortcut_analysis",
            energy_threshold=shortcut_energy_threshold,
            reference_method="gradcam" if "gradcam" in methods else methods[0],
            model_wrapper=model_wrapper,
        )

    return summaries_by_method


def run_sanity_check(
    image_path: str | Path,
    output_path: str | Path,
    method: str = "saliency",
    scorecam_max_channels: int | None = None,
) -> None:
    from src.model import XAIResNetModel

    model_wrapper = XAIResNetModel()
    model = model_wrapper.model
    device = model_wrapper.device

    original_image, input_batch = load_and_preprocess_image(image_path)
    input_batch = input_batch.to(device)

    layer_groups = [
        ("Baseline (Original weights)", []),
        ("Randomized classifier", ["fc"]),
        ("Randomized layer4", ["layer4"]),
        ("Randomized layer3", ["layer3"]),
    ]

    base_expl = explain_image(
        model_wrapper,
        input_batch,
        method=method,
        max_channels=scorecam_max_channels,
    )
    class_idx = base_expl["target_class_idx"]
    heatmaps = [base_expl["heatmap"]]

    for _, prefixes in layer_groups[1:]:
        layer_names = [
            name
            for name, _ in model.named_modules()
            if any(name.startswith(prefix) for prefix in prefixes)
        ]

        randomize_layers_cascading(model, layer_names)

        expl = explain_image(
            model_wrapper,
            input_batch,
            method=method,
            target_class_idx=class_idx,
            max_channels=scorecam_max_channels,
        )
        heatmaps.append(expl["heatmap"])

    figure, axes = plt.subplots(1, len(layer_groups) + 1, figsize=(25, 5))

    axes[0].imshow(original_image)
    axes[0].set_title("Original image")
    axes[0].axis("off")

    orig_width, orig_height = original_image.size

    for axis, (title, _), saliency in zip(axes[1:], layer_groups, heatmaps):
        saliency_pil = Image.fromarray((255 * saliency).astype(np.uint8))
        saliency_resized = saliency_pil.resize(
            (orig_width, orig_height), Image.Resampling.BILINEAR
        )
        saliency_resized_np = np.array(saliency_resized) / 255.0

        axis.imshow(saliency_resized_np, cmap="hot", vmin=0.0, vmax=1.0)
        axis.set_title(title)
        axis.axis("off")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(destination, dpi=300)
    plt.close(figure)

    model_wrapper.remove_hooks()
    print(f"Saved Adebayo test results ({method}) in: {destination}")
