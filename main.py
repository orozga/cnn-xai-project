import argparse
from pathlib import Path

from src.bboxes import BBoxProvider
from src.evaluate import run_comparative_pipeline, run_sanity_check
from src.model import XAIResNetModel
from src.stability import run_stability_analysis
from src.utils import (
    get_imagenet_mapping,
    get_sample_images_paths,
    load_and_preprocess_image,
)
from src.xai_methods import AVAILABLE_METHODS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified XAI evaluation pipeline for ResNet-50 (Imagenette / ImageWoof)."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(AVAILABLE_METHODS),
        choices=list(AVAILABLE_METHODS),
        help="XAI methods to evaluate (e.g. --methods gradcam gradcam_pp scorecam).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Root directory for outputs (e.g. results or results/imagewoof).",
    )
    parser.add_argument(
        "--comparison-dir",
        type=str,
        default=None,
        help="Optional directory for comparison plots/reports (defaults to <results-dir>/comparison).",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="data/sample_images",
        help="Directory containing evaluation images (e.g. data/sample_images or data/imagewoof_images).",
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
        help="Optional limit on the number of images to process.",
    )
    parser.add_argument(
        "--scorecam-max-channels",
        type=int,
        default=None,
        help="Optional cap on top activated channels for Score-CAM.",
    )
    parser.add_argument(
        "--bbox-dir",
        type=str,
        default=None,
        help="Directory containing Pascal VOC / ImageNet XML bounding box annotations.",
    )
    parser.add_argument(
        "--bbox-json",
        type=str,
        default=None,
        help="Optional JSON file with precomputed or cached bounding boxes.",
    )
    parser.add_argument(
        "--auto-bbox",
        action="store_true",
        help="Enable torchvision Faster R-CNN fallback when an image lacks an XML annotation.",
    )
    parser.add_argument(
        "--bbox-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for automatic Faster R-CNN bounding box detection.",
    )
    parser.add_argument(
        "--run-stability",
        action="store_true",
        help="Run perturbation & noise stability analysis (Spearman, Cosine, SSIM).",
    )
    parser.add_argument(
        "--stability-max-images",
        type=int,
        default=30,
        help="Number of images to evaluate in the perturbation stability analysis.",
    )
    parser.add_argument(
        "--run-shortcut-analysis",
        action="store_true",
        help="Run systematic shortcut learning (background reliance) & misclassification analysis.",
    )
    parser.add_argument(
        "--shortcut-energy-threshold",
        type=float,
        default=0.5,
        help="Energy-in-BBox threshold below which a prediction is flagged as background-reliant.",
    )
    parser.add_argument(
        "--skip-visualizations",
        action="store_true",
        help="Skip saving per-image PNG heatmaps/comparisons for faster large-scale runs.",
    )
    parser.add_argument(
        "--skip-sanity-check",
        action="store_true",
        help="Skip cascading parameter randomization sanity checks.",
    )
    parser.add_argument(
        "--sanity-check-limit",
        type=int,
        default=5,
        help="Number of sample images per method to run sanity checks on (0 = all).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = get_sample_images_paths(args.image_dir)
    if not image_paths:
        raise FileNotFoundError(
            f"No images found in {args.image_dir}. "
            "Run `python -m src.download_data --dataset imagenette` or `--dataset imagewoof` first."
        )

    if args.max_images is not None and args.max_images > 0:
        image_paths = image_paths[: args.max_images]

    results_root = Path(args.results_dir)
    comparison_dir = (
        Path(args.comparison_dir)
        if args.comparison_dir is not None
        else results_root / "comparison"
    )

    print(
        f"Found {len(image_paths)} images in {args.image_dir}. "
        f"Running unified XAI pipeline for methods: {', '.join(args.methods)}"
    )
    model_wrapper = XAIResNetModel()

    bbox_dir = args.bbox_dir
    if bbox_dir is None:
        default_bbox_dir = Path(args.image_dir) / "bboxes"
        if default_bbox_dir.exists() and any(default_bbox_dir.glob("*.xml")):
            bbox_dir = str(default_bbox_dir)
            print(f"Auto-detected XML bounding boxes in {bbox_dir}.")

    bbox_provider: BBoxProvider | None = None
    if bbox_dir or args.bbox_json or args.auto_bbox:
        bbox_provider = BBoxProvider(
            bbox_dir=bbox_dir,
            bbox_json=args.bbox_json,
            use_detector_fallback=args.auto_bbox,
            detector_threshold=args.bbox_threshold,
            device=model_wrapper.device,
            cache_path=results_root / "resolved_bboxes.json",
        )

    summaries = run_comparative_pipeline(
        model_wrapper,
        methods=args.methods,
        image_dir=args.image_dir,
        steps=args.steps,
        max_images=args.max_images,
        scorecam_max_channels=args.scorecam_max_channels,
        results_dir=results_root,
        comparison_dir=comparison_dir,
        bbox_provider=bbox_provider,
        run_shortcut_analysis=args.run_shortcut_analysis,
        shortcut_energy_threshold=args.shortcut_energy_threshold,
        skip_visualizations=args.skip_visualizations,
    )

    for method_key, summary in summaries.items():
        print(
            f"[{method_key}] Completed analysis for {summary['image_count']} images -> "
            f"{results_root / method_key / 'metrics_summary.json'}"
        )
    print(
        f"Comparative report saved to {comparison_dir / 'RAPORT_FAZA_2.md'} "
        f"and {comparison_dir / 'comparison_summary.json'}."
    )

    if args.run_shortcut_analysis:
        print(
            f"Shortcut learning & error analysis saved to "
            f"{results_root / 'shortcut_analysis' / 'RAPORT_SHORTCUT_LEARNING.md'}."
        )

    if args.run_stability:
        stability_dir = results_root / "stability"
        print(
            f"Running perturbation & noise stability analysis on up to "
            f"{args.stability_max_images} images..."
        )
        run_stability_analysis(
            model_wrapper,
            methods=args.methods,
            image_dir=args.image_dir,
            output_dir=stability_dir,
            max_images=args.stability_max_images,
            scorecam_max_channels=args.scorecam_max_channels,
        )
        print(
            f"Stability analysis report saved to {stability_dir / 'RAPORT_STABILNOSC.md'}."
        )

    if not args.skip_sanity_check:
        sanity_paths = (
            image_paths[: args.sanity_check_limit]
            if args.sanity_check_limit > 0
            else image_paths
        )
        class_mapping = get_imagenet_mapping()
        print(
            f"Running Adebayo cascading randomization sanity checks on {len(sanity_paths)} images..."
        )
        for method_key in args.methods:
            sanity_counts: dict[str, int] = {}
            for image_path in sanity_paths:
                logits = model_wrapper.predict(
                    load_and_preprocess_image(image_path)[1].to(model_wrapper.device)
                )
                class_idx = int(logits.argmax(dim=1).item())
                class_name = class_mapping.get(class_idx, "Unknown")
                sanity_counts[class_name] = sanity_counts.get(class_name, 0) + 1
                sanity_output = (
                    results_root
                    / method_key
                    / f"sanity_check_{class_name}_{sanity_counts[class_name]}.png"
                )
                run_sanity_check(
                    image_path,
                    sanity_output,
                    method=method_key,
                    scorecam_max_channels=args.scorecam_max_channels or 128,
                )

    model_wrapper.remove_hooks()
    print("Pipeline execution finished successfully.")


if __name__ == "__main__":
    main()
