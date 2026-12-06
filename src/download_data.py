import argparse
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGEWOOF_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"

IMAGENETTE_SYNSET_TO_IMAGENET: dict[str, tuple[int, str]] = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English_springer"),
    "n02979186": (482, "cassette_player"),
    "n03000684": (491, "chain_saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French_horn"),
    "n03417042": (569, "garbage_truck"),
    "n03425413": (571, "gas_pump"),
    "n03445777": (574, "golf_ball"),
    "n03888257": (701, "parachute"),
}

IMAGEWOOF_SYNSET_TO_IMAGENET: dict[str, tuple[int, str]] = {
    "n02086240": (155, "Shih-Tzu"),
    "n02087394": (159, "Rhodesian_ridgeback"),
    "n02088364": (162, "beagle"),
    "n02089973": (167, "English_foxhound"),
    "n02093754": (182, "Border_terrier"),
    "n02096294": (193, "Australian_terrier"),
    "n02099601": (207, "golden_retriever"),
    "n02105641": (229, "Old_English_sheepdog"),
    "n02111889": (258, "Samoyed"),
    "n02115641": (273, "dingo"),
}

DATASET_CONFIGS: dict[str, dict] = {
    "imagenette": {
        "url": IMAGENETTE_URL,
        "archive_name": "imagenette2-320.tgz",
        "default_output_dir": "data/sample_images",
        "synset_map": IMAGENETTE_SYNSET_TO_IMAGENET,
    },
    "imagewoof": {
        "url": IMAGEWOOF_URL,
        "archive_name": "imagewoof2-320.tgz",
        "default_output_dir": "data/imagewoof_images",
        "synset_map": IMAGEWOOF_SYNSET_TO_IMAGENET,
    },
}


def download_and_extract_dataset(
    dataset: str = "imagenette",
    output_dir: str | None = None,
    num_samples: int = 500,
    split: str = "val",
    keep_archive: bool = False,
) -> dict[str, dict]:
    """Download and extract a stratified sample from Imagenette or ImageWoof."""
    dataset_key = dataset.lower().strip()
    if dataset_key not in DATASET_CONFIGS:
        raise ValueError(
            f"Unsupported dataset '{dataset}'. Choose from: {tuple(DATASET_CONFIGS)}"
        )

    config = DATASET_CONFIGS[dataset_key]
    synset_map: dict[str, tuple[int, str]] = config["synset_map"]
    target_dir = output_dir or config["default_output_dir"]

    destination = Path(target_dir)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)

    archive_path = Path(config["archive_name"])

    if not archive_path.exists():
        print(f"Downloading {dataset_key} (Fast.ai)...")
        urllib.request.urlretrieve(config["url"], archive_path)
        print("Download complete!")

    print(f"Extracting stratified sample across {dataset_key} classes ({split})...")
    synsets = list(synset_map.keys())
    num_classes = len(synsets)
    base_per_class = num_samples // num_classes
    remainder = num_samples % num_classes
    quotas = {
        synset: base_per_class + (1 if idx < remainder else 0)
        for idx, synset in enumerate(synsets)
    }
    counts_per_class: dict[str, int] = {synset: 0 for synset in synsets}
    metadata: dict[str, dict] = {}
    extracted_count = 0
    split_token = f"/{split}/"

    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            if (
                not member.isfile()
                or split_token not in member.name
                or not member.name.lower().endswith(".jpeg")
            ):
                continue

            parts = member.name.split("/")
            synset = parts[-2] if len(parts) >= 2 else ""
            if synset not in quotas:
                continue
            if counts_per_class[synset] >= quotas[synset]:
                continue

            file_name = parts[-1]
            target_filename = destination / file_name

            f_in = tar.extractfile(member)
            if f_in:
                with open(target_filename, "wb") as f_out:
                    f_out.write(f_in.read())
                counts_per_class[synset] += 1
                extracted_count += 1
                gt_idx, gt_label = synset_map[synset]
                metadata[file_name] = {
                    "dataset": dataset_key,
                    "synset": synset,
                    "ground_truth_idx": gt_idx,
                    "ground_truth_label": gt_label,
                }
                print(f"Done: {extracted_count}/{num_samples} ({gt_label})")

            if extracted_count >= num_samples:
                break

    metadata_path = destination / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"Done! Prepared {extracted_count} {dataset_key} images in {target_dir}."
    )

    if not keep_archive and archive_path.exists():
        archive_path.unlink()

    return metadata


def download_and_extract_imagenette(
    output_dir: str = "data/sample_images",
    num_samples: int = 500,
    split: str = "val",
) -> dict[str, dict]:
    return download_and_extract_dataset(
        dataset="imagenette",
        output_dir=output_dir,
        num_samples=num_samples,
        split=split,
    )


def download_and_extract_imagewoof(
    output_dir: str = "data/imagewoof_images",
    num_samples: int = 500,
    split: str = "val",
) -> dict[str, dict]:
    return download_and_extract_dataset(
        dataset="imagewoof",
        output_dir=output_dir,
        num_samples=num_samples,
        split=split,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and extract a stratified Imagenette or ImageWoof sample."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="imagenette",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset to download (imagenette or imagewoof).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Target directory for extracted images (defaults to dataset-specific path).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=500,
        help="Total number of stratified images to extract.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("val", "train"),
        help="Dataset split to sample from.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep the downloaded .tgz archive after extraction.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_and_extract_dataset(
        dataset=args.dataset,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        split=args.split,
        keep_archive=args.keep_archive,
    )
