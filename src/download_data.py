import argparse
import io
import json
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGEWOOF_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"

IMAGENET_VAL_BBOX_URL = (
    "https://huggingface.co/datasets/satabios/imagenet_val/resolve/main/ILSVRC2012_bbox_val_v3.tgz"
)
IMAGENET_SYNSET_BBOX_URL = (
    "https://image-net.org/data/bboxes_annotations.tar.gz"
)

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


def _extract_matching_xmls_from_tar(
    tar: tarfile.TarFile,
    target_stems: set[str],
    target_synsets: set[str],
    bbox_dir: Path,
) -> int:
    """Extract XML annotations matching target_stems from flat or nested ImageNet tar archives."""
    extracted = 0
    for member in tar:
        if not member.isfile():
            continue
        name = member.name
        lower_name = name.lower()

        # Direct XML file (e.g. val/ILSVRC2012_val_00010770.xml or n03028079/n03028079_25612.xml)
        if lower_name.endswith(".xml"):
            stem = Path(name).stem
            if target_stems and stem not in target_stems:
                continue
            f_in = tar.extractfile(member)
            if f_in is not None:
                (bbox_dir / f"{stem}.xml").write_bytes(f_in.read())
                extracted += 1
            continue

        # Nested per-synset archive inside bboxes_annotations.tar.gz (e.g. n03028079.tar.gz)
        if lower_name.endswith((".tar.gz", ".tgz", ".tar")):
            synset_stem = Path(name).name.split(".")[0]
            if target_synsets and synset_stem not in target_synsets:
                continue
            f_in = tar.extractfile(member)
            if f_in is None:
                continue
            raw_bytes = f_in.read()
            try:
                with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as nested:
                    for sub_member in nested:
                        if not sub_member.isfile() or not sub_member.name.lower().endswith(".xml"):
                            continue
                        sub_stem = Path(sub_member.name).stem
                        if target_stems and sub_stem not in target_stems:
                            continue
                        sub_in = nested.extractfile(sub_member)
                        if sub_in is not None:
                            (bbox_dir / f"{sub_stem}.xml").write_bytes(sub_in.read())
                            extracted += 1
            except tarfile.TarError:
                continue

    return extracted


def _fetch_archive(url: str, local_path: Path) -> Path | None:
    """Download an archive if not already present locally; return None on HTTP/network error."""
    if local_path.exists():
        return local_path
    try:
        print(f"Downloading {url} -> {local_path}...")
        urllib.request.urlretrieve(url, local_path)
        print("Download complete!")
        return local_path
    except (urllib.error.URLError, OSError) as exc:
        print(
            f"[WARN] Could not download {url}: {exc}\n"
            f"       You can download the archive manually (e.g. from image-net.org or Kaggle) "
            f"and pass its local path via --val-bbox-archive / --train-bbox-archive."
        )
        return None


def download_and_extract_bboxes(
    image_dir: str | Path,
    bbox_output_dir: str | Path | None = None,
    val_bbox_archive: str | Path | None = None,
    train_bbox_archive: str | Path | None = None,
    keep_archive: bool = False,
) -> dict[str, int]:
    """Download and extract official ImageNet Pascal VOC XML bounding boxes for images in image_dir.

    Handles both `ILSVRC2012_val_*.JPEG` (from `ILSVRC2012_bbox_val_v3.tgz`) and
    `nXXXXXXXX_*.JPEG` (from `bboxes_annotations.tar.gz`), extracting only XML files
    that match the images present in `image_dir`.
    """
    img_root = Path(image_dir)
    if not img_root.exists():
        raise FileNotFoundError(f"Image directory not found: {img_root.resolve()}")

    valid_exts = {".jpg", ".jpeg", ".png", ".webp"}
    image_files = sorted(
        [p for p in img_root.iterdir() if p.is_file() and p.suffix.lower() in valid_exts]
    )
    if not image_files:
        raise FileNotFoundError(f"No images found in {img_root.resolve()}")

    val_stems = {p.stem for p in image_files if p.stem.startswith("ILSVRC2012_val_")}
    synset_stems = {p.stem for p in image_files if p.stem.startswith("n") and "_" in p.stem}
    target_synsets = {stem.split("_")[0] for stem in synset_stems}

    bbox_dir = Path(bbox_output_dir) if bbox_output_dir is not None else img_root / "bboxes"
    bbox_dir.mkdir(parents=True, exist_ok=True)

    extracted_val = 0
    extracted_train = 0

    if val_stems:
        val_archive_path = (
            Path(val_bbox_archive)
            if val_bbox_archive is not None
            else Path("ILSVRC2012_bbox_val_v3.tgz")
        )
        fetched_val = (
            val_archive_path
            if val_bbox_archive is not None and val_archive_path.exists()
            else _fetch_archive(IMAGENET_VAL_BBOX_URL, val_archive_path)
        )
        if fetched_val is not None and fetched_val.exists():
            print(f"Extracting validation XMLs for {len(val_stems)} ILSVRC2012_val images...")
            with tarfile.open(fetched_val, "r:*") as tar:
                extracted_val = _extract_matching_xmls_from_tar(
                    tar, val_stems, set(), bbox_dir
                )
            if not keep_archive and val_bbox_archive is None and fetched_val.exists():
                fetched_val.unlink()

    if synset_stems:
        train_archive_path = (
            Path(train_bbox_archive)
            if train_bbox_archive is not None
            else Path("bboxes_annotations.tar.gz")
        )
        fetched_train = (
            train_archive_path
            if train_bbox_archive is not None and train_archive_path.exists()
            else _fetch_archive(IMAGENET_SYNSET_BBOX_URL, train_archive_path)
        )
        if fetched_train is not None and fetched_train.exists():
            print(
                f"Extracting synset XMLs for {len(synset_stems)} images "
                f"across {len(target_synsets)} synsets..."
            )
            with tarfile.open(fetched_train, "r:*") as tar:
                extracted_train = _extract_matching_xmls_from_tar(
                    tar, synset_stems, target_synsets, bbox_dir
                )
            if not keep_archive and train_bbox_archive is None and fetched_train.exists():
                fetched_train.unlink()

    total_xmls = len(list(bbox_dir.glob("*.xml")))
    print(
        f"Bounding boxes ready in {bbox_dir}: {total_xmls}/{len(image_files)} images matched "
        f"(val: {extracted_val}, synset/train: {extracted_train})."
    )
    return {
        "total_images": len(image_files),
        "matched_xmls": total_xmls,
        "extracted_val": extracted_val,
        "extracted_train": extracted_train,
    }


def download_and_extract_dataset(
    dataset: str = "imagenette",
    output_dir: str | None = None,
    num_samples: int = 500,
    split: str = "val",
    keep_archive: bool = False,
    only_ilsvrc_val: bool = False,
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

    filter_note = " [ILSVRC2012_val_* only]" if only_ilsvrc_val else ""
    print(
        f"Extracting stratified sample across {dataset_key} classes ({split}){filter_note}..."
    )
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
            if only_ilsvrc_val and not file_name.startswith("ILSVRC2012_val_"):
                continue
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
        description="Download and extract a stratified Imagenette or ImageWoof sample (and optional ImageNet XML bounding boxes)."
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
        "--only-ilsvrc-val",
        action="store_true",
        help="Extract only ILSVRC2012_val_*.JPEG images (100%% coverage with ILSVRC2012_bbox_val_v3.tgz).",
    )
    parser.add_argument(
        "--download-bboxes",
        action="store_true",
        help="Also download and extract matching official ImageNet XML bounding boxes into <output-dir>/bboxes.",
    )
    parser.add_argument(
        "--bboxes-only",
        action="store_true",
        help="Skip image download and only download/extract XML bounding boxes for existing images in --output-dir.",
    )
    parser.add_argument(
        "--bbox-output-dir",
        type=str,
        default=None,
        help="Optional target directory for extracted XML bounding boxes (defaults to <output-dir>/bboxes).",
    )
    parser.add_argument(
        "--val-bbox-archive",
        type=str,
        default=None,
        help="Optional local path to ILSVRC2012_bbox_val_v3.tgz.",
    )
    parser.add_argument(
        "--train-bbox-archive",
        type=str,
        default=None,
        help="Optional local path to bboxes_annotations.tar.gz or ILSVRC2012_bbox_train_v2.tar.gz.",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep downloaded .tgz/.tar.gz archives after extraction.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    target_dir = args.output_dir or DATASET_CONFIGS[args.dataset]["default_output_dir"]

    if not args.bboxes_only:
        download_and_extract_dataset(
            dataset=args.dataset,
            output_dir=target_dir,
            num_samples=args.num_samples,
            split=args.split,
            keep_archive=args.keep_archive,
            only_ilsvrc_val=args.only_ilsvrc_val,
        )

    if args.download_bboxes or args.bboxes_only:
        download_and_extract_bboxes(
            image_dir=target_dir,
            bbox_output_dir=args.bbox_output_dir,
            val_bbox_archive=args.val_bbox_archive,
            train_bbox_archive=args.train_bbox_archive,
            keep_archive=args.keep_archive,
        )
