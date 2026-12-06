"""Bounding box loading, coordinate projection, and optional auto-detection fallback.

Supports:
1. Pascal VOC / ImageNet XML annotation files (`<object><bndbox>...`) with exact
   coordinate projection through `Resize(256)` + `CenterCrop(224)`.
2. Precomputed / cached JSON bounding box files.
3. Optional automatic object detection fallback using torchvision Faster R-CNN
   when an XML annotation is missing for a given image.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import functional as TF

BBox = tuple[int, int, int, int]  # (xmin, ymin, xmax, ymax)

# Optional COCO class ID hints for ImageNet synsets that map directly to COCO classes
# (e.g. dogs in ImageWoof / English_springer -> COCO class 18 "dog").
SYNSET_TO_COCO_LABEL: dict[str, set[int]] = {
    # ImageWoof (all dogs) + Imagenette English springer
    "n02086240": {18},
    "n02087394": {18},
    "n02088364": {18},
    "n02089973": {18},
    "n02093754": {18},
    "n02096294": {18},
    "n02099601": {18},
    "n02105641": {18},
    "n02111889": {18},
    "n02115641": {18},
    "n02102040": {18},
    # Imagenette garbage_truck -> COCO truck (8) / car (3)
    "n03417042": {8, 3},
    # Imagenette golf_ball -> COCO sports ball (37)
    "n03445777": {37},
}


def parse_voc_xml_bboxes(
    xml_path: str | Path,
) -> tuple[tuple[int, int], list[tuple[float, float, float, float]]]:
    """Parse Pascal VOC / ImageNet XML annotation file.

    Returns:
        ((orig_width, orig_height), [(xmin, ymin, xmax, ymax), ...])
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size_node = root.find("size")
    orig_w = int(size_node.findtext("width", default="0")) if size_node is not None else 0
    orig_h = int(size_node.findtext("height", default="0")) if size_node is not None else 0

    bboxes: list[tuple[float, float, float, float]] = []
    for obj in root.findall("object"):
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue
        try:
            xmin = float(bndbox.findtext("xmin", default="0"))
            ymin = float(bndbox.findtext("ymin", default="0"))
            xmax = float(bndbox.findtext("xmax", default="0"))
            ymax = float(bndbox.findtext("ymax", default="0"))
        except ValueError:
            continue
        if xmax > xmin and ymax > ymin:
            bboxes.append((xmin, ymin, xmax, ymax))

    return (orig_w, orig_h), bboxes


def project_bboxes_to_center_crop(
    bboxes: list[tuple[float, float, float, float]],
    orig_width: int,
    orig_height: int,
    resize_short: int = 256,
    crop_size: int = 224,
) -> list[BBox]:
    """Project original-image bounding boxes through Resize(resize_short) + CenterCrop(crop_size).

    Matches `torchvision.transforms.Resize(256)` followed by `CenterCrop(224)` used in
    `src.utils.load_and_preprocess_image`.
    """
    if orig_width <= 0 or orig_height <= 0:
        return []

    if orig_width <= orig_height:
        new_w = resize_short
        new_h = round(orig_height * (resize_short / orig_width))
    else:
        new_h = resize_short
        new_w = round(orig_width * (resize_short / orig_height))

    scale_x = new_w / float(orig_width)
    scale_y = new_h / float(orig_height)

    crop_left = round((new_w - crop_size) / 2.0)
    crop_top = round((new_h - crop_size) / 2.0)

    projected: list[BBox] = []
    for xmin, ymin, xmax, ymax in bboxes:
        pxmin = round(xmin * scale_x) - crop_left
        pymin = round(ymin * scale_y) - crop_top
        pxmax = round(xmax * scale_x) - crop_left
        pymax = round(ymax * scale_y) - crop_top

        pxmin = max(0, min(crop_size, pxmin))
        pymin = max(0, min(crop_size, pymin))
        pxmax = max(0, min(crop_size, pxmax))
        pymax = max(0, min(crop_size, pymax))

        if pxmax > pxmin and pymax > pymin:
            projected.append((pxmin, pymin, pxmax, pymax))

    return projected


class AutoBBoxDetector:
    """Lazy-loaded torchvision Faster R-CNN detector for fallback object localization."""

    def __init__(
        self,
        device: str | torch.device | None = None,
        score_threshold: float = 0.5,
        fallback_min_score: float = 0.25,
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.score_threshold = score_threshold
        self.fallback_min_score = fallback_min_score
        self._model: torch.nn.Module | None = None

    def _load_model(self) -> torch.nn.Module:
        if self._model is None:
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )

            weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            model = fasterrcnn_resnet50_fpn_v2(weights=weights)
            model.to(self.device)
            model.eval()
            self._model = model
        return self._model

    def detect(
        self,
        cropped_image: Image.Image,
        synset: str | None = None,
    ) -> list[BBox]:
        """Detect foreground object bounding boxes on a 224x224 cropped PIL image."""
        model = self._load_model()
        img_tensor = TF.to_tensor(cropped_image).to(self.device)
        width, height = cropped_image.size

        with torch.no_grad():
            outputs = model([img_tensor])[0]

        boxes = outputs["boxes"].detach().cpu().numpy()
        scores = outputs["scores"].detach().cpu().numpy()
        labels = outputs["labels"].detach().cpu().numpy()

        if len(boxes) == 0:
            return []

        preferred_coco = SYNSET_TO_COCO_LABEL.get(synset) if synset else None

        def _collect(min_score: float, coco_filter: set[int] | None) -> list[BBox]:
            selected: list[BBox] = []
            for box, score, label in zip(boxes, scores, labels):
                if float(score) < min_score:
                    continue
                if coco_filter is not None and int(label) not in coco_filter:
                    continue
                xmin = max(0, min(width, round(float(box[0]))))
                ymin = max(0, min(height, round(float(box[1]))))
                xmax = max(0, min(width, round(float(box[2]))))
                ymax = max(0, min(height, round(float(box[3]))))
                if xmax > xmin and ymax > ymin:
                    selected.append((xmin, ymin, xmax, ymax))
            return selected

        # 1. Prefer COCO-matched class detections above primary threshold
        if preferred_coco:
            matched = _collect(self.score_threshold, preferred_coco)
            if matched:
                return matched
            matched_low = _collect(self.fallback_min_score, preferred_coco)
            if matched_low:
                return matched_low[:3]

        # 2. Otherwise use all detections above primary threshold
        detected = _collect(self.score_threshold, None)
        if detected:
            return detected

        # 3. Last resort: top-1 box above fallback_min_score
        fallback = _collect(self.fallback_min_score, None)
        return fallback[:1]


class BBoxProvider:
    """Resolve bounding boxes from XML annotations, JSON cache, or Faster R-CNN fallback."""

    def __init__(
        self,
        bbox_dir: str | Path | None = None,
        bbox_json: str | Path | None = None,
        use_detector_fallback: bool = False,
        detector_threshold: float = 0.5,
        device: str | torch.device | None = None,
        cache_path: str | Path | None = None,
    ) -> None:
        self.bbox_dir = Path(bbox_dir) if bbox_dir is not None else None
        self.use_detector_fallback = use_detector_fallback
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._xml_index: dict[str, Path] = {}
        self._detector: AutoBBoxDetector | None = (
            AutoBBoxDetector(device=device, score_threshold=detector_threshold)
            if use_detector_fallback
            else None
        )

        if bbox_json is not None and Path(bbox_json).exists():
            self._load_json(Path(bbox_json))
        if self.cache_path is not None and self.cache_path.exists():
            self._load_json(self.cache_path)

        if self.bbox_dir is not None and self.bbox_dir.exists():
            for xml_file in self.bbox_dir.rglob("*.xml"):
                self._xml_index[xml_file.stem] = xml_file

    def _load_json(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key, entry in raw.items():
            if isinstance(entry, dict) and "bboxes" in entry:
                boxes = [tuple(int(v) for v in b) for b in entry["bboxes"]]
                source = str(entry.get("source", "json"))
            elif isinstance(entry, list):
                boxes = [tuple(int(v) for v in b) for b in entry]
                source = "json"
            else:
                continue
            self._cache[key] = {"bboxes": boxes, "source": source}

    def get_bboxes(
        self,
        image_path: str | Path,
        cropped_image: Image.Image | None = None,
        synset: str | None = None,
    ) -> dict[str, Any]:
        """Return `{"bboxes": list[BBox], "source": str}` in 224x224 cropped coordinates."""
        img_path = Path(image_path)
        cache_key = img_path.name
        if cache_key in self._cache:
            return self._cache[cache_key]

        # 1. Try XML annotation lookup by image stem
        xml_file = self._xml_index.get(img_path.stem)
        if xml_file is not None and xml_file.exists():
            (xml_w, xml_h), raw_boxes = parse_voc_xml_bboxes(xml_file)
            if xml_w <= 0 or xml_h <= 0:
                with Image.open(img_path) as orig_img:
                    xml_w, xml_h = orig_img.size
            projected = project_bboxes_to_center_crop(raw_boxes, xml_w, xml_h)
            result = {
                "bboxes": projected,
                "source": "xml" if projected else "xml_empty",
            }
            self._cache[cache_key] = result
            return result

        # 2. Optional Faster R-CNN detector fallback
        if self._detector is not None and cropped_image is not None:
            detected = self._detector.detect(cropped_image, synset=synset)
            result = {
                "bboxes": detected,
                "source": "detector" if detected else "detector_empty",
            }
            self._cache[cache_key] = result
            return result

        return {"bboxes": [], "source": "none"}

    def save_cache(self, output_path: str | Path | None = None) -> Path | None:
        """Persist resolved bounding boxes to JSON for reproducibility and faster reruns."""
        target = Path(output_path) if output_path is not None else self.cache_path
        if target is None or not self._cache:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            key: {
                "source": entry["source"],
                "bboxes": [list(b) for b in entry["bboxes"]],
            }
            for key, entry in sorted(self._cache.items())
        }
        target.write_text(
            json.dumps(serializable, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target
