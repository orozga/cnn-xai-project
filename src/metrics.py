"""XAI Evaluation Metrics Module.

This module provides objective, quantitative evaluation criteria for Explainable AI (XAI)
methods in Convolutional Neural Networks, covering:
1. Faithfulness / Fidelity: Deletion Metric and Insertion Metric (Petsiuk et al., 2018)
2. Localization & Pointing: Pointing Game Hit & Energy in Bounding Box (Zhang et al., 2018)
3. Sparsity & Complexity: Gini Index and Shannon Entropy of Attribution Maps
4. Stability & Similarity: Spearman Rank Correlation, Cosine Similarity, and SSIM
5. Model Sensitivity & Sanity Checks: Cascading Parameter Randomization (Adebayo et al., 2018)
"""

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

BBox = tuple[int, int, int, int]


def normalize_attribution(attribution_map: np.ndarray) -> np.ndarray:
    """Normalize attribution map to [0, 1] range."""
    attr = np.maximum(np.nan_to_num(attribution_map.astype(np.float32)), 0.0)
    denom = float(np.max(attr) - np.min(attr))
    if denom > 1e-8:
        attr = (attr - float(np.min(attr))) / denom
    else:
        attr = np.zeros_like(attr, dtype=np.float32)
    return attr


def _normalize_bboxes(
    bboxes: BBox | Sequence[BBox],
) -> list[BBox]:
    """Normalize either a single (xmin, ymin, xmax, ymax) tuple or a sequence of bboxes."""
    if not bboxes:
        return []
    if (
        isinstance(bboxes, (tuple, list))
        and len(bboxes) == 4
        and all(isinstance(v, (int, float, np.integer, np.floating)) for v in bboxes)
    ):
        return [
            (
                int(bboxes[0]),
                int(bboxes[1]),
                int(bboxes[2]),
                int(bboxes[3]),
            )
        ]
    return [
        (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        for b in bboxes  # type: ignore[union-attr]
    ]


def compute_deletion_curve(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attribution_map: np.ndarray,
    target_class_idx: int,
    steps: int = 20,
    device: torch.device | None = None,
    replacement: str = "constant",
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Deletion Curve and Area Under Curve (AUC) with batched GPU inference.

    Higher faithfulness corresponds to a LOWER Deletion AUC (rapid drop in confidence
    when most important pixels are masked).
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    input_tensor = input_tensor.to(device)
    _, _, h, w = input_tensor.shape

    if attribution_map.shape != (h, w):
        attr_pil = Image.fromarray(attribution_map.astype(np.float32))
        attr_pil = attr_pil.resize((w, h), Image.Resampling.BILINEAR)
        attr_map = np.array(attr_pil)
    else:
        attr_map = attribution_map

    flat_attr = attr_map.flatten()
    sorted_indices = np.argsort(-flat_attr)

    total_pixels = h * w
    step_size = total_pixels // steps

    if replacement == "mean":
        mean_val = input_tensor.mean(dim=(2, 3), keepdim=True)
        baseline = mean_val.expand_as(input_tensor)
    else:
        baseline = torch.zeros_like(input_tensor)

    scores: list[float] = []
    fractions: list[float] = [0.0]
    modified_tensor = input_tensor.clone()
    flat_modified = modified_tensor.view(1, 3, -1)
    flat_baseline = baseline.view(1, 3, -1)

    with torch.no_grad():
        pending_batch: list[torch.Tensor] = [modified_tensor.clone()]

        for s in range(1, steps + 1):
            idx_end = total_pixels if s == steps else min(s * step_size, total_pixels)
            chunk = sorted_indices[(s - 1) * step_size : idx_end]
            flat_modified[:, :, chunk] = flat_baseline[:, :, chunk]
            fractions.append(idx_end / total_pixels)
            pending_batch.append(modified_tensor.clone())

            if len(pending_batch) >= batch_size:
                batch_tensor = torch.cat(pending_batch, dim=0)
                probs = torch.softmax(model(batch_tensor), dim=1)[:, target_class_idx]
                scores.extend(probs.detach().cpu().tolist())
                pending_batch.clear()

        if pending_batch:
            batch_tensor = torch.cat(pending_batch, dim=0)
            probs = torch.softmax(model(batch_tensor), dim=1)[:, target_class_idx]
            scores.extend(probs.detach().cpu().tolist())

    scores_arr = np.array(scores)
    fractions_arr = np.array(fractions)
    auc_score = float(np.trapezoid(scores_arr, fractions_arr))

    return fractions_arr, scores_arr, auc_score


def compute_insertion_curve(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attribution_map: np.ndarray,
    target_class_idx: int,
    steps: int = 20,
    device: torch.device | None = None,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Insertion Curve and Area Under Curve (AUC) with batched GPU inference.

    Higher faithfulness corresponds to a HIGHER Insertion AUC (rapid recovery of
    confidence when important pixels are restored from baseline).
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    input_tensor = input_tensor.to(device)
    _, _, h, w = input_tensor.shape

    if attribution_map.shape != (h, w):
        attr_pil = Image.fromarray(attribution_map.astype(np.float32))
        attr_pil = attr_pil.resize((w, h), Image.Resampling.BILINEAR)
        attr_map = np.array(attr_pil)
    else:
        attr_map = attribution_map

    flat_attr = attr_map.flatten()
    sorted_indices = np.argsort(-flat_attr)

    total_pixels = h * w
    step_size = total_pixels // steps

    baseline = torch.zeros_like(input_tensor)
    canvas = baseline.clone()
    flat_canvas = canvas.view(1, 3, -1)
    flat_input = input_tensor.view(1, 3, -1)

    probs: list[float] = []
    fractions_of_pixels: list[float] = [0.0]

    with torch.no_grad():
        pending_batch: list[torch.Tensor] = [canvas.clone()]

        for s in range(1, steps + 1):
            idx_end = total_pixels if s == steps else min(s * step_size, total_pixels)
            chunk = sorted_indices[(s - 1) * step_size : idx_end]
            flat_canvas[:, :, chunk] = flat_input[:, :, chunk]
            fractions_of_pixels.append(idx_end / total_pixels)
            pending_batch.append(canvas.clone())

            if len(pending_batch) >= batch_size:
                batch_tensor = torch.cat(pending_batch, dim=0)
                batch_probs = torch.softmax(model(batch_tensor), dim=1)[
                    :, target_class_idx
                ]
                probs.extend(batch_probs.detach().cpu().tolist())
                pending_batch.clear()

        if pending_batch:
            batch_tensor = torch.cat(pending_batch, dim=0)
            batch_probs = torch.softmax(model(batch_tensor), dim=1)[
                :, target_class_idx
            ]
            probs.extend(batch_probs.detach().cpu().tolist())

    probs_arr = np.array(probs)
    fractions_arr = np.array(fractions_of_pixels)
    auc_score = float(np.trapezoid(probs_arr, fractions_arr))

    return fractions_arr, probs_arr, auc_score


def compute_pointing_game_hit(
    attribution_map: np.ndarray,
    bboxes: BBox | Sequence[BBox],
    tolerance: int = 0,
) -> bool:
    """Evaluate whether the maximum attribution point falls within any ground truth bbox.

    Args:
        attribution_map: 2D heatmap array of shape (H, W).
        bboxes: Single (xmin, ymin, xmax, ymax) tuple or sequence of bbox tuples.
        tolerance: Optional pixel margin around each bounding box.

    Returns:
        bool: True if argmax(attribution) is inside at least one bbox, False otherwise.
    """
    box_list = _normalize_bboxes(bboxes)
    if not box_list:
        return False

    norm_attr = normalize_attribution(attribution_map)
    if float(np.max(norm_attr)) <= 1e-12:
        return False

    max_idx = np.unravel_index(int(np.argmax(norm_attr)), norm_attr.shape)
    y_max, x_max = int(max_idx[0]), int(max_idx[1])

    for xmin, ymin, xmax, ymax in box_list:
        if (xmin - tolerance) <= x_max <= (xmax + tolerance) and (
            ymin - tolerance
        ) <= y_max <= (ymax + tolerance):
            return True
    return False


def compute_energy_in_bbox(
    attribution_map: np.ndarray,
    bboxes: BBox | Sequence[BBox],
) -> float:
    """Calculate the fraction of attribution energy located inside the union of bounding boxes."""
    box_list = _normalize_bboxes(bboxes)
    if not box_list:
        return 0.0

    norm_attr = normalize_attribution(attribution_map)
    total_energy = float(np.sum(norm_attr))
    if total_energy <= 1e-12:
        return 0.0

    h, w = norm_attr.shape
    mask = np.zeros((h, w), dtype=bool)
    for xmin, ymin, xmax, ymax in box_list:
        x0 = max(0, min(w, int(xmin)))
        y0 = max(0, min(h, int(ymin)))
        x1 = max(0, min(w, int(xmax)))
        y1 = max(0, min(h, int(ymax)))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True

    bbox_energy = float(np.sum(norm_attr[mask]))
    return float(np.clip(bbox_energy / total_energy, 0.0, 1.0))


def compute_sparsity_gini(attribution_map: np.ndarray) -> float:
    """Compute Gini coefficient of the attribution map to measure sparsity/complexity."""
    norm_attr = normalize_attribution(attribution_map).flatten()
    norm_attr = norm_attr + 1e-12
    sorted_attr = np.sort(norm_attr)
    n = len(sorted_attr)
    index = np.arange(1, n + 1)
    gini = (2.0 * np.sum(index * sorted_attr)) / (n * np.sum(sorted_attr)) - (
        n + 1.0
    ) / n
    return float(np.clip(gini, 0.0, 1.0))


def compute_normalized_entropy(attribution_map: np.ndarray) -> float:
    """Compute normalized Shannon entropy of the attribution map. Values in [0, 1]."""
    norm_attr = normalize_attribution(attribution_map).flatten()
    total = np.sum(norm_attr)
    if total <= 1e-12:
        return 1.0
    prob = norm_attr / total
    prob = prob[prob > 0]
    entropy = -np.sum(prob * np.log2(prob))
    max_entropy = np.log2(len(norm_attr))
    return float(entropy / max_entropy) if max_entropy > 0 else 1.0


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute average ranks for 1D array with proper tie handling (no scipy required)."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    # Identify run boundaries of tied values
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(diff)
    ends = np.append(starts[1:], n)

    for start, end in zip(starts, ends):
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank

    return ranks


def compute_spearman_correlation(
    map_a: np.ndarray,
    map_b: np.ndarray,
) -> float:
    """Compute Spearman rank correlation between two 2D attribution maps."""
    a = normalize_attribution(map_a).ravel().astype(np.float64)
    b = normalize_attribution(map_b).ravel().astype(np.float64)
    if a.size != b.size or a.size < 2:
        return 0.0

    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 1.0 if np.allclose(a, b, atol=1e-8) else 0.0

    rank_a = _average_ranks(a)
    rank_b = _average_ranks(b)

    rank_a -= rank_a.mean()
    rank_b -= rank_b.mean()
    denom = float(np.linalg.norm(rank_a) * np.linalg.norm(rank_b))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(rank_a, rank_b) / denom, -1.0, 1.0))


def compute_cosine_similarity(
    map_a: np.ndarray,
    map_b: np.ndarray,
) -> float:
    """Compute cosine similarity between two 2D attribution maps in [0, 1]."""
    a = normalize_attribution(map_a).ravel().astype(np.float64)
    b = normalize_attribution(map_b).ravel().astype(np.float64)
    if a.size != b.size or a.size == 0:
        return 0.0

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a <= 1e-12 and norm_b <= 1e-12:
        return 1.0
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (norm_a * norm_b), 0.0, 1.0))


def compute_ssim(
    map_a: np.ndarray,
    map_b: np.ndarray,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute Structural Similarity Index (SSIM) between two 2D attribution maps in [0, 1]."""
    a = normalize_attribution(map_a).astype(np.float32)
    b = normalize_attribution(map_b).astype(np.float32)
    if a.shape != b.shape or a.ndim != 2:
        return 0.0

    h, w = a.shape
    effective_win = min(window_size, h, w)
    if effective_win % 2 == 0:
        effective_win = max(1, effective_win - 1)

    coords = torch.arange(effective_win, dtype=torch.float32) - (effective_win - 1) / 2.0
    g_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g_1d = g_1d / g_1d.sum()
    kernel = (g_1d[:, None] @ g_1d[None, :]).unsqueeze(0).unsqueeze(0)

    t_a = torch.from_numpy(a).unsqueeze(0).unsqueeze(0)
    t_b = torch.from_numpy(b).unsqueeze(0).unsqueeze(0)
    pad = effective_win // 2

    mu_a = F.conv2d(t_a, kernel, padding=pad)
    mu_b = F.conv2d(t_b, kernel, padding=pad)

    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = torch.clamp(F.conv2d(t_a * t_a, kernel, padding=pad) - mu_a_sq, min=0.0)
    sigma_b_sq = torch.clamp(F.conv2d(t_b * t_b, kernel, padding=pad) - mu_b_sq, min=0.0)
    sigma_ab = F.conv2d(t_a * t_b, kernel, padding=pad) - mu_ab

    c1 = 0.01**2
    c2 = 0.03**2
    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = numerator / (denominator + 1e-12)
    return float(torch.clamp(ssim_map.mean(), -1.0, 1.0).item())


def randomize_layers_cascading(
    model: nn.Module,
    layer_names_cascading: list[str],
) -> None:
    """Cascading Parameter Randomization Sanity Check (Adebayo et al., 2018).

    Resets weights of model layers sequentially from top (classifier) down to lower blocks.
    """
    for name, module in model.named_modules():
        if name in layer_names_cascading:
            reset_parameters = getattr(module, "reset_parameters", None)
            if callable(reset_parameters):
                reset_parameters()
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)


if __name__ == "__main__":
    dummy_attr = np.zeros((224, 224), dtype=np.float32)
    dummy_attr[80:140, 90:150] = 1.0
    bbox = (70, 70, 160, 160)
    print(f"Pointing Game Hit (expected True): {compute_pointing_game_hit(dummy_attr, bbox)}")
    print(f"Energy in BBox (expected 1.0): {compute_energy_in_bbox(dummy_attr, bbox):.4f}")
    print(f"Gini: {compute_sparsity_gini(dummy_attr):.4f}")
    print(f"Entropy: {compute_normalized_entropy(dummy_attr):.4f}")
    print(f"Spearman (self): {compute_spearman_correlation(dummy_attr, dummy_attr):.4f}")
    print(f"Cosine (self): {compute_cosine_similarity(dummy_attr, dummy_attr):.4f}")
    print(f"SSIM (self): {compute_ssim(dummy_attr, dummy_attr):.4f}")
