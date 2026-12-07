import time
from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import patches
from PIL import Image
from torch import nn

AVAILABLE_METHODS: tuple[str, ...] = (
    "saliency",
    "smoothgrad",
    "integrated_gradients",
    "gradcam",
    "anchor_gradcam",
    "anchor_gradcam_beta",
    "anchor_gradcam_local",
    "guided_gradcam",
    "gradcam_pp",
    "scorecam",
)

METHOD_LABELS: dict[str, str] = {
    "saliency": "Saliency Maps",
    "smoothgrad": "SmoothGrad",
    "integrated_gradients": "Integrated Gradients",
    "gradcam": "Grad-CAM",
    "anchor_gradcam": "Anchor Grad-CAM",
    "anchor_gradcam_beta": "Anchor Grad-CAM (β-Grad)",
    "anchor_gradcam_local": "Anchor Grad-CAM (Local)",
    "guided_gradcam": "Guided Grad-CAM",
    "gradcam_pp": "Grad-CAM++",
    "scorecam": "Score-CAM",
}


def _unwrap_model(model_or_wrapper: Any) -> nn.Module:
    return (
        model_or_wrapper.model
        if hasattr(model_or_wrapper, "model")
        else model_or_wrapper
    )


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.nan_to_num(heatmap.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    min_val = float(np.min(heatmap))
    max_val = float(np.max(heatmap))
    if max_val - min_val > 1e-8:
        return (heatmap - min_val) / (max_val - min_val)
    return np.zeros_like(heatmap, dtype=np.float32)


def _extract_activations_and_gradients(
    model_or_wrapper: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[torch.Tensor, int, torch.Tensor, torch.Tensor]:
    """Run forward and backward pass, returning (logits, target_class_idx, activations, gradients)."""
    if hasattr(model_or_wrapper, "forward_and_backward"):
        return model_or_wrapper.forward_and_backward(
            input_batch, target_class_idx=target_class_idx
        )

    model: nn.Module = _unwrap_model(model_or_wrapper)
    model.eval()
    device = next(model.parameters()).device
    x = input_batch.to(device)

    captured: dict[str, torch.Tensor] = {}

    def fwd_hook(module, inp, out):
        captured["activations"] = out

    def bwd_hook(module, grad_in, grad_out):
        captured["gradients"] = grad_out[0]

    target_layer = model.layer4
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        output = model(x)
        if target_class_idx is None:
            target_class_idx = int(output.argmax(dim=1).item())

        model.zero_grad()
        score = output[0, target_class_idx]
        score.backward()

        return (
            output.detach(),
            int(target_class_idx),
            captured["activations"].detach(),
            captured["gradients"].detach(),
        )
    finally:
        h_fwd.remove()
        h_bwd.remove()


def compute_saliency_map(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute Vanilla Saliency Map"""
    raw_model = _unwrap_model(model)
    raw_model.eval()
    device = next(raw_model.parameters()).device

    input_tensor = input_batch.clone().detach().to(device)
    input_tensor.requires_grad_()
    output = raw_model(input_tensor)

    if target_class_idx is None:
        target_class_idx = int(output.argmax(dim=1).item())

    score = output[0, target_class_idx]
    raw_model.zero_grad()
    if input_tensor.grad is not None:
        input_tensor.grad.zero_()

    score.backward()

    assert input_tensor.grad is not None
    gradients = input_tensor.grad.data.abs()
    saliency, _ = torch.max(gradients, dim=1)
    saliency_np = _normalize_heatmap(saliency[0].cpu().numpy())

    return saliency_np, int(target_class_idx)


def _resolve_target_class(
    raw_model: nn.Module,
    input_batch: torch.Tensor,
    target_class_idx: int | None,
) -> int:
    if target_class_idx is not None:
        return int(target_class_idx)
    with torch.no_grad():
        output = raw_model(input_batch)
    return int(output.argmax(dim=1).item())


def compute_smoothgrad(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
    num_samples: int = 25,
    stdev_spread: float = 0.15,
    batch_size: int = 25,
) -> tuple[np.ndarray, int]:
    """Compute SmoothGrad by averaging absolute input gradients over noisy samples."""
    raw_model = _unwrap_model(model)
    raw_model.eval()
    device = next(raw_model.parameters()).device
    x = input_batch.clone().detach().to(device)

    resolved_class_idx = _resolve_target_class(raw_model, x, target_class_idx)

    span = float((x.max() - x.min()).item())
    stdev = stdev_spread * span if span > 1e-8 else stdev_spread

    total_grads = torch.zeros_like(x)
    for start in range(0, num_samples, batch_size):
        chunk_size = min(batch_size, num_samples - start)
        x_chunk = x.repeat(chunk_size, 1, 1, 1)
        noise = torch.randn_like(x_chunk) * stdev
        noisy_inputs = (x_chunk + noise).detach().requires_grad_(True)

        outputs = raw_model(noisy_inputs)
        score = outputs[:, resolved_class_idx].sum()
        raw_model.zero_grad()
        score.backward()

        assert noisy_inputs.grad is not None
        total_grads += noisy_inputs.grad.data.abs().sum(dim=0, keepdim=True)

    avg_grads = total_grads / float(num_samples)
    saliency, _ = torch.max(avg_grads, dim=1)
    saliency_np = _normalize_heatmap(saliency[0].cpu().numpy())
    return saliency_np, resolved_class_idx


def compute_integrated_gradients(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
    steps: int = 50,
    batch_size: int = 25,
) -> tuple[np.ndarray, int]:
    """Compute Integrated Gradients along the linear path from zero baseline to input."""
    raw_model = _unwrap_model(model)
    raw_model.eval()
    device = next(raw_model.parameters()).device
    x = input_batch.clone().detach().to(device)
    baseline = torch.zeros_like(x)

    resolved_class_idx = _resolve_target_class(raw_model, x, target_class_idx)

    diff = x - baseline
    alphas = torch.linspace(0.0, 1.0, steps, device=device).view(-1, 1, 1, 1)
    total_grads = torch.zeros_like(x)

    for start in range(0, steps, batch_size):
        alpha_chunk = alphas[start : start + batch_size]
        interpolated = (baseline + alpha_chunk * diff).detach().requires_grad_(True)

        outputs = raw_model(interpolated)
        score = outputs[:, resolved_class_idx].sum()
        raw_model.zero_grad()
        score.backward()

        assert interpolated.grad is not None
        total_grads += interpolated.grad.data.sum(dim=0, keepdim=True)

    avg_grads = total_grads / float(steps)
    ig = diff * avg_grads
    saliency, _ = torch.max(ig.abs(), dim=1)
    saliency_np = _normalize_heatmap(saliency[0].cpu().numpy())
    return saliency_np, resolved_class_idx


def compute_gradcam(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute Grad-CAM heatmap for the target class."""
    _, target_class_idx, activations, gradients = _extract_activations_and_gradients(
        model, input_batch, target_class_idx=target_class_idx
    )
    _, _, h, w = input_batch.shape

    # global average pooling, gradients shape: (1, 2048, H_l, W_l) -> weights shape: (1, 2048, 1, 1)
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)

    # weighted sum of activations
    cam = torch.sum(weights * activations, dim=1, keepdim=True)
    cam = F.relu(cam)

    cam_upsampled = F.interpolate(
        cam, size=(h, w), mode="bilinear", align_corners=False
    )
    cam_np = _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy())

    return cam_np, int(target_class_idx)


def _anchor_gradcam_from_tensors(
    activations: torch.Tensor,
    gradients: torch.Tensor,
    target_h: int,
    target_w: int,
    mad_k: float = 5.0,
    sim_power: float = 2.0,
    min_anchor_channels: int = 8,
) -> tuple[np.ndarray, dict[str, int]]:
    """Core Anchor Grad-CAM computation from pre-extracted layer4 activations & gradients."""
    weights_4d = torch.mean(gradients, dim=(2, 3), keepdim=True)
    weights = weights_4d.view(-1)
    act_2d = activations[0]  # (K, H_l, W_l)
    num_channels = act_2d.shape[0]

    # Step 1: Symmetric Median + MAD on |channel_contrib| to select dominant channels D
    channel_contrib = weights * act_2d.mean(dim=(1, 2))
    abs_contrib = torch.abs(channel_contrib)
    nonzero_mask = abs_contrib > 1e-12
    if int(nonzero_mask.sum().item()) == 0:
        cam = F.relu(torch.sum(weights_4d * activations, dim=1, keepdim=True))
        cam_upsampled = F.interpolate(
            cam, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        return _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy()), {
            "dominant_channels": 0,
            "support_channels": 0,
            "rejected_outliers": 0,
        }

    nz_vals = abs_contrib[nonzero_mask]
    med = torch.median(nz_vals)
    mad = torch.median(torch.abs(nz_vals - med))
    robust_sigma = 1.4826 * mad
    dom_threshold = med + mad_k * robust_sigma
    dominant_mask = abs_contrib >= dom_threshold

    if int(dominant_mask.sum().item()) < min_anchor_channels:
        k_fallback = min(min_anchor_channels, int(nonzero_mask.sum().item()))
        top_idx = torch.topk(abs_contrib, k=k_fallback).indices
        dominant_mask = torch.zeros(num_channels, dtype=torch.bool, device=weights.device)
        dominant_mask[top_idx] = True

    # Step 2: Build the 7x7 semantic anchor map from dominant channels (signed sum -> ReLU)
    dom_weights = weights[dominant_mask].view(-1, 1, 1)
    anchor_map = F.relu(torch.sum(dom_weights * act_2d[dominant_mask], dim=0))
    anchor_vec = anchor_map.reshape(-1)
    anchor_norm = torch.norm(anchor_vec)

    if float(anchor_norm.item()) <= 1e-8:
        cam = F.relu(torch.sum(weights_4d * activations, dim=1, keepdim=True))
        cam_upsampled = F.interpolate(
            cam, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        return _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy()), {
            "dominant_channels": int(dominant_mask.sum().item()),
            "support_channels": 0,
            "rejected_outliers": 0,
        }

    # Step 3: Compute spatial cosine similarity of every channel to the anchor map
    act_flat = act_2d.reshape(num_channels, -1)
    act_norms = torch.norm(act_flat, dim=1)
    sims = (act_flat @ anchor_vec) / (act_norms * anchor_norm + 1e-8)
    sims = torch.clamp(sims, 0.0, 1.0)

    # Step 4: Filter positive non-dominant outliers; keep dominant & negative suppression channels
    non_dom_pos = (~dominant_mask) & (act_norms > 1e-8) & (weights > 0)
    if int(non_dom_pos.sum().item()) > 0:
        sim_threshold = torch.median(sims[non_dom_pos])
    else:
        sim_threshold = torch.tensor(0.5, device=weights.device)

    support_pos_mask = (~dominant_mask) & (weights > 0) & (sims >= sim_threshold)
    rejected_pos_mask = non_dom_pos & (~support_pos_mask)
    neg_mask = (~dominant_mask) & (weights < 0)

    filtered_weights = torch.zeros_like(weights)
    filtered_weights[dominant_mask] = weights[dominant_mask]
    filtered_weights[support_pos_mask] = weights[support_pos_mask] * (
        sims[support_pos_mask] ** sim_power
    )
    filtered_weights[neg_mask] = weights[neg_mask]

    cam = F.relu(
        torch.sum(
            filtered_weights.view(1, num_channels, 1, 1) * activations,
            dim=1,
            keepdim=True,
        )
    )
    cam_upsampled = F.interpolate(
        cam, size=(target_h, target_w), mode="bilinear", align_corners=False
    )
    cam_np = _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy())

    stats = {
        "dominant_channels": int(dominant_mask.sum().item()),
        "support_channels": int(support_pos_mask.sum().item()),
        "rejected_outliers": int(rejected_pos_mask.sum().item()),
    }
    return cam_np, stats


def compute_anchor_gradcam(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
    mad_k: float = 5.0,
    sim_power: float = 2.0,
    min_anchor_channels: int = 8,
) -> tuple[np.ndarray, int]:
    """Compute Anchor Grad-CAM using symmetric MAD-calibrated anchor and outlier filtering."""
    _, target_class_idx, activations, gradients = _extract_activations_and_gradients(
        model, input_batch, target_class_idx=target_class_idx
    )
    _, _, h, w = input_batch.shape
    cam_np, _ = _anchor_gradcam_from_tensors(
        activations,
        gradients,
        target_h=h,
        target_w=w,
        mad_k=mad_k,
        sim_power=sim_power,
        min_anchor_channels=min_anchor_channels,
    )
    return cam_np, int(target_class_idx)


def compute_anchor_gradcam_beta(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
    mad_k: float = 5.0,
    sim_power: float = 2.0,
    beta: float = 0.5,
    min_anchor_channels: int = 8,
) -> tuple[np.ndarray, int]:
    """Compute Anchor Grad-CAM modulated by unguided input gradients with continuity weight beta.

    M = norm(M_anchor * (beta + (1 - beta) * S_grad))
    Runs in a single forward+backward pass; preserves object body for Insertion AUC & stability
    while sharpening top discriminative pixels for Deletion AUC, passing Adebayo sanity checks.
    """
    raw_model = _unwrap_model(model)
    raw_model.eval()
    device = next(raw_model.parameters()).device
    x = input_batch.clone().detach().to(device).requires_grad_(True)
    _, _, h, w = x.shape

    captured: dict[str, torch.Tensor] = {}

    def fwd_hook(module, inp, out):
        captured["activations"] = out

    def bwd_hook(module, grad_in, grad_out):
        captured["gradients"] = grad_out[0]

    target_layer = raw_model.layer4
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        output = raw_model(x)
        if target_class_idx is None:
            target_class_idx = int(output.argmax(dim=1).item())

        raw_model.zero_grad()
        score = output[0, target_class_idx]
        score.backward()

        activations = captured["activations"].detach()
        gradients = captured["gradients"].detach()
        assert x.grad is not None
        input_grad = x.grad.detach().abs()
        saliency_2d, _ = torch.max(input_grad, dim=1)
        s_grad = _normalize_heatmap(saliency_2d[0].cpu().numpy())
    finally:
        h_fwd.remove()
        h_bwd.remove()

    anchor_map, _ = _anchor_gradcam_from_tensors(
        activations,
        gradients,
        target_h=h,
        target_w=w,
        mad_k=mad_k,
        sim_power=sim_power,
        min_anchor_channels=min_anchor_channels,
    )
    modulated = anchor_map * (beta + (1.0 - beta) * s_grad)
    return _normalize_heatmap(modulated), int(target_class_idx)


def compute_anchor_gradcam_local(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
    mad_k: float = 5.0,
    sim_power: float = 2.0,
    min_anchor_channels: int = 8,
) -> tuple[np.ndarray, int]:
    """Compute Anchor Grad-CAM using element-wise local gradients (G * A) inside anchor-filtered channels."""
    _, target_class_idx, activations, gradients = _extract_activations_and_gradients(
        model, input_batch, target_class_idx=target_class_idx
    )
    _, _, h, w = input_batch.shape

    weights = torch.mean(gradients, dim=(2, 3)).view(-1)
    act_2d = activations[0]  # (K, H_l, W_l)
    num_channels = act_2d.shape[0]

    channel_contrib = weights * act_2d.mean(dim=(1, 2))
    abs_contrib = torch.abs(channel_contrib)
    nonzero_mask = abs_contrib > 1e-12
    if int(nonzero_mask.sum().item()) == 0:
        cam = F.relu(torch.sum(gradients * activations, dim=1, keepdim=True))
        cam_upsampled = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        return _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy()), int(target_class_idx)

    nz_vals = abs_contrib[nonzero_mask]
    med = torch.median(nz_vals)
    mad = torch.median(torch.abs(nz_vals - med))
    dom_threshold = med + mad_k * 1.4826 * mad
    dominant_mask = abs_contrib >= dom_threshold

    if int(dominant_mask.sum().item()) < min_anchor_channels:
        k_fallback = min(min_anchor_channels, int(nonzero_mask.sum().item()))
        top_idx = torch.topk(abs_contrib, k=k_fallback).indices
        dominant_mask = torch.zeros(num_channels, dtype=torch.bool, device=weights.device)
        dominant_mask[top_idx] = True

    dom_weights = weights[dominant_mask].view(-1, 1, 1)
    anchor_map = F.relu(torch.sum(dom_weights * act_2d[dominant_mask], dim=0))
    anchor_vec = anchor_map.reshape(-1)
    anchor_norm = torch.norm(anchor_vec)

    if float(anchor_norm.item()) <= 1e-8:
        cam = F.relu(torch.sum(gradients * activations, dim=1, keepdim=True))
        cam_upsampled = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        return _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy()), int(target_class_idx)

    act_flat = act_2d.reshape(num_channels, -1)
    act_norms = torch.norm(act_flat, dim=1)
    sims = torch.clamp((act_flat @ anchor_vec) / (act_norms * anchor_norm + 1e-8), 0.0, 1.0)

    non_dom_pos = (~dominant_mask) & (act_norms > 1e-8) & (weights > 0)
    sim_threshold = (
        torch.median(sims[non_dom_pos])
        if int(non_dom_pos.sum().item()) > 0
        else torch.tensor(0.5, device=weights.device)
    )

    support_pos_mask = (~dominant_mask) & (weights > 0) & (sims >= sim_threshold)
    neg_mask = (~dominant_mask) & (weights < 0)

    channel_gate = torch.zeros_like(weights)
    channel_gate[dominant_mask] = 1.0
    channel_gate[support_pos_mask] = sims[support_pos_mask] ** sim_power
    channel_gate[neg_mask] = 1.0

    local_cam = F.relu(
        torch.sum(
            channel_gate.view(1, num_channels, 1, 1) * gradients * activations,
            dim=1,
            keepdim=True,
        )
    )
    cam_upsampled = F.interpolate(
        local_cam, size=(h, w), mode="bilinear", align_corners=False
    )
    return _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy()), int(target_class_idx)


def compute_guided_gradcam(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute Guided Grad-CAM by multiplying Grad-CAM with Guided Backpropagation."""
    gradcam_np, resolved_class_idx = compute_gradcam(
        model, input_batch, target_class_idx=target_class_idx
    )

    raw_model = _unwrap_model(model)
    raw_model.eval()
    device = next(raw_model.parameters()).device

    relu_modules: list[tuple[nn.ReLU, bool]] = []
    hook_handles = []

    def guided_relu_backward_hook(module, grad_input, grad_output):
        if grad_input[0] is None:
            return None
        return (F.relu(grad_input[0]),)

    for module in raw_model.modules():
        if isinstance(module, nn.ReLU):
            relu_modules.append((module, module.inplace))
            module.inplace = False
            hook_handles.append(
                module.register_full_backward_hook(guided_relu_backward_hook)
            )

    try:
        input_tensor = input_batch.clone().detach().to(device)
        input_tensor.requires_grad_()
        output = raw_model(input_tensor)
        score = output[0, resolved_class_idx]
        raw_model.zero_grad()
        score.backward()

        assert input_tensor.grad is not None
        guided_bp = input_tensor.grad.data.abs()
        guided_bp_2d, _ = torch.max(guided_bp, dim=1)
        guided_bp_np = guided_bp_2d[0].cpu().numpy()
    finally:
        for handle in hook_handles:
            handle.remove()
        for module, orig_inplace in relu_modules:
            module.inplace = orig_inplace

    combined = gradcam_np * guided_bp_np
    return _normalize_heatmap(combined), resolved_class_idx


def compute_gradcam_pp(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute Grad-CAM++ heatmap using pixel-wise higher-order gradient weighting."""
    _, target_class_idx, activations, gradients = _extract_activations_and_gradients(
        model, input_batch, target_class_idx=target_class_idx
    )
    _, _, h, w = input_batch.shape

    # alpha weights using second and third order gradients
    grad_2 = gradients.pow(2)
    grad_3 = gradients.pow(3)

    # similar to classic Grad-CAM, but with third order gradients to get pixel-wise weights
    # dimensions: (1, 2048, H_l, W_l) -> (1, 2048, 1, 1) performed in the sum function
    spatial_sum = torch.sum(activations * grad_3, dim=(2, 3), keepdim=True)
    denom = 2.0 * grad_2 + spatial_sum + 1e-8
    alpha = grad_2 / denom

    positive_gradients = F.relu(gradients)

    # analogous to Grad-CAM, compute weights as the sum of alpha * positive gradients over spatial dimensions
    weights = torch.sum(alpha * positive_gradients, dim=(2, 3), keepdim=True)

    cam = torch.sum(weights * activations, dim=1, keepdim=True)
    cam = F.relu(cam)

    cam_upsampled = F.interpolate(
        cam, size=(h, w), mode="bilinear", align_corners=False
    )
    cam_np = _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy())

    return cam_np, int(target_class_idx)


def compute_scorecam(
    model: Any,
    input_batch: torch.Tensor,
    target_class_idx: int | None = None,
    batch_size: int = 64,
    max_channels: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute gradient-free Score-CAM heatmap via Channel-wise Increase of Confidence (CIC)."""
    raw_model = _unwrap_model(model)
    raw_model.eval()
    device = next(raw_model.parameters()).device
    x = input_batch.to(device)
    _, _, h, w = x.shape

    captured: dict[str, torch.Tensor] = {}

    def fwd_hook(module, inp, out):
        captured["activations"] = out.detach()

    target_layer = raw_model.layer4
    h_fwd = target_layer.register_forward_hook(fwd_hook)

    try:
        with torch.no_grad():
            output = raw_model(x)
            if target_class_idx is None:
                target_class_idx = int(output.argmax(dim=1).item())

            activations = captured["activations"]  # (1, K, H_l, W_l)

            baseline = torch.zeros_like(x)
            base_probs = F.softmax(raw_model(baseline), dim=1)
            base_score = base_probs[0, target_class_idx]

            total_channels = activations.shape[1]
            if max_channels is not None and 0 < max_channels < total_channels:
                channel_means = activations[0].mean(dim=(1, 2))
                _, selected_indices = torch.topk(channel_means, k=max_channels)
                selected_activations = activations[:, selected_indices, :, :]
            else:
                selected_activations = activations

            num_selected = selected_activations.shape[1]
            cic_weights = torch.zeros(num_selected, device=device)

            act_reshaped = selected_activations.transpose(0, 1)
            upsampled = F.interpolate(
                act_reshaped, size=(h, w), mode="bilinear", align_corners=False
            )

            flat = upsampled.view(num_selected, -1)
            mins = flat.min(dim=1, keepdim=True)[0].view(num_selected, 1, 1, 1)
            maxs = flat.max(dim=1, keepdim=True)[0].view(num_selected, 1, 1, 1)
            spans = maxs - mins
            valid_mask = (spans.view(-1) > 1e-8)
            norm_masks = torch.where(
                spans > 1e-8,
                (upsampled - mins) / (spans + 1e-8),
                torch.zeros_like(upsampled),
            )

            for start in range(0, num_selected, batch_size):
                end = min(start + batch_size, num_selected)
                batch_masks = norm_masks[start:end]
                masked_inputs = x * batch_masks
                logits = raw_model(masked_inputs)
                probs = F.softmax(logits, dim=1)[:, target_class_idx]
                cic_weights[start:end] = probs - base_score

            cic_weights = cic_weights * valid_mask.float()
            weights = cic_weights.view(1, num_selected, 1, 1)

            cam = torch.sum(weights * selected_activations, dim=1, keepdim=True)
            cam = F.relu(cam)
            cam_upsampled = F.interpolate(
                cam, size=(h, w), mode="bilinear", align_corners=False
            )
            cam_np = _normalize_heatmap(cam_upsampled[0, 0].cpu().numpy())
    finally:
        h_fwd.remove()

    return cam_np, int(target_class_idx)


def explain_image(
    model: Any,
    input_batch: torch.Tensor,
    method: str = "saliency",
    target_class_idx: int | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Unified interface for generating explanations across all supported XAI methods."""
    method_key = method.lower().strip()
    if method_key not in AVAILABLE_METHODS:
        raise ValueError(
            f"Unknown XAI method '{method}'. Choose from: {AVAILABLE_METHODS}"
        )

    start_time = time.perf_counter()
    if method_key == "saliency":
        heatmap, class_idx = compute_saliency_map(
            model, input_batch, target_class_idx=target_class_idx
        )
    elif method_key == "smoothgrad":
        heatmap, class_idx = compute_smoothgrad(
            model,
            input_batch,
            target_class_idx=target_class_idx,
            num_samples=kwargs.get("smoothgrad_samples", 25),
            stdev_spread=kwargs.get("smoothgrad_stdev", 0.15),
            batch_size=kwargs.get("batch_size", 25),
        )
    elif method_key == "integrated_gradients":
        heatmap, class_idx = compute_integrated_gradients(
            model,
            input_batch,
            target_class_idx=target_class_idx,
            steps=kwargs.get("ig_steps", 50),
            batch_size=kwargs.get("batch_size", 25),
        )
    elif method_key == "gradcam":
        heatmap, class_idx = compute_gradcam(
            model, input_batch, target_class_idx=target_class_idx
        )
    elif method_key == "anchor_gradcam":
        heatmap, class_idx = compute_anchor_gradcam(
            model,
            input_batch,
            target_class_idx=target_class_idx,
            mad_k=kwargs.get("anchor_mad_k", 5.0),
            sim_power=kwargs.get("anchor_sim_power", 2.0),
        )
    elif method_key == "anchor_gradcam_beta":
        heatmap, class_idx = compute_anchor_gradcam_beta(
            model,
            input_batch,
            target_class_idx=target_class_idx,
            mad_k=kwargs.get("anchor_mad_k", 5.0),
            sim_power=kwargs.get("anchor_sim_power", 2.0),
            beta=kwargs.get("anchor_beta", 0.5),
        )
    elif method_key == "anchor_gradcam_local":
        heatmap, class_idx = compute_anchor_gradcam_local(
            model,
            input_batch,
            target_class_idx=target_class_idx,
            mad_k=kwargs.get("anchor_mad_k", 5.0),
            sim_power=kwargs.get("anchor_sim_power", 2.0),
        )
    elif method_key == "guided_gradcam":
        heatmap, class_idx = compute_guided_gradcam(
            model, input_batch, target_class_idx=target_class_idx
        )
    elif method_key == "gradcam_pp":
        heatmap, class_idx = compute_gradcam_pp(
            model, input_batch, target_class_idx=target_class_idx
        )
    elif method_key == "scorecam":
        heatmap, class_idx = compute_scorecam(
            model,
            input_batch,
            target_class_idx=target_class_idx,
            batch_size=kwargs.get("batch_size", 64),
            max_channels=kwargs.get("max_channels", None),
        )
    else:
        raise ValueError(f"Unsupported method: {method_key}")
    elapsed = time.perf_counter() - start_time

    return {
        "method": method_key,
        "heatmap": heatmap,
        "target_class_idx": class_idx,
        "compute_time_sec": round(elapsed, 6),
    }


def _draw_bboxes_on_axis(
    ax: plt.Axes,
    bboxes: Sequence[tuple[int, int, int, int]] | None,
) -> None:
    if not bboxes:
        return
    for xmin, ymin, xmax, ymax in bboxes:
        rect = patches.Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            linewidth=1.6,
            edgecolor="lime",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)


def plot_saliency_map(
    original_img,
    saliency_map,
    title,
    save_path,
    bboxes: Sequence[tuple[int, int, int, int]] | None = None,
):
    """Visualize the original image, pure heatmap, and the blended

    overlay side by side, perfectly aligned to original image dimensions.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_img)
    _draw_bboxes_on_axis(axes[0], bboxes)
    axes[0].axis("off")
    axes[0].set_title("Original Image")

    orig_width, orig_height = original_img.size

    norm_map = _normalize_heatmap(saliency_map)
    saliency_pil = Image.fromarray((255 * norm_map).astype(np.uint8))
    saliency_resized = saliency_pil.resize(
        (orig_width, orig_height), Image.Resampling.BILINEAR
    )
    saliency_resized_np = np.array(saliency_resized) / 255.0

    im1 = axes[1].imshow(saliency_resized_np, cmap="hot", vmin=0.0, vmax=1.0)
    _draw_bboxes_on_axis(axes[1], bboxes)
    axes[1].axis("off")
    axes[1].set_title("Pure Heatmap")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(original_img)
    im2 = axes[2].imshow(
        saliency_resized_np, cmap="hot", alpha=0.6, vmin=0.0, vmax=1.0
    )
    _draw_bboxes_on_axis(axes[2], bboxes)
    axes[2].axis("off")
    axes[2].set_title(title)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_methods_comparison(
    original_img: Image.Image,
    explanations: dict[str, dict[str, Any]],
    class_name: str,
    class_idx: int,
    save_path: str,
    bboxes: Sequence[tuple[int, int, int, int]] | None = None,
) -> None:
    """Plot original image alongside heatmaps/overlays for all evaluated XAI methods."""
    num_methods = len(explanations)
    fig, axes = plt.subplots(1, num_methods + 1, figsize=(4 * (num_methods + 1), 4.5))

    axes[0].imshow(original_img)
    _draw_bboxes_on_axis(axes[0], bboxes)
    axes[0].set_title(f"Original\n{class_name} ({class_idx})")
    axes[0].axis("off")

    orig_width, orig_height = original_img.size

    for ax, (method_key, info) in zip(axes[1:], explanations.items()):
        norm_map = _normalize_heatmap(info["heatmap"])
        pil_map = Image.fromarray((255 * norm_map).astype(np.uint8))
        resized = np.array(
            pil_map.resize((orig_width, orig_height), Image.Resampling.BILINEAR)
        ) / 255.0

        ax.imshow(original_img)
        ax.imshow(resized, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
        _draw_bboxes_on_axis(ax, bboxes)
        label = METHOD_LABELS.get(method_key, method_key)
        subtitle_parts = []
        if "deletion_auc" in info:
            subtitle_parts.append(f"Del:{info['deletion_auc']:.2f}")
        if "insertion_auc" in info:
            subtitle_parts.append(f"Ins:{info['insertion_auc']:.2f}")
        if info.get("energy_in_bbox") is not None:
            subtitle_parts.append(f"EB:{info['energy_in_bbox']:.2f}")
        if "compute_time_sec" in info:
            subtitle_parts.append(f"{info['compute_time_sec']:.2f}s")
        subtitle = " | ".join(subtitle_parts)
        ax.set_title(f"{label}\n{subtitle}" if subtitle else label, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
