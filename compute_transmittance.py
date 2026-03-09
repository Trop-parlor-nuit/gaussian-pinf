"""
This module extends the official 3D Gaussian Splatting implementation with
functionality to compute a per-pixel **transmittance** (or transparency) map
directly in Python. Normal rendering integrates colors and depth along each
ray by alpha compositing; here we accumulate the remaining light energy
after all Gaussian contributions. The returned transmittance values range
from **1.0** (fully transparent) down to **0.0** (completely opaque).

The implementation mirrors the PyTorch-only renderer described in
``papers-in-100-lines``.
"""

import math
from typing import Tuple

import torch


def _quat_to_rotmat(quat: torch.Tensor) -> torch.Tensor:
    """Convert normalized quaternions to rotation matrices."""
    r, x, y, z = quat.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    rx, ry, rz = r * x, r * y, r * z
    rot = torch.empty((quat.size(0), 3, 3), device=quat.device, dtype=quat.dtype)
    rot[:, 0, 0] = 1 - 2 * (yy + zz)
    rot[:, 0, 1] = 2 * (xy - rz)
    rot[:, 0, 2] = 2 * (xz + ry)
    rot[:, 1, 0] = 2 * (xy + rz)
    rot[:, 1, 1] = 1 - 2 * (xx + zz)
    rot[:, 1, 2] = 2 * (yz - rx)
    rot[:, 2, 0] = 2 * (xz - ry)
    rot[:, 2, 1] = 2 * (yz + rx)
    rot[:, 2, 2] = 1 - 2 * (xx + yy)
    return rot


def _compute_sigma(scales: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """Build 3x3 covariance matrices from per-Gaussian scales and quaternions."""
    rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + 1e-9)
    R = _quat_to_rotmat(rotations)
    S2 = (scales ** 2).unsqueeze(-1) * torch.eye(3, device=scales.device, dtype=scales.dtype)
    sigma = R @ S2 @ R.transpose(1, 2)
    return sigma


@torch.no_grad()
def render_transmittance(
    pos: torch.Tensor,
    opacity_raw: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    viewmatrix: torch.Tensor,
    FoVx: float,
    FoVy: float,
    image_height: int,
    image_width: int,
    near: float = 2e-3,
    far: float = 100.0,
    pix_guard: int = 64,
    tile_size: int = 16,
    chi_square_clip: float = 9.21,
    alpha_max: float = 0.99,
    alpha_cutoff: float = 1.0 / 255.0,
) -> torch.Tensor:
    device = pos.device
    dtype = pos.dtype

    ones = torch.ones((pos.shape[0], 1), device=device, dtype=dtype)
    pos_h = torch.cat([pos, ones], dim=1)  # (N, 4)
    # viewmatrix transforms row vectors: p_cam = p_world @ W2C
    pos_cam_h = pos_h @ viewmatrix  
    x_cam = pos_cam_h[:, 0] / (pos_cam_h[:, 3] + 1e-8)
    y_cam = pos_cam_h[:, 1] / (pos_cam_h[:, 3] + 1e-8)
    z_cam = pos_cam_h[:, 2] / (pos_cam_h[:, 3] + 1e-8)

    fx = image_width / (2.0 * math.tan(FoVx * 0.5))
    fy = image_height / (2.0 * math.tan(FoVy * 0.5))
    cx = image_width * 0.5
    cy = image_height * 0.5

    u = fx * (x_cam / z_cam) + cx
    v = fy * (y_cam / z_cam) + cy

    in_guard = (u > -pix_guard) & (u < image_width + pix_guard) & (
        v > -pix_guard
    ) & (v < image_height + pix_guard) & (z_cam > near) & (z_cam < far)

    if in_guard.sum() == 0:
        return torch.ones((image_height, image_width), device=device, dtype=dtype)

    u = u[in_guard]
    v = v[in_guard]
    pos_f = pos[in_guard]
    scales = scales[in_guard]
    rotations = rotations[in_guard]
    opacity = torch.sigmoid(opacity_raw[in_guard]).view(-1)
    z_cam = z_cam[in_guard]

    sigma_world = _compute_sigma(scales, rotations)  # (M,3,3)

    # Correct rotation extraction: viewmatrix is for right-multiplication (p @ V)
    # True rotation matrix for covariance (R * Sigma * R^T) is V[:3,:3].T
    R_mat = viewmatrix[:3, :3].t().unsqueeze(0)  # (1, 3, 3)
    sigma_tmp = R_mat @ sigma_world @ R_mat.transpose(1, 2)

    inv_z = 1.0 / (z_cam + 1e-8)
    inv_z2 = inv_z * inv_z
    J = torch.zeros((u.shape[0], 2, 3), device=device, dtype=dtype)
    J[:, 0, 0] = fx * inv_z
    J[:, 1, 1] = fy * inv_z
    J[:, 0, 2] = -fx * x_cam[in_guard] * inv_z2
    J[:, 1, 2] = -fy * y_cam[in_guard] * inv_z2

    # Project covariance to 2D
    sigma_2d = torch.einsum("bij,bjk,bkl->bil", J, sigma_tmp, J.transpose(1, 2))
    
    # CRITICAL FIX: Add low-pass filter to 2D covariance to avoid singularity / disappearing points
    sigma_2d[:, 0, 0] += 0.3
    sigma_2d[:, 1, 1] += 0.3
    
    sigma_2d = 0.5 * (sigma_2d + sigma_2d.transpose(1, 2))
    
    evals, evecs = torch.linalg.eigh(sigma_2d)
    evals = torch.clamp(evals, min=1e-6, max=1e4)
    sigma_2d = torch.einsum("bij,bj,bkj->bik", evecs, evals, evecs)

    order = torch.argsort(z_cam, descending=False)
    u = u[order]
    v = v[order]
    opacity = opacity[order]
    sigma_2d = sigma_2d[order]
    evals_sorted = evals[order]

    major_variance = evals_sorted[:, 1].clamp_min(1e-12).clamp_max(1e4)
    radius = torch.ceil(3.0 * torch.sqrt(major_variance)).to(torch.int64)

    u_min = torch.floor(u - radius).to(torch.int64)
    u_max = torch.floor(u + radius).to(torch.int64)
    v_min = torch.floor(v - radius).to(torch.int64)
    v_max = torch.floor(v + radius).to(torch.int64)

    on_screen = (u_max >= 0) & (u_min < image_width) & (v_max >= 0) & (v_min < image_height)
    u = u[on_screen]
    v = v[on_screen]
    opacity = opacity[on_screen]
    sigma_2d = sigma_2d[on_screen]
    u_min = u_min[on_screen].clamp(0, image_width - 1)
    u_max = u_max[on_screen].clamp(0, image_width - 1)
    v_min = v_min[on_screen].clamp(0, image_height - 1)
    v_max = v_max[on_screen].clamp(0, image_height - 1)

    M_gauss = u.shape[0]

    T = tile_size
    nb_tiles_u = (image_width + T - 1) // T
    nb_tiles_v = (image_height + T - 1) // T

    u_min_tile = u_min // T
    u_max_tile = u_max // T
    v_min_tile = v_min // T
    v_max_tile = v_max // T

    n_u = u_max_tile - u_min_tile + 1
    n_v = v_max_tile - v_min_tile + 1
    max_u = int(n_u.max().item()) if M_gauss > 0 else 0
    max_v = int(n_v.max().item()) if M_gauss > 0 else 0

    transmittance_image = torch.ones((image_height * image_width), device=device, dtype=dtype)
    
    if M_gauss == 0:
        return transmittance_image.view(image_height, image_width)

    inv_cov = torch.linalg.inv(sigma_2d)
    inv_cov[:, 0, 0] = torch.clamp(inv_cov[:, 0, 0], min=1e-6)
    inv_cov[:, 1, 1] = torch.clamp(inv_cov[:, 1, 1], min=1e-6)

    span_u = torch.arange(max_u, device=device, dtype=torch.int64)
    span_v = torch.arange(max_v, device=device, dtype=torch.int64)
    tile_us = (u_min_tile[:, None, None] + span_u[None, :, None]).expand(M_gauss, max_u, max_v)
    tile_vs = (v_min_tile[:, None, None] + span_v[None, None, :]).expand(M_gauss, max_u, max_v)
    valid_mask = (span_u[None, :, None] < n_u[:, None, None]) & (span_v[None, None, :] < n_v[:, None, None])
    flat_tile_u = tile_us[valid_mask]
    flat_tile_v = tile_vs[valid_mask]

    nb_tiles_per_gauss = n_u * n_v
    gaussian_ids = torch.repeat_interleave(torch.arange(M_gauss, device=device, dtype=torch.int64), nb_tiles_per_gauss)
    flat_tile_id = flat_tile_v * nb_tiles_u + flat_tile_u
    
    M_comp = M_gauss + 1
    comp_keys = flat_tile_id * M_comp + gaussian_ids
    comp_sorted, perm = torch.sort(comp_keys)
    gaussian_ids_sorted = gaussian_ids[perm]
    tile_ids_1d = comp_sorted // M_comp

    unique_tile_ids, counts = torch.unique_consecutive(tile_ids_1d, return_counts=True)
    start_indices = torch.zeros_like(unique_tile_ids)
    start_indices[1:] = torch.cumsum(counts[:-1], dim=0)
    end_indices = start_indices + counts

    for tile_idx, s0, s1 in zip(unique_tile_ids.tolist(), start_indices.tolist(), end_indices.tolist()):
        g_ids = gaussian_ids_sorted[s0:s1]
        tx = tile_idx % nb_tiles_u
        ty = tile_idx // nb_tiles_u
        x0 = tx * T
        y0 = ty * T
        x1 = min((tx + 1) * T, image_width)
        y1 = min((ty + 1) * T, image_height)
        if x0 >= x1 or y0 >= y1:
            continue
            
        # FIX: Generate correct integer pixel coordinates and offset by 0.5 for evaluation
        xs_int = torch.arange(x0, x1, device=device, dtype=torch.int64)
        ys_int = torch.arange(y0, y1, device=device, dtype=torch.int64)
        grid_x, grid_y = torch.meshgrid(xs_int, ys_int, indexing="xy")
        
        pixel_idx_1d = (grid_y.reshape(-1) * image_width + grid_x.reshape(-1))
        
        px_u = grid_x.reshape(-1).to(dtype) + 0.5
        px_v = grid_y.reshape(-1).to(dtype) + 0.5

        u_g = u[g_ids]
        v_g = v[g_ids]
        alpha_g = opacity[g_ids]
        inv_cov_g = inv_cov[g_ids]

        du = px_u.unsqueeze(0) - u_g.unsqueeze(-1)
        dv = px_v.unsqueeze(0) - v_g.unsqueeze(-1)
        A11 = inv_cov_g[:, 0, 0].unsqueeze(-1)
        A12 = inv_cov_g[:, 0, 1].unsqueeze(-1)
        A22 = inv_cov_g[:, 1, 1].unsqueeze(-1)
        q = A11 * du * du + 2.0 * A12 * du * dv + A22 * dv * dv
        
        inside = q <= chi_square_clip
        g_val = torch.exp(-0.5 * torch.clamp(q, max=chi_square_clip))
        g_val = torch.where(inside, g_val, torch.zeros_like(g_val))
        
        alpha_i = (alpha_g.unsqueeze(-1) * g_val).clamp_max(alpha_max)
        alpha_i = torch.where(alpha_i >= alpha_cutoff, alpha_i, torch.zeros_like(alpha_i))
        
        one_minus_alpha = 1.0 - alpha_i  # shape (G, P)
        if one_minus_alpha.shape[0] == 0:
            continue
            
        T_seq = torch.cumprod(one_minus_alpha, dim=0)
        T_final = T_seq[-1]
        
        transmittance_image[pixel_idx_1d] = transmittance_image[pixel_idx_1d] * T_final

    return transmittance_image.view(image_height, image_width)


@torch.no_grad()
def render_color_and_transmittance(
    pos: torch.Tensor,
    opacity_raw: torch.Tensor,
    f_dc: torch.Tensor,
    f_rest: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    viewmatrix: torch.Tensor,
    FoVx: float,
    FoVy: float,
    image_height: int,
    image_width: int,
    near: float = 2e-3,
    far: float = 100.0,
    pix_guard: int = 64,
    tile_size: int = 16,
    chi_square_clip: float = 9.21,
    alpha_max: float = 0.99,
    alpha_cutoff: float = 1.0 / 255.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    
    def evaluate_sh(f_dc, f_rest, points, viewmatrix):
        cam_pos_h = torch.tensor([0.0, 0.0, 0.0, 1.0], device=points.device, dtype=points.dtype)
        cam_pos_world = cam_pos_h @ torch.inverse(viewmatrix)
        cam_pos = cam_pos_world[:3] / cam_pos_world[3]
        view_dir = points - cam_pos.unsqueeze(0)
        view_dir = view_dir / (view_dir.norm(dim=-1, keepdim=True) + 1e-8)
        x, y, z = view_dir[:, 0], view_dir[:, 1], view_dir[:, 2]
        
        SH_C0 = 0.28209479177387814
        SH_C1 = 0.4886025119029199
        SH_C2_0 = 1.0925484305920792
        SH_C2_1 = 0.31539156525252005
        SH_C2_2 = 0.5462742152960396
        SH_C3_0 = 0.5900435899266435
        SH_C3_1 = 2.890611442640554
        SH_C3_2 = 0.4570457994644658
        SH_C3_3 = 0.3731763325901154
        SH_C3_4 = 1.445305721320277
        
        sh = torch.empty((points.shape[0], 16, 3), device=points.device, dtype=points.dtype)
        sh[:, 0] = f_dc
        sh[:, 1:, 0] = f_rest[:, :15]
        sh[:, 1:, 1] = f_rest[:, 15:30]
        sh[:, 1:, 2] = f_rest[:, 30:45]
        
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        Y = torch.stack([
            torch.full_like(x, SH_C0),
            -SH_C1 * y,
            SH_C1 * z,
            -SH_C1 * x,
            SH_C2_0 * xy,
            SH_C2_0 * yz,
            SH_C2_1 * (3 * zz - 1),
            SH_C2_0 * xz,
            SH_C2_2 * (xx - yy),
            SH_C3_0 * y * (3 * xx - yy),
            SH_C3_1 * x * y * z,
            SH_C3_2 * y * (4 * zz - xx - yy),
            SH_C3_3 * z * (2 * zz - 3 * xx - 3 * yy),
            SH_C3_2 * x * (4 * zz - xx - yy),
            SH_C3_4 * z * (xx - yy),
            SH_C3_0 * x * (xx - 3 * yy),
        ], dim=1)
        rgb = torch.sigmoid((sh * Y.unsqueeze(2)).sum(dim=1))
        return rgb

    colors = evaluate_sh(f_dc, f_rest, pos, viewmatrix)

    device = pos.device
    dtype = pos.dtype
    ones = torch.ones((pos.shape[0], 1), device=device, dtype=dtype)
    pos_h = torch.cat([pos, ones], dim=1)
    pos_cam_h = pos_h @ viewmatrix
    x_cam = pos_cam_h[:, 0] / (pos_cam_h[:, 3] + 1e-8)
    y_cam = pos_cam_h[:, 1] / (pos_cam_h[:, 3] + 1e-8)
    z_cam = pos_cam_h[:, 2] / (pos_cam_h[:, 3] + 1e-8)
    fx = image_width / (2.0 * math.tan(FoVx * 0.5))
    fy = image_height / (2.0 * math.tan(FoVy * 0.5))
    cx = image_width * 0.5
    cy = image_height * 0.5
    u = fx * (x_cam / z_cam) + cx
    v = fy * (y_cam / z_cam) + cy
    in_guard = (u > -pix_guard) & (u < image_width + pix_guard) & (
        v > -pix_guard
    ) & (v < image_height + pix_guard) & (z_cam > near) & (z_cam < far)
    
    if in_guard.sum() == 0:
        rgb_img = torch.zeros((image_height, image_width, 3), device=device, dtype=dtype)
        trans_img = torch.ones((image_height, image_width), device=device, dtype=dtype)
        return rgb_img, trans_img
        
    u = u[in_guard]
    v = v[in_guard]
    z_cam = z_cam[in_guard]
    opacity = torch.sigmoid(opacity_raw[in_guard]).view(-1)
    colors = colors[in_guard]
    scales = scales[in_guard]
    rotations = rotations[in_guard]
    
    sigma_world = _compute_sigma(scales, rotations)
    
    # FIX: Use correct right-multiply Rotation Extraction
    R_mat = viewmatrix[:3, :3].t().unsqueeze(0)
    sigma_tmp = R_mat @ sigma_world @ R_mat.transpose(1, 2)
    
    inv_z = 1.0 / (z_cam + 1e-8)
    inv_z2 = inv_z * inv_z
    J = torch.zeros((u.shape[0], 2, 3), device=device, dtype=dtype)
    J[:, 0, 0] = fx * inv_z
    J[:, 1, 1] = fy * inv_z
    J[:, 0, 2] = -fx * x_cam[in_guard] * inv_z2
    J[:, 1, 2] = -fy * y_cam[in_guard] * inv_z2
    
    sigma_2d = torch.einsum("bij,bjk,bkl->bil", J, sigma_tmp, J.transpose(1, 2))
    
    # CRITICAL FIX: Add low-pass filter
    sigma_2d[:, 0, 0] += 0.3
    sigma_2d[:, 1, 1] += 0.3
    
    sigma_2d = 0.5 * (sigma_2d + sigma_2d.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(sigma_2d)
    evals = torch.clamp(evals, min=1e-6, max=1e4)
    sigma_2d = torch.einsum("bij,bj,bkj->bik", evecs, evals, evecs)
    
    order = torch.argsort(z_cam, descending=False)
    u = u[order]
    v = v[order]
    z_cam = z_cam[order]
    opacity = opacity[order]
    colors = colors[order]
    sigma_2d = sigma_2d[order]
    evals_sorted = evals[order]
    major_variance = evals_sorted[:, 1].clamp_min(1e-12).clamp_max(1e4)
    radius = torch.ceil(3.0 * torch.sqrt(major_variance)).to(torch.int64)
    
    u_min = torch.floor(u - radius).to(torch.int64)
    u_max = torch.floor(u + radius).to(torch.int64)
    v_min = torch.floor(v - radius).to(torch.int64)
    v_max = torch.floor(v + radius).to(torch.int64)
    on_screen = (u_max >= 0) & (u_min < image_width) & (v_max >= 0) & (v_min < image_height)
    
    u = u[on_screen]
    v = v[on_screen]
    z_cam = z_cam[on_screen]
    opacity = opacity[on_screen]
    colors = colors[on_screen]
    sigma_2d = sigma_2d[on_screen]
    u_min = u_min[on_screen].clamp(0, image_width - 1)
    u_max = u_max[on_screen].clamp(0, image_width - 1)
    v_min = v_min[on_screen].clamp(0, image_height - 1)
    v_max = v_max[on_screen].clamp(0, image_height - 1)
    
    M_gauss = u.shape[0]
    T = tile_size
    nb_tiles_u = (image_width + T - 1) // T
    nb_tiles_v = (image_height + T - 1) // T
    u_min_tile = u_min // T
    u_max_tile = u_max // T
    v_min_tile = v_min // T
    v_max_tile = v_max // T
    n_u = u_max_tile - u_min_tile + 1
    n_v = v_max_tile - v_min_tile + 1
    max_u = int(n_u.max().item()) if M_gauss > 0 else 0
    max_v = int(n_v.max().item()) if M_gauss > 0 else 0
    
    final_image = torch.zeros((image_height * image_width, 3), device=device, dtype=dtype)
    trans_img = torch.ones((image_height * image_width), device=device, dtype=dtype)
    
    if M_gauss == 0:
        return final_image.view(image_height, image_width, 3), trans_img.view(image_height, image_width)

    inv_cov = torch.linalg.inv(sigma_2d)
    inv_cov[:, 0, 0] = torch.clamp(inv_cov[:, 0, 0], min=1e-6)
    inv_cov[:, 1, 1] = torch.clamp(inv_cov[:, 1, 1], min=1e-6)
    
    span_u = torch.arange(max_u, device=device, dtype=torch.int64)
    span_v = torch.arange(max_v, device=device, dtype=torch.int64)
    tile_us = (u_min_tile[:, None, None] + span_u[None, :, None]).expand(M_gauss, max_u, max_v)
    tile_vs = (v_min_tile[:, None, None] + span_v[None, None, :]).expand(M_gauss, max_u, max_v)
    valid_mask = (span_u[None, :, None] < n_u[:, None, None]) & (span_v[None, None, :] < n_v[:, None, None])
    flat_tile_u = tile_us[valid_mask]
    flat_tile_v = tile_vs[valid_mask]
    nb_tiles_per_gauss = n_u * n_v
    gaussian_ids = torch.repeat_interleave(torch.arange(M_gauss, device=device, dtype=torch.int64), nb_tiles_per_gauss)
    flat_tile_id = flat_tile_v * nb_tiles_u + flat_tile_u
    M_comp = M_gauss + 1
    comp_keys = flat_tile_id * M_comp + gaussian_ids
    comp_sorted, perm = torch.sort(comp_keys)
    gaussian_ids_sorted = gaussian_ids[perm]
    tile_ids_1d = comp_sorted // M_comp
    unique_tile_ids, counts = torch.unique_consecutive(tile_ids_1d, return_counts=True)
    start_indices = torch.zeros_like(unique_tile_ids)
    start_indices[1:] = torch.cumsum(counts[:-1], dim=0)
    end_indices = start_indices + counts
    
    for tile_idx, s0, s1 in zip(unique_tile_ids.tolist(), start_indices.tolist(), end_indices.tolist()):
        g_ids = gaussian_ids_sorted[s0:s1]
        tx = tile_idx % nb_tiles_u
        ty = tile_idx // nb_tiles_u
        x0 = tx * T
        y0 = ty * T
        x1 = min((tx + 1) * T, image_width)
        y1 = min((ty + 1) * T, image_height)
        if x0 >= x1 or y0 >= y1:
            continue
            
        # FIX: Offset pixels by 0.5 to evaluate at pixel centers
        xs_int = torch.arange(x0, x1, device=device, dtype=torch.int64)
        ys_int = torch.arange(y0, y1, device=device, dtype=torch.int64)
        grid_x, grid_y = torch.meshgrid(xs_int, ys_int, indexing="xy")
        pixel_idx_1d = (grid_y.reshape(-1) * image_width + grid_x.reshape(-1))
        px_u = grid_x.reshape(-1).to(dtype) + 0.5
        px_v = grid_y.reshape(-1).to(dtype) + 0.5

        u_g = u[g_ids]
        v_g = v[g_ids]
        alpha_g = opacity[g_ids]
        color_g = colors[g_ids]
        inv_cov_g = inv_cov[g_ids]
        du = px_u.unsqueeze(0) - u_g.unsqueeze(-1)
        dv = px_v.unsqueeze(0) - v_g.unsqueeze(-1)
        A11 = inv_cov_g[:, 0, 0].unsqueeze(-1)
        A12 = inv_cov_g[:, 0, 1].unsqueeze(-1)
        A22 = inv_cov_g[:, 1, 1].unsqueeze(-1)
        q = A11 * du * du + 2.0 * A12 * du * dv + A22 * dv * dv
        
        inside = q <= chi_square_clip
        g_val = torch.exp(-0.5 * torch.clamp(q, max=chi_square_clip))
        g_val = torch.where(inside, g_val, torch.zeros_like(g_val))
        
        alpha_i = (alpha_g.unsqueeze(-1) * g_val).clamp_max(alpha_max)
        alpha_i = torch.where(alpha_i >= alpha_cutoff, alpha_i, torch.zeros_like(alpha_i))
        
        one_minus_alpha = 1.0 - alpha_i
        if one_minus_alpha.shape[0] == 0:
            continue
            
        T_seq = torch.cumprod(one_minus_alpha, dim=0)
        T_final = T_seq[-1]
        T_i = torch.cat([
            torch.ones((1, alpha_i.shape[-1]), device=device, dtype=dtype),
            T_seq[:-1]
        ], dim=0)
        w = alpha_i * T_i
        
        alive = (T_i > 1e-4).float()
        w = w * alive
        final_image[pixel_idx_1d] += (w.unsqueeze(-1) * color_g.unsqueeze(1)).sum(dim=0)
        trans_img[pixel_idx_1d] = trans_img[pixel_idx_1d] * T_final
        
    rgb_img = final_image.view(image_height, image_width, 3).clamp(0.0, 1.0)
    trans_img = trans_img.view(image_height, image_width)
    return rgb_img, trans_img