"""
This module extends the original 3D Gaussian Splatting training script by
adding a learnable global scale parameter for the ground‑truth opacity values.

The scale parameter is introduced to modulate the dense volume values used
for opacity regularisation.  It is initialised as a torch.nn.Parameter and
updated during training using a simple gradient descent step.  All ground
truth opacities sampled from the precomputed density volume are multiplied
by this scale before computing the loss, and the gradient of the loss with
respect to the scale is computed alongside the gradients for the Gaussian
centres and opacities.  The training loop then applies both the manual
Gaussian gradients and the scale gradient.
"""

import os
from typing import Tuple
import time
import sys
import json
from pathlib import Path
from random import randint
import numpy as np
import torch
from tqdm import tqdm
import uuid

import taichi as ti
import matplotlib.pyplot as plt
from datetime import datetime

from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from compute_transmittance import render_transmittance

def compute_transparency_map(viewpoint_cam, gaussians):
    """Compute a per‑pixel transmittance map for a given camera and Gaussian model.

    Parameters
    ----------
    viewpoint_cam : Camera
        The current camera containing world‐to‐view transform and FOV parameters.
    gaussians : GaussianModel
        The Gaussian model providing positions, raw opacities, scales and rotations.

    Returns
    -------
    trans_map : torch.Tensor
        A tensor of shape ``(H, W)`` containing per‐pixel transmittance values in
        the range [0, 1], where 1 means fully transparent and 0 means fully
        opaque.
    """
    # Retrieve Gaussian parameters. We detach them to avoid interfering with
    # autograd in the training loop. ``gaussians._opacity`` stores the raw
    # parameters before the sigmoid activation.
    pos = gaussians.get_xyz.detach()           # (N, 3)
    opacity_raw = gaussians._opacity.detach()  # (N, 1)
    scales = gaussians.get_scaling.detach()    # (N, 3)
    rotations = gaussians.get_rotation.detach()  # (N, 4)

    # View transformation: a 4×4 world→camera matrix. Convert to the same
    # device/dtype as the Gaussian data.
    viewmatrix = viewpoint_cam.world_view_transform
    viewmatrix = viewmatrix.to(device=pos.device, dtype=pos.dtype)

    # FOV values in radians. Many camera classes store them directly.
    FoVx = float(viewpoint_cam.FoVx)
    FoVy = float(viewpoint_cam.FoVy)

    # Derive image dimensions from the original image on the camera.
    original_img = viewpoint_cam.original_image
    H, W = original_img.shape[-2], original_img.shape[-1]

    # Extract near/far from the viewpoint_cam or set defaults
    near = viewpoint_cam.near if hasattr(viewpoint_cam, 'near') else 2e-3
    far = viewpoint_cam.far if hasattr(viewpoint_cam, 'far') else 100.0

    # Extract other parameters like pix_guard, tile_size, chi_square_clip, alpha_max
    pix_guard = getattr(viewpoint_cam, 'pix_guard', 64)
    tile_size = getattr(viewpoint_cam, 'tile_size', 16)
    chi_square_clip = getattr(viewpoint_cam, 'chi_square_clip', 9.21)
    alpha_max = getattr(gaussians, 'alpha_max', 0.99)
    alpha_cutoff = getattr(gaussians, 'alpha_cutoff', 1.0 / 255.0)

    # Compute the transmittance map without tracking gradients.
    with torch.no_grad():
        trans_map = render_transmittance(
            pos=pos,
            opacity_raw=opacity_raw,
            scales=scales,
            rotations=rotations,
            viewmatrix=viewmatrix,
            FoVx=FoVx,
            FoVy=FoVy,
            image_height=int(H),
            image_width=int(W),
            near=near,
            far=far,
            pix_guard=pix_guard,
            tile_size=tile_size,
            chi_square_clip=chi_square_clip,
            alpha_max=alpha_max,
            alpha_cutoff=alpha_cutoff
        )
    return trans_map
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except ImportError:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except ImportError:
    SPARSE_ADAM_AVAILABLE = False

# Disable TF32 to improve determinism across different hardware
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def load_volume_xyz(path: Path) -> np.ndarray:
    """
    Load a PyTorch .pt tensor from disk and return a numpy array shaped (X, Y, Z).

    The file may either contain a raw tensor or a dict wrapping a
    single tensor.  Acceptable shapes are (X, Y, Z) or (X, Y, Z, 1).
    Any singleton channel dimension is stripped.  The returned array
    is always of dtype float64 to avoid precision loss when computing
    coordinates.  This helper mirrors the behaviour of the density
    conversion script used to initialise the Gaussians.
    """
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and len(obj) == 1:
        obj = next(iter(obj.values()))
    if not torch.is_tensor(obj):
        raise TypeError(f"Expected torch Tensor (or dict wrapping one), got: {type(obj)}")

    # Flatten trailing singleton channel if present
    if obj.dim() == 4 and obj.shape[-1] == 1:
        obj = obj.squeeze(-1)

    if obj.dim() != 3:
        raise ValueError(f"Expected 3D volume, got shape: {tuple(obj.shape)}")

    return obj.detach().double().cpu().numpy()


def voxel_to_world_swap_yz_scaled(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    shape_xyz: tuple,
    center: tuple = (0.0, 0.0, 0.0),
    hx: float = 0.25,
    hy: float = 0.5,
    hz: float = 0.25,
    scale_all: float = 1.0,
) -> np.ndarray:
    """
    Map voxel indices into a box in world space by normalizing to [0,1],
    swapping Y and Z, and scaling.  This function is preserved for
    backwards compatibility with the original behaviour used during
    conversion of dense volumes to Gaussian particles.  The long axis
    (original Y dimension) maps to the world Y axis by default.

    Parameters
    ----------
    x, y, z : np.ndarray
        Voxel indices in the (X, Y, Z) order.
    shape_xyz : Tuple[int, int, int]
        Dimensions of the volume (nx, ny, nz).
    center : Tuple[float, float, float], default=(0.0, 0.0, 0.0)
        Desired centre of the box in world space.
    hx, hy, hz : float
        Half extents of the box prior to scaling along world X, Y and Z.
    scale_all : float, default=1.0
        Additional uniform scale applied to all axes after mapping.

    Returns
    -------
    coords : np.ndarray
        Array of shape (N, 3) containing world coordinates.
    """
    nx, ny, nz = shape_xyz
    cx, cy, cz = center

    # normalize voxel centres to [0,1]
    fx = (x.astype(np.float64) + 0.5) / nx
    fy = (y.astype(np.float64) + 0.5) / ny
    fz = (z.astype(np.float64) + 0.5) / nz

    # map to [-1,1] and scale by half extents; swap Y/Z
    wx = cx + (fx * 2.0 - 1.0) * hx
    wy = cy + (fz * 2.0 - 1.0) * hy  # from original z
    wz = cz + (fy * 2.0 - 1.0) * hz  # from original y

    coords = np.stack([wx, wy, wz], axis=1).astype(np.float32)
    # uniform scale around the centre
    c = np.array([[cx, cy, cz]], dtype=np.float32)
    coords = (coords - c) * float(scale_all) + c
    return coords.astype(np.float32)


def voxel_to_world_using_meta(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    shape_xyz: tuple,
    voxel_scale: tuple,
    voxel_matrix: list,
    center: tuple = (0.0, 0.0, 0.0),
    scale_all: float = 1.0,
) -> np.ndarray:
    """
    Convert voxel indices to world coordinates using a scale vector and a
    4×4 affine transformation matrix.  This follows the convention
    adopted by the official 3D Gaussian Splatting implementation
    whereby the voxel grid is first converted into physical units via
    `voxel_scale` and then multiplied by `voxel_matrix` to obtain
    world coordinates.  An optional additional uniform scaling can
    expand or shrink the result about a specified centre.

    Parameters
    ----------
    x, y, z : np.ndarray
        Voxel indices in the (X, Y, Z) order.
    shape_xyz : Tuple[int, int, int]
        Dimensions of the volume (nx, ny, nz).
    voxel_scale : Sequence[float]
        A length‑3 sequence giving the physical extent of the voxel
        grid along X, Y and Z.
    voxel_matrix : Sequence[Sequence[float]]
        A 4×4 homogeneous transform matrix mapping physical voxel
        coordinates to world coordinates.  Only the upper 3×4 portion
        is used here.
    center : Tuple[float, float, float], default=(0,0,0)
        Optional override for the centre of scaling when applying
        `scale_all`.  Typically this is (0,0,0) so scaling happens
        about the origin.
    scale_all : float, default=1.0
        Uniform scaling factor applied to the world coordinates
        relative to `center` after the matrix transformation.

    Returns
    -------
    coords : np.ndarray
        Array of shape (N, 3) containing world coordinates computed
        through the metadata transformation.
    """
    nx, ny, nz = shape_xyz
    # Convert to physical units: offset by 0.5 so that integer indices
    # map to voxel centres rather than edges.
    xs = (x.astype(np.float64) + 0.5) / nx * float(voxel_scale[0])
    ys = (y.astype(np.float64) + 0.5) / ny * float(voxel_scale[1])
    zs = (z.astype(np.float64) + 0.5) / nz * float(voxel_scale[2])

    # Compose into a (3,N) array of positions
    pts = np.stack([xs, ys, zs], axis=0)  # shape (3, N)

    # Extract rotation/scaling and translation from the 4×4 matrix.
    vm = np.asarray(voxel_matrix, dtype=np.float64)
    if vm.shape != (4, 4):
        raise ValueError(f"voxel_matrix must be 4x4, got {vm.shape}")
    R = vm[:3, :3]  # 3×3
    t = vm[:3, 3].reshape(3, 1)  # 3×1

    # Apply linear transform and translation: world = R @ pts + t
    world = (R @ pts) + t
    coords = world.T  # shape (N, 3)

    # Apply optional scaling around the provided centre
    if scale_all != 1.0:
        c = np.array(center, dtype=np.float64).reshape(1, 3)
        coords = (coords - c) * float(scale_all) + c

    return coords.astype(np.float32)


def prepare_output_and_logger(args):
    """
    Prepare the output directory and TensorBoard writer.  If the model_path
    is not specified, a unique path is generated.  A log of the command
    line arguments is written into the output directory.  If TensorBoard
    is available, a writer is created and returned; otherwise None is
    returned.
    """
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss_fn, elapsed, testing_iterations, scene: Scene, render_func, render_args, train_test_exp):
    """
    Log training progress to TensorBoard and periodically evaluate on
    test/train sets.  This function is unchanged from the original
    implementation except for renaming l1_loss to l1_loss_fn to avoid
    shadowing the l1_loss function imported at the top of the file.
    """
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(render_func(viewpoint, scene.gaussians, *render_args)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss_fn(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()


@ti.kernel
def _forward_kernel(
    batch_pts: ti.types.ndarray(dtype=ti.f32, ndim=2),
    centers: ti.types.ndarray(dtype=ti.f32, ndim=2),
    opacities: ti.types.ndarray(dtype=ti.f32, ndim=1),
    pred: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sigma2: ti.f32,
):
    """Accumulate predicted opacity for each query point.

    This kernel corresponds to the forward loop in the original
    implementation.  For every query point ``i`` and gaussian ``j`` it
    computes the squared distance, evaluates the Gaussian weight and
    performs an atomic addition to the prediction array.  Atomic
    operations are necessary because many parallel threads may try to
    update ``pred[i]`` concurrently.

    Parameters
    ----------
    batch_pts : (B, 3) ndarray of float32
        Query points where opacity is accumulated.
    centers : (N, 3) ndarray of float32
        Centre positions of the gaussians.
    opacities : (N,) ndarray of float32
        Activated opacities for each gaussian.
    pred : (B,) ndarray of float32
        Output vector in which the accumulated prediction is stored.
    sigma2 : float32
        Variance (sigma^2) of the gaussian kernel.
    """
    for i in range(batch_pts.shape[0]):
        for j in range(centers.shape[0]):
            # Compute squared distance between query point i and gaussian j
            dx = batch_pts[i, 0] - centers[j, 0]
            dy = batch_pts[i, 1] - centers[j, 1]
            dz = batch_pts[i, 2] - centers[j, 2]
            dist2 = dx * dx + dy * dy + dz * dz
            # Evaluate the gaussian weight
            w = ti.exp(-0.5 * dist2 / sigma2)
            # Atomic add ensures correctness under parallel execution
            ti.atomic_add(pred[i], w * opacities[j])


@ti.kernel
def _backward_kernel(
    batch_pts: ti.types.ndarray(dtype=ti.f32, ndim=2),
    centers: ti.types.ndarray(dtype=ti.f32, ndim=2),
    opacities: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sign: ti.types.ndarray(dtype=ti.f32, ndim=1),
    grad_xyz: ti.types.ndarray(dtype=ti.f32, ndim=2),
    grad_opacity: ti.types.ndarray(dtype=ti.f32, ndim=1),
    sigma2: ti.f32,
    weight: ti.f32,
):
    """Accumulate gradients with respect to centres and opacities.

    This kernel implements the backward pass and corresponds to the
    second loop in the original implementation.  For every pair of
    query point ``i`` and gaussian ``j`` it computes the weight, and
    accumulates contributions to ``grad_opacity[j]`` and
    ``grad_xyz[j]``.  The gradient formula matches the manual
    derivation used in the PyTorch implementation.

    Parameters
    ----------
    batch_pts : (B, 3) ndarray of float32
        Query points.
    centers : (N, 3) ndarray of float32
        Gaussian centres.
    opacities : (N,) ndarray of float32
        Gaussian opacities.
    sign : (B,) ndarray of float32
        Sign of the residual (pred - ground truth) divided by batch
        size.
    grad_xyz : (N, 3) ndarray of float32
        Accumulator for gradients with respect to centre positions.
    grad_opacity : (N,) ndarray of float32
        Accumulator for gradients with respect to opacities.
    sigma2 : float32
        Variance (sigma^2) of the gaussian kernel.
    weight : float32
        Scaling factor applied to the gradients (equivalent to the
        weight argument in the loss function).
    """
    for i in range(batch_pts.shape[0]):
        for j in range(centers.shape[0]):
            # Difference between query point i and gaussian j
            dx = batch_pts[i, 0] - centers[j, 0]
            dy = batch_pts[i, 1] - centers[j, 1]
            dz = batch_pts[i, 2] - centers[j, 2]
            dist2 = dx * dx + dy * dy + dz * dz
            # Gaussian weight
            w = ti.exp(-0.5 * dist2 / sigma2)
            s = sign[i]
            # Gradient w.r.t opacity accumulates sign * weight * gaussian weight
            ti.atomic_add(grad_opacity[j], s * w * weight)
            # Gradient w.r.t centre position accumulates
            # (dx, dy, dz) * weight * opacity[j] * gaussian weight * sign / sigma2
            scale = (w * opacities[j] * s * weight) / sigma2
            ti.atomic_add(grad_xyz[j, 0], dx * scale)
            ti.atomic_add(grad_xyz[j, 1], dy * scale)
            ti.atomic_add(grad_xyz[j, 2], dz * scale)


def compute_opacity_loss_and_gradients_taichi(
    gaussians,
    batch_pts: torch.Tensor,
    batch_gt: torch.Tensor,
    sigma: float,
    weight: float = 1.0,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the opacity loss and its gradients using Taichi kernels.

    This function mirrors the signature of the original PyTorch
    implementation while internally offloading the heavy nested loops
    onto Taichi kernels.  It supports arbitrary batch sizes and
    numbers of gaussians.  All computations are performed in
    single precision on the CPU via Taichi.  After the forward and
    backward kernels finish, the results are transferred back to
    PyTorch tensors located on the same device as the input
    ``batch_pts``.

    A learnable global scale parameter can be passed via the ``scale``
    argument.  The ground‑truth opacities ``batch_gt`` are multiplied by
    this value before computing the loss and gradients.  The gradient
    of the loss with respect to ``scale`` is also computed and returned.

    Parameters
    ----------
    gaussians : object with ``get_xyz`` and ``get_opacity`` attributes
        Source of gaussian centre positions and opacities.  Both
        attributes should return tensors without gradient tracking.
    batch_pts : (B, 3) torch.Tensor
        Query points.  Must be on a device supported by PyTorch
        (CPU or GPU) and have ``dtype`` of float32 or float64.  The
        tensor is converted to CPU and cast to float32 for Taichi.
    batch_gt : (B,) torch.Tensor
        Ground truth opacities for each query point.
    sigma : float
        Standard deviation of the gaussian kernels.  ``sigma2 = sigma**2``
        is used internally.
    weight : float, optional
        Scalar weight applied to the loss and gradients.
    scale : float, optional
        Global scaling factor applied to ``batch_gt`` before computing
        the loss.  The gradient of the loss with respect to this
        parameter is returned as the fourth element of the output.

    Returns
    -------
    loss_val : torch.Tensor
        Scalar tensor containing the average L1 loss multiplied by
        ``weight``.
    grad_xyz : (N, 3) torch.Tensor
        Gradient of the loss with respect to the gaussian centre
        positions.  Matches the shape of ``centers``.
    grad_opacity_param : (N,) torch.Tensor
        Gradient of the loss with respect to the gaussian opacity
        parameters.  The final gradient incorporates the
        sigmoid‑like derivative ``act_opacity * (1 - act_opacity)``.
    grad_scale : torch.Tensor
        Scalar gradient of the loss with respect to the scale parameter.
    """

    device = batch_pts.device

    # Retrieve centre positions and activated opacities without gradient tracking
    centers_torch: torch.Tensor = gaussians.get_xyz.detach()
    opacities_torch: torch.Tensor = gaussians.get_opacity.detach()

    if opacities_torch.ndim == 2 and opacities_torch.shape[1] == 1:
        opacities_torch = opacities_torch.squeeze(-1)

    # Determine sizes
    num_gauss = centers_torch.shape[0]
    B = batch_pts.shape[0]
    sigma2 = float(sigma) ** 2

    # Allocate prediction vector and gradient accumulators on the CPU
    # Convert all inputs to float32 numpy arrays because Taichi currently
    # only supports float32 for ndarray kernels.  Even if the input
    # tensors reside on the GPU, we copy them to the host for kernel
    # execution.  The outputs will be moved back to the original device
    # automatically via PyTorch.
    centers_np = centers_torch.cpu().numpy().astype('float32')
    opacities_np = opacities_torch.cpu().numpy().astype('float32')
    batch_pts_np = batch_pts.detach().cpu().numpy().astype('float32')

    # Allocate Taichi ndarrays
    ti_centers = ti.ndarray(dtype=ti.f32, shape=(num_gauss, 3))
    ti_opacities = ti.ndarray(dtype=ti.f32, shape=(num_gauss,))
    ti_batch_pts = ti.ndarray(dtype=ti.f32, shape=(B, 3))
    ti_pred = ti.ndarray(dtype=ti.f32, shape=(B,))
    ti_grad_xyz = ti.ndarray(dtype=ti.f32, shape=(num_gauss, 3))
    ti_grad_opacity = ti.ndarray(dtype=ti.f32, shape=(num_gauss,))
    ti_sign = ti.ndarray(dtype=ti.f32, shape=(B,))

    # Populate Taichi arrays from numpy
    ti_centers.from_numpy(centers_np)
    ti_opacities.from_numpy(opacities_np)
    ti_batch_pts.from_numpy(batch_pts_np)
    # Zero the outputs before accumulation
    ti_pred.fill(0.0)
    ti_grad_xyz.fill(0.0)
    ti_grad_opacity.fill(0.0)

    # Forward pass: accumulate predicted opacity for each query point
    _forward_kernel(ti_batch_pts, ti_centers, ti_opacities, ti_pred, sigma2)

    # Convert prediction back to torch tensor on the original device
    pred = torch.from_numpy(ti_pred.to_numpy()).to(device=device)

    # Compute L1 loss and sign for gradient in PyTorch
    # Apply the global scale to the ground truth opacities
    scaled_gt = batch_gt * scale
    diff_pred = pred - scaled_gt
    loss_val = torch.mean(torch.abs(diff_pred)) * weight
    # sign is shape (B,); each element is ±1 or 0, divided by batch size B
    sign_torch = torch.sign(diff_pred) / float(B)

    # Compute gradient w.r.t. the scale parameter: derivative of
    # weight * mean(|pred - scale * gt|) = -weight * sum(sign_torch * gt)
    grad_scale = -weight * torch.sum(sign_torch * batch_gt)

    # Populate sign array for the backward kernel
    ti_sign.from_numpy(sign_torch.detach().cpu().numpy().astype('float32'))

    # Backward pass: accumulate gradients
    _backward_kernel(
        ti_batch_pts,
        ti_centers,
        ti_opacities,
        ti_sign,
        ti_grad_xyz,
        ti_grad_opacity,
        sigma2,
        float(weight),
    )

    # Convert accumulated gradients back to torch tensors
    grad_xyz_torch = torch.from_numpy(ti_grad_xyz.to_numpy()).to(device=device)
    grad_opacity_torch = torch.from_numpy(ti_grad_opacity.to_numpy()).to(device=device)

    # The gradient with respect to the opacity parameter accounts for the
    # derivative of the activation function.  If ``get_opacity``
    # returns activated values (e.g. after a sigmoid), then the
    # parameter gradient is scaled by ``act_opacity * (1 - act_opacity)``.
    act_opacity = gaussians.get_opacity.detach()
    if act_opacity.ndim == 2 and act_opacity.shape[1] == 1:
        act_opacity = act_opacity.squeeze(-1)
    act_opacity = act_opacity.to(device=device)
    grad_opacity_param = grad_opacity_torch * (act_opacity * (1.0 - act_opacity))

    return loss_val, grad_xyz_torch, grad_opacity_param, grad_scale


def compute_opacity_loss_and_gradients(
    gaussians,
    batch_pts: torch.Tensor,
    batch_gt: torch.Tensor,
    sigma: float,
    weight: float = 1.0,
    chunk_size: int = 2048,
    scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute opacity loss and manual gradients for a batch.

    This function is a CPU implementation of the opacity loss and gradient
    computation and mirrors ``compute_opacity_loss_and_gradients_taichi``.
    The ground truth opacities ``batch_gt`` are multiplied by ``scale``
    before computing the loss.  The gradient with respect to the scale
    parameter is also returned.
    """
    device = batch_pts.device

    # Record start time for profiling (optional)
    start_time = time.time()

    # Retrieve centre positions and activated opacities without gradient tracking
    centers = gaussians.get_xyz.detach()  # (N, 3)
    opacities = gaussians.get_opacity.detach()

    if opacities.ndim == 2 and opacities.shape[1] == 1:
        opacities = opacities.squeeze(-1)  # (N,)
    num_gauss = centers.shape[0]
    B = batch_pts.shape[0]
    sigma2 = sigma ** 2

    # Allocate prediction vector and gradient accumulators
    pred = torch.zeros((B,), device=device, dtype=torch.float32)
    grad_xyz = torch.zeros_like(centers)
    grad_opacity = torch.zeros_like(opacities)

    # Forward pass: accumulate contributions to pred
    for start in range(0, num_gauss, chunk_size):
        end = min(start + chunk_size, num_gauss)
        c_chunk = centers[start:end]  # (C, 3)
        o_chunk = opacities[start:end]  # (C,)

        diff = batch_pts[:, None, :] - c_chunk[None, :, :]
        dist2 = (diff ** 2).sum(dim=2)
        weights = torch.exp(-0.5 * dist2 / sigma2)  # (B, C)
        contrib = torch.sum(weights * o_chunk[None, :], dim=1)
        pred = pred + contrib

    # Compute L1 loss and sign for gradient
    scaled_gt = batch_gt * scale
    diff_pred = pred - scaled_gt
    loss_val = torch.mean(torch.abs(diff_pred)) * weight
    sign = torch.sign(diff_pred) / float(B)

    # Gradient with respect to scale
    grad_scale = -weight * torch.sum(sign * batch_gt)

    # Backward pass: accumulate gradients in chunks
    for start in range(0, num_gauss, chunk_size):
        end = min(start + chunk_size, num_gauss)
        c_chunk = centers[start:end]  # (C, 3)
        o_chunk = opacities[start:end]  # (C,)

        diff = batch_pts[:, None, :] - c_chunk[None, :, :]
        dist2 = (diff ** 2).sum(dim=2)
        weights = torch.exp(-0.5 * dist2 / sigma2)  # (B, C)

        grad_op_chunk = (sign[:, None] * weights).sum(dim=0)  # (C,)
        grad_opacity[start:end] += grad_op_chunk * weight

        w_chunk = weights * o_chunk[None, :]  # (B, C)
        grad_c = (
            (batch_pts[:, None, :] - c_chunk[None, :, :])
            * w_chunk[:, :, None]
            * sign[:, None, None]
        ) / sigma2
        grad_c_sum = grad_c.sum(dim=0)  # (C, 3)
        grad_xyz[start:end] += grad_c_sum * weight

    # Convert gradients for opacities back to parameter space if needed
    act_opacity = gaussians.get_opacity.detach()
    if act_opacity.ndim == 2 and act_opacity.shape[1] == 1:
        act_opacity = act_opacity.squeeze(-1)
    grad_opacity_param = grad_opacity * (act_opacity * (1.0 - act_opacity))

    return loss_val, grad_xyz, grad_opacity_param, grad_scale


def apply_manual_opacity_gradients(
    gaussians,
    grad_xyz: torch.Tensor,
    grad_opacity_param: torch.Tensor,
    scale: float = 1.0,
):
    """Assign manually computed gradients to GaussianModel parameters.

    This helper function checks whether the underlying gradient buffers are
    ``None`` (because no other losses have contributed to them yet) and
    accumulates the manual gradients.  It assumes that ``gaussians._xyz``
    and ``gaussians._opacity`` are instances of ``nn.Parameter``.

    Args:
        gaussians: The GaussianModel instance whose parameters will be
            updated.
        grad_xyz: Gradient tensor matching the shape of ``gaussians._xyz``.
        grad_opacity_param: Gradient tensor matching the shape of
            ``gaussians._opacity.squeeze(-1)``.
        scale: Optional factor by which to multiply the gradients before
            accumulation (useful if you want to incorporate the opacity
            weight outside of ``compute_opacity_loss_and_gradients``).
    """
    # Assign gradient for _xyz
    if gaussians._xyz.grad is None:
        gaussians._xyz.grad = grad_xyz.clone() * scale
    else:
        gaussians._xyz.grad = gaussians._xyz.grad + grad_xyz * scale
    # Assign gradient for _opacity (note shape handling for possible extra dim)
    if gaussians._opacity.grad is None:
        # Ensure ``grad_opacity_param`` matches ``_opacity`` shape
        if gaussians._opacity.ndim == 2 and gaussians._opacity.shape[1] == 1:
            gaussians._opacity.grad = grad_opacity_param[:, None] * scale
        else:
            gaussians._opacity.grad = grad_opacity_param * scale
    else:
        if gaussians._opacity.ndim == 2 and gaussians._opacity.shape[1] == 1:
            gaussians._opacity.grad = gaussians._opacity.grad + grad_opacity_param[:, None] * scale
        else:
            gaussians._opacity.grad = gaussians._opacity.grad + grad_opacity_param * scale


def compute_opacity_loss(
    gaussians: GaussianModel,
    batch_pts: torch.Tensor,
    batch_gt: torch.Tensor,
    sigma: float,
    chunk_size: int = 2048,
    scale: float = 1.0,
) -> torch.Tensor:
    device = batch_pts.device
    centers = gaussians.get_xyz          # (N, 3)
    opacities = gaussians.get_opacity    # (N,) or (N,1)
    num_gauss = centers.shape[0]
    B = batch_pts.shape[0]

    sigma2 = sigma ** 2
    pred = torch.zeros((B,), device=device, dtype=torch.float32)

    for start in range(0, num_gauss, chunk_size):
        end = min(start + chunk_size, num_gauss)
        c_chunk = centers[start:end]  # (C, 3)
        o_chunk = opacities[start:end]
        if o_chunk.ndim == 2 and o_chunk.shape[1] == 1:
            o_chunk = o_chunk.squeeze(-1)  # (C,)

        diff = batch_pts[:, None, :] - c_chunk[None, :, :]  # (B, C, 3)
        dist2 = (diff ** 2).sum(dim=2)                      # (B, C)
        weights = torch.exp(-0.5 * dist2 / sigma2)          # (B, C)
        contrib = torch.sum(weights * o_chunk[None, :], dim=1)  # (B,)
        pred = pred + contrib

    # Apply scale to ground truth
    scaled_gt = batch_gt * scale
    return torch.mean(torch.abs(pred - scaled_gt))


def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, args):
    """
    Main optimisation loop for training the Gaussian model.  This function
    closely follows the original implementation but adds an additional
    opacity L1 loss computed against a precomputed dense volume.  The
    additional arguments needed to configure the opacity loss are passed
    through the `args` namespace.  If the opacity loss weight is zero or
    no volume is provided, the extra loss is skipped entirely.

    A learnable global scale parameter ``opacity_gt_scale`` is introduced
    and updated via a simple SGD step using the ``opacity_gt_scale_lr``
    learning rate.  This parameter multiplies all ground truth density
    samples when computing the opacity loss.  The gradient of the loss
    with respect to this parameter is accumulated across all mini‑batches
    sampled from the dense volume.
    """

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(
            "Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel]."
        )

    # Prepare TensorBoard and output directory
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    else:
        first_iter = 0

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    # ----------------------------------------------------------------------
    # Opacity loss precomputation
    # ----------------------------------------------------------------------
    opacity_enabled = False
    opacity_grid_world = None
    opacity_grid_vals = None
    opacity_rng = None
    opacity_max_val = 1.0
    nx = ny = nz = 0
    if args.opacity_loss_weight is not None and args.opacity_loss_weight > 0.0 and args.opacity_loss_volume:
        # Load the dense volume
        try:
            volume = load_volume_xyz(Path(args.opacity_loss_volume))
        except Exception as e:
            raise RuntimeError(f"Failed to load opacity volume {args.opacity_loss_volume}: {e}")
        nx, ny, nz = volume.shape
        # Flatten ground truth density values
        grid_vals = volume.ravel().astype(np.float32)
        # Normalise to [0,1] to make optimisation more stable
        max_val = float(np.max(grid_vals))
        if max_val > 1e-8:
            grid_vals_norm = grid_vals / max_val
        else:
            grid_vals_norm = grid_vals
        opacity_max_val = max_val
        # Generate voxel index grids
        grid_x, grid_y, grid_z = np.meshgrid(
            np.arange(nx, dtype=np.int32),
            np.arange(ny, dtype=np.int32),
            np.arange(nz, dtype=np.int32),
            indexing="ij",
        )
        grid_x = grid_x.ravel()
        grid_y = grid_y.ravel()
        grid_z = grid_z.ravel()
        # Map voxel centres to world coordinates using either metadata or legacy mapping
        if args.opacity_loss_meta:
            # Load metadata from JSON
            with open(args.opacity_loss_meta, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            if 'voxel_scale' not in meta or 'voxel_matrix' not in meta:
                raise KeyError("Metadata file must contain 'voxel_scale' and 'voxel_matrix' keys.")
            voxel_scale = meta['voxel_scale']
            voxel_matrix = meta['voxel_matrix']
            # Validate shapes
            if len(voxel_scale) != 3:
                raise ValueError("'voxel_scale' must have length 3.")
            if len(voxel_matrix) != 4 or any(len(row) != 4 for row in voxel_matrix):
                raise ValueError("'voxel_matrix' must be a 4x4 list of lists.")
            coords = voxel_to_world_using_meta(
                grid_x,
                grid_y,
                grid_z,
                shape_xyz=(nx, ny, nz),
                voxel_scale=voxel_scale,
                voxel_matrix=voxel_matrix,
                center=tuple(args.opacity_loss_center),
                scale_all=args.opacity_loss_scale_all,
            )
        else:
            coords = voxel_to_world_swap_yz_scaled(
                grid_x,
                grid_y,
                grid_z,
                shape_xyz=(nx, ny, nz),
                center=tuple(args.opacity_loss_center),
                hx=args.opacity_loss_hx,
                hy=args.opacity_loss_hy,
                hz=args.opacity_loss_hz,
                scale_all=args.opacity_loss_scale_all,
            )
        opacity_grid_world = coords.astype(np.float32)
        opacity_grid_vals = grid_vals_norm.astype(np.float32)
        opacity_rng = np.random.default_rng(args.opacity_loss_seed)
        opacity_enabled = True
        print(f"[opacity] Loaded volume {args.opacity_loss_volume} with shape {volume.shape} for opacity loss.")

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    ti.init(arch=ti.cuda)

    # ----------------------------------------------------------------------
    # Initialise the learnable global scale parameter for opacity GT
    # ----------------------------------------------------------------------
    # The scale parameter is defined on the same device as the gaussians
    device = gaussians.get_xyz.device
    opacity_gt_scale = torch.nn.Parameter(
        torch.tensor(args.opacity_gt_scale_init, dtype=torch.float32, device=device)
    )
    # Define a simple SGD optimizer for the scale parameter
    scale_optimizer = torch.optim.SGD([opacity_gt_scale], lr=args.opacity_gt_scale_lr)

    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifier = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifier, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 iterations we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        _ = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)
        image = render_pkg["render"]

        if iteration % 20 == 0 :
            trans_map = compute_transparency_map(viewpoint_cam, gaussians)

            print("transmittance shape:", trans_map.shape)
            print("minmax:", trans_map.max().item(), trans_map.min().item())

            # 1. 转换为 NumPy 数组，并确保形状是 2D (去掉可能存在的 channel 维度)
            trans_map_np = trans_map.cpu().numpy()
            if trans_map_np.ndim == 3:
                trans_map_np = trans_map_np.squeeze(0)

            # 打印统计信息，确认分布情况
            count_less_than_0_999 = np.sum(trans_map_np < 1.00)
            print(f"Number of values less than 1.0: {count_less_than_0_999}")

            # 2. 创建 images 文件夹
            output_folder = 'images'
            os.makedirs(output_folder, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = os.path.join(output_folder, f"trans_map_{timestamp}.png")

            # 3. 直接输出原始 transmittance 图片
            plt.figure(figsize=(10, 8))
            # 直接显示 trans_map_np，0.0(不透明/黑) 到 1.0(全透/白)
            plt.imshow(trans_map_np, cmap='gray', vmin=0.0, vmax=1.0) 

            plt.colorbar(label='Raw Transmittance (1.0=Transparent, 0.0=Opaque)')
            plt.axis('off')

            # 保存为图片
            plt.savefig(file_path, bbox_inches='tight', pad_inches=0, dpi=300)
            plt.close() # 关闭 figure 释放内存

            print(f"Image saved to: {file_path}")


        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # Image reconstruction loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # Anisotropic regularisation
        if args.aniso_loss_weight > 0:
            scales = gaussians.get_scaling  # (N,3) tensor of positive scales
            s_max, _ = torch.max(scales, dim=1)
            s_min, _ = torch.min(scales, dim=1)
            ratio = s_max / (s_min + 1e-6)
            aniso_penalty = torch.relu(ratio - args.aniso_ratio_thresh)
            anisotropic_loss = args.aniso_loss_weight * aniso_penalty.mean()
            loss = loss + anisotropic_loss

        # Depth regularisation
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()
            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0.0

        # ------------------------------------------------------------------
        # Opacity loss computation
        # ------------------------------------------------------------------
        total_opacity_loss = 0.0
        # Accumulators for manual gradients across batches
        grad_xyz_total = torch.zeros_like(gaussians.get_xyz)
        grad_opacity_total = torch.zeros_like(gaussians._opacity.squeeze(-1))
        # Use a zero-dimensional tensor for the scale gradient accumulator so that
        # it matches the shape of the learnable scale parameter.  A 1‑dimensional
        # tensor of length 1 would cause a shape mismatch when assigning to
        # ``opacity_gt_scale.grad``, because the parameter itself is a scalar
        # (zero‑dimensional) tensor.
        grad_scale_total = torch.tensor(0.0, device=gaussians.get_xyz.device)

        if opacity_enabled:
            # We'll iterate over the entire opacity grid in chunks of size batch_size
            M = opacity_grid_world.shape[0]
            batch_size = min(args.opacity_loss_batch_size, M)
            for start_idx in range(0, M, batch_size):
                end_idx = min(start_idx + batch_size, M)
                batch_pts_np = opacity_grid_world[start_idx:end_idx]
                batch_gt_np = opacity_grid_vals[start_idx:end_idx]
                device = gaussians.get_xyz.device
                batch_pts = torch.from_numpy(batch_pts_np).to(device)
                batch_gt = torch.from_numpy(batch_gt_np).to(device)
                # Compute opacity loss and gradients without building a graph
                with torch.no_grad():
                    loss_val, grad_xyz, grad_op_param, grad_scale = compute_opacity_loss_and_gradients_taichi(
                        gaussians=gaussians,
                        batch_pts=batch_pts,
                        batch_gt=batch_gt,
                        sigma=args.opacity_loss_sigma,
                        weight=args.opacity_loss_weight,
                        scale=float(opacity_gt_scale.item()),
                    )
                # Accumulate loss and gradients
                total_opacity_loss += loss_val
                grad_xyz_total += grad_xyz
                grad_opacity_total += grad_op_param
                grad_scale_total += grad_scale

            # Add opacity loss value to total loss so it can be logged or
            # participate in any ancillary metric computation.  Note that
            # the gradient from this loss for the Gaussians is applied
            # manually below.  We divide by the number of mini-batches to
            # avoid over‑scaling the loss since it is summed over batches.
            num_batches = int(np.ceil(opacity_grid_world.shape[0] / float(batch_size)))
            loss = loss + total_opacity_loss / max(num_batches, 1)

        # Apply manual gradients to Gaussian parameters
        apply_manual_opacity_gradients(
            gaussians,
            grad_xyz=grad_xyz_total,
            grad_opacity_param=grad_opacity_total,
            scale=1.0,
        )

        # Backpropagate the remaining losses through autograd
        loss.backward()

        # ------------------------------------------------------------------
        # Update the learnable global scale parameter for GT opacity
        # ------------------------------------------------------------------
        if opacity_enabled:
            # Accumulate gradient on the scale parameter
            # Accumulate the gradient on the learnable scale parameter.  Use a
            # scalar (0‑D) tensor for the gradient to match the parameter's
            # dimensionality.  Avoid shape mismatches that would occur if
            # ``grad_scale_total`` were 1‑D.
            if opacity_gt_scale.grad is None:
                opacity_gt_scale.grad = grad_scale_total.clone()
            else:
                opacity_gt_scale.grad = opacity_gt_scale.grad + grad_scale_total
            # Step the scale optimizer and zero the gradient
            scale_optimizer.step()
            scale_optimizer.zero_grad(set_to_none=True)

        iter_end.record()

        with torch.no_grad():
            # Progress bar update
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save checkpoints
            training_report(
                tb_writer,
                iteration,
                Ll1,
                loss,
                l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                render,
                (pipe, background, 1.0, SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp),
                dataset.train_test_exp,
            )
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
                if opacity_enabled:
                    print(f"[ITER {iteration}] Saving predicted opacity volume")
                    with torch.no_grad():
                        centers = gaussians.get_xyz
                        opacities = gaussians.get_opacity
                        if opacities.ndim == 2:
                            opacities = opacities.squeeze(-1)
                        device = centers.device
                        sigma = args.opacity_loss_sigma
                        total_points = opacity_grid_world.shape[0]
                        predictions_flat = np.zeros(total_points, dtype=np.float32)
                        point_chunk_size = 100000
                        g_chunk_size = args.opacity_loss_chunk_size
                        for p_start in range(0, total_points, point_chunk_size):
                            p_end = min(p_start + point_chunk_size, total_points)
                            pts_chunk = torch.from_numpy(opacity_grid_world[p_start:p_end]).to(device)
                            B = pts_chunk.shape[0]
                            pred_chunk = torch.zeros(B, device=device)
                            for g_start in range(0, centers.shape[0], g_chunk_size):
                                g_end = min(g_start + g_chunk_size, centers.shape[0])
                                c_chunk = centers[g_start:g_end]
                                o_chunk = opacities[g_start:g_end]
                                diff = pts_chunk[:, None, :] - c_chunk[None, :, :]
                                dist2 = (diff ** 2).sum(dim=2)
                                weights = torch.exp(-0.5 * dist2 / (sigma * sigma))
                                pred_chunk += (weights * o_chunk[None, :]).sum(dim=1)
                            predictions_flat[p_start:p_end] = pred_chunk.cpu().numpy()
                        if opacity_max_val > 1e-8:
                            predictions_flat = predictions_flat * opacity_max_val
                        predicted_volume = torch.from_numpy(predictions_flat.reshape((nx, ny, nz)))
                        torch.save(predicted_volume, os.path.join(scene.model_path, f"opacity_pred_{iteration}.pt"))

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                        radii,
                    )
                if iteration % opt.opacity_reset_interval == 0 or (
                    dataset.white_background and iteration == opt.densify_from_iter
                ):
                    gaussians.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none=True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + f"/chkpnt{iteration}.pth")


def main():
    """
    Parse command line arguments and launch the training loop.  Additional
    parameters controlling the opacity loss are introduced here.  If no
    opacity volume is provided or the weight is zero, the training reduces
    to the original behaviour.

    Two extra arguments are added to control the learnable scale parameter
    ``opacity_gt_scale``: ``--opacity_gt_scale_init`` to specify its
    initial value and ``--opacity_gt_scale_lr`` to set the learning rate
    used when updating it.
    """
    parser = ArgumentParser(description="Training script with optional opacity loss and learnable scale")
    # Standard parameter groups
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    # Existing training arguments
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[100, 200, 500, 1000, 7000, 30000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[100, 200, 500, 1000, 7000, 30000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument('--aniso_loss_weight', type=float, default=0.0)
    parser.add_argument('--aniso_ratio_thresh', type=float, default=3.0)

    # ----------------------------------------------------------------------
    # Additional arguments for opacity regularisation
    # ----------------------------------------------------------------------
    parser.add_argument('--opacity_loss_volume', type=str, default=None,
                        help='Path to a .pt file containing the dense volume whose opacity will serve as ground truth for regularisation.')
    parser.add_argument('--opacity_loss_meta', type=str, default=None,
                        help='Optional path to a JSON metadata file containing voxel_scale and voxel_matrix used to map the volume to world coordinates.')
    parser.add_argument('--opacity_loss_weight', type=float, default=0.0,
                        help='Scalar weight applied to the opacity L1 loss.  Set to zero to disable opacity regularisation.')
    parser.add_argument('--opacity_loss_sigma', type=float, default=0.01,
                        help='Standard deviation of the isotropic Gaussian kernels used when evaluating the opacity loss (in world units).')
    parser.add_argument('--opacity_loss_batch_size', type=int, default=256,
                        help='Number of sample points drawn from the volume on each iteration to compute the opacity loss.  Lower values reduce memory usage.')
    parser.add_argument('--opacity_loss_seed', type=int, default=123,
                        help='Seed for the random number generator used when sampling points for the opacity loss.')
    parser.add_argument('--opacity_loss_center', type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        help='World‑space centre when mapping the volume without metadata.')
    parser.add_argument('--opacity_loss_hx', type=float, default=0.25,
                        help='Half extent along world X when mapping the volume without metadata.')
    parser.add_argument('--opacity_loss_hy', type=float, default=0.5,
                        help='Half extent along world Y when mapping the volume without metadata.')
    parser.add_argument('--opacity_loss_hz', type=float, default=0.25,
                        help='Half extent along world Z when mapping the volume without metadata.')
    parser.add_argument('--opacity_loss_scale_all', type=float, default=1.0,
                        help='Uniform scaling factor applied to the mapped volume.')
    parser.add_argument('--opacity_loss_chunk_size', type=int, default=256,
                        help='Number of gaussians processed at once when evaluating the opacity loss.  Smaller values reduce memory usage.')

    # ----------------------------------------------------------------------
    # Additional arguments for the learnable scale parameter
    # ----------------------------------------------------------------------
    parser.add_argument('--opacity_gt_scale_init', type=float, default=1.0,
                        help='Initial value for the learnable global scale applied to ground truth opacity samples.')
    parser.add_argument('--opacity_gt_scale_lr', type=float, default=1e-3,
                        help='Learning rate used to update the learnable global scale parameter.')

    args = parser.parse_args(sys.argv[1:])

    # Ensure that the final iteration is included in the list of save iterations
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
        args,
    )

    # All done
    print("\nTraining complete.")


if __name__ == "__main__":
    main()