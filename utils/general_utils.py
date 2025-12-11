#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import os
import sys
from datetime import datetime
import numpy as np
import random

import torch.nn as nn
import lpips
import cv2
import yaml
from easydict import EasyDict
from kornia.geometry import rotation_matrix_to_angle_axis
from pytorch3d.io import load_obj
from libyana.meshutils import meshio
from skimage.metrics import structural_similarity as compute_ssim

from torchmetrics import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

_YCB_CLASSES = {
        1: '002_master_chef_can',
        2: '003_cracker_box',
        3: '004_sugar_box',
        4: '005_tomato_soup_can',
        5: '006_mustard_bottle',
        6: '007_tuna_fish_can',
        7: '008_pudding_box',
        8: '009_gelatin_box',
        9: '010_potted_meat_can',
        10: '011_banana',
        11: '019_pitcher_base',
        12: '021_bleach_cleanser',
        13: '024_bowl',
        14: '025_mug',
        15: '035_power_drill',
        16: '036_wood_block',
        17: '037_scissors',
        18: '040_large_marker',
        19: '051_large_clamp',
        20: '052_extra_large_clamp',
        21: '061_foam_brick',
    }


def inverse_sigmoid(x):
    return torch.log(x/(1-x))

def PILtoTorch(pil_image, resolution):
    resized_image_PIL = pil_image.resize(resolution)
    resized_image = torch.from_numpy(np.array(resized_image_PIL)) / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)

def get_expon_lr_func(
    lr_init, lr_final, lr_delay_steps=0, lr_delay_mult=1.0, max_steps=1000000
):
    """
    Copied from Plenoxels

    Continuous learning rate decay function. Adapted from JaxNeRF
    The returned rate is lr_init when step=0 and lr_final when step=max_steps, and
    is log-linearly interpolated elsewhere (equivalent to exponential decay).
    If lr_delay_steps>0 then the learning rate will be scaled by some smooth
    function of lr_delay_mult, such that the initial learning rate is
    lr_init*lr_delay_mult at the beginning of optimization but will be eased back
    to the normal learning rate when steps>lr_delay_steps.
    :param conf: config subtree 'lr' or similar
    :param max_steps: int, the number of steps during optimization.
    :return HoF which takes step as input
    """

    def helper(step):
        if step < 0 or (lr_init == 0.0 and lr_final == 0.0):
            # Disable this parameter
            return 0.0
        if lr_delay_steps > 0:
            # A kind of reverse cosine decay.
            delay_rate = lr_delay_mult + (1 - lr_delay_mult) * np.sin(
                0.5 * np.pi * np.clip(step / lr_delay_steps, 0, 1)
            )
        else:
            delay_rate = 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)
        return delay_rate * log_lerp

    return helper

def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty

def strip_symmetric(sym):
    return strip_lowerdiag(sym)

def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def rotation_matrix_to_quaternion(rotation_matrix: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    r"""Convert 3x3 rotation matrix to 4d quaternion vector.

    The quaternion vector has components in (w, x, y, z) format.

    Args:
        rotation_matrix: the rotation matrix to convert with shape :math:`(*, 3, 3)`.
        eps: small value to avoid zero division.

    Return:
        the rotation in quaternion with shape :math:`(*, 4)`.

    Example:
        >>> input = tensor([[1., 0., 0.],
        ...                       [0., 1., 0.],
        ...                       [0., 0., 1.]])
        >>> rotation_matrix_to_quaternion(input, eps=torch.finfo(input.dtype).eps)
        tensor([1., 0., 0., 0.])
    """
    if not isinstance(rotation_matrix, torch.Tensor):
        raise TypeError(f"Input type is not a Tensor. Got {type(rotation_matrix)}")

    if not rotation_matrix.shape[-2:] == (3, 3):
        raise ValueError(f"Input size must be a (*, 3, 3) tensor. Got {rotation_matrix.shape}")

    def safe_zero_division(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        eps: float = torch.finfo(numerator.dtype).tiny
        return numerator / torch.clamp(denominator, min=eps)

    rotation_matrix_vec: torch.Tensor = rotation_matrix.reshape(*rotation_matrix.shape[:-2], 9)

    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.chunk(rotation_matrix_vec, chunks=9, dim=-1)

    trace: torch.Tensor = m00 + m11 + m22

    def trace_positive_cond() -> torch.Tensor:
        sq = torch.sqrt(trace + 1.0 + eps) * 2.0  # sq = 4 * qw.
        qw = 0.25 * sq
        qx = safe_zero_division(m21 - m12, sq)
        qy = safe_zero_division(m02 - m20, sq)
        qz = safe_zero_division(m10 - m01, sq)
        return torch.cat((qw, qx, qy, qz), dim=-1)

    def cond_1() -> torch.Tensor:
        sq = torch.sqrt(1.0 + m00 - m11 - m22 + eps) * 2.0  # sq = 4 * qx.
        qw = safe_zero_division(m21 - m12, sq)
        qx = 0.25 * sq
        qy = safe_zero_division(m01 + m10, sq)
        qz = safe_zero_division(m02 + m20, sq)
        return torch.cat((qw, qx, qy, qz), dim=-1)

    def cond_2() -> torch.Tensor:
        sq = torch.sqrt(1.0 + m11 - m00 - m22 + eps) * 2.0  # sq = 4 * qy.
        qw = safe_zero_division(m02 - m20, sq)
        qx = safe_zero_division(m01 + m10, sq)
        qy = 0.25 * sq
        qz = safe_zero_division(m12 + m21, sq)
        return torch.cat((qw, qx, qy, qz), dim=-1)

    def cond_3() -> torch.Tensor:
        sq = torch.sqrt(1.0 + m22 - m00 - m11 + eps) * 2.0  # sq = 4 * qz.
        qw = safe_zero_division(m10 - m01, sq)
        qx = safe_zero_division(m02 + m20, sq)
        qy = safe_zero_division(m12 + m21, sq)
        qz = 0.25 * sq
        return torch.cat((qw, qx, qy, qz), dim=-1)

    where_2 = torch.where(m11 > m22, cond_2(), cond_3())
    where_1 = torch.where((m00 > m11) & (m00 > m22), cond_1(), where_2)

    quaternion: torch.Tensor = torch.where(trace > 0.0, trace_positive_cond(), where_1)
    return quaternion


def quaternion_multiply(r, s):
    r0, r1, r2, r3 = r.unbind(-1)
    s0, s1, s2, s3 = s.unbind(-1)
    t0 = r0 * s0 - r1 * s1 - r2 * s2 - r3 * s3
    t1 = r0 * s1 + r1 * s0 - r2 * s3 + r3 * s2
    t2 = r0 * s2 + r1 * s3 + r2 * s0 - r3 * s1
    t3 = r0 * s3 - r1 * s2 + r2 * s1 + r3 * s0
    t = torch.stack([t0, t1, t2, t3], dim=-1)
    return t

def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=torch.float, device="cuda")
    if r.shape[-1] == 4:
        # quaternion to matrix
        R = build_rotation(r)
    else:
        R = r

    L[:,0,0] = s[:,0]
    L[:,1,1] = s[:,1]
    L[:,2,2] = s[:,2]

    L = R @ L
    return L

def fix_random(seed):
    if seed >= 0:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)

# evaluation metrics
class Evaluator(nn.Module):
    def __init__(self):
        super().__init__()
        self.psnr = PSNR()
        self.ssim = SSIM()
        self.lpips = LPIPS()

    def forward(self, inputs, targets):
        psnr = self.psnr(inputs, targets)
        ssim = self.ssim(inputs, targets)
        lpips_ = self.lpips(inputs, targets)
        return {
            "psnr": psnr,
            "ssim": ssim,
            "lpips": lpips_,
        }

class PSNR(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs, targets, valid_mask=None, reduction='mean'):
        assert reduction in ['mean', 'none']
        value = (inputs - targets) ** 2
        if valid_mask is not None:
            value = value[valid_mask]
        if reduction == 'mean':
            return -10 * torch.log10(torch.mean(value))
        elif reduction == 'none':
            return -10 * torch.log10(torch.mean(value, dim=tuple(range(value.ndim)[1:])))


class SSIM(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs, targets, valid_mask=None, reduction='mean'):
        device = inputs.device
        inputs = inputs.cpu().numpy()
        targets = targets.cpu().numpy()
        if valid_mask is not None:
            valid_mask = valid_mask.cpu().numpy()
            x, y, w, h = cv2.boundingRect(valid_mask.astype(np.uint8))
            img_pred = inputs[y:y + h, x:x + w]
            img_gt = targets[y:y + h, x:x + w]
        else:
            img_pred = inputs
            img_gt = targets

        # compute ssim
        ssim = compute_ssim(img_pred, img_gt, channel_axis=0)
        ssim = torch.tensor(ssim, device=device)
        return ssim


class LPIPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn_vgg = lpips.LPIPS(net='vgg').cuda()
        self.loss_fn_vgg.eval()

    def forward(self, inputs, targets, valid_mask=None, reduction='mean'):
        if valid_mask is not None:
            x, y, w, h = cv2.boundingRect(valid_mask.cpu().numpy().astype(np.uint8))
            img_pred = inputs[:, y:y + h, x:x + w]
            img_gt = targets[:, y:y + h, x:x + w]
        else:
            img_pred = inputs
            img_gt = targets

        score = self.loss_fn_vgg(img_pred, img_gt, normalize=True)
        return score.flatten()

class PSEvaluator(nn.Module):
    def __init__(self):
        super().__init__()
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex")
        self.psnr = PeakSignalNoiseRatio(data_range=1)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1)
        self.cuda()
        self.eval()

    def forward(self, rgb, rgb_gt):
        # torchmetrics assumes NCHW format
        rgb = rgb.unsqueeze(0)
        rgb_gt = rgb_gt.unsqueeze(0)

        return {
            "psnr": self.psnr(rgb, rgb_gt),
            "ssim": self.ssim(rgb, rgb_gt),
            "lpips": self.lpips(rgb, rgb_gt),
        }

def points3DToImg(joint_xyz, para):
    joint_uvd = torch.zeros_like(joint_xyz).to(joint_xyz.device)
    joint_uvd[:, :, 0] = (
            joint_xyz[:, :, 0] * para[:, 0].unsqueeze(1) / (joint_xyz[:, :, 2] + 1e-8) + para[:, 2].unsqueeze(
        1))
    joint_uvd[:, :, 1] = (
            joint_xyz[:, :, 1] * para[:, 1].unsqueeze(1) / (joint_xyz[:, :, 2]) + para[:, 3].unsqueeze(
        1))
    joint_uvd[:, :, 2] = joint_xyz[:, :, 2]
    return joint_uvd


def cal_pose_error(camera, body_model):

    # body_gt = body_model(global_orient=camera.hand_param_gt[:, :3],
    #                                       hand_pose=camera.hand_param_gt[:, 3:48], betas=camera.hand_param_gt[:, 48:58],
    #                                       transl=camera.hand_param_gt[:, 58:])
    #
    # Jtr_posed_gt = body_gt['joints'].detach().cpu().numpy()

    Jtr_posed_gt = camera.joints_gt.view(21, 3).detach().cpu().numpy()
    body = body_model(global_orient=camera.hand_param[:, :3],
                             hand_pose=camera.hand_param[:, 3:48], betas=camera.hand_param[:, 48:58],
                             transl=camera.hand_param[:, 58:])

    Jtr_posed = body['joints'].detach().cpu().numpy()[:, [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]]
    #print(np.linalg.norm(Jtr_posed_gt - Jtr_posed, axis=-1).mean())
    return np.linalg.norm(Jtr_posed_gt - Jtr_posed, axis=-1).mean()


def relative_pose_error(camera):
    # angle error between 2 vectors
    R, t, R_gt, t_gt, = rotation_matrix_to_angle_axis(camera.obj_rots).detach().cpu().numpy(), camera.obj_trans.detach().cpu().numpy(),\
                        rotation_matrix_to_angle_axis(camera.obj_rots_gt).detach().cpu().numpy(), camera.obj_trans_gt.detach().cpu().numpy()
    t_err = np.linalg.norm(t.reshape(-1,3) - t_gt.reshape(-1,3), axis=-1)
    return t_err

def compute_obj_metrics_ycb(obj_rot_gt,obj_trans_gt,obj_rot,obj_trans,obj_label):
    templates = prepare_model_template(
        obj_root='/home/cyc/pycharm/lxy/HOISDF/dataset/DexYCB/simple_models/')

    template_meshes = torch.stack(
        [templates[_YCB_CLASSES[int(obj_label)]]["verts"].clone().detach()]
    ).cuda()
    sample_nums = 1

    target_meshes = (
            torch.bmm(
                template_meshes,
                obj_rot_gt.cuda().view(sample_nums, 3, 3).permute(0, 2, 1),
            )
            + obj_trans_gt.view(sample_nums, 1, 3).cuda()
    )
    pred_meshes = (
            torch.bmm(
                template_meshes,
                obj_rot.view(sample_nums, 3, 3).cuda().permute(0, 2, 1).float(),
            )
            + obj_trans.view(sample_nums, 1, 3).cuda().float()
    )



    B, N, _ = pred_meshes.shape
    add_gt = target_meshes.unsqueeze(1).repeat(1, N, 1, 1)
    add_pred = pred_meshes.unsqueeze(2).repeat(1, 1, N, 1)
    dis = torch.norm(add_gt - add_pred, dim=-1)
    add_bias = torch.mean(torch.min(dis, dim=2)[0], dim=1)
    add_bias = add_bias.detach().cpu()

    corner_indexes = torch.tensor(
        [[0, 1, 0, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 0, 1], [0, 0, 0, 1, 0, 1, 1, 1]]
    ).cuda()
    target_mm = torch.stack(
        [torch.min(target_meshes, dim=1)[0], torch.max(target_meshes, dim=1)[0]], dim=2
    )
    target_bboxes = torch.stack(
        [
            target_mm[:, 0, corner_indexes[0]],
            target_mm[:, 1, corner_indexes[1]],
            target_mm[:, 2, corner_indexes[2]],
        ],
        dim=2,
    )
    pred_mm = torch.stack(
        [torch.min(pred_meshes, dim=1)[0], torch.max(pred_meshes, dim=1)[0]], dim=2
    )
    pred_bboxes = torch.stack(
        [
            pred_mm[:, 0, corner_indexes[0]],
            pred_mm[:, 1, corner_indexes[1]],
            pred_mm[:, 2, corner_indexes[2]],
        ],
        dim=2,
    )

    MCE_error = (
        (pred_bboxes - target_bboxes.float()).norm(2, -1).mean(-1).detach().cpu()
    )

    return add_bias, MCE_error


def prepare_model_template(obj_root):
    templates = {}  # faces order depends on the os.listdir


    for obj in sorted(os.listdir(obj_root)):
        path = os.path.join(obj_root, obj, "textured_simple_2000.obj")

        with open(path) as m_f:
            mesh = meshio.fast_load_obj(m_f)[0]
            if mesh["vertices"].shape[0] != 1000 or "meshlab" in obj_root:
                verts, faces, aux = load_obj(path)
                assert verts.shape[0] == 1000
                templates[obj] = {
                        "verts": verts,
                        "face": faces.verts_idx.long(),
                    }

            else:
                templates[obj] = {
                        "verts": torch.Tensor(mesh["vertices"]),
                        "face": torch.Tensor(mesh["faces"]).long(),
                    }

    return templates

def get_jtr(body):
    Jtrs = body['Jtr_a_pose']

    v_shaped = body['v_shaped']
    v_shaped = v_shaped.detach()

    center = torch.mean(v_shaped, dim=1).unsqueeze(1)
    minimal_shape_centered = v_shaped - center
    cano_max = minimal_shape_centered.max()
    cano_min = minimal_shape_centered.min()
    padding = (cano_max - cano_min) * 0.05

    # compute pose condition
    Jtrs = Jtrs - center
    Jtrs = (Jtrs - cano_min + padding) / (cano_max - cano_min) / 1.1
    Jtrs -= 0.5
    Jtrs *= 2.
    Jtrs = Jtrs.contiguous()
    return Jtrs


def merge_new_config(config, new_config):
    for key, val in new_config.items():
        if not isinstance(val, dict):
            if key == '_base_':
                with open(new_config['_base_'], 'r') as f:
                    try:
                        val = yaml.load(f, Loader=yaml.FullLoader)
                    except:
                        val = yaml.load(f)
                config[key] = EasyDict()
                merge_new_config(config[key], val)
            else:
                config[key] = val
                continue
        if key not in config:
            config[key] = EasyDict()
        merge_new_config(config[key], val)
    return config


def cfg_from_yaml_file(cfg_file):
    config = EasyDict()
    with open(cfg_file, 'r') as f:
        new_config = yaml.load(f, Loader=yaml.FullLoader)
    merge_new_config(config=config, new_config=new_config)
    return config