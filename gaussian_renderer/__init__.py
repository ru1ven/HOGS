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
import itertools

import numpy as np
import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from utils.general_utils import strip_symmetric, build_scaling_rotation, points3DToImg
from utils.graphics_utils import getWorld2View2


def render(data,
           iteration,
           scene,
           pipe,
           bg_color : torch.Tensor,
           scaling_modifier = 1.0,
           override_color = None,
           compute_loss=True,
           return_opacity=False,
           pose_refine=False,
           delay=False,
           white_bg=False,
           save=False,
           render_bg=False

           ):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    pc_hand, pc_obj, loss_reg, colors_precomp, obj_colors_precomp, updated_camera,_ ,_ = \
        scene.convert_gaussians(data, iteration, compute_loss, pose_refine=pose_refine,delay=delay)
    if pose_refine:
        data = updated_camera
    if iteration <= 4 or iteration % 1001 == 0:
        pc_hand.save_ply('output/output_{}.ply'.format(iteration))
        pc_obj.save_ply('output/output_obj_{}.ply'.format(iteration))
    if save:
        pc_hand.save_ply('/home/cyc/pycharm/lxy/3DGS/debug/pcl/pcl_{}_noise_0.ply'.format(int(data.subject_id)))
        pc_obj.save_ply('/home/cyc/pycharm/lxy/3DGS/debug/pcl/pcl_obj_{}_noise_0.ply'.format(int(data.subject_id)))
        print('save')
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points_hand = torch.zeros_like(pc_hand.get_xyz, dtype=pc_hand.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    screenspace_points_obj = torch.zeros_like(pc_obj.get_xyz, dtype=pc_obj.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points_hand.retain_grad()
        screenspace_points_obj.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(data.FoVx * 0.5)
    tanfovy = math.tan(data.FoVy * 0.5)

    kernel_size = 0.0
    subpixel_offset = torch.zeros((int(data.image_height), int(data.image_width), 2),
                                  dtype=torch.float32, device="cuda")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(data.image_height),
        image_width=int(data.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        #kernel_size=kernel_size,
        #subpixel_offset=subpixel_offset,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=data.world_view_transform,
        projmatrix=data.full_proj_transform,
        sh_degree=pc_hand.active_sh_degree,
        campos=data.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc_hand.get_xyz
    npt_hand = means3D.shape[0]
    obj_means3D = pc_obj.get_xyz

    means2D = torch.cat([screenspace_points_hand, screenspace_points_obj], dim=0)

    # obj_means2D = obj_screenspace_point
    opacity = pc_hand.get_opacity
    obj_opacity = pc_obj.get_opacity

    full_means3D = torch.cat([means3D, obj_means3D], dim=0)
    full_opacity = torch.cat([opacity, obj_opacity], dim=0)
    #full_means2D = torch.zeros_like(full_means3D, dtype=full_means3D.dtype, requires_grad=False, device="cuda") + 0
    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = torch.cat([pc_hand.get_covariance(scaling_modifier), pc_obj.get_covariance(scaling_modifier)],dim=0)

    else:
        scales = torch.cat([pc_hand.get_scaling, pc_obj.get_scaling], dim=0)
        rotations = torch.cat([pc_hand.get_rotation, pc_obj.get_rotation], dim=0)

    # full_scales = torch.cat([pc_hand.get_scaling, pc_obj.get_scaling], dim=0)
    # full_rotations = torch.cat([pc_hand.rotation_precomp, pc_obj.rotation_precomp], dim=0)
    # L = build_scaling_rotation(scaling_modifier * full_scales, full_rotations)
    # full_cov3D_precomp = L @ L.transpose(1, 2)
    # full_cov3D_precomp = strip_symmetric(full_cov3D_precomp)
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    if white_bg:
        #print('white_bg')
        colors_hand = torch.cat([colors_precomp,torch.ones(obj_opacity.shape[0], 3, device=opacity.device)], dim=0)
    else:
        colors_hand = torch.cat([colors_precomp,torch.zeros(obj_opacity.shape[0], 3, device=opacity.device)], dim=0)


    rendered_image, radii = rasterizer(
        means3D = full_means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_hand,
        opacities = full_opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    if white_bg:
        colors_obj = torch.cat([torch.ones(opacity.shape[0], 3, device=opacity.device), obj_colors_precomp], dim=0)
    else:
        colors_obj = torch.cat([torch.zeros(opacity.shape[0], 3, device=opacity.device),obj_colors_precomp], dim=0)


    obj_rendered_image, obj_radii = rasterizer(
        means3D=full_means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_obj,
        opacities=full_opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp)
    full_render_image, full_radii = rasterizer(
        means3D = full_means3D,
        means2D = means2D,
        shs = shs,
        opacities = full_opacity,
        scales = scales,
        rotations = rotations,
        colors_precomp = torch.cat([colors_precomp, obj_colors_precomp], dim=0),
        cov3D_precomp = cov3D_precomp
    )

    #print(full_render_image.shape)

    opacity_hand = None
    opacity_obj = None
    opacity_ho = None

    if return_opacity:
        if white_bg:
            mask_color = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
            opacity_raster_settings = GaussianRasterizationSettings(
                image_height=int(data.image_height),
                image_width=int(data.image_width),
                tanfovx=tanfovx,
                tanfovy=tanfovy,
                bg=mask_color,
                scale_modifier=scaling_modifier,
                viewmatrix=data.world_view_transform,
                projmatrix=data.full_proj_transform,
                sh_degree=pc_hand.active_sh_degree,
                campos=data.camera_center,
                prefiltered=False,
                debug=pipe.debug
            )
            rasterizer = GaussianRasterizer(raster_settings=opacity_raster_settings)
        colors_opacity_hand = torch.cat([torch.ones(opacity.shape[0], 3, device=opacity.device),
                                         torch.zeros(obj_opacity.shape[0], 3, device=opacity.device)], dim=0)
        opacity_hand, _ = rasterizer(
            means3D=full_means3D,
            means2D=means2D,
            shs=None,
            colors_precomp=colors_opacity_hand,
            opacities=full_opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp)
        opacity_hand = opacity_hand[:1]

        colors_opacity_obj = torch.cat([torch.zeros(opacity.shape[0], 3, device=opacity.device),
                                        torch.ones(obj_opacity.shape[0], 3, device=opacity.device)], dim=0)
        opacity_obj, _ = rasterizer(
            means3D=full_means3D,
            means2D=means2D,
            shs=None,
            colors_precomp=colors_opacity_obj,
            opacities=full_opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp)
        opacity_obj = opacity_obj[:1]

        opacity_ho, _ = rasterizer(
            means3D = full_means3D,
            means2D = means2D,
            shs = None,
            colors_precomp = torch.ones(full_opacity.shape[0], 3, device=full_opacity.device),
            opacities=full_opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp)
        opacity_ho = opacity_ho[:1]

        # ==== 新增：背面（背景）渲染 ====
        if render_bg:
            from torch.nn import functional as F
            full_means3D = torch.cat([pc_hand.get_xyz, pc_obj.get_xyz], dim=0)  # (N,3)
            center3D = full_means3D.mean(dim=0)  # (3,)


            campos_bg = torch.tensor([0, 0, 0], device=center3D.device).float()

            R= np.eye(3)
            R[1,1] = -1

            T = np.array([0, 0, float(center3D[2])*-2], dtype=np.float)

            bg_W2V =  torch.tensor(getWorld2View2(R, T)).transpose(0, 1).cuda()

            bg_full_proj = bg_W2V @ data.projection_matrix


            raster_settings = GaussianRasterizationSettings(
                image_height=int(data.image_height),
                image_width=int(data.image_width),
                tanfovx=tanfovx,
                tanfovy=tanfovy,
                bg=bg_color,
                scale_modifier=scaling_modifier,
                viewmatrix=bg_W2V,# need to adjust
                projmatrix=bg_full_proj,# need to adjust
                # viewmatrix=data.world_view_transform,
                # projmatrix=data.full_proj_transform,
                sh_degree=pc_hand.active_sh_degree,
                campos=campos_bg,# need to adjust
                prefiltered=False,
                debug=pipe.debug
            )

            rasterizer_bg = GaussianRasterizer(raster_settings=raster_settings)
            bg_render, _ = rasterizer_bg(
                means3D=full_means3D,
                means2D=means2D,
                shs=shs,
                opacities=full_opacity,
                scales=scales,
                rotations=rotations,
                colors_precomp=torch.cat([colors_precomp, obj_colors_precomp], dim=0),
                cov3D_precomp=cov3D_precomp
            )



            def project_to_screen(means3D, full_proj, H, W):
                N = means3D.shape[0]
                pts4 = torch.cat([means3D, torch.ones(N, 1, device=means3D.device)], dim=1)  # (N,4)
                clip = pts4 @ full_proj.T  # (N,4)
                ndc = clip[:, :3] / clip[:, 3:4]  # (N,3)
                x = (ndc[:, 0] * 0.5 + 0.5) * W
                y = (ndc[:, 1] * 0.5 + 0.5) * H
                return torch.stack([x, y], dim=1)  # (N,2)

            # 假设 full_means3D 已经是 (N,3) 的所有 Gaussian 中心，
            # data.full_proj_transform 是 (4,4)，H、W 是图像高宽：
            mins, maxs = full_means3D.min(dim=0)[0], full_means3D.max(dim=0)[0]

            # 生成 8 个包围盒顶点
            corners = []
            for bits in itertools.product([0, 1], repeat=3):
                corner = torch.tensor([
                    mins[i] if bits[i] == 0 else maxs[i]
                    for i in range(3)
                ], device=full_means3D.device)
                corners.append(corner)
            corners = torch.stack(corners, dim=0)  # (8,3)

            # 投影并打印
            H, W = int(data.image_height), int(data.image_width)
            screen = project_to_screen(corners, data.full_proj_transform, H, W)
            print("Corners screen coords (x,y):")
            for i, (x, y) in enumerate(screen.cpu().numpy()):
                print(f"  corner {i}: ({x:.1f}, {y:.1f})")

            # 进一步判断是否在可视范围
            in_view = ((screen[:, 0] >= 0) & (screen[:, 0] <= W) &
                       (screen[:, 1] >= 0) & (screen[:, 1] <= H))
            print("Corners in view:", in_view.cpu().numpy())

        else:
            bg_render = None


    return {"deformed_gaussian": pc_hand,
            "obj_deformed_gaussian": pc_obj,
            "render": rendered_image,
            "obj_render": obj_rendered_image,
            "full_render": full_render_image,
            "bg_render": bg_render,

            "viewspace_points": screenspace_points_hand,
            "obj_viewspace_points": screenspace_points_obj,
            "full_viewspace_points": means2D,

            "visibility_filter" : radii[:npt_hand] > 0,
            "obj_visibility_filter" : obj_radii[npt_hand:] > 0,
            "full_visibility_filter" : full_radii > 0,

            "radii": radii[:npt_hand],
            "obj_radii": obj_radii[npt_hand:],
            "full_radii": full_radii,

            "loss_reg": loss_reg,

            "opacity_render": opacity_hand,
            "obj_opacity_render": opacity_obj,
            "full_opacity_render": opacity_ho,

            "updated_camera": updated_camera
            }

#import gof_rasterization as gof
def integrate(points3D, viewpoint_camera, pc, pipe, bg_color: torch.Tensor, kernel_size: float,
              scaling_modifier=1.0, override_color=None, subpixel_offset=None):
    """
    integrate Gaussians to the points, we also render the image for visual comparison.

    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)


    subpixel_offset = torch.zeros((int(viewpoint_camera.image_height), int(viewpoint_camera.image_width), 2),
                                      dtype=torch.float32, device="cuda")

    raster_settings = gof.GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=kernel_size,
        subpixel_offset=subpixel_offset,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = gof.GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz

    means2D = screenspace_points
    #opacity = pc.get_opacity_with_3D_filter
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    compute_cov3D_python = False
    if compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        #scales = pc.get_scaling_with_3D_filter
        scales = pc.get_scaling
        rotations = pc.get_rotation_precomp

    view2gaussian_precomp = None
    pipe.compute_view2gaussian_python = True
    if pipe.compute_view2gaussian_python:
        view2gaussian_precomp = pc.get_view2gaussian(raster_settings.viewmatrix)

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            # # we local direction
            # cam_pos_local = view2gaussian_precomp[:, 3, :3]
            # cam_pos_local_scaled = cam_pos_local / scales
            # dir_pp = -cam_pos_local_scaled
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    colors_opacity_hand = torch.ones(opacity.shape[0], 3, device=opacity.device)
    # Rasterize visible Gaussians to image, obtain their radii (on screen).


    rendered_image, alpha_integrated, color_integrated, radii = rasterizer.integrate(
        points3D=points3D,
        means3D=means3D,
        means2D=means2D,
        shs=None,
        colors_precomp=colors_opacity_hand,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        #view2gaussian_precomp=view2gaussian_precomp
        )
    #print('integrate',rendered_image)


    rendered_image, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=None,
        colors_precomp=colors_opacity_hand,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        #view2gaussian_precomp=view2gaussian_precomp
        )

    #print('render',rendered_image.shape)


    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return {"render": rendered_image,
            "alpha_integrated": alpha_integrated,
            "color_integrated": color_integrated,
           }


def render_hand(data, pc_hand, pipe, bg_color: torch.Tensor,scaling_modifier=1.0, colors_precomp=None):

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points_hand = torch.zeros_like(pc_hand.get_xyz, dtype=pc_hand.get_xyz.dtype, requires_grad=True,
                                               device="cuda") + 0
    try:
        screenspace_points_hand.retain_grad()

    except:
        pass
    # Set up rasterization configuration
    tanfovx = math.tan(data.FoVx * 0.5)
    tanfovy = math.tan(data.FoVy * 0.5)

    kernel_size = 0.0
    subpixel_offset = torch.zeros((int(data.image_height), int(data.image_width), 2),
                                  dtype=torch.float32, device="cuda")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(data.image_height),
        image_width=int(data.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        #kernel_size=kernel_size,
        #subpixel_offset=subpixel_offset,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=data.world_view_transform,
        projmatrix=data.full_proj_transform,
        sh_degree=pc_hand.active_sh_degree,
        campos=data.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc_hand.get_xyz
    means2D = screenspace_points_hand
    # obj_means2D = obj_screenspace_point
    opacity = pc_hand.get_opacity

    full_means3D = means3D

    # full_means2D = torch.zeros_like(full_means3D, dtype=full_means3D.dtype, requires_grad=False, device="cuda") + 0
    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc_hand.get_covariance(scaling_modifier)
    else:
        scales = pc_hand.get_scaling
        rotations = pc_hand.get_rotation

    if colors_precomp is None:
        colors_precomp = torch.ones(opacity.shape[0], 3, device=opacity.device)
    # colors_precomp = torch.ones(opacity.shape[0], 3, device=opacity.device)
    # cov3D_precomp = None
    # scales = pc_hand.get_scaling
    # rotations = pc_hand.get_rotation

    render_hand, _ = rasterizer(
        means3D=full_means3D,
        means2D=means2D,
        shs=None,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        #view2gaussian_precomp=pc_hand.get_view2gaussian(raster_settings.viewmatrix)
    )

    return {
            "render": render_hand,
            }