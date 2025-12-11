
import torch
import torch.nn as nn
import pytorch3d.transforms as tf

from models.network_utils import (HierarchicalPoseEncoder,
                                  VanillaCondMLP,
                                  HashGrid, pixel_align)
from models.unet import UNet
from right_hand_model import MANO
from utils.general_utils import  build_rotation
import pytorch3d.ops as ops
from kornia.geometry.conversions import rotation_matrix_to_angle_axis, angle_axis_to_rotation_matrix

from utils.pointnet_utils import index_points


class NonRigidDeform(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def forward(self, gaussians, img_feature, iteration, camera, compute_loss=True):
        raise NotImplementedError

    def apply_non_rigid_trans(self, gaussians, refined_gaussians, deltas):
        delta_xyz = deltas[:, :3]
        delta_scale = deltas[:, 3:6]
        delta_rot = deltas[:, 6:10]

        refined_gaussians._xyz = gaussians._xyz + delta_xyz

        scale_offset = self.cfg.get('scale_offset', 'logit')
        if scale_offset == 'logit':
            refined_gaussians._scaling = gaussians._scaling + delta_scale
       
        else:
            raise ValueError

        rot_offset = self.cfg.get('rot_offset', 'add')

        if rot_offset == 'mult':
            q1 = delta_rot
            q1[:,0] = 1.  # [1,0,0,0] represents identity rotation
            delta_rot = delta_rot[:,1:]
            q2 = gaussians._rotation
            refined_gaussians._rotation = tf.quaternion_multiply(q1, q2)

        else:
            raise ValueError

        return refined_gaussians

class Non_Rigid_3dgs_avatar(NonRigidDeform):
    def __init__(self, cfg, metadata,metadata_obj,refine, ho_type):
        super().__init__(cfg)

        d_out = 3 + 3 + 4
        self.feature_dim = cfg.get('feature_dim', 0)
        d_out += self.feature_dim
        self.ho_type = ho_type
        self.metadata = metadata
        self.metadata_obj = metadata_obj

        self.non_rigid_delay = cfg.get('delay', 0)
        pose_correction_cfg = cfg.get('pose_correction', None)
        self.pose_correction_delay = pose_correction_cfg.get('delay', 0)

        # for a pre rigid trans
        self.smpl_verts = torch.from_numpy(metadata["smpl_verts"]).float().cuda()
        self.skinning_weights = torch.from_numpy(metadata["skinning_weights"]).float().cuda()

        if ho_type == 'hand':
            self.hashgrid_hand = HashGrid(cfg.hashgrid)
            self.pose_encoder = HierarchicalPoseEncoder(**cfg.pose_encoder)
            self.delta_mlp_hand = VanillaCondMLP(self.hashgrid_hand.n_output_dims, self.pose_encoder.n_output_dims, d_out, cfg.mlp)
        else:
            self.hashgrid_obj = HashGrid(cfg.hashgrid)
            self.delta_mlp_obj = VanillaCondMLP(self.hashgrid_obj.n_output_dims, 6, d_out, cfg.mlp)


    def query_weights(self, xyz):
        # find the nearest vertex
        knn_ret = ops.knn_points(xyz.unsqueeze(0), self.smpl_verts.unsqueeze(0))
        p_idx = knn_ret.idx.squeeze()
        pts_W = self.skinning_weights[p_idx, :]

        return pts_W

    def get_jtr(self, body):
        Jtrs = body['Jtr_a_pose']

        v_shaped = body['v_shaped']
        v_shaped = v_shaped.detach()
        center = torch.mean(v_shaped, dim=1)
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



    def forward(self, gaussians, img_feature, iteration, camera, pose_model, compute_loss=True, delay=False):
        loss_reg = {}

        refined_gaussians = gaussians.clone()

        setattr(refined_gaussians, "non_rigid_feature",
                torch.zeros(gaussians.get_xyz.shape[0], self.feature_dim).cuda())
        updated_camera = camera.copy()
        if delay:
            # for 3dgs-avartar
            return updated_camera, None, refined_gaussians, loss_reg, None, None, None, None

        else:
            if self.ho_type == 'hand':
                aabb = self.metadata['aabb'].cuda()
            else:
                aabb = self.metadata_obj[camera.obj_id]['obj_aabb'].cuda()

            xyz = gaussians.get_xyz
            xyz_norm = aabb.normalize(xyz, sym=True)

            # a pre visual-driven rigid trans, to reduce the difficulty of obj non-rigid trans

            if self.ho_type == 'obj':
                pose_feat = torch.cat([rotation_matrix_to_angle_axis(camera.obj_rots), camera.obj_trans],dim=-1).unsqueeze(0)
                pc_feature_nr = self.hashgrid_obj(xyz_norm)
                deltas = self.delta_mlp_obj(pc_feature_nr, cond=pose_feat)


            else:
                rots = camera.rots.unsqueeze(0)
                Jtrs = camera.Jtrs.unsqueeze(0)
                pose_feat = self.pose_encoder(rots, Jtrs)
                pc_feature_nr = self.hashgrid_hand(xyz_norm)
                deltas = self.delta_mlp_hand(pc_feature_nr, cond=pose_feat)

            delta_xyz = deltas[:, :3]

            delta_scale = deltas[:, 3:6]
            delta_rot = deltas[:, 6:10]
            delta_rot = delta_rot[:, 1:]
            refined_gaussians = self.apply_non_rigid_trans(gaussians, refined_gaussians, deltas)

            if self.feature_dim > 0:
                setattr(refined_gaussians, "non_rigid_feature", deltas[:, 10:])

            if compute_loss:
                # regularization
                loss_xyz = torch.norm(delta_xyz, p=2, dim=1).mean()
                loss_scale = torch.norm(delta_scale, p=1, dim=1).mean()
                loss_rot = torch.norm(delta_rot, p=1, dim=1).mean()
                loss_reg.update({
                    'nr_xyz_{}'.format(self.ho_type): loss_xyz,
                    'nr_scale_{}'.format(self.ho_type): loss_scale,
                    'nr_rot_{}'.format(self.ho_type): loss_rot
                })

            if self.ho_type == 'obj':
                xyz = refined_gaussians.get_xyz
                n_pts = xyz.shape[0]
                rot = camera.obj_rots
                trans = camera.obj_trans

                T_fwd = torch.eye(4).to(rot.device)
                T_fwd[:3, :3] = rot.float().to(rot.device)

                T_fwd[:3, 3] = trans

                T_fwd = T_fwd.repeat(n_pts, 1, 1)
                posed_gaussians = refined_gaussians.clone()
                posed_gaussians.set_fwd_transform(T_fwd.detach())

                homo_coord = torch.ones(n_pts, 1, dtype=torch.float32, device=xyz.device)
                x_hat_homo = torch.cat([xyz, homo_coord], dim=-1).view(n_pts, 4, 1)
                x_bar = torch.matmul(T_fwd, x_hat_homo)[:, :3, 0]
                posed_gaussians._xyz = x_bar
                rotation_hat = build_rotation(gaussians._rotation)
                rotation_bar = torch.matmul(T_fwd[:, :3, :3], rotation_hat)
                setattr(posed_gaussians, 'rotation_precomp', rotation_bar)
            else:
                bone_transforms = camera.bone_transforms

                xyz = refined_gaussians.get_xyz
                n_pts = xyz.shape[0]
                pts_W = self.query_weights(xyz)
                T_fwd = torch.matmul(pts_W, bone_transforms.view(-1, 16)).view(n_pts, 4, 4).float()

                posed_gaussians = refined_gaussians.clone()
                posed_gaussians.set_fwd_transform(T_fwd.detach())

                homo_coord = torch.ones(n_pts, 1, dtype=torch.float32, device=xyz.device)
                x_hat_homo = torch.cat([xyz, homo_coord], dim=-1).view(n_pts, 4, 1)
                x_bar = torch.matmul(T_fwd, x_hat_homo)[:, :3, 0]
                posed_gaussians._xyz = x_bar

                rotation_hat = build_rotation(gaussians._rotation)
                rotation_bar = torch.matmul(T_fwd[:, :3, :3], rotation_hat)
                setattr(posed_gaussians, 'rotation_precomp', rotation_bar)


            xyz_posed = posed_gaussians.get_xyz.clone()
            #xyz_posed_norm = aabb.normalize(xyz_posed-camera.hand_param[:, 58:], sym=True)
            xyz_posed = xyz_posed - camera.hand_root
            return updated_camera,posed_gaussians, refined_gaussians, loss_reg, None, None, None, None



class Non_Rigid_with_Pose_Correct(NonRigidDeform):
    def __init__(self, cfg, metadata,metadata_obj,refine, ho_type):
        super().__init__(cfg)

        d_cond = 256
        self.d_cond = d_cond

        # add latent code
        self.latent_dim = cfg.get('latent_dim', 0)
        if self.latent_dim > 0:
            d_cond += self.latent_dim

        d_out = 3 + 3 + 4
        self.feature_dim = cfg.get('feature_dim', 0)
        d_out += self.feature_dim
        self.ho_type = ho_type
        self.metadata = metadata
        self.metadata_obj = metadata_obj

        self.non_rigid_delay = cfg.get('delay', 0)
        pose_correction_cfg = cfg.get('pose_correction', None)
        self.pose_correction_delay = pose_correction_cfg.get('delay', 0)

        self.smpl_verts = torch.from_numpy(metadata["smpl_verts"]).float().cuda()
        self.skinning_weights = torch.from_numpy(metadata["skinning_weights"]).float().cuda()
        self.h, self.w = 480, 640
        self.roi_size = cfg.get('roi_size', 224)

        self.delta_mlp = VanillaCondMLP(103, d_cond, d_out, cfg.mlp)
        self.L2Loss = nn.SmoothL1Loss(reduction="mean").cuda()

        self.body_model = MANO(model_path='/home/cyc/pycharm/lxy/gs/3dgs-avatar-release/hand_models/mano/')  # .cuda()

    def query_weights(self, xyz):
        # find the nearest vertex
        knn_ret = ops.knn_points(xyz.unsqueeze(0), self.smpl_verts.unsqueeze(0))
        p_idx = knn_ret.idx.squeeze()
        pts_W = self.skinning_weights[p_idx, :]

        return pts_W

    def get_jtr(self, body):
        Jtrs = body['Jtr_a_pose']

        v_shaped = body['v_shaped']
        v_shaped = v_shaped.detach()
        center = torch.mean(v_shaped, dim=1)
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

    def pose_correct_hand(self, camera, pc_feature_global,pose_model):

        hand_param = pose_model.pose_mlp(pc_feature_global, camera.hand_param)
        root_orient, pose_hand, betas, trans = camera.hand_param[:, :3] + hand_param[:, :3], \
                                               camera.hand_param[:, 3:48] + hand_param[:, 3:48], \
                                               camera.hand_param[:, 48:58] + hand_param[:, 48:58], \
                                               camera.hand_param[:, 58:]

        body = self.body_model(global_orient=root_orient, hand_pose=pose_hand, betas=betas, transl=trans)
        bone_transforms = body['bone_transforms']

        rot_mats = body['rot_mats']

        rots = torch.cat([torch.eye(3).reshape(1, 1, 3, 3).to(rot_mats.device), rot_mats[:, 1:]], dim=1)
        rots = rots.reshape(1, -1, 9).contiguous()

        bone_transforms = bone_transforms.squeeze(0)
        bone_transforms[:, :3, 3] = bone_transforms[:, :3, 3] + trans
        
        Jtrs = self.get_jtr(body)

        updated_camera = camera.copy()
        updated_camera.update(
            rots=rots,
            Jtrs=Jtrs,
            bone_transforms=bone_transforms,
            hand_param=torch.cat([root_orient, pose_hand, betas, trans],dim=-1),
        )

        # regularization
        loss_pose_regularization = self.L2Loss(root_orient, camera.hand_param[:, :3]) + \
                                   self.L2Loss(pose_hand, camera.hand_param[:, 3:48]) + \
                                   self.L2Loss(betas, camera.hand_param[:, 48:58]) * 0.01


        return updated_camera, {
            #'pose_hand': loss_pose,
            'pose_regularization_hand': loss_pose_regularization,
            #'mano_joint': loss_mano_joint,
        }


    def pose_correct_obj(self, camera, pc_feature_global, pose_model):
        obj_rot_ori = rotation_matrix_to_angle_axis(camera.obj_rots.clone()).view(pc_feature_global.shape[0],3)
        obj_trans_ori = camera.obj_trans.clone().view(pc_feature_global.shape[0],3)

        obj_feature = pose_model.obj_emb(torch.cat([obj_rot_ori, obj_trans_ori], dim=-1))

        obj_param = pose_model.pose_mlp(pc_feature_global, obj_feature)

        delta_obj_rot_vector, delta_obj_trans = obj_param[:, 0:3], obj_param[:, 3:]

        # 将新的旋转矩阵转换为旋转向量
        refined_rot_vec = delta_obj_rot_vector + obj_rot_ori
        refined_matrix = angle_axis_to_rotation_matrix(refined_rot_vec)
        #refined_obj_trans = camera.hand_param[:, 58:] + delta_obj_trans
        refined_obj_trans = obj_trans_ori + delta_obj_trans

        updated_camera = camera.copy()
        updated_camera.update(
            obj_rots=refined_matrix,
            obj_trans=refined_obj_trans
        )

        
        loss_pose_regularization = torch.norm(delta_obj_rot_vector, p=2) + torch.norm(delta_obj_trans, p=2)

        return updated_camera, {
            #'pose_obj': loss_pose_obj,
            'pose_regularization_obj': loss_pose_regularization,
        }



    def forward(self, gaussians, img_feature, iteration, camera, pose_model, compute_loss=True, delay=False):
        loss_reg = {}

        refined_gaussians = gaussians.clone()

        setattr(refined_gaussians, "non_rigid_feature",
                torch.zeros(gaussians.get_xyz.shape[0], self.feature_dim).cuda())
        updated_camera = camera.copy()
        if delay:
            # for 3dgs-avartar
            return updated_camera, None, refined_gaussians, loss_reg, None, None, None, None

        else:
            pixel_feat = img_feature.last_hidden_state
            pose_feat_global = img_feature.pooler_output

            if self.ho_type == 'hand':
                aabb = self.metadata['aabb'].cuda()
            else:
                aabb = self.metadata_obj[camera.obj_id]['obj_aabb'].cuda()

            xyz = gaussians.get_xyz
            xyz_norm = aabb.normalize(xyz, sym=True)
            # deformed_gaussians = gaussians.clone()

            f_sh = gaussians.get_features.reshape(xyz.shape[0], -1)
            f_opacity = gaussians.get_opacity
            f_cov = gaussians.get_covariance()

            pc_feature_nr = pose_model.hashgrid_nr(xyz_norm)
            pc_feature_hashgrid = pose_model.hashgrid(xyz_norm)

            pc_feature_nr = torch.cat([pc_feature_nr, f_cov, f_sh, f_opacity], dim=-1)
            # get pixel_aligned points
            xyz_points = gaussians.get_xyz.clone()
            
            if self.ho_type == 'obj':
                if self.training:
                    camera, loss_reg = self.pose_correct_obj(camera, pose_feat_global, pose_model)
                n_pts = xyz_points.shape[0]
                rot = camera.obj_rots
                trans = camera.obj_trans

                T_fwd = torch.eye(4).to(rot.device)
                T_fwd[:3, :3] = rot.float().to(rot.device)
                T_fwd[:3, 3] = trans
                T_fwd = T_fwd.repeat(n_pts, 1, 1)

                homo_coord = torch.ones(n_pts, 1, dtype=torch.float32, device=xyz_points.device)
                x_hat_homo = torch.cat([xyz_points, homo_coord], dim=-1).view(n_pts, 4, 1)
                xyz_point_trans = torch.matmul(T_fwd, x_hat_homo)[:, :3, 0]
            else:
                if self.training:
                    camera, loss_reg = self.pose_correct_hand(camera, pose_feat_global, pose_model)
                bone_transforms = camera.bone_transforms
                n_pts = xyz_points.shape[0]
                pts_W = self.query_weights(xyz_points)
                T_fwd = torch.matmul(pts_W, bone_transforms.view(-1, 16)).view(n_pts, 4, 4).float()

                homo_coord = torch.ones(n_pts, 1, dtype=torch.float32, device=xyz_points.device)
                x_hat_homo = torch.cat([xyz_points, homo_coord], dim=-1).view(n_pts, 4, 1)
                xyz_point_trans = torch.matmul(T_fwd, x_hat_homo)[:, :3, 0]

            pixel_feat = pixel_feat.permute(0, 2, 1)
            pixel_feat = pixel_feat[:,:,1:].reshape(-1,768,7,7)

            pose_feat_pixel, roi_color_pixel = pixel_align(camera, xyz_point_trans, xyz_point_trans.shape[0], pixel_feat,
                                             camera.full_proj_transform, self.w, self.h, camera.trans_img2roi,
                                             self.ho_type,self.roi_size)



            pose_feat_global_N = pose_feat_global.expand(xyz_point_trans.shape[0], -1)
            pose_feat = pose_model.clip_fc(torch.cat([pose_feat_global_N, pose_feat_pixel], dim=-1))

            pose_feat_nr = pose_model.clip_fc_nr(torch.cat([pose_feat_global_N, pose_feat_pixel], dim=-1))

            deltas = self.delta_mlp(pc_feature_nr, cond=pose_feat_nr)
            delta_xyz = deltas[:, :3]
            delta_scale = deltas[:, 3:6]
            delta_rot = deltas[:, 6:10]
            delta_rot = delta_rot[:, 1:]
            refined_gaussians = self.apply_non_rigid_trans(gaussians, refined_gaussians, deltas)

            if self.feature_dim > 0:
                setattr(refined_gaussians, "non_rigid_feature", deltas[:, 10:])

            if compute_loss:
                # regularization
                loss_xyz = torch.norm(delta_xyz, p=2, dim=1).mean()
                loss_scale = torch.norm(delta_scale, p=1, dim=1).mean()
                loss_rot = torch.norm(delta_rot, p=1, dim=1).mean()
                loss_reg.update({
                    'nr_xyz_{}'.format(self.ho_type): loss_xyz,
                    'nr_scale_{}'.format(self.ho_type): loss_scale,
                    'nr_rot_{}'.format(self.ho_type): loss_rot
                })

            if self.ho_type == 'obj':
                xyz = refined_gaussians.get_xyz
                n_pts = xyz.shape[0]
                rot = camera.obj_rots
                trans = camera.obj_trans

                T_fwd = torch.eye(4).to(rot.device)
                T_fwd[:3, :3] = rot.float().to(rot.device)

                T_fwd[:3, 3] = trans

                T_fwd = T_fwd.repeat(n_pts, 1, 1)
                posed_gaussians = refined_gaussians.clone()
                posed_gaussians.set_fwd_transform(T_fwd.detach())

                homo_coord = torch.ones(n_pts, 1, dtype=torch.float32, device=xyz.device)
                x_hat_homo = torch.cat([xyz, homo_coord], dim=-1).view(n_pts, 4, 1)
                x_bar = torch.matmul(T_fwd, x_hat_homo)[:, :3, 0]
                posed_gaussians._xyz = x_bar

                rotation_hat = build_rotation(gaussians._rotation)
                rotation_bar = torch.matmul(T_fwd[:, :3, :3], rotation_hat)
                setattr(posed_gaussians, 'rotation_precomp', rotation_bar)
            else:
                bone_transforms = camera.bone_transforms

                xyz = refined_gaussians.get_xyz
                n_pts = xyz.shape[0]
                pts_W = self.query_weights(xyz)
                T_fwd = torch.matmul(pts_W, bone_transforms.view(-1, 16)).view(n_pts, 4, 4).float()

                posed_gaussians = refined_gaussians.clone()
                posed_gaussians.set_fwd_transform(T_fwd.detach())

                homo_coord = torch.ones(n_pts, 1, dtype=torch.float32, device=xyz.device)
                x_hat_homo = torch.cat([xyz, homo_coord], dim=-1).view(n_pts, 4, 1)
                x_bar = torch.matmul(T_fwd, x_hat_homo)[:, :3, 0]
                posed_gaussians._xyz = x_bar

                rotation_hat = build_rotation(gaussians._rotation)
                rotation_bar = torch.matmul(T_fwd[:, :3, :3], rotation_hat)
                setattr(posed_gaussians, 'rotation_precomp', rotation_bar)


            xyz_posed = posed_gaussians.get_xyz.clone()
            xyz_posed = xyz_posed - camera.hand_root
            return updated_camera,posed_gaussians, refined_gaussians, loss_reg, pc_feature_hashgrid, xyz_posed, pose_feat, roi_color_pixel


    def feat_interaction(self, gaussians,pc_feature_hashgrid, xyz_posed, pixel_feat, color_precompute, roi_color_pixel,pose_model):
        f_opacity = gaussians.get_opacity
        f_cov = gaussians.get_covariance()
        f_color = pose_model.color_emb(color_precompute)
        f_roi_color_pixel = pose_model.color_emb(roi_color_pixel)
        pc_feature = torch.cat([pc_feature_hashgrid, f_cov, f_color, f_opacity], dim=-1)
        pc_feature_fused = torch.cat([xyz_posed, pc_feature], dim=-1).unsqueeze(0)
        gaussian_feat, fps = pose_model.pointnet(pc_feature_fused.permute(0, 2, 1).contiguous())

        pixel_feat = index_points(torch.cat([pixel_feat, f_roi_color_pixel], dim=-1).unsqueeze(0), fps)
        return index_points(xyz_posed.unsqueeze(0), fps), pixel_feat, gaussian_feat.permute(0, 2, 1).contiguous()


def get_non_rigid_deform(cfg, metadata, metadata_obj, refine, type='hand'):
    name = cfg.name
    model_dict = {
        "3dgs_avatar": Non_Rigid_3dgs_avatar,
        "hashgrid": Non_Rigid_with_Pose_Correct,
    }
    return model_dict[name](cfg, metadata, metadata_obj,refine, type)