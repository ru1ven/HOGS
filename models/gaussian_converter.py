import copy

import cv2
import torch
import torch.nn as nn
import numpy as np
import torchvision
from kornia.geometry import rotation_matrix_to_angle_axis, angle_axis_to_rotation_matrix
from pytorch3d import ops
from transformers import CLIPModel

from right_hand_model import MANO
from utils.general_utils import cfg_from_yaml_file
from utils.network_utils import Pointnet2_Ssg
from utils.pointbert.point_encoder import PointTransformer_Colored
from utils.pointnet_utils import index_points
from .KeypointTR import KeypointTR
from .deformer import get_deformer
from .deformer.deformer import get_deformer_obj
from .network_utils import VanillaCondMLP, HashGrid, homoify, points3DToImg, get_skinning_mlp
from .texture import get_texture
from models.resnet import ResNet, BasicBlock


class Pose_model(nn.Module):
    def __init__(self, cfg, ho_type):
        super().__init__()
        self.cfg = cfg
        self.pointnet = Pointnet2_Ssg(3 + 103)
       

        d_cond = 256

        self.clip_fc = nn.Linear(768 * 2, d_cond)
        self.clip_fc_nr = nn.Linear(768 * 2, d_cond)

        obj_d_cond = 128
        self.fuse_pc_mlp = nn.Sequential(
            nn.Conv1d(512, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 1, 1))

        d_out = 3 + 3 + 4

        self.feature_dim = cfg.model.deformer.non_rigid.get('feature_dim', 0)
        d_out += self.feature_dim

        self.hashgrid = HashGrid(cfg.model.deformer.non_rigid.hashgrid)
        self.hashgrid_nr = HashGrid(cfg.model.deformer.non_rigid.hashgrid) # for w
        if ho_type =='hand':
            self.pose_mlp = VanillaCondMLP(768, 45 + 3 + 10 + 3, 45 + 3 + 10 + 3,
                                            cfg.model.deformer.non_rigid.pose_correction.mlp)
            #self.lbs_network = get_skinning_mlp(3, cfg.model.deformer.rigid.d_out, cfg.model.deformer.rigid.skinning_network)
        else:
            self.obj_emb = nn.Linear(6, obj_d_cond)
            self.pose_mlp = VanillaCondMLP(768, obj_d_cond, 6,
                                               cfg.model.deformer.non_rigid.pose_correction.mlp)

        self.color_emb = get_skinning_mlp(3, 48, cfg.model.deformer.rigid.skinning_network)



    def forward(self, gaussians, camera):
        raise NotImplementedError


class GaussianConverter(nn.Module):
    def __init__(self, cfg, metadata, metadata_obj, subject_labels, obj_labels):
        super().__init__()
        self.cfg = cfg
        self.metadata = metadata
        self.metadata_obj = metadata_obj
        self.obj_labels = obj_labels
        self.subject_labels = subject_labels

        if self.cfg.dataset.get('backbone', 'CLIP') == 'CLIP':
           
            self.backbone = CLIPModel.from_pretrained("/home/cyc/pycharm/lxy/3DGS/lib/clip-vit-base-patch32/")
        else:
            self.backbone = ResNet(BasicBlock, [2, 2, 2, 2])
            pretrain_weight = torchvision.models.resnet18(pretrained=True)
            self.backbone.load_state_dict(pretrain_weight.state_dict(), strict=False)

        for subject_id in subject_labels:
            setattr(self, f"deformer_hand_{subject_id}", get_deformer(cfg.model.deformer, metadata, metadata_obj, cfg.dataset.get('refine', False)).cuda())
        for obj_id in obj_labels:
            setattr(self, f"deformer_obj_{obj_id}", get_deformer_obj(cfg.model.deformer, metadata, metadata_obj, cfg.dataset.get('refine', False)).cuda())

        self.texture = get_texture(cfg.model.texture, metadata, metadata_obj,'hand')
        self.objtexture = get_texture(cfg.model.texture, metadata, metadata_obj,'obj')

        self.pose_model_hand = Pose_model(cfg,'hand')
        self.pose_model_obj = Pose_model(cfg,'obj')
        self.kpTR = KeypointTR(cfg)

        self.lr_scale = 1 * self.cfg.get('batch_size', 8) / 8
        self.hand_lr_scale = 1
        if self.cfg.dataset.name =='dexycb':
            self.lr_scale = 0.5 * self.cfg.get('batch_size', 8) / 8
            self.hand_lr_scale = 0.5

        self.optimizer, self.scheduler = None, None
        self.set_optimizer()

        self.smpl_verts = torch.from_numpy(self.metadata["smpl_verts"]).float().cuda()
        self.skinning_weights = torch.from_numpy(self.metadata["skinning_weights"]).float().cuda()
        # self.body_model_pca = MANO(model_path='/home/cyc/pycharm/lxy/gs/3dgs-avatar-release/hand_models/mano/',
        #                            use_pca=True, num_pca_comps=48, flat_hand_mean=False)  # .cuda()
        self.roi_size = cfg.model.deformer.non_rigid.get('roi_size', 224)
        #self.L2Loss = torch.nn.MSELoss().cuda()
        self.L2Loss = nn.SmoothL1Loss(reduction="mean").cuda()

        self.body_model = MANO(model_path='/home/cyc/pycharm/lxy/gs/3dgs-avatar-release/hand_models/mano/').cuda()



    def set_optimizer(self):
        opt_params = [
            {'params': [p for n, p in self.texture.named_parameters() ],'lr': self.cfg.opt.get('texture_lr', 0.)*self.hand_lr_scale},
            {'params': [p for n, p in self.objtexture.named_parameters() ], 'lr': self.cfg.opt.get('texture_lr', 0.)},
        ]

        opt_params.append({'params': [p for n, p in self.backbone.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 0.) * 0.01})
        opt_params.append({'params': [p for n, p in self.pose_model_hand.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 0.)*self.hand_lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_obj.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 0.)})


        opt_params.extend([
            {'params': getattr(self, f"deformer_obj_{obj_id}").rigid.parameters(),
             'lr':self.cfg.opt.get('objrigid_lr',0.)} for obj_id in self.obj_labels
        ])
        opt_params.extend([
            {'params': getattr(self, f"deformer_hand_{sub_id}").rigid.parameters(),
             'lr': self.cfg.opt.get('rigid_lr', 0.)} for sub_id in self.subject_labels
        ])

        opt_params.extend([
            {'params': [p for n, p in getattr(self, f"deformer_obj_{obj_id}").non_rigid.named_parameters()],
             'lr': self.cfg.opt.get('non_rigid_lr', 0)} for obj_id in self.obj_labels
        ])
        opt_params.extend([
            {'params': [p for n, p in getattr(self, f"deformer_hand_{sub_id}").non_rigid.named_parameters()],
             'lr': self.cfg.opt.get('non_rigid_lr', 0)} for sub_id in self.subject_labels
        ])

        opt_params.append({'params': [p for n, p in self.kpTR.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)})

        self.optimizer = torch.optim.Adam(params=opt_params, lr=0.001, eps=1e-15)

        gamma = self.cfg.opt.lr_ratio ** (1. / self.cfg.opt.iterations)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=gamma)

    def pc_refine_setup(self, iterations=0):
       
        if not hasattr(self, 'backbone_refine'):
            self.backbone_refine = copy.deepcopy(self.backbone)
        # opt_params = []
        opt_params = [{'params': [p for n, p in self.pose_model_hand.pose_mlp.named_parameters()],
                       'lr': self.cfg.opt.get('pose_correction_lr', 1e-4) * self.lr_scale}]
        opt_params.append({'params': [p for n, p in self.pose_model_hand.pointnet.named_parameters()],
                       'lr': self.cfg.opt.get('pose_correction_lr', 1e-4) * self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_hand.fuse_pc_mlp.named_parameters()],
                       'lr': self.cfg.opt.get('pose_correction_lr', 1e-4) * self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_hand.hashgrid.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4) * self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_hand.color_emb.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4) * self.lr_scale})

        opt_params.append({'params': [p for n, p in self.pose_model_obj.pose_mlp.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)* self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_obj.pointnet.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)* self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_obj.fuse_pc_mlp.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)* self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_obj.obj_emb.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)* self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_obj.hashgrid.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)* self.lr_scale})
        opt_params.append({'params': [p for n, p in self.pose_model_obj.color_emb.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4)* self.lr_scale})

        opt_params.append({'params': [p for n, p in self.backbone_refine.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 0.) * 0.001* self.lr_scale})

        opt_params.append({'params': [p for n, p in self.kpTR.named_parameters()],
                           'lr': self.cfg.opt.get('pose_correction_lr', 1e-4) * self.lr_scale})

        self.optimizer = torch.optim.AdamW(params=opt_params, lr=0.0001)
        self.lr_scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, self.cfg.opt.get('lr_drop',3), gamma=self.cfg.opt.get('lr_decay_gamma',0.2)
        )



    def forward(self, gaussians, gaussians_obj, camera, iteration, compute_loss=True, pose_refine=False, delay=False, one_stage_gfm=True):
        if pose_refine:
            return self.forward_pose_refine(gaussians, gaussians_obj, camera, iteration, compute_loss=True)

        loss_reg = {}

        if len(camera.img_ROI.shape) != 4:
            img_ROI = camera.img_ROI.unsqueeze(0)
        if self.cfg.dataset.get('backbone', 'CLIP') == 'CLIP':
            img_feat = self.backbone.vision_model(pixel_values=img_ROI)

        else:
            _, c1, c2, c3, img_feat = self.backbone(img_ROI)

        deformer_hand = getattr(self, f"deformer_hand_{camera.subject_id}")
        camera, posed_gaussians, refined_gaussians_hand, loss_non_rigid_hand, pc_feature, xyz, pixel_feat, roi_color_pixel = \
            deformer_hand.non_rigid(gaussians, img_feat, iteration, camera, self.pose_model_hand, compute_loss, delay)
        loss_reg.update(loss_non_rigid_hand)

        deformer_obj = getattr(self, f"deformer_obj_{camera.obj_id}")
        camera, posed_gaussians_obj, refined_gaussians_obj, loss_non_rigid_obj, pc_feature_obj, xyz_obj, pixel_feat_obj, \
        roi_color_pixel_obj = deformer_obj.non_rigid(gaussians_obj, img_feat, iteration, camera, self.pose_model_obj, compute_loss, delay)
        loss_reg.update(loss_non_rigid_obj)

        if delay:
            deformed_gaussians_hand = deformer_hand.rigid(refined_gaussians_hand, iteration, camera,self.pose_model_hand)
            deformed_gaussians_obj = deformer_obj.rigid(refined_gaussians_obj, iteration, camera, self.pose_model_obj)
            color_precompute = self.texture(deformed_gaussians_hand, camera)
            objcolor_precompute = self.objtexture(deformed_gaussians_obj, camera)

        else:
            color_precompute = self.texture(posed_gaussians, camera)
            objcolor_precompute = self.objtexture(posed_gaussians_obj, camera)

        
            # # G-FM during one stage training
            if one_stage_gfm and iteration % self.cfg.opt.densification_interval == 0:
                hand_points_posed, pixel_feat_h, gaussian_feat_h = getattr(self,f"deformer_hand_{camera.subject_id}").non_rigid.feat_interaction(
                    posed_gaussians, pc_feature, xyz, pixel_feat, color_precompute, roi_color_pixel,self.pose_model_hand)

                obj_points_posed, pixel_feat_o, gaussian_feat_o = getattr(self,f"deformer_obj_{camera.obj_id}").non_rigid.feat_interaction(
                    posed_gaussians_obj, pc_feature_obj, xyz_obj, pixel_feat_obj, objcolor_precompute, roi_color_pixel_obj, self.pose_model_obj)

                camera, loss_reg_deformer = self.kpTR(camera, hand_points_posed, obj_points_posed, pixel_feat_h,
                                                      gaussian_feat_h,
                                                      pixel_feat_o, gaussian_feat_o, self.metadata_obj)
                loss_reg.update(loss_reg_deformer)


            deformed_gaussians_hand = getattr(self, f"deformer_hand_{camera.subject_id}").rigid(
                refined_gaussians_hand,iteration, camera,self.pose_model_hand)
            deformed_gaussians_obj = getattr(self, f"deformer_obj_{camera.obj_id}").rigid(
                refined_gaussians_obj,iteration, camera, self.pose_model_obj)



        return deformed_gaussians_hand, deformed_gaussians_obj, loss_reg, color_precompute, objcolor_precompute, camera, refined_gaussians_hand, refined_gaussians_obj

    def optimize(self):
        grad_clip = self.cfg.opt.get('grad_clip', 0.)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.scheduler.step()


    def forward_pose_refine(self, gaussians, gaussians_obj, camera, iteration, compute_loss=True):
        loss_reg = {}

        img_ROI = camera['img_ROI']
        if self.cfg.dataset.get('backbone', 'CLIP') == 'CLIP':
            img_feat_refine = self.backbone_refine.vision_model(pixel_values=img_ROI)
            img_feat = self.backbone.vision_model(pixel_values=img_ROI)
        else:
            _, c1, c2, c3, img_feat = self.backbone(img_ROI)

        hand_points_posed, pixel_feat_h, gaussian_feat_h, deltas_hand, color_precompute = self.feat_interaction_hand(gaussians, img_feat, img_feat_refine, camera, iteration)
        obj_points_posed, pixel_feat_o, gaussian_feat_o, deltas_obj, objcolor_precompute = self.feat_interaction_obj(gaussians_obj, img_feat, img_feat_refine, camera, iteration)

        camera, loss_reg_deformer = self.kpTR.forward_pose_refine(camera, hand_points_posed, obj_points_posed, pixel_feat_h, gaussian_feat_h,
                                              pixel_feat_o, gaussian_feat_o, self.metadata_obj)

        loss_reg.update(loss_reg_deformer)

        return loss_reg, camera, deltas_hand, deltas_obj, color_precompute, objcolor_precompute

    def feat_interaction_hand(self, gaussians, img_feature, img_feat_refine, camera, iteration):
        # rigid
        # BN 1639
        xyz_points_hand = gaussians[:, :, 0:3]

        f_cov = gaussians[:, :, 3:9]
        f_sh = gaussians[:, :, 9:57]
        f_opacity = gaussians[:, :, 57:58]

        bone_transforms = camera['bone_transforms']
        B, n_pts_hand, _ = xyz_points_hand.shape
        pts_W = self.query_weights(xyz_points_hand)

        T_fwd = torch.matmul(pts_W.view(B, -1, 16), bone_transforms.view(B, -1, 16)).view(B, n_pts_hand, 4, 4).float()

        homo_coord = torch.ones(B, n_pts_hand, 1, dtype=torch.float32, device=xyz_points_hand.device)
        x_hat_homo = torch.cat([xyz_points_hand, homo_coord], dim=-1).view(B, n_pts_hand, 4, 1)
        xyz_point_trans = torch.matmul(T_fwd, x_hat_homo)[:, :, :3, 0]

        pixel_feat = img_feature.last_hidden_state
        pose_feat_global = img_feature.pooler_output
        pixel_feat = pixel_feat.permute(0, 2, 1)
        pixel_feat = pixel_feat[:, :, 1:].reshape(-1, 768, 7, 7)

        pixel_feat_refine = img_feat_refine.last_hidden_state
        pose_feat_global_refine = img_feat_refine.pooler_output
        pixel_feat_refine = pixel_feat_refine.permute(0, 2, 1)
        pixel_feat_refine = pixel_feat_refine[:, :, 1:].reshape(-1, 768, 7, 7)

        pose_feat_pixel, roi_color_pixel = self.pixel_align(camera, xyz_point_trans, pixel_feat, camera['full_proj_transform'],  camera['trans_img2roi'], self.roi_size)
        pose_feat_pixel_refine, roi_color_pixel_refine = self.pixel_align(camera, xyz_point_trans, pixel_feat_refine,
                                                            camera['full_proj_transform'], camera['trans_img2roi'],
                                                            self.roi_size)

        pose_feat_global_N_refine = pose_feat_global_refine.unsqueeze(1).repeat(1, n_pts_hand, 1)
        pose_feat = self.pose_model_hand.clip_fc(torch.cat([pose_feat_global_N_refine, pose_feat_pixel_refine], dim=-1))

        aabb = self.metadata['aabb'].cuda()
        #aabb = self.metadata_obj[camera.obj_id]['obj_aabb'].cuda()

        xyz_norm = aabb.normalize(xyz_points_hand, sym=True)

        pc_feature_hashgrid = self.pose_model_hand.hashgrid(xyz_norm.reshape(-1, 3)).reshape(B, n_pts_hand, -1)
        #pc_feature = torch.cat([pc_feature_hashgrid, f_cov, f_sh, f_opacity], dim=-1)

        # non-rigid trans
        pc_feature_nr = self.pose_model_hand.hashgrid_nr(xyz_norm.reshape(-1, 3)).reshape(B, n_pts_hand, -1)
        pc_feature_nr = torch.cat([pc_feature_nr, f_cov, f_sh, f_opacity], dim=-1)

        pose_feat_global_N = pose_feat_global.unsqueeze(1).repeat(1, n_pts_hand, 1)
        pose_feat_nr = self.pose_model_hand.clip_fc_nr(torch.cat([pose_feat_global_N, pose_feat_pixel], dim=-1))

        # each gaussian uses diff mlp
        deltas = []
        for i in range(B):
            deltas.append(getattr(self,f"deformer_hand_{int(camera['subject_id'][i])}").non_rigid.delta_mlp(pc_feature_nr[i], cond=pose_feat_nr[i]))
        deltas = torch.stack(deltas).cuda()

        non_rigid_feature = deltas[:, :, 10:]

        refined_xyz_points_hand = xyz_points_hand+deltas[:, :, 0:3]

        pts_W = self.query_weights(refined_xyz_points_hand)
        T_fwd = torch.matmul(pts_W.view(B, -1, 16), bone_transforms.view(B, -1, 16)).view(B, n_pts_hand, 4, 4).float()

        homo_coord = torch.ones(B, n_pts_hand, 1, dtype=torch.float32, device=xyz_points_hand.device)
        x_hat_homo = torch.cat([xyz_points_hand, homo_coord], dim=-1).view(B, n_pts_hand, 4, 1)
        xyz_posed = torch.matmul(T_fwd, x_hat_homo)[:, :, :3, 0]

        xyz_posed_rela = xyz_posed - camera['hand_root'].view(B, 1, 3)


        # texture
        color_precompute = self.texture.precompute_color_batchify(xyz_posed, T_fwd, f_sh, non_rigid_feature,camera)
        # pose refine
        f_color = self.pose_model_hand.color_emb(color_precompute).view(B, n_pts_hand, -1)
        f_roi_color_pixel = self.pose_model_hand.color_emb(roi_color_pixel).view(B, n_pts_hand, -1)
        pc_feature = torch.cat([pc_feature_hashgrid, f_cov, f_color, f_opacity], dim=-1)
        pc_feature_fused = torch.cat([xyz_posed_rela, pc_feature], dim=-1)
        #return pc_feature_fused, torch.cat([pose_feat, f_roi_color_pixel], dim=-1), xyz_posed_rela

        if not self.training and pc_feature_fused.shape[1] != self.cfg.get('sample_pc', 2048):
            pc_feature_fused, fps_init_sampling = self.random_sampling(pc_feature_fused.clone(), self.cfg.get('sample_pc',2048))  # 1024*(3+103+128)
            xyz_posed_rela = index_points(xyz_posed_rela, fps_init_sampling)
            pose_feat = index_points(pose_feat, fps_init_sampling)
            f_roi_color_pixel = index_points(f_roi_color_pixel, fps_init_sampling)
        gaussian_feat_h, fps = self.pose_model_hand.pointnet(pc_feature_fused.permute(0, 2, 1))

        pixel_feat_h = index_points(torch.cat([pose_feat, f_roi_color_pixel], dim=-1), fps)
        return index_points(xyz_posed_rela, fps), pixel_feat_h, gaussian_feat_h.permute(0, 2, 1), deltas, color_precompute



    def feat_interaction_obj(self, gaussians,img_feature,img_feat_refine,camera,iteration):
        # rigid
        #BN 1639
        xyz_points = gaussians[:,:,0:3]

        f_cov = gaussians[:,:,3:9]
        f_sh = gaussians[:, :, 9:57]
        f_opacity = gaussians[:,:,57:58]


        B, n_pts, _ = xyz_points.shape

        rot = camera['obj_rots']
        trans = camera['obj_trans']

        T_fwd = torch.eye(4).to(rot.device).unsqueeze(0).repeat(B, 1, 1)
        T_fwd[:, :3, :3] = rot.float().to(rot.device)
        T_fwd[:,:3, 3] = trans
        T_fwd = T_fwd.unsqueeze(1).repeat(1,n_pts, 1, 1)

        homo_coord = torch.ones(B, n_pts, 1, dtype=torch.float32, device=xyz_points.device)
        x_hat_homo = torch.cat([xyz_points, homo_coord], dim=-1).view(B, n_pts, 4, 1)
        xyz_point_trans = torch.matmul(T_fwd, x_hat_homo)[:, :,:3, 0]

        pixel_feat = img_feature.last_hidden_state
        pose_feat_global = img_feature.pooler_output
        pixel_feat = pixel_feat.permute(0, 2, 1)
        pixel_feat = pixel_feat[:, :, 1:].reshape(-1, 768, 7, 7)

        pixel_feat_refine = img_feat_refine.last_hidden_state
        pose_feat_global_refine = img_feat_refine.pooler_output
        pixel_feat_refine = pixel_feat_refine.permute(0, 2, 1)
        pixel_feat_refine = pixel_feat_refine[:, :, 1:].reshape(-1, 768, 7, 7)

        pose_feat_pixel, roi_color_pixel = self.pixel_align(camera, xyz_point_trans, pixel_feat, camera['full_proj_transform'],  camera['trans_img2roi'], self.roi_size, ho='obj')

        pose_feat_global_N = pose_feat_global.unsqueeze(1).repeat(1, n_pts, 1)

        pose_feat_pixel_refine, roi_color_pixel_refine = self.pixel_align(camera, xyz_point_trans, pixel_feat_refine,
                                                                          camera['full_proj_transform'],
                                                                          camera['trans_img2roi'],
                                                                          self.roi_size)

        pose_feat_global_N_refine = pose_feat_global_refine.unsqueeze(1).repeat(1, n_pts, 1)
        pose_feat = self.pose_model_obj.clip_fc(torch.cat([pose_feat_global_N_refine, pose_feat_pixel_refine], dim=-1))

        #aabb = self.metadata['aabb'].cuda()
        coord_min = []
        coord_max = []
        for oid in camera['obj_id']:
            coord_min.append(self.metadata_obj[int(oid)]['obj_aabb'].coord_min)
            coord_max.append(self.metadata_obj[int(oid)]['obj_aabb'].coord_max)
        coord_min = torch.stack(coord_min, dim=0).cuda().unsqueeze(1)
        coord_max = torch.stack(coord_max, dim=0).cuda().unsqueeze(1)

        xyz_norm = (xyz_points - coord_min) / (coord_max - coord_min)
        xyz_norm = 2 * xyz_norm - 1.

        pc_feature_hashgrid = self.pose_model_obj.hashgrid(xyz_norm.reshape(-1, 3)).reshape(B, n_pts, -1)

        # non-rigid trans and rigid pose
        pc_feature_nr = self.pose_model_obj.hashgrid_nr(xyz_norm.reshape(-1, 3)).reshape(B, n_pts, -1)
        pc_feature_nr = torch.cat([pc_feature_nr, f_cov, f_sh, f_opacity], dim=-1)

        pose_feat_nr = self.pose_model_obj.clip_fc_nr(torch.cat([pose_feat_global_N, pose_feat_pixel], dim=-1))

        # each gaussian uses diff mlp
        deltas = []
        for i in range(B):
            deltas.append(getattr(self, f"deformer_obj_{int(camera['obj_id'][i])}").non_rigid.delta_mlp(
                pc_feature_nr[i], cond=pose_feat_nr[i]))
        deltas = torch.stack(deltas).cuda()
        non_rigid_feature = deltas[:, :, 10:]

        refined_xyz_points_obj = xyz_points + deltas[:, :, 0:3]
   

        x_hat_homo = torch.cat([refined_xyz_points_obj, homo_coord], dim=-1).view(B, n_pts, 4, 1)
        xyz_posed = torch.matmul(T_fwd, x_hat_homo)[:, :, :3, 0]

        xyz_posed_rela = xyz_posed - camera['hand_root'].view(B, 1, 3)

        # texture
        color_precompute = self.objtexture.precompute_color_batchify(xyz_posed, T_fwd, f_sh, non_rigid_feature, camera)
        # pose refine
        f_color = self.pose_model_obj.color_emb(color_precompute).view(B, n_pts, -1)
        pc_feature = torch.cat([pc_feature_hashgrid, f_cov, f_color, f_opacity], dim=-1)
        f_roi_color_pixel = self.pose_model_obj.color_emb(roi_color_pixel).view(B, n_pts, -1)
        # pose model
        pc_feature_fused = torch.cat([xyz_posed_rela, pc_feature], dim=-1)
        #return pc_feature_fused, torch.cat([pose_feat, f_roi_color_pixel], dim=-1), xyz_posed_rela

        if not self.training and pc_feature_fused.shape[1] != self.cfg.get('sample_pc',2048):
            pc_feature_fused, fps_init_sampling = self.random_sampling(pc_feature_fused.clone(), self.cfg.get('sample_pc',2048))  # 1024*(3+103+128)
            xyz_posed_rela = index_points(xyz_posed_rela,fps_init_sampling)
            pose_feat = index_points(pose_feat,fps_init_sampling)
            f_roi_color_pixel = index_points(f_roi_color_pixel,fps_init_sampling)
        gaussian_feat_o, fps = self.pose_model_obj.pointnet(pc_feature_fused.permute(0, 2, 1))

        pixel_feat_o = index_points(torch.cat([pose_feat, f_roi_color_pixel], dim=-1), fps)
        return index_points(xyz_posed_rela, fps), pixel_feat_o, gaussian_feat_o.permute(0, 2, 1), deltas, color_precompute


    def random_sampling(self, xyz, npoint=2048):
        """
        Input:
            xyz: point cloud data, [B, N, C]
            npoint: number of points to sample
        Return:
            sampled_xyz: sampled point cloud data, [B, npoint, C]
        """
        B, N, C = xyz.shape
        # 生成随机索引
        indices = torch.randint(0, N, (B, npoint,), device=xyz.device)
        # 使用随机索引对点云进行采样
        sampled_xyz = index_points(xyz, indices)
        return sampled_xyz, indices


    def query_weights(self, xyz):
        # find the nearest vertex

        knn_ret = ops.knn_points(xyz, self.smpl_verts.unsqueeze(0).repeat(xyz.shape[0],1,1))
        p_idx = knn_ret.idx

        pts_W = self.skinning_weights[p_idx, :]

        return pts_W

    def pose_correct_hand(self, camera, pc_feature_global):

        hand_param = self.pose_model_hand.pose_mlp(pc_feature_global, camera['hand_param'])
        root_orient, pose_hand, betas, trans = camera['hand_param'][:, :3] + hand_param[:, :3], \
                                               camera['hand_param'][:, 3:48] + hand_param[:, 3:48], \
                                               camera['hand_param'][:, 48:58] + hand_param[:, 48:58], \
                                               camera['hand_param'][:, 58:]


        body = self.body_model(global_orient=root_orient, hand_pose=pose_hand, betas=betas, transl=trans)
        bone_transforms = body['bone_transforms']

        rot_mats = body['rot_mats']

        rots = torch.cat([torch.eye(3).reshape(1, 1, 3, 3).repeat(hand_param.shape[0], 1, 1, 1).to(rot_mats.device), rot_mats[:, 1:]], dim=1)
        rots = rots.reshape(hand_param.shape[0], -1, 9).contiguous()


        bone_transforms[:,:, :3, 3] = bone_transforms[:,:, :3, 3] + trans.unsqueeze(1)
        # use estimated trans
        # bone_transforms[:, :3, 3] = bone_transforms[:, :3, 3] + camera.hand_param[:, 58:].squeeze(0)

        Jtrs = self.get_jtr(body)

        updated_camera = camera.copy()
        updated_camera.update({
            'rots': rots,
            'Jtrs':Jtrs,
            'bone_transforms':bone_transforms,
            'hand_param':torch.cat([root_orient, pose_hand, betas, trans],dim=-1)}
        )

        # regularization
        loss_pose_regularization = self.L2Loss(root_orient, camera['hand_param'][:, :3]) + \
                                   self.L2Loss(pose_hand, camera['hand_param'][:, 3:48]) + \
                                   self.L2Loss(betas, camera['hand_param'][:, 48:58]) * 0.01


        if camera['hand_param_gt'] is not None:
            loss_pose = self.L2Loss(root_orient, camera['hand_param_gt'][:, :3]) + \
                        self.L2Loss(pose_hand, camera['hand_param_gt'][:, 3:48]) + \
                        self.L2Loss(betas, camera['hand_param_gt'][:, 48:58]) * 0.01

  
            body_gt = self.body_model(global_orient=camera['hand_param_gt'][:, :3],
                                          hand_pose=camera['hand_param_gt'][:, 3:48], betas=camera['hand_param_gt'][:, 48:58],
                                          transl=camera['hand_param_gt'][:, 58:])
            Jtrs_gt = self.get_jtr(body_gt)
            loss_mano_joint = self.L2Loss(Jtrs, Jtrs_gt)


            return updated_camera, {
                'pose_hand': loss_pose,
                'pose_regularization_hand': loss_pose_regularization,
                'mano_joint': loss_mano_joint,
            }


    def pose_correct_obj(self, camera, pc_feature_global):
        obj_rot_ori = rotation_matrix_to_angle_axis(camera['obj_rots'].clone())
        obj_trans_ori = camera['obj_trans'].clone()

        obj_feature = self.pose_model_obj.obj_emb(torch.cat([obj_rot_ori, obj_trans_ori], dim=-1))
        obj_param = self.pose_model_obj.pose_mlp(pc_feature_global, obj_feature)

        delta_obj_rot_vector, delta_obj_trans = obj_param[:, 0:3], obj_param[:, 3:]

        # 将新的旋转矩阵转换为旋转向量
        refined_rot_vec = delta_obj_rot_vector + obj_rot_ori
        refined_matrix = angle_axis_to_rotation_matrix(refined_rot_vec)
        #refined_obj_trans = camera['hand_param'][:, 58:] + delta_obj_trans
        refined_obj_trans = obj_trans_ori + delta_obj_trans

        updated_camera = camera.copy()
        updated_camera.update({
            'obj_rots':refined_matrix,
            'obj_trans':refined_obj_trans}
        )


        obj3DCorners = []
        for oid in camera['obj_id']:
            obj3DCorners.append(torch.from_numpy(self.metadata_obj[int(oid)]['obj3DCorners']))

        obj3DCorners = torch.stack(obj3DCorners, dim=0).cuda()


        rotated_corners = torch.matmul(refined_matrix, obj3DCorners.transpose(1, 2)).transpose(1, 2)  # B * 8 * 3
        obj_corners = rotated_corners + refined_obj_trans.unsqueeze(1)  # B * 8 * 3

        rotated_corners_gt = torch.matmul(camera['obj_rots_gt'], obj3DCorners.transpose(1, 2)).transpose(1, 2)  # B * 8 * 3
        obj_corners_gt = rotated_corners_gt + camera['obj_trans_gt'].unsqueeze(1)  # B * 8 * 3

        loss_pose_obj = self.L2Loss(obj_corners, obj_corners_gt)

        loss_pose_obj += self.L2Loss(refined_obj_trans, camera['obj_trans_gt'])
        loss_pose_obj += self.L2Loss(refined_matrix, camera['obj_rots_gt'])*0.01
      
        loss_pose_regularization = torch.norm(delta_obj_rot_vector, p=2) + torch.norm(delta_obj_trans, p=2)

        return updated_camera, {
            'pose_obj': loss_pose_obj,
            'pose_regularization_obj': loss_pose_regularization,
        }

    def pixel_align(self, camera, input_xyz_points, feature_maps, full_proj_transform, trans_img2roi, roi_size, ho='hand'):
        batch_size, num_points_per_scene, _ = input_xyz_points.shape
        input_points = input_xyz_points.clone()
        input_points = input_points.reshape((-1, num_points_per_scene, 3))
        trans_img2roi = trans_img2roi

        cam_coord = torch.matmul(camera['R'], input_points.transpose(1, 2)).transpose(1, 2) + camera['T'].reshape(batch_size ,1, 3)

        xyz_2d = points3DToImg(cam_coord,camera['K'])[:, :, :2]

        ones = torch.ones((batch_size,num_points_per_scene, 1), dtype=torch.float32).to(input_points.device)
        uv_homogeneous = torch.cat([xyz_2d, ones], dim=-1)  # (b, N, 3)
        uv_2d_roi_unnorm = torch.matmul(trans_img2roi, uv_homogeneous.transpose(1, 2)).transpose(1, 2)[:,:,:2].unsqueeze(2) #b n 1 2

        uv_2d_roi = uv_2d_roi_unnorm / roi_size * 2 - 1

        sample_feat = torch.nn.functional.grid_sample(feature_maps, uv_2d_roi, align_corners=True)[:, :, :, 0].transpose(1, 2)
        sample_color = torch.nn.functional.grid_sample(camera['img_ROI'], uv_2d_roi, align_corners=True)[:, :, :,
                       0].transpose(1, 2)
        uv_2d_roi = uv_2d_roi.squeeze(2).reshape((batch_size, -1, 2))
        sample_feat = sample_feat.reshape((batch_size,uv_2d_roi.shape[1], -1))
        sample_color = sample_color.reshape((batch_size, uv_2d_roi.shape[1], -1))
        
        return sample_feat, sample_color

    def get_jtr(self, body):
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