
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import shutil
from memory_profiler import memory_usage
from contextlib import contextmanager

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from right_hand_model import MANO
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import fix_random, PSEvaluator, cal_pose_error, relative_pose_error, \
    compute_obj_metrics_ycb
from tqdm import tqdm
import hydra
from omegaconf import OmegaConf

from torch.utils.data import DataLoader



@contextmanager
def profile_block():
    # Record memory usage before the block
    mem_usage_before = memory_usage(-1, interval=0.1, timeout=1)
    yield
    # Record memory usage after the block
    mem_usage_after = memory_usage(-1, interval=0.1, timeout=1)
    print(f"Memory usage before: {mem_usage_before[0]} MiB")
    print(f"Memory usage after: {mem_usage_after[0]} MiB")
    print(f"Memory increment: {mem_usage_after[0] - mem_usage_before[0]} MiB")

def C(iteration, value):
    if isinstance(value, int) or isinstance(value, float):
        pass
    else:
        value = OmegaConf.to_container(value)
        if not isinstance(value, list):
            raise TypeError('Scalar specification only supports list, got', type(value))
        value_list = [0] + value
        i = 0
        current_step = iteration
        while i < len(value_list):
            if current_step >= value_list[i]:
                i += 2
            else:
                break
        value = value_list[i - 1]
    return value


#@profile
def training(config, vis_dir='./output'):
    model = config.model
    dataset = config.dataset
    opt = config.opt
    pipe = config.pipeline

    # generate obj_id and subject_id
    gaussians_hand_group = {}
    gaussians_obj_group = {}

    if dataset.name == 'dexycb':
        for obj_id in dataset._YCB_CLASSES:
            gaussians_obj_group[int(obj_id)] = None
        for subject in dataset._SUBJECTS:
            gaussians_hand_group[int(subject.split('-')[-1])] = None
    else:
        for view in dataset.train_view:
            subject_id = int(view.split('-')[0])
            obj_id = int(view.split('-')[1])
            gaussians_obj_group[obj_id] = None
            gaussians_hand_group[subject_id] = None

    evaluator = PSEvaluator()

    first_iter = 360000

    for sub_id in gaussians_hand_group:
        gaussians_hand_group[sub_id] = GaussianModel(model.gaussian)
    for obj_id in gaussians_obj_group:
        gaussians_obj_group[obj_id] = GaussianModel(model.gaussian)

    scene = Scene(config, gaussians_hand_group, gaussians_obj_group, config.exp_dir, batchify=True)
    scene.eval()

    scene.converter.pc_refine_setup()
    scene.load_checkpoint(config.ckpt_dir)


    for sub_id in gaussians_hand_group:
        gaussians_hand_group[sub_id].refine_setup(opt)
    for obj_id in gaussians_obj_group:
        gaussians_obj_group[obj_id].refine_setup(opt)


    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iteration = first_iter + 1

    testLoader_6k = DataLoader(scene.test_dataset_6k, batch_size=1, shuffle=False, num_workers=8)
    testLoader_25k = DataLoader(scene.test_dataset_25k, batch_size=1, shuffle=False, num_workers=8)

    validation(iteration, scene, evaluator, testLoader_25k,  scene.test_dataset_25k, vis_dir, (pipe, background))




def validation(iteration, scene: Scene, evaluator, testLoader, testset, vis_dir, renderArgs):

    scene.eval()
    torch.cuda.empty_cache()
    body_model = MANO(model_path='/home/cyc/pycharm/lxy/gs/3dgs-avatar-release/hand_models/mano/').cuda()

    validation_configs = ({'name': 'test', 'cameras': list(range(len(testset)))},)
    for config in validation_configs:

        if config['cameras'] and len(config['cameras']) > 0:
            l1_test = 0.0
            psnr_test = 0.0
            ssim_test = 0.0
            lpips_test = 0.0
            mpjpe = 0.0
            mpjpe_mano = 0.0
            e_ADDS = 0.0
            e_MCE = 0.0
            e_OCE = 0.0
            render_eval_filter_num = 0
            examples = []
            for idx, data in enumerate(testLoader):
                data = {key: value.to('cuda') if isinstance(value, torch.Tensor) else value
                        for key, value in data.items()}

                render_pkg = render(data, iteration, scene, *renderArgs, compute_loss=True, return_opacity=True, pose_refine=True)
                updated_camera = render_pkg['updated_camera']
                examples = []

                full_image = torch.clamp(render_pkg["full_render"], 0.0, 1.0)
                full_gt_image = torch.clamp(updated_camera.full_image.to("cuda"), 0.0, 1.0)

                if idx % 10 == 0:

                    full_render = cv2.cvtColor((full_image.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)
                    full_ground_truth = cv2.cvtColor((full_gt_image.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_BGR2RGB)

                    cv2.imwrite(os.path.join(vis_dir, '{}_full_render_{}.png'.format(idx, str(data['image_name'][0]))),full_render)
                    cv2.imwrite(os.path.join(vis_dir, '{}_full_ground_truth_{}.png'.format(idx, str(data['image_name'][0]))),
                                full_ground_truth)


                if config['name'] == 'test':
                    metrics = evaluator(full_image, full_gt_image)
                    #print(metrics)
                    if len(np.where(updated_camera.full_mask.cpu().numpy())[0]) == 0:
                        render_eval_filter_num += 1
                    else:
                        psnr_test += metrics['psnr'].cpu().item()
                        ssim_test += metrics['ssim'].cpu().item()
                        lpips_test += metrics['lpips'].cpu().item()

                    mpjpe += cal_pose_error(updated_camera, body_model)
                    mpjpe_mano += np.linalg.norm(
                        updated_camera.pred_joints_mano.detach().cpu().numpy() - updated_camera.gt_mano_joints.detach().cpu().numpy(),
                        axis=-1).mean()

                    OCE = relative_pose_error(render_pkg["updated_camera"])
                    ADDS, MCE = compute_obj_metrics_ycb(render_pkg["updated_camera"].obj_rots_gt.unsqueeze(0),
                                                            render_pkg["updated_camera"].obj_trans_gt.unsqueeze(0),
                                                            render_pkg["updated_camera"].obj_rots.unsqueeze(0),
                                                            render_pkg["updated_camera"].obj_trans.unsqueeze(0),
                                                            render_pkg["updated_camera"].obj_id)

                    e_ADDS += ADDS.item()
                    e_MCE += MCE.item()
                    e_OCE += OCE.mean()

                    

            psnr_test /= (len(config['cameras']) - render_eval_filter_num)
            ssim_test /= (len(config['cameras']) - render_eval_filter_num)
            lpips_test /= (len(config['cameras']) - render_eval_filter_num)
            l1_test /= (len(config['cameras']) - render_eval_filter_num)
            mpjpe /= len(config['cameras'])
            mpjpe_mano /= len(config['cameras'])
            e_ADDS /= len(config['cameras'])
            e_MCE /= len(config['cameras'])
            e_OCE /= len(config['cameras'])
            print("\n[ITER {}] Evaluating {}: lpips {} PSNR {} e_ADDS {} t_error {} ".format(
                iteration, config['name'], lpips_test, psnr_test, e_ADDS, e_OCE))
           
            
    torch.cuda.empty_cache()

    scene.train()




@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config):
    # print(OmegaConf.to_yaml(config))
    OmegaConf.set_struct(config, False)  # allow adding new values to config
    # print(config.name)
    config.exp_dir = os.path.join('/mnt/sda1/lxy/HOGS_results/', config.name, config.tag)
    # config.ckpt_dir = '/mnt/sda1/lxy/HOGS_results/dexycb-hogs_prerigid_centeredbbox/obj_pose_refine_tanh_1020/ckpt10.pth'
   
    os.makedirs(config.exp_dir, exist_ok=True)
    config.dataset.train_sample_rate = 10
    config.checkpoint_iterations.append(config.opt.iterations)
    os.makedirs(os.path.join(config.exp_dir,'code'), exist_ok=True)
    if config.save_code:
        shutil.copyfile('render_dexycb.py', config.exp_dir + '/code/render_dexycb.py')
        shutil.copytree('./scene',config.exp_dir + '/code/scene')
        shutil.copytree('./models',config.exp_dir + '/code/models')
        shutil.copytree('./configs', config.exp_dir + '/code/configs')
        shutil.copytree('./dataset', config.exp_dir + '/code/dataset')
        shutil.copytree('./utils', config.exp_dir + '/code/utils')


    print("Optimizing " + config.exp_dir)

    # Initialize system state (RNG)
    fix_random(config.seed)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(config.detect_anomaly)
    training(config, vis_dir='./output')

    # All done
    print("\nTraining complete.")


if __name__ == "__main__":
    main()  

