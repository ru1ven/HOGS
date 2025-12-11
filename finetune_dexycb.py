
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import shutil

from memory_profiler import memory_usage
from contextlib import contextmanager

import numpy as np
import torch


from right_hand_model import MANO
from gaussian_renderer import render
from scene import Scene, GaussianModel
from utils.general_utils import fix_random, PSEvaluator, cal_pose_error, relative_pose_error, \
    compute_obj_metrics_ycb
from tqdm import tqdm
import pyiqa
import hydra
from omegaconf import OmegaConf
import wandb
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
def training(config):
    model = config.model
    dataset = config.dataset
    opt = config.opt
    pipe = config.pipeline
    testing_iterations = config.test_iterations
    testing_interval = config.test_interval
    saving_iterations = config.save_iterations
    checkpoint_iterations = config.checkpoint_iterations
    checkpoint = config.start_checkpoint
    debug_from = config.debug_from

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

    # define lpips
    evaluator = PSEvaluator()

    first_iter = 360000

    for sub_id in gaussians_hand_group:
        gaussians_hand_group[sub_id] = GaussianModel(model.gaussian)
    for obj_id in gaussians_obj_group:
        gaussians_obj_group[obj_id] = GaussianModel(model.gaussian)

    scene = Scene(config, gaussians_hand_group, gaussians_obj_group, config.exp_dir, batchify=True)
    scene.train()
    load_ckpt = config.get('load_ckpt', None)
    if load_ckpt is None:
        load_ckpt = os.path.join(config.ckpt_dir, "ckpt" + str(first_iter) + ".pth")

    scene.load_checkpoint(load_ckpt)

    for sub_id in gaussians_hand_group:
        gaussians_hand_group[sub_id].refine_setup(opt)
    for obj_id in gaussians_obj_group:
        gaussians_obj_group[obj_id].refine_setup(opt)


    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    data_stack = None
    ema_loss_for_log = 0.0

    iteration = first_iter + 1

    trainLoader = DataLoader(scene.train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=8)
    #trainLoader = DataLoader(scene.train_dataset, batch_size=1, shuffle=False, num_workers=8)
    testLoader_6k = DataLoader(scene.test_dataset_6k, batch_size=config.test_batch_size, shuffle=False, num_workers=8)
    testLoader_25k = DataLoader(scene.test_dataset_25k, batch_size=config.test_batch_size, shuffle=False, num_workers=8)

    end_iter = trainLoader.__len__() * config.refine_epoch + first_iter + 1

    scene.converter.pc_refine_setup(trainLoader.__len__() * config.refine_epoch)

    progress_bar = tqdm(range(first_iter, end_iter), desc="Training progress")

    for epoch in range(config.refine_epoch):
        for ii, data in enumerate(trainLoader):
            
            data = {key: value.to('cuda') if isinstance(value, torch.Tensor) else value
                                for key, value in data.items()}
            iteration = ii + trainLoader.__len__() * epoch + first_iter + 1

            iter_start.record()

            # Render
            if (iteration - 1) == debug_from:
                pipe.debug = True

            lambda_mask = C(iteration, config.opt.lambda_mask)
            use_mask = lambda_mask > 0.

            loss_reg, updated_camera = scene.convert_gaussians(data, iteration, compute_loss=True, pose_refine=True)

            #regularization
            loss = torch.tensor(0.).cuda()
            for name in loss_reg.keys():

                lbd = opt.get(f"lambda_{name}", 1.)
                lbd = C(iteration, lbd)

                loss_reg[name] *= lbd
                loss += loss_reg[name]
            loss.backward()

            iter_end.record()
            torch.cuda.synchronize()

            with torch.no_grad():
                elapsed = iter_start.elapsed_time(iter_end)
                log_loss = {

                    'loss/total_loss': loss.item(),
                    'iter_time': elapsed,
                }
                log_loss.update({
                    'loss/loss_' + k: v for k, v in loss_reg.items()
                })
                wandb.log(log_loss)

                # Progress bar

                ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
                if iteration % 10 == 0:
                    progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                    progress_bar.update(10)
                if iteration == end_iter-1:
                    progress_bar.close()

                # Log and save

                # Optimizer step
                scene.converter.optimize()

                if ii == trainLoader.__len__()-1 and (epoch == config.refine_epoch-1 or epoch >= 9):
                    scene.save_checkpoint(epoch)
        if epoch == config.refine_epoch - 1 or epoch >= 9:
            validation(iteration, scene, evaluator, testLoader_25k,  scene.test_dataset_25k, (pipe, background))




def validation(iteration, scene: Scene, evaluator, testLoader, testset, renderArgs):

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

                if idx % 40 == 0:

                    wandb_img = wandb.Image(full_image[None],
                                            caption=str(len(testset)) + "_view_{}/full_render".format(updated_camera.image_name))
                    examples.append(wandb_img)
                    wandb_img = wandb.Image(full_gt_image[None],
                                            caption=str(len(testset)) + "_view_{}/full_ground_truth".format(
                                                updated_camera.image_name))
                    examples.append(wandb_img)

                    #  cropped
                    render_ROI,_ = testset.generate_patch_image(full_image.permute(1, 2, 0).detach().cpu().numpy(),
                                                              updated_camera.bbox.detach().cpu().numpy(), [256, 256])
                    ground_truth_ROI,_ = testset.generate_patch_image(
                        full_gt_image.permute(1, 2, 0).detach().cpu().numpy(), updated_camera.bbox.detach().cpu().numpy(),
                        [256, 256])
                    wandb_img = wandb.Image((render_ROI * 255).astype(np.uint8),
                                            caption=str(len(testset)) + "_view_{}/roi_render".format(updated_camera.image_name))
                    examples.append(wandb_img)
                    wandb_img = wandb.Image((ground_truth_ROI * 255).astype(np.uint8),
                                            caption=str(len(testset)) + "_view_{}/roi_ground_truth".format(
                                                updated_camera.image_name))
                    examples.append(wandb_img)

                    wandb.log({config['name'] + "_images": examples})
                    examples.clear()

                if config['name'] == 'test':
                    metrics = evaluator(full_image, full_gt_image)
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

                    # contact_resilt = eval_contact()

                    e_ADDS += ADDS.item()
                    e_MCE += MCE.item()
                    e_OCE += OCE.mean()

                    wandb.log({
                        config['name'] + '/psnr': metrics['psnr'].cpu().item(),
                        config['name'] + '/ssim': metrics['ssim'].cpu().item(),
                        config['name'] + '/lpips': metrics['lpips'].cpu().item(),
                        config['name'] + '/MCE': MCE.item(),
                    })

            psnr_test /= (len(config['cameras']) - render_eval_filter_num)
            ssim_test /= (len(config['cameras']) - render_eval_filter_num)
            lpips_test /= (len(config['cameras']) - render_eval_filter_num)
            l1_test /= (len(config['cameras']) - render_eval_filter_num)
            mpjpe /= len(config['cameras'])
            mpjpe_mano /= len(config['cameras'])
            e_ADDS /= len(config['cameras'])
            e_MCE /= len(config['cameras'])
            e_OCE /= len(config['cameras'])
            print("\n[ITER {}] Evaluating {}: lpips {} PSNR {} MPJPE {} t_error {} ".format(iteration, config['name'], lpips_test,
                                                                                psnr_test, mpjpe, e_OCE))
            print('filter_num',render_eval_filter_num)
            wandb.log({
                config['name'] + str(len(testset)) + ' - psnr': psnr_test,
                config['name'] + str(len(testset)) + ' - ssim': ssim_test,
                config['name'] + str(len(testset)) + ' - lpips': lpips_test,
                config['name'] + str(len(testset)) + ' - MPJPE': mpjpe,
                config['name'] + str(len(testset)) + ' - MPJPE_MANO': mpjpe_mano,
                config['name'] + str(len(testset)) + ' - ADDS': e_ADDS,
                config['name'] + str(len(testset)) + ' - MCE': e_MCE,
                config['name'] + str(len(testset)) + ' - OCE': e_OCE,
            })
    # wandb.log({'scene/opacity_histogram': wandb.Histogram(scene.gaussians.get_opacity.cpu())})
    wandb.log({'total_points': scene.gaussians_hand_group[list(scene.gaussians_hand_group.keys())[0]].get_xyz.shape[0]})
    wandb.log(
        {'total_points_obj': scene.gaussians_obj_group[list(scene.gaussians_obj_group.keys())[0]].get_xyz.shape[0]})
    torch.cuda.empty_cache()

    scene.train()




@hydra.main(version_base=None, config_path="configs", config_name="config_refine")
def main(config):
    # print(OmegaConf.to_yaml(config))
    OmegaConf.set_struct(config, False)  # allow adding new values to config
    # print(config.name)
    config.exp_dir = os.path.join('/mnt/sda1/lxy/HOGS_results/', config.name, config.refine_tag)
    config.ckpt_dir = os.path.join('/mnt/sda1/lxy/HOGS_results/', config.name)

    os.makedirs(config.exp_dir, exist_ok=True)
    config.checkpoint_iterations.append(config.opt.iterations)
    os.makedirs(os.path.join(config.exp_dir,'code'), exist_ok=True)
    if config.save_code:
        shutil.copyfile('train_refine_dexycb.py', config.exp_dir + '/code/train_refine_dexycb.py')
        shutil.copytree('./scene',config.exp_dir + '/code/scene')
        shutil.copytree('./models',config.exp_dir + '/code/models')
        shutil.copytree('./configs', config.exp_dir + '/code/configs')
        shutil.copytree('./dataset', config.exp_dir + '/code/dataset')
        shutil.copytree('./utils', config.exp_dir + '/code/utils')


    # set wandb logger
    wandb_name = config.name+config.refine_tag
    wandb.init(
        mode="disabled" if config.wandb_disable else None,
        name=wandb_name,
        project='3DGS_poseRefine_dexycb_ablation',
        #project='3DGS_1233',
        dir=config.exp_dir,
        config=OmegaConf.to_container(config, resolve=True),
        settings=wandb.Settings(start_method='fork'),
    )

    print("Optimizing " + config.exp_dir)

    # Initialize system state (RNG)
    fix_random(config.seed)

    # Start GUI server, configure and run training
    torch.autograd.set_detect_anomaly(config.detect_anomaly)
    #torch.cuda.set_device(1)
    training(config)

    # All done
    print("\nTraining complete.")


if __name__ == "__main__":
    main()  #

