import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

from aegisrf.fields import AegisRF, load_nerf
from aegisrf.rendering import rays_scannet, render_uniform
from aegisrf.rpn import NeRFRPN
from aegisrf.scannet import (CAM_DIM, IN_PTS, IN_VIEWS, frustum_mask, load_rpn_scene, load_scene, nerf_checkpoint,
                             scannet_query, to_rpn_grid)

LR = 5e-4
N_RAND = 1024
N_SAMPLES = 256
GRAD_CLIP = 0.1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True)
    p.add_argument('--data_dir', default='data/nerf_rpn/scannet_nerf_data')
    p.add_argument('--rpn_data_dir', default='data/nerf_rpn/scannet_rpn_data')
    p.add_argument('--rpn_ckpt', default='data/nerf_rpn/nerf_rpn_model_release/scannet_anchor_swinS.pt')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--lam_pro', type=float, default=1.)
    p.add_argument('--lam_nat', type=float, default=50.)
    p.add_argument('--iters', type=int, default=30000)
    args = p.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device('cuda')
    os.makedirs(args.out_dir, exist_ok=True)

    scene_dir = os.path.join(args.data_dir, args.scene)
    scene = load_scene(scene_dir)
    images, poses, intrinsics = scene['images'].to(device), scene['poses'].to(device), scene['intrinsics']
    n_views, H, W = images.shape[:3]
    query = scannet_query(scene, device)
    model = AegisRF(load_nerf(nerf_checkpoint(scene_dir), IN_PTS, IN_VIEWS, softplus_density=True),
                    IN_PTS, IN_VIEWS).to(device)
    rpn = NeRFRPN(args.rpn_ckpt).to(device)
    xyz, res, boxes = load_rpn_scene(args.rpn_data_dir, args.scene)
    xyz, boxes = xyz.to(device), boxes.to(device)
    viewdirs = -poses[:, :3, 2]
    zero_cam = torch.zeros(CAM_DIM, device=device)

    with torch.no_grad():
        model.sigma_bar.fill_(query(model.nerf, xyz, viewdirs[:1], zero_cam)[:, 3].mean())
        view_rgb = torch.stack([torch.sigmoid(query(model.nerf, xyz, d[None], zero_cam)[:, :3]) for d in viewdirs])
    mask = frustum_mask(xyz, res, scene)
    cams = torch.randn(n_views, CAM_DIM, generator=torch.Generator().manual_seed(0)).to(device)

    params = model.trainable_parameters()
    optimizer = torch.optim.Adam(params, lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters)

    pbar = trange(1, args.iters + 1)
    for step in pbar:
        j = np.random.randint(n_views)

        model.sensitivity.requires_grad_(False)
        raw = query(model, xyz, viewdirs[j:j + 1], cams[j])
        rgb_j = torch.sigmoid(raw[:, :3])
        grid = to_rpn_grid((view_rgb.sum(0) - view_rgb[j] + rgb_j) / n_views, raw[:, 3], res)
        grid = torch.where(mask, grid, grid.detach())
        loss_pro = -rpn.loss(grid, boxes)
        optimizer.zero_grad()
        (args.lam_pro * loss_pro).backward()
        torch.nn.utils.clip_grad_value_(params, GRAD_CLIP)
        optimizer.step()
        view_rgb[j] = rgb_j.detach()
        model.sensitivity.requires_grad_(True)

        pix = torch.randperm(H * W, device=device)[:N_RAND]
        rays_o, rays_d = rays_scannet(H, W, intrinsics[j], poses[j])
        rgb = render_uniform(query, model, rays_o.reshape(-1, 3)[pix], rays_d.reshape(-1, 3)[pix],
                             scene['near'], scene['far'], N_SAMPLES, perturb=True, cam=cams[j])
        loss_nat = F.mse_loss(rgb, images[j].reshape(-1, 3)[pix])
        optimizer.zero_grad()
        (args.lam_nat * loss_nat).backward()
        torch.nn.utils.clip_grad_value_(params, GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0:
            pbar.set_postfix(rpn_loss=f'{-loss_pro.item():.3f}', psnr=f'{-10 * torch.log10(loss_nat).item():.2f}')
        if step % 10000 == 0 or step == args.iters:
            torch.save({'model': model.state_dict(), 'step': step, 'args': vars(args)},
                       os.path.join(args.out_dir, f'{step:06d}.pt'))


if __name__ == '__main__':
    main()
