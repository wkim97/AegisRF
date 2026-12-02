import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

from aegisrf.blender import CLASSES, FAR, IN_PTS, IN_VIEWS, NEAR, blender_query, load_blender
from aegisrf.fields import NeRF
from aegisrf.rendering import composite, rays_blender, sample_pdf

RES = 224
ITERS = 50000
N_RAND = 1024
N_SAMPLES = 64
N_IMPORTANCE = 128
LR = 5e-4
LR_DECAY = 500000
PRECROP_ITERS = 500
PRECROP_FRAC = 0.5


def render_rays(query, coarse, fine, rays_o, rays_d):
    t = torch.linspace(0., 1., N_SAMPLES, device=rays_o.device)
    z_vals = (NEAR * (1. - t) + FAR * t).expand(rays_o.shape[0], N_SAMPLES)
    mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
    upper = torch.cat([mids, z_vals[..., -1:]], -1)
    lower = torch.cat([z_vals[..., :1], mids], -1)
    z_vals = lower + (upper - lower) * torch.rand_like(z_vals)
    viewdirs = F.normalize(rays_d, dim=-1)[:, None]

    raw = query(coarse, rays_o[:, None] + rays_d[:, None] * z_vals[..., None], viewdirs)
    rgb_coarse, weights = composite(raw, z_vals, rays_d, white_bkgd=True)

    z_mid = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
    z_samples = sample_pdf(z_mid, weights[..., 1:-1], N_IMPORTANCE, det=False).detach()
    z_vals = torch.sort(torch.cat([z_vals, z_samples], -1), -1)[0]
    raw = query(fine, rays_o[:, None] + rays_d[:, None] * z_vals[..., None], viewdirs)
    return rgb_coarse, composite(raw, z_vals, rays_d, white_bkgd=True)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True, choices=CLASSES)
    p.add_argument('--data_dir', default='data/nerf_synthetic')
    p.add_argument('--out', default='checkpoints/nerf_synthetic/{scene}.tar')
    args = p.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device('cuda')
    out = args.out.format(scene=args.scene)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    images, poses, focal = load_blender(args.data_dir, args.scene, 'train', RES)
    images, poses = images.to(device), poses.to(device)
    coarse, fine = NeRF(IN_PTS, IN_VIEWS).to(device), NeRF(IN_PTS, IN_VIEWS).to(device)
    query = blender_query(device)
    optimizer = torch.optim.Adam(list(coarse.parameters()) + list(fine.parameters()), lr=LR)

    j, i = torch.meshgrid(torch.arange(RES, device=device), torch.arange(RES, device=device), indexing='ij')
    coords = torch.stack([j, i], -1).reshape(-1, 2)
    d = int(RES // 2 * PRECROP_FRAC)
    crop = coords[((coords - RES // 2 >= -d) & (coords - RES // 2 < d)).all(-1)]

    pbar = trange(1, ITERS + 1)
    for step in pbar:
        k = np.random.randint(len(images))
        rays_o, rays_d = rays_blender(RES, RES, focal, poses[k])
        pool = crop if step < PRECROP_ITERS else coords
        sel = pool[torch.randperm(len(pool), device=device)[:N_RAND]]
        target = images[k][sel[:, 0], sel[:, 1]]
        rgb_coarse, rgb = render_rays(query, coarse, fine, rays_o[sel[:, 0], sel[:, 1]], rays_d[sel[:, 0], sel[:, 1]])
        loss = F.mse_loss(rgb, target) + F.mse_loss(rgb_coarse, target)

        for group in optimizer.param_groups:
            group['lr'] = LR * 0.1 ** ((step - 1) / LR_DECAY)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            pbar.set_postfix(psnr=f'{-10 * torch.log10(F.mse_loss(rgb, target)).item():.2f}')

    torch.save({'network_fn_state_dict': coarse.state_dict(), 'network_fine_state_dict': fine.state_dict()}, out)


if __name__ == '__main__':
    main()
