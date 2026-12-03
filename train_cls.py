import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import trange

from aegisrf.blender import CLASSES, FAR, IN_PTS, IN_VIEWS, NEAR, Classifier, blender_query, load_blender
from aegisrf.fields import AegisRF, load_nerf
from aegisrf.rendering import rays_blender, render_image, render_uniform

RES = 224
N_SAMPLES = 32
LR = 5e-4
LR_DECAY = 500000
ITERS = 20000
LAM_PRO = {'chair': 5e-4, 'drums': 3e-4, 'ficus': 1e-4, 'hotdog': 3e-4,
           'lego': 5e-4, 'materials': 3e-4, 'mic': 3e-4, 'ship': 5e-4}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True, choices=CLASSES)
    p.add_argument('--data_dir', default='data/nerf_synthetic')
    p.add_argument('--nerf_ckpt', required=True)
    p.add_argument('--classifier', default='checkpoints/classifier/vit_b_16.pth')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--lam_nat', type=float, default=1.)
    args = p.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device('cuda')
    os.makedirs(args.out_dir, exist_ok=True)

    images, poses, focal = load_blender(args.data_dir, args.scene, 'train', RES)
    images, poses = images.to(device), poses.to(device)
    label = torch.tensor([CLASSES.index(args.scene)], device=device)

    model = AegisRF(load_nerf(args.nerf_ckpt, IN_PTS, IN_VIEWS), IN_PTS, IN_VIEWS).to(device)
    model.track_sigma_bar = True
    classifier = Classifier(args.classifier).to(device).eval().requires_grad_(False)
    query = blender_query(device)
    optimizer = torch.optim.Adam(model.trainable_parameters(), lr=LR)

    def render(rays_o, rays_d):
        return render_uniform(query, model, rays_o, rays_d, NEAR, FAR, N_SAMPLES, perturb=True, white_bkgd=True)

    pbar = trange(1, ITERS + 1)
    for step in pbar:
        i = np.random.randint(len(images))
        rays_o, rays_d = rays_blender(RES, RES, focal, poses[i])
        rgb = render_image(render, rays_o, rays_d, 32768)

        loss_nat = F.mse_loss(rgb, images[i])
        loss_cls = F.cross_entropy(classifier(rgb.permute(2, 0, 1)[None]), label)
        loss = args.lam_nat * loss_nat - LAM_PRO[args.scene] * loss_cls

        for group in optimizer.param_groups:
            group['lr'] = LR * 0.1 ** ((step - 1) / LR_DECAY)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            pbar.set_postfix(psnr=f'{-10 * torch.log10(loss_nat).item():.2f}', ce=f'{loss_cls.item():.3f}')
        if step % 10000 == 0 or step == ITERS:
            torch.save({'model': model.state_dict(), 'step': step, 'args': vars(args)},
                       os.path.join(args.out_dir, f'{step:06d}.pt'))


if __name__ == '__main__':
    main()
