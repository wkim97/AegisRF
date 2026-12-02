import argparse
import json
import os

import imageio.v2 as imageio
import torch
from tqdm import tqdm

from aegisrf.fields import NeRF, AegisRF
from aegisrf.metrics import ImageMetrics, mean_dict
from aegisrf.rendering import quadratic_samples, rays_scannet, render_depth_guided, render_image
from aegisrf.rpn import NeRFRPN
from aegisrf.scannet import CAM_DIM, IN_PTS, IN_VIEWS, load_rpn_scene, load_scene, scannet_query, to_rpn_grid

N_SAMPLES = 256


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data_dir', default='data/nerf_rpn/scannet_nerf_data')
    p.add_argument('--rpn_data_dir', default='data/nerf_rpn/scannet_rpn_data')
    p.add_argument('--rpn_ckpt', default='data/nerf_rpn/nerf_rpn_model_release/scannet_anchor_swinS.pt')
    p.add_argument('--save_images', action='store_true')
    args = p.parse_args()

    device = torch.device('cuda')
    state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    scene_id = state['args']['scene']
    model = AegisRF(NeRF(IN_PTS, IN_VIEWS, softplus_density=True), IN_PTS, IN_VIEWS)
    model.load_state_dict(state['model'])
    model.to(device).eval()

    scene = load_scene(os.path.join(args.data_dir, scene_id))
    images, poses, intrinsics = scene['images'], scene['poses'].to(device), scene['intrinsics']
    H, W = images.shape[1:3]
    query = scannet_query(scene, device)
    rpn = NeRFRPN(args.rpn_ckpt).to(device)
    xyz, res, boxes = load_rpn_scene(args.rpn_data_dir, scene_id)
    xyz, boxes = xyz.to(device), boxes.to(device)
    z_fixed = quadratic_samples(scene['near'], scene['far'], N_SAMPLES // 2).to(device)
    zero_cam = torch.zeros(CAM_DIM, device=device)
    metrics = ImageMetrics('localization', device)
    out_dir = os.path.splitext(args.ckpt)[0] + '_eval'
    os.makedirs(out_dir, exist_ok=True)

    results = {}
    for name, net in (('nerf', model.nerf), ('aegisrf', model)):
        def render(rays_o, rays_d):
            return render_depth_guided(query, net, rays_o, rays_d, scene['near'], scene['far'], z_fixed, zero_cam)

        per_view = []
        for i in tqdm(range(len(images)), desc=f'{scene_id} / {name}'):
            rays_o, rays_d = rays_scannet(H, W, intrinsics[i], poses[i])
            rgb = render_image(render, rays_o, rays_d, 16384).clamp(0, 1)
            per_view.append(metrics(rgb, images[i].to(device)))
            if args.save_images:
                os.makedirs(os.path.join(out_dir, name), exist_ok=True)
                imageio.imwrite(os.path.join(out_dir, name, f'{i:03d}.png'), (rgb * 255).to(torch.uint8).cpu().numpy())

        rgb = 0.
        for c2w in poses:
            raw = query(net, xyz, -c2w[None, :3, 2], zero_cam)
            rgb = rgb + torch.sigmoid(raw[:, :3])
        det = rpn.evaluate(to_rpn_grid(rgb / len(poses), raw[:, 3], res), boxes)
        results[name] = {**mean_dict(per_view), **det}
        print(name, {k: round(v, 4) for k, v in results[name].items()})

    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'scene': scene_id, **results}, f, indent=2)


if __name__ == '__main__':
    main()
