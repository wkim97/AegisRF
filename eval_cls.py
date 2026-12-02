import argparse
import json
import os

import imageio.v2 as imageio
import torch
from tqdm import tqdm

from aegisrf.blender import CLASSES, FAR, IN_PTS, IN_VIEWS, NEAR, Classifier, blender_query, load_blender
from aegisrf.fields import NeRF, AegisRF
from aegisrf.metrics import ImageMetrics, mean_dict
from aegisrf.rendering import rays_blender, render_image, render_uniform

RES = 224
N_SAMPLES = 192


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data_dir', default='data/nerf_synthetic')
    p.add_argument('--classifier', default='checkpoints/classifier/vit_b_16.pth')
    p.add_argument('--save_images', action='store_true')
    args = p.parse_args()

    device = torch.device('cuda')
    state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    scene = state['args']['scene']
    model = AegisRF(NeRF(IN_PTS, IN_VIEWS), IN_PTS, IN_VIEWS)
    model.load_state_dict(state['model'])
    model.to(device).eval()
    classifier = Classifier(args.classifier).to(device).eval()
    query = blender_query(device)
    metrics = ImageMetrics('classification', device)
    images, poses, focal = load_blender(args.data_dir, scene, 'test', RES)
    out_dir = os.path.splitext(args.ckpt)[0] + '_eval'
    os.makedirs(out_dir, exist_ok=True)

    results = {}
    for name, net in (('nerf', model.nerf), ('aegisrf', model)):
        def render(rays_o, rays_d):
            return render_uniform(query, net, rays_o, rays_d, NEAR, FAR, N_SAMPLES, white_bkgd=True)

        per_view, correct = [], 0
        for i in tqdm(range(len(images)), desc=f'{scene} / {name}'):
            rays_o, rays_d = rays_blender(RES, RES, focal, poses[i].to(device))
            rgb = render_image(render, rays_o, rays_d, 32768).clamp(0, 1)
            per_view.append(metrics(rgb, images[i].to(device)))
            correct += int(classifier(rgb.permute(2, 0, 1)[None]).argmax(-1).item() == CLASSES.index(scene))
            if args.save_images:
                os.makedirs(os.path.join(out_dir, name), exist_ok=True)
                imageio.imwrite(os.path.join(out_dir, name, f'{i:03d}.png'), (rgb * 255).to(torch.uint8).cpu().numpy())
        results[name] = {**mean_dict(per_view), 'accuracy': 100. * correct / len(images)}
        print(name, {k: round(v, 4) for k, v in results[name].items()})

    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump({'scene': scene, **results}, f, indent=2)


if __name__ == '__main__':
    main()
