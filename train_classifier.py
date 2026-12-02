import argparse
import copy
import json
import os

import cv2
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import Resize
from tqdm import tqdm

from aegisrf.blender import CLASSES, FAR, IN_PTS, IN_VIEWS, NEAR, blender_query, load_blender
from aegisrf.fields import load_nerf
from aegisrf.rendering import rays_blender, render_image, render_uniform

RES = 224
FULL_RES = 800
N_SAMPLES = 192
EPOCHS = 200
BATCH_SIZE = 16
LR = 1e-3


@torch.no_grad()
def render_split(args, split, device):
    query = blender_query(device)
    resize = Resize([RES, RES])
    imgs, labels = [], []
    for label, scene in enumerate(CLASSES):
        nerf = load_nerf(args.nerf_ckpt.format(scene=scene), IN_PTS, IN_VIEWS).to(device).eval()
        _, poses, focal = load_blender(args.data_dir, scene, split, RES)
        with open(os.path.join(args.data_dir, scene, f'transforms_{split}.json')) as f:
            frames = json.load(f)['frames']
        for frame, c2w in zip(tqdm(frames, desc=f'render {scene}/{split}'), poses):
            rays_o, rays_d = rays_blender(RES, RES, focal, c2w.to(device))
            rgb = render_image(lambda o, d: render_uniform(query, nerf, o, d, NEAR, FAR, N_SAMPLES, white_bkgd=True),
                               rays_o, rays_d, 32768)
            rgb = F.interpolate(rgb.permute(2, 0, 1)[None], size=(FULL_RES, FULL_RES), mode='bilinear',
                                align_corners=False)[0]
            rgb = (rgb.clamp(0, 1) * 255).to(torch.uint8).flip(0).float()
            alpha = cv2.imread(os.path.join(args.data_dir, scene, frame['file_path'] + '.png'), cv2.IMREAD_UNCHANGED)
            alpha = torch.from_numpy(alpha[..., 3]).to(device)
            imgs.append(resize(torch.where(alpha > 0, rgb, torch.full_like(rgb, 255.))).cpu())
            labels.append(label)
    return TensorDataset(torch.stack(imgs), torch.tensor(labels))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/nerf_synthetic')
    p.add_argument('--nerf_ckpt', default='checkpoints/nerf_synthetic/{scene}.tar')
    p.add_argument('--out', default='checkpoints/classifier/vit_b_16.pth')
    args = p.parse_args()

    torch.manual_seed(0)
    device = torch.device('cuda')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    loaders = {s: DataLoader(render_split(args, s, device), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
               for s in ('train', 'val')}

    net = torchvision.models.vit_b_16(num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9)
    best_acc, best_state = -1., None
    for epoch in range(EPOCHS):
        for split in ('train', 'val'):
            net.train(split == 'train')
            correct = 0
            for img, label in loaders[split]:
                img, label = img.to(device), label.to(device)
                with torch.set_grad_enabled(split == 'train'):
                    logits = net(img)
                    if split == 'train':
                        optimizer.zero_grad()
                        F.cross_entropy(logits, label).backward()
                        optimizer.step()
                correct += (logits.argmax(-1) == label).sum().item()
            acc = correct / len(loaders[split].dataset)
            if split == 'val' and acc > best_acc:
                best_acc, best_state = acc, copy.deepcopy(net.state_dict())
        print(f'epoch {epoch + 1}: val acc {acc:.4f} (best {best_acc:.4f})')
    torch.save(best_state, args.out)


if __name__ == '__main__':
    main()
