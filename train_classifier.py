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

from aegisrf.blender import CLASSES

RES = 224
EPOCHS = 200
BATCH_SIZE = 16
LR = 1e-3


def load_split(data_dir, split):
    resize = Resize([RES, RES])
    imgs, labels = [], []
    for label, scene in enumerate(CLASSES):
        with open(os.path.join(data_dir, scene, f'transforms_{split}.json')) as f:
            frames = json.load(f)['frames']
        for frame in frames:
            img = cv2.imread(os.path.join(data_dir, scene, frame['file_path'] + '.png'), cv2.IMREAD_UNCHANGED)
            img = torch.from_numpy(img).float().permute(2, 0, 1)
            img = torch.where(img[3:] > 0, img[:3], torch.full_like(img[:3], 255.))
            imgs.append(resize(img))
            labels.append(label)
    return TensorDataset(torch.stack(imgs), torch.tensor(labels))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/nerf_synthetic')
    p.add_argument('--out', default='checkpoints/classifier/vit_b_16.pth')
    args = p.parse_args()

    torch.manual_seed(0)
    device = torch.device('cuda')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    loaders = {s: DataLoader(load_split(args.data_dir, s), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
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
