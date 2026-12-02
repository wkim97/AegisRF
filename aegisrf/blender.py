import json
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torchvision

from .fields import PositionalEncoding
from .rendering import Query

CLASSES = ('chair', 'drums', 'ficus', 'hotdog', 'lego', 'materials', 'mic', 'ship')
NEAR, FAR = 2., 6.
IN_PTS, IN_VIEWS = 63, 27


def load_blender(root, scene, split, res=224):
    with open(os.path.join(root, scene, f'transforms_{split}.json')) as f:
        meta = json.load(f)
    imgs, poses = [], []
    for frame in meta['frames']:
        img = imageio.imread(os.path.join(root, scene, frame['file_path'] + '.png')).astype(np.float32) / 255.
        imgs.append(cv2.resize(img, (res, res), interpolation=cv2.INTER_AREA))
        poses.append(np.array(frame['transform_matrix'], dtype=np.float32))
    imgs = np.stack(imgs)
    imgs = imgs[..., :3] * imgs[..., 3:] + (1. - imgs[..., 3:])
    focal = .5 * img.shape[1] / np.tan(.5 * float(meta['camera_angle_x'])) * res / img.shape[1]
    return torch.from_numpy(imgs), torch.from_numpy(np.stack(poses)), focal


def blender_query(device, chunk=65536):
    return Query(PositionalEncoding(10).to(device), PositionalEncoding(4).to(device), chunk=chunk)


class Classifier(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.net = torchvision.models.vit_b_16(num_classes=len(CLASSES))
        if weights is not None:
            self.net.load_state_dict(torch.load(weights, map_location='cpu'))

    def forward(self, rgb):
        return self.net(rgb.clamp(0, 1).flip(1) * 255)
