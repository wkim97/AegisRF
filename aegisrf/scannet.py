import glob
import json
import os

import cv2
import numpy as np
import torch

from .fields import PositionalEncoding
from .rendering import Query, rays_scannet

IN_PTS, IN_VIEWS, CAM_DIM = 57, 7, 4


def load_scene(scene_dir):
    with open(os.path.join(scene_dir, 'transforms_train.json')) as f:
        meta = json.load(f)
    imgs, poses, intrinsics = [], [], []
    for frame in meta['frames']:
        img = cv2.imread(os.path.join(scene_dir, frame['file_path']), cv2.IMREAD_COLOR)
        imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.)
        poses.append(np.array(frame['transform_matrix'], dtype=np.float32))
        intrinsics.append(np.array([frame['fx'], frame['fy'], frame['cx'], frame['cy']], dtype=np.float32))
    return dict(images=torch.from_numpy(np.stack(imgs)), poses=torch.from_numpy(np.stack(poses)),
                intrinsics=torch.from_numpy(np.stack(intrinsics)), near=float(meta['near']), far=float(meta['far']))


def nerf_checkpoint(scene_dir):
    return sorted(glob.glob(os.path.join(scene_dir, 'checkpoint', '*.tar')))[-1]


def scannet_query(scene, device, chunk=262144):
    images = scene['images']
    pts = []
    for c2w, intrinsic in zip(scene['poses'], scene['intrinsics']):
        rays_o, rays_d = rays_scannet(images.shape[1], images.shape[2], intrinsic, c2w)
        pts.append((rays_o + rays_d * scene['far']).reshape(-1, 3))
    pts = torch.cat(pts)
    lo, hi = pts.amin(0), pts.amax(0)
    return Query(PositionalEncoding(9, scale=np.pi).to(device), PositionalEncoding(0).to(device),
                 center=((hi + lo) / 2.).to(device), scale=(2. / (hi - lo).max()).item(), chunk=chunk)


def load_rpn_scene(rpn_data_dir, scene_id, max_res=160):
    feat = np.load(os.path.join(rpn_data_dir, 'features', f'{scene_id}.npz'))
    lo, hi = torch.from_numpy(feat['bbox_min']).float(), torch.from_numpy(feat['bbox_max']).float()
    res = ((hi - lo) / (hi - lo).max() * max_res).round().int().tolist()
    axes = [torch.linspace(lo[k], hi[k], res[k]) for k in range(3)]
    z, y, x = torch.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
    xyz = torch.stack([x, y, z], -1).reshape(-1, 3)
    boxes = torch.from_numpy(np.load(os.path.join(rpn_data_dir, 'obb', f'{scene_id}.npy')))
    return xyz, res, boxes


def to_rpn_grid(rgb, sigma, res):
    alpha = (1. - torch.exp(-sigma.clamp(min=0) / 100.)).clamp(0., 1.)
    return torch.cat([rgb, alpha[:, None]], -1).reshape(res[2], res[1], res[0], 4).permute(3, 2, 1, 0)


def frustum_mask(xyz, res, scene):
    H, W = scene['images'].shape[1:3]
    mask = torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)
    for c2w, (fx, fy, cx, cy) in zip(scene['poses'].to(xyz), scene['intrinsics'].tolist()):
        p = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
        depth = -p[:, 2]
        u = cx + fx * p[:, 0] / depth
        v = cy - fy * p[:, 1] / depth
        mask |= (depth > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return mask.reshape(res[2], res[1], res[0]).permute(2, 1, 0)
