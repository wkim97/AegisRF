import math

import torch
import torch.nn.functional as F


def rays_blender(H, W, focal, c2w):
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    dirs = torch.stack([(i - .5 * W) / focal, -(j - .5 * H) / focal, -torch.ones_like(i)], -1).to(c2w)
    rays_d = (dirs[..., None, :] * c2w[:3, :3]).sum(-1)
    return c2w[:3, 3].expand(rays_d.shape), rays_d


def rays_scannet(H, W, intrinsic, c2w):
    fx, fy, cx, cy = intrinsic.tolist()
    j, i = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing='ij')
    dirs = torch.stack([(i + .5 - cx) / fx, (H - (j + .5) - cy) / fy, -torch.ones_like(i)], -1).to(c2w)
    rays_d = (dirs[..., None, :] * c2w[:3, :3]).sum(-1)
    return c2w[:3, 3].expand(rays_d.shape), rays_d


class Query:
    def __init__(self, pos_enc, dir_enc, center=None, scale=None, chunk=65536):
        self.pos_enc, self.dir_enc = pos_enc, dir_enc
        self.center, self.scale = center, scale
        self.chunk = chunk

    def __call__(self, model, pts, viewdirs, cam=None):
        x = pts.reshape(-1, 3)
        if self.center is not None:
            x = (x - self.center) * self.scale
        h_pts = self.pos_enc(x)
        h_views = self.dir_enc(viewdirs.expand(pts.shape).reshape(-1, 3))
        if cam is not None:
            h_views = torch.cat([h_views, cam.expand(h_views.shape[0], -1)], -1)
        out = torch.cat([model(h_pts[i:i + self.chunk], h_views[i:i + self.chunk])
                         for i in range(0, h_pts.shape[0], self.chunk)])
        return out.reshape(*pts.shape[:-1], -1)


def composite(raw, z_vals, rays_d, white_bkgd=False):
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    dists = torch.cat([dists, torch.full_like(dists[..., :1], 1e10)], -1) * rays_d.norm(dim=-1, keepdim=True)
    alpha = 1. - torch.exp(-F.relu(raw[..., 3]) * dists)
    trans = torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1. - alpha + 1e-10], -1), -1)[..., :-1]
    weights = alpha * trans
    rgb = (weights[..., None] * torch.sigmoid(raw[..., :3])).sum(-2)
    if white_bkgd:
        rgb = rgb + (1. - weights.sum(-1, keepdim=True))
    return rgb, weights


def render_uniform(query, model, rays_o, rays_d, near, far, n_samples, perturb=False, white_bkgd=False, cam=None):
    t = torch.linspace(0., 1., n_samples, device=rays_o.device)
    z_vals = (near * (1. - t) + far * t).expand(rays_o.shape[0], n_samples)
    if perturb:
        mids = .5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], -1)
        lower = torch.cat([z_vals[..., :1], mids], -1)
        z_vals = lower + (upper - lower) * torch.rand_like(z_vals)
    pts = rays_o[:, None] + rays_d[:, None] * z_vals[..., None]
    raw = query(model, pts, F.normalize(rays_d, dim=-1)[:, None], cam)
    return composite(raw, z_vals, rays_d, white_bkgd)[0]


def quadratic_samples(near, far, n):
    x = torch.linspace(0, 1, n)
    a = (far - near) / 1.2
    return a * x.pow(2) + 0.2 * a * x + near


def sample_pdf(bins, weights, n_samples, det=True):
    weights = weights + 1e-5
    cdf = torch.cumsum(weights / weights.sum(-1, keepdim=True), -1)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
    if det:
        u = torch.linspace(0., 1., n_samples, device=bins.device).expand(*cdf.shape[:-1], n_samples).contiguous()
    else:
        u = torch.rand(*cdf.shape[:-1], n_samples, device=bins.device)
    inds = torch.searchsorted(cdf, u, right=True)
    inds_g = torch.stack([(inds - 1).clamp(min=0), inds.clamp(max=cdf.shape[-1] - 1)], -1)
    shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(shape), 2, inds_g)
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    return bins_g[..., 0] + (u - cdf_g[..., 0]) / denom * (bins_g[..., 1] - bins_g[..., 0])


def render_depth_guided(query, model, rays_o, rays_d, near, far, z_fixed, cam=None):
    n_rays, n = rays_o.shape[0], z_fixed.shape[0]
    viewdirs = F.normalize(rays_d, dim=-1)[:, None]

    z1 = z_fixed.expand(n_rays, n)
    raw1 = query(model, rays_o[:, None] + rays_d[:, None] * z1[..., None], viewdirs, cam)
    w = composite(raw1, z1, rays_d)[1]
    depth = (w * z1).sum(-1)
    std = ((z1 - depth[:, None]).pow(2) * w).sum(-1).sqrt().clamp(min=(z_fixed[-1] - z_fixed[-2]).item())

    low, high = depth - 3. * std, depth + 3. * std
    t = torch.linspace(0., 1., n, device=rays_o.device)
    edges = (low[:, None] * (1. - t) + high[:, None] * t).clamp(near, far)
    factor = (edges[:, 1:] - edges[:, :-1]) / ((high - low) / (n - 1))[:, None]
    x = torch.linspace(-3., 3., n - 1, device=rays_o.device)
    z2 = sample_pdf(edges, factor * (1. / math.sqrt(2 * math.pi) * torch.exp(-0.5 * x.pow(2))), n)
    raw2 = query(model, rays_o[:, None] + rays_d[:, None] * z2[..., None], viewdirs, cam)

    z_vals, order = torch.cat([z1, z2], -1).sort(-1)
    raw = torch.gather(torch.cat([raw1, raw2], 1), 1, order[..., None].expand(-1, -1, 4))
    return composite(raw, z_vals, rays_d)[0]


def render_image(render_fn, rays_o, rays_d, chunk):
    shape = rays_o.shape[:-1]
    rays_o, rays_d = rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)
    rgb = torch.cat([render_fn(rays_o[i:i + chunk], rays_d[i:i + chunk]) for i in range(0, rays_o.shape[0], chunk)])
    return rgb.reshape(*shape, 3)
