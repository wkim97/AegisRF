import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class PositionalEncoding(nn.Module):
    def __init__(self, n_freqs, scale=1.0):
        super().__init__()
        self.register_buffer('freqs', scale * 2.0 ** torch.arange(n_freqs, dtype=torch.float32), persistent=False)

    def forward(self, x):
        xf = x[..., None, :] * self.freqs[:, None]
        return torch.cat([x, torch.stack([torch.sin(xf), torch.cos(xf)], -2).flatten(-3)], -1)


def dense(in_dim, out_dim, activation='relu'):
    layer = nn.Linear(in_dim, out_dim)
    nn.init.xavier_uniform_(layer.weight, gain=nn.init.calculate_gain(activation))
    nn.init.zeros_(layer.bias)
    return layer


class NeRF(nn.Module):
    def __init__(self, in_pts, in_views, depth=8, width=256, skips=(4,), softplus_density=False):
        super().__init__()
        self.skips = skips
        self.softplus_density = softplus_density
        self.pts_linears = nn.ModuleList(
            [nn.Linear(in_pts, width)] +
            [nn.Linear(width + (in_pts if i in skips else 0), width) for i in range(depth - 1)])
        self.alpha_linear = nn.Linear(width, 1)
        self.feature_linear = nn.Linear(width, width)
        self.views_linears = nn.ModuleList([nn.Linear(in_views + width, width // 2)])
        self.rgb_linear = nn.Linear(width // 2, 3)

    def features(self, h_pts, h_views):
        h = h_pts
        for i, layer in enumerate(self.pts_linears):
            h = F.relu(layer(h))
            if i in self.skips:
                h = torch.cat([h_pts, h], -1)
        sigma = self.alpha_linear(h)
        h = torch.cat([self.feature_linear(h), h_views], -1)
        h = F.relu(self.views_linears[0](h))
        return self.rgb_linear(h), sigma

    def forward(self, h_pts, h_views):
        rgb, sigma = self.features(h_pts, h_views)
        if self.softplus_density:
            sigma = F.softplus(sigma, beta=10)
        return torch.cat([rgb, sigma], -1)


class PerturbationField(nn.Module):
    def __init__(self, in_pts, in_views, depth=4, width=256):
        super().__init__()
        self.pts_linears = nn.ModuleList([dense(in_pts, width)] + [dense(width, width) for _ in range(depth - 1)])
        self.alpha_linear = dense(width, 1, 'linear')
        self.feature_linear = dense(width, width, 'linear')
        self.views_linear = dense(in_views + width, width // 2)
        self.rgb_linear = dense(width // 2, 3, 'linear')

    def forward(self, h_pts, h_views):
        h = h_pts
        for layer in self.pts_linears:
            h = F.relu(layer(h))
        delta_sigma = self.alpha_linear(h)
        h = F.relu(self.views_linear(torch.cat([self.feature_linear(h), h_views], -1)))
        return self.rgb_linear(h), delta_sigma


class SensitivityField(nn.Module):
    def __init__(self, in_pts, depth=4, width=256):
        super().__init__()
        self.pts_linears = nn.ModuleList([dense(in_pts, width)] + [dense(width, width) for _ in range(depth - 1)])
        self.out_linear = dense(width, 1, 'linear')

    def forward(self, h_pts):
        h = h_pts
        for layer in self.pts_linears:
            h = F.relu(layer(h))
        return torch.sigmoid(self.out_linear(h))


class AegisRF(nn.Module):
    def __init__(self, nerf, in_pts, in_views, depth=4, width=256):
        super().__init__()
        self.nerf = nerf.requires_grad_(False)
        self.perturbation = PerturbationField(in_pts, in_views, depth, width)
        self.sensitivity = SensitivityField(in_pts, depth, width)
        self.register_buffer('sigma_bar', torch.zeros(()))
        self.track_sigma_bar = False

    def trainable_parameters(self):
        return list(self.perturbation.parameters()) + list(self.sensitivity.parameters())

    def forward(self, h_pts, h_views):
        with torch.no_grad():
            rgb, sigma = self.nerf.features(h_pts, h_views)
            if self.track_sigma_bar:
                self.sigma_bar.copy_(torch.maximum(self.sigma_bar, sigma.max()))
        if torch.is_grad_enabled():
            delta_rgb, delta_sigma = checkpoint(self.perturbation, h_pts, h_views, use_reentrant=False)
            s = checkpoint(self.sensitivity, h_pts, use_reentrant=False)
        else:
            delta_rgb, delta_sigma = self.perturbation(h_pts, h_views)
            s = self.sensitivity(h_pts)
        bound = (1. - s) * self.sigma_bar.clone()
        delta_sigma = bound * torch.tanh(delta_sigma * (sigma > 0) / (bound + 1e-6))
        return torch.cat([rgb + delta_rgb, F.softplus(sigma + delta_sigma, beta=10)], -1)


def load_nerf(path, in_pts, in_views, softplus_density=False):
    state = torch.load(path, map_location='cpu', weights_only=False)['network_fn_state_dict']
    nerf = NeRF(in_pts, in_views, softplus_density=softplus_density)
    nerf.load_state_dict({k.removeprefix('module.'): v for k, v in state.items()})
    return nerf
