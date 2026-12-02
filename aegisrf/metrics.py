import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity
from torchmetrics.functional import structural_similarity_index_measure


def psnr(img, target):
    return (-10. * torch.log10(((img - target) ** 2).mean())).item()


class ImageMetrics:
    def __init__(self, task, device='cuda'):
        self.task = task
        self.lpips = lpips.LPIPS(net='vgg' if task == 'classification' else 'alex', verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, img, target):
        x, y = img.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
        if self.task == 'classification':
            ssim = structural_similarity_index_measure(x, y).item()
        else:
            ssim = structural_similarity(img.cpu().numpy(), target.cpu().numpy(), data_range=1., channel_axis=-1)
        return {'psnr': psnr(img, target), 'ssim': float(ssim), 'lpips': self.lpips(x, y, normalize=True).item()}


def mean_dict(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}
