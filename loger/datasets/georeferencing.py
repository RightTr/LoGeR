"""DOP pixel-center convention: u right, v down, bounds describe pixel edges."""
import torch


def world_to_dop_from_bounds(bounds, size_hw):
    bounds = torch.as_tensor(bounds, dtype=torch.float64)
    hw = torch.as_tensor(size_hw, dtype=torch.float64)
    xmin, ymin, xmax, ymax = bounds.unbind(-1)
    h, w = hw.unbind(-1)
    sx, sy = w / (xmax - xmin), h / (ymax - ymin)
    zero, one = torch.zeros_like(sx), torch.ones_like(sx)
    return torch.stack((sx, zero, -xmin * sx - .5,
                        zero, -sy, ymax * sy - .5,
                        zero, zero, one), -1).reshape(*sx.shape, 3, 3).float()


def transform_xy(xy, matrix):
    """Batched affine map for [B,...,2]; matrix [B,3,3]."""
    shape = xy.shape
    flat = xy.float().reshape(shape[0], -1, 2)
    return (flat @ matrix[:, :2, :2].transpose(-1, -2) + matrix[:, None, :2, 2]).reshape(shape)
