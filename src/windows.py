"""Window generation, batched GPU cropping, and coordinate mapping utilities."""
from typing import List, Tuple
import torch
import torch.nn.functional as F


def get_grid_windows(
    height: int,
    width: int,
    grid_n: int = 3,
    win_frac: float = 0.5,
) -> List[Tuple[int, int, int, int]]:
    """Return grid_n x grid_n overlapping windows as (y1, x1, y2, x2) in pixel coords.

    Default grid_n=3, win_frac=0.5 gives window size (H/2, W/2) with starts at 0, 1/4, 1/2.
    """
    win_h = max(1, int(round(height * win_frac)))
    win_w = max(1, int(round(width * win_frac)))

    if grid_n == 1:
        ys = [(height - win_h) // 2]
        xs = [(width - win_w) // 2]
    else:
        max_y = max(0, height - win_h)
        max_x = max(0, width - win_w)
        ys = [int(round(max_y * i / (grid_n - 1))) for i in range(grid_n)]
        xs = [int(round(max_x * j / (grid_n - 1))) for j in range(grid_n)]

    windows: List[Tuple[int, int, int, int]] = []
    for y1 in ys:
        for x1 in xs:
            y2 = min(height, y1 + win_h)
            x2 = min(width, x1 + win_w)
            windows.append((y1, x1, y2, x2))
    return windows


def get_centered_window(
    cy: float,
    cx: float,
    height: int,
    width: int,
    win_frac: float = 0.5,
) -> Tuple[int, int, int, int]:
    """Return a single window (y1, x1, y2, x2) centered at (cy, cx), clamped inside image."""
    win_h = max(1, int(round(height * win_frac)))
    win_w = max(1, int(round(width * win_frac)))
    y1 = int(round(cy - win_h / 2.0))
    x1 = int(round(cx - win_w / 2.0))
    y1 = max(0, min(height - win_h, y1))
    x1 = max(0, min(width - win_w, x1))
    return (y1, x1, y1 + win_h, x1 + win_w)


def build_global_and_crop_batch(
    img_tensor_chw: torch.Tensor,
    windows: List[Tuple[int, int, int, int]],
    input_size: int = 352,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Given an unnormalized float32 RGB image tensor (3, H, W) in [0, 1] on GPU/CPU,
    return normalized batch (1 + len(windows), 3, input_size, input_size):
    index 0 is global image, indices 1..K are cropped windows resized from native res.
    """
    device = img_tensor_chw.device
    img_4d = img_tensor_chw.unsqueeze(0)  # (1, 3, H, W)
    crops = [
        F.interpolate(img_4d, size=(input_size, input_size), mode="bilinear", align_corners=False)
    ]
    for (y1, x1, y2, x2) in windows:
        crop = img_4d[:, :, y1:y2, x1:x2]
        crops.append(
            F.interpolate(crop, size=(input_size, input_size), mode="bilinear", align_corners=False)
        )
    batch = torch.cat(crops, dim=0)  # (1+K, 3, S, S)
    mean_t = torch.tensor(mean, device=device, dtype=batch.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=batch.dtype).view(1, 3, 1, 1)
    return (batch - mean_t) / std_t


def normalize_resized_image(
    img_tensor_chw: torch.Tensor,
    input_size: int,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Resize and ImageNet-normalize a single (3, H, W) float [0, 1] tensor to (1, 3, S, S)."""
    device = img_tensor_chw.device
    x = F.interpolate(
        img_tensor_chw.unsqueeze(0),
        size=(input_size, input_size),
        mode="bilinear",
        align_corners=False,
    )
    mean_t = torch.tensor(mean, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean_t) / std_t
