"""Clean wrapper around official SINet-V2 with feature extraction hooks and calibration support."""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

SINET_ROOT = Path(__file__).resolve().parent.parent / "third_party" / "SINet-V2"
if str(SINET_ROOT) not in sys.path:
    sys.path.insert(0, str(SINET_ROOT))

from lib.Network_Res2Net_GRA_NCD import Network  # noqa: E402


class SINetV2Wrapper(nn.Module):
    """Wraps official SINet-V2 without modifying original weights or behavior."""

    def __init__(self, weights_path: str | Path, device: str = "cuda"):
        super().__init__()
        self.net = Network(imagenet_pretrained=False)
        state = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        self.net.load_state_dict(state)
        self.net.to(device)
        self.net.eval()

    def forward_full(
        self,
        x: torch.Tensor,
        return_backbone: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run exact official SINet-V2 forward pass and return final logits S_3_pred + multi-scale features."""
        m = self.net
        h = m.resnet.conv1(x)
        h = m.resnet.bn1(h)
        h = m.resnet.relu(h)
        h = m.resnet.maxpool(h)
        x1 = m.resnet.layer1(h)
        x2 = m.resnet.layer2(x1)
        x3 = m.resnet.layer3(x2)
        x4 = m.resnet.layer4(x3)

        x2_rfb = m.rfb2_1(x2)
        x3_rfb = m.rfb3_1(x3)
        x4_rfb = m.rfb4_1(x4)

        S_g = m.NCD(x4_rfb, x3_rfb, x2_rfb)
        S_g_pred = F.interpolate(S_g, scale_factor=8, mode="bilinear")

        guidance_g = F.interpolate(S_g, scale_factor=0.25, mode="bilinear")
        ra4_feat = m.RS5(x4_rfb, guidance_g)
        S_5 = ra4_feat + guidance_g
        S_5_pred = F.interpolate(S_5, scale_factor=32, mode="bilinear")

        guidance_5 = F.interpolate(S_5, scale_factor=2, mode="bilinear")
        ra3_feat = m.RS4(x3_rfb, guidance_5)
        S_4 = ra3_feat + guidance_5
        S_4_pred = F.interpolate(S_4, scale_factor=16, mode="bilinear")

        guidance_4 = F.interpolate(S_4, scale_factor=2, mode="bilinear")
        ra2_feat = m.RS3(x2_rfb, guidance_4)
        S_3 = ra2_feat + guidance_4
        S_3_pred = F.interpolate(S_3, scale_factor=8, mode="bilinear")

        feats: Dict[str, torch.Tensor] = {
            "x2_rfb": x2_rfb,
            "x3_rfb": x3_rfb,
            "x4_rfb": x4_rfb,
            "S_g": S_g,
            "S_5": S_5,
            "S_4": S_4,
            "S_3": S_3,
            "S_g_pred": S_g_pred,
        }
        if return_backbone:
            feats["x2"] = x2
            feats["x3"] = x3
            feats["x4"] = x4
        return S_3_pred, feats

    @torch.no_grad()
    def predict_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Fast forward returning only final logits (B, 1, H, W)."""
        _, _, _, s3_pred = self.net(x)
        return s3_pred


def logits_to_prob_minmax(logits_hw: torch.Tensor) -> torch.Tensor:
    """Official MyTesting.py post-processing: sigmoid then per-image min-max normalization."""
    p = torch.sigmoid(logits_hw)
    p_min = p.min()
    p_max = p.max()
    return (p - p_min) / (p_max - p_min + 1e-8)


def logits_to_prob_raw(logits_hw: torch.Tensor) -> torch.Tensor:
    """Raw calibrated probability without min-max stretching."""
    return torch.sigmoid(logits_hw)
