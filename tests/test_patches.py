import copy

import pytest
import torch
from transformers.models.qwen2_vl import modeling_qwen2_vl

from showui_game.patches import blockwise_vision_sdpa_forward

ORIGINAL_FORWARD = modeling_qwen2_vl.VisionSdpaAttention.forward


@pytest.mark.parametrize("segments", [[37], [20, 13, 8]])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_blockwise_matches_masked_sdpa(segments, device):
    torch.manual_seed(0)
    dim, heads = 64, 4
    attn = modeling_qwen2_vl.VisionSdpaAttention(dim, num_heads=heads).to(device).float().eval()
    seq = sum(segments)
    hidden = torch.randn(seq, dim, device=device)
    cu_seqlens = torch.tensor([0] + list(torch.tensor(segments).cumsum(0)), device=device, dtype=torch.int32)
    rotary = torch.randn(seq, dim // heads // 2, device=device)

    with torch.no_grad():
        expected = ORIGINAL_FORWARD(attn, hidden, cu_seqlens, rotary)
        actual = blockwise_vision_sdpa_forward(copy.deepcopy(attn), hidden, cu_seqlens, rotary)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


SHOWUI_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1] / "third_party" / "ShowUI"


@pytest.mark.parametrize("module_name", ["model.showui.modeling_showui", "model.qwen2_vl.modeling_qwen2_vl"])
@pytest.mark.parametrize("cls_name", ["VisionSdpaAttention", "VisionAttention"])
@pytest.mark.parametrize("segments", [[37], [20, 13, 8]])
def test_showui_patch_matches_original(module_name, cls_name, segments):
    import importlib
    import sys

    sys.path.insert(0, str(SHOWUI_ROOT))
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    original = cls.forward

    torch.manual_seed(0)
    dim, heads = 64, 4
    attn = cls(dim, num_heads=heads).float().eval()
    seq = sum(segments)
    hidden = torch.randn(seq, dim)
    cu_seqlens = torch.tensor([0] + list(torch.tensor(segments).cumsum(0)), dtype=torch.int32)
    rotary = torch.randn(seq, dim // heads // 2)

    from showui_game.patches import patch_showui_vision_attention
    try:
        with torch.no_grad():
            expected = original(attn, hidden, cu_seqlens, rotary)
            assert f"{module_name}.{cls_name}" in patch_showui_vision_attention()
            actual = cls.forward(attn, hidden, cu_seqlens, rotary)
    finally:
        cls.forward = original
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
