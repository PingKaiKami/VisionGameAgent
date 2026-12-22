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


def test_labelled_loss_matches_full_loss():
    import sys
    sys.path.insert(0, str(SHOWUI_ROOT))
    from model.showui import modeling_showui
    from showui_game.patches import patch_showui_labelled_loss

    cfg = modeling_showui.Qwen2VLConfig(
        vocab_size=97, image_token_id=95, video_token_id=96, vision_start_token_id=94, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=256, rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1]},
        vision_config={"depth": 1, "embed_dim": 32, "hidden_size": 32, "num_heads": 4, "in_chans": 3,
                       "patch_size": 14, "spatial_merge_size": 2, "temporal_patch_size": 2},
    )
    torch.manual_seed(0)
    model = modeling_showui.ShowUIForConditionalGeneration(cfg).float().train()
    ids = torch.randint(0, 90, (1, 40))
    labels = ids.clone()
    labels[:, :25] = -100
    labels[:, 31:33] = -100

    def run():
        model.zero_grad()
        loss = model(input_ids=ids, labels=labels).loss
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]

    expected_loss, expected_grads = run()
    original = modeling_showui.ShowUIForConditionalGeneration.forward
    try:
        patch_showui_labelled_loss()
        actual_loss, actual_grads = run()
        assert model(input_ids=ids).logits.shape == (1, 40, 97)  # no labels: untouched
    finally:
        modeling_showui.ShowUIForConditionalGeneration.forward = original
    torch.testing.assert_close(actual_loss, expected_loss)
    assert len(actual_grads) == len(expected_grads)
    for a, e in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, e, rtol=1e-5, atol=1e-6)
