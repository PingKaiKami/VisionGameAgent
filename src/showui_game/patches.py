"""Memory fixes for running Qwen2-VL / ShowUI on a 12GB GPU.

transformers 4.47 `VisionSdpaAttention` builds a dense [1, N, N] boolean block-diagonal mask
(one block per image, from `cu_seqlens`) and passes it to `scaled_dot_product_attention`.
With an explicit mask, PyTorch cannot use its flash / memory-efficient kernels, so memory
grows as O(N^2) in the number of vision patches (N = 4 x visual tokens; ~5k for a 1344-token
screenshot), which overflows 12GB and makes Windows spill into system RAM.

Attention restricted to a block-diagonal mask is exactly attention computed independently
inside each block, so we run SDPA once per block without a mask. The math is identical;
only the kernel changes (verified by tests/test_patches.py).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def blockwise_vision_sdpa_forward(
    self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, rotary_pos_emb: torch.Tensor = None,
    apply_rotary_pos_emb_vision=None,
) -> torch.Tensor:
    if apply_rotary_pos_emb_vision is None:
        from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_rotary_pos_emb_vision

    seq_length = hidden_states.shape[0]
    q, k, v = (
        self.qkv(hidden_states)
        .reshape(seq_length, 3, self.num_heads, -1)
        .permute(1, 0, 2, 3)
        .unbind(0)
    )
    q = apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
    k = apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0)

    # [heads, seq, head_dim]
    q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    bounds = cu_seqlens.tolist()
    outputs = [
        F.scaled_dot_product_attention(
            q[:, start:end].unsqueeze(0), k[:, start:end].unsqueeze(0), v[:, start:end].unsqueeze(0),
            dropout_p=0.0,
        ).squeeze(0)
        for start, end in zip(bounds[:-1], bounds[1:])
    ]
    attn_output = torch.cat(outputs, dim=1).transpose(0, 1).reshape(seq_length, -1)
    return self.proj(attn_output)


def patch_qwen2vl_vision_sdpa() -> None:
    """Replace transformers' Qwen2-VL vision SDPA forward with the blockwise version."""
    from transformers.models.qwen2_vl import modeling_qwen2_vl

    modeling_qwen2_vl.VisionSdpaAttention.forward = blockwise_vision_sdpa_forward


SHOWUI_MODEL_MODULES = ("model.showui.modeling_showui", "model.qwen2_vl.modeling_qwen2_vl")


def patch_showui_vision_attention() -> list[str]:
    """Apply the same fix to ShowUI's forked model code (third_party/ShowUI/model/...), used by train.py.

    Both the "sdpa" and the "eager" vision attention classes build the dense N x N mask, so both are
    replaced. Each module keeps its own `apply_rotary_pos_emb_vision`. ShowUI's repo root must be on
    sys.path. Returns the patched class names.
    """
    import importlib

    patched = []
    for name in SHOWUI_MODEL_MODULES:
        module = importlib.import_module(name)
        rope = module.apply_rotary_pos_emb_vision

        def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, _rope=rope):
            return blockwise_vision_sdpa_forward(self, hidden_states, cu_seqlens, rotary_pos_emb, _rope)

        for cls_name in ("VisionSdpaAttention", "VisionAttention"):
            getattr(module, cls_name).forward = forward
            patched.append(f"{name}.{cls_name}")
    return patched


def patch_showui_labelled_loss() -> None:
    """Compute ShowUI's LM head and cross-entropy only at labelled positions during training.

    ShowUIForConditionalGeneration.forward runs lm_head over every token, upcasts the logits to float32 and
    makes a shifted copy before CrossEntropyLoss. With multi-turn grounding samples (num_turn=100, up to
    ~6K tokens) and a 152K vocabulary that is ~10GB for one sample, although only the answer tokens carry
    labels. CrossEntropyLoss(ignore_index=-100, mean) gives ignored positions zero loss and zero gradient,
    so evaluating the head only where shift_labels != -100 yields the same loss and the same gradients.
    Inference and calls without labels are unchanged. ShowUI's repo root must be on sys.path.
    """
    from torch.nn import CrossEntropyLoss
    from model.showui import modeling_showui

    cls = modeling_showui.ShowUIForConditionalGeneration
    if getattr(cls.forward, "_labelled_loss", False):
        return
    original = cls.forward

    def forward(self, *args, labels=None, **kwargs):
        if labels is None:
            return original(self, *args, **kwargs)
        head = self.lm_head
        captured = {}

        def capture(hidden_states, *_a, **_k):
            captured["h"] = hidden_states
            return hidden_states.new_zeros(hidden_states.shape[:-1] + (1,))  # placeholder logits

        head.forward = capture
        try:
            out = original(self, *args, labels=None, **kwargs)
        finally:
            del head.forward  # back to the class's (or PEFT's) forward
        hidden = captured["h"][..., :-1, :]
        shift_labels = labels[..., 1:].to(hidden.device)
        keep = shift_labels != -100
        logits = head(hidden[keep]).float()
        loss = CrossEntropyLoss()(logits, shift_labels[keep])
        out["loss"] = loss
        out["logits"] = None
        return out

    forward._labelled_loss = True
    cls.forward = forward
