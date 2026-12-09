"""Budget-matched random token selection: the control arm for RQ2.

ShowUI's `--uigraph_rand` flag is parsed and forwarded to the image processor, but the pinned code
(commit 21ed7cb) never reads it, so it does nothing. To test whether the *UI graph* matters (and not just
dropping tokens), the control keeps exactly as many visual tokens as UI-guided selection would, chosen
uniformly at random over all visual tokens and ignoring the components. Text tokens are always kept.
"""
from __future__ import annotations

import torch

# Paper (App. B.1, Tab. h): "cross-layer insertion", i.e. token selection in every other decoder layer,
# 14 of Qwen2-VL-2B's 28. Written in ShowUI's `--lm_skip_layer` syntax ([start, end, on], 1-indexed).
CROSS_LAYERS = ",".join(f"[{i},{i},1]" for i in range(1, 29, 2))
ALL_LAYERS = "[1,28,1]"
NO_LAYERS = "[1,28,0]"


def random_budget_mask(select_mask: torch.Tensor, patch_pos: torch.Tensor,
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """select_mask, patch_pos: 1-D tensors over the sequence (patch_pos == -1 marks non-visual tokens)."""
    visual = patch_pos != -1
    budget = int((select_mask.bool() & visual).sum())
    positions = visual.nonzero(as_tuple=True)[0]
    keep = positions[torch.randperm(len(positions), generator=generator)[:budget]]
    mask = ~visual
    mask[keep] = True
    return mask


def patch_processor_random_selection(processor_cls, seed: int = 0) -> None:
    """Make processor_cls.__call__ replace its UI-guided select_mask with a budget-matched random one."""
    original = processor_cls.__call__
    generator = torch.Generator().manual_seed(seed)

    def __call__(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        if "select_mask" in out and "patch_pos" in out:
            out["select_mask"] = random_budget_mask(out["select_mask"][0], out["patch_pos"][0],
                                                    generator).unsqueeze(0)
        return out

    processor_cls.__call__ = __call__
