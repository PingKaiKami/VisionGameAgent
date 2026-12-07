"""merge_state must reproduce what a PEFT LoRA layer computes."""
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from merge_lora import merge_state  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 6)

    def forward(self, x):
        return self.proj(x)


def test_merge_matches_peft_forward():
    torch.manual_seed(0)
    base = Tiny()
    peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=16, target_modules=["proj"]))
    for name, p in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p)
    x = torch.randn(3, 8)
    with torch.no_grad():
        expected = peft_model(x)
        state = merge_state(dict(peft_model.state_dict()), alpha=16, r=4)
        plain = Tiny()
        plain.load_state_dict(state)
        torch.testing.assert_close(plain(x), expected)
