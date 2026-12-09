"""Checks on ShowUI's UI graph / token selection and on our random control (plan section 8, items 1-3)."""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

SHOWUI_ROOT = Path(__file__).resolve().parents[1] / "third_party" / "ShowUI"
sys.path.insert(0, str(SHOWUI_ROOT))

from model.showui.image_processing_showui import ShowUIImageProcessor  # noqa: E402
from model.showui.utils import get_select_mask  # noqa: E402

from showui_game.selection import random_budget_mask  # noqa: E402


def bfs_components(patches, threshold):
    """Independent re-implementation: 4-neighbour flood fill over patches with L2 diff < threshold."""
    t_, h, w = patches.shape[:3]
    labels = -np.ones((t_, h, w), dtype=int)
    nxt = 0
    for t in range(t_):
        for i in range(h):
            for j in range(w):
                if labels[t, i, j] >= 0:
                    continue
                labels[t, i, j] = nxt
                queue = deque([(i, j)])
                while queue:
                    a, b = queue.popleft()
                    for da, db in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                        x, y = a + da, b + db
                        if 0 <= x < h and 0 <= y < w and labels[t, x, y] < 0 and \
                                np.linalg.norm(patches[t, a, b] - patches[t, x, y]) < threshold:
                            labels[t, x, y] = nxt
                            queue.append((x, y))
                nxt += 1
    return labels


def same_partition(a, b):
    a, b = a.ravel(), b.ravel()
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uigraph_matches_bfs(seed):
    rng = np.random.default_rng(seed)
    # Blocky synthetic "screenshot": a few flat regions so components are non-trivial.
    base = rng.integers(0, 3, size=(1, 6, 7)).astype(float)
    patches = np.broadcast_to(base[..., None, None, None, None], (1, 6, 7, 3, 2, 2, 2)).copy()
    patches += rng.normal(0, 0.01, patches.shape)
    proc = ShowUIImageProcessor()
    got = proc._build_uigraph(patches, 1, 12, 14, 6, 7, uigraph_threshold=1.0, channel=3)
    assert same_partition(got, bfs_components(patches, 1.0))


def test_select_mask_counts():
    # components: -1 (text) x3, comp 0 x4, comp 1 x1, comp 2 x5
    pos = torch.tensor([-1, 0, 0, 0, 0, -1, 1, 2, 2, 2, 2, 2, -1])
    mask = get_select_mask(pos, skip_ratio=0.5)
    assert mask[pos == -1].all()
    assert int(mask[pos == 0].sum()) == 2          # 4 - round(2.0)
    assert int(mask[pos == 1].sum()) == 1          # singletons always kept
    assert int(mask[pos == 2].sum()) == 3          # 5 - round(2.5)=2 (banker's rounding) -> 3
    assert get_select_mask(pos, skip_ratio=0).all()  # ratio 0 keeps everything


def test_random_budget_mask_matches_budget():
    pos = torch.tensor([-1, 0, 0, 0, 0, -1, 1, 2, 2, 2, 2, 2, -1])
    ui_mask = get_select_mask(pos, skip_ratio=0.5)
    for seed in range(20):
        rnd = random_budget_mask(ui_mask, pos, torch.Generator().manual_seed(seed))
        assert rnd[pos == -1].all()
        assert int(rnd[pos != -1].sum()) == int(ui_mask[pos != -1].sum())


def test_cross_layers_select_every_other_layer():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "ShowUI"))
    from model.utils import parse_layer_type
    from showui_game.selection import ALL_LAYERS, CROSS_LAYERS, NO_LAYERS

    cross = parse_layer_type(CROSS_LAYERS, 28)
    assert cross == [1, 0] * 14 and sum(cross) == 14  # paper: cross-layer insertion, 14 layers
    assert parse_layer_type(ALL_LAYERS, 28) == [1] * 28
    assert parse_layer_type(NO_LAYERS, 28) == [0] * 28
