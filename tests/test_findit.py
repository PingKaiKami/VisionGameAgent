import random

from showui_game.findit import HEIGHT, PRESETS, WIDTH, Game, make_scene, render
from showui_game.findit.perception import locate


def test_scene_targets_unique_and_objects_disjoint():
    for preset, cfg in PRESETS.items():
        for seed in range(30):
            objs, targets, _ = make_scene(preset, seed)
            assert len(objs) == cfg["n"]
            names = [o.name for o in objs]
            for t in targets:
                assert names.count(objs[t].name) == 1
            for a in objs:
                assert 0 <= a.x and a.x + a.w <= WIDTH and 50 <= a.y and a.y + a.h <= HEIGHT
                for b in objs:
                    if a.id < b.id:
                        assert (a.x + a.w <= b.x or b.x + b.w <= a.x or a.y + a.h <= b.y or b.y + b.h <= a.y)


def test_scenes_are_deterministic_and_differ_across_presets():
    a = make_scene("medium", 3)[0]
    assert [o.name for o in a] == [o.name for o in make_scene("medium", 3)[0]]
    assert [o.name for o in make_scene("easy", 3)[0][:5]] != [o.name for o in make_scene("hard", 3)[0][:5]]


def test_game_rules():
    g = Game.new("easy", 1)
    t = g.target
    assert g.click(5, 5) == "miss" and g.lives == 2
    x0, y0, x1, y1 = t.box
    assert g.click((x0 + x1) / 2, (y0 + y1) / 2) == "hit"
    assert t.id in g.found and g.target.id != t.id
    while not g.over:
        x0, y0, x1, y1 = g.target.box
        g.click(x0, y0)
    assert g.won and g.click(1, 1) == "over"


def test_hard_scene_has_near_miss_distractors():
    objs, targets, _ = make_scene("hard", 5)
    t = objs[targets[0]]
    others = [o for o in objs if o.id != t.id]
    assert any(o.shape == t.shape for o in others) and any(o.color == t.color for o in others)


def test_rule_perception_finds_targets_in_default_style():
    hits = n = 0
    for preset in PRESETS:
        for seed in range(8):
            g = Game.new(preset, 500 + seed)
            point, _ = locate(render(g), g.target.name)
            n += 1
            hits += point is not None and g.target.contains(point[0] * WIDTH, point[1] * HEIGHT)
    assert hits / n >= 0.9
