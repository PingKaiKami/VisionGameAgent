"""Draw the report figures for RQ1-RQ4 from the files in results/ (no numbers typed in by hand,
except the paper's own ScreenSpot scores). Writes docs/figures/*.png (300 dpi) and *.pdf.

    .venv/Scripts/python.exe scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, OUT = ROOT / "results", ROOT / "docs" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
YELLOW = "#f2a600"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei"], "font.size": 10, "axes.unicode_minus": False,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "ytick.major.size": 0, "xtick.major.size": 0,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 11,
})
SIZES = ["零樣本", "200", "1,000", "5,000"]
TAGS = ["zeroshot", "n200", "n1000", "n5000"]
PRESETS = {"easy": "簡單", "medium": "中等", "hard": "困難"}


def load(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def new(title, sub, n=1, w=7.2, h=3.8, head=1.08, **kw):
    """Figure with a left-aligned title and subtitle and room for a legend under them."""
    fig, axs = plt.subplots(1, n, figsize=(w, h), **kw)
    top = 1 - head / h
    fig.subplots_adjust(left=0.62 / w, right=1 - 0.2 / w, top=top, bottom=0.62 / h, wspace=0.16)
    fig.text(0.2 / w, 1 - 0.12 / h, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.2 / w, 1 - 0.42 / h, sub, fontsize=9.5, color=INK2, va="top")
    return fig, axs


def bar(ax, x, v, w, color, label=None, fmt="{:.1f}"):
    """Column with a rounded data end and a square base (axis limits must be set before)."""
    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    px = 3 * ax.figure.dpi / 72
    rx, ry = px * (x1 - x0) / box.width, px * (y1 - y0) / box.height
    if v > 0:
        ry = min(ry, v)
        l, r = x - w / 2, x + w / 2
        M, L, C = MPath.MOVETO, MPath.LINETO, MPath.CURVE3
        p = MPath([(l, 0), (l, v - ry), (l, v), (l + rx, v), (r - rx, v), (r, v), (r, v - ry), (r, 0), (l, 0)],
                  [M, L, C, C, L, C, C, L, MPath.CLOSEPOLY])
        ax.add_patch(PathPatch(p, facecolor=color, lw=0))
    if label is not None:
        ax.plot([], [], "s", color=color, ms=8, label=label)
    if fmt:
        ax.annotate(fmt.format(v), (x, v), (0, 3), textcoords="offset points", ha="center", fontsize=8.5)


def legend(fig, ax, ncol=4):
    h = fig.get_figheight()
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", ncol=ncol, fontsize=9.5,
               bbox_to_anchor=(0.12 / fig.get_figwidth(), 1 - 0.62 / h), handletextpad=0.4, columnspacing=1.5)


def cats(ax, names, ymax, ylabel=None, ticks=None):
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_ylim(0, ymax)
    ax.set_xticks(range(len(names)), names, color=INK)
    if ticks:
        ax.set_yticks(ticks)
    if ylabel:
        ax.set_ylabel(ylabel)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def line(ax, ys, color, label, marker="o"):
    ax.plot(range(len(ys)), ys, color=color, lw=2, marker=marker, ms=8, mec="white", mew=1.5, label=label,
            solid_capstyle="round", clip_on=False, zorder=3)


def rq1():
    s = load("screenspot_showui2b.summary.json")
    keys = ["mobile/text", "mobile/icon", "desktop/text", "desktop/icon", "web/text", "web/icon"]
    ours = [100 * s["per_group"][k] for k in keys] + [100 * s["avg_of_groups"]]
    paper = [92.3, 75.5, 76.3, 61.1, 81.7, 63.6, 75.1]  # paper, Table 2, ShowUI-2B
    fig, ax = new("RQ1　ScreenSpot 零樣本重現：平均與論文差 0.5 分", "點擊命中率（%），ShowUI-2B，1,272 筆", w=7.6)
    cats(ax, ["手機\n文字", "手機\n圖示", "桌面\n文字", "桌面\n圖示", "網頁\n文字", "網頁\n圖示", "平均"], 100, "命中率（%）")
    for i, (p, o) in enumerate(zip(paper, ours)):
        bar(ax, i - 0.18, p, 0.33, ORANGE, "論文" if i == 0 else None)
        bar(ax, i + 0.18, o, 0.33, BLUE, "我們的重現" if i == 0 else None)
    legend(fig, ax)
    save(fig, "fig1_rq1_screenspot")


def rq2_train():
    arms = {"off": "不篩選", "ui": "UI 引導", "rand": "隨機（同數量）"}
    d = {a: [100 * load(f"rq2_{a}{s}.summary.json")["avg_of_groups"] for s in ("", "_s1", "_s2", "_s3", "_s4")]
         for a in arms}
    step0 = 100 * load("rq2_step0_qwen2vl.summary.json")["avg_of_groups"]
    fig, ax = new("RQ2　小規模訓練：種子間的差異大於三組之間的差異",
                  "ScreenSpot 平均命中率（%）；每組 5 次、每次 300 步。灰線連接同一次重複，誤差線為 ±1 SD", w=7.2, h=4.0)
    cats(ax, [f"{n}\n{mean(d[a]):.1f} ± {stdev(d[a]):.1f}" for a, n in arms.items()], 22, "命中率（%）")
    for i in range(5):
        ax.plot(range(3), [d[a][i] for a in arms], color=BASE, lw=1.2, marker="o", ms=5, mec="white", mew=0.8,
                label="單次訓練" if i == 0 else None)
    m = [mean(d[a]) for a in arms]
    ax.errorbar([x + 0.12 for x in range(3)], m, [stdev(d[a]) for a in arms], fmt="o", color=BLUE, ms=9, lw=2, capsize=0,
                mec="white", mew=1.5, label="平均 ± SD", zorder=4)
    ax.axhline(step0, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"訓練前 {step0:.1f}", (2.48, step0), (0, -5), textcoords="offset points", ha="right", va="top",
                fontsize=9, color=INK2)
    legend(fig, ax)
    save(fig, "fig2_rq2_training")


def rq2_cost():
    fig, (a, b) = new("RQ2　篩選沒有讓訓練變快，推論時直接套用還會掉分",
                      "左：官方 ShowUI-2B 在推論時套用篩選（1,272 筆）。右：種子 4 訓練時間，300 步", 2, w=7.6)
    names = ["不篩選", "UI 引導", "隨機"]
    acc = [100 * load(f)["avg_of_groups"] for f in ("screenspot_showui2b.summary.json",
           "rq2_testtime_showui2b_ui.summary.json", "rq2_testtime_showui2b_rand.summary.json")]
    import re
    sec = []
    for arm in ("off", "ui", "rand"):
        t = [float(x) for x in re.findall(r"Batch time \(s\)\s+([\d.]+)", (RES / f"train_rq2_{arm}_s4.log").read_text(encoding="utf-8", errors="ignore"))]
        assert len(t) == 300, (arm, len(t))
        sec.append(mean(t))
    cats(a, names, 100)
    cats(b, names, 4, ticks=[0, 1, 2, 3, 4])
    a.set_title("推論時篩選：命中率（%）", loc="left", fontsize=10)
    b.set_title("訓練：每步平均秒數（愈低愈快）", loc="left", fontsize=10)
    for i in range(3):
        bar(a, i, acc[i], 0.34, BLUE)
        bar(b, i, sec[i], 0.34, BLUE, fmt="{:.2f}")
    print("  seed-4 s/step", [round(x, 3) for x in sec])
    save(fig, "fig3_rq2_cost")


def rq3_curves():
    for kind, name, title, sub in (
        ("step", "fig4_rq3_step", "RQ3　找東西：200 張圖就大幅提升，換畫風後仍有效",
         "單步命中率（%），每點 200 題；橫軸為 LoRA 訓練圖片數，只用原畫風訓練"),
        ("play", "fig5_rq3_winrate", "RQ3　找東西完整對局：資料愈多，困難關卡愈能過關",
         "勝率（%），每點 50 局；每局找 5 個目標、3 條命")):
        fig, axs = new(title, sub, 3, w=8.2, h=4.1, head=1.38, sharey=True)
        for ax, (p, pn) in zip(axs, PRESETS.items()):
            if kind == "step":
                y = {s: [100 * load(f"rq3f_{t}_{f}.summary.json")[f"hit_rate_{p}"] for t in TAGS]
                     for s, f in (("default", "step"), ("alt", "step_alt"))}
            else:
                y = {s: [100 * load(f"rq3f_{t}_play.summary.json")[f"{s}/{p}"]["win_rate"] for t in TAGS]
                     for s in ("default", "alt")}
            ax.set_xlim(-0.45, 3.45)
            ax.set_ylim(0, 105)
            ax.set_yticks(range(0, 101, 20))
            ax.set_xticks(range(4), SIZES, color=INK, fontsize=9)
            ax.set_title(pn, loc="left")
            line(ax, y["default"], BLUE, "原畫風")
            line(ax, y["alt"], ORANGE, "換畫風（沒訓練過）", "D")
            for i in (0, 3):
                hi, lo = ("default", "alt") if y["default"][i] >= y["alt"][i] else ("alt", "default")
                f = "{:.1f}" if kind == "step" else "{:.0f}"
                kw = dict(textcoords="offset points", fontsize=8.5)
                ax.annotate(f.format(y[hi][i]), (i, y[hi][i]), (4, 6) if i == 0 else (0, 7), ha="right" if i == 0 else "center", **kw)
                if y[hi][i] != y[lo][i]:
                    near0 = y[lo][i] < 10  # no room between the point and the axis: label beside it
                    ax.annotate(f.format(y[lo][i]), (i, y[lo][i]), (8, -4) if near0 else (0, -15),
                                ha="left" if near0 else "center", **kw)
        axs[0].set_ylabel("命中率（%）" if kind == "step" else "勝率（%）")
        axs[1].set_xlabel("LoRA 訓練圖片數")
        legend(fig, axs[0])
        save(fig, name)


def rq3_reskin():
    rows = [("規則式", "rule"), ("ShowUI\n零樣本", "zeroshot"), ("ShowUI\nLoRA 5,000", "n5000"), ("隨機", "random")]
    fig, ax = new("RQ3　換畫風後規則式大幅掉分，微調後的 ShowUI 幾乎不變", "找東西單步命中率（%），每根長條 600 題", w=7.2)
    cats(ax, [r[0] for r in rows], 110, "命中率（%）", range(0, 101, 20))
    for i, (_, t) in enumerate(rows):
        bar(ax, i - 0.13, 100 * load(f"rq3f_{t}_step.summary.json")["hit_rate"], 0.24, BLUE, "原畫風" if i == 0 else None)
        bar(ax, i + 0.13, 100 * load(f"rq3f_{t}_step_alt.summary.json")["hit_rate"], 0.24, ORANGE,
            "換畫風（沒訓練過）" if i == 0 else None)
    legend(fig, ax)
    save(fig, "fig6_rq3_reskin")


def rq3_games():
    fi = [100 * load(f"rq3f_{t}_step.summary.json")["hit_rate"] for t in TAGS]
    ms = [100 * load(f"rq3_{t}_step.summary.json")["action_accuracy"] for t in TAGS]
    rf = 100 * load("rq3f_random_step.summary.json")["hit_rate"]
    rm = 100 * load("rq3_random_step.summary.json")["action_accuracy"]
    fig, (a, b) = new("RQ3　同樣的模型與 LoRA 設定：定位學得好，推理只略高於隨機",
                      "單步正確率（%）；虛線為隨機點擊。兩款遊戲的題目與隨機水準不同，請各自和虛線比較", 2, w=7.6, sharey=True)
    for ax, y, r, t in ((a, fi, rf, "找東西（定位，600 題）"), (b, ms, rm, "踩地雷（推理，500 題）")):
        ax.set_xlim(-0.45, 3.45)
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xticks(range(4), SIZES, color=INK)
        ax.set_title(t, loc="left")
        ax.set_xlabel("LoRA 訓練圖片數")
        ax.axhline(r, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        ax.annotate(f"隨機 {r:.1f}", (3.45, r), (0, 4) if ax is a else (0, -5), textcoords="offset points", ha="right",
                    va="bottom" if ax is a else "top", fontsize=9, color=INK2)
        line(ax, y, BLUE, None)
        for i in (0, 3):
            ax.annotate(f"{y[i]:.1f}", (i, y[i]), (6, 7) if i == 0 else (0, 7), textcoords="offset points", ha="right" if i == 0 else "center", fontsize=9)
    a.set_ylabel("單步正確率（%）")
    save(fig, "fig7_rq3_two_games")


AGENTS = [("規則式", "rule"), ("ShowUI\nLoRA 5,000", "lora5000"), ("ShowUI\n零樣本", "zeroshot")]


def rq4_verify():
    fig, axs = new("RQ4　畫面更新有延遲時，沒有動作後驗證幾乎必敗", "真實視窗、真實滑鼠的勝率（%），每根長條 30 局", 2, w=7.8, h=4.1, head=1.38, sharey=True)
    for ax, tr, t in ((axs[0], "0-0", "畫面立即更新"), (axs[1], "300-900", "命中動畫延遲 300–900 ms")):
        cats(ax, [n for n, _ in AGENTS], 110, ticks=range(0, 101, 20))
        ax.set_title(t, loc="left")
        for i, (_, a) in enumerate(AGENTS):
            s = load(f"rq4/live_{a}.summary.json")
            for dx, v, c, l in ((-0.16, "off", ORANGE, "沒有驗證"), (0.16, "on", BLUE, "有驗證")):
                bar(ax, i + dx, 100 * s[f"verify={v} transition={tr}"]["win_rate"], 0.29, c, l if i == 0 else None, "{:.0f}")
    axs[0].set_ylabel("勝率（%）")
    legend(fig, axs[0])
    save(fig, "fig8_rq4_verification")


def rq4_latency():
    parts = [("擷取＋讀狀態列", BLUE), ("模型／規則推論", ORANGE), ("安全檢查＋移動點擊", AQUA), ("驗證等待", YELLOW)]
    fig, ax = new("RQ4　每一步的時間：ShowUI 的瓶頸是模型推論", "每步平均秒數；有驗證、無命中動畫，各 30 局", w=7.6, h=3.1)
    fig.subplots_adjust(left=1.15 / 7.6)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0, 1.6)
    ax.set_ylim(2.5, -0.5)
    ax.set_yticks(range(3), [n for n, _ in AGENTS], color=INK)
    ax.set_xlabel("秒")
    for i, (_, a) in enumerate(AGENTS):
        rows = [json.loads(x) for x in (RES / f"rq4/live_{a}.jsonl").read_text(encoding="utf-8").splitlines()]
        st = [s for r in rows if r["verify"] == "on" and r["transition_ms"] == [0, 0] for s in r["steps"] if "verify_s" in s]
        v = [mean(s["capture_s"] + s["hud_s"] for s in st), mean(s["model_s"] for s in st),
             mean(s["click_s"] for s in st), mean(s["verify_s"] for s in st)]
        print("  latency", a, len(st), [round(x, 3) for x in v])
        x = 0
        for (n, c), t in zip(parts, v):
            ax.barh(i, t, 0.4, left=x, color=c, ec="white", lw=1.5)
            if i == 0:
                ax.plot([], [], "s", color=c, ms=8, label=n)
            if t > 0.1:
                ax.text(x + t / 2, i, f"{t:.2f}", ha="center", va="center", fontsize=8.5,
                        color="#0b0b0b" if c == YELLOW else "white")
            x += t
        ax.text(x + 0.015, i, f"共 {x:.2f}", va="center", fontsize=9)
    legend(fig, ax)
    save(fig, "fig9_rq4_latency")


def scenes():
    from showui_game.findit import Game, render

    fig, axs = plt.subplots(2, 3, figsize=(8.2, 4.95))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.02, wspace=0.04, hspace=0.06)
    fig.text(0.02, 0.98, "找東西遊戲畫面：三種難度與兩種畫風", fontsize=13, fontweight="bold", va="top")
    for r, (st, sn) in enumerate((("default", "原畫風"), ("alt", "換畫風"))):
        for c, (p, pn) in enumerate(PRESETS.items()):
            ax = axs[r, c]
            ax.imshow(render(Game.new(p, 1_000_000 + c, st)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.spines["bottom"].set_visible(False)
            if r == 0:
                ax.set_title(pn, fontsize=10.5)
            if c == 0:
                ax.set_ylabel(sn, color=INK, fontsize=10.5)
    save(fig, "fig0_findit_scenes")


if __name__ == "__main__":
    for f in (scenes, rq1, rq2_train, rq2_cost, rq3_curves, rq3_reskin, rq3_games, rq4_verify, rq4_latency):
        f()
