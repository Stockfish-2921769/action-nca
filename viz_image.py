#!/usr/bin/env python3
"""
可视化：Push-T 图像版（NOTES.md 第 20 节），和状态版的同一个规划器在同样的回合上对比。

上排
  左：规划器看到的图像（数据集里的一帧，中间裁剪 84×84）。
  中：大样本（每个种子 8000 个新回合）的得分，空心 = 状态版，实心 = 图像版，点 = 种子，竖线 = 3 个种子的均值；
      纵轴标签里是成功率（状态 → 图像）。
  右：结局拆分（3 个种子合起来）：成功、差一点（最好覆盖率 ≥ 0.9 没成功）、中间（0.5–0.9）、彻底失败（< 0.5，
      深色 = 卡住，浅色 = 没卡住）；每个规划器上面一条是状态版，下面一条是图像版。
下排
  左、中：线性探针：编码器特征读 T 块位置的误差（像素，中位数）和角度的误差（度，中位数），点 = 种子；灰色是随机初始化。
  右：位姿误差敏感度：状态版规划器看到的 T 块位姿加误差（σ 像素 / 度）后的成功率（每个种子 500 个测试回合，3 个种子的均值，
      竖线 = 最小到最大）；虚线是各自图像版在同一批测试回合上的成功率。

数据：runs/pusht_image/ 下的 big.json、final.json、probe.json、obsnoise.json（pusht_image.py 生成）和 img_u8.npy；
没有 runs/ 时读 results/pusht_image/（没有图像缓存时左上不画）。

用法：python viz_image.py   →   results/pusht_image/image.png
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "runs", "pusht_image")
if not os.path.exists(os.path.join(SRC, "big.json")):
    SRC = os.path.join(HERE, "results", "pusht_image")
OUT = os.path.join(HERE, "results", "pusht_image", "image.png")

INK, INK2, MUTED, GRID, SURF = "#1f1f1e", "#5f5e5a", "#a8a7a1", "#e6e5e0", "#fcfcfb"   # 和 viz_tune.py 一致
NOTO = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fonts = ["Microsoft YaHei", "PingFang SC"]
if os.path.exists(NOTO):
    font_manager.fontManager.addfont(NOTO)
    fonts.insert(0, font_manager.FontProperties(fname=NOTO).get_name())
plt.rcParams.update({"font.sans-serif": fonts + ["DejaVu Sans"], "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})

# (图像版, 状态版, 标签, 颜色)，颜色和 viz_tune.py 的 contrast.png 一致
MODELS = [("img_nca", "se_global", "NCA（se_global）", "#2a78d6"),
          ("img_fm_small", "fm_small", "流匹配（小 U-Net）", "#8a5cd1"),
          ("img_dp_small", "dp_small", "小 DP（DDIM）", "#1baf7a")]
SEEDS = "012"


def load(name):
    p = os.path.join(SRC, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def panel_image(ax):
    p = os.path.join(SRC, "img_u8.npy")
    if not os.path.exists(p):
        ax.axis("off")
        return
    img = np.load(p, mmap_mode="r")
    o = (96 - 84) // 2
    ax.imshow(np.asarray(img[1200]).transpose(1, 2, 0)[o:o + 84, o:o + 84], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)
    ax.set_title("规划器看到的图像（84×84）\n另加推杆位置；当前帧和上一帧", fontsize=9, loc="left")


def panel_score(ax, big):
    ys = np.arange(len(MODELS))[::-1]
    allv = []
    for y, (im, sm, lab, col) in zip(ys, MODELS):
        for m, dy, filled in ((sm, 0.16, False), (im, -0.16, True)):
            v = [big["models"][f"{m}/{s}"]["score"] for s in SEEDS if f"{m}/{s}" in big["models"]]
            allv += v
            ax.scatter(v, [y + dy] * len(v), s=26, color=col if filled else SURF, edgecolor=col, lw=1.2, zorder=3)
            ax.vlines(np.mean(v), y + dy - 0.12, y + dy + 0.12, color=INK, lw=1.6, zorder=4)
    succ = lambda m: 100 * big["models"][f"{m}/all"]["success"]
    ax.set_yticks(ys, [f"{lab}\n成功率 {succ(sm):.1f}% → {succ(im):.1f}%" for im, sm, lab, _ in MODELS], fontsize=8.5)
    ax.set_xlim(np.floor(min(allv) * 50) / 50 - 0.01, 0.97)
    ax.set_xlabel("得分（平均最好覆盖率）")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK2, label="状态版"),
                       Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, label="图像版")],
              loc="lower left", fontsize=7.5, frameon=False)
    ax.set_title("得分：每个种子 8000 个新回合\n（状态版和图像版跑同样的回合；点 = 种子）", fontsize=9, loc="left")


def panel_outcome(ax, big):
    """结局拆分：成功、差一点、中间、彻底失败（卡住 / 没卡住），每类占回合的百分比。"""
    ys = np.arange(len(MODELS))[::-1]
    alphas = [1.0, 0.55, 0.3, 0.8, 0.12]                                 # 成功、差一点、中间、卡住、没卡住的彻底失败
    for y, (im, sm, lab, col) in zip(ys, MODELS):
        for m, dy, tag in ((sm, 0.17, "状态"), (im, -0.17, "图像")):
            r = big["models"][f"{m}/all"]
            n = r["episodes"]
            st, ns = r["stalled"] / n, (r["n_cat"] - r["stalled"]) / n
            parts = [r["success"], r["near"], 1 - r["success"] - r["near"] - r["catastrophic"], st, ns]
            left = 0.0
            for k, (v, al) in enumerate(zip(parts, alphas)):
                kw = dict(color=col, alpha=al) if k < 3 else dict(color=INK2, alpha=al)
                ax.barh(y + dy, 100 * v, left=100 * left, height=0.3, zorder=3, lw=0, **kw)
                left += v
            mid = parts[2]
            ax.text(-1.5, y + dy, tag, fontsize=7.5, color=INK2, va="center", ha="right")
            up = dy > 0                                                  # 状态版的标注放在条上方，图像版的放在条下方
            ax.text(100 * (parts[0] + parts[1] + mid / 2), y + dy + (0.17 if up else -0.17), f"中间 {100 * mid:.1f}%",
                    fontsize=7, color=INK2, va="bottom" if up else "top", ha="center")
    ax.set_yticks(ys, [])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, len(MODELS) - 0.25)
    ax.set_xlabel("回合的百分比")
    ax.legend(handles=[Patch(color=INK2, alpha=a_, label=l_) for a_, l_ in
                       ((1.0, "成功"), (0.55, "差一点（≥ 0.9）"), (0.3, "中间（0.5–0.9）"))]
              + [Patch(color=INK2, alpha=0.8, label="彻底失败：卡住"), Patch(color=INK2, alpha=0.12, label="彻底失败：没卡住")],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, fontsize=7, frameon=False, handlelength=1.2,
              columnspacing=0.9)
    ax.set_title("结局拆分（按最好覆盖率；3 个种子合起来）\n每个规划器上面是状态版，下面是图像版；颜色深浅见图下", fontsize=9, loc="left")


def panel_probe(axp, axa, probe):
    rows = [("random", "随机初始化", MUTED)] + [(im, lab.split("（")[0], col) for im, _, lab, col in MODELS]
    ys = np.arange(len(rows))[::-1]
    for ax, key, xlabel in ((axp, "pos_median", "T 块位置误差（像素，中位数）"), (axa, "ang_median", "T 块角度误差（度，中位数）")):
        for y, (m, lab, col) in zip(ys, rows):
            v = [probe[k][key] for k in probe if k.split("/")[0] == m]
            if v:
                ax.scatter(v, [y] * len(v), s=26, color=col, edgecolor=SURF, lw=0.8, zorder=3)
                ax.vlines(np.mean(v), y - 0.25, y + 0.25, color=INK, lw=1.4, zorder=4)
                ax.text(np.mean(v), y + 0.3, f"{np.mean(v):.1f}", fontsize=7.5, color=INK2, va="bottom", ha="center")
        ax.set_xlim(0, None)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_ylim(-0.6, len(rows) - 0.2)
    axp.set_yticks(ys, [lab for _, lab, _ in rows], fontsize=8.5)
    axa.set_yticks(ys, [])
    axp.set_title("线性探针：编码器特征读 T 块位姿\n（岭回归，后 20% 的示范回合上测）", fontsize=9, loc="left")


def panel_noise(ax, noise, final):
    sigs = sorted({float(k.split("/")[1]) for k in noise})
    for im, sm, lab, col in MODELS:
        mean, lo, hi = [], [], []
        for sg in sigs:
            v = [100 * noise[f"{sm}/{sg:g}/{s}"]["success"] for s in SEEDS if f"{sm}/{sg:g}/{s}" in noise]
            mean.append(np.mean(v))
            lo.append(min(v))
            hi.append(max(v))
        ax.plot(sigs, mean, color=col, lw=2.0, marker="o", ms=5, mec=SURF, zorder=3, label=lab.split("（")[0])
        ax.vlines(sigs, lo, hi, color=col, lw=1.0, alpha=0.6, zorder=2)
        img = [100 * final[f"{im}/fresh/{s}"]["success"] for s in SEEDS if f"{im}/fresh/{s}" in final]
        if img:
            ax.axhline(np.mean(img), color=col, ls=(0, (4, 3)), lw=1.1, zorder=1)
    ax.set_xticks(sigs, [f"{s:g}" for s in sigs])
    ax.set_xlabel("T 块位姿的误差 σ（像素 / 度）")
    ax.set_ylabel("成功率（%，500 个测试回合 × 3 个种子）")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(loc="upper right", fontsize=7.5, frameon=False)
    ax.set_title("位姿误差敏感度：状态版规划器的观测加误差\n（虚线 = 各自图像版在同一批测试回合上的成功率）", fontsize=9, loc="left")


def main():
    big, final, probe, noise = load("big.json"), load("final.json"), load("probe.json"), load("obsnoise.json")
    fig = plt.figure(figsize=(15.5, 9.6))
    outer = fig.add_gridspec(2, 1, hspace=0.5)
    fig.subplots_adjust(top=0.86)
    top = outer[0].subgridspec(1, 3, width_ratios=[0.5, 1.0, 1.25], wspace=0.62)   # 得分面板的纵轴标签长，留宽一点
    bot = outer[1].subgridspec(1, 3, width_ratios=[1.0, 0.85, 1.25], wspace=0.3)
    panel_image(fig.add_subplot(top[0]))
    panel_score(fig.add_subplot(top[1]), big)
    panel_outcome(fig.add_subplot(top[2]), big)
    if probe:
        panel_probe(fig.add_subplot(bot[0]), fig.add_subplot(bot[1]), probe)
    if noise:
        panel_noise(fig.add_subplot(bot[2]), noise, final)
    fig.suptitle(TITLE, x=0.06, y=0.995, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.06, 0.958, SUB, fontsize=8, color=INK2, va="top", linespacing=1.5)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print("saved", OUT)


TITLE = "Push-T 图像版：换成图像观测后，NCA 掉得最多，掉在最后对不准"
SUB = ("都只用示范、3 个种子；编码器 = ResNet-18（GroupNorm）+ 空间 softmax，和规划器一起从头端到端训练；规划器的结构、训练目标和超参与状态版相同。"
       "\n上排：每个种子 8000 个新回合（环境种子 600000 + 10000·s 起），状态版和图像版跑同样的回合；卡住 = 彻底失败的回合里推杆停住。"
       "\n下排：NCA 的编码器读块位姿不比小 DP 的差；三个状态版规划器对位姿误差一样敏感，按成功率对照，图像版 NCA 相当于状态版加约 4 像素 / 度的误差，小 DP 约 2。")

if __name__ == "__main__":
    main()
