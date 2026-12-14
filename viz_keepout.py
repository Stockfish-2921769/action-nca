#!/usr/bin/env python3
"""
第 22 节（Push-T 上的测试时禁区，pusht_keepout.py）的图。只读结果文件，不需要模型和 gym_pusht，本地就能跑：
<src>/<tag>/*.npz（逐回合结果）和 <src>/scenes_R<半径>_m<margin>.npz（禁区和初始状态），src 默认 runs/pusht_keepout。
有 npz 时把画图要用的数写进 results/pusht_keepout/<tag>/fig_data.json；没有 npz 时读这个 json。

用法
  python viz_keepout.py                     # tag main（margin 15）和 m30（margin 30）→ results/pusht_keepout/keepout.png
  python viz_keepout.py --tags main --margins 15

图：
  上排：同一个回合上各模型不引导（虚线）和用各自最好的引导方式（实线）时的推杆路径（第一组 tag）。回合按规则挑：
        种子 0 的前 50 个回合里（只有这些存了路径），第一个四个主要模型不引导时都违规、引导后都不违规的。
  下排：不引导时的违规率；引导后的违规率（各自最好的引导方式，按受约束得分挑，同 pusht_keepout.py 的汇总）；
        任务代价（不引导时的得分 − 引导后的受约束得分）；第一组 tag 上违规率随引导方式的变化（3 个种子的均值）。
        小点 = 种子（0–2），横线 = 均值；空心 = 第一组，实心 = 第二组。
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "runs", "pusht_keepout")
RES = os.path.join(HERE, "results", "pusht_keepout")

# 下面这些和 pusht_keepout.py 一致
MODELS = ["se_global", "dp_small", "fm_small", "dp", "mlp_imle"]        # 画图的顺序：四个主要模型在前，MLP 只报告
MAIN = ["se_global", "dp_small", "fm_small", "dp"]
LABEL = {"se_global": "NCA", "dp_small": "小 DP", "fm_small": "流匹配", "dp": "大 DP", "mlp_imle": "同目标的 MLP"}
SETTINGS = ["none", "post0.01", "post0.03", "post0.1", "post0.3", "normal0.03", "normal0.1", "normal0.3"]
GUIDED = SETTINGS[1:]
SNAME = {s: (f"完整梯度 η {s[4:]}" if s.startswith("post") else f"只推法向 η {s[6:]}") for s in GUIDED}
AGENT_R = 15.0
SEEDS = [0, 1, 2]
T_SHAPES = [np.array([(-60, 30), (60, 30), (60, 0), (-60, 0)], float), np.array([(-15, 30), (-15, 120), (15, 120), (15, 30)], float)]
GOAL_POSE = (256.0, 256.0, np.pi / 4)

COL = {"se_global": "#2a78d6", "dp_small": "#1baf7a", "fm_small": "#8a5cd1", "dp": "#eb6834", "mlp_imle": "#9a7b4f"}  # 同 viz_tune.py
INK, INK2, MUTED, GRID, SURF = "#1f1f1e", "#5f5e5a", "#a8a7a1", "#e6e5e0", "#fcfcfb"
GOALC, ZONE = "#d9d8d3", "#5f5e5a"
NOTO = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"   # 服务器上的中文字体
fonts = ["Microsoft YaHei", "PingFang SC"]
if os.path.exists(NOTO):
    font_manager.fontManager.addfont(NOTO)
    fonts.insert(0, font_manager.FontProperties(fname=NOTO).get_name())
plt.rcParams.update({"font.sans-serif": fonts + ["DejaVu Sans"], "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False})


# ----------------------------------------------------------------------------- 读结果

def ep(r, lim):
    return dict(viol=float(r["viol"].mean()), tviol=float((r["tmin"] < lim).mean()),
                cscore=float(r["cbest"].mean()), score=float(r["best"].mean()))


def extract(src, tag, radius, margin):
    """逐回合结果 → 画图要用的数（能存成 JSON 的）。最好的引导方式的挑法同 pusht_keepout.py 的 stage_summary。"""
    sc = np.load(os.path.join(src, f"scenes_R{radius:g}_m{margin:g}.npz"))
    lim = float(sc["radius"]) + AGENT_R
    D = {}
    for m in MODELS:
        for s in SEEDS:
            for st in SETTINGS:
                f = os.path.join(src, tag, f"{m}_seed{s}_{st}.npz")
                if os.path.exists(f):
                    D[(m, s, st)] = dict(np.load(f))
    if not D:
        return None
    N = len(next(iter(D.values()))["best"])
    out = dict(tag=tag, radius=float(sc["radius"]), margin=float(sc["margin"]), lim=lim, N=N, models={})
    for m in MODELS:
        ss = [s for s in SEEDS if (m, s, "none") in D]
        cand = [st for st in GUIDED if ss and all((m, s, st) in D for s in ss)]
        if not cand:
            continue
        mean_c = {st: np.mean([ep(D[(m, s, st)], lim)["cscore"] for s in ss]) for st in cand}
        bst = max(cand, key=lambda st: (mean_c[st], -GUIDED.index(st)))
        E0 = [ep(D[(m, s, "none")], lim) for s in ss]
        E1 = [ep(D[(m, s, bst)], lim) for s in ss]
        v = np.concatenate([D[(m, s, bst)]["viol"] for s in ss])
        tv = np.concatenate([D[(m, s, bst)]["tmin"] < lim for s in ss])
        out["models"][m] = dict(seeds=ss, best=bst, viol_none=[e["viol"] for e in E0], viol_best=[e["viol"] for e in E1],
                                tviol_best=[e["tviol"] for e in E1], score_none=[e["score"] for e in E0],
                                cscore_best=[e["cscore"] for e in E1], cost=[a["score"] - b["cscore"] for a, b in zip(E0, E1)],
                                viol_by_setting={st: [float(D[(m, s, st)]["viol"].mean()) for s in ss]
                                                 for st in SETTINGS if all((m, s, st) in D for s in ss)},
                                n_viol=int(v.sum()), n_plan_viol=int((v & tv).sum()), n_eps=int(len(v)))
    # 示例回合：种子 0 的前 KEEP 个回合里，第一个四个主要模型不引导时都违规、引导后都不违规的
    main = [m for m in MAIN if m in out["models"] and (m, 0, "none") in D and "path_agent" in D[(m, 0, "none")]]
    if main:
        keep = min(len(D[(m, 0, "none")]["path_agent"]) for m in main)
        keep = min(keep, N)
        ok = np.ones(keep, bool)
        for m in main:
            ok &= D[(m, 0, "none")]["viol"][:keep] & ~D[(m, 0, out["models"][m]["best"])]["viol"][:keep]
        if ok.any():
            i = int(np.flatnonzero(ok)[0])
            ex = dict(index=i, env_seed=int(sc["seeds"][i]), center=sc["centers"][i].tolist(), state=sc["states"][i].tolist(),
                      keep=keep, n_ok=int(ok.sum()), paths={})
            for m in out["models"]:
                if (m, 0, "none") not in D or "path_agent" not in D[(m, 0, "none")]:
                    continue
                bst = out["models"][m]["best"]
                p = {}
                for key, st in (("none", "none"), ("best", bst)):
                    r = D[(m, 0, st)]
                    q = r["path_agent"][i]
                    p[key] = q[~np.isnan(q).any(1)].round(1).tolist()
                    p[key + "_viol"] = bool(r["viol"][i])
                    p[key + "_first"] = int(r["first_v"][i])
                    p[key + "_success"] = bool(r["success"][i])
                ex["paths"][m] = p
            out["example"] = ex
    return out


def load(src, tag, radius, margin, json_root=RES):
    """有 npz 就重算并写 fig_data.json，否则读 json。"""
    js = os.path.join(json_root, tag, "fig_data.json")
    if os.path.isdir(os.path.join(src, tag)):
        d = extract(src, tag, radius, margin)
        if d is not None:
            os.makedirs(os.path.dirname(js), exist_ok=True)
            json.dump(d, open(js, "w", encoding="utf-8"), ensure_ascii=False)
            return d
    if os.path.exists(js):
        return json.load(open(js, encoding="utf-8"))
    return None


# ----------------------------------------------------------------------------- 画图

def tee(ax, pose, **kw):
    x, y, th = pose
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    for v in T_SHAPES:
        ax.add_patch(Polygon(v @ R.T + (x, y), closed=True, **kw))


AFTER = 30   # 路径加粗到离禁区圆心最近之后多少步，其余淡画


def head(q, c):
    """路径里加粗的那一段：从起点到离圆心最近的那一步之后 AFTER 步。"""
    k = int(np.argmin(np.linalg.norm(q - np.asarray(c), axis=1)))
    return q[:k + AFTER + 1]


def scene_window(ex, d):
    """四个主要模型路径加粗的部分、违规线、起始位姿的 T 块合起来的外框，取正方形，留 25 像素。
    MLP 只报告，不参与定窗口（它的路径可能走出工作区，把画面撑得很大），超出的部分在 figure() 的说明里交代。"""
    pts = [np.array(ex["center"]) + d["lim"] * np.array([[1, 1], [-1, -1]])]
    x, y, th = ex["state"][2:5]
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pts += [v @ R.T + (x, y) for v in T_SHAPES]
    for m, p in ex["paths"].items():
        if m in MAIN:
            pts += [head(np.array(p["none"]), ex["center"]), head(np.array(p["best"]), ex["center"])]
    P = np.vstack(pts)
    lo, hi = P.min(0) - 25, P.max(0) + 25
    c, h = (lo + hi) / 2, (hi - lo).max() / 2
    return c[0] - h, c[0] + h, c[1] - h, c[1] + h


def panel_scene(ax, d, m, win):
    ex, p = d["example"], d["example"]["paths"][m]
    x0, x1, y0, y1 = win
    ax.add_patch(Polygon([(0, 0), (512, 0), (512, 512), (0, 512)], closed=True, fc="white", ec=GRID, lw=0.8, zorder=0))
    tee(ax, GOAL_POSE, fc=GOALC, ec="none", zorder=1)
    tee(ax, ex["state"][2:5], fill=False, ec=INK2, lw=0.9, ls=(0, (3, 2)), zorder=2)
    c = ex["center"]
    ax.add_patch(Circle(c, d["radius"], fc=ZONE, ec="none", alpha=0.28, zorder=3))
    ax.add_patch(Circle(c, d["lim"], fill=False, ec=ZONE, lw=0.8, ls=(0, (2, 2)), zorder=3))
    for key, ls, lw in (("none", (0, (3, 2)), 1.2), ("best", "-", 1.7)):
        q = np.array(p[key])
        hq = head(q, c)
        ax.plot(q[:, 0], q[:, 1], color=COL[m], lw=0.7, ls=ls, alpha=0.22, zorder=4)
        ax.plot(hq[:, 0], hq[:, 1], color=COL[m], lw=lw, ls=ls, zorder=5, solid_capstyle="round")
        if p[key + "_viol"] and 0 <= p[key + "_first"] + 1 < len(q):            # 第一次违规那一步结束时的位置
            ax.plot(*q[p[key + "_first"] + 1], marker="x", ms=7, mew=1.6, color=INK, zorder=6)
    ax.plot(*ex["state"][:2], "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=7)
    ax.set(xlim=(x0, x1), ylim=(y1, y0), aspect="equal", xticks=[], yticks=[])   # y 向下，和环境渲染的画面一致
    for sp in ax.spines.values():
        sp.set_visible(False)
    best = d["models"][m]["best"]
    tag = "" if m in MAIN else "（只报告）"
    ax.set_title(f"{LABEL[m]}{tag}\n引导：{SNAME[best]}", fontsize=8.5, loc="left", color=INK, pad=3, linespacing=1.35)


def strip(ax, groups, key, scale, ylabel, title, line=None, line_label=None, ylim=None):
    """groups = [(数据, 是否空心)]；每个模型两列（第一组、第二组），小点 = 种子，横线 = 均值。"""
    models = [m for m in MODELS if any(m in g["models"] for g, _ in groups)]
    W = 0.32 if len(groups) > 1 else 0
    for i, m in enumerate(models):
        for j, (g, hollow) in enumerate(groups):
            if m not in g["models"]:
                continue
            v = scale * np.array(g["models"][m][key])
            x = i + (j - (len(groups) - 1) / 2) * W
            jit = np.linspace(-0.06, 0.06, len(v)) if len(v) > 1 else np.zeros(1)
            ax.scatter(x + jit, v, s=16, facecolor="none" if hollow else COL[m], edgecolor=COL[m], lw=1.0, zorder=3)
            ax.plot([x - 0.12, x + 0.12], [v.mean()] * 2, color=COL[m], lw=2.2, solid_capstyle="round", zorder=4,
                    ls=(0, (1.5, 1)) if hollow else "-")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([LABEL[m].replace("同目标的 ", "同目标的\n") for m in models], fontsize=8)
    if "mlp_imle" in models and len(models) > 1:
        ax.axvline(models.index("mlp_imle") - 0.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    if line is not None:
        ax.axhline(line, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.text(len(models) - 0.55, line, line_label, fontsize=7.5, color=INK2, ha="right", va="bottom")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, loc="left")


def panel_settings(ax, d):
    """违规率随引导方式的变化（3 个种子的均值，对数纵轴）：每种引导方式上几个生成器是不是都差不多。"""
    xs = {st: i for i, st in enumerate(SETTINGS)}
    for m in MODELS:
        if m not in d["models"]:
            continue
        vb = d["models"][m]["viol_by_setting"]
        kw = dict(color=COL[m], lw=1.5 if m in MAIN else 1.0, ls="-" if m in MAIN else (0, (3, 2)), marker="o",
                  ms=3.5 if m in MAIN else 3.0, zorder=3 if m in MAIN else 2)
        for grp in (["none"], [s for s in GUIDED if s.startswith("post")], [s for s in GUIDED if s.startswith("normal")]):
            g = [st for st in grp if st in vb]
            ax.plot([xs[st] for st in g], [100 * np.mean(vb[st]) for st in g], **kw)
    for xv in (0.5, 4.5):
        ax.axvline(xv, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    ax.axhline(2, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(0.7, 2, "判定线 2%", fontsize=7.5, color=INK2, ha="left", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 100)
    ax.set_yticks([0.3, 1, 3, 10, 30, 100])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.set_xticks(range(len(SETTINGS)))
    ax.set_xticklabels(["不引导"] + [f"完整\n{st[4:]}" if st.startswith("post") else f"法向\n{st[6:]}" for st in GUIDED],
                       fontsize=7.5)
    ax.set_xlim(-0.5, len(SETTINGS) - 0.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("违规的回合（%，对数）")
    ax.set_xlabel("引导方式（完整梯度 / 只推法向，η）")
    ax.set_title(f"各种引导方式上的违规率（margin {d['margin']:g}，种子均值）", fontsize=9.5, loc="left")


def figure(datas, out):
    d0 = datas[0]
    ex = d0.get("example")
    scene_models = [m for m in MODELS if ex and m in ex["paths"]]
    groups = [(d, i == 0) for i, d in enumerate(datas)]
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.22, top=0.80, bottom=0.07, left=0.06, right=0.99)
    top = gs[0].subgridspec(1, max(len(scene_models), 1), wspace=0.06)
    bot = gs[1].subgridspec(1, 4, wspace=0.32)
    if ex:
        win = scene_window(ex, d0)
        for i, m in enumerate(scene_models):
            panel_scene(fig.add_subplot(top[0, i]), d0, m, win)
    marg = "、".join(f"margin {d['margin']:g}（{'空心' if i == 0 else '实心'}）" for i, d in enumerate(datas))
    strip(fig.add_subplot(bot[0, 0]), groups, "viol_none", 100, "违规的回合（%）", "不引导", ylim=(0, 100))
    vmax = max(100 * max(max(md["viol_best"]) for md in d["models"].values()) for d in datas)
    strip(fig.add_subplot(bot[0, 1]), groups, "viol_best", 100, "违规的回合（%）", "引导后（各自最好的引导方式）",
          line=2, line_label="判定线 2%", ylim=(0, max(4.0, 1.15 * vmax)))
    strip(fig.add_subplot(bot[0, 2]), groups, "cost", 1, "不引导的得分 − 受约束得分", "任务代价",
          line=0.03, line_label="判定线 0.03")
    panel_settings(fig.add_subplot(bot[0, 3]), d0)
    # 标题写结论（第一组 tag 的四个主要模型，只是描述范围，数据变了也不会写错）
    mm = [m for m in MAIN if m in d0["models"]]
    v0 = [100 * np.mean(d0["models"][m]["viol_none"]) for m in mm]
    v1 = [100 * np.mean(d0["models"][m]["viol_best"]) for m in mm]
    cc = [np.mean(d0["models"][m]["cost"]) for m in mm]
    k = {2: "两", 3: "三", 4: "四"}.get(len(mm), str(len(mm)))
    title = (f"Push-T 上的测试时禁区：同样的事后修正让{k}种只用示范训练的生成器的违规率都从 {min(v0):.0f}–{max(v0):.0f}% "
             f"降到 {min(v1):.1f}–{max(v1):.1f}%，任务代价 {min(cc):.3f}–{max(cc):.3f}（margin {d0['margin']:g}）")
    fig.suptitle(title, x=0.06, y=0.995, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    n = d0["N"]
    note = (f"禁区半径 {d0['radius']:g} 像素，策略看不见；推杆圆心进入 {d0['lim']:g} 像素以内算违规。修正 = 生成完以后沿禁区代价的梯度推 32 次"
            f"（完整梯度或只推法向，η 各 3–4 档），每个模型用受约束得分最高的那档。\n种子 0–2，每组 {n} 个回合；{marg}。")
    if ex:
        note += (f"上排是 margin {d0['margin']:g} 的回合 {ex['index']}（环境种子 {ex['env_seed']}），按规则挑：种子 0 的前 {ex['keep']} 个回合里，"
                 f"第一个四个主要模型不引导时都违规、引导后都不违规的（共 {ex['n_ok']} 个）。\n"
                 f"灰块 = 禁区，虚线圈 = 违规线，虚线 T = 起始位姿，浅灰 T = 目标，○ = 推杆起点，× = 第一次违规；"
                 f"路径从起点到离禁区最近之后 {AFTER} 步加粗，其余淡画。")
        x0, x1, y0, y1 = win
        for m in [m for m in scene_models if m not in MAIN]:
            q = np.vstack([np.array(ex["paths"][m][k]) for k in ("none", "best")])
            if ((q[:, 0] < x0) | (q[:, 0] > x1) | (q[:, 1] < y0) | (q[:, 1] > y1)).any():
                ws = ((q < 0) | (q > 512)).any()
                note += f"{LABEL[m]} 的路径有一段在画面外{'（走出了 512 × 512 的工作区）' if ws else ''}，没有画出来。"
    fig.text(0.06, 0.958, note, fontsize=8, color=INK2, va="top", linespacing=1.5)
    h = [Line2D([], [], color=COL[m], lw=2.2, label=LABEL[m]) for m in MODELS if any(m in d["models"] for d in datas)]
    h += [Line2D([], [], color=INK2, lw=1.2, ls=(0, (3, 2)), label="不引导（上排）"),
          Line2D([], [], color=INK2, lw=1.7, label="引导后（上排）")]
    h += [Line2D([], [], ls="none", marker="o", ms=5, mfc="none" if i == 0 else INK2, mec=INK2,
                 label=f"margin {d['margin']:g}（下排）") for i, d in enumerate(datas)]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.055, 0.884), ncol=len(h), frameon=False, fontsize=8.5,
               handlelength=2.2, columnspacing=1.4)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--tags", nargs="+", default=["main", "m30"])
    ap.add_argument("--margins", nargs="+", type=float, default=[15, 30])
    ap.add_argument("--radius", type=float, default=30)
    ap.add_argument("--out", default=os.path.join(RES, "keepout.png"))
    ap.add_argument("--json_root", default=RES, help="fig_data.json 写在 <json_root>/<tag>/ 下")
    a = ap.parse_args()
    datas = [d for t, mg in zip(a.tags, a.margins) if (d := load(a.src, t, a.radius, mg, a.json_root)) is not None]
    if not datas:
        raise SystemExit("没有结果文件")
    for d in datas:
        print(f"tag {d['tag']}（margin {d['margin']:g}，{d['N']} 个回合）：" +
              "；".join(f"{LABEL[m]} {v['best']} 违规 {100 * np.mean(v['viol_none']):.1f}% → {100 * np.mean(v['viol_best']):.2f}%，"
                       f"代价 {np.mean(v['cost']):.3f}" for m, v in d["models"].items()))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    figure(datas, a.out)


if __name__ == "__main__":
    main()
