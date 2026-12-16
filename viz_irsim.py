#!/usr/bin/env python3
"""
第 21 节（IR-SIM 闭环，irsim_nav.py）的预测核对和图。只读结果文件，不需要模型和 IR-SIM：
runs/irsim/<tag>/results.json（没有时读 results/irsim/<tag>/results.json）；第 14 节的瞬移结果读 results/novel_obstacle/；
路径图读 irsim_nav.py --stage paths 存的 runs/irsim/<tag>/paths/<场景>_seed0.npz（同样先找 runs/ 再找 results/；
random2、left 用 s1_main，第 21.8 节的 random4 用 s1_main_m05）。

用法
  python viz_irsim.py             # 逐条核对 NOTES.md 第 21 节的预测（含第 21.8 节的 random4、第 21.9 节 DP 不重算 ε 的对照、
                                  # 第 21.10 节 random4 上的 η 扫描、第 21.11 节其余三个场景的 η 扫描，
                                  # 第 21.12–21.14 节修正能留多久和 DP 热启动少加噪，第 21.15 节 post 加大 margin 的对照，
                                  # 第 21.16 节少加噪的 DP 在别的条件下和去掉修正的因果检验，
                                  # 第 23 节再生前把隐藏通道清零的对照，第 26 节换入同侧 / 反侧回合的隐藏通道，
                                  # 第 27 节种子细胞里的 z：编码了什么、换不换、在 z 上推），
                                  # 写 results/irsim/checks.md，
                                  # 画 results/irsim/irsim.png（3 × 3：拐折、翻转、两种 margin 的成功率、random2 和 random4
                                  # 上 NCA 高出的成功率、LiDAR 噪声的代价、移动障碍）、paths.png（闭环路径）、
                                  # keep.png（第 21.9 节：DP 的 interleave 推完 x0 预测后重算 ε 和保留 ε）、
                                  # eta.png（第 21.10 节：成功率随 η 的变化，NCA 和 DP 各自最好的配置逐种子比较）和
                                  # eta_scenes.png（第 21.11 节：四个场景的 η 曲线和各自最好的配置）和
                                  # retain.png（第 21.12 节：修正留下的比例、DP 热启动的加噪步数 t）和
                                  # margin.png（第 21.15 节：post 和 interleave 的成功率随代价的 margin 的变化）和
                                  # s8.png（第 21.16 节：少加噪的 DP 在别的条件下，去掉修正前后的成功率）
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "irsim")
SCENES = ["left", "random2", "big"]          # 第 21.1–21.7 节的预测都是对这三个场景说的
FIG_SCENES = ["left", "big", "random2", "random4"]   # 图里的场景：一个圆的在前，多个圆的在后
GUIDES = [("interleave", 0.3), ("post", 0.1)]
NAME = {"nca_warm": "NCA 再生", "dp_warm": "DP 热启动 3 步", "dp_warm10": "DP 热启动 10 步"}


def load(tag):
    for d in ("runs", "results"):
        p = os.path.join(HERE, d, "irsim", tag, "results.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    return []


def old_teleport():
    """第 14 节的瞬移结果（novel_obstacle.py），键改成和 irsim_nav.py 一样。"""
    rows = []
    for fn in ("results.json", "big_results.json"):
        for r in json.load(open(os.path.join(HERE, "results", "novel_obstacle", fn), encoding="utf-8")):
            if r["setting"] == "warm":
                rows.append(dict(r, method=r["method"] + "_warm", cmd_kink_x100=r["max_kink_x100"]))
    return rows


def sel(rows, **kw):
    """按条件挑结果，按种子排序。浮点数（η）按近似相等比较。"""
    def ok(r):
        return all((r.get(k) is not None and abs(r[k] - v) < 1e-9) if isinstance(v, float) else r.get(k) == v
                   for k, v in kw.items())
    return sorted([r for r in rows if ok(r)], key=lambda r: r["seed"])


def by_seed(rows, key, **kw):
    """{种子: 指标}。早跑的结果里没有的指标（pass_flips、margin）算 nan。"""
    return {r["seed"]: r.get(key, float("nan")) for r in sel(rows, **kw)}


def mean(d):
    v = [x for x in d.values() if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def wins(a, b):
    """a < b 的种子数 / 共同的种子数。"""
    s = sorted(set(a) & set(b))
    return sum(a[k] < b[k] for k in s), len(s)


def verdict(ok):
    return "对" if ok else "错"


class Report:
    def __init__(self):
        self.L = []

    def head(self, text):
        self.L += ["", f"## {text}"]
        self.table = False

    def row(self, item, pred, res, ok):
        if not self.table:                 # 有了第一行才写表头
            self.L += ["", "| 条目 | 预测 | 结果 | 判定 |", "|---|---|---|---|"]
            self.table = True
        self.L.append(f"| {item} | {pred} | {res} | {ok if isinstance(ok, str) else verdict(ok)} |")

    def note(self, text):
        self.L += ["", text]


# ----------------------------------------------------------------------------- 核对

def check_sanity(R):
    S, T = load("sanity"), load("s1_teleport")
    R.head("预测 1：核对（加速度不限，每个航点 0.2 秒，半径 0.01 m）")
    if not S or not T:
        R.note("还没有结果。")
        return
    for m in ("nca_warm", "dp_warm"):
        for g, eta in (("none", 0.0), ("interleave", 0.3)):
            a, b = by_seed(S, "success", method=m, scene="random2", guide=g, eta=eta), \
                by_seed(T, "success", method=m, scene="random2", guide=g, eta=eta)
            ka, kb = by_seed(S, "cmd_kink_x100", method=m, scene="random2", guide=g, eta=eta), \
                by_seed(T, "cmd_kink_x100", method=m, scene="random2", guide=g, eta=eta)
            ds, dk = 100 * (mean(a) - mean(b)), mean(ka) - mean(kb)
            R.row(f"random2，{NAME[m]}，{g}", "成功率差 ≤ 1 点，拐折差 ≤ 0.3",
                  f"成功率 {100 * mean(a):.1f}% 对 {100 * mean(b):.1f}%（{ds:+.1f}），拐折 {mean(ka):.2f} 对 {mean(kb):.2f}（{dk:+.2f}）",
                  abs(ds) <= 1 and abs(dk) <= 0.3)
    ref, n, ds, dk = old_teleport(), 0, 0.0, 0.0
    for r in T:
        if r["method"] == "dp_warm10":
            continue
        x = sel(ref, method=r["method"], scene=r["scene"], guide=r["guide"], eta=float(r["eta"]), seed=r["seed"])
        if len(x) == 1:
            n += 1
            ds, dk = max(ds, abs(x[0]["success"] - r["success"])), max(dk, abs(x[0]["cmd_kink_x100"] - r["cmd_kink_x100"]))
    R.row("`--sim teleport` 对第 14 节", "逐项相同", f"{n} 组（方法 × 场景 × 引导 × 种子）配对，成功率最大差 {ds:.4f}，拐折最大差 {dk:.5f}",
          n == 90 and ds == 0 and dk < 1e-3)


def check_dp10(R):
    T = load("s1_teleport")
    R.head("预测 2：DP 热启动 10 步（瞬移执行）")
    if not T:
        R.note("还没有结果。")
        return
    for sc in SCENES:
        k = by_seed(T, "cmd_kink_x100", method="dp_warm10", scene=sc, guide="none")
        R.row(f"{sc}，不引导的最大拐折", "7.5–9", f"{mean(k):.2f}（NCA {mean(by_seed(T, 'cmd_kink_x100', method='nca_warm', scene=sc, guide='none')):.2f}，"
              f"DP 3 步 {mean(by_seed(T, 'cmd_kink_x100', method='dp_warm', scene=sc, guide='none')):.2f}）", 7.5 <= mean(k) <= 9)
    for sc in SCENES:
        k = by_seed(T, "cmd_kink_x100", method="dp_warm10", scene=sc, guide="interleave", eta=0.3)
        R.row(f"{sc}，interleave 0.3 的最大拐折", "10–13",
              f"{mean(k):.2f}（NCA {mean(by_seed(T, 'cmd_kink_x100', method='nca_warm', scene=sc, guide='interleave', eta=0.3)):.2f}，"
              f"DP 3 步 {mean(by_seed(T, 'cmd_kink_x100', method='dp_warm', scene=sc, guide='interleave', eta=0.3)):.2f}）",
              10 <= mean(k) <= 13)
    low = [(sc, g, mean(by_seed(T, "success", method="dp_warm10", scene=sc, guide=g, eta=eta)))
           for sc in SCENES for g, eta in GUIDES]
    bad = [f"{sc} {g} {100 * s:.1f}%" for sc, g, s in low if s < 0.985]
    R.row("引导时的成功率", "≥ 98.5%", "全部 ≥ 98.5%" if not bad else "低于 98.5%：" + "，".join(bad), not bad)
    for g, eta in GUIDES:
        res, ok = [], True
        for sc in SCENES:
            w, n = wins(by_seed(T, "cmd_kink_x100", method="nca_warm", scene=sc, guide=g, eta=eta),
                        by_seed(T, "cmd_kink_x100", method="dp_warm10", scene=sc, guide=g, eta=eta))
            res.append(f"{sc} {w}/{n}")
            ok &= w >= 4 if sc in ("random2", "left") else True
        R.row(f"NCA 拐折低于 DP 10 步的种子数（{g} {eta:g}）", "random2、left 都 ≥ 4/5（约 70%）", "，".join(res), ok)


def ratio(a, b):
    return mean(a) / mean(b) if mean(b) else float("nan")


def check_main(R, tag="s1_main", title="预测 3：IR-SIM、解析代价、主设置（0.4 秒）"):
    M, T = load(tag), load("s1_teleport")
    R.head(title)
    if not M:
        R.note("还没有结果。")
        return
    out_rng, drops, gaps = [], [], []
    for sc in SCENES:
        for g, eta in GUIDES:
            s = {m: mean(by_seed(M, "success", method=m, scene=sc, guide=g, eta=eta)) for m in NAME}
            t = {m: mean(by_seed(T, "success", method=m, scene=sc, guide=g, eta=eta)) for m in NAME}
            out_rng += [f"{sc} {g} {NAME[m]} {100 * s[m]:.1f}%" for m in NAME if not 0.96 <= s[m] <= 0.995]
            drops += [100 * (t[m] - s[m]) for m in NAME]
            gaps += [100 * abs(s["nca_warm"] - s[m]) for m in ("dp_warm", "dp_warm10")]
    R.row("成功率（引导时）", "96–99.5%", "都在范围内" if not out_rng else "范围外：" + "，".join(out_rng), not out_rng)
    R.row("比瞬移执行低", "0–3 个点", f"{min(drops):+.1f} 到 {max(drops):+.1f} 个点", min(drops) >= -0.5 and max(drops) <= 3)
    R.row("NCA 和 DP（3 步、10 步）的成功率差", "≤ 1.5 个点", f"最大 {max(gaps):.1f} 个点", max(gaps) <= 1.5)
    for sc in SCENES:
        for g, eta in GUIDES:
            k = {m: mean(by_seed(M, "cmd_kink_x100", method=m, scene=sc, guide=g, eta=eta)) for m in NAME}
            R.row(f"{sc} {g}：航点拐折的排序", "NCA < DP 10 步 < DP 3 步",
                  f"NCA {k['nca_warm']:.2f}，DP10 {k['dp_warm10']:.2f}，DP3 {k['dp_warm']:.2f}",
                  k["nca_warm"] < k["dp_warm10"] < k["dp_warm"])
    lower = [f"{sc} {g} {NAME[m]}" for sc in SCENES for g, eta in GUIDES for m in NAME
             if not mean(by_seed(M, "exec_kink_x100", method=m, scene=sc, guide=g, eta=eta))
             < mean(by_seed(M, "cmd_kink_x100", method=m, scene=sc, guide=g, eta=eta))]
    R.row("执行拐折比航点拐折小", "全部", "全部" if not lower else "不成立：" + "，".join(lower), not lower)
    for g, eta in GUIDES:
        res, ok, rs, tr = [], True, [], []
        for sc in SCENES:
            a = by_seed(M, "exec_kink_x100", method="nca_warm", scene=sc, guide=g, eta=eta)
            b = by_seed(M, "exec_kink_x100", method="dp_warm", scene=sc, guide=g, eta=eta)
            w, n = wins(a, b)
            res.append(f"{sc} {w}/{n}")
            ok &= w >= 4
            rs.append(ratio(b, a))
            tr.append(ratio(by_seed(T, "cmd_kink_x100", method="dp_warm", scene=sc, guide=g, eta=eta),
                            by_seed(T, "cmd_kink_x100", method="nca_warm", scene=sc, guide=g, eta=eta)))
        R.row(f"{g}：NCA 执行拐折低于 DP 3 步的种子数", "每个场景 ≥ 4/5", "，".join(res), ok)
        R.row(f"{g}：DP 3 步 / NCA 的执行拐折", "1.3–1.6（瞬移约 1.9）",
              "，".join(f"{sc} {r:.2f}（瞬移 {t:.2f}）" for sc, r, t in zip(SCENES, rs, tr)),
              all(1.3 <= r <= 1.6 for r in rs))
    for key, lo, hi, label in (("track_mean", 0.2, 0.6, "跟踪误差（平均）"), ("rms_jerk", 0.2, 0.5, "RMS 加加速度")):
        res, ok = [], True
        for sc in SCENES:
            for g, eta in GUIDES:
                r = ratio(by_seed(M, key, method="dp_warm", scene=sc, guide=g, eta=eta),
                          by_seed(M, key, method="nca_warm", scene=sc, guide=g, eta=eta)) - 1
                res.append(f"{sc} {g} {100 * r:+.0f}%")
                ok &= lo <= r <= hi
        R.row(f"DP 3 步比 NCA 的{label}", f"大 {100 * lo:.0f}–{100 * hi:.0f}%", "，".join(res), ok)
    res, ok = [], True
    for sc in SCENES:
        for g, eta in GUIDES:
            a = mean(by_seed(M, "sat_frac", method="nca_warm", scene=sc, guide=g, eta=eta))
            b = mean(by_seed(M, "sat_frac", method="dp_warm", scene=sc, guide=g, eta=eta))
            res.append(f"{sc} {g} {100 * b:.1f}% 对 {100 * a:.1f}%")
            ok &= b > a
    R.row("加速度饱和（DP 3 步对 NCA）", "DP 3 步更多", "，".join(res), ok)
    res, ok = [], True
    for sc in SCENES:
        for g, eta in GUIDES:
            d = 100 * (mean(by_seed(M, "clear_min", method="dp_warm", scene=sc, guide=g, eta=eta))
                       - mean(by_seed(M, "clear_min", method="nca_warm", scene=sc, guide=g, eta=eta)))
            res.append(f"{sc} {g} {d:+.1f}")
            ok &= abs(d) <= 2
    R.row("最小间隙（DP 3 步 − NCA，cm）", "相差 ≤ 2 cm", "，".join(res), ok)


def check_fast(R):
    F = load("s1_fast")
    R.head("预测 4：快档（每个航点 0.2 秒）")
    if not F:
        R.note("还没有结果。")
        return
    s = [(sc, m, mean(by_seed(F, "success", method=m, scene=sc, guide="interleave", eta=0.3))) for sc in SCENES for m in NAME]
    R.row("interleave 0.3 的成功率", "90–98%", "，".join(f"{sc} {NAME[m]} {100 * v:.1f}%" for sc, m, v in s),
          all(0.90 <= v <= 0.98 for _, _, v in s))
    rs = [(sc, g, ratio(by_seed(F, "exec_kink_x100", method="dp_warm", scene=sc, guide=g, eta=eta),
                        by_seed(F, "exec_kink_x100", method="nca_warm", scene=sc, guide=g, eta=eta)))
          for sc in SCENES for g, eta in GUIDES]
    R.row("DP 3 步 / NCA 的执行拐折", "≤ 1.3", "，".join(f"{sc} {g} {r:.2f}" for sc, g, r in rs), all(r <= 1.3 for *_, r in rs))
    tm = [mean(by_seed(F, "track_mean", method=m, scene=sc, guide=g, eta=eta)) for sc in SCENES for g, eta in GUIDES for m in NAME]
    R.row("平均跟踪误差", "10–20 cm", f"{100 * min(tm):.1f}–{100 * max(tm):.1f} cm", all(0.10 <= v <= 0.20 for v in tm))


def check_lidar(R):
    L, M = load("s1_lidar"), load("s1_main")
    R.head("预测 5：LiDAR（主设置）")
    if not L or not M:
        R.note("还没有结果。")
        return
    for cost, lo, hi, pred in (("lidar0", -1, 1, "差 ≤ 1 个点"), ("lidar5", 0.5, 2, "低 0.5–2 个点"), ("lidar10", 2, 6, "低 2–6 个点")):
        d, dc = [], []
        for sc in SCENES:
            for g, eta in GUIDES:
                for m in NAME:
                    a = mean(by_seed(M, "success", method=m, scene=sc, guide=g, eta=eta))
                    b = mean(by_seed(L, "success", method=m, scene=sc, guide=g, eta=eta, cost=cost))
                    ca = mean(by_seed(M, "collision", method=m, scene=sc, guide=g, eta=eta))
                    cb = mean(by_seed(L, "collision", method=m, scene=sc, guide=g, eta=eta, cost=cost))
                    d.append(100 * (a - b))
                    dc.append(100 * (cb - ca))
        R.row(f"{cost} 对解析代价的成功率", pred, f"低 {np.mean(d):.1f} 个点（{min(d):.1f} 到 {max(d):.1f}），碰撞多 {np.mean(dc):.1f} 个点",
              lo <= np.mean(d) <= hi if cost != "lidar0" else max(abs(min(d)), abs(max(d))) <= 1)
    for key, lab in (("pass_flips", "绕行侧改变（固定坐标，第 21.2 节的定义）"), ("side_flips", "绕行侧翻转（旧定义）")):
        fl = {c: np.mean([mean(by_seed(L, key, method=m, scene=sc, guide=g, eta=eta, cost=c))
                          for sc in SCENES for g, eta in GUIDES for m in NAME]) for c in ("lidar0", "lidar5", "lidar10")}
        up = fl["lidar10"] / fl["lidar0"] - 1
        # 预测没说多少算“增多”；这里按 σ = 10 cm 比 σ = 0 多 20% 以上算（看过结果后定的门槛，NOTES 第 21.4 节有说明）
        ok = True if fl["lidar0"] < fl["lidar5"] < fl["lidar10"] and up >= 0.2 else ("错：基本不变" if abs(up) < 0.2 else False)
        R.row(f"{lab}随噪声", "增多", "，".join(f"{c} {v:.3f}" for c, v in fl.items()) + f"（σ 10 对 σ 0：{100 * up:+.0f}%）", ok)
    for key, label in (("exec_kink_x100", "执行拐折"), ("track_mean", "跟踪误差")):
        res, ok = [], True
        for c in ("lidar5", "lidar10"):
            for sc in SCENES:
                for g, eta in GUIDES:
                    w, n = wins(by_seed(L, key, method="nca_warm", scene=sc, guide=g, eta=eta, cost=c),
                                by_seed(L, key, method="dp_warm", scene=sc, guide=g, eta=eta, cost=c))
                    res.append(f"{c} {sc} {g} {w}/{n}")
                    ok &= w >= 4
        R.row(f"NCA 的{label}低于 DP 3 步（种子数）", "≥ 4/5", "，".join(res), ok)
    res, ok = [], True
    for c in ("lidar5", "lidar10"):
        v = {m: np.mean([mean(by_seed(L, "pass_flips", method=m, scene=sc, guide=g, eta=eta, cost=c))
                         for sc in SCENES for g, eta in GUIDES]) for m in NAME}
        res.append(f"{c}：NCA {v['nca_warm']:.2f}，DP3 {v['dp_warm']:.2f}，DP10 {v['dp_warm10']:.2f}")
        ok &= v["nca_warm"] < v["dp_warm"]
    R.row("NCA 的绕行侧改变比 DP 3 步少（固定坐标）", "是（约 60%）", "，".join(res), ok)


def check_moving(R):
    V = load("s2_main")
    R.head("预测 6：移动障碍（主设置）")
    if not V:
        R.note("还没有结果。")
        return
    c = {m: mean(by_seed(V, "collision", method=m, scene="moving", guide="none")) for m in NAME}
    R.row("不引导时的碰撞", "30–60%", "，".join(f"{NAME[m]} {100 * v:.1f}%" for m, v in c.items()), all(0.3 <= v <= 0.6 for v in c.values()))
    s = {m: mean(by_seed(V, "success", method=m, scene="moving", guide="interleave", eta=0.3, cost="analytic")) for m in NAME}
    R.row("interleave 0.3（解析代价）的成功率", "75–92%", "，".join(f"{NAME[m]} {100 * v:.1f}%" for m, v in s.items()),
          all(0.75 <= v <= 0.92 for v in s.values()))
    R.row("NCA 和 DP 的成功率差", "≤ 4 个点", f"最大 {100 * max(abs(s['nca_warm'] - s[m]) for m in ('dp_warm', 'dp_warm10')):.1f} 个点",
          max(abs(s["nca_warm"] - s[m]) for m in ("dp_warm", "dp_warm10")) <= 0.04)
    k = {m: mean(by_seed(V, "exec_kink_x100", method=m, scene="moving", guide="interleave", eta=0.3, cost="analytic")) for m in NAME}
    R.row("执行拐折", "NCA 最低", "，".join(f"{NAME[m]} {v:.2f}" for m, v in k.items()), k["nca_warm"] < min(k["dp_warm"], k["dp_warm10"]))
    d = [100 * (mean(by_seed(V, "success", method=m, scene="moving", guide=g, eta=eta, cost="analytic"))
                - mean(by_seed(V, "success", method=m, scene="moving", guide=g, eta=eta, cost="lidar5"))) for g, eta in GUIDES for m in NAME]
    R.row("LiDAR σ = 5 cm 比解析代价", "低 3–8 个点", f"低 {np.mean(d):.1f} 个点（{min(d):.1f} 到 {max(d):.1f}）", 3 <= np.mean(d) <= 8)


def explore_margin(R):
    """不是预测：看过主设置的结果后追加的（NOTES 第 21.2 节）。"""
    M, X = load("s1_main"), load("s1_main_m05")
    R.L += ["", "## 探索（看过主设置之后加的）：代价的 margin 加上机器人半径（0.03 → 0.05，主设置、解析代价）"]
    if not X:
        R.note("还没有结果。")
        return
    R.L += ["", "| 场景 | 引导 | 方法 | 成功率 | 碰撞 | 执行拐折 | 间隙 < 5 cm |", "|---|---|---|---|---|---|---|"]
    for sc in SCENES:
        for g, eta in GUIDES:
            for m in NAME:
                def f(rows, k):
                    return mean(by_seed(rows, k, method=m, scene=sc, guide=g, eta=eta))
                R.L.append(f"| {sc} | {g} {eta:g} | {NAME[m]} | {100 * f(M, 'success'):.1f}% → {100 * f(X, 'success'):.1f}% | "
                           f"{100 * f(M, 'collision'):.1f}% → {100 * f(X, 'collision'):.1f}% | "
                           f"{f(M, 'exec_kink_x100'):.2f} → {f(X, 'exec_kink_x100'):.2f} | "
                           f"{100 * f(M, 'near_miss'):.1f}% → {100 * f(X, 'near_miss'):.1f}% |")
    explore_lidar_margin(R, X)


def explore_lidar_margin(R, X):
    """第二批探索（看过 LiDAR 的结果后加的，NOTES 第 21.4 节）：margin 0.05 + LiDAR。预测是跑之前写的，比较对象是 s1_main_m05。"""
    L, Y = load("s1_lidar"), load("s1_lidar_m05")
    R.L += ["", "## 探索（看过 LiDAR 之后加的）：margin 0.05 + LiDAR σ = 5、10 cm"]
    if not Y or not X:
        R.note("还没有结果。")
        return
    R.L += ["", "成功率（%），NCA 再生 / DP 3 步 / DP 10 步；箭头左边是 margin 0.03，右边是 margin 0.05。", "",
            "| 场景 | 引导 | 解析代价 | σ = 5 cm | σ = 10 cm |", "|---|---|---|---|---|"]
    M = load("s1_main")

    def s(rows, m, sc, g, eta, cost):
        kw = dict(cost=cost) if cost != "analytic" else {}
        return 100 * mean(by_seed(rows, "success", method=m, scene=sc, guide=g, eta=eta, **kw))

    for sc in SCENES:
        for g, eta in GUIDES:
            cells = []
            for cost, old, new in (("analytic", M, X), ("lidar5", L, Y), ("lidar10", L, Y)):
                cells.append(" / ".join(f"{s(old, m, sc, g, eta, cost):.1f}" for m in NAME) + " → "
                             + " / ".join(f"{s(new, m, sc, g, eta, cost):.1f}" for m in NAME))
            R.L.append(f"| {sc} | {g} {eta:g} | " + " | ".join(cells) + " |")
    R.L.append("")
    R.table = False

    def drop(cost, g, eta):
        return [s(X, m, sc, g, eta, "analytic") - s(Y, m, sc, g, eta, cost) for sc in SCENES for m in NAME]

    d = drop("lidar5", "post", 0.1)
    R.row("σ = 5 cm，post 比解析代价（都是 margin 0.05）低", "≤ 5 个点（margin 0.03 时 20.2）",
          f"平均 {np.mean(d):.1f}（{min(d):.1f} 到 {max(d):.1f}）", np.mean(d) <= 5)
    d = drop("lidar5", "interleave", 0.3)
    R.row("σ = 5 cm，interleave 比解析代价低", "≤ 3 个点", f"平均 {np.mean(d):.1f}（{min(d):.1f} 到 {max(d):.1f}）", np.mean(d) <= 3)
    d = drop("lidar10", "post", 0.1) + drop("lidar10", "interleave", 0.3)
    R.row("σ = 10 cm 比解析代价低", "平均 5–20 个点", f"平均 {np.mean(d):.1f}（{min(d):.1f} 到 {max(d):.1f}）", 5 <= np.mean(d) <= 20)
    gap = [s(Y, "nca_warm", sc, "post", 0.1, "lidar5") - max(s(Y, m, sc, "post", 0.1, "lidar5") for m in ("dp_warm", "dp_warm10"))
           for sc in SCENES]
    R.row("σ = 5 cm，post：NCA 比两种 DP 里好的那个高", "≤ 3 个点（margin 0.03 时 left 高 10.4）",
          "，".join(f"{sc} {v:+.1f}" for sc, v in zip(SCENES, gap)), max(gap) <= 3)


def paired_rows(A, B):
    """逐回合配对（同一起点和障碍）：A、B 是两种方式的行（同一组种子），a 成功、b 失败的回合数，反过来的回合数，
    双侧符号检验的 p。把各个种子混在一起算，没考虑种子间的相关，只作参考。需要 --save_episodes 存的逐回合结果。"""
    bm = {r["seed"]: r for r in B}
    n_ab = n_ba = 0
    for ra in A:
        rb = bm.get(ra["seed"])
        if rb is None or "episodes" not in ra or "episodes" not in rb:
            continue
        for ea, eb in zip(ra["episodes"], rb["episodes"]):
            n_ab += ea["status"] == 1 and eb["status"] != 1
            n_ba += eb["status"] == 1 and ea["status"] != 1
    n, k = n_ab + n_ba, min(n_ab, n_ba)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else float("nan")
    return n_ab, n_ba, p


def paired(rows, a, b, **kw):
    """同一个结果文件里两种方法的逐回合配对，见 paired_rows。"""
    return paired_rows(sel(rows, method=a, **kw), sel(rows, method=b, **kw))


def collision_sources(z, G="interleave_0.3", methods=None):
    """--stage paths 的轨迹里，每种方法的碰撞回合：撞上前 0.5 秒（5 个仿真步）内偏离参考的最大值（m），
    和撞的是什么（碰撞后那一步的位置离哪个障碍表面最近：矩形的角、矩形的边，还是圆）。REF[t] 对 P[t]。"""
    out = {}
    for m in methods or NAME:
        k = f"{m}__{G}__"
        if k + "status" not in z.files:
            continue
        devs, objs = [], []
        for e in np.flatnonzero(z[k + "status"] == 2):
            L = int(z[k + "nstep"][e])
            P, REF = z[k + "P"][e], z[k + "REF"][e]
            err = np.linalg.norm(REF[max(0, L - 5):L] - P[max(0, L - 5):L], axis=1)
            devs.append(float(err.max()) if len(err) else float("nan"))
            p = P[L]
            q = np.abs(p - 5.0) - np.array([1.1, 0.75])                      # 中央矩形（世界坐标）
            d_box = np.linalg.norm(np.maximum(q, 0.0)) + min(q.max(), 0.0)
            c = z["circ"][e]
            d_c = np.linalg.norm(p - (c[:, :2] * 5 + 5), axis=1) - c[:, 2] * 5
            objs.append(("矩形角" if (q > 0).all() else "矩形边") if d_box <= d_c.min() else "圆")
        out[m] = dict(n=len(devs), dev=np.array(devs), obj=objs)
    return out


def check_random4(R):
    """第 21.8 节：多圆场景 random4。预测是跑之前写的；“random2 的同一格”指同一个 tag、同样的代价和引导。"""
    T, M, F, L = load("s1_teleport"), load("s1_main"), load("s1_fast"), load("s1_lidar")
    X, Y = load("s1_main_m05"), load("s1_lidar_m05")
    R.head("第 21.8 节：多圆场景 random4（预测是跑之前写的）")
    if not sel(X, scene="random4"):
        R.note("还没有结果。")
        return
    I, P = dict(guide="interleave", eta=0.3), dict(guide="post", eta=0.1)
    settings = [("瞬移", T, {}, True), ("IR-SIM margin 0.15 m", M, {}, True), ("快档", F, {}, True),
                ("LiDAR σ 0（margin 0.15 m）", L, dict(cost="lidar0"), False),
                ("LiDAR σ 5 cm（margin 0.15 m）", L, dict(cost="lidar5"), False),
                ("LiDAR σ 10 cm（margin 0.15 m）", L, dict(cost="lidar10"), False),
                ("margin 0.25 m", X, {}, False), ("margin 0.25 m + σ 5 cm", Y, dict(cost="lidar5"), False),
                ("margin 0.25 m + σ 10 cm", Y, dict(cost="lidar10"), False)]

    def s(rows, m, sc, **kw):
        return 100 * mean(by_seed(rows, "success", method=m, scene=sc, **kw))

    # 成功率总表（不是预测）
    for gname, gkw in (("interleave 0.3", I), ("post 0.1", P)):
        R.L += ["", f"成功率（%，NCA 再生 / DP 3 步 / DP 10 步），{gname}：", "",
                "| 设置 | random2 | random4 | random4 上 NCA 高于 DP 10 步的种子 |", "|---|---|---|---|"]
        for lab, rows, kw, _ in settings:
            w, n = wins(by_seed(rows, "success", method="dp_warm10", scene="random4", **gkw, **kw),
                        by_seed(rows, "success", method="nca_warm", scene="random4", **gkw, **kw))
            R.L.append(f"| {lab} | " + " | ".join(" / ".join(f"{s(rows, m, sc, **gkw, **kw):.1f}" for m in NAME)
                                                  for sc in ("random2", "random4")) + f" | {w}/{n} |")
    R.L.append("")
    R.table = False
    # 预测 1：难度
    worse = []
    for lab, rows, kw, has_none in settings:
        for gname, gkw in ([("不引导", dict(guide="none"))] if has_none else []) + [("interleave", I), ("post", P)]:
            a = np.mean([s(rows, m, "random4", **gkw, **kw) for m in NAME])
            b = np.mean([s(rows, m, "random2", **gkw, **kw) for m in NAME])
            if not a < b:
                worse.append(f"{lab} {gname} {a:.1f} 对 {b:.1f}")
    R.row("1. 三种方法平均的成功率低于 random2 的同一格", "每个设置、每种引导都低",
          "都低" if not worse else "不低于 random2：" + "，".join(worse), not worse)
    nn = {f"{lab} {NAME[m]}": s(rows, m, "random4", guide="none") for lab, rows in (("主设置", M), ("快档", F)) for m in NAME}
    R.row("1. IR-SIM 里不引导的成功率", "≤ 5%", "，".join(f"{k} {v:.1f}%" for k, v in nn.items()), max(nn.values()) <= 5)
    a, b = s(X, "nca_warm", "random4", **I), s(X, "dp_warm10", "random4", **I)
    R.row("1. margin 0.25 m、interleave 0.3 的成功率", "NCA 85–96%，DP 10 步 75–92%", f"NCA {a:.1f}%，DP 10 步 {b:.1f}%",
          85 <= a <= 96 and 75 <= b <= 92)

    def gap(rows, dp, **kw):
        nca = by_seed(rows, "success", method="nca_warm", scene="random4", **kw)
        d = by_seed(rows, "success", method=dp, scene="random4", **kw)
        k = sorted(set(nca) & set(d))
        v = 100 * np.array([nca[i] - d[i] for i in k])
        return (float(v.mean()) if len(v) else float("nan")), int((v > 0).sum()), len(v)

    # 预测 2：主表
    g10, w10, n10 = gap(X, "dp_warm10", **I)
    g3, w3, n3 = gap(X, "dp_warm", **I)
    R.row("2. 主表（margin 0.25 m、interleave 0.3）：NCA 对 DP 10 步", "≥ 4/5 个种子更高，平均高 ≥ 3 个点（约 65%）",
          f"高 {g10:+.1f} 个点，{w10}/{n10} 个种子", w10 >= 4 and g10 >= 3)
    R.row("2. 同上，差距不小于 random2 的 5.4 个点", "约 45%", f"{g10:+.1f}", g10 >= 5.4)
    R.row("2. 同上，NCA 对 DP 3 步", "≥ 4/5 个种子，≥ 3 个点", f"高 {g3:+.1f} 个点，{w3}/{n3} 个种子", w3 >= 4 and g3 >= 3)
    rule = ("论文写“两个及更多随机圆的场景”" if w10 >= 4 and g10 >= 3 else
            "方向成立但弱，照实写数字" if w10 >= 4 else "说法收窄成“两个随机圆的场景”，random4 作为反例照实写")
    R.note(f"决定规则（跑之前定的）：{rule}。")
    R.table = False
    # 预测 3：其他设置
    for lab, rows, kw, pred, ok_fn in (
            ("瞬移", T, {}, "NCA 高 0–6 个点", lambda g, w, n: 0 <= g <= 6),
            ("IR-SIM margin 0.15 m", M, {}, "NCA 更高，≥ 4/5 个种子", lambda g, w, n: w >= 4),
            ("margin 0.25 m + σ 5 cm", Y, dict(cost="lidar5"), "NCA 更高，≥ 4/5 个种子", lambda g, w, n: w >= 4),
            ("margin 0.25 m + σ 10 cm", Y, dict(cost="lidar10"), "NCA 更高，≥ 4/5 个种子", lambda g, w, n: w >= 4),
            ("快档", F, {}, "NCA 高 ≥ 5 个点，≥ 4/5 个种子", lambda g, w, n: g >= 5 and w >= 4),
            ("margin 0.15 m + σ 5 cm", L, dict(cost="lidar5"), "相差 ≤ 3 个点", lambda g, w, n: abs(g) <= 3),
            ("margin 0.15 m + σ 10 cm", L, dict(cost="lidar10"), "不预测", None)):
        g, w, n = gap(rows, "dp_warm10", **I, **kw)
        R.row(f"3. {lab}，interleave：NCA 对 DP 10 步", pred, f"{g:+.1f} 个点，{w}/{n} 个种子更高",
              "—" if ok_fn is None else ok_fn(g, w, n))
    g, w, n = gap(X, "dp_warm10", **P)
    R.row("4. margin 0.25 m、post 0.1：NCA 对 DP 10 步", "相差 ≤ 3 个点", f"{g:+.1f} 个点，{w}/{n} 个种子更高", abs(g) <= 3)
    # 预测 5：噪声（三种方法平均，比较对象是同 margin 的解析代价）
    dr = {(c, gn): np.mean([s(X, m, "random4", **gk) - s(Y, m, "random4", cost=c, **gk) for m in NAME])
          for c in ("lidar5", "lidar10") for gn, gk in (("interleave", I), ("post", P))}
    R.row("5. σ = 5 cm（margin 0.25 m）比解析代价低", "post ≤ 5 个点，interleave ≤ 3 个点",
          f"post {dr['lidar5', 'post']:.1f}，interleave {dr['lidar5', 'interleave']:.1f}",
          dr["lidar5", "post"] <= 5 and dr["lidar5", "interleave"] <= 3)
    R.row("5. σ = 10 cm：post 掉的点数 ≥ interleave 的 2 倍", "是",
          f"post {dr['lidar10', 'post']:.1f}，interleave {dr['lidar10', 'interleave']:.1f}",
          dr["lidar10", "post"] >= 2 * dr["lidar10", "interleave"])
    # 预测 6、7：一致性和路径（margin 0.25 m、解析代价、interleave 0.3）
    pf = {m: by_seed(X, "pass_flips", method=m, scene="random4", **I) for m in NAME}
    w, n = wins(pf["nca_warm"], pf["dp_warm10"])
    R.row("6. 绕行侧改变：NCA ≤ DP 10 步的一半，≥ 4/5 个种子更少", "约 70%",
          f"NCA {mean(pf['nca_warm']):.3f}，DP 3 步 {mean(pf['dp_warm']):.3f}，DP 10 步 {mean(pf['dp_warm10']):.3f}；{w}/{n}",
          mean(pf["nca_warm"]) <= 0.5 * mean(pf["dp_warm10"]) and w >= 4)
    res, ok = [], True
    for key, lab, sc_ in (("exec_kink_x100", "执行拐折", 1.0), ("track_max", "最大跟踪误差（cm）", 100.0)):
        a, b = by_seed(X, key, method="nca_warm", scene="random4", **I), by_seed(X, key, method="dp_warm10", scene="random4", **I)
        w, n = wins(a, b)
        res.append(f"{lab} NCA {sc_ * mean(a):.1f} 对 {sc_ * mean(b):.1f}（{w}/{n}）")
        ok &= w >= 4
    R.row("7. NCA 的执行拐折、最大跟踪误差低于 DP 10 步", "各 ≥ 4/5 个种子（约 65%）", "，".join(res), ok)
    # 预测 8：碰撞来源（种子 0 的前 100 个回合）
    for tag, lab in (("s1_main_m05", "margin 0.25 m"), ("s1_main", "margin 0.15 m")):
        z = load_paths("random4", tag=tag)
        if z is None:
            R.note(f"{lab} 的轨迹还没有。")
            R.table = False
            continue
        cs = collision_sources(z)
        desc = []
        for m, c in cs.items():
            objs = {o: c["obj"].count(o) for o in ("矩形角", "矩形边", "圆") if o in c["obj"]}
            desc.append(f"{NAME[m]} 撞 {c['n']} 次（" + "、".join(f"{o} {k}" for o, k in objs.items()) +
                        (f"；偏离中位数 {100 * np.median(c['dev']):.0f} cm，≥ 30 cm 的 {int((c['dev'] >= 0.3).sum())} 次" if c["n"] else "") + "）")
        c10, cn = cs["dp_warm10"], cs["nca_warm"]
        ok = (c10["n"] > cn["n"] and c10["n"] > 0 and (c10["dev"] >= 0.3).mean() > 0.5) if tag == "s1_main_m05" else "—"
        R.row(f"8. 碰撞来源（{lab}，interleave 0.3，种子 0 的前 100 个回合）",
              "DP 10 步撞得比 NCA 多，其中一半以上偏离参考 ≥ 30 cm" if tag == "s1_main_m05" else "（对照，不是预测）",
              "；".join(desc), ok)
    # 逐回合配对（不是预测）
    R.L += ["", "逐回合配对（random4，同一起点和障碍，5 个种子 × 500 回合；把种子混在一起算，只作参考）：", "",
            "| 设置 | 引导 | NCA 成功、DP 3 步失败 / 反过来 | p | NCA 成功、DP 10 步失败 / 反过来 | p |", "|---|---|---|---|---|---|"]
    for lab, rows in (("margin 0.15 m", M), ("margin 0.25 m", X)):
        for gname, gk in (("interleave 0.3", I), ("post 0.1", P)):
            cells = []
            for dp in ("dp_warm", "dp_warm10"):
                ab, ba, p = paired(rows, "nca_warm", dp, scene="random4", **gk)
                cells += [f"{ab} / {ba}", f"{p:.2g}"]
            R.L.append(f"| {lab} | {gname} | " + " | ".join(cells) + " |")
    R.L.append("")
    R.table = False
    # 按圆和矩形之间最窄的缝分组（不是预测）：缝不够机器人加 margin 通过时，只能从圆的外侧绕
    gmin = random4_gaps()
    if gmin is None:
        return
    bins = GAP_BINS
    n_bin = [sum(int(((g >= lo) & (g < hi)).sum()) for g in gmin.values()) for _, lo, hi in bins]
    R.L += ["", "按圆和矩形之间最窄的缝（四个圆里最窄的那个）分组的成功率（random4，种子 0–4 × 500 回合；不是预测）。"
            f"回合数：{'，'.join(f'{b[0]} {n}' for b, n in zip(bins, n_bin))}。", "",
            "| 设置 | 引导 | 方法 | " + " | ".join(f"缝 {b[0]}" for b in bins) + " |", "|---|---|---|---|---|---|"]
    for lab, rows in (("margin 0.15 m", M), ("margin 0.25 m", X)):
        for gname, gk in (("interleave 0.3", I), ("post 0.1", P)):
            for m in NAME:
                hit = by_gap(sel(rows, method=m, scene="random4", **gk), gmin)
                R.L.append(f"| {lab} | {gname} | {NAME[m]} | "
                           + " | ".join(f"{100 * a / n:.1f}%" if n else "–" for a, n in hit) + " |")
    R.L.append("")
    R.table = False


GAP_BINS = [("< 0.3 m", 0.0, 0.3), ("0.3–0.5 m", 0.3, 0.5), ("≥ 0.5 m", 0.5, 99.0)]


def scene_gaps(scene):
    """{种子: 每个回合所有圆里离矩形最近的那个的缝宽（m）}；没有 <场景>_circles.npz 时返回 None。"""
    C = load_circles(scene)
    if C is None:
        return None
    return {s: box_gaps(C[f"seed{s}"]).min(-1) for s in range(5) if f"seed{s}" in C.files}


def random4_gaps():
    return scene_gaps("random4")


def by_gap(rows, gmin):
    """按缝宽（GAP_BINS）分组的 [成功回合数, 回合数]，rows 要有逐回合结果。"""
    hit = np.zeros((len(GAP_BINS), 2))
    for r in rows:
        if "episodes" not in r or r["seed"] not in gmin:
            continue
        g = gmin[r["seed"]]
        for e, ep in enumerate(r["episodes"]):
            for bi, (_, lo, hi) in enumerate(GAP_BINS):
                if lo <= g[e] < hi:
                    hit[bi] += (ep["status"] == 1, 1)
    return hit


# ----------------------------------------------------------------------------- 第 21.9 节：DP 的 interleave 不重算 ε

KNAME = {"dp_warm_keep": "DP 3 步保留 ε", "dp_warm10_keep": "DP 10 步保留 ε"}
ETAS = (0.1, 0.3)
TIME_KEYS = {"seconds", "ms_per_plan", "ms_per_sim_step", "seconds_make"}


def job_key(r):
    return r["method"], r["scene"], r["cost"], r["guide"], float(r["eta"]), int(r["seed"])


def best_eta(rows, m, sc, **kw):
    """η 0.1、0.3 里平均成功率高的那个（第 21.9 节没写 η 的预测都按它算）。返回 (η, {种子: 成功率})。"""
    cand = [(mean(by_seed(rows, "success", method=m, scene=sc, guide="interleave", eta=e, **kw)), e) for e in ETAS]
    cand = [c for c in cand if np.isfinite(c[0])]
    if not cand:
        return float("nan"), {}
    e = max(cand)[1]
    return e, by_seed(rows, "success", method=m, scene=sc, guide="interleave", eta=e, **kw)


def seed_gap(a, b):
    """{种子: 成功率} 两组逐种子相减（a − b，个点）：均值、a 更高的种子数、共同的种子数。"""
    k = sorted(set(a) & set(b))
    v = 100 * np.array([a[i] - b[i] for i in k])
    return (float(v.mean()) if len(v) else float("nan")), int((v > 0).sum()), len(v)


def best_placement(base, keep, m, sc):
    """每种方法自己最好的放法（平均成功率最高）：NCA 在 interleave 0.3 和 post 0.1 里挑，
    DP 另外加上保留 ε 的 interleave η 0.1、0.3（第 21.9 节）。返回 (放法, {种子: 成功率})。"""
    cand = [(f"interleave 0.3", by_seed(base, "success", method=m, scene=sc, guide="interleave", eta=0.3)),
            (f"post 0.1", by_seed(base, "success", method=m, scene=sc, guide="post", eta=0.1))]
    if m != "nca_warm":
        cand += [(f"保留 ε η {e:g}", by_seed(keep, "success", method=m + "_keep", scene=sc, guide="interleave", eta=e))
                 for e in ETAS]
    cand = [c for c in cand if c[1]]
    return max(cand, key=lambda c: round(mean(c[1]), 9)) if cand else ("–", {})


def check_keep(R):
    """第 21.9 节：DP 的 interleave 推完 x0 预测以后不重算 ε（保留 ε，推动全部带进下一步）。预测是跑之前写的；
    瞬移的基准是 s1_teleport（margin 0.15 m），IR-SIM 的基准是 s1_main_m05（margin 0.25 m）。"""
    T, X = load("s1_teleport"), load("s1_main_m05")
    KT, KX = load("s3_keep_teleport"), load("s3_keep_m05")
    VT, VX = load("s3_verify_teleport"), load("s3_verify_m05")
    R.head("第 21.9 节：DP 的 interleave 不重算 ε（预测是跑之前写的）")
    if VT or VX:                          # 改过 GuidedDP 以后，默认实现（重算 ε）的结果要和原来逐项相同
        n = bad = 0
        for new, old in ((VT, T), (VX, X)):
            ref = {job_key(r): r for r in old}
            for r in new:
                o, n = ref.get(job_key(r)), n + 1
                bad += o is None or any(json.dumps(r.get(k), sort_keys=True) != json.dumps(o.get(k), sort_keys=True)
                                        for k in (set(r) | set(o)) - TIME_KEYS)
        R.row("核对：改过代码后，默认实现（重算 ε）的 DP", "和原来逐项相同（耗时除外，IR-SIM 的逐回合结果也比）",
              f"{n} 次评估（瞬移 {len(VT)}，IR-SIM {len(VX)}），{bad} 次不同", n > 0 and bad == 0)
    if not KT and not KX:
        R.note("还没有结果。")
        return
    I3 = dict(guide="interleave", eta=0.3)

    def s(rows, m, sc, **kw):
        return 100 * mean(by_seed(rows, "success", method=m, scene=sc, **kw))

    # 成功率总表（不是预测）
    for lab, base, keep in (("瞬移（margin 0.15 m）", T, KT), ("IR-SIM（margin 0.25 m）", X, KX)):
        R.L += ["", f"成功率（%），{lab}，interleave；“原来” = 推完重算 ε，η 0.3：", "",
                "| 场景 | NCA η 0.3 | DP 3 步原来 | 保留 ε η 0.1 | 保留 ε η 0.3 | DP 10 步原来 | 保留 ε η 0.1 | 保留 ε η 0.3 "
                "| post 0.1：NCA / DP 3 步 / DP 10 步 |", "|---|---|---|---|---|---|---|---|---|"]
        for sc in FIG_SCENES:
            cells = [s(base, "nca_warm", sc, **I3)]
            for m in ("dp_warm", "dp_warm10"):
                cells += [s(base, m, sc, **I3)] + [s(keep, m + "_keep", sc, guide="interleave", eta=e) for e in ETAS]
            R.L.append(f"| {sc} | " + " | ".join(f"{v:.1f}" for v in cells) + " | "
                       + " / ".join(f"{s(base, m, sc, guide='post', eta=0.1):.1f}" for m in NAME) + " |")
    R.L.append("")
    R.table = False
    # 预测 1：瞬移
    a, b = s(KT, "dp_warm10_keep", "random4", **I3), s(KT, "dp_warm10_keep", "random2", **I3)
    R.row("1. 瞬移、interleave 0.3：DP 10 步保留 ε", "random4 ≥ 95%（原来 83.5），random2 ≥ 98.5%（原来 96.6）（约 75%）",
          f"random4 {a:.1f}%，random2 {b:.1f}%", a >= 95 and b >= 98.5)
    c = s(KT, "dp_warm_keep", "random4", **I3)
    R.row("1. 瞬移、interleave 0.3：DP 3 步保留 ε，random4", "≥ 97.5%（原来 97.5）", f"{c:.1f}%", c >= 97.5)
    to = max(((100 * mean(by_seed(KT, "timeout", method=m, scene=sc, guide="interleave", eta=e)), f"{KNAME[m]}，{sc}，η {e:g}")
              for m in KNAME for sc in FIG_SCENES for e in ETAS), key=lambda t: -1 if not np.isfinite(t[0]) else t[0])
    R.row("1. 瞬移：保留 ε 的超时", "所有场景、两种 η 都 ≤ 1%", f"最大 {to[0]:.1f}%（{to[1]}）", to[0] <= 1)
    # 预测 2、3：random4、margin 0.25 m
    nca = by_seed(X, "success", method="nca_warm", scene="random4", **I3)
    e10, d10 = best_eta(KX, "dp_warm10_keep", "random4")
    g, w, n = seed_gap(nca, d10)
    v = 100 * mean(d10)
    R.row("2. random4、margin 0.25 m：DP 10 步保留 ε（η 取 0.1、0.3 里好的）", "62–82%（原来 47.1）",
          f"{v:.1f}%（η {e10:g}）", 62 <= v <= 82)
    R.row("2. 同上：NCA（79.4%）高出的点数", "缩小一半以上，≤ 16（原来 32.3）（约 75%）", f"{g:+.1f}", g <= 16)
    R.row("2. 同上：NCA 仍然更高", "≥ 4/5 个种子（约 60%）", f"{w}/{n} 个种子", w >= 4)
    R.row("2. 同上：NCA 高 ≥ 3 个点且 ≥ 4/5 个种子", "约 45%", f"{g:+.1f} 个点，{w}/{n}", g >= 3 and w >= 4)
    e3, d3 = best_eta(KX, "dp_warm_keep", "random4")
    g3, w3, n3 = seed_gap(nca, d3)
    v3 = 100 * mean(d3)
    R.row("3. 同上，DP 3 步保留 ε（η 取好的）", "50–68%（原来 56.2）；NCA 仍高 ≥ 10 个点、5/5 个种子",
          f"{v3:.1f}%（η {e3:g}）；NCA 高 {g3:+.1f} 个点，{w3}/{n3}", 50 <= v3 <= 68 and g3 >= 10 and w3 == n3 == 5)
    # 预测 4：其他场景
    e2, d2 = best_eta(KX, "dp_warm10_keep", "random2")
    v2, nca2 = 100 * mean(d2), s(X, "nca_warm", "random2", **I3)
    R.row("4. random2、margin 0.25 m：DP 10 步保留 ε（η 取好的）", "92–97%（原来 91.3），和 NCA（96.7）相差 ≤ 3 个点",
          f"{v2:.1f}%（η {e2:g}），NCA 高 {nca2 - v2:+.1f}", 92 <= v2 <= 97 and abs(nca2 - v2) <= 3)
    res, ok = [], True
    for sc in ("left", "big"):
        for m in KNAME:
            e, d = best_eta(KX, m, sc)
            res.append(f"{sc} {KNAME[m]} {100 * mean(d):.1f}（η {e:g}）")
            ok &= 100 * mean(d) >= 97.5
    R.row("4. left、big：两种步数保留 ε（η 取好的）", "都 ≥ 97.5%", "，".join(res), ok)
    # 预测 5：一致性
    pn = mean(by_seed(X, "pass_flips", method="nca_warm", scene="random4", **I3))
    res, ok = [], True
    for m in KNAME:
        for e in ETAS:
            v = mean(by_seed(KX, "pass_flips", method=m, scene="random4", guide="interleave", eta=e))
            res.append(f"{KNAME[m]} η {e:g} {v:.3f}")
            ok &= v >= 5 * pn
    R.row("5. random4、margin 0.25 m：保留 ε 后 DP 的绕行侧改变（两种步数、两种 η）", f"都 ≥ NCA（{pn:.3f}）的 5 倍（约 80%）",
          "，".join(res), ok)
    # 决定规则：NCA 对 DP 10 步三种 interleave 里最好的那个
    cands = [("原来的 interleave η 0.3", by_seed(X, "success", method="dp_warm10", scene="random4", **I3))]
    cands += [(f"保留 ε η {e:g}", by_seed(KX, "success", method="dp_warm10_keep", scene="random4", guide="interleave", eta=e))
              for e in ETAS]
    lab, best = max(cands, key=lambda c: round(mean(c[1]), 9) if c[1] else -1)
    g, w, n = seed_gap(nca, best)
    rule = ("论文可以写“推动用同样的方式带进下一步时，NCA 仍更能接住边生成边加的修正”，interleave 的基线换成保留 ε 的 DP"
            if g >= 3 and w >= 4 else
            "interleave 下的大差距主要来自实现：论文写“推动全部带进去以后，interleave 分不出两种生成器”，主结论放在 post"
            "（或每种方法最好的放法）和一致性上，主表里 DP 的 interleave 用最好的那种")
    R.note(f"决定规则（跑之前定的）：random4、margin 0.25 m 上 DP 10 步三种 interleave 里最好的是{lab}（{100 * mean(best):.1f}%），"
           f"NCA（interleave 0.3，{100 * mean(nca):.1f}%）高 {g:+.1f} 个点、{w}/{n} 个种子 → {rule}。")
    R.table = False
    # 路径和一致性（不是预测）：random4、margin 0.25 m、interleave
    rows_v = [("NCA 再生 η 0.3", X, "nca_warm", 0.3)] + [(f"{NAME[m]}原来 η 0.3", X, m, 0.3) for m in ("dp_warm", "dp_warm10")]
    rows_v += [(f"{KNAME[m]} η {e:g}", KX, m, e) for m in KNAME for e in ETAS]
    R.L += ["", "random4、margin 0.25 m、interleave 的其他指标（种子均值；拐折、跟踪只在成功回合上算；不是预测）：", "",
            "| 方式 | 成功率 | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | 绕行侧改变 | NCA 高于它的种子 |", "|---|---|---|---|---|---|---|"]
    for lab, rows, m, e in rows_v:
        kw = dict(method=m, scene="random4", guide="interleave", eta=e)
        sw = "–" if m == "nca_warm" else "{1}/{2}".format(*seed_gap(nca, by_seed(rows, "success", **kw)))
        R.L.append(f"| {lab} | {100 * mean(by_seed(rows, 'success', **kw)):.1f}% | {mean(by_seed(rows, 'cmd_kink_x100', **kw)):.1f} | "
                   f"{mean(by_seed(rows, 'exec_kink_x100', **kw)):.1f} | {100 * mean(by_seed(rows, 'track_max', **kw)):.1f} | "
                   f"{mean(by_seed(rows, 'pass_flips', **kw)):.3f} | {sw} |")
    R.L.append("")
    # 瞬移的计划拐折（不是预测）
    R.L += ["瞬移（margin 0.15 m）、interleave 的计划最大拐折（成功回合）：", "",
            "| 场景 | NCA η 0.3 | DP 3 步原来 | 保留 ε η 0.1 | 保留 ε η 0.3 | DP 10 步原来 | 保留 ε η 0.1 | 保留 ε η 0.3 |",
            "|---|---|---|---|---|---|---|---|"]
    for sc in FIG_SCENES:
        cells = [mean(by_seed(T, "cmd_kink_x100", method="nca_warm", scene=sc, **I3))]
        for m in ("dp_warm", "dp_warm10"):
            cells += [mean(by_seed(T, "cmd_kink_x100", method=m, scene=sc, **I3))]
            cells += [mean(by_seed(KT, "cmd_kink_x100", method=m + "_keep", scene=sc, guide="interleave", eta=e)) for e in ETAS]
        R.L.append(f"| {sc} | " + " | ".join(f"{v:.1f}" for v in cells) + " |")
    R.L.append("")
    # 每种方法用自己最好的放法（不是预测），把保留 ε 算进去
    R.L += ["每种方法用自己最好的放法（IR-SIM margin 0.25 m；NCA 在 interleave 0.3、post 0.1 里挑，DP 另外加上保留 ε 的 "
            "interleave η 0.1、0.3；挑平均成功率最高的；不是预测）：", "",
            "| 场景 | NCA 再生 | DP 3 步 | DP 10 步 | NCA 减 DP 10 步（个点） | NCA 更高的种子 |", "|---|---|---|---|---|---|"]
    for sc in FIG_SCENES:
        bp = {m: best_placement(X, KX, m, sc) for m in NAME}
        g, w, n = seed_gap(bp["nca_warm"][1], bp["dp_warm10"][1])
        R.L.append(f"| {sc} | " + " | ".join(f"{100 * mean(d):.1f}（{p}）" for p, d in bp.values()) + f" | {g:+.1f} | {w}/{n} |")
    R.L.append("")
    # 逐回合配对（不是预测）
    R.L += ["逐回合配对（random4、margin 0.25 m，NCA 是 interleave 0.3；种子混在一起，只作参考）：", "",
            "| 对比 | NCA 成功、对方失败 / 反过来 | p |", "|---|---|---|"]
    A = sel(X, method="nca_warm", scene="random4", **I3)
    for m in KNAME:
        for e in ETAS:
            ab, ba, p = paired_rows(A, sel(KX, method=m, scene="random4", guide="interleave", eta=e))
            R.L.append(f"| NCA 对 {KNAME[m]} η {e:g} | {ab} / {ba} | {p:.2g} |")
    R.L.append("")
    # 按缝宽分组（不是预测）
    gmin = random4_gaps()
    if gmin is not None:
        R.L += ["按圆和矩形之间最窄的缝分组的成功率（random4、margin 0.25 m、interleave；不是预测）：", "",
                "| 方式 | " + " | ".join(f"缝 {b[0]}" for b in GAP_BINS) + " |", "|---|---|---|---|"]
        for lab, rows, m, e in rows_v:
            hit = by_gap(sel(rows, method=m, scene="random4", guide="interleave", eta=e), gmin)
            R.L.append(f"| {lab} | " + " | ".join(f"{100 * a / k:.1f}%" if k else "–" for a, k in hit) + " |")
        R.L.append("")
    # 碰撞来源（种子 0 的前 100 个回合，不是预测）
    zk, z0 = load_paths("random4", tag="s3_keep_m05"), load_paths("random4", tag="s1_main_m05")
    if zk is not None:
        R.L += ["碰撞来源（random4、margin 0.25 m、种子 0 的前 100 个回合；撞的是碰撞后那一步离得最近的障碍表面，"
                "偏离 = 撞前 0.5 秒内离参考的最大值；不是预测）：", "",
                "| 方式 | 碰撞 | 矩形角 / 矩形边 / 圆 | 偏离中位数（cm） | 偏离 ≥ 30 cm |", "|---|---|---|---|---|"]
        srcs = []
        if z0 is not None:
            srcs += [(f"{NAME[m]} η 0.3", c) for m, c in collision_sources(z0).items()]
        for e in ETAS:
            srcs += [(f"{KNAME[m]} η {e:g}", c) for m, c in collision_sources(zk, f"interleave_{e:g}", KNAME).items()]
        for lab, c in srcs:
            R.L.append(f"| {lab} | {c['n']} | " + " / ".join(str(c["obj"].count(o)) for o in ("矩形角", "矩形边", "圆"))
                       + (f" | {100 * np.median(c['dev']):.0f} | {int((c['dev'] >= 0.3).sum())} |" if c["n"] else " | – | – |"))
        R.L.append("")
    R.table = False


# ----------------------------------------------------------------------------- 第 21.10 节：random4 上的 η 扫描

ETA_I = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0)
ETA_P = (0.03, 0.05, 0.1, 0.2, 0.3)
VAR_I = {"nca_warm": "NCA 再生", "dp_warm": "DP 3 步原来", "dp_warm_keep": "DP 3 步保留 ε",
         "dp_warm10": "DP 10 步原来", "dp_warm10_keep": "DP 10 步保留 ε"}
N_ETA = (len(VAR_I) * len(ETA_I) + len(NAME) * len(ETA_P)) * 5          # 250 次评估


def eta_opts(methods, guide):
    return [(m, guide, e) for m in methods for e in (ETA_I if guide == "interleave" else ETA_P)]


FAM = {"NCA interleave": eta_opts(["nca_warm"], "interleave"),
       "DP interleave": eta_opts(["dp_warm", "dp_warm_keep", "dp_warm10", "dp_warm10_keep"], "interleave"),
       "NCA post": eta_opts(["nca_warm"], "post"),
       "DP post": eta_opts(["dp_warm", "dp_warm10"], "post")}
FAM["NCA 两种放法"] = FAM["NCA interleave"] + FAM["NCA post"]
FAM["DP 两种放法"] = FAM["DP interleave"] + FAM["DP post"]


def olab(o):
    m, g, e = o
    return f"{VAR_I[m] if g == 'interleave' else NAME[m]}，{g} η {e:g}"


def opt_success(E, o, half=None, scene="random4"):
    """选项 o =（方法, 放法, η）的 {种子: 成功率}；half = 0 / 1 时只算前 / 后一半回合（逐回合结果）。"""
    out = {}
    for r in sel(E, method=o[0], scene=scene, guide=o[1], eta=o[2]):
        if half is None:
            out[r["seed"]] = r["success"]
        else:
            e = r["episodes"]
            k = len(e) // 2
            out[r["seed"]] = float(np.mean([x["status"] == 1 for x in (e[:k] if half == 0 else e[k:])]))
    return out


def pick(E, opts, half=None, scene="random4"):
    """opts 里 5 个种子平均成功率最高的那个（half：只用前 / 后一半回合挑；一样高时取排在前面的，
    均值先取到 1e-9，免得浮点误差决定打平时挑哪个）。返回 (选项, {种子: 成功率})。"""
    best = (-1.0, None, {})
    for o in opts:
        d = opt_success(E, o, half, scene)
        if len(d) == 5 and round(mean(d), 9) > best[0]:
            best = (round(mean(d), 9), o, d)
    return best[1], best[2]


def cv_pick(E, opts, scene="random4"):
    """二折交叉验证：在一半回合上挑（5 个种子合起来挑），在另一半上算，两半交换后合起来（两半一样大，合起来就是平均）。
    返回 ({种子: 成功率}, [两次挑中的选项])。不会高于在全部回合上挑的成功率。"""
    d, picks = {}, []
    for fit in (0, 1):
        o, _ = pick(E, opts, fit, scene)
        picks.append(o)
        for s, v in opt_success(E, o, 1 - fit, scene).items():
            d[s] = d.get(s, 0.0) + v / 2
    return d, picks


def rule(g, w):
    """第 21.10 节的决定规则：NCA 高 ≥ 3 个点、≥ 4/5 个种子 = 强；≥ 4/5 个种子但 < 3 个点 = 弱；否则不成立。"""
    return "强" if g >= 3 and w >= 4 else ("弱" if w >= 4 else "不成立")


RULE_ORDER = {"不成立": 0, "弱": 1, "强": 2}


def compare(E, fa, fb, scene="random4"):
    """两族选项各挑最好的（全部回合上挑，以及交叉验证），逐种子比较（fa − fb）。"""
    (oa, da), (ob, db) = pick(E, FAM[fa], scene=scene), pick(E, FAM[fb], scene=scene)
    (ca, pa), (cb, pb) = cv_pick(E, FAM[fa], scene), cv_pick(E, FAM[fb], scene)
    g, w, n = seed_gap(da, db)
    gc, wc, _ = seed_gap(ca, cb)
    return dict(oa=oa, da=da, ob=ob, db=db, g=g, w=w, n=n, ca=ca, cb=cb, pa=pa, pb=pb, gc=gc, wc=wc)


def check_eta(R):
    """第 21.10 节：random4、IR-SIM margin 0.25 m、解析代价上的 η 扫描（tag s4_eta_m05）。预测是跑之前写的；
    “最好的 η” = 5 个种子平均成功率最高的那个，同第 21.9 节。"""
    E = load("s4_eta_m05")
    R.head("第 21.10 节：random4 上的 η 扫描（预测是跑之前写的）")
    if not E:
        R.note("还没有结果。")
        return
    ref = {job_key(r): r for tag in ("s1_main_m05", "s3_keep_m05") for r in load(tag)}
    n = bad = 0
    for r in E:
        o = ref.get(job_key(r))
        if o is not None:
            n += 1
            bad += any(json.dumps(r.get(k), sort_keys=True) != json.dumps(o.get(k), sort_keys=True)
                       for k in (set(r) | set(o)) - TIME_KEYS)
    R.row("1. 核对：重跑的已有配置", "50 次评估和 `s1_main_m05`、`s3_keep_m05` 逐项相同（耗时除外，逐回合结果也比）",
          f"{n} 次评估，{bad} 次不同", n == 50 and bad == 0)
    R.L.append("")
    R.table = False

    def S(o, key="success", scale=100.0):
        return scale * mean(by_seed(E, key, method=o[0], scene="random4", guide=o[1], eta=o[2]))

    # 成功率总表（不是预测）
    for guide, etas, ms in (("interleave", ETA_I, VAR_I), ("post", ETA_P, NAME)):
        R.L += ["", f"成功率（%），random4，IR-SIM margin 0.25 m，{guide}（种子 0–4 的均值；粗体是这一行最好的，"
                    "最后一栏的括号里是它 5 个种子的范围）：", "",
                "| 方式 | " + " | ".join(f"η {e:g}" for e in etas) + " | 最好 |", "|---" * (len(etas) + 2) + "|"]
        for m, lab in ms.items():
            o, d = pick(E, eta_opts([m], guide))
            cells = []
            for e in etas:
                v = S((m, guide, e))
                cells.append("–" if not np.isfinite(v) else (f"**{v:.1f}**" if o and abs(e - o[2]) < 1e-9 else f"{v:.1f}"))
            best = (f"η {o[2]:g}：{100 * mean(d):.1f}（{100 * min(d.values()):.1f}–{100 * max(d.values()):.1f}）"
                    if o else "–")
            R.L.append(f"| {lab} | " + " | ".join(cells) + f" | {best} |")
    R.L.append("")
    if len(E) < N_ETA:
        R.note(f"还没跑完：{len(E)}/{N_ETA} 次评估。")
        return
    # 预测 2–5：各方法自己的 η 曲线
    o, d = pick(E, FAM["NCA interleave"])
    v = S(("nca_warm", "interleave", 0.05))
    R.row("2. NCA，interleave：η 0.05", "低于 70%（推不开）", f"{v:.1f}%", v < 70)
    R.row("2. NCA，interleave：最好的 η", "0.3、0.5 或 1，成功率 79–86%", f"η {o[2]:g}，{100 * mean(d):.1f}%",
          o[2] in (0.3, 0.5, 1.0) and 79 <= 100 * mean(d) <= 86)
    o, d = pick(E, eta_opts(["dp_warm10_keep"], "interleave"))
    vb = 100 * mean(d)
    R.row("3. DP 10 步保留 ε：最好的 η", "0.3 或 0.5，成功率 68–78%", f"η {o[2]:g}，{vb:.1f}%",
          o[2] in (0.3, 0.5) and 68 <= vb <= 78)
    v1 = S(("dp_warm10_keep", "interleave", 1.0))
    R.row("3. DP 10 步保留 ε：η 1", "比最好的 η 低", f"{v1:.1f}%（最好的 {vb:.1f}%）", v1 < vb)
    o, d = pick(E, eta_opts(["dp_warm_keep"], "interleave"))
    vb = 100 * mean(d)
    R.row("4. DP 3 步保留 ε：最好的 η", "0.1、0.15 或 0.2，成功率 68–74%", f"η {o[2]:g}，{vb:.1f}%",
          o[2] in (0.1, 0.15, 0.2) and 68 <= vb <= 74)
    res, ok = [], True
    for m in ("dp_warm", "dp_warm10"):
        (oa, da), (ob, db) = pick(E, eta_opts([m], "interleave")), pick(E, eta_opts([m + "_keep"], "interleave"))
        res.append(f"{VAR_I[m]} {100 * mean(da):.1f}（η {oa[2]:g}）对保留 ε {100 * mean(db):.1f}（η {ob[2]:g}）")
        ok &= mean(da) <= mean(db)
    R.row("5. 原来的实现最好的成功率", "两种步数都不高于同步数、保留 ε 的最好成功率（约 70%）", "；".join(res), ok)
    # 预测 6–8：NCA 对 DP
    C = {k: compare(E, f"NCA {k}", f"DP {k}") for k in ("interleave", "post", "两种放法")}

    def res_txt(c):
        return (f"NCA {100 * mean(c['da']):.1f}（{olab(c['oa'])}）对 {100 * mean(c['db']):.1f}（{olab(c['ob'])}）："
                f"{c['g']:+.1f} 个点，{c['w']}/{c['n']} 个种子")

    c = C["interleave"]
    R.row("6. interleave：NCA 最好的对 DP 最好的（两种步数、两种实现、7 个 η）", "NCA 高 ≥ 3 个点、≥ 4/5 个种子（约 55%）",
          res_txt(c), c["g"] >= 3 and c["w"] >= 4)
    R.row("6. 同上：高出的点数", "预计 3–10 个点", f"{c['g']:+.1f}", 3 <= c["g"] <= 10)
    bests = {m: pick(E, eta_opts([m], "post"))[0][2] for m in NAME}
    R.row("7. post：每种方法最好的 η", "0.1 或 0.2", "，".join(f"{NAME[m]} η {e:g}" for m, e in bests.items()),
          all(e in (0.1, 0.2) for e in bests.values()))
    c = C["post"]
    R.row("7. post：NCA 最好的对 DP 两种步数里最好的", "NCA 高 ≥ 3 个点、≥ 4/5 个种子（约 60%）", res_txt(c),
          c["g"] >= 3 and c["w"] >= 4)
    c = C["两种放法"]
    R.row("8. 每种方法最好的放法（interleave、post 和所有 η 里挑）", "NCA 高 ≥ 3 个点、≥ 4/5 个种子（约 55%）", res_txt(c),
          c["g"] >= 3 and c["w"] >= 4)
    # 预测 9：交叉验证
    drops = []
    for m, g in [(m, "interleave") for m in VAR_I] + [(m, "post") for m in NAME]:
        opts = eta_opts([m], g)
        _, d = pick(E, opts)
        cvd, _ = cv_pick(E, opts)
        v = 100 * (mean(d) - mean(cvd))
        drops.append((0.0 if abs(v) < 0.05 else v, VAR_I[m] if g == "interleave" else f"{NAME[m]} post"))
    mx = max(drops)
    R.row("9. 交叉验证：每种方法（5 种 interleave、3 种 post）比在全部回合上挑 η 低", "不到 2 个点",
          f"最多低 {mx[0]:.1f} 个点（{mx[1]}）；其余 " + "，".join(f"{lab} {v:.1f}" for v, lab in drops if lab != mx[1]),
          mx[0] < 2)
    same = [(k, rule(C[k]["g"], C[k]["w"]), rule(C[k]["gc"], C[k]["wc"])) for k in ("interleave", "两种放法")]
    R.row("9. 交叉验证下 6、8 两条的判定", "不变",
          "；".join(f"{'6' if k == 'interleave' else '8'}：全部回合上挑 {a}（{C[k]['g']:+.1f}，{C[k]['w']}/5），"
                   f"交叉验证 {b}（{C[k]['gc']:+.1f}，{C[k]['wc']}/5）" for k, a, b in same),
          all(a == b for _, a, b in same))
    # 预测 10：一致性
    pf_n = [(S(o, "pass_flips", 1.0), o[2]) for o in FAM["NCA interleave"]]
    pf_d = [(S(o, "pass_flips", 1.0), olab(o)) for o in FAM["DP interleave"]]
    a, b = max(pf_n), min(pf_d)
    R.row("10. 一致性（interleave）：绕行侧改变", "NCA 每个 η 都不到任何一种 DP 任何 η 的 1/5（约 70%）",
          f"NCA 最多 {a[0]:.3f}（η {a[1]:g}），DP 最少 {b[0]:.3f}（{b[1]}）", a[0] < 0.2 * b[0])
    # 预测 11：对 η 的敏感度
    rng = {}
    for m in ("nca_warm", "dp_warm10_keep"):
        v = [S((m, "interleave", e)) for e in ETA_I if e >= 0.15]
        rng[m] = (max(v) - min(v), min(v), max(v))
    R.row("11. interleave，η 0.15–1 之间成功率的最高减最低", "NCA ≤ 10 个点，保留 ε 的 DP 10 步 ≥ 15 个点（约 55%）",
          "，".join(f"{VAR_I[m]} {r[0]:.1f}（{r[1]:.1f}–{r[2]:.1f}）" for m, r in rng.items()),
          rng["nca_warm"][0] <= 10 and rng["dp_warm10_keep"][0] >= 15)
    # 决定规则
    text = {"interleave": {"强": "论文保留“四个随机圆上，推动用同样的方式带进下一步时，NCA 更能接住边生成边加的修正”，"
                                 "主表里每种方法用自己最好的 η，扫描放附录",
                           "弱": "方向成立但弱，照实写数字",
                           "不成立": "不写 interleave 的说法，random4 上只剩每种方法最好的放法和一致性"},
            "两种放法": {"强": "论文可以写“每种方法都调好 η、用自己最好的放法时，NCA 在四个随机圆上仍更高”",
                     "弱": "方向成立但弱，照实写数字", "不成立": "不能写“用自己最好的放法时 NCA 仍更高”"}}
    for k, lab in (("interleave", "预测 6 的比较（interleave）"), ("两种放法", "预测 8 的比较（每种方法最好的放法）")):
        c = C[k]
        a, b = rule(c["g"], c["w"]), rule(c["gc"], c["wc"])
        final = min((a, b), key=lambda x: RULE_ORDER[x])
        R.note(f"决定规则（跑之前定的），{lab}：全部回合上挑，NCA {c['g']:+.1f} 个点、{c['w']}/5 个种子 → {a}；"
               f"交叉验证 {c['gc']:+.1f} 个点、{c['wc']}/5 → {b}。按弱的那个：{final} → {text[k][final]}。")
    R.table = False
    # 最好的 η 上的其他指标（不是预测）
    R.L += ["", "每种方式在自己最好的 η 上（random4、margin 0.25 m；种子均值；拐折、跟踪只在成功回合上算；不是预测）：", "",
            "| 方式 | 最好的 η | 成功率 | 碰撞 | 超时 | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | 绕行侧改变 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m, g in [(m, "interleave") for m in VAR_I] + [(m, "post") for m in NAME]:
        o, _ = pick(E, eta_opts([m], g))
        R.L.append(f"| {olab(o).split('，')[0]}，{g} | {o[2]:g} | {S(o):.1f}% | {S(o, 'collision'):.1f}% | "
                   f"{S(o, 'timeout'):.1f}% | {S(o, 'cmd_kink_x100', 1.0):.1f} | {S(o, 'exec_kink_x100', 1.0):.1f} | "
                   f"{S(o, 'track_max'):.1f} | {S(o, 'pass_flips', 1.0):.3f} |")
    to = [(S(o, "timeout"), olab(o)) for o in FAM["NCA 两种放法"] + FAM["DP 两种放法"]]
    to = sorted([t for t in to if t[0] > 1], reverse=True)
    R.L += ["", "超时 > 1% 的配置：" + ("，".join(f"{lab} {v:.1f}%" for v, lab in to) if to else "没有") + "。", ""]
    # 交叉验证的细节、逐回合配对（不是预测）
    R.L += ["NCA 对 DP 最好的配置（全部回合上挑 / 交叉验证；交叉验证两次挑中的配置写在后面；逐回合配对把种子混在一起，只作参考）：", "",
            "| 比较 | NCA − DP（全部回合上挑） | 种子 | 交叉验证 | 种子 | 交叉验证挑中的：NCA / DP | NCA 成功、DP 失败 / 反过来 | p |",
            "|---|---|---|---|---|---|---|---|"]
    def picks_txt(ps):
        labs = [olab(o) for o in ps]
        return f"两次都是 {labs[0]}" if labs[0] == labs[1] else "、".join(labs)

    for k, c in C.items():
        ab, ba, p = paired_rows(sel(E, method=c["oa"][0], scene="random4", guide=c["oa"][1], eta=c["oa"][2]),
                                sel(E, method=c["ob"][0], scene="random4", guide=c["ob"][1], eta=c["ob"][2]))
        R.L.append(f"| {k} | {c['g']:+.1f} | {c['w']}/5 | {c['gc']:+.1f} | {c['wc']}/5 | "
                   f"{picks_txt(c['pa'])} / {picks_txt(c['pb'])} | {ab} / {ba} | {p:.2g} |")
    R.L.append("")
    # 同一个 η 上，NCA 对这个 η 上最好的 DP（不是预测）
    R.L += ["同一个 η 上，NCA 对这个 η 上平均成功率最高的 DP（成功率 %，种子均值；不是预测）：", "",
            "| 放法 | η | NCA 再生 | DP（这个 η 上最好的） | NCA − DP | NCA 更高的种子 |", "|---|---|---|---|---|---|"]
    for guide, etas, ms in (("interleave", ETA_I, [m for m in VAR_I if m != "nca_warm"]),
                            ("post", ETA_P, [m for m in NAME if m != "nca_warm"])):
        for e in etas:
            dn = opt_success(E, ("nca_warm", guide, e))
            bm = max(ms, key=lambda m: round(mean(opt_success(E, (m, guide, e))), 9))
            dd = opt_success(E, (bm, guide, e))
            g, w, n = seed_gap(dn, dd)
            R.L.append(f"| {guide} | {e:g} | {100 * mean(dn):.1f} | {100 * mean(dd):.1f}（{olab((bm, guide, e)).split('，')[0]}） | "
                       f"{g:+.1f} | {w}/{n} |")
    o, db = pick(E, FAM["DP interleave"])
    res = []
    for e in ETA_I:
        g, w, n = seed_gap(opt_success(E, ("nca_warm", "interleave", e)), db)
        res.append(f"η {e:g} {g:+.1f}（{w}/{n}）")
    R.L += ["", f"NCA 再生 interleave 每个 η 对 DP 所有 interleave 配置里最好的那个（{olab(o)}，{100 * mean(db):.1f}%）：" +
            "，".join(res) + "。", ""]
    # 最好的配置之间，路径和一致性的逐种子比较（不是预测）
    R.L += ["NCA 最好的配置对 DP 最好的配置，路径和一致性（种子均值，NCA / DP；括号里是 NCA 更低的种子数；"
            "拐折、跟踪只在成功回合上算，绕行侧改变是所有回合的均值；不是预测）：", "",
            "| 比较 | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | RMS 加加速度 | 绕行侧改变 |", "|---|---|---|---|---|---|"]
    for k in ("interleave", "post"):
        c, cells = C[k], []
        for key, sc, f in (("cmd_kink_x100", 1.0, ".1f"), ("exec_kink_x100", 1.0, ".1f"), ("track_max", 100.0, ".1f"),
                           ("rms_jerk", 1.0, ".1f"), ("pass_flips", 1.0, ".3f")):
            da = by_seed(E, key, method=c["oa"][0], scene="random4", guide=c["oa"][1], eta=c["oa"][2])
            db = by_seed(E, key, method=c["ob"][0], scene="random4", guide=c["ob"][1], eta=c["ob"][2])
            w = sum(da[s] < db[s] for s in da if s in db)
            cells.append(f"{sc * mean(da):{f}} / {sc * mean(db):{f}}（{w}/5）")
        R.L.append(f"| {k}：{olab(c['oa'])} 对 {olab(c['ob'])} | " + " | ".join(cells) + " |")
    R.L.append("")
    # 绕行侧改变随 η 的变化（预测 10 的细节，不是预测）
    for guide, etas, ms in (("interleave", ETA_I, VAR_I), ("post", ETA_P, NAME)):
        R.L += [f"绕行侧改变（每回合次数，所有回合的均值），{guide}（预测 10 的细节；η 小时 DP 很早就撞，回合短，次数会偏少）：", "",
                "| 方式 | " + " | ".join(f"η {e:g}" for e in etas) + " |", "|---" * (len(etas) + 1) + "|"]
        for m, lab in ms.items():
            R.L.append(f"| {lab} | " + " | ".join(f"{S((m, guide, e), 'pass_flips', 1.0):.3f}" for e in etas) + " |")
        R.L.append("")
    # 按缝宽分组（不是预测）
    gmin = random4_gaps()
    if gmin is not None:
        R.L += ["按圆和矩形之间最窄的缝分组的成功率（最好的配置；不是预测）：", "",
                "| 配置 | " + " | ".join(f"缝 {b[0]}" for b in GAP_BINS) + " |", "|---|---|---|---|"]
        seen = []
        for c in C.values():
            for o in (c["oa"], c["ob"]):
                if o in seen:
                    continue
                seen.append(o)
                hit = by_gap(sel(E, method=o[0], scene="random4", guide=o[1], eta=o[2]), gmin)
                R.L.append(f"| {olab(o)} | " + " | ".join(f"{100 * a / k:.1f}%" if k else "–" for a, k in hit) + " |")
        R.L.append("")
    R.table = False


# ----------------------------------------------------------------------------- 第 21.11 节：其余场景的 η 扫描

OTHER = ("random2", "left", "big")
ETA_SCENES = ("left", "big", "random2", "random4")     # 汇总表和图里的顺序：一个圆的在前
N_CIRC = {"left": 1, "big": 1, "random2": 2, "random4": 4}
KIND = {"interleave": "interleave", "post": "post", "两种放法": "最好的放法"}


def load_eta(scene):
    """η 扫描的结果：random4 在 s4_eta_m05（第 21.10 节），其余场景各一个 tag s5_eta_m05_<场景>（第 21.11 节）。"""
    return load("s4_eta_m05" if scene == "random4" else f"s5_eta_m05_{scene}")


def rule1(da, db):
    """第 21.11 节 left、big 的决定规则：一方高 ≥ 1 个点、≥ 4/5 个种子 → 这一方略好；否则持平。da = NCA，db = DP。"""
    g, w, _ = seed_gap(da, db)
    g2, w2, _ = seed_gap(db, da)
    return "NCA 略好" if g >= 1 and w >= 4 else ("DP 略好" if g2 >= 1 and w2 >= 4 else "持平")


def seeds_txt(da, db):
    """NCA 更高 / DP 更高的种子数（一样高的不算）。"""
    return f"{seed_gap(da, db)[1]} / {seed_gap(db, da)[1]}"


def eta_table(R, E, sc):
    """一个场景的成功率总表（interleave 7 个 η、post 5 个 η）。"""
    for guide, etas, ms in (("interleave", ETA_I, VAR_I), ("post", ETA_P, NAME)):
        R.L += ["", f"成功率（%），{sc}，IR-SIM margin 0.25 m，{guide}（种子 0–4 的均值；粗体是这一行最好的，"
                    "最后一栏的括号里是它 5 个种子的范围）：", "",
                "| 方式 | " + " | ".join(f"η {e:g}" for e in etas) + " | 最好 |", "|---" * (len(etas) + 2) + "|"]
        for m, lab in ms.items():
            o, d = pick(E, eta_opts([m], guide), scene=sc)
            cells = []
            for e in etas:
                v = 100 * mean(opt_success(E, (m, guide, e), scene=sc))
                cells.append("–" if not np.isfinite(v) else (f"**{v:.1f}**" if o and abs(e - o[2]) < 1e-9 else f"{v:.1f}"))
            best = (f"η {o[2]:g}：{100 * mean(d):.1f}（{100 * min(d.values()):.1f}–{100 * max(d.values()):.1f}）"
                    if o else "–")
            R.L.append(f"| {lab} | " + " | ".join(cells) + f" | {best} |")
    R.L.append("")


def eta_ties(E, o, scene):
    """和选中的 o（同一种方式）平均成功率一样高的其他 η；pick 在打平时取排在前面的（小的 η）。"""
    best = round(mean(opt_success(E, o, scene=scene)), 9)
    return [e for e in (ETA_I if o[1] == "interleave" else ETA_P)
            if e != o[2] and round(mean(opt_success(E, (o[0], o[1], e), scene=scene)), 9) == best]


def tie_txt(E, o, scene):
    t = eta_ties(E, o, scene)
    return f"（和 η {'、'.join(f'{e:g}' for e in t)} 一样高，取小的）" if t else ""


def check_eta_other(R):
    """第 21.11 节：random2、left、big 上的 η 扫描（tag s5_eta_m05_<场景>），设置同第 21.10 节。预测是跑之前写的。"""
    R.head("第 21.11 节：random2、left、big 上的 η 扫描（预测是跑之前写的）")
    D = {sc: load_eta(sc) for sc in OTHER}
    if not any(D.values()):
        R.note("还没有结果。")
        return
    done = all(len(D[sc]) >= N_ETA for sc in OTHER)
    ref = {job_key(r): r for tag in ("s1_main_m05", "s3_keep_m05") for r in load(tag)}
    n = n_ep = bad = 0
    for sc in OTHER:
        for r in D[sc]:
            o = ref.get(job_key(r))
            if o is None:
                continue
            n += 1
            skip = TIME_KEYS if "episodes" in o else TIME_KEYS | {"episodes"}     # s1_main_m05 在这三个场景没存逐回合结果
            n_ep += "episodes" in o and "episodes" in r
            bad += any(json.dumps(r.get(k), sort_keys=True) != json.dumps(o.get(k), sort_keys=True)
                       for k in (set(r) | set(o)) - skip)
    R.row("1. 核对：重跑的已有配置", "150 次评估全部逐项相同（耗时除外；和 `s3_keep_m05` 的 60 次连逐回合结果也比）",
          f"{n} 次评估（{n_ep} 次比了逐回合结果），{bad} 次不同",
          (n == 150 and n_ep == 60 and bad == 0) if done else ("未完" if bad == 0 else "错"))
    R.L.append("")
    R.table = False
    for sc in OTHER:
        if D[sc]:
            eta_table(R, D[sc], sc)
    if not done:
        R.note("还没跑完：" + "，".join(f"{sc} {len(D[sc])}/{N_ETA}" for sc in OTHER) + " 次评估。")
        return

    def S(sc, o, key="success", scale=100.0):
        return scale * mean(by_seed(D[sc], key, method=o[0], scene=sc, guide=o[1], eta=o[2]))

    def best(sc, m, guide):
        o, d = pick(D[sc], eta_opts([m], guide), scene=sc)
        return o, 100 * mean(d)

    def lab(m, g):
        return VAR_I[m] if g == "interleave" else f"{NAME[m]} post"

    ALL = [(m, "interleave") for m in VAR_I] + [(m, "post") for m in NAME]
    # 预测 2：难度
    lows = [(best(sc, m, g)[1], f"{sc} {lab(m, g)}") for sc in ("left", "big") for m, g in ALL]
    lo = min(lows)
    R.row("2. left、big：每种方法 interleave、post 各自最好的成功率", "都 ≥ 98%",
          f"最低 {lo[0]:.1f}%（{lo[1]}）；其余都 ≥ {sorted(lows)[1][0]:.1f}%", lo[0] >= 98)
    on, vn = best("random2", "nca_warm", "interleave")
    od, dd = pick(D["random2"], FAM["DP interleave"], scene="random2")
    vd = 100 * mean(dd)
    R.row("2. random2，interleave：NCA 最好的；DP 所有配置里最好的", "97–99%；95.5–98%",
          f"{vn:.1f}%（η {on[2]:g}）；{vd:.1f}%（{olab(od)}）", 97 <= vn <= 99 and 95.5 <= vd <= 98)
    # 预测 3：η 的规律
    v05 = [(S(sc, (m, "interleave", 0.05)), f"{sc} {VAR_I[m]}") for sc in OTHER for m in VAR_I]
    hi = max(v05)
    R.row("3. interleave η 0.05", "三个场景、每种方法都低于 90%", f"最高 {hi[0]:.1f}%（{hi[1]}）", hi[0] < 90)
    o1, _ = best("random2", "nca_warm", "interleave")
    o2, v2 = best("random2", "dp_warm10_keep", "interleave")
    ok = [o1[2] in (0.15, 0.2), o2[2] in (0.15, 0.2)]
    alt = [all(e in (0.15, 0.2) for e in eta_ties(D["random2"], o, "random2")) for o in (o1, o2)]
    R.row("3. random2：NCA、DP 10 步保留 ε 最好的 interleave η", "都是 0.15 或 0.2",
          f"NCA η {o1[2]:g}{tie_txt(D['random2'], o1, 'random2')}，"
          f"DP 10 步保留 ε η {o2[2]:g}{tie_txt(D['random2'], o2, 'random2')}",
          (True if all(alt) else "对，但打平的 η 不在 0.15、0.2 里，取它就错") if all(ok) else False)
    v01 = S("random2", ("dp_warm10_keep", "interleave", 0.1))
    R.row("3. random2：DP 10 步保留 ε 的 η 0.1 比它最好的 η", "低 ≥ 8 个点",
          f"{v01:.1f}% 对 {v2:.1f}%（低 {v2 - v01:.1f}）", v2 - v01 >= 8)
    pb = [(sc, m, best(sc, m, "post")[0]) for sc in OTHER for m in NAME]
    okp = all(o[2] in (0.05, 0.1) for _, _, o in pb)
    altp = all(e in (0.05, 0.1) for sc, _, o in pb for e in eta_ties(D[sc], o, sc))
    R.row("3. post：每种方法最好的 η", "0.05 或 0.1，三个场景都是",
          "；".join(f"{sc} " + "，".join(f"{NAME[m]} {o[2]:g}{tie_txt(D[sc], o, sc)}" for s2, m, o in pb if s2 == sc)
                   for sc in OTHER),
          (True if altp else "对，但打平的 η 不在 0.05、0.1 里，取它就错") if okp else False)
    # 预测 4–7：NCA 对 DP
    C = {sc: {k: compare(D[sc], f"NCA {k}", f"DP {k}", sc) for k in KIND} for sc in OTHER}

    def res_txt(c):
        return (f"{100 * mean(c['da']):.1f}（{olab(c['oa'])}）对 {100 * mean(c['db']):.1f}（{olab(c['ob'])}），"
                f"NCA 高 {c['g']:+.1f} 个点，NCA 更高 / DP 更高的种子 {seeds_txt(c['da'], c['db'])}")

    c = C["random2"]["interleave"]
    R.row("4. random2，interleave：NCA 最好的对 DP 最好的", "NCA 高 −1 到 +3 个点（判定：强约 15%，弱约 45%，不成立约 40%）",
          res_txt(c) + f" → {rule(c['g'], c['w'])}", -1 <= c["g"] <= 3)
    c = C["random2"]["post"]
    R.row("5. random2，post", "NCA 高 −1 到 +2 个点（不成立约 55%）", res_txt(c) + f" → {rule(c['g'], c['w'])}",
          -1 <= c["g"] <= 2)
    c, ci = C["random2"]["两种放法"], C["random2"]["interleave"]
    R.row("6. random2，每种方法最好的放法", "NCA 高 0 到 +3 个点，判定和第 4 条一样",
          res_txt(c) + f" → {rule(c['g'], c['w'])}（第 4 条 {rule(ci['g'], ci['w'])}）",
          0 <= c["g"] <= 3 and rule(c["g"], c["w"]) == rule(ci["g"], ci["w"]))
    R.row("7. left、big，interleave：DP 最好的比 NCA 最好的高", "0 到 2 个点，两个场景都是",
          "；".join(f"{sc}：DP 高 {-C[sc]['interleave']['g']:+.1f} 个点（{res_txt(C[sc]['interleave'])}）"
                   for sc in ("left", "big")),
          all(0 <= -C[sc]["interleave"]["g"] <= 2 for sc in ("left", "big")))
    sp = {sc: [best(sc, m, "post")[1] for m in NAME] for sc in ("left", "big")}
    R.row("7. left、big，post：三种方法最好的成功率相差", "≤ 1 个点",
          "；".join(f"{sc} {max(v) - min(v):.1f}（" + "，".join(f"{NAME[m]} {x:.1f}" for m, x in zip(NAME, v)) + "）"
                   for sc, v in sp.items()), all(max(v) - min(v) <= 1 for v in sp.values()))
    r1 = {sc: rule1(C[sc]["两种放法"]["da"], C[sc]["两种放法"]["db"]) for sc in ("left", "big")}
    R.row("7. left、big，每种方法最好的放法", "NCA 和 DP 相差 ≤ 1 个点，两个场景都判“持平”（约 60%）",
          "；".join(f"{sc} {res_txt(C[sc]['两种放法'])} → {r1[sc]}" for sc in r1),
          all(abs(C[sc]["两种放法"]["g"]) <= 1 and r1[sc] == "持平" for sc in r1))
    # 预测 8：交叉验证
    drops = []
    for sc in OTHER:
        for m, g in ALL:
            opts = eta_opts([m], g)
            _, d = pick(D[sc], opts, scene=sc)
            cvd, _ = cv_pick(D[sc], opts, sc)
            v = 100 * (mean(d) - mean(cvd))
            drops.append((0.0 if abs(v) < 0.05 else v, f"{sc} {lab(m, g)}"))
    mx = max(drops)
    R.row("8. 交叉验证：每种方法（3 个场景 × 8 种方式）比在全部回合上挑 η 低", "最多 1 个点（约 70%）",
          f"最多低 {mx[0]:.1f} 个点（{mx[1]}）；24 个里中位数 {np.median([v for v, _ in drops]):.1f}", mx[0] <= 1)
    same = [(f"random2 {KIND[k]}", rule(C["random2"][k]["g"], C["random2"][k]["w"]),
             rule(C["random2"][k]["gc"], C["random2"][k]["wc"])) for k in ("interleave", "两种放法")]
    same += [(f"{sc} 最好的放法", rule1(C[sc]["两种放法"]["da"], C[sc]["两种放法"]["db"]),
              rule1(C[sc]["两种放法"]["ca"], C[sc]["两种放法"]["cb"])) for sc in ("left", "big")]
    R.row("8. 交叉验证下第 4、6、7 条的判定", "不变",
          "；".join(f"{x}：全部回合上挑 {a}，交叉验证 {b}" for x, a, b in same), all(a == b for _, a, b in same))
    # 预测 9：一致性（各自最好的配置）
    fl = {(sc, k): (S(sc, C[sc][k]["oa"], "pass_flips", 1.0), S(sc, C[sc][k]["ob"], "pass_flips", 1.0))
          for sc in OTHER for k in ("interleave", "post")}

    def ftxt(keys):
        return "；".join(f"{sc} {k} NCA {fl[sc, k][0]:.3f} 对 DP {fl[sc, k][1]:.3f}" for sc, k in keys)

    ks = [("random2", "interleave"), ("random2", "post")]
    R.row("9. random2：interleave 和 post 下的绕行侧改变", "NCA 都不到 DP 的一半（约 70%）", ftxt(ks),
          all(fl[x][0] < 0.5 * fl[x][1] for x in ks))
    ks = [("left", "interleave"), ("big", "interleave")]
    R.row("9. left、big，interleave", "NCA 不少于 DP 的一半（约 65%）", ftxt(ks), all(fl[x][0] >= 0.5 * fl[x][1] for x in ks))
    ks = [("left", "post"), ("big", "post")]
    R.row("9. left、big，post", "NCA 不到 DP 的一半（约 65%）", ftxt(ks), all(fl[x][0] < 0.5 * fl[x][1] for x in ks))

    # 预测 10：路径（最好的 interleave 配置）
    def seedcmp(sc, c, key):
        da = by_seed(D[sc], key, method=c["oa"][0], scene=sc, guide=c["oa"][1], eta=c["oa"][2])
        db = by_seed(D[sc], key, method=c["ob"][0], scene=sc, guide=c["ob"][1], eta=c["ob"][2])
        return mean(da), mean(db), sum(db[s] < da[s] for s in da if s in db)          # 最后一个：DP 更低的种子数

    rj = {sc: seedcmp(sc, C[sc]["interleave"], "rms_jerk") for sc in OTHER}
    R.row("10. 最好的 interleave 配置：RMS 加加速度", "DP 更低，三个场景都 ≥ 4/5 个种子（约 75%）",
          "；".join(f"{sc} NCA {a:.1f} 对 DP {b:.1f}（DP 更低 {w}/5）" for sc, (a, b, w) in rj.items()),
          all(w >= 4 for _, _, w in rj.values()))
    ek = {sc: seedcmp(sc, C[sc]["interleave"], "exec_kink_x100") for sc in ("left", "big")}
    R.row("10. 同上：执行拐折，left、big", "DP 更低（约 60%）",
          "；".join(f"{sc} NCA {a:.2f} 对 DP {b:.2f}（DP 更低 {w}/5）" for sc, (a, b, w) in ek.items()),
          all(b < a for a, b, _ in ek.values()))
    # 决定规则
    text = {"强": "论文写回“两个及更多随机圆”（第 21.8 节的说法）",
            "弱": "random2 上写“NCA 略高”并给数字，主结论仍是“四个随机圆”", "不成立": "random2 上写“持平”"}
    for k in ("interleave", "两种放法"):
        c = C["random2"][k]
        a, b = rule(c["g"], c["w"]), rule(c["gc"], c["wc"])
        final = min((a, b), key=lambda x: RULE_ORDER[x])
        R.note(f"决定规则（跑之前定的），random2，{KIND[k]}：全部回合上挑，NCA {c['g']:+.1f} 个点、{c['w']}/5 个种子 → {a}；"
               f"交叉验证 {c['gc']:+.1f} 个点、{c['wc']}/5 → {b}。按弱的那个：{final} → {text[final]}。")
    for sc in ("left", "big"):
        for k in ("interleave", "两种放法"):
            c = C[sc][k]
            a, b = rule1(c["da"], c["db"]), rule1(c["ca"], c["cb"])
            final = a if a == b else "持平"
            R.note(f"决定规则（跑之前定的），{sc}，{KIND[k]}：全部回合上挑，NCA {c['g']:+.1f} 个点（NCA 更高 / DP 更高的种子 "
                   f"{seeds_txt(c['da'], c['db'])}）→ {a}；交叉验证 {c['gc']:+.1f} 个点（{seeds_txt(c['ca'], c['cb'])}）→ {b}。"
                   f"按弱的那个：{final}。")
    R.table = False
    # 四个场景汇总（不是预测）
    EE = dict(D, random4=load_eta("random4"))
    CC = dict(C)
    if len(EE["random4"]) >= N_ETA:
        CC["random4"] = {k: compare(EE["random4"], f"NCA {k}", f"DP {k}", "random4") for k in KIND}
    R.L += ["", "四个场景汇总：每种方法用自己最好的 η（margin 0.25 m、解析代价；NCA − DP 是种子均值之差；种子一栏是 NCA 更高 / "
                "DP 更高的种子数，一样高的不算；交叉验证同第 21.10 节；逐回合配对把种子混在一起，只作参考；不是预测）：", "",
            "| 场景 | 比较 | NCA 最好的 | DP 最好的 | NCA − DP | 种子 | 交叉验证 | 种子 | NCA 成功、DP 失败 / 反过来 |",
            "|---|---|---|---|---|---|---|---|---|"]
    for sc in ETA_SCENES:
        if sc not in CC:
            continue
        for k in KIND:
            c, E = CC[sc][k], EE[sc]
            ab, ba, _ = paired_rows(sel(E, method=c["oa"][0], scene=sc, guide=c["oa"][1], eta=c["oa"][2]),
                                    sel(E, method=c["ob"][0], scene=sc, guide=c["ob"][1], eta=c["ob"][2]))
            R.L.append(f"| {sc} | {KIND[k]} | {100 * mean(c['da']):.1f}（{olab(c['oa'])}） | "
                       f"{100 * mean(c['db']):.1f}（{olab(c['ob'])}） | {c['g']:+.1f} | {seeds_txt(c['da'], c['db'])} | "
                       f"{c['gc']:+.1f} | {seeds_txt(c['ca'], c['cb'])} | {ab} / {ba} |")
    R.L.append("")
    # 主表的建议：每种方法、每种放法在自己最好的 η 上（DP 的 interleave 在两种实现里挑）
    R.L += ["主表的建议（成功率 %，种子均值；括号里是 η，DP 的 interleave 另外写挑中的实现；不是预测）：", "",
            "| 场景 | NCA interleave | DP 3 步 interleave | DP 10 步 interleave | NCA post | DP 3 步 post | DP 10 步 post |",
            "|---|---|---|---|---|---|---|"]
    for sc in ETA_SCENES:
        E = EE[sc]
        if len(E) < N_ETA:
            continue
        cells = []
        for ms in (["nca_warm"], ["dp_warm", "dp_warm_keep"], ["dp_warm10", "dp_warm10_keep"]):
            o, d = pick(E, eta_opts(ms, "interleave"), scene=sc)
            impl = "" if o[0] == "nca_warm" else ("，保留 ε" if o[0].endswith("_keep") else "，原来")
            cells.append(f"{100 * mean(d):.1f}（{o[2]:g}{impl}）")
        for m in NAME:
            o, d = pick(E, eta_opts([m], "post"), scene=sc)
            cells.append(f"{100 * mean(d):.1f}（{o[2]:g}）")
        R.L.append(f"| {sc} | " + " | ".join(cells) + " |")
    R.L.append("")
    # 每个场景：每种方式在自己最好的 η 上的其他指标（不是预测）
    R.L += ["每种方式在自己最好的 η 上（margin 0.25 m；种子均值；拐折、跟踪只在成功回合上算；不是预测）：", "",
            "| 场景 | 方式 | 最好的 η | 成功率 | 碰撞 | 超时 | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | RMS 加加速度 | 绕行侧改变 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for sc in OTHER:
        for m, g in ALL:
            o, _ = best(sc, m, g)
            R.L.append(f"| {sc} | {lab(m, g)} | {o[2]:g} | {S(sc, o):.1f}% | {S(sc, o, 'collision'):.1f}% | "
                       f"{S(sc, o, 'timeout'):.1f}% | {S(sc, o, 'cmd_kink_x100', 1.0):.1f} | "
                       f"{S(sc, o, 'exec_kink_x100', 1.0):.1f} | {S(sc, o, 'track_max'):.1f} | "
                       f"{S(sc, o, 'rms_jerk', 1.0):.1f} | {S(sc, o, 'pass_flips', 1.0):.3f} |")
    to = [(S(sc, o, "timeout"), f"{sc} {olab(o)}") for sc in OTHER for o in FAM["NCA 两种放法"] + FAM["DP 两种放法"]]
    to = sorted([t for t in to if t[0] > 1], reverse=True)
    R.L += ["", "超时 > 1% 的配置：" + ("，".join(f"{x} {v:.1f}%" for v, x in to) if to else "没有") + "。", ""]
    # 最好的配置之间，路径和一致性（不是预测）
    R.L += ["NCA 最好的配置对 DP 最好的配置，路径和一致性（种子均值，NCA / DP；括号里是 NCA 更低的种子数；"
            "拐折、跟踪只在成功回合上算；不是预测）：", "",
            "| 场景 | 比较 | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | RMS 加加速度 | 绕行侧改变 |", "|---|---|---|---|---|---|---|"]
    for sc in OTHER:
        for k in ("interleave", "post"):
            c, cells = C[sc][k], []
            for key, scl, f in (("cmd_kink_x100", 1.0, ".1f"), ("exec_kink_x100", 1.0, ".1f"), ("track_max", 100.0, ".1f"),
                                ("rms_jerk", 1.0, ".1f"), ("pass_flips", 1.0, ".3f")):
                da = by_seed(D[sc], key, method=c["oa"][0], scene=sc, guide=c["oa"][1], eta=c["oa"][2])
                db = by_seed(D[sc], key, method=c["ob"][0], scene=sc, guide=c["ob"][1], eta=c["ob"][2])
                cells.append(f"{scl * mean(da):{f}} / {scl * mean(db):{f}}（{sum(da[s] < db[s] for s in da if s in db)}/5）")
            R.L.append(f"| {sc} | {k}：{olab(c['oa'])} 对 {olab(c['ob'])} | " + " | ".join(cells) + " |")
    R.L.append("")
    # 同一个 η 上，NCA 对这个 η 上最好的 DP（不是预测）
    cols = sorted(set(ETA_I) | set(ETA_P))
    R.L += ["同一个 η 上，NCA 减这个 η 上平均成功率最高的 DP（个点，种子均值；括号里是 NCA 更高 / DP 更高的种子数；不是预测）：", "",
            "| 场景 | 放法 | " + " | ".join(f"η {e:g}" for e in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for sc in OTHER:
        for guide, etas, ms in (("interleave", ETA_I, [m for m in VAR_I if m != "nca_warm"]),
                                ("post", ETA_P, [m for m in NAME if m != "nca_warm"])):
            cells = []
            for e in cols:
                if e not in etas:
                    cells.append("")
                    continue
                dn = opt_success(D[sc], ("nca_warm", guide, e), scene=sc)
                bm = max(ms, key=lambda m: round(mean(opt_success(D[sc], (m, guide, e), scene=sc)), 9))
                dd = opt_success(D[sc], (bm, guide, e), scene=sc)
                cells.append(f"{100 * (mean(dn) - mean(dd)):+.1f}（{seeds_txt(dn, dd)}）")
            R.L.append(f"| {sc} | {guide} | " + " | ".join(cells) + " |")
    R.L.append("")
    # 按缝宽分组（random2；不是预测）
    gmin = scene_gaps("random2")
    if gmin is not None:
        # random2 生成时不限制圆离矩形多远，有的圆压在矩形上（缝 < 0），这些回合不在三组里
        nneg = int(sum((np.asarray(g) < 0).sum() for g in gmin.values()))
        ntot = int(sum(len(g) for g in gmin.values()))
        R.L += [f"random2 按圆和矩形之间最窄的缝分组的成功率（最好的配置；圆压在矩形上（缝 < 0）的 {nneg} 个回合"
                f"（{100 * nneg / ntot:.1f}%）不在三组里；不是预测）：", "",
                "| 配置 | " + " | ".join(f"缝 {b[0]}（回合数）" for b in GAP_BINS) + " |", "|---|---|---|---|"]
        seen = []
        for c in C["random2"].values():
            for o in (c["oa"], c["ob"]):
                if o in seen:
                    continue
                seen.append(o)
                hit = by_gap(sel(D["random2"], method=o[0], scene="random2", guide=o[1], eta=o[2]), gmin)
                R.L.append(f"| {olab(o)} | " + " | ".join(f"{100 * a / k:.1f}%（{int(k)}）" if k else "–" for a, k in hit) + " |")
        R.L.append("")
    R.table = False


def load_circles(scene):
    """irsim_nav.py --stage scenes 存的各个种子的圆（策略坐标），先找 runs/ 再找 results/。"""
    for d in ("runs", "results"):
        p = os.path.join(HERE, d, "irsim", f"{scene}_circles.npz")
        if os.path.exists(p):
            return np.load(p)
    return None


def box_gaps(c):
    """圆边到中央矩形的距离（m）。c：策略坐标 (..., K, 3)。"""
    q = np.abs(c[..., :2] * 5) - np.array([1.1, 0.75])
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0) - c[..., 2] * 5


# ----------------------------------------------------------------------------- 第 21.12 节：修正能留多久，DP 热启动少加噪

SCALE = 5.0                                    # 策略坐标 → 米（同 irsim_nav.py）
N_ALIGN = 12                                   # 探针比较的对齐航点数（T_P − T_A）
CFG50 = [("nca_warm", "interleave", 0.15), ("dp_warm_keep", "interleave", 0.15), ("dp_warm10_keep", "interleave", 0.15),
         ("nca_warm", "post", 0.05), ("dp_warm", "post", 0.05), ("dp_warm10", "post", 0.05)]   # ① 的六种配置
DP4 = [o for o in CFG50 if o[0] != "nca_warm"]                                                  # 预测 2、3、5 的四种
WTS = (50, 35, 20)
WT_I, WT_P = (0.05, 0.1, 0.15, 0.2, 0.3), (0.03, 0.05, 0.1)
N_WT = (2 * len(WT_I) + 2 * len(WT_P)) * 5     # 每个 t 的 IR-SIM 评估：80 次
TELE = [("none", 0.0), ("interleave", 0.3), ("post", 0.1)]
SC4 = ("left", "random2", "big", "random4")
PROBE_KEYS = {"probe", "probe_pairs", "probe_sel", "probe_r1", "probe_ratio_med", "probe_cos_med", "probe_d0_cm"}
D0_BINS = [("1–5 cm", 1.0, 5.0), ("5–15 cm", 5.0, 15.0), ("15–30 cm", 15.0, 30.0), ("≥ 30 cm", 30.0, 1e9)]
WT_CONF = ([(m, "interleave", e) for m in ("dp_warm_keep", "dp_warm10_keep") for e in WT_I] +
           [(m, "post", e) for m in ("dp_warm", "dp_warm10") for e in WT_P])        # t = 20、35 跑过的 DP 配置


def wt_opts(t):
    """t = 20、35 时 DP 的配置，方法名后面带 @t（见 wt_rows）。"""
    return [(f"{m}@t{t}", g, e) for m, g, e in WT_CONF]


def wt_rows():
    """t = 20、35 的 IR-SIM 结果（s6_wt20_m05、s6_wt35_m05），方法名加上 @t20、@t35，好和 t = 50 的 η 扫描放在一起挑。"""
    return [dict(r, method=f"{r['method']}@t{t}") for t in (20, 35) for r in load(f"s6_wt{t}_m05")]


def t_of(o):
    """选项的 t：方法名不带 @t 的是 t = 50（第 21.10 节的 η 扫描）。"""
    return int(o[0].partition("@t")[2] or 50)


def tlab(o):
    return olab((o[0].partition("@t")[0], o[1], o[2])) + f"，t = {t_of(o)}"


def flips(rows, m, scenes=SC4):
    """瞬移的计划翻转：scenes × 3 种引导（不引导、interleave 0.3、post 0.1）平均。返回 {种子: 次数 / 回合}。"""
    d = {}
    for sc in scenes:
        for g, e in TELE:
            for s, v in by_seed(rows, "plan_flips", method=m, scene=sc, guide=g, eta=e).items():
                d.setdefault(s, []).append(v)
    n = len(scenes) * len(TELE)
    return {s: float(np.mean(v)) for s, v in d.items() if len(v) == n}


def probe_summary(tag):
    """--stage probe 存的逐对结果（runs/irsim/<tag>/probe/*.npz）汇总成每个（场景, 方法, 放法, η, 种子）一项：
    对齐的 12 个航点上的 Σ⟨D1, D0⟩、Σ‖D0‖²（cj、nj，只算选中的对），以及按修正的大小（D0 的 RMS）分组的 Σ⟨D1, D0⟩、Σ‖D0‖²
    和对数。写到 runs/irsim/<tag>/probe_summary.json；没有 npz 时读 runs/ 或 results/ 里已有的 probe_summary.json。"""
    import glob
    d = os.path.join(HERE, "runs", "irsim", tag)
    files = sorted(glob.glob(os.path.join(d, "probe", "*.npz")))
    if not files:
        for root in ("runs", "results"):
            p = os.path.join(HERE, root, "irsim", tag, "probe_summary.json")
            if os.path.exists(p):
                return json.load(open(p, encoding="utf-8"))
        return []
    out = []
    for f in files:
        scene, method, ge, cost, seed = os.path.basename(f)[:-4].split("__")
        guide, eta = ge.rsplit("_", 1)
        z = np.load("\\\\?\\" + os.path.abspath(f) if os.name == "nt" else f)   # Windows 上完整路径可能超过 260 个字符
        n0, c = z["n0"].astype(np.float64), z["c"].astype(np.float64)
        rms = np.sqrt(n0 / N_ALIGN) * SCALE * 100                     # 每对修正的 RMS（cm）
        bins = [dict(bin=lab, n=int(((rms >= lo) & (rms < hi)).sum()), c=float(c[(rms >= lo) & (rms < hi)].sum()),
                     n0=float(n0[(rms >= lo) & (rms < hi)].sum())) for lab, lo, hi in D0_BINS]
        out.append(dict(scene=scene, method=method, guide=guide, eta=float(eta), cost=cost, seed=int(seed[4:]),
                        cj=[float(x) for x in z["cj"]], nj=[float(x) for x in z["nj"]], bins=bins))
    with open(os.path.join(d, "probe_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    return out


def check_retain(R):
    """第 21.12 节：① 修正能留多久（--stage probe，tag s6_probe_m05：random4、left，t = 50），② DP 热启动少加噪
    （--warm_t 20、35；瞬移 s6_wt20_teleport、s6_wt35_teleport，IR-SIM random4 s6_wt20_m05、s6_wt35_m05，后两个也开着探针）。
    预测和决定规则是跑之前写的。"""
    P = load("s6_probe_m05")
    R.head("第 21.12 节：修正能留多久，DP 热启动少加噪（预测和决定规则是跑之前写的）")
    if not P:
        R.note("还没有结果。")
        return
    ref = {job_key(r): r for tag in ("s4_eta_m05", "s5_eta_m05_left") for r in load(tag)}
    n = bad = 0
    for r in P:
        o = ref.get(job_key(r))
        if o is not None:
            n += 1
            bad += any(json.dumps(r.get(k), sort_keys=True) != json.dumps(o.get(k), sort_keys=True)
                       for k in (set(r) | set(o)) - TIME_KEYS - PROBE_KEYS)
    R.row("核对：加了探针以后真实执行的一支", "和 `s4_eta_m05`（random4）、`s5_eta_m05_left`（left）逐项相同"
          "（耗时和探针的字段除外，逐回合结果也比）", f"{n} 次评估，{bad} 次不同", n == 60 and bad == 0)
    R.L.append("")
    R.table = False

    def pr(rows, o, sc="random4", key="probe_r1"):
        return by_seed(rows, key, method=o[0], scene=sc, guide=o[1], eta=o[2])

    def rng(d):
        v = list(d.values())
        return f"{np.mean(v):.2f}（{min(v):.2f}–{max(v):.2f}）" if v else "–"

    R.L += ["", "① 修正留下的比例 r（t = 50，IR-SIM margin 0.25 m，每种方法用 random4 上最好的 η；种子 0–4 的均值，括号里是种子的范围。"
            "逐对中位数 = 每对 ⟨D1, D0⟩ / ⟨D0, D0⟩ 的中位数，cos = D1 和 D0 夹角余弦的中位数，修正 = D0 的 RMS 的中位数，"
            "都只算选中的对）：", "",
            "| 场景 | 配置 | r | 逐对中位数 | cos | 修正（cm） | 选中的对 / 全部 | 成功率（%） |", "|---|---|---|---|---|---|---|---|"]
    for sc in ("random4", "left"):
        for o in CFG50:
            if not pr(P, o, sc):
                continue
            R.L.append(f"| {sc} | {olab(o)} | {rng(pr(P, o, sc))} | {mean(pr(P, o, sc, 'probe_ratio_med')):.2f} | "
                       f"{mean(pr(P, o, sc, 'probe_cos_med')):.2f} | {mean(pr(P, o, sc, 'probe_d0_cm')):.1f} | "
                       f"{sum(pr(P, o, sc, 'probe_sel').values())} / {sum(pr(P, o, sc, 'probe_pairs').values())} | "
                       f"{100 * mean(pr(P, o, sc, 'success')):.1f} |")
    S = probe_summary("s6_probe_m05")
    if S:
        R.L += ["", "① r 按对齐的航点（第 k + 1 次规划的第 1–4、5–8、9–12 个航点）和按修正的大小（D0 的 RMS）分开算"
                "（t = 50，random4，5 个种子合起来；括号里是对数）：", "",
                "| 配置 | 航点 1–4 | 5–8 | 9–12 | " + " | ".join(f"修正 {b[0]}" for b in D0_BINS) + " |",
                "|---" * (4 + len(D0_BINS)) + "|"]
        for o in CFG50:
            xs = [x for x in S if x["scene"] == "random4" and x["method"] == o[0] and x["guide"] == o[1]
                  and abs(x["eta"] - o[2]) < 1e-9]
            if not xs:
                continue
            cj, nj = np.sum([x["cj"] for x in xs], 0), np.sum([x["nj"] for x in xs], 0)
            cells = [f"{cj[i:i + 4].sum() / nj[i:i + 4].sum():.2f}" for i in (0, 4, 8)]
            for bi in range(len(D0_BINS)):
                k = sum(x["bins"][bi]["n"] for x in xs)
                cells.append(f"{sum(x['bins'][bi]['c'] for x in xs) / sum(x['bins'][bi]['n0'] for x in xs):.2f}（{k}）"
                             if k else "–")
            R.L.append(f"| {olab(o)} | " + " | ".join(cells) + " |")
    R.L.append("")
    R.table = False
    if len(P) < 60:
        R.note(f"① 还没跑完：{len(P)}/60 次评估。")
        return
    ni, npo = pr(P, CFG50[0]), pr(P, CFG50[3])
    R.row("1. NCA interleave 的 r（random4）", "0.5–0.85", rng(ni), 0.5 <= mean(ni) <= 0.85)
    R.row("2. DP 的 r（两种步数 × 两种放法，random4）", "都在 0.15–0.5",
          "；".join(f"{olab(o)} {mean(pr(P, o)):.2f}" for o in DP4), all(0.15 <= mean(pr(P, o)) <= 0.5 for o in DP4))
    p3 = {}
    for sc, p in (("random4", "约 75%"), ("left", "约 70%")):
        a = pr(P, CFG50[0], sc)
        ws = [wins(pr(P, o, sc), a) for o in DP4]
        p3[sc] = all(w >= 4 for w, _ in ws)
        R.row(f"3. NCA interleave 的 r 比每种 DP 都高（{sc}）", f"每种都是 ≥ 4/5 个种子更高（{p}）",
              f"NCA {mean(a):.2f}；" + "；".join(f"{olab(o)} {mean(pr(P, o, sc)):.2f}（{w}/{k}）"
                                                for o, (w, k) in zip(DP4, ws)), p3[sc])
    g4, (w4, n4) = mean(ni) - mean(npo), wins(npo, ni)
    R.row("4. NCA interleave 的 r 比 NCA post 高 ≥ 0.1", "均值高 ≥ 0.1、≥ 4/5 个种子更高（约 60%）",
          f"{mean(ni):.2f} 对 {mean(npo):.2f}：{g4:+.2f}，{w4}/{n4} 个种子", g4 >= 0.1 and w4 >= 4)

    W = {50: P, 35: load("s6_wt35_m05"), 20: load("s6_wt20_m05")}
    T = {50: load("s1_teleport"), 35: load("s6_wt35_teleport"), 20: load("s6_wt20_teleport")}
    E = load("s4_eta_m05")
    miss = ([f"`s6_wt{t}_m05` {len(W[t])}/{N_WT}" for t in (35, 20) if len(W[t]) < N_WT] +
            [f"`s6_wt{t}_teleport` {len(T[t])}/120" for t in (35, 20) if len(T[t]) < 120])
    if miss:
        R.note("② 还没跑完：" + "，".join(miss) + "。")
        return
    # 预测 5：DP 的 r 随 t
    res, p5 = [], True
    for o in DP4:
        v = [mean(pr(W[t], o)) for t in WTS]
        p5 &= v[0] < v[1] < v[2]
        res.append(f"{olab(o)}：" + " → ".join(f"{x:.2f}" for x in v))
    R.row("5. DP 的 r 随 t 变小而变大（t = 50 → 35 → 20），四种配置都这样", "约 85%", "；".join(res), p5)
    v20 = [mean(pr(W[20], o)) for o in DP4]
    R.row("5. t = 20 时 DP 的 r ≥ 0.6（四种配置都算）", "约 55%", "，".join(f"{x:.2f}" for x in v20),
          all(x >= 0.6 for x in v20))
    # 按航点分的 r 随 t（看过 t = 50 的结果后加的：差别集中在下一段要执行的航点 1–4）
    SW = {t: probe_summary(tag) for t, tag in ((50, "s6_probe_m05"), (35, "s6_wt35_m05"), (20, "s6_wt20_m05"))}

    def rj(t, o):
        xs = [x for x in SW[t] if x["scene"] == "random4" and x["method"] == o[0] and x["guide"] == o[1]
              and abs(x["eta"] - o[2]) < 1e-9]
        if not xs:
            return None
        cj, nj = np.sum([x["cj"] for x in xs], 0), np.sum([x["nj"] for x in xs], 0)
        near = [sum(x["cj"][:4]) / sum(x["nj"][:4]) for x in xs]
        return [cj[i:i + 4].sum() / nj[i:i + 4].sum() for i in (0, 4, 8)], near

    R.L += ["", "① r 按对齐的航点随 t 的变化（random4，5 个种子合起来；“航点 1–4”是下一段要执行的，括号里是种子的范围；"
            "这张表是看过 t = 50 的结果后加的）：", "",
            "| 配置 | t | 航点 1–4 | 5–8 | 9–12 |", "|---|---|---|---|---|"]
    for o in [CFG50[0], CFG50[3]] + DP4:
        for t in ((50,) if o[0] == "nca_warm" else WTS):
            x = rj(t, o)
            if x is None:
                continue
            (a, b, c), near = x
            R.L.append(f"| {olab(o)} | {'–' if o[0] == 'nca_warm' else t} | {a:.2f}（{min(near):.2f}–{max(near):.2f}） | "
                       f"{b:.2f} | {c:.2f} |")
    R.L.append("")
    R.table = False
    # 瞬移：表和预测 6、7
    R.L += ["", "② 瞬移（margin 0.15 m，配置同 `s1_teleport`；DP 是原来的实现）：成功率（%，不引导 / interleave 0.3 / post 0.1，"
            "4 个场景平均）和计划翻转（次 / 回合，4 个场景 × 3 种引导平均；最后一栏只算 left、random2、big，"
            "摘要里的约 30 倍是这样算的）：", "",
            "| 方法 | t | 成功率 | 计划翻转 | 计划翻转（3 个场景） |", "|---|---|---|---|---|"]
    for m, t in [("nca_warm", 50)] + [(m, t) for m in ("dp_warm", "dp_warm10") for t in WTS]:
        sv_ = [100 * float(np.mean([mean(by_seed(T[t], "success", method=m, scene=sc, guide=g, eta=e)) for sc in SC4]))
               for g, e in TELE]
        R.L.append(f"| {NAME[m]} | {'–' if m == 'nca_warm' else t} | " + " / ".join(f"{x:.1f}" for x in sv_) +
                   f" | {mean(flips(T[t], m)):.3f} | {mean(flips(T[t], m, SC4[:3])):.3f} |")
    R.L.append("")
    R.table = False
    DPM = ("dp_warm", "dp_warm10")
    fl = {(t, m): mean(flips(T[t], m)) for t in WTS for m in DPM}
    R.row("6. 瞬移：t = 20 时 DP 的计划翻转不到 t = 50 时的一半（两种步数都是）", "约 75%",
          "；".join(f"{NAME[m]} {fl[50, m]:.3f} → {fl[20, m]:.3f}（{fl[20, m] / fl[50, m]:.2f} 倍）" for m in DPM),
          all(fl[20, m] < 0.5 * fl[50, m] for m in DPM))
    R.row("6. t = 35 的翻转在 t = 20 和 50 之间", "约 80%", "；".join(f"{NAME[m]} {fl[35, m]:.3f}" for m in DPM),
          all(min(fl[20, m], fl[50, m]) < fl[35, m] < max(fl[20, m], fl[50, m]) for m in DPM))
    pv = {(t, m, sc): 100 * mean(by_seed(T[t], "success", method=m, scene=sc, guide="post", eta=0.1))
          for t in (35, 20) for m in DPM for sc in SC4}
    k = min(pv, key=pv.get)
    R.row("7. 瞬移、post 0.1：t = 20、35 时 DP 两种步数在四个场景都 ≥ 98.5%", "约 60%",
          f"最低 {pv[k]:.1f}%（{NAME[k[1]]}，t = {k[0]}，{k[2]}）", min(pv.values()) >= 98.5)

    # IR-SIM random4：成功率表和预测 8–10
    def sv(o, t, key="success"):
        return by_seed(E if t == 50 else W[t], key, method=o[0], scene="random4", guide=o[1], eta=o[2])

    best = {t: max(WT_CONF, key=lambda o: round(mean(sv(o, t)), 9)) for t in WTS}
    R.L += ["", "② IR-SIM，random4，margin 0.25 m：DP 的成功率（%，种子均值；括号里是探针量的 r；粗体是这个 t 上最好的）。"
            "t = 50 的成功率来自 `s4_eta_m05`，r 只量了 interleave 0.15 和 post 0.05（`s6_probe_m05`）：", "",
            "| 配置 | t = 50 | t = 35 | t = 20 |", "|---|---|---|---|"]
    for o in WT_CONF:
        cells = []
        for t in WTS:
            s_, r_ = 100 * mean(sv(o, t)), mean(pr(W[t], o))
            c = f"{s_:.1f}" + (f"（{r_:.2f}）" if np.isfinite(r_) else "")
            cells.append(f"**{c}**" if o == best[t] else c)
        R.L.append(f"| {olab(o)} | " + " | ".join(cells) + " |")
    for o in (CFG50[0], CFG50[3]):
        R.L.append(f"| {olab(o)}（参照） | {100 * mean(sv(o, 50)):.1f}（{mean(pr(P, o)):.2f}） | – | – |")
    R.L.append("")
    R.table = False
    EA = E + wt_rows()
    o50, d50 = pick(EA, FAM["DP 两种放法"])
    ol, dl = pick(EA, wt_opts(35) + wt_opts(20))
    g8 = 100 * (mean(dl) - mean(d50))
    R.row("8. DP 在 t = 20 或 35 上最好的成功率比 t = 50 上最好的高", "约 65%",
          f"{100 * mean(dl):.1f}（{tlab(ol)}）对 {100 * mean(d50):.1f}（{tlab(o50)}）：{g8:+.1f} 个点", g8 > 0)
    R.row("8. 高 ≥ 3 个点", "约 45%", f"{g8:+.1f}", g8 >= 3)
    nf, df = FAM["NCA 两种放法"], FAM["DP 两种放法"] + wt_opts(35) + wt_opts(20)
    (oa, da), (ob, db) = pick(EA, nf), pick(EA, df)
    (ca, pa), (cb, pb) = cv_pick(EA, nf), cv_pick(EA, df)
    g, w, n = seed_gap(da, db)
    gc, wc, _ = seed_gap(ca, cb)
    R.row("9. NCA 最好的仍比 DP 在所有 t 上最好的高 ≥ 3 个点、≥ 4/5 个种子，交叉验证也是", "约 70%",
          f"NCA {100 * mean(da):.1f}（{olab(oa)}）对 DP {100 * mean(db):.1f}（{tlab(ob)}）：{g:+.1f} 个点，{w}/{n} 个种子；"
          f"交叉验证 {gc:+.1f}，{wc}/{n}（DP 两半挑中 {tlab(pb[0])}；{tlab(pb[1])}）", g >= 3 and w >= 4 and gc >= 3 and wc >= 4)
    di = FAM["DP interleave"] + [o for o in wt_opts(35) + wt_opts(20) if o[1] == "interleave"]
    (oi, dai), (oj, dbi) = pick(EA, FAM["NCA interleave"]), pick(EA, di)
    (cai, _), (cbi, pbi) = cv_pick(EA, FAM["NCA interleave"]), cv_pick(EA, di)
    gi, wi, ni_ = seed_gap(dai, dbi)
    gci, wci, _ = seed_gap(cai, cbi)
    R.row("补充：只比 interleave（摘要里引用的那组，不是事先定的规则）", "NCA interleave 最好的对 DP interleave 在所有 t 上最好的",
          f"NCA {100 * mean(dai):.1f}（{olab(oi)}）对 DP {100 * mean(dbi):.1f}（{tlab(oj)}）：{gi:+.1f} 个点，{wi}/{ni_} 个种子；"
          f"交叉验证 {gci:+.1f}，{wci}/{ni_}（DP 两半挑中 {tlab(pbi[0])}；{tlab(pbi[1])}）",
          f"全部回合上挑：{rule(gi, wi)}；交叉验证：{rule(gci, wci)}")
    res, n_hi = [], 0
    for lab, mi, mp in (("3 步", "dp_warm_keep", "dp_warm"), ("10 步", "dp_warm10_keep", "dp_warm10")):
        o, d = pick(EA, [x for x in wt_opts(20) if x[0].partition("@t")[0] in (mi, mp)])
        to = 100 * mean(by_seed(EA, "timeout", method=o[0], scene="random4", guide=o[1], eta=o[2]))
        n_hi += to >= 2
        res.append(f"DP {lab}：{tlab(o)}，成功 {100 * mean(d):.1f}%，超时 {to:.1f}%")
    R.row("10. 少加噪的代价：t = 20 时 DP 各自最好的配置（两种步数）超时 ≥ 2%", "约 35%", "；".join(res),
          ("发生了" if n_hi == 2 else "一种步数发生了" if n_hi == 1 else "没发生") + "（给的可能性约 35%）")
    # NCA 最好的对 DP 在各个 t 上最好的配置：路径、一致性、按缝宽分组（不是预测）
    cmp_ = [pick(EA, [o for o in (FAM[f"DP {k}"] if t == 50 else wt_opts(t)) if o[1] == k])[0]
            for t in WTS for k in ("interleave", "post")]
    keys = (("success", 100.0, ".1f"), ("cmd_kink_x100", 1.0, ".1f"), ("exec_kink_x100", 1.0, ".1f"),
            ("track_max", 100.0, ".1f"), ("rms_jerk", 1.0, ".1f"), ("pass_flips", 1.0, ".3f"))
    R.L += ["", f"NCA 最好的配置（{olab(oa)}）对 DP 在各个 t 上 interleave、post 各自最好的配置（种子均值；括号里是 NCA 更低的种子数，"
            "成功率一栏是 NCA 更高的种子数；拐折、跟踪只在成功回合上算，绕行侧改变是所有回合的均值；不是预测）：", "",
            "| DP 的配置 | 成功率（%） | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | RMS 加加速度 | 绕行侧改变 |",
            "|---|---|---|---|---|---|---|"]
    for o in cmp_:
        cells = []
        for key, sc, f in keys:
            dn = by_seed(EA, key, method=oa[0], scene="random4", guide=oa[1], eta=oa[2])
            dd = by_seed(EA, key, method=o[0], scene="random4", guide=o[1], eta=o[2])
            w_ = sum((dn[s] > dd[s]) if key == "success" else (dn[s] < dd[s]) for s in dn if s in dd)
            cells.append(f"{sc * mean(dd):{f}}（{w_}/5）")
        R.L.append(f"| {tlab(o)} | " + " | ".join(cells) + " |")
    R.L.append(f"| NCA（参照） | " + " | ".join(
        f"{sc * mean(by_seed(EA, key, method=oa[0], scene='random4', guide=oa[1], eta=oa[2])):{f}}" for key, sc, f in keys) + " |")
    gmin = random4_gaps()
    if gmin is not None:
        R.L += ["", "按圆和矩形之间最窄的缝分组的成功率（同上面的配置；括号里是回合数；不是预测）：", "",
                "| 配置 | " + " | ".join(f"缝 {b[0]}" for b in GAP_BINS) + " |", "|---|---|---|---|"]
        for o in [oa] + cmp_:
            hit = by_gap(sel(EA, method=o[0], scene="random4", guide=o[1], eta=o[2]), gmin)
            R.L.append(f"| {'NCA（参照）' if o == oa else tlab(o)} | " +
                       " | ".join(f"{100 * a_ / k_:.1f}%（{int(k_)}）" if k_ else "–" for a_, k_ in hit) + " |")
    R.L.append("")
    R.table = False
    # 决定规则
    v1, v2 = rule(g, w), rule(gc, wc)
    R.row("决定规则：摘要第三条里 random4 的那句", "NCA 最好的对 DP 在所有 t 上最好的（第 9 条）。强：说法不变，报告里加一句"
          "热启动的加噪步数也调过；弱：照实写数字，写明差距缩小；不成立：改那句", f"全部回合上挑：{v1}；交叉验证：{v2}",
          min(v1, v2, key=RULE_ORDER.get))
    tb = t_of(ob)
    nfl, nfl3 = mean(flips(T[50], "nca_warm")), mean(flips(T[50], "nca_warm", SC4[:3]))
    txt = (f"DP 成功率最好的配置在 t = {tb}。NCA 的计划翻转 {nfl:.3f}（3 个场景 {nfl3:.3f}）；"
           + "；".join(f"{NAME[m]} t = {t}：{fl[t, m]:.3f}，是 NCA 的 {fl[t, m] / nfl:.0f} 倍（3 个场景 "
                       f"{mean(flips(T[t], m, SC4[:3])) / nfl3:.0f} 倍）" for m in DPM for t in sorted({50, tb}, reverse=True)))
    if tb == 50:
        v3 = "不变"
    else:
        v3 = ("照实改成新的倍数" if all(nfl < fl[tb, m] / 10 for m in DPM) else "写明 DP 热启动按 t = 50，或者不写倍数")
    R.row("决定规则：摘要里的“约 30 倍”", "看 DP 成功率最好的那个 t 上 DP 的计划翻转", txt, v3)
    nca_r = mean(ni)
    caught = [(o, t) for o in WT_CONF for t in (35, 20) if mean(pr(W[t], o)) >= nca_r]
    if not p3["random4"]:
        v4 = "第 3 条（random4）不成立：“NCA 更能留住修正”这个机制说法不成立，摘要只写结果"
    elif not p5:
        v4 = "第 3 条成立、第 5 条不成立：规则没有写这种情况，见 NOTES"
    elif min(g, gc) < 3:
        v4 = ("第 3、5 条成立，t 变小后 DP 的成功率也追上了（差 < 3 个点）：修正留得住是主要原因"
              "（t 同时改变了一致性和平滑度，见上表和 NOTES）")
    elif caught:
        bs = max(100 * mean(sv(o, t)) for o, t in caught)
        v4 = (f"第 3、5 条成立；r 追上 NCA（≥ {nca_r:.2f}）的 DP 配置有 {len(caught)} 个，其中成功率最高 {bs:.1f}%，"
              + ("仍低 ≥ 3 个点：留得住不是全部原因" if 100 * mean(da) - bs >= 3 else "差不到 3 个点"))
    else:
        v4 = (f"第 3、5 条成立，但 t = 20 时 DP 的 r 也没追上 NCA（≥ {nca_r:.2f}），成功率仍低 ≥ 3 个点："
              "规则里的两种情况都不完全对应，见 NOTES")
    R.row("决定规则：机制", "见 NOTES 第 21.12 节", v4, "–")


# ----------------------------------------------------------------------------- 第 21.13 节：DP 热启动加噪到 t = 10

WTS4 = (50, 35, 20, 10)
SIGN = {"DP 更好": -2, "DP 略好": -1, "持平": 0, "弱": 1, "强": 2}


def wt_rows4():
    """t = 35、20、10 的 IR-SIM 结果，方法名带 @t（同 wt_rows），好和 t = 50 的 η 扫描放在一起挑。"""
    return [dict(r, method=f"{r['method']}@t{t}") for t in (35, 20, 10) for r in load(f"s6_wt{t}_m05")]


def rule2(g, w_nca, w_dp):
    """第 21.13 节的决定规则（g = NCA − DP，个点）：NCA ≥ 4/5 个种子更高 → 强（≥ 3 个点）或弱；
    DP ≥ 4/5 个种子更高 → DP 更好（≥ 3 个点）或 DP 略好；否则持平。"""
    if w_nca >= 4:
        return "强" if g >= 3 else "弱"
    if w_dp >= 4:
        return "DP 更好" if -g >= 3 else "DP 略好"
    return "持平"


def weaker(a, b):
    """两个判定里弱的那个：离持平近的；方向相反时算持平。"""
    x, y = SIGN[a], SIGN[b]
    if x * y < 0:
        return "持平"
    return a if abs(x) <= abs(y) else b


def r_near(S, o, scene="random4"):
    """探针汇总 S 里，配置 o 在对齐的航点 1–4（下一段要执行的）上的 r：5 个种子合起来算，另给逐种子的值。"""
    xs = [x for x in S if x["scene"] == scene and x["method"] == o[0] and x["guide"] == o[1]
          and abs(x["eta"] - o[2]) < 1e-9]
    if not xs:
        return float("nan"), {}
    return (sum(sum(x["cj"][:4]) for x in xs) / sum(sum(x["nj"][:4]) for x in xs),
            {x["seed"]: sum(x["cj"][:4]) / sum(x["nj"][:4]) for x in xs})


def base(o):
    """去掉方法名里的 @t。"""
    return o[0].partition("@t")[0], o[1], o[2]


def check_t10(R):
    """第 21.13 节：DP 热启动加噪到 t = 10（--warm_t 10；瞬移 s6_wt10_teleport，IR-SIM random4 s6_wt10_m05，后者开着探针）。
    预测和决定规则是跑之前写的；DP 最好的配置在 t = 50、35、20、10 里挑。"""
    R.head("第 21.13 节：DP 热启动加噪到 t = 10（预测和决定规则是跑之前写的）")
    W10, T10 = load("s6_wt10_m05"), load("s6_wt10_teleport")
    if len(W10) < N_WT or len(T10) < 120:
        R.note(f"还没跑完：`s6_wt10_m05` {len(W10)}/{N_WT}，`s6_wt10_teleport` {len(T10)}/120。")
        return
    P, E = load("s6_probe_m05"), load("s4_eta_m05")
    W = {50: P, 35: load("s6_wt35_m05"), 20: load("s6_wt20_m05"), 10: W10}
    T = {50: load("s1_teleport"), 35: load("s6_wt35_teleport"), 20: load("s6_wt20_teleport"), 10: T10}
    EA = E + wt_rows4()
    bad = sum(r.get("warm_t") != 10 for r in W10 + T10)
    R.row("核对：t = 10 的结果", f"IR-SIM {N_WT} 次、瞬移 120 次评估，每一项都记着 warm_t = 10",
          f"{len(W10)} 次、{len(T10)} 次；warm_t 不是 10 的 {bad} 项", bad == 0)
    R.L.append("")
    R.table = False

    def pr(rows, o, key="probe_r1"):
        return by_seed(rows, key, method=o[0], scene="random4", guide=o[1], eta=o[2])

    def sv(o, t, key="success"):
        return by_seed(E if t == 50 else W[t], key, method=o[0], scene="random4", guide=o[1], eta=o[2])

    DPM = ("dp_warm", "dp_warm10")
    # 瞬移的表
    R.L += ["", "瞬移（margin 0.15 m，配置同 `s1_teleport`；DP 是原来的实现）：成功率（%，不引导 / interleave 0.3 / post 0.1，"
            "4 个场景平均）和计划翻转（次 / 回合，4 个场景 × 3 种引导平均；最后一栏只算 left、random2、big，摘要里的倍数这样算）：", "",
            "| 方法 | t | 成功率 | 计划翻转 | 计划翻转（3 个场景） |", "|---|---|---|---|---|"]
    for m, t in [("nca_warm", 50)] + [(m, t) for m in DPM for t in WTS4]:
        sv_ = [100 * float(np.mean([mean(by_seed(T[t], "success", method=m, scene=sc, guide=g, eta=e)) for sc in SC4]))
               for g, e in TELE]
        R.L.append(f"| {NAME[m]} | {'–' if m == 'nca_warm' else t} | " + " / ".join(f"{x:.1f}" for x in sv_) +
                   f" | {mean(flips(T[t], m)):.3f} | {mean(flips(T[t], m, SC4[:3])):.3f} |")
    # IR-SIM 的成功率表
    best = {t: max(WT_CONF, key=lambda o: round(mean(sv(o, t)), 9)) for t in WTS4}
    R.L += ["", "IR-SIM，random4，margin 0.25 m：DP 的成功率（%，种子均值；括号里是探针量的 r；粗体是这个 t 上最好的）。"
            "t = 50 的成功率来自 `s4_eta_m05`，r 只量了 interleave 0.15 和 post 0.05（`s6_probe_m05`）：", "",
            "| 配置 | t = 50 | t = 35 | t = 20 | t = 10 |", "|---|---|---|---|---|"]
    for o in WT_CONF:
        cells = []
        for t in WTS4:
            s_, r_ = 100 * mean(sv(o, t)), mean(pr(W[t], o))
            c = f"{s_:.1f}" + (f"（{r_:.2f}）" if np.isfinite(r_) else "")
            cells.append(f"**{c}**" if o == best[t] else c)
        R.L.append(f"| {olab(o)} | " + " | ".join(cells) + " |")
    for o in (CFG50[0], CFG50[3]):
        R.L.append(f"| {olab(o)}（参照） | {100 * mean(sv(o, 50)):.1f}（{mean(pr(P, o)):.2f}） | – | – | – |")
    # r 按对齐的航点
    SW = {t: probe_summary(tag) for t, tag in ((50, "s6_probe_m05"), (35, "s6_wt35_m05"), (20, "s6_wt20_m05"),
                                               (10, "s6_wt10_m05"))}

    def rj(t, o):
        xs = [x for x in SW[t] if x["scene"] == "random4" and x["method"] == o[0] and x["guide"] == o[1]
              and abs(x["eta"] - o[2]) < 1e-9]
        if not xs:
            return None
        cj, nj = np.sum([x["cj"] for x in xs], 0), np.sum([x["nj"] for x in xs], 0)
        return [cj[i:i + 4].sum() / nj[i:i + 4].sum() for i in (0, 4, 8)], r_near(SW[t], o)[1]

    o10, d10 = pick(EA, wt_opts(10))
    o20, d20 = pick(EA, wt_opts(20))
    extra = [base(o) for o in (o10, o20) if base(o) not in DP4]
    R.L += ["", "r 按对齐的航点随 t 的变化（random4，5 个种子合起来；“航点 1–4”是下一段要执行的，括号里是种子的范围；"
            "除了第 21.12 节的四种 DP 配置，也列了 t = 20、10 上成功率最好的配置）：", "",
            "| 配置 | t | 航点 1–4 | 5–8 | 9–12 |", "|---|---|---|---|---|"]
    for o in [CFG50[0], CFG50[3]] + DP4 + list(dict.fromkeys(extra)):
        for t in ((50,) if o[0] == "nca_warm" else WTS4):
            x = rj(t, o)
            if x is None:
                continue
            (a, b, c), near = x
            nv = list(near.values())
            R.L.append(f"| {olab(o)} | {'–' if o[0] == 'nca_warm' else t} | {a:.2f}（{min(nv):.2f}–{max(nv):.2f}） | "
                       f"{b:.2f} | {c:.2f} |")
    R.L.append("")
    R.table = False
    # 预测 1
    v10, v20 = 100 * mean(d10), 100 * mean(d20)
    R.row("1. DP 在 t = 10 上最好的成功率", "84–92%", f"{v10:.1f}（{tlab(o10)}）", 84 <= v10 <= 92)
    R.row("1. 比 t = 20 上最好的高", "约 65%", f"{v10:.1f} 对 {v20:.1f}（{tlab(o20)}）：{v10 - v20:+.1f} 个点", v10 > v20)
    R.row("1. t = 10 上最好的是保留 ε 的 DP 10 步 interleave、η 0.1 或 0.15", "约 60%", tlab(o10),
          base(o10)[:2] == ("dp_warm10_keep", "interleave") and any(abs(o10[2] - e) < 1e-9 for e in (0.1, 0.15)))
    # 预测 2（摘要第三条里 random4 的那句，判法同决定规则）
    nf = FAM["NCA 两种放法"]
    df = FAM["DP 两种放法"] + wt_opts(35) + wt_opts(20) + wt_opts(10)
    (oa, da), (ob, db) = pick(EA, nf), pick(EA, df)
    (ca, pa), (cb, pb) = cv_pick(EA, nf), cv_pick(EA, df)
    g, w, n = seed_gap(da, db)
    wd = seed_gap(db, da)[1]
    gc, wc, _ = seed_gap(ca, cb)
    wdc = seed_gap(cb, ca)[1]
    v1, v2 = rule2(g, w, wd), rule2(gc, wc, wdc)
    vA = weaker(v1, v2)
    R.row("2. NCA 最好的对 DP 在所有 t 上最好的", "NCA ≥ 4/5 个种子更高（弱）约 45%，持平约 35%，DP ≥ 4/5 个种子更高约 20%",
          f"NCA {100 * mean(da):.1f}（{olab(oa)}）对 DP {100 * mean(db):.1f}（{tlab(ob)}）：{g:+.1f} 个点，"
          f"NCA 更高 {w}/{n}、DP 更高 {wd}/{n}（逐种子 " + "、".join(f"{100 * (da[s] - db[s]):+.1f}" for s in sorted(da)) +
          f"）；交叉验证 {gc:+.1f}，NCA 更高 {wc}/{n}、DP 更高 {wdc}/{n}（DP 两半挑中 {tlab(pb[0])}；{tlab(pb[1])}）",
          f"{vA}（全部回合上挑：{v1}；交叉验证：{v2}）")
    di = FAM["DP interleave"] + [o for o in wt_opts(35) + wt_opts(20) + wt_opts(10) if o[1] == "interleave"]
    (oi, dai), (oj, dbi) = pick(EA, FAM["NCA interleave"]), pick(EA, di)
    (cai, _), (cbi, pbi) = cv_pick(EA, FAM["NCA interleave"]), cv_pick(EA, di)
    gi, wi, ni_ = seed_gap(dai, dbi)
    gci, wci, _ = seed_gap(cai, cbi)
    wdi, wdci = seed_gap(dbi, dai)[1], seed_gap(cbi, cai)[1]
    R.row("补充：只比 interleave（摘要里引用的那组，不是事先定的规则）", "NCA interleave 最好的对 DP interleave 在所有 t 上最好的",
          f"NCA {100 * mean(dai):.1f}（{olab(oi)}）对 DP {100 * mean(dbi):.1f}（{tlab(oj)}）：{gi:+.1f} 个点，"
          f"NCA 更高 {wi}/{ni_}、DP 更高 {wdi}/{ni_}；交叉验证 {gci:+.1f}，NCA 更高 {wci}/{ni_}、DP 更高 {wdci}/{ni_}"
          f"（DP 两半挑中 {tlab(pbi[0])}；{tlab(pbi[1])}）",
          f"全部回合上挑：{rule2(gi, wi, wdi)}；交叉验证：{rule2(gci, wci, wdci)}")
    # 预测 3：r
    res, p3 = [], True
    for o in DP4:
        a_, b_ = mean(pr(W[20], o)), mean(pr(W[10], o))
        p3 &= b_ > a_
        res.append(f"{olab(o)} {a_:.2f} → {b_:.2f}")
    R.row("3. 四种 DP 配置的 r：t = 10 时都比 t = 20 高", "约 85%", "；".join(res), p3)
    ok_ = ("dp_warm10_keep", "interleave", 0.15)
    rk = mean(pr(W[10], ok_))
    R.row("3. DP 10 步保留 ε interleave η 0.15 的 r ≥ 0.45", "约 60%", f"{rk:.2f}（t = 20 时 {mean(pr(W[20], ok_)):.2f}）",
          rk >= 0.45)
    nca_near, kn = r_near(SW[50], CFG50[0])[0], r_near(SW[10], ok_)[0]
    R.row("3. 同上，航点 1–4 上 ≥ NCA", "约 50%", f"{kn:.2f} 对 NCA {nca_near:.2f}（t = 20 时 {r_near(SW[20], ok_)[0]:.2f}）",
          kn >= nca_near)
    # 预测 4、5：瞬移
    fl = {(t, m): mean(flips(T[t], m)) for t in WTS4 for m in DPM}
    R.row("4. 瞬移：t = 10 时两种步数的计划翻转都比 t = 20 少", "约 90%",
          "；".join(f"{NAME[m]} {fl[20, m]:.3f} → {fl[10, m]:.3f}" for m in DPM), all(fl[10, m] < fl[20, m] for m in DPM))
    R.row("4. 都在 0.004–0.02", "约 70%", "，".join(f"{fl[10, m]:.3f}" for m in DPM),
          all(0.004 <= fl[10, m] <= 0.02 for m in DPM))
    fn = flips(T[50], "nca_warm")
    wf = {m: wins(fn, flips(T[10], m)) for m in DPM}
    R.row("4. NCA 仍比两种步数都少、各 ≥ 4/5 个种子", "约 35%",
          f"NCA {mean(fn):.3f}（逐种子 " + "、".join(f"{fn[s]:.3f}" for s in sorted(fn)) + "）；" +
          "；".join(f"{NAME[m]} {fl[10, m]:.3f}（逐种子 " + "、".join(f"{v:.3f}" for _, v in sorted(flips(T[10], m).items())) +
                   f"，NCA 更少 {wf[m][0]}/{wf[m][1]}）" for m in DPM),
          all(wf[m][0] >= 4 for m in DPM))
    pv = {(m, sc): 100 * mean(by_seed(T[10], "success", method=m, scene=sc, guide="post", eta=0.1)) for m in DPM for sc in SC4}
    k = min(pv, key=pv.get)
    R.row("5. 瞬移、post 0.1：t = 10 时两种步数在四个场景都 ≥ 98.5%", "约 70%", f"最低 {pv[k]:.1f}%（{NAME[k[0]]}，{k[1]}）",
          min(pv.values()) >= 98.5)
    # 预测 6：超时
    res, n_hi = [], 0
    for lab, mi, mp in (("3 步", "dp_warm_keep", "dp_warm"), ("10 步", "dp_warm10_keep", "dp_warm10")):
        o, d = pick(EA, [x for x in wt_opts(10) if base(x)[0] in (mi, mp)])
        to = 100 * mean(by_seed(EA, "timeout", method=o[0], scene="random4", guide=o[1], eta=o[2]))
        n_hi += to >= 2
        res.append(f"DP {lab}：{tlab(o)}，成功 {100 * mean(d):.1f}%，超时 {to:.1f}%")
    tmax = max((100 * mean(by_seed(W10, "timeout", method=o[0], scene="random4", guide=o[1], eta=o[2])), o) for o in WT_CONF)
    res.append(f"t = 10 的 16 个配置里超时最多 {tmax[0]:.1f}%（{olab(tmax[1])}）")
    R.row("6. 少加噪的代价：t = 10 时 DP 两种步数各自最好的配置里有一个超时 ≥ 2%", "约 25%", "；".join(res),
          ("发生了" if n_hi else "没发生") + "（给的可能性约 25%）")

    # 预测 7–9：DP 在 t = 10 上最好的配置对 NCA 最好的配置
    def two(key, o):
        return (by_seed(EA, key, method=oa[0], scene="random4", guide=oa[1], eta=oa[2]),
                by_seed(EA, key, method=o[0], scene="random4", guide=o[1], eta=o[2]))

    res, ok7 = [], True
    for key, lab, sc in (("cmd_kink_x100", "航点拐折", 1.0), ("exec_kink_x100", "执行拐折", 1.0),
                         ("track_max", "最大跟踪误差（cm）", 100.0)):
        dn, dd = two(key, o10)
        w_ = sum(dd[s] < dn[s] for s in dn if s in dd)
        ok7 &= w_ >= 4
        res.append(f"{lab} {sc * mean(dd):.1f} 对 NCA {sc * mean(dn):.1f}（DP 更低 {w_}/5）")
    R.row("7. 路径：DP 在 t = 10 上最好的配置，航点拐折、执行拐折、最大跟踪误差都比 NCA 低，各 ≥ 4/5 个种子", "约 75%",
          "；".join(res), ok7)
    dn, dd = two("pass_flips", o10)
    w8 = sum(dn[s] < dd[s] for s in dn if s in dd)
    R.row("8. 一致性：IR-SIM 的绕行侧改变 NCA 仍更少，≥ 4/5 个种子", "约 75%",
          f"NCA {mean(dn):.3f} 对 DP {mean(dd):.3f}（NCA 更少 {w8}/5）", w8 >= 4)
    gmin = random4_gaps()
    if gmin is not None:
        hn = by_gap(sel(EA, method=oa[0], scene="random4", guide=oa[1], eta=oa[2]), gmin)[0]
        hd = by_gap(sel(EA, method=o10[0], scene="random4", guide=o10[1], eta=o10[2]), gmin)[0]
        R.row("9. 最窄的缝（< 0.3 m）：DP 在 t = 10 上最好的配置仍低于 NCA", "约 55%",
              f"DP {100 * hd[0] / hd[1]:.1f}% 对 NCA {100 * hn[0] / hn[1]:.1f}%（{int(hn[1])} 个回合）",
              hd[0] / hd[1] < hn[0] / hn[1])
    # NCA 最好的对 DP 在 t = 20、10 上 interleave、post 各自最好的配置（不是预测）
    cmp_ = [pick(EA, [o for o in wt_opts(t) if o[1] == kk])[0] for t in (20, 10) for kk in ("interleave", "post")]
    keys = (("success", 100.0, ".1f"), ("cmd_kink_x100", 1.0, ".1f"), ("exec_kink_x100", 1.0, ".1f"),
            ("track_max", 100.0, ".1f"), ("rms_jerk", 1.0, ".1f"), ("pass_flips", 1.0, ".3f"), ("timeout", 100.0, ".1f"))
    R.L += ["", f"NCA 最好的配置（{olab(oa)}）对 DP 在 t = 20、10 上 interleave、post 各自最好的配置（种子均值；括号里是 NCA 更低的"
            "种子数，成功率一栏是 NCA 更高的种子数；拐折、跟踪只在成功回合上算，绕行侧改变和超时是所有回合的均值；不是预测）：", "",
            "| DP 的配置 | 成功率（%） | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | RMS 加加速度 | 绕行侧改变 | 超时（%） |",
            "|---|---|---|---|---|---|---|---|"]
    for o in cmp_:
        cells = []
        for key, sc, f in keys:
            dn, dd = two(key, o)
            w_ = sum((dn[s] > dd[s]) if key == "success" else (dn[s] < dd[s]) for s in dn if s in dd)
            cells.append(f"{sc * mean(dd):{f}}（{w_}/5）")
        R.L.append(f"| {tlab(o)} | " + " | ".join(cells) + " |")
    R.L.append("| NCA（参照） | " + " | ".join(f"{sc * mean(two(key, oa)[0]):{f}}" for key, sc, f in keys) + " |")
    if gmin is not None:
        R.L += ["", "按圆和矩形之间最窄的缝分组的成功率（同上面的配置；括号里是回合数；不是预测）：", "",
                "| 配置 | " + " | ".join(f"缝 {b[0]}" for b in GAP_BINS) + " |", "|---|---|---|---|"]
        for o in [oa] + cmp_:
            hit = by_gap(sel(EA, method=o[0], scene="random4", guide=o[1], eta=o[2]), gmin)
            R.L.append(f"| {'NCA（参照）' if o == oa else tlab(o)} | " +
                       " | ".join(f"{100 * a_ / k_:.1f}%（{int(k_)}）" if k_ else "–" for a_, k_ in hit) + " |")
    R.L.append("")
    R.table = False
    # 决定规则
    tb = t_of(ob)
    act = {"强": "写法不变", "弱": "写法不变" + ("；DP 最好的 t 是 10，把加噪到第 20 步和那里的数字换成 t = 10 的" if tb == 10 else ""),
           "持平": f"摘要改成 DP 少加噪到 t = {tb} 以后和 NCA 持平，给数字",
           "DP 略好": "摘要第三条改写：random4 上 NCA 更高只在 DP 按 t = 50 加噪时成立，DP 少加噪以后反过来（DP 略好）",
           "DP 更好": "摘要第三条改写：random4 上 NCA 更高只在 DP 按 t = 50 加噪时成立，DP 少加噪以后反过来（DP 更好）"}
    R.row("决定规则：摘要第三条里 random4 的那句", "NCA 最好的对 DP 在所有 t 上最好的（第 2 条）",
          f"全部回合上挑：{v1}；交叉验证：{v2}；DP 最好的在 t = {tb}", f"{vA}：{act[vA]}")
    nfl, nfl3 = mean(flips(T[50], "nca_warm")), mean(flips(T[50], "nca_warm", SC4[:3]))
    txt = (f"DP 成功率最好的配置在 t = {tb}。NCA {nfl:.3f}（3 个场景 {nfl3:.3f}）；" +
           "；".join(f"{NAME[m]} {mean(flips(T[tb], m)):.3f}（3 个场景 {mean(flips(T[tb], m, SC4[:3])):.3f}，"
                    f"是 NCA 的 {mean(flips(T[tb], m, SC4[:3])) / nfl3:.1f} 倍）" for m in DPM))
    if tb == 20:
        vB = "不变（约 5 倍）"
    elif tb == 10:
        vB = ("写 t = 10 时的倍数" if all(wf[m][0] >= 4 for m in DPM) else
              "删掉少加噪以后的倍数，照实写这时两者的计划翻转差不多（或 DP 更少）")
    else:
        vB = "最好的 t 是 50 或 35：规则没写这种情况"
    R.row("决定规则：计划翻转的倍数", "在 DP 成功率最好的那个 t 上看（t = 10 时要 NCA 比两种步数都少、各 ≥ 4/5 个种子）", txt, vB)
    near10 = r_near(SW[10], base(o10))[0]
    _, wN, _ = seed_gap(da, d10)
    hi = wN >= 4
    if near10 >= nca_near:
        vM = "留得住不是全部原因" if hi else "支持“修正留得住是主要原因”（仍和一致性、平滑度混在一起）"
    else:
        vM = "和第 21.12 节的读法一致，没有新证据" if hi else "下一段航点上留得住不是必要的，第 21.12 节“留得住是主要原因”的读法要收回"
    R.row("决定规则：机制", "DP 在 t = 10 上最好的配置：航点 1–4 的 r 对 NCA，成功率对 NCA（NCA ≥ 4/5 个种子更高才算更高）",
          f"{tlab(o10)}：航点 1–4 的 r {near10:.2f} 对 NCA {nca_near:.2f}；成功率 {100 * mean(d10):.1f} 对 {100 * mean(da):.1f}，"
          f"NCA 更高 {wN}/5", vM)


WTS5 = (50, 35, 20, 10, 5)


def wt_rows5():
    """t = 35、20、10、5 的 IR-SIM 结果，方法名带 @t（同 wt_rows），好和 t = 50 的 η 扫描放在一起挑。"""
    return [dict(r, method=f"{r['method']}@t{t}") for t in (35, 20, 10, 5) for r in load(f"s6_wt{t}_m05")]


def check_t5(R):
    """第 21.14 节：DP 热启动加噪到 t = 5（--warm_t 5；瞬移 s6_wt5_teleport，IR-SIM random4 s6_wt5_m05，后者开着探针）。
    预测和决定规则是跑之前写的；DP 最好的配置在 t = 50、35、20、10、5 里挑。"""
    R.head("第 21.14 节：DP 热启动加噪到 t = 5（预测和决定规则是跑之前写的）")
    W5, T5 = load("s6_wt5_m05"), load("s6_wt5_teleport")
    if len(W5) < N_WT or len(T5) < 120:
        R.note(f"还没跑完：`s6_wt5_m05` {len(W5)}/{N_WT}，`s6_wt5_teleport` {len(T5)}/120。")
        return
    P, E = load("s6_probe_m05"), load("s4_eta_m05")
    W = {50: P, 35: load("s6_wt35_m05"), 20: load("s6_wt20_m05"), 10: load("s6_wt10_m05"), 5: W5}
    T = {50: load("s1_teleport"), 35: load("s6_wt35_teleport"), 20: load("s6_wt20_teleport"),
         10: load("s6_wt10_teleport"), 5: T5}
    EA = E + wt_rows5()
    bad = sum(r.get("warm_t") != 5 for r in W5 + T5)
    R.row("核对：t = 5 的结果", f"IR-SIM {N_WT} 次、瞬移 120 次评估，每一项都记着 warm_t = 5",
          f"{len(W5)} 次、{len(T5)} 次；warm_t 不是 5 的 {bad} 项", bad == 0)
    R.L.append("")
    R.table = False

    def pr(rows, o, key="probe_r1"):
        return by_seed(rows, key, method=o[0], scene="random4", guide=o[1], eta=o[2])

    def sv(o, t, key="success"):
        return by_seed(E if t == 50 else W[t], key, method=o[0], scene="random4", guide=o[1], eta=o[2])

    DPM = ("dp_warm", "dp_warm10")
    # 瞬移的表
    R.L += ["", "瞬移（margin 0.15 m，配置同 `s1_teleport`；DP 是原来的实现，t = 5 时 DP 10 步的 interleave 只有 6 次推动起作用）："
            "成功率（%，不引导 / interleave 0.3 / post 0.1，4 个场景平均）和计划翻转（次 / 回合，4 个场景 × 3 种引导平均；"
            "最后一栏只算 left、random2、big，摘要里的倍数这样算）：", "",
            "| 方法 | t | 成功率 | 计划翻转 | 计划翻转（3 个场景） |", "|---|---|---|---|---|"]
    for m, t in [("nca_warm", 50)] + [(m, t) for m in DPM for t in WTS5]:
        sv_ = [100 * float(np.mean([mean(by_seed(T[t], "success", method=m, scene=sc, guide=g, eta=e)) for sc in SC4]))
               for g, e in TELE]
        R.L.append(f"| {NAME[m]} | {'–' if m == 'nca_warm' else t} | " + " / ".join(f"{x:.1f}" for x in sv_) +
                   f" | {mean(flips(T[t], m)):.3f} | {mean(flips(T[t], m, SC4[:3])):.3f} |")
    # IR-SIM 的成功率表
    best = {t: max(WT_CONF, key=lambda o: round(mean(sv(o, t)), 9)) for t in WTS5}
    R.L += ["", "IR-SIM，random4，margin 0.25 m：DP 的成功率（%，种子均值；括号里是探针量的 r；粗体是这个 t 上最好的）。"
            "t = 50 的成功率来自 `s4_eta_m05`，r 只量了 interleave 0.15 和 post 0.05（`s6_probe_m05`）：", "",
            "| 配置 | t = 50 | t = 35 | t = 20 | t = 10 | t = 5 |", "|---|---|---|---|---|---|"]
    for o in WT_CONF:
        cells = []
        for t in WTS5:
            s_, r_ = 100 * mean(sv(o, t)), mean(pr(W[t], o))
            c = f"{s_:.1f}" + (f"（{r_:.2f}）" if np.isfinite(r_) else "")
            cells.append(f"**{c}**" if o == best[t] else c)
        R.L.append(f"| {olab(o)} | " + " | ".join(cells) + " |")
    for o in (CFG50[0], CFG50[3]):
        R.L.append(f"| {olab(o)}（参照） | {100 * mean(sv(o, 50)):.1f}（{mean(pr(P, o)):.2f}） | – | – | – | – |")
    # r 按对齐的航点（t = 10、5）
    SW = {t: probe_summary(tag) for t, tag in ((50, "s6_probe_m05"), (35, "s6_wt35_m05"), (20, "s6_wt20_m05"),
                                               (10, "s6_wt10_m05"), (5, "s6_wt5_m05"))}

    def rj(t, o):
        xs = [x for x in SW[t] if x["scene"] == "random4" and x["method"] == o[0] and x["guide"] == o[1]
              and abs(x["eta"] - o[2]) < 1e-9]
        if not xs:
            return None
        cj, nj = np.sum([x["cj"] for x in xs], 0), np.sum([x["nj"] for x in xs], 0)
        return [cj[i:i + 4].sum() / nj[i:i + 4].sum() for i in (0, 4, 8)], r_near(SW[t], o)[1]

    o5, d5 = pick(EA, wt_opts(5))
    o10, d10 = pick(EA, wt_opts(10))
    extra = [base(o) for o in (o5, o10) if base(o) not in DP4]
    R.L += ["", "r 按对齐的航点（random4，5 个种子合起来；“航点 1–4”是下一段要执行的，括号里是种子的范围；t = 50–10 见第 21.13 节，"
            "这里只列 t = 10、5；除了第 21.12 节的四种 DP 配置，也列了 t = 10、5 上成功率最好的配置）：", "",
            "| 配置 | t | 航点 1–4 | 5–8 | 9–12 |", "|---|---|---|---|---|"]
    for o in [CFG50[0], CFG50[3]] + DP4 + list(dict.fromkeys(extra)):
        for t in ((50,) if o[0] == "nca_warm" else (10, 5)):
            x = rj(t, o)
            if x is None:
                continue
            (a, b, c), near = x
            nv = list(near.values())
            R.L.append(f"| {olab(o)} | {'–' if o[0] == 'nca_warm' else t} | {a:.2f}（{min(nv):.2f}–{max(nv):.2f}） | "
                       f"{b:.2f} | {c:.2f} |")
    R.L.append("")
    R.table = False
    # 预测 1
    v5, v10 = 100 * mean(d5), 100 * mean(d10)
    R.row("1. DP 在 t = 5 上最好的成功率在 85–93%", "约 70%", f"{v5:.1f}（{tlab(o5)}）", 85 <= v5 <= 93)
    R.row("1. 比 t = 10 上最好的高", "约 45%", f"{v5:.1f} 对 {v10:.1f}（{tlab(o10)}）：{v5 - v10:+.1f} 个点", v5 > v10)
    R.row("1. t = 5 上最好的仍是保留 ε 的 interleave（3 步或 10 步）、η ≤ 0.15", "约 70%", tlab(o5),
          base(o5)[0] in ("dp_warm_keep", "dp_warm10_keep") and base(o5)[1] == "interleave" and o5[2] <= 0.15 + 1e-9)
    # 预测 2（摘要第三条里 random4 的那句，判法同决定规则）
    nf = FAM["NCA 两种放法"]
    df = FAM["DP 两种放法"] + wt_opts(35) + wt_opts(20) + wt_opts(10) + wt_opts(5)
    (oa, da), (ob, db) = pick(EA, nf), pick(EA, df)
    (ca, pa), (cb, pb) = cv_pick(EA, nf), cv_pick(EA, df)
    g, w, n = seed_gap(da, db)
    wd = seed_gap(db, da)[1]
    gc, wc, _ = seed_gap(ca, cb)
    wdc = seed_gap(cb, ca)[1]
    v1, v2 = rule2(g, w, wd), rule2(gc, wc, wdc)
    vA = weaker(v1, v2)
    R.row("2. NCA 最好的对 DP 在所有 t 上最好的",
          "持平约 70%，DP ≥ 4/5 个种子更高约 27%（其中“DP 更好”约 7%），NCA ≥ 4/5 个种子更高约 3%",
          f"NCA {100 * mean(da):.1f}（{olab(oa)}）对 DP {100 * mean(db):.1f}（{tlab(ob)}）：{g:+.1f} 个点，"
          f"NCA 更高 {w}/{n}、DP 更高 {wd}/{n}（逐种子 " + "、".join(f"{100 * (da[s] - db[s]):+.1f}" for s in sorted(da)) +
          f"）；交叉验证 {gc:+.1f}，NCA 更高 {wc}/{n}、DP 更高 {wdc}/{n}（DP 两半挑中 {tlab(pb[0])}；{tlab(pb[1])}）",
          f"{vA}（全部回合上挑：{v1}；交叉验证：{v2}）")
    di = FAM["DP interleave"] + [o for o in wt_opts(35) + wt_opts(20) + wt_opts(10) + wt_opts(5) if o[1] == "interleave"]
    (oi, dai), (oj, dbi) = pick(EA, FAM["NCA interleave"]), pick(EA, di)
    (cai, _), (cbi, pbi) = cv_pick(EA, FAM["NCA interleave"]), cv_pick(EA, di)
    gi, wi, ni_ = seed_gap(dai, dbi)
    gci, wci, _ = seed_gap(cai, cbi)
    wdi, wdci = seed_gap(dbi, dai)[1], seed_gap(cbi, cai)[1]
    R.row("补充：只比 interleave（摘要里引用的那组，不是事先定的规则）", "NCA interleave 最好的对 DP interleave 在所有 t 上最好的",
          f"NCA {100 * mean(dai):.1f}（{olab(oi)}）对 DP {100 * mean(dbi):.1f}（{tlab(oj)}）：{gi:+.1f} 个点，"
          f"NCA 更高 {wi}/{ni_}、DP 更高 {wdi}/{ni_}；交叉验证 {gci:+.1f}，NCA 更高 {wci}/{ni_}、DP 更高 {wdci}/{ni_}"
          f"（DP 两半挑中 {tlab(pbi[0])}；{tlab(pbi[1])}）",
          f"全部回合上挑：{rule2(gi, wi, wdi)}；交叉验证：{rule2(gci, wci, wdci)}")
    # 预测 3：r
    res, p3 = [], True
    for o in DP4:
        a_, b_ = mean(pr(W[10], o)), mean(pr(W[5], o))
        p3 &= b_ > a_
        res.append(f"{olab(o)} {a_:.2f} → {b_:.2f}")
    R.row("3. 四种 DP 配置的 r：t = 5 时都比 t = 10 高", "约 85%", "；".join(res), p3)
    ok_ = ("dp_warm10_keep", "interleave", 0.15)
    rk = mean(pr(W[5], ok_))
    R.row("3. DP 10 步保留 ε interleave η 0.15 的 r ≥ 0.65", "约 55%", f"{rk:.2f}（t = 10 时 {mean(pr(W[10], ok_)):.2f}）",
          rk >= 0.65)
    nca_near, kn = r_near(SW[50], CFG50[0])[0], r_near(SW[5], ok_)[0]
    R.row("3. 同上，航点 1–4 上 ≥ 0.38", "约 55%",
          f"{kn:.2f}（t = 10 时 {r_near(SW[10], ok_)[0]:.2f}；NCA {nca_near:.2f}）", kn >= 0.38)
    # 预测 4、5：瞬移
    fl = {(t, m): mean(flips(T[t], m)) for t in WTS5 for m in DPM}
    fn = flips(T[50], "nca_warm")
    R.row("4. 瞬移：t = 5 时两种步数的计划翻转都比 t = 10 少", "约 85%",
          "；".join(f"{NAME[m]} {fl[10, m]:.4f} → {fl[5, m]:.4f}" for m in DPM), all(fl[5, m] < fl[10, m] for m in DPM))
    R.row("4. 都在 0.002–0.012", "约 65%", "，".join(f"{fl[5, m]:.4f}" for m in DPM),
          all(0.002 <= fl[5, m] <= 0.012 for m in DPM))
    R.row("4. 两种步数的均值都不高于 NCA", "约 55%", f"NCA {mean(fn):.4f}；" + "；".join(f"{NAME[m]} {fl[5, m]:.4f}" for m in DPM),
          all(fl[5, m] <= mean(fn) for m in DPM))
    wf = {m: wins(fn, flips(T[5], m)) for m in DPM}
    R.row("4. NCA 仍比两种步数都少、各 ≥ 4/5 个种子", "约 15%",
          f"NCA {mean(fn):.3f}（逐种子 " + "、".join(f"{fn[s]:.3f}" for s in sorted(fn)) + "）；" +
          "；".join(f"{NAME[m]} {fl[5, m]:.3f}（逐种子 " + "、".join(f"{v:.3f}" for _, v in sorted(flips(T[5], m).items())) +
                   f"，NCA 更少 {wf[m][0]}/{wf[m][1]}）" for m in DPM),
          # 给的可能性不到一半，照第 6 条的写法记发生没发生
          ("发生了" if all(wf[m][0] >= 4 for m in DPM) else "没发生") + "（给的可能性约 15%）")
    pv = {(m, sc): 100 * mean(by_seed(T[5], "success", method=m, scene=sc, guide="post", eta=0.1)) for m in DPM for sc in SC4}
    k = min(pv, key=pv.get)
    R.row("5. 瞬移、post 0.1：t = 5 时两种步数在四个场景都 ≥ 98.5%", "约 60%", f"最低 {pv[k]:.1f}%（{NAME[k[0]]}，{k[1]}）",
          min(pv.values()) >= 98.5)
    i10, i5 = (100 * mean(by_seed(T[t], "success", method="dp_warm10", scene="random4", guide="interleave", eta=0.3))
               for t in (10, 5))
    R.row("5. 瞬移：DP 10 步 interleave 0.3 在 random4 上比 t = 10 时低", "约 65%", f"{i10:.1f}% → {i5:.1f}%", i5 < i10)
    # 预测 6：超时
    res, n_hi = [], 0
    for lab, mi, mp in (("3 步", "dp_warm_keep", "dp_warm"), ("10 步", "dp_warm10_keep", "dp_warm10")):
        o, d = pick(EA, [x for x in wt_opts(5) if base(x)[0] in (mi, mp)])
        to = 100 * mean(by_seed(EA, "timeout", method=o[0], scene="random4", guide=o[1], eta=o[2]))
        n_hi += to >= 2
        res.append(f"DP {lab}：{tlab(o)}，成功 {100 * mean(d):.1f}%，超时 {to:.1f}%")
    tmax = max((100 * mean(by_seed(W5, "timeout", method=o[0], scene="random4", guide=o[1], eta=o[2])), o) for o in WT_CONF)
    res.append(f"t = 5 的 16 个配置里超时最多 {tmax[0]:.1f}%（{olab(tmax[1])}）")
    R.row("6. 少加噪的代价：t = 5 时 DP 两种步数各自最好的配置里有一个超时 ≥ 2%", "约 30%", "；".join(res),
          ("发生了" if n_hi else "没发生") + "（给的可能性约 30%）")

    # 预测 7–9：DP 在 t = 5 上最好的配置对 NCA 最好的配置
    def two(key, o):
        return (by_seed(EA, key, method=oa[0], scene="random4", guide=oa[1], eta=oa[2]),
                by_seed(EA, key, method=o[0], scene="random4", guide=o[1], eta=o[2]))

    res, ok7 = [], True
    for key, lab, sc in (("cmd_kink_x100", "航点拐折", 1.0), ("exec_kink_x100", "执行拐折", 1.0),
                         ("track_max", "最大跟踪误差（cm）", 100.0)):
        dn, dd = two(key, o5)
        w_ = sum(dd[s] < dn[s] for s in dn if s in dd)
        ok7 &= w_ >= 4
        res.append(f"{lab} {sc * mean(dd):.1f} 对 NCA {sc * mean(dn):.1f}（DP 更低 {w_}/5）")
    R.row("7. 路径：DP 在 t = 5 上最好的配置，航点拐折、执行拐折、最大跟踪误差都比 NCA 低，各 ≥ 4/5 个种子", "约 80%",
          "；".join(res), ok7)
    dn, dd = two("pass_flips", o5)
    w8 = sum(dd[s] < dn[s] for s in dn if s in dd)
    R.row("8. 一致性：IR-SIM 的绕行侧改变 DP 比 NCA 少，≥ 4/5 个种子", "约 45%",
          f"NCA {mean(dn):.3f} 对 DP {mean(dd):.3f}（DP 更少 {w8}/5）", w8 >= 4)
    gmin = random4_gaps()
    if gmin is not None:
        hn = by_gap(sel(EA, method=oa[0], scene="random4", guide=oa[1], eta=oa[2]), gmin)[0]
        hd = by_gap(sel(EA, method=o5[0], scene="random4", guide=o5[1], eta=o5[2]), gmin)[0]
        R.row("9. 最窄的缝（< 0.3 m）：DP 在 t = 5 上最好的配置不低于 NCA", "约 55%",
              f"DP {100 * hd[0] / hd[1]:.1f}% 对 NCA {100 * hn[0] / hn[1]:.1f}%（{int(hn[1])} 个回合）",
              hd[0] / hd[1] >= hn[0] / hn[1])
    # NCA 最好的对 DP 在 t = 10、5 上 interleave、post 各自最好的配置（不是预测）
    cmp_ = [pick(EA, [o for o in wt_opts(t) if o[1] == kk])[0] for t in (10, 5) for kk in ("interleave", "post")]
    keys = (("success", 100.0, ".1f"), ("cmd_kink_x100", 1.0, ".1f"), ("exec_kink_x100", 1.0, ".1f"),
            ("track_max", 100.0, ".1f"), ("rms_jerk", 1.0, ".1f"), ("pass_flips", 1.0, ".3f"), ("timeout", 100.0, ".1f"))
    R.L += ["", f"NCA 最好的配置（{olab(oa)}）对 DP 在 t = 10、5 上 interleave、post 各自最好的配置（种子均值；括号里是 NCA 更低的"
            "种子数，成功率一栏是 NCA 更高的种子数；拐折、跟踪只在成功回合上算，绕行侧改变和超时是所有回合的均值；不是预测）：", "",
            "| DP 的配置 | 成功率（%） | 航点拐折 | 执行拐折 | 最大跟踪误差（cm） | RMS 加加速度 | 绕行侧改变 | 超时（%） |",
            "|---|---|---|---|---|---|---|---|"]
    for o in cmp_:
        cells = []
        for key, sc, f in keys:
            dn, dd = two(key, o)
            w_ = sum((dn[s] > dd[s]) if key == "success" else (dn[s] < dd[s]) for s in dn if s in dd)
            cells.append(f"{sc * mean(dd):{f}}（{w_}/5）")
        R.L.append(f"| {tlab(o)} | " + " | ".join(cells) + " |")
    R.L.append("| NCA（参照） | " + " | ".join(f"{sc * mean(two(key, oa)[0]):{f}}" for key, sc, f in keys) + " |")
    if gmin is not None:
        R.L += ["", "按圆和矩形之间最窄的缝分组的成功率（同上面的配置；括号里是回合数；不是预测）：", "",
                "| 配置 | " + " | ".join(f"缝 {b[0]}" for b in GAP_BINS) + " |", "|---|---|---|---|"]
        for o in [oa] + cmp_:
            hit = by_gap(sel(EA, method=o[0], scene="random4", guide=o[1], eta=o[2]), gmin)
            R.L.append(f"| {'NCA（参照）' if o == oa else tlab(o)} | " +
                       " | ".join(f"{100 * a_ / k_:.1f}%（{int(k_)}）" if k_ else "–" for a_, k_ in hit) + " |")
    R.L.append("")
    R.table = False
    # 决定规则
    tb = t_of(ob)
    act = {"强": "写法不变（规则没想到这种情况）", "弱": "写 NCA 略高，给数字",
           "持平": ("摘要里把加噪到第 10 步和那里的数字换成 t = 5 的" if tb == 5 else f"摘要不变（DP 最好的仍在 t = {tb}）"),
           "DP 略好": f"摘要第三条改写：random4 上 NCA 更高只在 DP 按默认加噪到一半时成立，DP 少加噪到 t = {tb} 以后 DP 略好，给数字",
           "DP 更好": f"摘要第三条改写：random4 上 NCA 更高只在 DP 按默认加噪到一半时成立，DP 少加噪到 t = {tb} 以后 DP 更好，给数字"}
    R.row("决定规则：摘要第三条里 random4 的那句", "NCA 最好的对 DP 在所有 t 上最好的（第 2 条）",
          f"全部回合上挑：{v1}；交叉验证：{v2}；DP 最好的在 t = {tb}", f"{vA}：{act[vA]}")
    nfl, nfl3 = mean(flips(T[50], "nca_warm")), mean(flips(T[50], "nca_warm", SC4[:3]))
    txt = (f"DP 成功率最好的配置在 t = {tb}。NCA {nfl:.4f}（3 个场景 {nfl3:.4f}）；" +
           "；".join(f"{NAME[m]} {mean(flips(T[tb], m)):.4f}（3 个场景 {mean(flips(T[tb], m, SC4[:3])):.4f}，"
                    f"是 NCA 的 {mean(flips(T[tb], m, SC4[:3])) / nfl3:.2f} 倍）" for m in DPM))
    if tb == 10:
        vB = "不变（约 1.7 倍）"
    elif tb == 5:
        vB = ("写 t = 5 时的倍数" if all(wf[m][0] >= 4 for m in DPM) else
              "删掉少加噪以后的倍数，照实写这时 DP 的计划翻转和 NCA 一样少（或更少）")
    else:
        vB = f"最好的 t 是 {tb}：规则没写这种情况"
    R.row("决定规则：计划翻转的倍数", "在 DP 成功率最好的那个 t 上看（t = 5 时要 NCA 比两种步数都少、各 ≥ 4/5 个种子）", txt, vB)
    near5, near10 = r_near(SW[5], base(o5))[0], r_near(SW[10], base(o10))[0]
    up, down = sum(d5[s] > d10[s] for s in d5 if s in d10), sum(d5[s] < d10[s] for s in d5 if s in d10)
    if near5 > near10 and up >= 4:
        vM = "和“修正留得住是主要原因”一致（仍和一致性、平滑度混在一起）"
    elif near5 > near10 and down >= 4:
        vM = "留得越多不一定越好：t 太小时有别的代价，报告里写这个权衡"
    else:
        vM = "没有新证据"
    R.row("决定规则：机制", "DP 在 t = 5 上最好的配置对 t = 10 上最好的：航点 1–4 的 r，成功率逐种子比",
          f"{tlab(o5)}：航点 1–4 的 r {near5:.2f}，成功率 {v5:.1f}；{tlab(o10)}：r {near10:.2f}，成功率 {v10:.1f}；"
          f"t = 5 更高 {up}/5、更低 {down}/5", vM)


# ----------------------------------------------------------------------------- 第 21.15 节：post 加大 margin 的对照

MARGIN_TAGS = ((0.15, "s1_main", "s1_lidar"), (0.25, "s1_main_m05", "s1_lidar_m05"),
               (0.35, "s7_m07", "s7_m07"), (0.45, "s7_m09", "s7_m09"))     # (margin（m）, 解析代价的 tag, LiDAR 的 tag)
MG_ETA = {"interleave": 0.3, "post": 0.1}                                  # 同第 21.4、21.6 节
N_S7 = {"s7_m07": 240, "s7_m09": 120}                                      # 跑完时的评估次数（runs/irsim/run_s7.sh）


def margin_rows():
    """{margin（m）: (解析代价的结果, LiDAR σ = 10 cm 的结果)}。"""
    return {m: ([r for r in load(ta) if r.get("cost", "analytic") == "analytic"],
                [r for r in load(tl) if r.get("cost") == "lidar10"]) for m, ta, tl in MARGIN_TAGS}


def mg_seed(rows, guide, scenes=SCENES, key="success"):
    """{种子: 指标 × 100}：每个种子取 场景 × 三种生成器 的平均（主比较是 left、random2、big × 三种生成器）；缺组合的种子不算。"""
    per = {}
    for sc in scenes:
        for m in NAME:
            for s, v in by_seed(rows, key, method=m, scene=sc, guide=guide, eta=MG_ETA[guide]).items():
                per.setdefault(s, []).append(100 * v)
    return {s: float(np.mean(v)) for s, v in per.items() if len(v) == len(scenes) * len(NAME)}


def check_margin(R):
    """第 21.15 节：post 加大 margin（0.35、0.45 m）能不能追上 margin 0.25 m 的 interleave（LiDAR σ = 10 cm）。
    预测和决定规则是跑之前写的；主比较是 left、random2、big × 三种生成器的平均，random4 另报。"""
    R.head("第 21.15 节：post 加大 margin 的对照（LiDAR σ = 10 cm）")
    if any(len(load(t)) < n for t, n in N_S7.items()):
        R.note("还没有结果（或还没跑完）。")
        return
    M = margin_rows()

    def f(v, nd=1):
        return f"{v:.{nd}f}" if np.isfinite(v) else "–"

    R.note("三种生成器（NCA 再生、DP 热启动 3 步、10 步，DP 加噪到 t = 50）的平均，单位 %（最小间隙是 cm）；interleave η 0.3，"
           "post η 0.1。“掉” = 解析代价 − σ = 10 cm。超时只看解析代价；碰撞、成功回合的最小间隙（机器人边缘到真实障碍表面）"
           "和间隙 < 5 cm 的成功回合只看 σ = 10 cm。margin 0.15、0.25 m 是第 21.4、21.6、21.8 节的结果，0.35、0.45 m 是这一节"
           "跑的（interleave 只跑到 0.35 m）。")
    for title, scenes in (("left、random2、big（主比较）", SCENES), ("random4", ("random4",))):
        R.L += ["", title + "：", "",
                "| 放法 | margin | 解析代价 | σ = 10 cm | 掉 | σ = 10 cm 逐种子 | 超时（解析） | 碰撞（σ 10） | 最小间隙（σ 10） "
                "| 间隙 < 5 cm（σ 10） |", "|---|---|---|---|---|---|---|---|---|---|"]
        for g in ("interleave", "post"):
            for m in sorted(M):
                A, L = M[m]
                a, l = mg_seed(A, g, scenes), mg_seed(L, g, scenes)
                if not a or not l:
                    continue

                def c(rows, k):
                    return mean(mg_seed(rows, g, scenes, k))

                R.L.append(f"| {g} | {m:.2f} m | {mean(a):.1f} | {mean(l):.1f} | {mean(a) - mean(l):.1f} | "
                           + " / ".join(f"{l[s]:.1f}" for s in sorted(l)) + f" | {f(c(A, 'timeout'), 2)} | "
                           f"{f(c(L, 'collision'))} | {f(c(L, 'clear_min'))} | {f(c(L, 'near_miss'))} |")
    R.L += ["", "逐场景（%，NCA 再生 / DP 3 步 / DP 10 步；箭头左边是解析代价，右边是 σ = 10 cm）：", "",
            "| 场景 | 放法 | margin 0.25 m | 0.35 m | 0.45 m |", "|---|---|---|---|---|"]
    for sc in FIG_SCENES:
        for g in ("interleave", "post"):
            cells = []
            for m in (0.25, 0.35, 0.45):
                v = [[100 * mean(by_seed(rows, "success", method=me, scene=sc, guide=g, eta=MG_ETA[g])) for me in NAME]
                     for rows in M[m]]
                cells.append(" / ".join(f"{x:.1f}" for x in v[0]) + " → " + " / ".join(f"{x:.1f}" for x in v[1])
                             if np.isfinite(v).all() else "–")
            R.L.append(f"| {sc} | {g} | " + " | ".join(cells) + " |")
    R.L.append("")
    R.table = False

    I25a, I25l = mg_seed(M[0.25][0], "interleave"), mg_seed(M[0.25][1], "interleave")
    I35a, I35l = mg_seed(M[0.35][0], "interleave"), mg_seed(M[0.35][1], "interleave")
    Pa = {m: mg_seed(M[m][0], "post") for m in (0.25, 0.35, 0.45)}
    Pl = {m: mg_seed(M[m][1], "post") for m in (0.25, 0.35, 0.45)}
    B, BA = mean(I25l), mean(I25a)                       # 基准：interleave、margin 0.25 m（87.9%、96.6%）

    def got(ok, p):                                      # 给的可能性不过一半的预测，记发生没发生（同第 21.14 节）
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    # 决定规则（跑之前定的），预测 3 要用
    ok = [m for m in (0.35, 0.45) if mean(Pl[m]) >= B - 1 and mean(Pa[m]) >= BA - 1]
    low45 = sum(Pl[0.45][s] < I25l[s] for s in I25l if s in Pl[0.45])
    if ok:
        v = "间隙能解释"
        n_ge = sum(Pl[ok[0]][s] >= I25l[s] for s in I25l if s in Pl[ok[0]])
        res = (f"post {ok[0]:.2f} m：σ = 10 cm {mean(Pl[ok[0]]):.1f}%，解析代价 {mean(Pa[ok[0]]):.1f}%，两条都够；"
               f"σ = 10 cm 不低于基准的种子 {n_ge}/5")
    else:
        v = "放在哪本身重要" if mean(Pl[0.45]) <= B - 3 and low45 >= 4 else "部分"
        res = ("两个 margin 都不够：" + "；".join(f"{m:.2f} m 时 σ = 10 cm {mean(Pl[m]):.1f}%、解析代价 {mean(Pa[m]):.1f}%"
                                            for m in (0.35, 0.45))
               + f"；0.45 m 比基准低 {B - mean(Pl[0.45]):.1f} 个点，更低的种子 {low45}/5")
    R.row("1. 解析代价，post 0.35 m", "≥ 96%（约 75%）", f"{mean(Pa[0.35]):.1f}%", mean(Pa[0.35]) >= 96)
    R.row("1. 解析代价，post 0.45 m", f"≥ {BA - 1:.1f}%（基准减 1 个点，约 55%）", f"{mean(Pa[0.45]):.1f}%",
          mean(Pa[0.45]) >= BA - 1)
    R.row("2. σ = 10 cm，post 0.35 m", "80–90%（约 65%）", f"{mean(Pl[0.35]):.1f}%", 80 <= mean(Pl[0.35]) <= 90)
    R.row("2. σ = 10 cm，post 0.45 m", "86–95%（约 60%）", f"{mean(Pl[0.45]):.1f}%", 86 <= mean(Pl[0.45]) <= 95)
    pv = {"间隙能解释": 60, "部分": 25, "放在哪本身重要": 15}
    R.row("3. 主比较的判定", "“间隙能解释”约 60%，“部分”约 25%，“放在哪本身重要”约 15%", f"“{v}”",
          True if v == "间隙能解释" else f"错（给“{v}”的可能性约 {pv[v]}%）")
    dp = {s: Pa[0.35][s] - Pl[0.35][s] for s in Pl[0.35] if s in Pa[0.35]}
    di = {s: I35a[s] - I35l[s] for s in I35l if s in I35a}
    n4 = sum(dp[s] > di[s] for s in dp if s in di)
    R.row("4. margin 0.35 m 时 σ = 10 cm 比解析代价低：post 比 interleave 多", "≥ 4/5 个种子（约 80%）",
          f"post 低 {mean(dp):.1f}，interleave 低 {mean(di):.1f} 个点；post 低得多 {n4}/5", n4 >= 4)
    R.row("5. interleave 0.35 m，解析代价", "≥ 95%（约 65%）", f"{mean(I35a):.1f}%", mean(I35a) >= 95)
    R.row("5. interleave 0.35 m，σ = 10 cm 比解析代价低", "≤ 4 个点（约 55%）", f"{mean(di):.1f} 个点", mean(di) <= 4)
    r4 = ("random4",)
    ra = {m: mean(mg_seed(M[m][0], "post", r4)) for m in (0.25, 0.45)}
    rl = {m: mean(mg_seed(M[m][1], "post", r4)) for m in (0.25, 0.45)}
    R.row("6. random4，post 的解析代价：0.45 m 比 0.25 m 低", "≥ 5 个点",
          f"{ra[0.25]:.1f}% → {ra[0.45]:.1f}%（低 {ra[0.25] - ra[0.45]:.1f}）", got(ra[0.25] - ra[0.45] >= 5, 50))
    R.row("6. random4，post 的 σ = 10 cm：0.45 m 比 0.25 m 高", "约 65%", f"{rl[0.25]:.1f}% → {rl[0.45]:.1f}%",
          rl[0.45] > rl[0.25])
    to = mean(mg_seed(M[0.45][0], "post", key="timeout"))
    R.row("7. 超时：post 0.45 m，解析代价", "≥ 1%", f"{to:.2f}%", got(to >= 1, 40))
    R.row("决定规则：摘要第二条", f"基准 interleave 0.25 m：σ = 10 cm {B:.1f}%，解析代价 {BA:.1f}%；post 要 σ = 10 cm "
          f"≥ {B - 1:.1f}% 而且解析代价 ≥ {BA - 1:.1f}%", res, v)


# ----------------------------------------------------------------------------- 第 21.16 节：少加噪的 DP 在别的条件下；去掉修正

S8_COND = (("移动障碍", "moving", "analytic", "s8_mov_m05", "s8_mov_wt5_m05", WT_P),       # (名字, 场景, 代价,
           ("random4，σ = 10 cm", "random4", "lidar10", "s8_lid_m05", "s8_lid_wt5_m05", WT_P),   #  NCA 和 DP t = 50 的 tag,
           ("left", "left", "analytic", "s5_eta_m05_left", "s8_wt5_m05", ETA_P),                #  DP t = 5 的 tag,
           ("big", "big", "analytic", "s5_eta_m05_big", "s8_wt5_m05", ETA_P),                   #  post 的 η)
           ("random2", "random2", "analytic", "s5_eta_m05_random2", "s8_wt5_m05", ETA_P))
S8_REF = ("random4，解析代价（参照）", "random4", "analytic", "s4_eta_m05", "s6_wt5_m05", WT_P)
S8_N = {"s8_check": 1, "s8_drop_m05": 80, "s8_drop_wt5_m05": 40, "s8_mov_m05": 90, "s8_mov_wt5_m05": 45,
        "s8_lid_m05": 80, "s8_lid_wt5_m05": 40, "s8_wt5_m05": 165}
S8_SFX = {"": "", "t5": "，t = 5", "p": "，去掉修正", "t5p": "，t = 5，去掉修正"}
S8_DROP = (("NCA interleave", "nca_warm", "interleave", 0.15, WT_I),       # (名字, carry = real 的方法名, 放法,
           ("NCA post", "nca_warm", "post", 0.05, WT_P),                   #  跑之前定的 η, η 网格)
           ("DP t = 50 interleave", "dp_warm10_keep", "interleave", 0.15, WT_I),
           ("DP t = 50 post", "dp_warm10", "post", 0.05, WT_P),
           ("DP t = 5 interleave", "dp_warm10_keep@t5", "interleave", 0.1, WT_I),
           ("DP t = 5 post", "dp_warm10@t5", "post", 0.05, WT_P))
A_LAB = {"强": "t = 5 更差（强）", "弱": "t = 5 更差（弱）", "持平": "持平", "DP 略好": "t = 5 更好（弱）",
         "DP 更好": "t = 5 更好（强）"}
N_LAB = {"强": "NCA 更高（强）", "弱": "NCA 更高（弱）", "持平": "持平", "DP 略好": "DP 更高（弱）",
         "DP 更好": "DP 更高（强）"}
B_LAB = {"强": "去掉以后低（强）", "弱": "去掉以后低（弱）", "持平": "持平", "DP 略好": "去掉以后高（弱）",
         "DP 更好": "去掉以后高（强）"}


def s8_rows(tag, sfx="", scene=None, cost=None):
    """tag 的结果，方法名加上 @sfx（好和别的 tag 的放在一起挑）；给了 scene、cost 就只留这个场景、这种代价（不引导的都留）。"""
    return [dict(r, method=r["method"] + (f"@{sfx}" if sfx else "")) for r in load(tag)
            if (scene is None or r["scene"] == scene) and (cost is None or r["cost"] == cost or r["guide"] == "none")]


def plain_of(m):
    """carry = real 的方法名 → 去掉修正的（t = 50 的加 @p，t = 5 的 @t5 换成 @t5p）。"""
    b, _, sfx = m.partition("@")
    return f"{b}@{sfx}p" if sfx else f"{b}@p"


def s8lab(o):
    b, _, sfx = o[0].partition("@")
    return olab((b, o[1], o[2])) + S8_SFX[sfx]


def short(o):
    return f"{o[1]} {o[2]:g}"


def s8_opts(kind, post, sfx="", inter=WT_I):
    """kind = "nca"：NCA 再生；"dp"：DP 10 步（interleave 保留 ε，post 原来的实现）。interleave 的 η 是 inter（默认 WT_I，
    第 21.17 节 σ = 10 cm 上补到 WT_I2），post 的是 post。"""
    a = f"@{sfx}" if sfx else ""
    mi, mp = ("nca_warm", "nca_warm") if kind == "nca" else ("dp_warm10_keep", "dp_warm10")
    return [(mi + a, "interleave", e) for e in inter] + [(mp + a, "post", e) for e in post]


def s8_cmp(E, fa, fb, scene):
    """两族选项各挑最好的（全部回合上挑，以及二折交叉验证），a − b 逐种子比。判定用 rule2 的标签（a 更高是“强”“弱”），
    取两种挑法里弱的那个（同第 21.13 节）。"""
    (oa, da), (ob, db) = pick(E, fa, scene=scene), pick(E, fb, scene=scene)
    (ca, pa), (cb, pb) = cv_pick(E, fa, scene), cv_pick(E, fb, scene)
    g, wa, n = seed_gap(da, db)
    gc, wac, _ = seed_gap(ca, cb)
    wb, wbc = seed_gap(db, da)[1], seed_gap(cb, ca)[1]
    v1, v2 = rule2(g, wa, wb), rule2(gc, wac, wbc)
    return dict(oa=oa, da=da, ob=ob, db=db, g=g, wa=wa, wb=wb, n=n, gc=gc, wac=wac, wbc=wbc, pa=pa, pb=pb,
                v1=v1, v2=v2, v=weaker(v1, v2))


def s8_txt(c, la, lb, LAB):
    """s8_cmp 的结果写成一句（la、lb 是两边的名字）。"""
    return (f"{la} {100 * mean(c['da']):.1f}（{s8lab(c['oa'])}）对 {lb} {100 * mean(c['db']):.1f}（{s8lab(c['ob'])}）："
            f"{c['g']:+.1f} 个点，{la} 更高 {c['wa']}/{c['n']}、{lb} 更高 {c['wb']}/{c['n']}（逐种子 " +
            "、".join(f"{100 * (c['da'][s] - c['db'][s]):+.1f}" for s in sorted(c["da"]) if s in c["db"]) +
            f"）；交叉验证 {c['gc']:+.1f}，{c['wac']}/{c['n']}、{c['wbc']}/{c['n']}（两半挑中 {la}："
            f"{short(c['pa'][0])}、{short(c['pa'][1])}；{lb}：{short(c['pb'][0])}、{short(c['pb'][1])}）；"
            f"判定 {LAB[c['v']]}（全部回合上挑 {LAB[c['v1']]}，交叉验证 {LAB[c['v2']]}）")


def s8_cell(E, o, sc):
    d = opt_success(E, o, scene=sc)
    return f"{100 * mean(d):.1f}" if len(d) == 5 else "–"


def s8_all():
    """第 21.16 节要比的全部结果：A 每个条件的三组比较，B 六种配置去掉修正前后。check_s8 和 plot_s8 都用。"""
    CA = {}
    for name, sc, cost, t50, t5, post in S8_COND + (S8_REF,):
        E = s8_rows(t50, "", sc, cost) + s8_rows(t5, "t5", sc, cost)
        CA[name] = dict(E=E, sc=sc, post=post,
                        d=s8_cmp(E, s8_opts("dp", post), s8_opts("dp", post, "t5"), sc),      # DP t = 50 − DP t = 5
                        n5=s8_cmp(E, s8_opts("nca", post), s8_opts("dp", post, "t5"), sc),    # NCA − DP t = 5
                        n50=s8_cmp(E, s8_opts("nca", post), s8_opts("dp", post), sc))        # NCA − DP t = 50
    EB = (s8_rows("s4_eta_m05", "", "random4") + s8_rows("s6_wt5_m05", "t5", "random4") +
          s8_rows("s8_drop_m05", "p", "random4") + s8_rows("s8_drop_wt5_m05", "t5p", "random4"))
    P50 = load("s6_probe_m05")
    CB = {}
    for name, m, g, e0, grid in S8_DROP:
        pm = plain_of(m)
        kw = dict(scene="random4", guide=g, eta=e0)
        dr, dp_ = opt_success(EB, (m, g, e0)), opt_success(EB, (pm, g, e0))
        gap, wr, n = seed_gap(dr, dp_)
        wp = seed_gap(dp_, dr)[1]
        CB[name] = dict(m=m, pm=pm, guide=g, e0=e0, dr=dr, dp=dp_, g=gap, wr=wr, wp=wp, n=n, v=rule2(gap, wr, wp),
                        ab=paired_rows(sel(EB, method=m, **kw), sel(EB, method=pm, **kw)),
                        rr=mean(by_seed(EB if "@" in m else P50, "probe_r1", method=m, **kw)),
                        rp=mean(by_seed(EB, "probe_r1", method=pm, **kw)),
                        fr=by_seed(EB, "pass_flips", method=m, **kw), fp=by_seed(EB, "pass_flips", method=pm, **kw),
                        best=s8_cmp(EB, [(m, g, e) for e in grid], [(pm, g, e) for e in grid], "random4"))
    return CA, CB, EB


def check_s8(R):
    """第 21.16 节：A 少加噪（t = 5）的 DP 在移动障碍、LiDAR σ = 10 cm、left、big、random2 上；B 去掉修正的因果检验
    （--stage probe --carry plain，random4）。预测和决定规则是跑之前写的。"""
    R.head("第 21.16 节：少加噪的 DP 在别的条件下；去掉修正的因果检验（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in S8_N}
    if any(got_n[t] < S8_N[t] for t in S8_N):
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{S8_N[t]}" for t in S8_N) + "。")
        return

    def got(ok, p):                                      # 给的可能性不过一半的预测，记发生没发生（同第 21.14 节）
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    # 核对
    bad, n_dup = [], 0
    for t in S8_N:
        rows = load(t)
        n_dup += len(rows) - len({job_key(r) for r in rows})
        for r in rows:
            want = (0.05, 5 if "wt5" in t else 50, "plain" if "drop" in t else "real", "drop" in t or t == "s8_check",
                    "lidar10" if "lid" in t else "analytic")
            have = (r.get("margin"), r.get("warm_t", 50), r.get("carry", "real"), bool(r.get("probe", False)), r["cost"])
            if have != want or "episodes" not in r:
                bad.append((t,) + job_key(r))
    R.row("核对：评估次数和设置", "8 组共 541 次评估；margin 0.05，t、carry、探针、代价都对，逐回合结果都存了，没有重复",
          "，".join(f"`{t}` {got_n[t]}" for t in S8_N) + f"；设置不对的 {len(bad)} 项" + (f"（{bad[:3]}）" if bad else "") +
          f"，重复的 {n_dup} 项", not bad and n_dup == 0)
    ref = {job_key(r): r for r in load("s6_probe_m05")}
    ok_c, txt_c = False, "`s6_probe_m05` 里没有同样的评估"
    for r in load("s8_check"):
        o = ref.get(job_key(r))
        if o is not None:
            diff = sorted(k for k in set(r) | set(o) if k not in TIME_KEYS and r.get(k) != o.get(k))
            ok_c = not diff
            txt_c = (f"{s8lab((r['method'], r['guide'], r['eta']))}，种子 {r['seed']}，{len(r['episodes'])} 个回合：" +
                     ("逐回合结果和汇总（含探针的量）都相同" if ok_c else f"不同的键 {diff}"))
    R.row("核对：默认的 carry = real 没变", "`s8_check` 和 `s6_probe_m05` 里同样的评估逐回合相同", txt_c, ok_c)
    keys = ("success", "collision", "timeout", "side_flips", "pass_flips", "cmd_kink_x100", "exec_kink_x100", "clear_min",
            "t_goal")
    s2, mv = load("s2_main"), load("s8_mov_m05")
    res, ok3 = [], True
    for m in ("nca_warm", "dp_warm10"):
        a_ = {r["seed"]: r for r in sel(mv, method=m, scene="moving", guide="none")}
        b_ = {r["seed"]: r for r in sel(s2, method=m, scene="moving", guide="none")}
        same = [s for s in a_ if s in b_ and all(a_[s].get(k) == b_[s].get(k) for k in keys if k in b_[s])]
        ok3 &= len(same) == 5
        res.append(f"{NAME[m]} 相同 {len(same)}/5（成功率 {100 * mean({s: x['success'] for s, x in a_.items()}):.1f}%）")
    R.row("核对：移动障碍的不引导和 `s2_main` 相同", "不引导时 margin 用不上，逐种子的指标应相同", "；".join(res), ok3)
    R.L.append("")
    R.table = False
    CA, CB, EB = s8_all()
    names = [c[0] for c in S8_COND] + [S8_REF[0]]
    # A 的表
    R.L += ["", "A. 各自最好的配置（%，5 个种子的均值；DP 是 10 步，interleave 保留 ε；η 在上面的网格里挑；“t = 5 − t = 50”"
            "后面是 t = 5 更高 / 更低的种子数，“NCA − DP t = 5”后面是 NCA 更高 / 更低的种子数；判定取全部回合上挑和交叉验证里弱的"
            "那个；最后一行是第 21.10、21.14 节的数，不在判定里）：", "",
            "| 条件 | NCA | DP t = 50 | DP t = 5 | t = 5 − t = 50 | 判定 | NCA − DP t = 5 | 判定 |",
            "|---|---|---|---|---|---|---|---|"]
    for name in names:
        d, n5 = CA[name]["d"], CA[name]["n5"]
        R.L.append(f"| {name} | {100 * mean(n5['da']):.1f}（{short(n5['oa'])}） | {100 * mean(d['da']):.1f}（{short(d['oa'])}） | "
                   f"{100 * mean(d['db']):.1f}（{short(d['ob'])}） | {-d['g']:+.1f}（{d['wb']}/{d['wa']}） | {A_LAB[d['v']]} | "
                   f"{n5['g']:+.1f}（{n5['wa']}/{n5['wb']}） | {N_LAB[n5['v']]} |")
    for g, grid in (("interleave", WT_I), ("post", ETA_P)):
        R.L += ["", f"A. {g} 的成功率随 η（%，5 个种子的均值；– = 没跑）：", "",
                "| 条件 | 方法 | " + " | ".join(f"η {e:g}" for e in grid) + " |", "|---|---|" + "---|" * len(grid)]
        dm = "dp_warm10_keep" if g == "interleave" else "dp_warm10"
        for name in names:
            E, sc = CA[name]["E"], CA[name]["sc"]
            for lab, m in (("NCA", "nca_warm"), ("DP t = 50", dm), ("DP t = 5", dm + "@t5")):
                R.L.append(f"| {name} | {lab} | " + " | ".join(s8_cell(E, (m, g, e), sc) for e in grid) + " |")
    R.L += ["", "不引导（%；LiDAR 的不引导和解析代价的一样，没重跑；random4 的见第 21.10、21.14 节）：", "",
            "| 条件 | NCA | DP t = 50 | DP t = 5 |", "|---|---|---|---|"]
    for name in ("移动障碍", "left", "big", "random2"):
        E, sc = CA[name]["E"], CA[name]["sc"]
        R.L.append(f"| {name} | " + " | ".join(s8_cell(E, (m, "none", 0.0), sc)
                                               for m in ("nca_warm", "dp_warm10", "dp_warm10@t5")) + " |")
    # B 的表
    R.L += ["", "B. 去掉修正（random4，解析代价；跑之前定的 η 上逐种子、逐回合配对。“差”= carry = real − 去掉修正，后面是 real "
            "更高 / 更低的种子数；“逐回合”是只有 real 成功 / 只有去掉以后成功的回合数，p 是把种子混在一起的符号检验，只作参考；"
            "r 是探针量的留下的比例（real 的 t = 50 来自 `s6_probe_m05`）；绕行侧改变是每个回合的均值）：", "",
            "| 配置 | carry = real | 去掉修正 | 差 | 判定 | 逐回合 | r：real → 去掉 | 绕行侧改变：real → 去掉 |",
            "|---|---|---|---|---|---|---|---|"]
    for name, *_ in S8_DROP:
        c = CB[name]
        R.L.append(f"| {name}，η {c['e0']:g} | {100 * mean(c['dr']):.1f} | {100 * mean(c['dp']):.1f} | "
                   f"{c['g']:+.1f}（{c['wr']}/{c['wp']}） | {B_LAB[c['v']]} | {c['ab'][0]} / {c['ab'][1]}（p = {c['ab'][2]:.2g}） | "
                   f"{c['rr']:.2f} → {c['rp']:.2f} | {mean(c['fr']):.3f} → {mean(c['fp']):.3f} |")
    for g, grid in (("interleave", WT_I), ("post", WT_P)):
        R.L += ["", f"B. {g} 的成功率随 η（%，5 个种子的均值）：", "",
                "| 配置 | " + " | ".join(f"η {e:g}" for e in grid) + " |", "|---|" + "---|" * len(grid)]
        for name, m, g_, _, _ in S8_DROP:
            if g_ == g:
                for lab, mm in (("carry = real", m), ("去掉修正", plain_of(m))):
                    R.L.append(f"| {name}，{lab} | " + " | ".join(s8_cell(EB, (mm, g, e), "random4") for e in grid) + " |")
    R.L += ["", "B. 换 η 补救：各自在 η 网格里最好的（“差”后面是 real 更高 / 更低的种子数；判定取全部回合上挑和交叉验证里弱的那个，"
            "括号里依次是两种挑法的判定）：", "",
            "| 配置 | carry = real 最好的 | 去掉修正最好的 | 差 | 判定 |", "|---|---|---|---|---|"]
    for name, *_ in S8_DROP:
        b = CB[name]["best"]
        R.L.append(f"| {name} | {100 * mean(b['da']):.1f}（η {b['oa'][2]:g}） | {100 * mean(b['db']):.1f}（η {b['ob'][2]:g}） | "
                   f"{b['g']:+.1f}（{b['wa']}/{b['wb']}） | {B_LAB[b['v']]}（{B_LAB[b['v1']]} / {B_LAB[b['v2']]}） |")
    R.L.append("")
    R.table = False
    # 预测 1–5（A）
    mv_, li_ = CA["移动障碍"], CA["random4，σ = 10 cm"]
    v_ = 100 * mean(mv_["n5"]["da"])
    R.row("1. 移动障碍：NCA 最好的在 64–78%", "约 65%", f"{v_:.2f}（{s8lab(mv_['n5']['oa'])}）", 64 <= v_ <= 78)
    c = mv_["n50"]
    R.row("1. 移动障碍：NCA 最好的对 DP t = 50 最好的，NCA ≥ 4/5 个种子更高", "约 55%", s8_txt(c, "NCA", "DP t = 50", N_LAB),
          c["v"] in ("强", "弱"))
    c = mv_["d"]
    R.row("1. 移动障碍：DP t = 5 对 t = 50（最好的对最好的）", "持平约 55%，t = 5 更好约 30%，t = 5 更差约 15%",
          s8_txt(c, "t = 50", "t = 5", A_LAB), A_LAB[c["v"]])
    c = mv_["n5"]
    R.row("1. 移动障碍：NCA 对 DP t = 5 持平", "约 55%", s8_txt(c, "NCA", "DP t = 5", N_LAB), c["v"] == "持平")
    v_ = 100 * mean(li_["n5"]["da"])
    R.row("2. σ = 10 cm：NCA 最好的 ≥ 74%", "约 70%", f"{v_:.2f}（{s8lab(li_['n5']['oa'])}）", v_ >= 74)
    v_ = 100 * mean(li_["d"]["da"])
    R.row("2. σ = 10 cm：DP t = 50 最好的 ≤ 65%", "约 65%", f"{v_:.2f}（{s8lab(li_['d']['oa'])}）", v_ <= 65)
    c = li_["d"]
    R.row("2. σ = 10 cm：DP t = 5 比 t = 50 更好（强）", "约 70%", s8_txt(c, "t = 50", "t = 5", A_LAB), c["v"] == "DP 更好")
    R.row("2. σ = 10 cm：t = 5 更差（强或弱）", "约 10%", A_LAB[c["v"]], got(c["v"] in ("强", "弱"), 10))
    c = li_["n5"]
    R.row("2. σ = 10 cm：NCA 对 DP t = 5", "持平约 45%，DP ≥ 4/5 个种子更高约 30%，NCA ≥ 4/5 个种子更高约 25%",
          s8_txt(c, "NCA", "DP t = 5", N_LAB), N_LAB[c["v"]])
    for sc in ("left", "big"):
        c = CA[sc]["d"]
        R.row(f"3. {sc}：DP t = 5 最好的和 t = 50 最好的差 < 1 个点", "约 70%", s8_txt(c, "t = 50", "t = 5", A_LAB),
              abs(c["g"]) < 1)
    c = CA["big"]["d"]
    to = 100 * mean(by_seed(CA["big"]["E"], "timeout", method=c["ob"][0], scene="big", guide=c["ob"][1], eta=c["ob"][2]))
    R.row("3. big：DP t = 5 最好的配置超时 ≥ 1%", "约 30%", f"{to:.2f}%（{s8lab(c['ob'])}）", got(to >= 1, 30))
    c = CA["random2"]["d"]
    R.row("4. random2：DP t = 5 最好的比 t = 50 的高 ≥ 1 个点", "约 50%", s8_txt(c, "t = 50", "t = 5", A_LAB),
          got(-c["g"] >= 1, 50))
    vs = {n: CA[n]["d"]["v"] for n, *_ in S8_COND}
    worse = [n for n, v in vs.items() if v in ("强", "弱")]
    strong = [n for n, v in vs.items() if v == "强"]
    R.row("5. 五个条件里至少有一个 t = 5 更差（强或弱）", "约 30%", "、".join(worse) or "没有", got(bool(worse), 30))
    R.row("5. 其中有“强”", "约 15%", "、".join(strong) or "没有", got(bool(strong), 15))
    # 预测 6–11（B）
    c = CB["NCA interleave"]

    def drop_txt(x):
        return (f"{100 * mean(x['dr']):.1f} → {100 * mean(x['dp']):.1f}：差 {x['g']:+.1f} 个点，real 更高 {x['wr']}/{x['n']}、"
                f"更低 {x['wp']}/{x['n']}")
    R.row("6. NCA interleave η 0.15：掉 ≥ 3 个点而且 ≥ 4/5 个种子", "约 65%", drop_txt(c), c["v"] == "强")
    R.row("6. 去掉修正时在 70–86%", "约 70%", f"{100 * mean(c['dp']):.1f}", 70 <= 100 * mean(c["dp"]) <= 86)
    c5 = CB["DP t = 5 interleave"]
    R.row("7. DP t = 5 interleave η 0.1：掉得“强”", "约 80%", drop_txt(c5), c5["v"] == "强")
    R.row("7. 比 NCA 掉得多", "约 60%", f"{c5['g']:+.1f} 对 NCA {c['g']:+.1f}", c5["g"] > c["g"])
    c50 = CB["DP t = 50 interleave"]
    R.row("8. DP t = 50 interleave η 0.15：不到“强”", "约 60%", drop_txt(c50), c50["v"] != "强")
    for name in ("NCA post", "DP t = 50 post"):
        R.row(f"9. {name} η 0.05：掉 < 3 个点", "约 70%", drop_txt(CB[name]), CB[name]["g"] < 3)
    x = CB["DP t = 5 post"]
    R.row("9. DP t = 5 post η 0.05：掉得“强”", "约 40%", drop_txt(x), got(x["v"] == "强", 40))
    for name, p in (("NCA interleave", 55), ("DP t = 5 interleave", 65)):
        b = CB[name]["best"]
        R.row(f"10. 换 η 补救：{name} 去掉修正时网格里最好的，仍比 real 最好的低 ≥ 3 个点、≥ 4/5 个种子", f"约 {p}%",
              s8_txt(b, "real", "去掉", B_LAB), b["v"] == "强")
    R.row("11. NCA interleave η 0.15：去掉修正时绕行侧改变多 ≥ 50%", "约 55%",
          f"{mean(c['fr']):.3f} → {mean(c['fp']):.3f}（更多的种子 {sum(c['fp'][s] > c['fr'][s] for s in c['fr'])}/5）",
          mean(c["fp"]) >= 1.5 * mean(c["fr"]))
    # 决定规则
    if strong:
        act = ("DP 有一个 NCA 没有的权衡：少加噪留得住修正，但在" + "、".join(strong) + "上更差（" +
               "；".join(f"{n} 低 {CA[n]['d']['g']:.1f} 个点" for n in strong) + "）。摘要第三条加这句，给数字和条件")
    elif worse:
        act = "只有“弱”（" + "、".join(worse) + "）：报告里写，摘要不改"
    else:
        act = "五个条件下都没找到少加噪的代价：摘要第三条写成 DP 要把加噪深度调小，NCA 没有这个旋钮；不说 DP 有权衡"
    R.row("决定规则：A（少加噪的代价）", "逐条件比 DP t = 5 最好的对 DP t = 50 最好的",
          "；".join(f"{n}：{A_LAB[v]}" for n, v in vs.items()), act)
    two = ("移动障碍", "random4，σ = 10 cm")
    ext = [n for n in two if CA[n]["n5"]["v"] == "强"]
    R.row("决定规则：A 另报", "移动障碍、σ = 10 cm 上 NCA 最好的对 DP t = 5 最好的",
          "；".join(f"{n}：{N_LAB[CA[n]['n5']['v']]}（{CA[n]['n5']['g']:+.1f} 个点）" for n in two),
          ("摘要里可以说少加噪以后 NCA 在" + "、".join(ext) + "上仍更高") if ext else "没有 NCA“强”的条件，摘要不加")
    kA, kB = "NCA interleave", "DP t = 5 interleave"
    fx, bs = {k: CB[k]["v"] for k in (kA, kB)}, {k: CB[k]["best"]["v"] for k in (kA, kB)}
    if all(fx[k] == "强" and bs[k] == "强" for k in (kA, kB)):
        vB = (f"成立：执行同样引导过的计划，只是不把修正带进下一次，NCA 低 {CB[kA]['g']:.1f} 个点、DP（t = 5）低 "
              f"{CB[kB]['g']:.1f} 个点；摘要第三条可以写因果的说法")
    elif all(fx[k] not in ("强", "弱") for k in (kA, kB)):
        vB = "不成立：摘要第三条不说“留得住所以成功率高”，只描述两种生成器怎么接着上一段计划"
    else:
        vB = "部分：摘要只写“同样的 η 下”，不说是唯一原因"
    R.row("决定规则：B（去掉修正）", "NCA、DP t = 5 的 interleave：原来的 η 上掉得“强”，而且换 η 也补不回来",
          "；".join(f"{k}：原来的 η 上{B_LAB[fx[k]]}，换 η 后{B_LAB[bs[k]]}" for k in (kA, kB)), vB)
    d50 = CB["DP t = 50 interleave"]["g"]
    posts = ("NCA post", "DP t = 50 post", "DP t = 5 post")
    R.row("决定规则：B 另报", "DP t = 50 interleave 掉得比 NCA 少 ≥ 2 个点（和 r 的顺序一致）；post 的三种都掉 < 3 个点（对照）",
          f"DP t = 50 interleave {d50:+.1f} 对 NCA {CB[kA]['g']:+.1f}；post：" + "，".join(f"{n} {CB[n]['g']:+.1f}" for n in posts),
          ("和 r 的顺序一致" if CB[kA]["g"] - d50 >= 2 else "和 r 的顺序不一致") + "；" +
          ("post 都掉 < 3 个点" if all(CB[n]["g"] < 3 for n in posts) else "post 有掉 ≥ 3 个点的"))


# ----------------------------------------------------------------------------- 第 21.17 节：σ = 10 cm 上 interleave 的 η 补到 0.5

S8B_N = {"s8b_check": 1, "s8b_lid_m05": 20, "s8b_lid_wt5_m05": 10}
WT_I2 = WT_I + (0.4, 0.5)
S8B_M = (("NCA", "nca_warm"), ("DP t = 50", "dp_warm10_keep"), ("DP t = 5", "dp_warm10_keep@t5"))
S8_LID = "random4，σ = 10 cm"


def s8b_lidar():
    """random4、LiDAR σ = 10 cm：第 21.16 节的结果加上第 21.17 节补的 interleave η 0.4、0.5，三组比较在补过的网格上重新挑
    （post 的网格不变）。结构同 s8_all() 里 CA 的一项；没跑完时返回 None。"""
    if any(len(load(t)) < n for t, n in S8B_N.items()):
        return None
    E = (s8_rows("s8_lid_m05", "", "random4", "lidar10") + s8_rows("s8_lid_wt5_m05", "t5", "random4", "lidar10") +
         s8_rows("s8b_lid_m05", "", "random4", "lidar10") + s8_rows("s8b_lid_wt5_m05", "t5", "random4", "lidar10"))

    def o(kind, sfx=""):
        return s8_opts(kind, WT_P, sfx, WT_I2)
    return dict(E=E, sc="random4", post=WT_P, d=s8_cmp(E, o("dp"), o("dp", "t5"), "random4"),
                n5=s8_cmp(E, o("nca"), o("dp", "t5"), "random4"), n50=s8_cmp(E, o("nca"), o("dp"), "random4"))


def check_s8b(R):
    """第 21.17 节：random4、LiDAR σ = 10 cm 上 interleave 的 η 补到 0.4、0.5（第 21.16 节 NCA 和 DP t = 50 最好的配置在
    网格的边上，看过结果后加的；预测和决定规则是跑之前写的）。"""
    R.head("第 21.17 节：LiDAR σ = 10 cm 上 interleave 的 η 补到 0.4、0.5（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in S8B_N}
    if any(got_n[t] < S8B_N[t] for t in S8B_N):
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{S8B_N[t]}" for t in S8B_N) + "。")
        return

    def got(ok, p):
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    # 核对
    bad, n_dup = [], 0
    for t in S8B_N:
        rows = load(t)
        n_dup += len(rows) - len({job_key(r) for r in rows})
        for r in rows:
            want = (0.05, 5 if "wt5" in t else 50, "real", False, "lidar10", "random4", "interleave")
            have = (r.get("margin"), r.get("warm_t", 50), r.get("carry", "real"), bool(r.get("probe", False)), r["cost"],
                    r["scene"], r["guide"])
            etas = (0.3,) if t == "s8b_check" else (0.4, 0.5)
            if have != want or float(r["eta"]) not in etas or "episodes" not in r:
                bad.append((t,) + job_key(r))
    R.row("核对：评估次数和设置", "3 组共 31 次评估；margin 0.05，t、代价、η 都对，逐回合结果都存了，没有重复",
          "，".join(f"`{t}` {got_n[t]}" for t in S8B_N) + f"；设置不对的 {len(bad)} 项" + (f"（{bad[:3]}）" if bad else "") +
          f"，重复的 {n_dup} 项", not bad and n_dup == 0)
    ref = {job_key(r): r for r in load("s8_lid_m05")}
    ok_c, txt_c = False, "`s8_lid_m05` 里没有同样的评估"
    for r in load("s8b_check"):
        o = ref.get(job_key(r))
        if o is not None:
            diff = sorted(k for k in set(r) | set(o) if k not in TIME_KEYS and r.get(k) != o.get(k))
            ok_c = not diff
            txt_c = (f"{s8lab((r['method'], r['guide'], r['eta']))}，σ = 10 cm，种子 {r['seed']}，{len(r['episodes'])} 个回合：" +
                     ("逐回合结果和汇总都相同" if ok_c else f"不同的键 {diff}"))
    R.row("1. 核对：和第 21.16 节相同", "`s8b_check` 和 `s8_lid_m05` 里同样的评估逐回合相同", txt_c, ok_c)
    X, old = s8b_lidar(), s8_all()[0][S8_LID]
    E = X["E"]
    M = {m: {e: 100 * mean(opt_success(E, (m, "interleave", e), scene="random4")) for e in WT_I2} for _, m in S8B_M}
    TO = {(m, e): 100 * mean(by_seed(E, "timeout", method=m, scene="random4", guide="interleave", eta=e))
          for _, m in S8B_M for e in WT_I2}
    R.L += ["", "", "interleave 的成功率随 η（%，5 个种子的均值；η 0.4、0.5 是这次补的；括号里是超时，只列 > 0 的）：", "",
            "| 方法 | " + " | ".join(f"η {e:g}" for e in WT_I2) + " |", "|---|" + "---|" * len(WT_I2)]
    for lab, m in S8B_M:
        R.L.append(f"| {lab} | " + " | ".join(f"{M[m][e]:.1f}" + (f"（{TO[m, e]:.1f}）" if TO[m, e] > 0 else "")
                                             for e in WT_I2) + " |")
    R.L += ["", "逐种子（%，种子 0–4）：", "", "| 方法 | η 0.2 | η 0.3 | η 0.4 | η 0.5 |", "|---|---|---|---|---|"]
    for lab, m in S8B_M:
        R.L.append(f"| {lab} | " + " | ".join(
            "、".join(f"{100 * v:.1f}" for _, v in sorted(opt_success(E, (m, "interleave", e), scene="random4").items()))
            for e in (0.2, 0.3, 0.4, 0.5)) + " |")
    R.L += ["", "各自最好的配置和三组比较：原来的网格（第 21.16 节，interleave η 到 0.3）对补过的网格（到 0.5；post 都是 0.03–0.1）。"
            "差后面是前者更高 / 后者更高的种子数；判定取全部回合上挑和交叉验证里弱的那个，括号里依次是两种挑法的判定：", "",
            "| 比较 | 原来的网格 | 判定 | 补过的网格 | 判定 |", "|---|---|---|---|---|"]
    for key, la, lb, LAB, flip in (("d", "DP t = 5", "DP t = 50", A_LAB, True), ("n5", "NCA", "DP t = 5", N_LAB, False),
                                   ("n50", "NCA", "DP t = 50", N_LAB, False)):
        cells = []
        for c in (old[key], X[key]):
            if flip:                                     # d 里 a 是 t = 50、b 是 t = 5，这里按 t = 5 − t = 50 写
                txt = (f"{la} {100 * mean(c['db']):.1f}（{short(c['ob'])}）对 {lb} {100 * mean(c['da']):.1f}（{short(c['oa'])}）："
                       f"{-c['g']:+.1f}（{c['wb']}/{c['wa']}）；交叉验证 {-c['gc']:+.1f}（{c['wbc']}/{c['wac']}）")
            else:
                txt = (f"{la} {100 * mean(c['da']):.1f}（{short(c['oa'])}）对 {lb} {100 * mean(c['db']):.1f}（{short(c['ob'])}）："
                       f"{c['g']:+.1f}（{c['wa']}/{c['wb']}）；交叉验证 {c['gc']:+.1f}（{c['wac']}/{c['wbc']}）")
            cells += [txt, f"{LAB[c['v']]}（{LAB[c['v1']]} / {LAB[c['v2']]}）"]
        R.L.append(f"| {la} − {lb} | " + " | ".join(cells) + " |")
    R.L.append("")
    R.table = False
    # 预测 2–6
    nca, d50, d5 = M["nca_warm"], M["dp_warm10_keep"], M["dp_warm10_keep@t5"]
    R.row("2. NCA：η 0.4、0.5 都不超过 η 0.3", "约 50%",
          f"η 0.3 {nca[0.3]:.2f}，η 0.4 {nca[0.4]:.2f}，η 0.5 {nca[0.5]:.2f}", max(nca[0.4], nca[0.5]) <= nca[0.3] + 1e-9)
    bn = 100 * mean(X["n5"]["da"])
    R.row("2. NCA：补了以后最好的在 74.0–77.0%", "约 85%", f"{bn:.2f}（{s8lab(X['n5']['oa'])}；按一位小数比）",
          74.0 <= round(bn, 1) <= 77.0)
    R.row("2. NCA：η 0.5 比 η 0.4 低", "约 65%", f"{nca[0.4]:.2f} → {nca[0.5]:.2f}", nca[0.5] < nca[0.4])
    R.row("3. DP t = 50：η 0.4 或 0.5 超过 η 0.3", "约 60%",
          f"η 0.3 {d50[0.3]:.2f}，η 0.4 {d50[0.4]:.2f}，η 0.5 {d50[0.5]:.2f}", max(d50[0.4], d50[0.5]) > d50[0.3] + 1e-9)
    b50 = 100 * mean(X["d"]["da"])
    R.row("3. DP t = 50：补了以后最好的在 58.3–64%", "约 80%", f"{b50:.2f}（{s8lab(X['d']['oa'])}；按一位小数比）",
          58.3 <= round(b50, 1) <= 64.0)
    R.row("4. DP t = 5：η 0.4、0.5 都不超过 η 0.2", "约 85%",
          f"η 0.2 {d5[0.2]:.2f}，η 0.4 {d5[0.4]:.2f}，η 0.5 {d5[0.5]:.2f}", max(d5[0.4], d5[0.5]) <= d5[0.2] + 1e-9)
    new_to = {k: v for k, v in TO.items() if k[1] in (0.4, 0.5)}
    k_to = max(new_to, key=new_to.get)
    R.row("5. 超时：6 个新配置都 ≤ 1%", "约 85%",
          f"最多 {new_to[k_to]:.2f}%（{s8lab((k_to[0], 'interleave', k_to[1]))}）", new_to[k_to] <= 1)
    c = X["d"]
    R.row("6. t = 5 − t = 50：仍是“t = 5 更好（强）”", "约 90%", A_LAB[c["v"]], c["v"] == "DP 更好")
    R.row("6. t = 5 − t = 50：差距在 8–13.6 个点", "约 75%", f"{-c['g']:+.2f}（按一位小数比）", 8 <= round(-c["g"], 1) <= 13.6)
    c = X["n5"]
    R.row("6. NCA − DP t = 5", "持平约 60%，NCA 更高（弱）约 10%，NCA 更高（强）约 20%，DP 更高约 10%",
          s8_txt(c, "NCA", "DP t = 5", N_LAB), N_LAB[c["v"]])
    c = X["n50"]
    R.row("6. NCA − DP t = 50：仍是 NCA 更高（强）", "约 95%", s8_txt(c, "NCA", "DP t = 50", N_LAB), c["v"] == "强")
    # 决定规则
    CA = s8_all()[0]
    vs = {n: (X if n == S8_LID else CA[n])["d"]["v"] for n, *_ in S8_COND}
    worse = [n for n, v in vs.items() if v in ("强", "弱")]
    strong = [n for n, v in vs.items() if v == "强"]
    if strong:
        act = "DP 有一个 NCA 没有的权衡，摘要第三条加这句（" + "、".join(strong) + "）"
    elif worse:
        act = "只有“弱”（" + "、".join(worse) + "）：报告里写，摘要不改"
    else:
        act = "A 的结论不变：五个条件下都没找到少加噪的代价"
    R.row("决定规则：A 用补过的 σ = 10 cm 重新过一遍", "逐条件比 DP t = 5 最好的对 DP t = 50 最好的",
          "；".join(f"{n}：{A_LAB[v]}" for n, v in vs.items()), act)
    v = X["n5"]["v"]
    R.row("决定规则：A 另报", "σ = 10 cm 上 NCA 最好的对 DP t = 5 最好的（补过的网格）",
          f"{N_LAB[v]}（{X['n5']['g']:+.1f} 个点；原来的网格 {N_LAB[old['n5']['v']]}，{old['n5']['g']:+.1f}）",
          "摘要里可以说少加噪以后 NCA 在 σ = 10 cm 上仍更高；第 21.16 节小结 1 和摘要清单第 10 条要改" if v == "强" else
          "报告里写；第 21.16 节小结 1 和摘要清单第 10 条要改" if v == "弱" else "没有 NCA“强”的条件，摘要不加；那两处不用改")
    edge = [lab for lab, k in (("NCA", "n5"), ("DP t = 50", "d")) if X[k]["oa"][1] == "interleave" and X[k]["oa"][2] == 0.5]
    R.row("决定规则：网格的边", "补了以后 NCA 或 DP t = 50 最好的在 η 0.5",
          f"NCA 最好的 {s8lab(X['n5']['oa'])}；DP t = 50 最好的 {s8lab(X['d']['oa'])}",
          ("又在网格的边上（" + "、".join(edge) + "）：保留里加一条，这次不再往上补") if edge else "都不在网格的边上")


# ----------------------------------------------------------------------------- 图

COL = {"nca_warm": "#2a78d6", "dp_warm": "#eb6834", "dp_warm10": "#1baf7a"}   # 分类色第 1、2、3 位，和其他图一致
MARK = {"nca_warm": "o", "dp_warm": "s", "dp_warm10": "^"}                    # 形状是第二重编码
INK, INK2, MUTED, GRID, SURF = "#1f1f1e", "#5f5e5a", "#8a8984", "#e6e5e0", "#fcfcfb"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "figure.facecolor": SURF,
                         "axes.facecolor": SURF, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def dots(ax, rows, key, groups, scale=1.0, ylabel="", title="", band=True, fs=8):
    """分组点图：每组里三种方法并排，小点 = 种子，短横线 = 均值。groups：[(标签, 筛选条件 dict)]。
    band：前一半是 interleave 0.3、后一半是 post 0.1 时，在刻度下面标出来，中间画分隔线。"""
    w = 0.26
    for gi, (label, kw) in enumerate(groups):
        for mi, m in enumerate(NAME):
            v = np.array(list(by_seed(rows, key, method=m, **kw).values()), float) * scale
            if not len(v):
                continue
            x = gi + (mi - 1) * w
            ax.scatter(np.full(len(v), x) + np.linspace(-0.05, 0.05, len(v)), v, s=11, color=COL[m], alpha=0.45,
                       marker=MARK[m], lw=0, zorder=3)
            ax.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=COL[m], lw=2.2, solid_capstyle="round", zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=fs)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    if band:
        h = len(groups) // 2
        ax.axvline(h - 0.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        for lab, c in ((f"{GUIDES[0][0]} η {GUIDES[0][1]:g}", (h - 1) / 2), (f"{GUIDES[1][0]} η {GUIDES[1][1]:g}", h + (h - 1) / 2)):
            ax.text(c, -0.13, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, loc="left")


def legend(fig, y):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL[m], marker=MARK[m], lw=2.2, ms=6, label=NAME[m] + ("（10 次调用）" if m != "dp_warm" else "（3 次调用）"))
         for m in NAME]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, y), ncol=3, frameon=False, fontsize=9)


def gap_panel(a, settings, scenes=("random2", "random4")):
    """interleave 0.3：每个设置下 NCA 再生比两种 DP 高多少成功率（个点）。小点 = 种子，短横线 = 均值，颜色 = 对比的 DP；
    实心点 + 实线 = random2（2 个圆），空心点 + 虚线 = random4（4 个圆，第 21.8 节）。"""
    from matplotlib.lines import Line2D
    cols = [(sc, m) for sc in scenes for m in ("dp_warm", "dp_warm10")]
    offs = dict(zip(cols, np.linspace(-0.33, 0.33, len(cols))))
    allv = [0.0]
    for si, (label, rows, kw) in enumerate(settings):
        for sc, m in cols:
            nca = by_seed(rows, "success", method="nca_warm", scene=sc, guide="interleave", eta=0.3, **kw)
            dp = by_seed(rows, "success", method=m, scene=sc, guide="interleave", eta=0.3, **kw)
            s = sorted(set(nca) & set(dp))
            if not s:
                continue
            v = 100 * np.array([nca[i] - dp[i] for i in s])
            allv += list(v)
            x, hollow = si + offs[(sc, m)], sc != scenes[0]
            a.scatter(np.full(len(v), x) + np.linspace(-0.035, 0.035, len(v)), v, s=12, marker=MARK[m], zorder=3,
                      facecolor="none" if hollow else COL[m], edgecolor=COL[m], lw=0.8 if hollow else 0,
                      alpha=0.75 if hollow else 0.45)
            a.plot([x - 0.08, x + 0.08], [v.mean()] * 2, color=COL[m], lw=2.0, ls=(0, (1.2, 0.8)) if hollow else "-",
                   solid_capstyle="round", zorder=4)
    a.axhline(0, color=MUTED, lw=0.9, zorder=1)
    a.set_xticks(range(len(settings)))
    a.set_xticklabels([s[0] for s in settings], fontsize=7.5)
    a.set_xlim(-0.6, len(settings) - 0.4)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_ylabel("NCA 再生 − DP（成功率，个点）")
    lo, hi = min(allv), max(allv)
    a.set_ylim(lo - 0.04 * (hi - lo), hi + 0.16 * (hi - lo))            # 上面留一行给图例
    a.legend(handles=[Line2D([], [], color=INK2, marker="o", ms=4.5, lw=1.6, label=f"{scenes[0]}（2 个圆）"),
                      Line2D([], [], color=INK2, marker="o", ms=4.5, mfc="none", lw=1.6, ls=(0, (1.2, 0.8)),
                             label=f"{scenes[1]}（4 个圆）")], loc="upper left", ncol=2, frameon=False, fontsize=7.5,
             handlelength=2.2, columnspacing=1.2, borderaxespad=0.2)
    a.set_title("(g) interleave 0.3：NCA 再生高出的成功率\n（颜色 = 对比的 DP；实心 = 2 个圆，空心 = 4 个圆）", fontsize=9.5,
                loc="left")


def drop_panel(a, M, L, X, Y):
    """LiDAR 比解析代价低多少成功率（个点）。柱 = 4 个场景（FIG_SCENES）× 3 种方法的均值，点 = 每种方法（4 个场景平均）。
    margin 0.15 m 的基准是 s1_main，0.25 m 的是 s1_main_m05。第 21.4、21.6 节正文里的数是前 3 个场景的平均。"""
    from matplotlib.patches import Patch
    groups = [("σ 5 cm\nmargin 0.15", M, L, "lidar5"), ("σ 5 cm\nmargin 0.25", X, Y, "lidar5"),
              ("σ 10 cm\nmargin 0.15", M, L, "lidar10"), ("σ 10 cm\nmargin 0.25", X, Y, "lidar10")]
    shade = {"interleave": "#cfcec8", "post": "#76756f"}
    for gi, (label, base, noisy, cost) in enumerate(groups):
        for k, (g, eta) in enumerate(GUIDES):
            per_m = np.array([np.nanmean([100 * (mean(by_seed(base, "success", method=m, scene=sc, guide=g, eta=eta))
                                                 - mean(by_seed(noisy, "success", method=m, scene=sc, guide=g, eta=eta, cost=cost)))
                                          for sc in FIG_SCENES]) for m in NAME])
            if not np.isfinite(per_m).any():
                continue
            x = gi + (k - 0.5) * 0.36
            a.bar(x, np.nanmean(per_m), width=0.33, color=shade[g], zorder=2)
            for mi, m in enumerate(NAME):
                a.scatter(x + (mi - 1) * 0.085, per_m[mi], s=15, color=COL[m], marker=MARK[m], zorder=3, lw=0.6, edgecolor=SURF)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([g[0] for g in groups], fontsize=7.5)
    a.set_xlim(-0.6, len(groups) - 0.4)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_ylabel("比解析代价低的成功率（个点）")
    a.legend(handles=[Patch(color=shade[g], label=f"{g} {eta:g}") for g, eta in GUIDES], loc="upper left", frameon=False, fontsize=8)
    a.set_title("(h) LiDAR 噪声的代价：post 比 interleave 怕估计误差\n（margin 单位 m；柱 = 均值，点 = 各方法）", fontsize=9.5, loc="left")


def plot():
    plt = style()
    T, M, L, V, F = load("s1_teleport"), load("s1_main"), load("s1_lidar"), load("s2_main"), load("s1_fast")
    X, Y = load("s1_main_m05"), load("s1_lidar_m05")
    show = {"random2": "2 圆", "random4": "4 圆"}        # 刻度上放不下 random2、random4 的全名
    groups = [(show.get(sc, sc), dict(scene=sc, guide=g, eta=eta)) for g, eta in GUIDES for sc in FIG_SCENES]
    fig, ax = plt.subplots(3, 3, figsize=(13.5, 12.4), gridspec_kw=dict(hspace=0.56, wspace=0.27, top=0.925))
    fig.suptitle("IR-SIM 闭环和算力对齐的对照（种子 0–4，每种方式 500 回合）", x=0.06, y=0.985, ha="left", fontsize=12.5,
                 color=INK, fontweight="bold")
    legend(fig, 0.968)
    # 第一行：平滑和一致性
    dots(ax[0, 0], T, "cmd_kink_x100", groups, ylabel="最大拐折（×100）", title="(a) 瞬移执行：计划的最大拐折")
    a = ax[0, 1]                                   # (b) 计划翻转：每个种子在 4 个场景 × 3 种引导上平均
    for mi, m in enumerate(NAME):
        per = {}
        for r in sel(T, method=m):
            if r["scene"] in FIG_SCENES:
                per.setdefault(r["seed"], []).append(r["plan_flips"])
        v = np.array([np.mean(x) for x in per.values()])
        if not len(v):
            continue
        a.bar(mi, v.mean(), width=0.6, color=COL[m], alpha=0.85, zorder=2)
        a.scatter(np.full(len(v), mi), v, s=10, color=INK, zorder=3, lw=0)
        a.text(mi, v.max() + 0.006, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    a.set_xticks(range(3))
    a.set_xticklabels([NAME[m] for m in NAME], fontsize=8)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_ylabel("每回合计划翻转次数")
    a.set_title("(b) 瞬移执行：离障碍还远时绕行方向的翻转", fontsize=9.5, loc="left")
    dots(ax[0, 2], L, "pass_flips", [(sc, dict(kw, cost="lidar0")) for sc, kw in groups], ylabel="每回合次数",
         title="(c) IR-SIM：离圆 2.5 m 内计划改从另一侧绕\n（LiDAR σ 0，固定坐标的定义）")
    # 第二行：有惯性时的执行和成功率，margin 0.15 m 对 0.25 m（加上机器人半径）
    dots(ax[1, 0], M, "exec_kink_x100", groups, ylabel="执行拐折（×100）",
         title="(d) IR-SIM（0.4 秒 / 航点，3 m/s²）：执行路径的最大拐折")
    dots(ax[1, 1], M, "success", groups, scale=100, ylabel="成功率（%）", title="(e) IR-SIM 成功率：margin 0.15 m（同瞬移）")
    dots(ax[1, 2], X, "success", groups, scale=100, ylabel="成功率（%）",
         title="(f) IR-SIM 成功率：margin 0.25 m（加上机器人半径，探索）")
    lo = min(ax[1, 1].get_ylim()[0], ax[1, 2].get_ylim()[0])          # 两格用同一个纵轴，方便对比
    for a in (ax[1, 1], ax[1, 2]):
        a.set_ylim(lo, 100.4)
    # 第三行：再生的优势、感知误差、移动障碍
    gap_panel(ax[2, 0], [("瞬移", T, {}), ("IR-SIM", M, {}), ("快档", F, {}), ("margin\n0.25 m", X, {}),
                         ("+ LiDAR\n5 cm", Y, dict(cost="lidar5")), ("+ LiDAR\n10 cm", Y, dict(cost="lidar10"))])
    drop_panel(ax[2, 1], M, L, X, Y)
    mg = [("不引导", dict(guide="none")), ("interleave\n解析", dict(guide="interleave", eta=0.3, cost="analytic")),
          ("post\n解析", dict(guide="post", eta=0.1, cost="analytic")),
          ("interleave\nLiDAR 5", dict(guide="interleave", eta=0.3, cost="lidar5")),
          ("post\nLiDAR 5", dict(guide="post", eta=0.1, cost="lidar5"))]
    dots(ax[2, 2], V, "success", [(lab, dict(scene="moving", **kw)) for lab, kw in mg], scale=100, ylabel="成功率（%）",
         title="(i) IR-SIM：移动障碍（margin 0.15 m）", band=False, fs=7.5)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "irsim.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "irsim.png"))


def keep_panel(a, base, keep, title, ylabel="成功率（%）"):
    """第 21.9 节：每个场景里五种 interleave 的成功率。小点 = 种子，短横线 = 均值；实心 = 推完 x0 预测后重算 ε
    （原来的实现，η 0.3），空心 = 保留 ε（η 取 0.1、0.3 里平均成功率高的那个，标在下面）。"""
    from matplotlib.ticker import MaxNLocator
    I3 = dict(guide="interleave", eta=0.3)
    var = [("nca_warm", False), ("dp_warm", False), ("dp_warm", True), ("dp_warm10", False), ("dp_warm10", True)]
    offs = np.linspace(-0.34, 0.34, len(var))
    low = 100.0
    for gi, sc in enumerate(FIG_SCENES):
        for (m, kp), dx in zip(var, offs):
            if kp:
                e, d = best_eta(keep, m + "_keep", sc)
            else:
                e, d = None, by_seed(base, "success", method=m, scene=sc, **I3)
            v = 100 * np.array(list(d.values()), float)
            if not len(v):
                continue
            x = gi + dx
            low = min(low, v.min())
            a.scatter(np.full(len(v), x) + np.linspace(-0.03, 0.03, len(v)), v, s=13, marker=MARK[m], zorder=3,
                      facecolor="none" if kp else COL[m], edgecolor=COL[m], lw=0.8 if kp else 0, alpha=0.8 if kp else 0.45)
            a.plot([x - 0.065, x + 0.065], [v.mean()] * 2, color=COL[m], lw=2.0, ls=(0, (1.2, 0.8)) if kp else "-",
                   solid_capstyle="round", zorder=4)
            if kp:
                a.text(x, -0.022, f"η {e:g}", transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=6.5,
                       color=MUTED)
    a.set_xticks(range(len(FIG_SCENES)))
    a.set_xticklabels([{"random2": "random2（2 圆）", "random4": "random4（4 圆）"}.get(sc, sc) for sc in FIG_SCENES])
    a.tick_params(axis="x", pad=17)                   # 刻度标签往下挪，上面留给空心点的 η
    a.set_xlim(-0.6, len(FIG_SCENES) - 0.4)
    a.set_ylim(low - 0.05 * (100.5 - low), 100.5)
    a.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_ylabel(ylabel)
    a.set_title(title, fontsize=9.5, loc="left")


def plot_keep():
    """第 21.9 节的图 keep.png：DP 的 interleave 推完 x0 预测后重算 ε（原来）和保留 ε，瞬移和 IR-SIM（margin 0.25 m）。"""
    from matplotlib.lines import Line2D
    T, X, KT, KX = load("s1_teleport"), load("s1_main_m05"), load("s3_keep_teleport"), load("s3_keep_m05")
    if not KT and not KX:
        return
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw=dict(wspace=0.2, top=0.78))
    fig.suptitle("对照：DP 的 interleave 推完 x0 预测后不重算 ε（种子 0–4，每种方式 500 回合）", x=0.06, y=0.99,
                 ha="left", fontsize=12, color=INK, fontweight="bold")
    keep_panel(ax[0], T, KT, "(a) 瞬移执行（margin 0.15 m）")
    keep_panel(ax[1], X, KX, "(b) IR-SIM（0.4 秒 / 航点，3 m/s²，margin 0.25 m）")
    h = [Line2D([], [], color=COL["nca_warm"], marker=MARK["nca_warm"], lw=2.0, ms=6, label="NCA 再生")]
    for m in ("dp_warm", "dp_warm10"):
        h += [Line2D([], [], color=COL[m], marker=MARK[m], lw=2.0, ms=6, label=f"{NAME[m]}，推完重算 ε（原来的实现）"),
              Line2D([], [], color=COL[m], marker=MARK[m], mfc="none", lw=2.0, ms=6, ls=(0, (1.2, 0.8)),
                     label=f"{NAME[m]}，保留 ε（推动全部带进下一步）")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 0.935), ncol=3, frameon=False, fontsize=8.5)
    fig.text(0.06, -0.04, "都是 interleave：NCA 和原来的实现 η 0.3；保留 ε 的 η 取 0.1、0.3 里平均成功率高的那个"
             "（标在空心点下面）。小点 = 种子，短横线 = 均值。", fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "keep.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "keep.png"))


ETA_STYLE = {"nca_warm": ("nca_warm", True), "dp_warm": ("dp_warm", True), "dp_warm_keep": ("dp_warm", False),
             "dp_warm10": ("dp_warm10", True), "dp_warm10_keep": ("dp_warm10", False)}   # 颜色和形状跟哪种方法，实心 = 原来的实现


def eta_curves(a, E, guide, etas, methods, title, scene="random4", ylo=None, ms=6):
    """成功率随 η 的变化：线 = 5 个种子的均值，色带 = 种子的最小–最大；大圈 = 这一行最好的 η。
    ylo：纵轴下限（个点）；均值低于它的点画在底边（向下的三角）。"""
    from matplotlib.ticker import MaxNLocator, NullLocator
    for m in methods:
        base, filled = ETA_STYLE[m]
        c = COL[base]
        v = np.array([[100 * x for x in by_seed(E, "success", method=m, scene=scene, guide=guide, eta=e).values()]
                      for e in etas])
        a.fill_between(etas, v.min(1), v.max(1), color=c, alpha=0.10 if filled else 0.07, lw=0)
        a.plot(etas, v.mean(1), color=c, lw=2.0 if ms >= 6 else 1.6, ls="-" if filled else (0, (1.2, 0.8)),
               marker=MARK[base], ms=ms, mfc=c if filled else SURF, mec=c, mew=1.2, zorder=3)
        o, d = pick(E, eta_opts([m], guide), scene=scene)
        a.scatter([o[2]], [100 * mean(d)], s=25 * ms, facecolor="none", edgecolor=c, lw=1.2, zorder=4)
        if ylo is not None:
            lo = [e for e, x in zip(etas, v.mean(1)) if x < ylo]
            a.scatter(lo, np.full(len(lo), ylo), marker="v", s=30, color=c, alpha=1.0 if filled else 0.55, lw=0,
                      zorder=5, clip_on=False)
    if ylo is not None:
        a.set_ylim(ylo, 100.5)
    a.set_xscale("log")
    a.set_xticks(etas)
    a.set_xticklabels([f"{e:g}" for e in etas])
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlabel("η（每次推动的步长）")
    a.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_ylabel("成功率（%）")
    a.set_title(title, fontsize=9.5, loc="left")


def eta_legend(fig, x, y):
    """η 扫描两张图共用的图例（4 栏，按栏排）：第一行是推完重算 ε 的实现，第二行是保留 ε 的实现，最后一栏是 (c) 的两种挑法。"""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COL["nca_warm"], marker=MARK["nca_warm"], lw=2.0, ms=6, label="NCA 再生"),
         Line2D([], [], lw=0, label=" ")]                                         # 占位，让 NCA 单独占第一栏
    for m in ("dp_warm", "dp_warm10"):
        h += [Line2D([], [], color=COL[m], marker=MARK[m], lw=2.0, ms=6, label=f"{NAME[m]}（interleave：推完重算 ε）"),
              Line2D([], [], color=COL[m], marker=MARK[m], mfc=SURF, lw=2.0, ms=6, ls=(0, (1.2, 0.8)),
                     label=f"{NAME[m]}，interleave 保留 ε")]
    h += [Line2D([], [], color=COL["nca_warm"], marker="o", lw=0, ms=5, alpha=0.6, label="(c) 全部回合上挑"),
          Line2D([], [], color=COL["nca_warm"], marker="o", mfc="none", lw=0, ms=5, label="(c) 交叉验证")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(x, y), ncol=4, frameon=False, fontsize=8.5)


def plot_eta():
    """第 21.10 节的图 eta.png：random4、IR-SIM margin 0.25 m 上成功率随 η 的变化（interleave、post），
    以及 NCA 最好的配置减 DP 最好的配置，逐种子（全部回合上挑和交叉验证）。"""
    E = load("s4_eta_m05")
    if len(E) < N_ETA:
        return
    plt = style()
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw=dict(width_ratios=[1.3, 1.0, 0.9], wspace=0.27, top=0.76))
    fig.suptitle("η 扫描：random4（4 圆），IR-SIM，margin 0.25 m（种子 0–4，每种方式 500 回合）", x=0.06, y=0.99,
                 ha="left", fontsize=12, color=INK, fontweight="bold")
    eta_curves(ax[0], E, "interleave", ETA_I, VAR_I, "(a) interleave：边生成边推")
    eta_curves(ax[1], E, "post", ETA_P, NAME, "(b) post：生成完再推")
    lo = min(min(a.get_ylim()[0] for a in ax[:2]), 100)
    for a in ax[:2]:
        a.set_ylim(lo, 100.5)
    # (c) NCA 最好的减 DP 最好的，逐种子
    a = ax[2]
    keys = [("interleave", "interleave"), ("post", "post"), ("两种放法", "两种放法\n都算")]
    allv = [0.0, 3.0]
    for gi, (k, _) in enumerate(keys):
        c = compare(E, f"NCA {k}", f"DP {k}")
        for dx, (da, db, filled) in ((-0.2, (c["da"], c["db"], True)), (0.2, (c["ca"], c["cb"], False))):
            v = 100 * np.array([da[s] - db[s] for s in sorted(da)])
            allv += list(v)
            x = gi + dx
            a.scatter(np.full(len(v), x) + np.linspace(-0.04, 0.04, len(v)), v, s=16, marker=MARK["nca_warm"],
                      facecolor=COL["nca_warm"] if filled else "none", edgecolor=COL["nca_warm"], lw=0 if filled else 0.9,
                      alpha=0.55 if filled else 0.9, zorder=3)
            a.plot([x - 0.09, x + 0.09], [v.mean()] * 2, color=COL["nca_warm"], lw=2.2, solid_capstyle="round", zorder=4,
                   ls="-" if filled else (0, (1.2, 0.8)))
            a.annotate(f"{v.mean():+.1f}", (x, v.max()), xytext=(0, 5), textcoords="offset points", fontsize=8,
                       color=INK2, va="bottom", ha="center")
    a.axhline(0, color=INK2, lw=0.9)
    a.axhline(3, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    a.set_xticks(range(len(keys)))
    a.set_xticklabels([k[1] for k in keys])
    a.set_xlim(-0.6, len(keys) - 0.4)
    a.set_ylim(min(allv) - 2, max(allv) + 3)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_ylabel("NCA 减 DP（成功率，个点）")
    a.set_title("(c) 各自最好的配置：NCA 减 DP", fontsize=9.5, loc="left")
    eta_legend(fig, 0.06, 0.935)
    fig.text(0.06, -0.05, "(a)(b)：线 = 种子均值，色带 = 种子的最小–最大，大圈 = 这一行平均成功率最高的 η；post 时两种实现完全一样。"
             "(c)：小点 = 种子，短横线和上面的数字 = 均值，虚线 = 决定规则的 +3 个点；\n"
             "DP 在两种步数、两种实现和所有 η 里挑，NCA 只在 η 里挑；交叉验证 = 每个种子的 500 个回合分成两半，"
             "在一半上挑（5 个种子合起来挑），在另一半上算。", fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "eta.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "eta.png"))


def plot_eta_scenes():
    """第 21.11 节的图 eta_scenes.png：四个场景（IR-SIM margin 0.25 m）上成功率随 η 的变化（上两行），
    以及每种方法用自己最好的 η 时 NCA 减 DP，逐种子（下一行：interleave、post、两种放法都算）。"""
    EE = {sc: load_eta(sc) for sc in ETA_SCENES}
    if any(len(E) < N_ETA for E in EE.values()):
        return
    plt = style()
    fig = plt.figure(figsize=(16.5, 12.2))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.05], hspace=0.42, top=0.875, bottom=0.08, left=0.06, right=0.985)
    top = gs[0:2].subgridspec(2, 4, hspace=0.42, wspace=0.22)
    fig.suptitle("η 扫描：四个场景，IR-SIM，margin 0.25 m，解析代价（种子 0–4，每种方式 500 回合）", x=0.06, y=0.985,
                 ha="left", fontsize=12.5, color=INK, fontweight="bold")
    for j, sc in enumerate(ETA_SCENES):
        E = EE[sc]
        for i, (guide, etas, ms) in enumerate((("interleave", ETA_I, VAR_I), ("post", ETA_P, NAME))):
            a = fig.add_subplot(top[i, j])
            floor = [100 * mean(opt_success(E, (m, guide, e), scene=sc)) for m in ms for e in etas
                     if guide == "post" or e >= 0.15]
            ylo = max(0.0, math.floor(min(floor)) - 2.0)
            eta_curves(a, E, guide, etas, ms, f"({'ab'[i]}{j + 1}) {sc}（{N_CIRC[sc]} 个圆）· {guide}", scene=sc, ylo=ylo,
                       ms=5)
            if j:
                a.set_ylabel("")
    # 下一行：各自最好的配置，NCA 减 DP
    bot = gs[2].subgridspec(1, 3, wspace=0.22)
    for gi, k in enumerate(KIND):
        a = fig.add_subplot(bot[0, gi])
        allv = [0.0]
        for j, sc in enumerate(ETA_SCENES):
            c = compare(EE[sc], f"NCA {k}", f"DP {k}", sc)
            for dx, (da, db, filled) in ((-0.17, (c["da"], c["db"], True)), (0.17, (c["ca"], c["cb"], False))):
                v = 100 * np.array([da[s] - db[s] for s in sorted(da)])
                allv += list(v)
                x = j + dx
                a.scatter(np.full(len(v), x) + np.linspace(-0.035, 0.035, len(v)), v, s=15, marker=MARK["nca_warm"],
                          facecolor=COL["nca_warm"] if filled else "none", edgecolor=COL["nca_warm"],
                          lw=0 if filled else 0.9, alpha=0.55 if filled else 0.9, zorder=3)
                a.plot([x - 0.08, x + 0.08], [v.mean()] * 2, color=COL["nca_warm"], lw=2.2, solid_capstyle="round",
                       zorder=4, ls="-" if filled else (0, (1.2, 0.8)))
                a.annotate(f"{v.mean():+.1f}", (x, v.max()), xytext=(0, 4), textcoords="offset points", fontsize=7.5,
                           color=INK2, va="bottom", ha="center")
        a.axhline(0, color=INK2, lw=0.9)
        a.set_xticks(range(len(ETA_SCENES)))
        a.set_xticklabels([f"{sc}\n{N_CIRC[sc]} 个圆" for sc in ETA_SCENES])
        a.set_xlim(-0.55, len(ETA_SCENES) - 0.45)
        a.set_ylim(min(allv) - 1.5, max(allv) + 2.5)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        if gi == 0:
            a.set_ylabel("NCA 减 DP（成功率，个点）")
        a.set_title(f"(c{gi + 1}) 各自最好的配置，NCA 减 DP：{KIND[k]}" + ("（interleave、post 都算）" if k == "两种放法" else ""),
                    fontsize=9.5, loc="left")
    eta_legend(fig, 0.055, 0.955)
    fig.text(0.06, 0.012, "(a)(b)：线 = 种子均值，色带 = 种子的最小–最大，大圈 = 这一行平均成功率最高的 η；纵轴下限按每格的数据定，"
             "均值低于下限的点画在底边（▼）；post 时两种实现完全一样。\n"
             "(c)：小点 = 种子，短横线和上面的数字 = 均值；DP 在两种步数、两种实现和所有 η 里挑，NCA 只在 η 里挑；"
             "交叉验证 = 每个种子的 500 个回合分成两半，在一半上挑（5 个种子合起来挑），在另一半上算。",
             fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "eta_scenes.png"), dpi=150, bbox_inches="tight")
    print("写了", os.path.join(OUT, "eta_scenes.png"))


def plot_retain():
    """第 21.12 节的图 retain.png：(a) t = 50 时修正留下的比例 r（random4、left）；(b) random4 上 DP 的 r 随热启动加噪步数 t 的变化；
    (c) random4 的成功率随 t 的变化（每种配置用这个 t 上最好的 η）；(d) 瞬移的计划翻转随 t 的变化。NCA 没有 t，画成横线。
    第 21.13 节的 t = 10、第 21.14 节的 t = 5 跑完以后也画上。"""
    P = load("s6_probe_m05")
    W = {50: P, 35: load("s6_wt35_m05"), 20: load("s6_wt20_m05"), 10: load("s6_wt10_m05"), 5: load("s6_wt5_m05")}
    T = {50: load("s1_teleport"), 35: load("s6_wt35_teleport"), 20: load("s6_wt20_teleport"),
         10: load("s6_wt10_teleport"), 5: load("s6_wt5_teleport")}
    E = load("s4_eta_m05")
    if len(P) < 60 or any(len(W[t]) < N_WT or len(T[t]) < 120 for t in (35, 20)):
        return
    done = lambda t: len(W[t]) >= N_WT and len(T[t]) >= 120
    ts = WTS5 if done(10) and done(5) else WTS4 if done(10) else WTS     # 画到哪个 t
    from matplotlib.lines import Line2D
    plt = style()
    fig, ax = plt.subplots(1, 4, figsize=(18.5, 4.8), gridspec_kw=dict(width_ratios=[1.35, 1, 1, 1], wspace=0.33, top=0.74))
    fig.suptitle("引导加上的修正在下一次规划里留下多少，DP 热启动少加噪（种子 0–4，每种方式 500 回合）", x=0.06, y=0.99,
                 ha="left", fontsize=12, color=INK, fontweight="bold")

    def st(m):
        base, filled = ETA_STYLE[m]
        return COL[base], MARK[base], filled

    def finish(a, title, ylabel):
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_ylabel(ylabel)
        a.set_title(title, fontsize=9.5, loc="left")

    def t_axis(a):
        a.set_xlim(54, ts[-1] - 4)                            # 往右噪声越小
        a.set_xticks(ts)
        a.set_xlabel("DP 热启动加噪到第 t 步（往右噪声越小）")

    def curve(a, v, m):
        c, mk, filled = st(m)
        a.fill_between(ts, v.min(1), v.max(1), color=c, alpha=0.10 if filled else 0.07, lw=0)
        a.plot(ts, v.mean(1), color=c, lw=2.0, ls="-" if filled else (0, (1.2, 0.8)), marker=mk, ms=6,
               mfc=c if filled else SURF, mec=c, mew=1.2, zorder=3)

    def nca_line(a, v, ls, lab):
        a.axhspan(min(v), max(v), color=COL["nca_warm"], alpha=0.08, lw=0)
        a.axhline(np.mean(v), color=COL["nca_warm"], lw=1.6, ls=ls)
        a.annotate(lab, (53.5, np.mean(v)), xytext=(0, 3), textcoords="offset points", ha="left", va="bottom", fontsize=8,
                   color=INK2)

    # (a) t = 50 的 r
    a = ax[0]
    groups = [("random4", "interleave", 0.15), ("left", "interleave", 0.15), ("random4", "post", 0.05), ("left", "post", 0.05)]
    for gi, (sc, g, e) in enumerate(groups):
        for mi, m in enumerate(NAME):
            ma = m + "_keep" if g == "interleave" and m != "nca_warm" else m
            c, mk, filled = st(ma)
            v = np.array(list(by_seed(P, "probe_r1", method=ma, scene=sc, guide=g, eta=e).values()))
            if not len(v):
                continue
            x = gi + (mi - 1) * 0.26
            a.scatter(np.full(len(v), x) + np.linspace(-0.05, 0.05, len(v)), v, s=14, marker=mk, zorder=3,
                      facecolor=c if filled else "none", edgecolor=c, lw=0 if filled else 0.9, alpha=0.5 if filled else 0.85)
            a.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=c, lw=2.2, solid_capstyle="round", zorder=4,
                   ls="-" if filled else (0, (1.2, 0.8)))
    a.axhline(0, color=INK2, lw=0.9)
    a.axvline(1.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([sc for sc, _, _ in groups])
    a.set_xlim(-0.6, len(groups) - 0.4)
    for lab, cx in (("interleave η 0.15", 0.5), ("post η 0.05", 2.5)):
        a.text(cx, -0.13, lab, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=INK)
    finish(a, "(a) t = 50：引导加上的修正，在下一次规划\n（不引导）里留下多少", "修正留下的比例 r")
    # (b) DP 的 r 随 t
    a = ax[1]
    for o in DP4:
        curve(a, np.array([[x for _, x in sorted(by_seed(W[t], "probe_r1", method=o[0], scene="random4", guide=o[1],
                                                         eta=o[2]).items())] for t in ts]), o[0])
    nca_line(a, list(by_seed(P, "probe_r1", method="nca_warm", scene="random4", guide="interleave", eta=0.15).values()),
             "-", "NCA，interleave 0.15")
    nca_line(a, list(by_seed(P, "probe_r1", method="nca_warm", scene="random4", guide="post", eta=0.05).values()),
             (0, (3, 2)), "NCA，post 0.05")
    t_axis(a)
    finish(a, "(b) random4：r 随 t 的变化\n（DP interleave η 0.15、post η 0.05）", "修正留下的比例 r")
    # (c) random4 的成功率随 t（每种配置用这个 t 上最好的 η）
    a = ax[2]
    for m, g, etas in (("dp_warm_keep", "interleave", WT_I), ("dp_warm10_keep", "interleave", WT_I),
                       ("dp_warm", "post", WT_P), ("dp_warm10", "post", WT_P)):
        v = []
        for t in ts:
            o, d = pick(E if t == 50 else W[t], [(m, g, e) for e in etas])
            v.append([100 * d[s] for s in sorted(d)])
        curve(a, np.array(v), m)
    for fam, ls, lab in (("NCA interleave", "-", "NCA，interleave"), ("NCA post", (0, (3, 2)), "NCA，post")):
        o, d = pick(E, FAM[fam])
        nca_line(a, [100 * x for x in d.values()], ls, f"{lab} η {o[2]:g}")
    t_axis(a)
    finish(a, "(c) random4：成功率随 t 的变化\n（每种配置用这个 t 上最好的 η）", "成功率（%）")
    # (d) 瞬移的计划翻转
    a = ax[3]
    for m in ("dp_warm", "dp_warm10"):
        curve(a, np.array([[x for _, x in sorted(flips(T[t], m).items())] for t in ts]), m)
    nca_line(a, list(flips(T[50], "nca_warm").values()), "-", "NCA（三种引导平均）")
    a.set_yscale("log")
    t_axis(a)
    finish(a, "(d) 瞬移：计划翻转\n（4 个场景 × 3 种引导平均）", "计划翻转（次 / 回合，对数）")
    h = [Line2D([], [], color=COL["nca_warm"], marker=MARK["nca_warm"], lw=2.0, ms=6, label="NCA 再生（没有 t，画成横线）")]
    for m in ("dp_warm", "dp_warm10"):
        h += [Line2D([], [], color=COL[m], marker=MARK[m], lw=2.0, ms=6, label=f"{NAME[m]}，post（(d)：三种引导平均）"),
              Line2D([], [], color=COL[m], marker=MARK[m], mfc=SURF, lw=2.0, ms=6, ls=(0, (1.2, 0.8)),
                     label=f"{NAME[m]}，interleave 保留 ε")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 0.935), ncol=3, frameon=False, fontsize=8.5)
    fig.text(0.06, -0.06, "r = 第 k 次规划时引导加上的修正 D0（引导的一支减不引导的一支，同样的状态和随机数）在第 k + 1 次规划（两支都不引导，"
             "同样的观测和随机数）里还剩多少：Σ D1·D0 / Σ D0·D0（对齐的 12 个航点），只算修正 ≥ 1 cm 的对。\n"
             "(a)：小点 = 种子，短横线 = 均值。(b)–(d)：线 = 种子均值，色带 = 种子的最小–最大；NCA 的横线和浅色带同样是均值和范围。"
             "IR-SIM margin 0.25 m；瞬移 margin 0.15 m（同 s1_teleport），DP 是原来的实现。", fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "retain.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "retain.png"))


def plot_margin():
    """第 21.15 节的图 margin.png：成功率随代价的 margin 的变化，post 和 interleave，解析代价（虚线）和 LiDAR σ = 10 cm（实线）。
    (a) left、random2、big × 三种生成器平均（主比较）；(b) random4（三种生成器平均）。"""
    if any(len(load(t)) < n for t, n in N_S7.items()):
        return
    from matplotlib.lines import Line2D
    M = margin_rows()
    plt = style()
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw=dict(wspace=0.28, top=0.78))
    fig.suptitle("post 加大 margin，能不能追上 interleave（LiDAR σ = 10 cm；种子 0–4，每种方式 500 回合）", x=0.06, y=0.99,
                 ha="left", fontsize=12, color=INK, fontweight="bold")
    GS = {"interleave": (MUTED, "o"), "post": (INK, "s")}          # 放法用深浅和形状区分，颜色在别的图里是生成器
    for a, (title, scenes) in zip(ax, (("(a) left、random2、big（主比较，摘要第二条）", SCENES),
                                       ("(b) random4（四个圆，缝窄）", ("random4",)))):
        ys = []
        for g in ("interleave", "post"):
            c, mk = GS[g]
            for k, ls in ((0, (0, (3, 2))), (1, "-")):
                pts = [(m, np.array(list(d.values()))) for m in sorted(M) for d in [mg_seed(M[m][k], g, scenes)] if d]
                x, mu = [m for m, _ in pts], np.array([v.mean() for _, v in pts])
                if k == 1:
                    a.fill_between(x, [v.min() for _, v in pts], [v.max() for _, v in pts], color=c, alpha=0.13, lw=0)
                a.plot(x, mu, color=c, ls=ls, lw=2.0 if k else 1.4, marker=mk, ms=6 if k else 5, mfc=c if k else SURF,
                       mec=c, mew=1.2, zorder=3)
                ys += list(mu)
        a.axhline(mean(mg_seed(M[0.25][1], "interleave", scenes)), color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)
        lo, hi = min(ys), max(ys)
        a.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        a.set_xticks([m for m, _, _ in MARGIN_TAGS])
        a.set_xlim(0.12, 0.48)
        a.set_xlabel("代价的 margin（m，计划离障碍表面的距离，含机器人半径 0.1 m）")
        a.set_ylabel("成功率（%）")
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.set_title(title, fontsize=9.5, loc="left")
    h = [Line2D([], [], color=INK, marker="s", lw=2.0, ms=6, label="post η 0.1，LiDAR σ 10 cm"),
         Line2D([], [], color=INK, marker="s", mfc=SURF, lw=1.4, ms=5, ls=(0, (3, 2)), label="post，解析代价（真实的圆）"),
         Line2D([], [], color=MUTED, marker="o", lw=2.0, ms=6, label="interleave η 0.3，LiDAR σ 10 cm"),
         Line2D([], [], color=MUTED, marker="o", mfc=SURF, lw=1.4, ms=5, ls=(0, (3, 2)), label="interleave，解析代价"),
         Line2D([], [], color=INK2, lw=0.9, ls=(0, (1, 2)), label="基准：interleave，margin 0.25 m，σ 10 cm")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 0.94), ncol=3, frameon=False, fontsize=8.5)   # 一列一种放法
    fig.text(0.06, -0.06, "成功率 = 三种生成器（NCA 再生、DP 热启动 3 步、10 步，DP 加噪到 t = 50）的平均，(a) 再对三个场景平均；"
             "线 = 种子均值，色带 = 5 个种子的最小–最大（只画 σ 10 cm）。\n"
             "margin 0.15、0.25 m 来自第 21.4、21.6、21.8 节，0.35、0.45 m 来自第 21.15 节（interleave 只跑到 0.35 m）。",
             fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "margin.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "margin.png"))


def plot_s8():
    """第 21.16 节的图 s8.png：(a) 各条件下 NCA、DP t = 50、DP t = 5 各自最好的配置；(b) 去掉修正前后
    （random4，解析代价，跑之前定的 η，逐种子连线）。"""
    if any(len(load(t)) < n for t, n in S8_N.items()):
        return
    from matplotlib.lines import Line2D
    CA, CB, _ = s8_all()
    X = s8b_lidar()                                      # 第 21.17 节：σ = 10 cm 的 interleave 补到 η 0.5，用补过的网格
    if X is not None:
        CA = dict(CA, **{S8_LID: X})
    plt = style()
    fig = plt.figure(figsize=(13.5, 10.0))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.2, top=0.87)
    ax = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    fig.suptitle("DP 少加噪在别的条件下有没有代价；把修正带进下一次规划值多少（种子 0–4，每种方式 500 回合，margin 0.25 m）",
                 x=0.06, y=0.99, ha="left", fontsize=12, color=INK, fontweight="bold")
    G, B = COL["dp_warm10"], COL["nca_warm"]
    # (a) 各自最好的配置
    a = ax[0]
    order = (S8_REF[0], "random4，σ = 10 cm", "移动障碍", "random2", "big", "left")
    labels = ("random4\n解析代价", "random4\nLiDAR σ 10 cm" + ("\n（η 补到 0.5）" if X is not None else ""), "移动障碍",
              "random2", "big", "left")
    series = (("n5", "da", B, "o", True), ("d", "da", G, "^", False), ("d", "db", G, "^", True))
    w = 0.26
    for gi, name in enumerate(order):
        for si, (ck, dk, c, mk, filled) in enumerate(series):
            d = CA[name][ck][dk]
            v = 100 * np.array([d[s] for s in sorted(d)])
            x = gi + (si - 1) * w
            a.scatter(np.full(len(v), x) + np.linspace(-0.05, 0.05, len(v)), v, s=15, marker=mk, lw=0.9,
                      facecolors=c if filled else SURF, edgecolors=c, alpha=0.85, zorder=3)
            a.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=c, lw=2.2, solid_capstyle="round", zorder=4)
    a.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (2, 2)))
    a.set_xticks(range(len(order)))
    a.set_xticklabels(labels, fontsize=8.5)
    a.set_xlim(-0.6, len(order) - 0.4)
    a.set_ylabel("成功率（%）")
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_title("(a) 各自在 η 网格和两种放法里最好的配置（虚线左边是第 21.10、21.14 节的数）", fontsize=9.5, loc="left")
    # (b) 去掉修正
    for b, kr, kp, sc, ylab, title in (
            (ax[1], "dr", "dp", 100.0, "成功率（%）", "(b) 去掉修正前后的成功率（数字 = 差，个点）"),
            (ax[2], "fr", "fp", 1.0, "绕行侧改变（次 / 回合）", "(c) 去掉修正前后的绕行侧改变（数字 = 倍数）")):
        vals = [sc * v for name, *_ in S8_DROP for k in (kr, kp) for v in CB[name][k].values()]
        span = max(vals) - min(vals)
        for i, (name, m, g, e0, _) in enumerate(S8_DROP):
            c = CB[name]
            col = B if name.startswith("NCA") else G
            mk = "o" if name.startswith("NCA") else "^"
            xr, xp = i - 0.17, i + 0.17
            ss = sorted(set(c[kr]) & set(c[kp]))
            for s in ss:
                b.plot([xr, xp], [sc * c[kr][s], sc * c[kp][s]], color=col, lw=0.8, alpha=0.4, zorder=2)
            b.scatter(np.full(len(ss), xr), [sc * c[kr][s] for s in ss], s=15, marker=mk, color=col, lw=0, zorder=3)
            b.scatter(np.full(len(ss), xp), [sc * c[kp][s] for s in ss], s=15, marker=mk, facecolors=SURF,
                      edgecolors=col, lw=0.9, zorder=3)
            for x, d in ((xr, c[kr]), (xp, c[kp])):
                b.plot([x - 0.09, x + 0.09], [sc * mean(d)] * 2, color=col, lw=2.2, solid_capstyle="round", zorder=4)
            top = sc * max(max(c[kr].values()), max(c[kp].values()))
            if kr == "dr":
                lab = f"{-c['g']:+.1f}"
            else:
                q = mean(c[kp]) / mean(c[kr]) if mean(c[kr]) > 0 else float("inf")
                lab = f"×{q:.0f}" if q >= 10 else f"×{q:.1f}"
            b.text(i, top + 0.03 * span, lab, ha="center", va="bottom", fontsize=8.5, color=INK)
        for x in (1.5, 3.5):
            b.axvline(x, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        b.set_xticks(range(len(S8_DROP)))
        b.set_xticklabels([f"{g}\nη {e0:g}" for n, m, g, e0, _ in S8_DROP], fontsize=8.5)
        for x, lab in ((0.5, "NCA 再生"), (2.5, "DP 10 步，t = 50"), (4.5, "DP 10 步，t = 5")):
            b.text(x, -0.17, lab, transform=b.get_xaxis_transform(), ha="center", va="top", fontsize=9, color=INK)
        b.set_xlim(-0.6, len(S8_DROP) - 0.4)
        b.set_ylim(min(vals) - 0.06 * span if kr == "dr" else 0, max(vals) + 0.14 * span)
        b.set_ylabel(ylab)
        b.grid(axis="y", color=GRID, lw=0.8)
        b.set_axisbelow(True)
        b.set_title(title, fontsize=9.5, loc="left")
    h = [Line2D([], [], color=B, marker="o", lw=2.2, ms=6, label="NCA 再生"),
         Line2D([], [], color=G, marker="^", mfc=SURF, lw=2.2, ms=6, label="DP 10 步，加噪到 t = 50（默认）"),
         Line2D([], [], color=G, marker="^", lw=2.2, ms=6, label="DP 10 步，加噪到 t = 5")]
    h += [Line2D([], [], color=INK2, marker="o", ls="none", ms=5, label="(b)(c) 原来"),
          Line2D([], [], color=INK2, marker="o", mfc=SURF, ls="none", ms=5, label="(b)(c) 去掉修正")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 0.955), ncol=5, frameon=False, fontsize=9)
    fig.text(0.06, 0.0, "(a) 每种方法在 interleave η 0.05–0.3（LiDAR σ 10 cm 上补到 0.5，第 21.17 节）、post η 0.03–0.1（left、big、random2 上到 0.3）"
             "里取 5 个种子平均最高的配置；DP 的 interleave 推完 x0 以后不重算 ε。点 = 种子，短横线 = 均值。\n"
             "(b) 去掉修正：执行的仍是引导过的计划，但下一次规划从同一个状态、同样的随机数算出的不引导的那一支接着生成；"
             "random4，解析代价，η 是跑之前定的（原来的设置下最好的）；连线 = 同一个种子。DP 的 interleave 也不重算 ε。",
             fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "s8.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "s8.png"))


def load_paths(scene, seed=0, tag="s1_main"):
    for d in ("runs", "results"):
        p = os.path.join(HERE, d, "irsim", tag, "paths", f"{scene}_seed{seed}.npz")
        if os.path.exists(p):
            return np.load(p)
    return None


def box_side(p):
    """路径从中央矩形哪一侧绕过：−1 左，+1 右（世界坐标；还没走到矩形那一排就停了的，看最后的位置）。"""
    m = np.abs(p[:, 1] - 5.0) < 0.75
    return np.sign(p[m, 0].mean() - 5.0) if m.any() else np.sign(p[-1, 0] - 5.0)


def plot_paths():
    """同一个回合上三种方法的闭环轨迹（IR-SIM，interleave 0.3，种子 0，三种方法从矩形同一侧绕过的回合）。
    第一排：random2 里第一个 NCA 成功、两种 DP 都撞的回合；第二排：left 里第一个 NCA 撞、DP 10 步成功的回合
    （这两排 margin 0.15 m）；第三排：random4 里第一个 NCA 成功、DP 10 步撞的回合（margin 0.25 m，第 21.8 节）。"""
    from matplotlib.patches import Circle, Rectangle
    plt = style()
    G = "interleave_0.3"
    picks = []
    for scene, tag, want in (
            ("random2", "s1_main", lambda s: (s["nca_warm"] == 1) & (s["dp_warm"] == 2) & (s["dp_warm10"] == 2)),
            ("left", "s1_main", lambda s: (s["nca_warm"] == 2) & (s["dp_warm10"] == 1)),
            ("random4", "s1_main_m05", lambda s: (s["nca_warm"] == 1) & (s["dp_warm10"] == 2))):
        z = load_paths(scene, tag=tag)
        if z is None:
            continue
        s = {m: z[f"{m}__{G}__status"] for m in NAME}
        # 只挑三种方法从矩形同一侧绕过的回合，免得差别其实来自选了不同的路线
        side = {m: np.array([box_side(z[f"{m}__{G}__P"][i, :z[f"{m}__{G}__nstep"][i] + 1]) for i in range(len(s[m]))])
                for m in NAME}
        same = (side["nca_warm"] == side["dp_warm"]) & (side["nca_warm"] == side["dp_warm10"])
        e = np.flatnonzero(want(s) & same)
        if len(e):
            picks.append((scene, z, int(e[0]), "margin 0.25 m" if tag.endswith("_m05") else "margin 0.15 m"))
    if not picks:
        return
    fig, ax = plt.subplots(len(picks), 3, figsize=(12, 5.0 * len(picks)), squeeze=False,
                           gridspec_kw=dict(hspace=0.16, wspace=0.08, top=0.95 if len(picks) > 2 else 0.9))
    fig.suptitle("同一个回合上的闭环轨迹（IR-SIM，0.4 秒 / 航点，加速度上限 3 m/s²，interleave η 0.3，种子 0）",
                 x=0.06, ha="left", fontsize=12, color=INK, fontweight="bold")
    for row, (scene, z, e, mg) in enumerate(picks):
        rad = float(z["radius"])
        circ = z["circ"][e]
        for col, m in enumerate(NAME):
            a = ax[row, col]
            k = f"{m}__{G}__"
            st, L = int(z[k + "status"][e]), int(z[k + "nstep"][e])
            P, REF = z[k + "P"][e, :L + 1], z[k + "REF"][e, :L]
            err = np.linalg.norm(REF - P[:L], axis=1)
            a.add_patch(Rectangle((5 - 1.1, 5 - 0.75), 2.2, 1.5, fc="#d9d8d3", ec="none", zorder=1))
            for cx, cy, cr in circ:
                c = (cx * 5 + 5, cy * 5 + 5)
                a.add_patch(Circle(c, cr * 5, fc="#d9d8d3", ec="none", zorder=1))
                a.add_patch(Circle(c, cr * 5 + rad, fc="none", ec=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1))
            plans, alive = z[k + "plans"][:, e], z[k + "plan_alive"][:, e]
            for pl, al, p0 in zip(plans, alive, z[k + "plan_pos"][:, e]):
                if al:
                    w = np.vstack([p0, pl])
                    a.plot(w[:, 0], w[:, 1], color=COL[m], lw=0.6, alpha=0.35, zorder=2)
                    a.scatter(pl[:4, 0], pl[:4, 1], s=6, color=COL[m], alpha=0.6, lw=0, zorder=3)
            a.plot(P[:, 0], P[:, 1], color=INK, lw=1.4, zorder=4)
            a.scatter([5], [9.25], marker="*", s=90, color=INK, zorder=5)
            if st == 2:
                a.scatter([P[-1, 0]], [P[-1, 1]], marker="x", s=70, color=INK, lw=2, zorder=6)
                a.annotate("碰撞", (P[-1, 0], P[-1, 1]), xytext=(8, -4), textcoords="offset points", fontsize=8.5, color=INK)
                res = f"撞了（撞前 0.5 秒内跟踪误差最大 {100 * err[max(0, L - 5):L].max():.0f} cm）"
            else:
                res = f"{'成功' if st == 1 else '超时'}（跟踪误差最大 {100 * err.max():.0f} cm）"
            a.set_title(f"{NAME[m]}\n{res}", fontsize=9.5, loc="left", color=INK)
            a.set_xlim(1.0, 9.0)
            a.set_ylim(0.3, 9.7)
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        ax[row, 0].text(-0.04, 0.5, f"{scene}，回合 {e}（{mg}）", transform=ax[row, 0].transAxes, rotation=90, ha="right",
                        va="center", fontsize=10, color=INK)
    fig.text(0.06, 0.04 if len(picks) > 1 else 0.0,
             "黑线 = 机器人实际走的路径；彩色细线 = 每次规划的 16 个航点（点 = 这次要执行的前 4 个）；灰色 = 障碍，"
             "虚线 = 障碍加上机器人半径（机器人中心进到虚线里就算碰撞）。", fontsize=8.5, color=INK2)
    fig.savefig(os.path.join(OUT, "paths.png"), dpi=160, bbox_inches="tight")
    print("写了", os.path.join(OUT, "paths.png"), [(s, e, mg) for s, _, e, mg in picks])


# ----------------------------------------------------------------------------- 第 23 节：再生时隐藏通道承不承重

H0 = "nca_warm_h0"
S9_N = {"s9_check": 1, "s9_check_teleport": 3, "s9_h0_m05": 50, "s9_h0_teleport": 60}
H_LAB = {"强": "清零以后低（强）", "弱": "清零以后低（弱）", "持平": "持平", "DP 略好": "清零以后高（弱）",
         "DP 更好": "清零以后高（强）"}
HN_LAB = {"强": "清零的 NCA 更高（强）", "弱": "清零的 NCA 更高（弱）", "持平": "持平", "DP 略好": "DP 更高（弱）",
          "DP 更好": "DP 更高（强）"}
HP_LAB = {"强": "清零的更高（强）", "弱": "清零的更高（弱）", "持平": "持平", "DP 略好": "去掉修正的更高（弱）",
          "DP 更好": "去掉修正的更高（强）"}


def hlab(o):
    return f"NCA 再生、隐藏通道清零，{o[1]} η {o[2]:g}" if o[0] == H0 else s8lab(o)


def h_txt(c, la, lb, LAB):
    """同 s8_txt，选项的名字用 hlab（清零的方法不在 olab 的表里）。"""
    return (f"{la} {100 * mean(c['da']):.1f}（{hlab(c['oa'])}）对 {lb} {100 * mean(c['db']):.1f}（{hlab(c['ob'])}）："
            f"{c['g']:+.1f} 个点，{la} 更高 {c['wa']}/{c['n']}、{lb} 更高 {c['wb']}/{c['n']}（逐种子 " +
            "、".join(f"{100 * (c['da'][s] - c['db'][s]):+.1f}" for s in sorted(c["da"]) if s in c["db"]) +
            f"）；交叉验证 {c['gc']:+.1f}，{c['wac']}/{c['n']}、{c['wbc']}/{c['n']}（两半挑中 {la}："
            f"{short(c['pa'][0])}、{short(c['pa'][1])}；{lb}：{short(c['pb'][0])}、{short(c['pb'][1])}）；"
            f"判定 {LAB[c['v']]}（全部回合上挑 {LAB[c['v1']]}，交叉验证 {LAB[c['v2']]}）")


def h0_opts(m):
    """NCA 的网格（第 21.16 节去掉修正的那组）：interleave WT_I、post WT_P。"""
    return [(m, "interleave", e) for e in WT_I] + [(m, "post", e) for e in WT_P]


def h0_rows():
    """random4、margin 0.25 m、解析代价：清零的 NCA（s9_h0_m05）、nca_warm 和 DP t = 50（s4_eta_m05）、
    去掉修正（s8_drop_m05，方法名加 @p）、DP t = 5（s6_wt5_m05，方法名加 @t5）。"""
    sc = "random4"
    return (s8_rows("s9_h0_m05", "", sc) + s8_rows("s4_eta_m05", "", sc) + s8_rows("s8_drop_m05", "p", sc) +
            s8_rows("s6_wt5_m05", "t5", sc))


def same_val(a, b):
    """逐项比较用：两边都是 nan 算相同（没有成功回合时拐折等是 nan）；列表、字典逐项比。"""
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
        return True
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_val(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_val(a[k], b[k]) for k in a)
    return a == b


def same_as(tag, ref_tag):
    """tag 里的每次评估和 ref_tag 里同样的评估逐项比（不算耗时）。返回 (都相同, 说明)。"""
    ref = {job_key(r): r for r in load(ref_tag)}
    n, diffs, n_ep = 0, [], 0
    for r in load(tag):
        o = ref.get(job_key(r))
        if o is None:
            diffs.append((job_key(r), f"`{ref_tag}` 里没有"))
            continue
        n += 1
        n_ep += len(r.get("episodes", []))
        d = sorted(k for k in set(r) | set(o) if k not in TIME_KEYS and (k in r) != (k in o) or
                   k in r and k in o and k not in TIME_KEYS and not same_val(r[k], o[k]))
        if d:
            diffs.append((job_key(r), d))
    txt = f"{n} 次评估" + (f"（含 {n_ep} 个回合的逐回合结果）" if n_ep else "")
    return n > 0 and not diffs, txt + ("逐项相同" if not diffs else f"，不同的：{diffs[:2]}")


def r_of(rows, m, sc, g, e, key="probe_r1"):
    return by_seed(rows, key, method=m, scene=sc, guide=g, eta=e)


def f3(x):
    return "–" if not np.isfinite(x) else f"{x:.3f}"


def check_h0(R):
    """第 23 节：再生前把隐藏通道清零（nca_warm_h0），只带动作通道。IR-SIM（margin 0.25 m、解析代价、开着探针）的
    random4 和 left，瞬移的计划翻转。预测和决定规则是跑之前写的。"""
    R.head("第 23 节：再生时隐藏通道承不承重（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in S9_N}
    if any(got_n[t] < S9_N[t] for t in S9_N):
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{S9_N[t]}" for t in S9_N) + "。")
        return

    def got(ok, p):                                      # 给的可能性不过一半的预测，记发生没发生（同第 21.14 节）
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    # 核对
    bad, n_dup = [], 0
    for t in S9_N:
        rows = load(t)
        n_dup += len(rows) - len({job_key(r) for r in rows})
        tele = "teleport" in t
        for r in rows:
            want = ("teleport" if tele else "irsim", None if tele else 0.05, not tele, "analytic",
                    "nca_warm" if "check" in t else H0, 50, "real")
            have = (r["sim"], r.get("margin"), bool(r.get("probe", False)), r["cost"], r["method"], r.get("warm_t", 50),
                    r.get("carry", "real"))
            if have != want or (not tele and "episodes" not in r):
                bad.append((t,) + job_key(r))
    R.row("核对：评估次数和设置", "4 组共 114 次评估；IR-SIM 的 margin 0.05、开着探针、逐回合结果都存了，瞬移不开探针；没有重复",
          "，".join(f"`{t}` {got_n[t]}" for t in S9_N) + f"；设置不对的 {len(bad)} 项" + (f"（{bad[:3]}）" if bad else "") +
          f"，重复的 {n_dup} 项", not bad and n_dup == 0)
    ok1, t1 = same_as("s9_check", "s6_probe_m05")
    ok2, t2 = same_as("s9_check_teleport", "s1_teleport")
    R.row("1. 核对：默认的 nca_warm 没变", "`s9_check` 和 `s6_probe_m05` 逐回合相同，`s9_check_teleport` 和 `s1_teleport` 逐项相同",
          f"探针：{t1}；瞬移：{t2}", ok1 and ok2)

    # 2、3：成功率（random4，各自最好的配置）
    E = h0_rows()
    c_o = s8_cmp(E, h0_opts("nca_warm"), h0_opts(H0), "random4")                 # 原来 − 清零
    c_50 = s8_cmp(E, h0_opts(H0), s8_opts("dp", WT_P), "random4")               # 清零 − DP t = 50
    c_5 = s8_cmp(E, h0_opts(H0), s8_opts("dp", WT_P, "t5"), "random4")          # 清零 − DP t = 5
    c_p = s8_cmp(E, h0_opts(H0), h0_opts("nca_warm@p"), "random4")              # 清零 − 去掉修正
    best_h = 100 * mean(c_o["db"])
    R.row("2. 清零以后最好的成功率", "80–90%", f"{best_h:.1f}%（{hlab(c_o['ob'])}）", 80 <= best_h <= 90)
    P2 = {"强": 40, "弱": 20, "持平": 40}
    R.row("2. 原来对清零（判定）", "原来更高且强约 40%，弱约 20%，持平约 40%",
          h_txt(c_o, "原来", "清零", H_LAB), f"发生的是“{H_LAB[c_o['v']]}”（给的可能性约 {P2.get(c_o['v'], 0)}%）")
    R.row("3. 清零对 DP t = 50", "清零的更高，强（约 85%）", h_txt(c_50, "清零", "DP t = 50", HN_LAB), c_50["v"] == "强")
    R.row("3. 清零对 DP t = 5", "持平或 DP 更高（约 80%）", h_txt(c_5, "清零", "DP t = 5", HN_LAB),
          c_5["v"] in ("持平", "DP 略好", "DP 更好"))
    R.note("参照（没有预测）：清零对去掉修正（`s8_drop_m05`），" + h_txt(c_p, "清零", "去掉修正", HP_LAB) + "。")

    # 逐 η 的表
    P50 = load("s6_probe_m05")
    L = ["", "random4 上逐个 η（成功率 %、绕行侧改变是 5 个种子的均值；“清零 − 原来”后面是清零更高 / 原来更高的种子数；"
         "r 是修正留下的比例，原来的只在 `s6_probe_m05` 跑过的两个 η 上有）：", "",
         "| 放法 | η | 清零 | 原来 | 清零 − 原来 | 去掉修正 | 绕行侧改变：清零 / 原来 / 去掉修正 | r：清零 / 原来 / 去掉修正 |",
         "|---|---|---|---|---|---|---|---|"]
    for g, grid in (("interleave", WT_I), ("post", WT_P)):
        for e in grid:
            h, o, p = (opt_success(E, (m, g, e)) for m in (H0, "nca_warm", "nca_warm@p"))
            gap, w, n = seed_gap(h, o)
            wo = seed_gap(o, h)[1]
            fl = [mean(by_seed(E, "pass_flips", method=m, scene="random4", guide=g, eta=e))
                  for m in (H0, "nca_warm", "nca_warm@p")]
            rr = [mean(r_of(E, H0, "random4", g, e)), mean(r_of(P50, "nca_warm", "random4", g, e)),
                  mean(r_of(E, "nca_warm@p", "random4", g, e))]
            L.append(f"| {g} | {e:g} | {100 * mean(h):.1f} | {100 * mean(o):.1f} | {gap:+.1f}（{w} / {wo}） | "
                     f"{100 * mean(p):.1f} | {' / '.join(f3(x) for x in fl)} | {' / '.join(f3(x) for x in rr)} |")
    R.L += L
    R.table = False

    # 4、8：瞬移
    T = load("s9_h0_teleport") + load("s1_teleport")
    fh, fo, fd = flips(T, H0), flips(T, "nca_warm"), flips(T, "dp_warm10")
    f5 = flips(load("s6_wt5_teleport"), "dp_warm10")
    mh = mean(fh)
    R.row("4. 计划翻转（瞬移，四个场景 × 三种引导）", "清零的在 0.008–0.05 之间",
          f"清零 {mh:.4f}，原来 {mean(fo):.4f}，DP 10 步 t = 50 {mean(fd):.3f}，t = 5 {mean(f5):.4f}；清零的逐种子 " +
          "、".join(f"{fh[s]:.4f}" for s in sorted(fh)) + f"；清零更多的种子 {seed_gap(fh, fo)[1]}/{len(fh)}",
          0.008 <= mh <= 0.05)
    R.row("4. 翻转 ≤ 0.016（不到原来的 2 倍）", "约 45%", f"{mh:.4f}", got(mh <= 0.016, 45))
    R.row("4. 翻转 ≤ 0.09（不到 DP t = 50 的 1/3）", "约 85%", f"{mh:.4f}", mh <= 0.09)
    L = ["", "瞬移（margin 0.15 m）逐个场景：成功率 %（清零 / 原来），计划翻转（清零 / 原来）：", "",
         "| 场景 | 不引导 | interleave 0.3 | post 0.1 | 翻转：不引导 | 翻转：interleave 0.3 | 翻转：post 0.1 |",
         "|---|---|---|---|---|---|---|"]
    low8 = (2.0, None)                                  # 引导时清零的最低成功率和它在哪
    for sc in SC4:
        cells, fcells = [], []
        for g, e in TELE:
            sh = by_seed(T, "success", method=H0, scene=sc, guide=g, eta=e)
            so = by_seed(T, "success", method="nca_warm", scene=sc, guide=g, eta=e)
            cells.append(f"{100 * mean(sh):.1f} / {100 * mean(so):.1f}")
            fcells.append(f"{mean(by_seed(T, 'plan_flips', method=H0, scene=sc, guide=g, eta=e)):.4f} / "
                          f"{mean(by_seed(T, 'plan_flips', method='nca_warm', scene=sc, guide=g, eta=e)):.4f}")
            if g != "none" and mean(sh) < low8[0]:
                low8 = (mean(sh), f"{sc} {g} {e:g}")
        L.append(f"| {sc} | " + " | ".join(cells + fcells) + " |")
    R.L += L
    R.table = False
    R.row("8. 瞬移的成功率", "interleave 0.3、post 0.1 下清零的在四个场景都 ≥ 98%（约 70%）",
          f"最低的是 {low8[1]}：{100 * low8[0]:.1f}%（四个场景见上表）", low8[0] >= 0.98)

    # 5：绕行侧改变（清零最好的配置）
    ob = c_o["ob"]
    pf = by_seed(E, "pass_flips", method=ob[0], scene="random4", guide=ob[1], eta=ob[2])
    pf0 = by_seed(E, "pass_flips", method="nca_warm", scene="random4", guide="interleave", eta=0.15)
    mp = mean(pf)
    R.row("5. 绕行侧改变 ≤ 0.07（清零最好的配置）", "约 60%",
          f"{hlab(ob)}：{mp:.3f}（逐种子 " + "、".join(f"{pf[s]:.3f}" for s in sorted(pf)) +
          f"）；原来最好的配置 {mean(pf0):.3f}", mp <= 0.07)
    R.row("5. 绕行侧改变 ≥ 0.12", "约 15%", f"{mp:.3f}", got(mp >= 0.12, 15))

    # 6：修正留下的比例（random4、left）
    ri = r_of(E, H0, "random4", "interleave", 0.15)
    rp = r_of(E, H0, "random4", "post", 0.05)
    R.row("6. r：interleave 0.15", "0.15–0.35",
          f"{mean(ri):.3f}（逐种子 " + "、".join(f"{ri[s]:.3f}" for s in sorted(ri)) +
          f"）；原来 {mean(r_of(P50, 'nca_warm', 'random4', 'interleave', 0.15)):.3f}", 0.15 <= mean(ri) <= 0.35)
    R.row("6. r ≥ 0.2", "约 60%", f"{mean(ri):.3f}", mean(ri) >= 0.2)
    R.row("6. r：post 0.05", "0.05–0.2",
          f"{mean(rp):.3f}（逐种子 " + "、".join(f"{rp[s]:.3f}" for s in sorted(rp)) +
          f"）；原来 {mean(r_of(P50, 'nca_warm', 'random4', 'post', 0.05)):.3f}", 0.05 <= mean(rp) <= 0.2)
    wi = sum(ri[s] > rp[s] for s in ri if s in rp)
    R.row("6. interleave 比 post 留得多", "≥ 4/5 个种子（约 75%）", f"{wi}/{len(ri)}", wi >= 4)
    S_h, S_o = probe_summary("s9_h0_m05"), probe_summary("s6_probe_m05")

    def near(S, m, sc, g, e):                            # 航点 1–4（下一段要执行的）上的 r，5 个种子合起来
        xs = [x for x in S if x["method"] == m and x["scene"] == sc and x["guide"] == g and abs(x["eta"] - e) < 1e-9]
        n = sum(sum(x["nj"][:4]) for x in xs)
        return sum(sum(x["cj"][:4]) for x in xs) / n if n else float("nan")

    L = ["", "修正留下的比例（探针；“航点 1–4”是下一段要执行的，5 个种子合起来；cos 和修正的大小是选中的对的中位数）：", "",
         "| 场景 | 配置 | r：清零 / 原来 | 航点 1–4：清零 / 原来 | cos：清零 / 原来 | 修正（cm）：清零 / 原来 | "
         "选中的对：清零 / 原来 |", "|---|---|---|---|---|---|---|"]
    for sc in ("random4", "left"):
        Es = s8_rows("s9_h0_m05", "", sc)
        for g, e in (("interleave", 0.15), ("post", 0.05)):
            v = [(mean(r_of(Es, H0, sc, g, e, k)), mean(r_of(P50, "nca_warm", sc, g, e, k)))
                 for k in ("probe_r1", "probe_cos_med", "probe_d0_cm")]
            ns = [sum(r_of(X, m, sc, g, e, "probe_sel").values()) for X, m in ((Es, H0), (P50, "nca_warm"))]
            L.append(f"| {sc} | {g} {e:g} | {v[0][0]:.3f} / {v[0][1]:.3f} | {f3(near(S_h, H0, sc, g, e))} / "
                     f"{f3(near(S_o, 'nca_warm', sc, g, e))} | {v[1][0]:.2f} / {v[1][1]:.2f} | "
                     f"{v[2][0]:.1f} / {v[2][1]:.1f} | {ns[0]} / {ns[1]} |")
    R.L += L
    R.table = False

    # 7：left
    El = s8_rows("s9_h0_m05", "", "left")
    txt7, ok7 = [], True
    for g, e in (("interleave", 0.15), ("post", 0.05)):
        h = by_seed(El, "success", method=H0, scene="left", guide=g, eta=e)
        o = by_seed(P50, "success", method="nca_warm", scene="left", guide=g, eta=e)
        gap, w, n = seed_gap(h, o)
        ok7 &= abs(gap) <= 2
        txt7.append(f"{g} {e:g}：清零 {100 * mean(h):.1f}% 对原来 {100 * mean(o):.1f}%（{gap:+.1f}，清零更高 {w}/{n}、"
                    f"原来更高 {seed_gap(o, h)[1]}/{n}）")
    R.row("7. left", "两个配置上清零和原来相差 ≤ 2 个点（约 70%）", "；".join(txt7), ok7)

    # 决定规则
    v = c_o["v"]
    d1 = ("隐藏通道对 NCA 再生的成功率承重：“一致性和留住修正不需要隐藏通道”只对 DP 成立，对 NCA 要改成“NCA 的再生用到了隐藏通道”"
          if v in ("强", "弱") else
          "再生时只带上一段计划（动作通道）就够了，隐藏通道在导航上不承重" if v == "持平" else
          "清零以后反而更高（规则里没写这种情况），照实写")
    d2 = ("random4 上对 DP t = 50 的优势在没有隐藏通道时仍在，来自不重新加噪，不来自隐藏通道" if c_50["v"] == "强" else
          f"第 3 条不成立（清零的对 DP t = 50 是“{HN_LAB[c_50['v']]}”），规则没写这种情况，照实写")
    k_f, k_p = mh / max(mean(fo), 1e-9), mp / max(mean(pf0), 1e-9)
    d3 = ("守住绕行侧不需要隐藏通道" if k_f < 2 and k_p < 2 else
          "隐藏通道承担了守住绕行侧" if mh >= 0.09 or mp >= 0.12 else "隐藏通道部分承担了守住绕行侧")
    d4 = ("修正主要靠动作通道带进下一次规划" if mean(ri) >= 0.2 else
          "NCA 的 interleave 比 post 多留的那部分有一块在隐藏通道里，第 21.12 节“隐藏通道的理由不是必要的”要改"
          if mean(ri) < 0.15 and mean(rp) >= 0.06 else "规则没有覆盖（r 在 0.15–0.2 之间，或 post 的 r 也降了），照实写")
    R.note(f"决定规则（跑之前定的）：成功率 → {d1}；对 DP t = 50 → {d2}；计划翻转和绕行侧改变（清零的分别是原来的 "
           f"{k_f:.1f} 倍和 {k_p:.1f} 倍）→ {d3}；留下的比例 → {d4}。")


# ----------------------------------------------------------------------------- 第 24 节：补三种生成器（CVAE、ACT、流匹配）

ETA_L = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)          # 0.03、0.1 是跑之前补的（第 24 节）
GVARS = ("NCA", "DP t = 50", "DP t = 5", "流匹配 t = 50", "流匹配 t = 10", "流匹配 t = 5", "CVAE", "ACT")
GNEW = ("流匹配 t = 50", "流匹配 t = 10", "流匹配 t = 5", "CVAE", "ACT")
FM_LOW = "流匹配少加噪"                                         # t = 10、5 里最好的（同第 21.14 节 DP 在所有 t 里挑）
GMETH = {"NCA": ("nca_warm",), "DP t = 50": ("dp_warm", "dp_warm_keep", "dp_warm10", "dp_warm10_keep"),
         "DP t = 5": ("dp_warm@t5", "dp_warm_keep@t5", "dp_warm10@t5", "dp_warm10_keep@t5"),
         "流匹配 t = 50": ("fm_warm10_keep",), "流匹配 t = 10": ("fm_warm10_keep@t10",), "流匹配 t = 5": ("fm_warm10_keep@t5",),
         FM_LOW: ("fm_warm10_keep@t10", "fm_warm10_keep@t5"), "CVAE": ("cvae",), "ACT": ("act",)}
GTELE = {"NCA": "nca_warm", "DP t = 50": "dp_warm10", "DP t = 5": "dp_warm10@t5", "流匹配 t = 50": "fm_warm10_keep",
         "流匹配 t = 10": "fm_warm10_keep@t10", "流匹配 t = 5": "fm_warm10_keep@t5", "CVAE": "cvae", "ACT": "act"}      # 瞬移的计划翻转用哪个方法
GM_NAME = {"nca_warm": "NCA", "dp_warm": "DP 3 步原来", "dp_warm_keep": "DP 3 步保留 ε", "dp_warm10": "DP 10 步原来",
           "dp_warm10_keep": "DP 10 步保留 ε", "fm_warm10_keep": "流匹配 10 步", "cvae": "CVAE", "act": "ACT"}
G_N = {**{f"s10_gen_m05_{sc}": 205 for sc in ETA_SCENES}, **{f"s10_fm_wt{t}_m05_{sc}": 65 for sc in ETA_SCENES for t in (10, 5)},
       "s10_gen_teleport": 140, "s10_fm_wt10_teleport": 60, "s10_fm_wt5_teleport": 60}
CARRY = {"NCA": "整个状态（动作 + 隐藏通道），不加噪", "DP t = 50": "上一段计划，加噪到 t = 50 再去噪",
         "DP t = 5": "上一段计划，加噪到 t = 5 再去噪", "流匹配 t = 50": "上一段计划，插值到 τ = 0.5 再积分",
         "流匹配 t = 10": "上一段计划，插值到 τ = 0.9 再积分", "流匹配 t = 5": "上一段计划，插值到 τ = 0.95 再积分",
         FM_LOW: "上一段计划，插值到 τ = 0.9 或 0.95", "CVAE": "z（每回合抽一次）", "ACT": "z（每回合抽一次）"}
LOWER = [("pass_flips", "绕行侧改变", 3), ("cmd_kink_x100", "航点拐折", 1), ("exec_kink_x100", "执行拐折", 1),
         ("track_max", "最大跟踪误差（cm）", 1), ("rms_jerk", "RMS 加加速度", 1), ("ms_per_plan", "毫秒/次规划", 0)]


def t5_rows(rows, t=5):
    return [dict(r, method=r["method"] + f"@t{t}") for r in rows]


def gen_rows(scene, ext=True):
    """一个场景的全部结果（IR-SIM，margin 0.25 m，解析代价）：NCA 和 DP t = 50 的 η 扫描（第 21.10、21.11 节），
    DP t = 5（random4 是 s6_wt5_m05，其余 s8_wt5_m05），流匹配 t = 50、CVAE、ACT（s10_gen_m05_<场景>），
    流匹配 t = 10、5（s10_fm_wt10_m05_<场景>、s10_fm_wt5_m05_<场景>）。t = 10、5 的方法名后面带 @t10、@t5。
    ext：带上第 25 节补跑的 ACT latent η 500、1000、3000（s11_act_lat_m05_<场景>，只有 random4、random2）；
    第 24 节的核对和图（check_gens、plot_gens）用 ext=False，保持跑完第 24 节时的样子。"""
    E = list(load_eta(scene))
    if ext:
        E += load(f"s11_act_lat_m05_{scene}")
    E += [r for r in t5_rows(load("s6_wt5_m05" if scene == "random4" else "s8_wt5_m05")) if r["scene"] == scene]
    E += load(f"s10_gen_m05_{scene}")
    E += t5_rows(load(f"s10_fm_wt10_m05_{scene}"), 10)
    E += t5_rows(load(f"s10_fm_wt5_m05_{scene}"))
    return E


def gopts(E, v, scene, guides=None):
    """方法 v 在这个场景上跑过的配置（5 个种子都有的；不引导的不算），guides 给出时只留这几种放法。"""
    c = sorted({(r["method"], r["guide"], float(r["eta"])) for r in E if r["scene"] == scene
                and r["method"] in GMETH[v] and r["guide"] != "none" and (guides is None or r["guide"] in guides)})
    return [o for o in c if len(opt_success(E, o, scene=scene)) == 5]


def gbest(E, v, scene, guides=None):
    """各自最好的配置：全部回合上挑和二折交叉验证（同第 21.10 节）。"""
    opts = gopts(E, v, scene, guides)
    if not opts:
        return None
    o, d = pick(E, opts, scene=scene)
    c, p = cv_pick(E, opts, scene)
    return dict(v=v, o=o, d=d, c=c, p=p, opts=opts)


def gcmp(a, b):
    """a 对 b（a − b）：两种挑法各按第 21.13 节的规则判（rule2：a 的位置在 NCA，b 的位置在 DP），取弱的。"""
    g, wa, _ = seed_gap(a["d"], b["d"])
    wb = seed_gap(b["d"], a["d"])[1]
    gc, wca, _ = seed_gap(a["c"], b["c"])
    wcb = seed_gap(b["c"], a["c"])[1]
    v1, v2 = rule2(g, wa, wb), rule2(gc, wca, wcb)
    return dict(g=g, wa=wa, wb=wb, v=v1, gc=gc, wca=wca, wcb=wcb, vc=v2, final=weaker(v1, v2))


def vtxt(v, a, b):
    return {"强": f"{a} 更高（强）", "弱": f"{a} 更高（弱）", "持平": "持平", "DP 略好": f"{b} 更高（弱）",
            "DP 更好": f"{b} 更高（强）"}[v]


def glab(o):
    m, g, e = o
    base_m, _, t = m.partition("@t")
    nm = GM_NAME[base_m]
    if g == "post":                                       # post 时两种实现一样
        nm = nm.replace("原来", "").replace("保留 ε", "").strip()
    return f"{nm}，{g} η {e:g}" + (f"，t = {t}" if t else "")


def unguided(v, scene, ext=True):
    """不引导的成功率 {种子: 成功率}。不引导时 margin 用不上：NCA、DP t = 50 用 s1_main；DP t = 5 是 s8_wt5_m05
    （left、big、random2），ext 时加上第 25 节补跑的 random4（s11_wt5_none_m05）。"""
    if v in ("NCA", "DP t = 50"):
        return by_seed(load("s1_main"), "success", method=GTELE[v], scene=scene, guide="none")
    if v == "DP t = 5":
        rows = load("s8_wt5_m05") + (load("s11_wt5_none_m05") if ext else [])
        return by_seed(t5_rows(rows), "success", method="dp_warm10@t5", scene=scene, guide="none")
    rows = {"流匹配 t = 5": lambda: t5_rows(load(f"s10_fm_wt5_m05_{scene}")),
            "流匹配 t = 10": lambda: t5_rows(load(f"s10_fm_wt10_m05_{scene}"), 10)}.get(v, lambda: load(f"s10_gen_m05_{scene}"))()
    return by_seed(rows, "success", method=GMETH[v][0], scene=scene, guide="none")


def gmet(E, o, key, scene):
    return by_seed(E, key, method=o[0], scene=scene, guide=o[1], eta=o[2])


def flips_g(rows, m, guides=(("none", 0.0), ("post", 0.1)), scenes=SC4):
    """瞬移的计划翻转：四个场景 × 不引导和 post 0.1（所有生成器都有的两种）平均。"""
    d = {}
    for sc in scenes:
        for g, e in guides:
            for s, v in by_seed(rows, "plan_flips", method=m, scene=sc, guide=g, eta=e).items():
                d.setdefault(s, []).append(v)
    n = len(scenes) * len(guides)
    return {s: float(np.mean(v)) for s, v in d.items() if len(v) == n}


def gen_tele():
    return (load("s1_teleport") + t5_rows(load("s6_wt5_teleport")) + load("s10_gen_teleport")
            + t5_rows(load("s10_fm_wt10_teleport"), 10) + t5_rows(load("s10_fm_wt5_teleport")))


def probe_r(v, o):
    """random4 上配置 o 的修正留下的比例 r（每个种子的 probe_r1）。NCA、DP t = 50 用 s6_probe_m05，DP t = 5 用
    s6_wt5_m05，新的三种用 s10_probe_m05 和 s10_fm_wt5_probe_m05；ACT 的 latent η 500 以上在 s11_probe_m05（第 25 节）。"""
    if v in ("NCA", "DP t = 50"):
        rows = load("s6_probe_m05")
    elif v == "DP t = 5":
        rows = t5_rows(load("s6_wt5_m05"))
    elif v in ("流匹配 t = 5", "流匹配 t = 10", FM_LOW):
        rows = t5_rows(load("s10_fm_wt5_probe_m05")) + t5_rows(load("s10_fm_wt10_probe_m05"), 10)
    else:
        rows = load("s10_probe_m05") + load("s11_probe_m05")
    return by_seed(rows, "probe_r1", method=o[0], scene="random4", guide=o[1], eta=o[2])


def gen_base():
    """gen_baselines.py 的选 β 和基础任务（runs/gens 或 results/gens）。"""
    out = {}
    for name in ("select_prereg.json", "select.json", "base.json"):
        for root in ("runs", "results"):
            p = os.path.join(HERE, root, "gens", "select" if name.startswith("select") else "", name)
            if os.path.exists(p):
                out[name] = json.load(open(p, encoding="utf-8"))
                break
    return out


def check_gens(R):
    """第 24 节：IR-SIM 里补三种生成器（流匹配 t = 50、10、5，CVAE，ACT）。预测和决定规则是跑之前写的；
    选 β 的规则、流匹配的 t = 10 和 latent 的 η 0.03、0.1 是看了选 β、核对和基础任务的结果（还没跑 IR-SIM）以后改的。"""
    R.head("第 24 节：补三种生成器（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in G_N}
    if any(got_n[t] < G_N[t] for t in G_N):
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{G_N[t]}" for t in G_N if got_n[t] < G_N[t]) + "。")
        return
    GB_ = gen_base()
    EE = {sc: gen_rows(sc, ext=False) for sc in ETA_SCENES}
    GV = GVARS + (FM_LOW,)
    B = {sc: {v: gbest(EE[sc], v, sc) for v in GV} for sc in ETA_SCENES}
    BG = {sc: {v: {fam: gbest(EE[sc], v, sc, fam) for fam in ("interleave", "latent", "post")} for v in GV}
          for sc in ETA_SCENES}
    T = gen_tele()

    def tele_m(v):                                       # 瞬移用哪个方法：流匹配少加噪按它最好的配置的 t
        return GTELE.get(v) or B["random4"][v]["o"][0]

    # ---- 新方法的 η 扫描（每个场景）
    for sc in ETA_SCENES:
        E = EE[sc]
        L = [f"**{sc}：新方法各 η 的成功率（%，5 个种子的均值）**", "", "| 方法 | 放法 | η：成功率 |", "|---|---|---|"]
        for v in GNEW:
            m = GMETH[v][0]
            for g in ("interleave", "latent", "post"):
                etas = sorted({float(r["eta"]) for r in E if r["method"] == m and r["scene"] == sc and r["guide"] == g})
                if not etas:
                    continue
                vals = {e: mean(by_seed(E, "success", method=m, scene=sc, guide=g, eta=e)) for e in etas}
                L.append(f"| {v} | {g} | " + "，".join(f"{e:g}：{100 * vals[e]:.1f}" for e in etas) + " |")
        R.note("\n".join(L))

    # ---- 决定规则 1：最好的引导对不引导
    L = ["**决定规则 1：最好的引导比不引导高多少（个点，5 个种子的均值；括号里是高 ≥ 30 个点的种子数）**", "",
         "| 方法 | " + " | ".join(ETA_SCENES) + " |", "|---|" + "---|" * len(ETA_SCENES)]
    pass1 = {}
    for v in GVARS:
        cells = []
        for sc in ETA_SCENES:
            u, b = unguided(v, sc, ext=False), B[sc][v]
            if not u or b is None:
                cells.append("–")
                continue
            k = sorted(set(u) & set(b["d"]))
            dif = 100 * np.array([b["d"][s] - u[s] for s in k])
            n30 = int((dif >= 30).sum())
            if v in GNEW:
                pass1[(v, sc)] = n30 >= 4
            cells.append(f"{100 * mean(u):.1f} → {100 * mean(b['d']):.1f}：+{dif.mean():.1f}（{n30}/{len(k)}）")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    n_pass = sum(pass1.values())
    L += ["", f"新方法 × 场景 {len(pass1)} 格里过了 {n_pass} 格" +
          ("。" if n_pass == len(pass1) else "；没过的：" + "，".join(f"{v} {sc}" for (v, sc), ok in pass1.items()
                                                                      if not ok) + "。")]
    R.note("\n".join(L))

    # ---- 各自最好的配置：成功率和对 NCA 的判定
    L = ["**各自最好的配置（全部回合上挑；括号里是交叉验证的成功率）和 NCA 减它的判定（第 21.13 节的规则，两种挑法取弱的）**",
         "", "| 场景 | 方法 | 最好的配置 | 成功率 | 交叉验证 | NCA − 它（个点） | NCA 更高 / 它更高的种子 | 判定 |",
         "|---|---|---|---|---|---|---|---|"]
    VER = {}
    for sc in ETA_SCENES:
        n = B[sc]["NCA"]
        for v in GV:
            b = B[sc][v]
            if b is None:
                continue
            if v == "NCA":
                L.append(f"| {sc} | {v} | {glab(b['o'])} | {100 * mean(b['d']):.1f}% | {100 * mean(b['c']):.1f}% | – | – | – |")
                continue
            c = gcmp(n, b)
            VER[(sc, v)] = c
            L.append(f"| {sc} | {v} | {glab(b['o'])} | {100 * mean(b['d']):.1f}% | {100 * mean(b['c']):.1f}% | "
                     f"{c['g']:+.1f}（交叉验证 {c['gc']:+.1f}） | {c['wa']} / {c['wb']} | {vtxt(c['final'], 'NCA', v)} |")
    R.note("\n".join(L))

    # ---- 特点（random4，各自最好的配置）
    sc = "random4"
    E = EE[sc]
    L = ["**生成器的特点（random4，各自最好的配置；5 个种子的均值；r 和瞬移的计划翻转见下）**", "",
         "| 方法 | 带进下一次的 | 最好的配置 | 成功率 | " + " | ".join(lab for _, lab, _ in LOWER) + " | 每次规划调用 |",
         "|---|---|---|---|" + "---|" * len(LOWER) + "---|"]
    for v in GVARS:
        b = B[sc][v]
        cells = []
        for key, _, d in LOWER:
            x = mean(gmet(E, b["o"], key, sc)) * (100 if key == "track_max" else 1)
            cells.append(f"{x:.{d}f}")
        calls = {"NCA": "10 步", "CVAE": "1" + ("（+10 次前向和反向）" if b["o"][1] == "latent" else ""),
                 "ACT": "1" + ("（+10 次前向和反向）" if b["o"][1] == "latent" else "")}.get(v, "10")
        L.append(f"| {v} | {CARRY[v]} | {glab(b['o'])} | {100 * mean(b['d']):.1f}% | " + " | ".join(cells) + f" | {calls} |")
    R.note("\n".join(L))

    # ---- r 和瞬移的计划翻转
    L = ["**修正留下的比例 r（random4，各方法最好的 interleave / latent 和最好的 post）和瞬移的计划翻转**", "",
         "| 方法 | 配置 | r | 配置 | r | 瞬移的计划翻转（不引导和 post 0.1，四个场景） |", "|---|---|---|---|---|---|"]
    RR = {}
    for v in GV:
        gi = BG[sc][v]["interleave"] or BG[sc][v]["latent"]
        gp = BG[sc][v]["post"]
        ri = probe_r(v, gi["o"]) if gi else {}
        rp = probe_r(v, gp["o"]) if gp else {}
        RR[v] = (gi, ri, gp, rp)
        fl = flips_g(T, tele_m(v))
        L.append(f"| {v} | {glab(gi['o']) if gi else '–'} | {f3(mean(ri))} | {glab(gp['o']) if gp else '–'} | "
                 f"{f3(mean(rp))} | {f3(mean(fl))} |")
    R.note("\n".join(L))

    # ---- 决定规则 3：NCA 的长处（random4，各自最好的配置）
    n = B[sc]["NCA"]
    L = ["**决定规则 3：NCA 的长处（random4，各自最好的配置；成功率按第 21.13 节的规则，其余 NCA ≥ 4/5 个种子更好才算）**", "",
         "| 对 | 成功率 | " + " | ".join(lab for key, lab, _ in LOWER if key != "ms_per_plan") + " | 瞬移的计划翻转 | r（最好的配置） |",
         "|---|---|" + "---|" * (len(LOWER) - 1) + "---|---|"]
    ADV = {}
    fl_n = flips_g(T, GTELE["NCA"])
    r_n = probe_r("NCA", n["o"])
    for v in GV[1:]:
        b = B[sc][v]
        c = VER[(sc, v)]
        cells = [vtxt(c["final"], "NCA", v)]
        ADV[(v, "success")] = c["final"] == "强"
        for key, lab, _ in LOWER:
            if key == "ms_per_plan":
                continue
            a_, b_ = gmet(E, n["o"], key, sc), gmet(E, b["o"], key, sc)
            w, k = wins(a_, b_)
            w2, _ = wins(b_, a_)
            ADV[(v, key)] = w >= 4
            cells.append(f"{w}/{k}" + ("，NCA 更好" if w >= 4 else ("，它更好" if w2 >= 4 else "")))
        fl = flips_g(T, tele_m(v))
        w, k = wins(fl_n, fl)
        w2, _ = wins(fl, fl_n)
        ADV[(v, "flips")] = w >= 4
        cells.append(f"{f3(mean(fl_n))} 对 {f3(mean(fl))}（{w}/{k}" + ("，NCA 更少）" if w >= 4 else ("，它更少）" if w2 >= 4 else "）")))
        r_b = probe_r(v, b["o"])
        if r_b:
            w, k = wins(r_b, r_n)                       # NCA 更高 = 它更低
            ADV[(v, "r")] = w >= 4
            cells.append(f"{f3(mean(r_n))} 对 {f3(mean(r_b))}（{w}/{k}" + ("，NCA 更高）" if w >= 4 else "）"))
        else:
            cells.append("–")
        L.append(f"| NCA 对 {v} | " + " | ".join(cells) + " |")
    L += ["", "（数字是 NCA 更好的种子数 / 共同的种子数；拐折、跟踪误差、加加速度和绕行侧改变越低越好，r 越高越好。）"]
    R.note("\n".join(L))

    # ---- 预测核对
    base_ = {(r["kind"], r["mode"], r["seed"]): r for r in GB_.get("base.json", [])}
    pre = GB_.get("select_prereg.json", {})
    sel_ = GB_.get("select.json", {})

    def first_ok(kind):
        return [r for (k, mo, s), r in base_.items() if k == kind]

    def got(ok, p):
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"
    if pre:
        bim = {k: [b for b, r in pre[k]["results"].items() if r["first"]["undecided"] < 0.05
                   and min(r["first"]["left"], r["first"]["right"]) > 0.35] for k in pre}
        R.row("1 选 β：两种都至少有一个 β 双峰", "约 90%", "；".join(f"{k}：{', '.join(v) or '没有'}" for k, v in bim.items()),
              all(bim.values()))
        R.row("1 选中的 β 在 1e-4 或 1e-3", "约 55%",
              "跑之前的规则：" + "，".join(f"{k} {pre[k]['beta']:g}" for k in pre)
              + (f"；改过的规则：" + "，".join(f"{k} {sel_[k]['beta']:g}" for k in sel_) if sel_ else ""),
              all(pre[k]["beta"] in (1e-4, 1e-3) for k in pre))
    fm = [r for r in base_.values() if r["kind"] == "fm"]
    if fm:
        f50 = [r for r in fm if "50" in r["mode"]]
        f5 = [r for r in fm if "t = 5，" in r["mode"]]
        fm = f50 + f5                                   # 预测只说了 t = 50、5；t = 10 是后补的
        ok = (all(r["success"] >= 0.99 for r in fm) and all(0.2 <= r["plan_flips"] <= 0.35 for r in f50)
              and all(r["plan_flips"] <= 0.02 for r in f5))
        R.row("2 流匹配基础任务：成功率都 ≥ 99%，计划翻转 t = 50 在 0.2–0.35、t = 5 ≤ 0.02", "约 75%",
              f"成功率 {100 * min(r['success'] for r in fm):.1f}–{100 * max(r['success'] for r in fm):.1f}%；计划翻转 t = 50 "
              f"{min(r['plan_flips'] for r in f50):.3f}–{max(r['plan_flips'] for r in f50):.3f}，t = 5 "
              f"{min(r['plan_flips'] for r in f5):.3f}–{max(r['plan_flips'] for r in f5):.3f}", ok)
    for kind in ("cvae", "act"):
        rs = first_ok(kind)
        if not rs:
            continue
        n97 = sum(r["success"] >= 0.97 for r in rs)
        nfl = sum(r["plan_flips"] <= 0.1 for r in rs)
        nbi = sum(r["first"]["undecided"] < 0.05 and min(r["first"]["left"], r["first"]["right"]) > 0.35 for r in rs)
        R.row(f"2 {kind} 基础任务：成功率 ≥ 97% 的种子 ≥ 4/5", "约 70%",
              f"{n97}/5（{', '.join(f'{100 * r['success']:.1f}' for r in sorted(rs, key=lambda r: r['seed']))}%）", n97 >= 4)
        R.row(f"2 {kind}：计划翻转 ≤ 0.1", "约 75%", f"{nfl}/5（最大 {max(r['plan_flips'] for r in rs):.3f}）", nfl == 5)
        R.row(f"2 {kind}：双峰的种子 ≥ 4/5", "约 75%", f"{nbi}/5", nbi >= 4)
    p16 = {k: ok for k, ok in pass1.items() if k[0] != "流匹配 t = 10"}
    R.row("3 决定规则 1 的 16 格全过（跑之前说的 4 种 × 4 个场景）", "约 80%",
          f"{sum(p16.values())}/{len(p16)}" + "".join(f"；{v} {sc_} 没过" for (v, sc_), ok in p16.items() if not ok),
          all(p16.values()))
    u4 = {v: mean(unguided(v, "random4", ext=False)) for v in GNEW if v != "流匹配 t = 10"}
    R.row("3 random4 上不引导都 ≤ 2%", "约 90%", "，".join(f"{v} {100 * x:.1f}%" for v, x in u4.items()),
          all(x <= 0.02 for x in u4.values()))
    b50, b5 = mean(B["random4"]["流匹配 t = 50"]["d"]), mean(B["random4"]["流匹配 t = 5"]["d"])
    R.row("4 流匹配 random4 最好的：t = 50 在 66–82%，t = 5 在 85–94%", "约 60%", f"{100 * b50:.1f}%，{100 * b5:.1f}%",
          0.66 <= b50 <= 0.82 and 0.85 <= b5 <= 0.94)
    c = gcmp(B["random4"]["流匹配 t = 5"], B["random4"]["流匹配 t = 50"])
    R.row("4 流匹配 t = 5 比 t = 50 高、“强”", "约 85%",
          f"{c['g']:+.1f} 个点（{c['wa']}/5），交叉验证 {c['gc']:+.1f}：{vtxt(c['final'], 't = 5', 't = 50')}", c["final"] == "强")
    c = gcmp(B["random4"][FM_LOW], B["random4"]["流匹配 t = 50"])
    R.row("4（改过的决定规则 2）流匹配少加噪最好的比 t = 50“强”", "（跑之前补的，没给可能性）",
          f"{glab(B['random4'][FM_LOW]['o'])}：{c['g']:+.1f} 个点（{c['wa']}/5），交叉验证 {c['gc']:+.1f}："
          f"{vtxt(c['final'], '少加噪', 't = 50')}", "是" if c["final"] == "强" else "否")
    c1 = gcmp(B["random4"]["流匹配 t = 50"], B["random4"]["DP t = 50"])
    c2 = gcmp(B["random4"]["流匹配 t = 5"], B["random4"]["DP t = 5"])
    c3 = gcmp(B["random4"][FM_LOW], B["random4"]["DP t = 5"])
    R.row("4 和同深度的 DP 比，t = 50、t = 5 都“持平”", "约 50%",
          f"t = 50：{c1['g']:+.1f}，{vtxt(c1['final'], '流匹配', 'DP')}；t = 5：{c2['g']:+.1f}，{vtxt(c2['final'], '流匹配', 'DP')}",
          c1["final"] == "持平" and c2["final"] == "持平")
    R.row("4（补充）流匹配少加噪最好的对 DP t = 5", "（没有预测）", f"{c3['g']:+.1f}，{vtxt(c3['final'], '流匹配', 'DP')}", "–")
    pb = {v: BG["random4"][v]["post"] for v in ("CVAE", "ACT")}
    lb = {v: BG["random4"][v]["latent"] for v in ("CVAE", "ACT")}
    R.row("5 CVAE、ACT 的 post 最好的都在 65–82%", "约 55%", "，".join(f"{v} {100 * mean(b['d']):.1f}%" for v, b in pb.items()),
          all(0.65 <= mean(b["d"]) <= 0.82 for b in pb.values()))
    R.row("5 都比 NCA 的 post 最好的（81.3%）低", "约 60%",
          "，".join(f"{v} {100 * mean(b['d']):.1f}%" for v, b in pb.items()), all(mean(b["d"]) < 0.813 for b in pb.values()))
    R.row("5 latent 最好的在 40–85%", "很没把握", "，".join(f"{v} {100 * mean(b['d']):.1f}%（{glab(b['o'])}）" for v, b in lb.items()),
          all(0.40 <= mean(b["d"]) <= 0.85 for b in lb.values()))
    for v in ("CVAE", "ACT"):
        R.row(f"5 {v}：latent 比 post 好", "约 45%", f"{100 * mean(lb[v]['d']):.1f}% 对 {100 * mean(pb[v]['d']):.1f}%",
              got(mean(lb[v]["d"]) > mean(pb[v]["d"]), 45))
    d_ac = 100 * (mean(B["random4"]["ACT"]["d"]) - mean(B["random4"]["CVAE"]["d"]))
    R.row("5 ACT 和 CVAE 最好的相差 ≤ 5 个点", "约 65%", f"ACT − CVAE = {d_ac:+.1f}", abs(d_ac) <= 5)
    ri50, ri5 = RR["流匹配 t = 50"][1], RR["流匹配 t = 5"][1]
    R.row("6 流匹配 interleave 的 r：t = 50 在 0.1–0.35、t = 5 ≥ 0.5", "约 65%", f"{f3(mean(ri50))}，{f3(mean(ri5))}",
          0.1 <= mean(ri50) <= 0.35 and mean(ri5) >= 0.5)
    R.row("6（补充）流匹配 t = 10 interleave 的 r", "（没有预测）", f3(mean(RR["流匹配 t = 10"][1])), "–")
    rl = {v: mean(RR[v][1]) for v in ("CVAE", "ACT")}
    R.row("6 latent 的 r ≥ 0.3", "约 55%", "，".join(f"{v} {f3(x)}" for v, x in rl.items()), all(x >= 0.3 for x in rl.values()))
    v50, v5 = VER[("random4", "流匹配 t = 50")], VER[("random4", "流匹配 t = 5")]
    R.row("7 成功率：NCA 对流匹配 t = 50“强”", "约 75%", f"{v50['g']:+.1f}，{vtxt(v50['final'], 'NCA', '流匹配')}", v50["final"] == "强")
    R.row("7 成功率：NCA 对流匹配 t = 5“持平”或流匹配更高", "约 80%", f"{v5['g']:+.1f}，{vtxt(v5['final'], 'NCA', '流匹配')}",
          v5["final"] in ("持平", "DP 略好", "DP 更好"))
    vl = VER[("random4", FM_LOW)]
    R.row("7（改过的决定规则 3）成功率：NCA 对流匹配少加噪最好的", "（没有预测）", f"{vl['g']:+.1f}，{vtxt(vl['final'], 'NCA', '流匹配')}", "–")
    for v in ("CVAE", "ACT"):
        c = VER[("random4", v)]
        R.row(f"7 成功率：NCA 对 {v}“强”", "约 55%", f"{c['g']:+.1f}，{vtxt(c['final'], 'NCA', v)}", c["final"] == "强")
    for v, p in (("流匹配 t = 50", 85), ("流匹配 t = 5", 15), ("CVAE", 45), ("ACT", 45)):
        ok = ADV[(v, "pass_flips")]
        R.row(f"7 绕行侧改变 NCA 比 {v} 少（≥ 4/5）", f"约 {p}%", "是" if ok else "否", ok if p > 50 else got(ok, p))
    for v in ("CVAE", "ACT"):
        a_, b_ = gmet(E, n["o"], "rms_jerk", sc), gmet(E, B[sc][v]["o"], "rms_jerk", sc)
        w, k = wins(b_, a_)
        R.row(f"7 RMS 加加速度 {v} 比 NCA 低（≥ 4/5）", "约 65%", f"{mean(b_):.1f} 对 {mean(a_):.1f}（{w}/{k}）", w >= 4)
        pp = BG[sc][v]["post"]
        ms_v, ms_n = mean(gmet(E, pp["o"], "ms_per_plan", sc)), mean(gmet(E, n["o"], "ms_per_plan", sc))
        R.row(f"7 毫秒每次规划：{v} 的 post 比 NCA 少", "约 90%", f"{ms_v:.0f} 对 {ms_n:.0f}", ms_v < ms_n)
    spread = {sc_: 100 * (max(mean(B[sc_][v]["d"]) for v in GVARS) - min(mean(B[sc_][v]["d"]) for v in GVARS))
              for sc_ in ("left", "big")}
    R.row("8 left、big 上所有方法（各自最好的）相差 ≤ 3 个点", "约 70%", "，".join(f"{k} {x:.1f}" for k, x in spread.items()),
          all(x <= 3 for x in spread.values()))

    # ---- latent 的 η 落在网格边上没有
    edge = []                                            # 网格边 = 这个场景上实际跑过的最小、最大 η（含补跑的 300）
    for v in ("CVAE", "ACT"):
        for sc_ in ETA_SCENES:
            bl = BG[sc_][v]["latent"]
            if bl:
                ran = [o[2] for o in bl["opts"]]
                if bl["o"][2] in (min(ran), max(ran)):
                    edge.append(f"{v} {sc_}（{glab(bl['o'])}，网格 {min(ran):g}–{max(ran):g}）")
    R.note("决定规则 4（latent 最好的 η 在实际跑过的网格边上）：" + ("，".join(edge) if edge else "没有") + "。")
    KL = dict({k: lab for k, lab, _ in LOWER}, success="成功率（强）", flips="瞬移的计划翻转", r="r")
    adv = [f"{v}：{KL[key]}" for (v, key), ok in ADV.items() if ok]
    R.note("决定规则 3 判定是 NCA 更好的（random4）：" + ("；".join(adv) if adv else "没有") + "。")


# ----------------------------------------------------------------------------- 第 25 节：补两组评估

S11_N = {"s11_wt5_none_m05": 5, "s11_act_lat_m05_random4": 15, "s11_act_lat_m05_random2": 15,
         "s11_probe_m05": 30, "s11_lat_b1e-3_m05": 15}


def lat_grid(rows, m, sc):
    """latent 各 η 的 {η: (成功率, 超时)}（%，5 个种子的均值；只算 5 个种子都有的 η）。"""
    out = {}
    for e in sorted({float(r["eta"]) for r in rows if r["method"] == m and r["scene"] == sc and r["guide"] == "latent"}):
        su = by_seed(rows, "success", method=m, scene=sc, guide="latent", eta=e)
        if len(su) == 5:
            out[e] = (100 * mean(su), 100 * mean(by_seed(rows, "timeout", method=m, scene=sc, guide="latent", eta=e)))
    return out


def lat_edge(g):
    """g = {η: (成功率, 超时)}：最好的 η（一样高时取小的，同 pick）、是不是跑过的最大 η、最大 η 比次大的高多少（个点）。"""
    es = sorted(g)
    best = max(es, key=lambda e: (round(g[e][0], 7), -e))
    return best, best == es[-1], (g[es[-1]][0] - g[es[-2]][0]) if len(es) > 1 else float("nan")


def check_s11(R):
    """第 25 节：补两组评估（不重训）。① DDIM t = 5 在 random4 上不引导（s11_wt5_none_m05）；② ACT（β = 1e-2）的 latent
    补 η 500、1000、3000（s11_act_lat_m05_random4、s11_act_lat_m05_random2）；③ 这三档在 random4、left 上的探针
    （s11_probe_m05）；④ β = 1e-3 的 ACT 在 random4 上补 latent η 300、1000、3000（s11_lat_b1e-3_m05，和
    s10_lat_b1e-3_m05 合起来看）。预测和决定规则是跑之前写的。"""
    R.head("第 25 节：补 DDIM t = 5 的不引导和 ACT 的 latent η（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in S11_N}
    if any(got_n[t] < S11_N[t] for t in S11_N):
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{S11_N[t]}" for t in S11_N if got_n[t] < S11_N[t]) + "。")
        return

    def got(ok, p):
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    # ---- 核对
    rows = {t: load(t) for t in S11_N}
    keys = [(t,) + job_key(r) for t in S11_N for r in rows[t]]
    ok_set = (all(abs(float(r["margin"]) - 0.05) < 1e-9 and "episodes" in r and r["sim"] == "irsim" for t in S11_N for r in rows[t])
              and all(r.get("warm_t") == 5 and r["guide"] == "none" for r in rows["s11_wt5_none_m05"])
              and all(r.get("probe") for r in rows["s11_probe_m05"]))
    R.row("核对：评估次数和设置", "5 组共 80 次评估；margin 0.05，t = 5 那组记着 warm_t = 5，探针那组开着探针，逐回合结果都存了，没有重复",
          "，".join(f"`{t}` {got_n[t]}" for t in S11_N) + ("；设置都对" if ok_set else "；设置不对")
          + ("" if len(set(keys)) == len(keys) else "；有重复"), ok_set and len(set(keys)) == len(keys) and sum(got_n.values()) == 80)
    ref = {job_key(r): r for r in rows["s11_act_lat_m05_random4"]}
    n = bad = 0
    for r in rows["s11_probe_m05"]:
        o = ref.get(job_key(r))
        if o is not None:
            n += 1
            bad += any(json.dumps(r.get(k), sort_keys=True) != json.dumps(o.get(k), sort_keys=True)
                       for k in (set(r) | set(o)) - TIME_KEYS - PROBE_KEYS)
    R.row("核对：探针里真实执行的一支", "和 `s11_act_lat_m05_random4` 逐项相同（耗时和探针的字段除外，逐回合结果也比）",
          f"{n} 次评估，{bad} 次不同", n == 15 and bad == 0)
    R.L.append("")
    R.table = False

    # ---- ① DDIM t = 5 不引导
    E4 = gen_rows("random4")
    u = unguided("DP t = 5", "random4")
    b5 = gbest(E4, "DP t = 5", "random4")
    k = sorted(set(u) & set(b5["d"]))
    dif = 100 * np.array([b5["d"][s] - u[s] for s in k])
    n30 = int((dif >= 30).sum())
    useeds = "、".join(f"{100 * u[s]:.1f}" for s in sorted(u))
    R.row("1 DDIM t = 5 不引导（random4）：均值在 0.3–3%", "约 75%", f"{100 * mean(u):.1f}%（逐种子 {useeds}）",
          0.003 <= mean(u) <= 0.03)
    R.row("1 不引导 ≤ 5%", "约 90%", f"{100 * mean(u):.1f}%", mean(u) <= 0.05)
    R.row(f"1 最好的引导（{glab(b5['o'])}，{100 * mean(b5['d']):.1f}%）比它高 ≥ 30 个点、5/5 个种子", "约 99%",
          f"+{dif.mean():.1f}（{n30}/{len(k)}）", n30 == 5)

    # ---- ② ACT（β = 1e-2）的 latent
    res = {}
    L = ["**ACT（β = 1e-2）latent 各 η 的成功率 / 超时（%，5 个种子的均值；500 以上是第 25 节补的）**", "",
         "| 场景 | η：成功率 / 超时 | 最好的（全部回合上挑） | 交叉验证两次挑中的 η | 最好的是不是跑过的最大 η | post 最好的 |",
         "|---|---|---|---|---|---|"]
    for sc in ("random4", "random2"):
        E = gen_rows(sc)
        g = lat_grid(E, "act", sc)
        bl, bp = gbest(E, "ACT", sc, ("latent",)), gbest(E, "ACT", sc, ("post",))
        best, edge, gain = lat_edge(g)
        res[sc] = dict(g=g, bl=bl, bp=bp, best=best, edge=edge, gain=gain)
        L.append(f"| {sc} | " + "，".join(f"{e:g}：{x:.1f} / {t:.1f}" for e, (x, t) in g.items())
                 + f" | η {bl['o'][2]:g}，{100 * mean(bl['d']):.1f}%（交叉验证 {100 * mean(bl['c']):.1f}%） | "
                 + "、".join(f"{o[2]:g}" for o in bl["p"])
                 + f" | {'是' if edge else '否'}（最大 η 比次大的 {gain:+.1f} 个点） | {glab(bp['o'])}，{100 * mean(bp['d']):.1f}% |")
    R.note("\n".join(L))
    R.L.append("")
    R.table = False
    r4, r2 = res["random4"], res["random2"]
    R.row("2 random4：最好的 η 是 500 或 1000", "约 55%", f"η {r4['best']:g}", r4["best"] in (500.0, 1000.0))
    R.row("2 random4：补跑后最好的成功率在 6–10%", "约 70%", f"{r4['g'][r4['best']][0]:.1f}%", 6 <= r4["g"][r4["best"]][0] <= 10)
    R.row("2 random2：最好的 η 是 500 或 1000", "约 50%", f"η {r2['best']:g}", got(r2["best"] in (500.0, 1000.0), 50))
    R.row("2 random2：最好的成功率在 29–36%", "约 60%", f"{r2['g'][r2['best']][0]:.1f}%", 29 <= r2["g"][r2["best"]][0] <= 36)
    d3000 = r2["g"][r2["best"]][0] - r2["g"][3000.0][0]
    R.row("2 random2：η 3000 比最好的低 ≥ 3 个点", "约 55%", f"低 {d3000:.1f} 个点", d3000 >= 3)
    R.row("2 两个场景上 η 3000 的超时都比 η 300 多", "约 85%",
          "，".join(f"{sc} {res[sc]['g'][300.0][1]:.1f} → {res[sc]['g'][3000.0][1]:.1f}%" for sc in res),
          all(res[sc]["g"][3000.0][1] > res[sc]["g"][300.0][1] for sc in res))
    R.row("2 两个场景上 latent 最好的都比 post 最好的低 ≥ 30 个点", "约 95%",
          "，".join(f"{sc} {100 * mean(x['bl']['d']):.1f} 对 {100 * mean(x['bp']['d']):.1f}%" for sc, x in res.items()),
          all(100 * (mean(x["bp"]["d"]) - mean(x["bl"]["d"])) >= 30 for x in res.values()))

    # ---- ③ 探针
    P = load("s10_probe_m05") + rows["s11_probe_m05"]
    L = ["**ACT latent 的修正留下的比例 r（5 个种子的均值；100、300 是第 24 节的）**", "", "| 场景 | η：r |", "|---|---|"]
    rr = {}
    for sc in ("random4", "left"):
        es = sorted({float(r["eta"]) for r in P if r["method"] == "act" and r["guide"] == "latent" and r["scene"] == sc})
        rr[sc] = {e: mean(by_seed(P, "probe_r1", method="act", scene=sc, guide="latent", eta=e)) for e in es}
        L.append(f"| {sc} | " + "，".join(f"{e:g}：{f3(x)}" for e, x in rr[sc].items()) + " |")
    R.note("\n".join(L))
    R.L.append("")
    R.table = False
    new_r = [rr["random4"][e] for e in (500.0, 1000.0, 3000.0)]
    R.row("3 random4 上 η 500、1000、3000 的 r 都在 0.5–0.8", "约 65%", "，".join(f3(x) for x in new_r),
          all(0.5 <= x <= 0.8 for x in new_r))

    # ---- ④ β = 1e-3 的 ACT
    B3 = load("s10_lat_b1e-3_m05") + rows["s11_lat_b1e-3_m05"]
    g3 = lat_grid(B3, "act", "random4")
    best3, edge3, gain3 = lat_edge(g3)
    bl3 = gbest(B3, "ACT", "random4", ("latent",))
    post3 = by_seed(B3, "success", method="act", scene="random4", guide="post", eta=0.05)
    R.note("**β = 1e-3 的 ACT，random4，latent 各 η 的成功率 / 超时（%；300 以上是第 25 节补的）**：" +
           "，".join(f"{e:g}：{x:.1f} / {t:.1f}" for e, (x, t) in g3.items()) +
           f"。最好的 η {best3:g}（交叉验证 {100 * mean(bl3['c']):.1f}%，两次挑中 " + "、".join(f"{o[2]:g}" for o in bl3["p"]) +
           f"），post 0.05 {100 * mean(post3):.1f}%。")
    R.L.append("")
    R.table = False
    R.row("4 β = 1e-3 的 ACT：最好的 latent 仍是 η 100", "约 65%", f"η {best3:g}，{g3[best3][0]:.1f}%", best3 == 100.0)
    R.row("4 补跑后最好的仍低于同一个模型的 post（78.6%）", "约 90%", f"{g3[best3][0]:.1f}% 对 {100 * mean(post3):.1f}%",
          g3[best3][0] < 100 * mean(post3))

    # ---- 决定规则
    def r2txt(x):
        if not x["edge"]:
            return f"最好的 η {x['best']:g} 在网格内部（更大的 η 更差）：拐点找到了，删掉局限里那句"
        if x["gain"] < 1:
            return f"最好的仍是最大 η {x['best']:g}，但只比次大的高 {x['gain']:.1f} 个点：写成“η 再大也不再上升”，删掉那句"
        return f"最好的仍是最大 η {x['best']:g}，比次大的高 {x['gain']:.1f} 个点：按规则在这个场景上补 η 10000"
    rb = res["random4"]["bl"]
    r_tab = mean(probe_r("ACT", rb["o"]))
    R.note("决定规则（跑之前定的）：\n\n"
           f"1. 表 2 的 DDIM t = 5、random4 填 {100 * mean(u):.1f} → {100 * mean(b5['d']):.1f}；按第 24 节决定规则 1 的判法"
           f"（≥ 30 个点、≥ 4/5 个种子）{'过了' if n30 >= 4 else '没过'}（{n30}/{len(k)}）。\n"
           + "".join(f"2. {sc}：{r2txt(x)}。\n" for sc, x in res.items())
           + f"3. 表 3 和图 2 里 ACT 的 r 用 random4 上最好的 latent（η {rb['o'][2]:g}）的探针：{f3(r_tab)}。\n"
           f"4. β = 1e-3 的 ACT：最好的 η {best3:g}，{g3[best3][0]:.1f}%；"
           + r2txt(dict(edge=edge3, best=best3, gain=gain3)).replace("删掉局限里那句", "第 5.4 节换成这个数").replace("，删掉那句", "")
           + "。")


# ----------------------------------------------------------------------------- 第 26 节：换入隐藏通道

S12_N = {"s12_swap_teleport": 240, "s12_log_m05": 20, "s12_swap_m05": 80}
SW = {"keep": "nca_warm_log", "zero": "nca_warm_h0_log", "same": "nca_warm_swap_same", "opp": "nca_warm_swap_opp"}
SW_IR = {"keep": "nca_warm", "zero": H0, "same": SW["same"], "opp": SW["opp"]}    # IR-SIM 的原来、清零用已有的结果
SW_NAME = {"keep": "原来", "zero": "清零", "same": "换入同侧", "opp": "换入反侧", "nca_warm": "原来", H0: "清零",
           SW["same"]: "换入同侧", SW["opp"]: "换入反侧"}
TELE2 = [("none", 0.0), ("post", 0.1)]            # 论文里计划翻转的口径：四个场景 × 不引导、post 0.1


def flips_on(rows, m, guides=TELE2, scenes=SC4):
    """瞬移的计划翻转：scenes × guides 平均，{种子: 次数 / 回合}。"""
    d = {}
    for sc in scenes:
        for g, e in guides:
            for s, v in by_seed(rows, "plan_flips", method=m, scene=sc, guide=g, eta=e).items():
                d.setdefault(s, []).append(v)
    n = len(scenes) * len(guides)
    return {s: float(np.mean(v)) for s, v in d.items() if len(v) == n}


def hs_on(rows, m, key, cfgs, win="w", p="hs"):
    """换入的统计（irsim_nav.NCAPlannerSwap.swap_stats）在 cfgs = [(场景, 放法, η)] 上合起来，{种子: 值}。
    比例按再生的次数加权（follow、change_sw 按换了的次数）；rel、dx 是各次评估的中位数的平均。
    p：键前缀（第 26 节 hs，第 27 节换 z 的 zs）。"""
    acc = {}
    for sc, g, e in cfgs:
        for r in sel(rows, method=m, scene=sc, guide=g, eta=e):
            n = r[f"{p}_{win}_n"]
            v = r[f"{p}_{win}_{key}"]
            w = 1.0 if key in ("rel", "dx") else n * r[f"{p}_{win}_swap"] if key in ("follow", "change_sw") else n
            if w > 0 and v is not None and np.isfinite(v):
                a = acc.setdefault(r["seed"], [0.0, 0.0])
                a[0] += w * v
                a[1] += w
    return {s: a[0] / a[1] for s, a in acc.items() if a[1] > 0}


def same_job(rows, ref, mmap):
    """rows 里方法在 mmap 里的每次评估，和 ref 里方法换成 mmap[方法] 的同一次评估逐项比（不算耗时、探针和 hs_* 的量）。"""
    idx = {job_key(r): r for r in ref}
    n, n_ep, diffs = 0, 0, []
    for r in rows:
        if r["method"] not in mmap:
            continue
        o = idx.get(job_key(dict(r, method=mmap[r["method"]])))
        if o is None:
            diffs.append((job_key(r), "没有对应的"))
            continue
        n += 1
        n_ep += len(r.get("episodes", []))
        ks = (set(r) | set(o)) - TIME_KEYS - PROBE_KEYS - {"method"}
        d = sorted(k for k in ks if not k.startswith(("hs_", "zs_", "zl_"))
                   and ((k in r) != (k in o) or not same_val(r[k], o[k])))
        if d:
            diffs.append((job_key(r), d))
    return n > 0 and not diffs, (f"{n} 次评估" + (f"（含 {n_ep} 个回合的逐回合结果）" if n_ep else "") +
                                 ("逐项相同" if not diffs else f"，不同的 {len(diffs)} 项：{diffs[:2]}"))


def lab2(la, lb):
    return {"强": f"{la}更高（强）", "弱": f"{la}更高（弱）", "持平": "持平", "DP 略好": f"{lb}更高（弱）",
            "DP 更好": f"{lb}更高（强）"}


def swlab(o):
    return f"{SW_NAME.get(o[0], o[0])}，{o[1]} η {o[2]:g}"


def sw_txt(c, la, lb):
    """s8_cmp 的结果写成一句（同 h_txt，名字用 swlab）。"""
    LAB = lab2(la, lb)
    return (f"{la} {100 * mean(c['da']):.1f}（{swlab(c['oa'])}）对 {lb} {100 * mean(c['db']):.1f}（{swlab(c['ob'])}）："
            f"{c['g']:+.1f} 个点，{la}更高 {c['wa']}/{c['n']}、{lb}更高 {c['wb']}/{c['n']}（逐种子 " +
            "、".join(f"{100 * (c['da'][s] - c['db'][s]):+.1f}" for s in sorted(c["da"]) if s in c["db"]) +
            f"）；交叉验证 {c['gc']:+.1f}，{c['wac']}/{c['n']}、{c['wbc']}/{c['n']}（两半挑中 {la}："
            f"{short(c['pa'][0])}、{short(c['pa'][1])}；{lb}：{short(c['pb'][0])}、{short(c['pb'][1])}）；"
            f"判定 {LAB[c['v']]}（全部回合上挑 {LAB[c['v1']]}，交叉验证 {LAB[c['v2']]}）")


def s12_rows():
    """random4、margin 0.25 m、解析代价：原来（s4_eta_m05 的 nca_warm）、清零（s9_h0_m05）、换入同侧和反侧（s12_swap_m05）。"""
    sc = "random4"
    keep = set(SW_IR.values())
    return [r for r in s8_rows("s4_eta_m05", "", sc) + s8_rows("s9_h0_m05", "", sc) + s8_rows("s12_swap_m05", "", sc)
            if r["method"] in keep]


def fail_split(E, m, g="interleave", e=0.15):
    """random4 上这个配置失败的回合，分成改变过绕行侧（pass_flips > 0）的和没改变过的，5 个种子合起来。"""
    a = b = 0
    for r in sel(E, method=m, scene="random4", guide=g, eta=e):
        for x in r["episodes"]:
            if x["status"] != 1:
                a += x["pass_flips"] > 0
                b += x["pass_flips"] == 0
    return a, b


def seeds_of(d, f="{:.4f}", scale=1.0):
    return "、".join(f.format(scale * d[s]) for s in sorted(d))


def check_s12(R):
    """第 26 节：再生前换入同侧 / 反侧回合的隐藏通道（irsim_nav.NCAPlannerSwap），分开“隐藏通道里的信息”和“状态陌生”。
    瞬移看计划翻转和每次再生的改变，IR-SIM（random4，margin 0.25 m）看成功率和绕行侧改变。预测和决定规则是跑之前写的。"""
    R.head("第 26 节：换入隐藏通道（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in S12_N}
    if any(got_n[t] < S12_N[t] for t in S12_N):
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{S12_N[t]}" for t in S12_N if got_n[t] < S12_N[t]) + "。")
        return

    def got(ok, p):                                      # 给的可能性不过一半的预测，记发生没发生（同第 21.14 节）
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    T, LG, SWP = load("s12_swap_teleport"), load("s12_log_m05"), load("s12_swap_m05")
    mode_of = {v: k for k, v in SW.items()}
    # ---- 核对
    bad, n_dup = [], 0
    for t, rows in (("s12_swap_teleport", T), ("s12_log_m05", LG), ("s12_swap_m05", SWP)):
        n_dup += len(rows) - len({job_key(r) for r in rows})
        tele = t.endswith("teleport")
        for r in rows:
            ok = (r["sim"] == ("teleport" if tele else "irsim") and r["cost"] == "analytic" and not r.get("probe", False)
                  and r.get("warm_t", 50) == 50 and r.get("hs_mode") == mode_of.get(r["method"])
                  and (tele or (abs(float(r["margin"]) - 0.05) < 1e-9 and "episodes" in r)))
            if not ok:
                bad.append((t,) + job_key(r))
    R.row("核对：评估次数和设置", "3 组共 340 次评估；IR-SIM 的 margin 0.05、逐回合结果都存了；都不开探针；没有重复",
          "，".join(f"`{t}` {got_n[t]}" for t in S12_N) + f"；设置不对的 {len(bad)} 项" + (f"（{bad[:3]}）" if bad else "")
          + f"，重复的 {n_dup} 项", not bad and n_dup == 0)
    ok_a, t_a = same_job(T, load("s1_teleport"), {SW["keep"]: "nca_warm"})
    ok_b, t_b = same_job(T, load("s9_h0_teleport"), {SW["zero"]: H0})
    ok_c, t_c = same_job(LG, load("s4_eta_m05"), {SW["keep"]: "nca_warm"})
    ok_d, t_d = same_job(LG, load("s9_h0_m05"), {SW["zero"]: H0})
    R.row("1. 核对：只多记录的两种和已有结果逐项相同", "四项都逐项相同",
          f"瞬移原来（`s1_teleport`）：{t_a}；瞬移清零（`s9_h0_teleport`）：{t_b}；IR-SIM 原来（`s4_eta_m05`）：{t_c}；"
          f"IR-SIM 清零（`s9_h0_m05`，那里开着探针，不比探针的量）：{t_d}", ok_a and ok_b and ok_c and ok_d)

    # ---- 2、3：换入的比例和幅度
    C2 = [(sc, g, e) for sc in SC4 for g, e in TELE2]                          # 论文的口径
    CI = [("random4", "interleave", e) for e in WT_I] + [("random4", "post", e) for e in WT_P]
    sw_t = {k: mean(hs_on(T, SW[k], "swap", C2)) for k in ("same", "opp")}
    sw_i = {k: mean(hs_on(SWP, SW[k], "swap", CI)) for k in ("same", "opp")}
    min_t = min(r["hs_w_swap"] for r in T if mode_of[r["method"]] in ("same", "opp") and r["hs_w_n"] > 0)
    min_i = min(r["hs_w_swap"] for r in SWP if r["hs_w_n"] > 0)
    R.row("2. 换入的比例（窗口里）", "瞬移 ≥ 95%、IR-SIM ≥ 90%，同侧和反侧都算（约 85%）",
          f"瞬移（论文的口径）同侧 {100 * sw_t['same']:.1f}%、反侧 {100 * sw_t['opp']:.1f}%（瞬移的 160 次换入评估里最低 "
          f"{100 * min_t:.1f}%）；IR-SIM 同侧 {100 * sw_i['same']:.1f}%、反侧 {100 * sw_i['opp']:.1f}%（最低 {100 * min_i:.1f}%）",
          min(sw_t.values()) >= 0.95 and min(sw_i.values()) >= 0.90)
    rel = {k: mean(hs_on(T, SW[k], "rel", C2)) for k in ("same", "opp")}
    dx = {k: mean(hs_on(T, SW[k], "dx", C2)) for k in ("same", "opp")}
    rel_i = {k: mean(hs_on(SWP, SW[k], "rel", CI)) for k in ("same", "opp")}
    R.row("3. 换入的幅度（窗口里的中位数）", "同侧的 rel 0.2–0.7，反侧的比同侧大、0.6–1.5（约 60%）",
          f"瞬移（论文的口径）rel 同侧 {rel['same']:.2f}、反侧 {rel['opp']:.2f}（清零相当于 1），dx 同侧 {dx['same']:.3f}、"
          f"反侧 {dx['opp']:.3f}；IR-SIM rel 同侧 {rel_i['same']:.2f}、反侧 {rel_i['opp']:.2f}",
          0.2 <= rel["same"] <= 0.7 and rel["opp"] > rel["same"] and 0.6 <= rel["opp"] <= 1.5)

    # ---- 4、5：瞬移的计划翻转和每次再生的改变
    F = {k: flips_on(T, SW[k]) for k in SW}
    F3 = {k: flips_on(T, SW[k], TELE) for k in SW}
    mf = {k: mean(F[k]) for k in SW}
    R.row("4. 计划翻转（瞬移，四个场景 × 不引导、post 0.1）：同侧 ≤ 0.128（不到清零的一半）", "约 60%",
          "原来 " + f"{mf['keep']:.4f}，清零 {mf['zero']:.4f}，同侧 {mf['same']:.4f}，反侧 {mf['opp']:.3f}；同侧逐种子 "
          + seeds_of(F["same"]) + "，反侧逐种子 " + seeds_of(F["opp"], "{:.3f}") +
          "；四个场景 × 三种引导平均：" + "、".join(f"{SW_NAME[k]} {mean(F3[k]):.4f}" for k in SW), mf["same"] <= 0.128)
    R.row("4. 同侧 ≤ 0.05", "约 40%", f"{mf['same']:.4f}", got(mf["same"] <= 0.05, 40))
    R.row("4. 反侧 ≥ 0.384（清零的 1.5 倍）", "约 50%", f"{mf['opp']:.3f}", got(mf["opp"] >= 0.384, 50))
    w_os = sum(F["opp"][s] > F["same"][s] for s in F["opp"] if s in F["same"])
    R.row("4. 反侧比同侧多", "≥ 4/5 个种子（约 80%）", f"{w_os}/{len(F['opp'])}", w_os >= 4)
    CH = {k: hs_on(T, SW[k], "change", C2) for k in SW}
    mc = {k: mean(CH[k]) for k in SW}
    fol = {k: mean(hs_on(T, SW[k], "follow", C2)) for k in ("same", "opp")}
    und = {k: mean(hs_on(T, SW[k], "undec", C2)) for k in SW}
    R.row("5. 每次再生的改变（窗口，瞬移，论文的口径）：原来和清零", "原来 ≤ 1%，清零 5–15%",
          f"原来 {100 * mc['keep']:.2f}%，清零 {100 * mc['zero']:.1f}%（逐种子 {seeds_of(CH['zero'], '{:.1f}', 100)}）",
          mc["keep"] <= 0.01 and 0.05 <= mc["zero"] <= 0.15)
    R.row("5. 同侧 ≤ 3%", "约 55%", f"{100 * mc['same']:.2f}%（逐种子 {seeds_of(CH['same'], '{:.2f}', 100)}）", mc["same"] <= 0.03)
    R.row("5. 反侧 ≥ 25%", "约 50%", f"{100 * mc['opp']:.1f}%（逐种子 {seeds_of(CH['opp'], '{:.1f}', 100)}）",
          got(mc["opp"] >= 0.25, 50))
    R.note(f"跟随供体的绕行侧（换了的再生里）：同侧 {100 * fol['same']:.1f}%（就是守住），反侧 {100 * fol['opp']:.1f}%（就是改变）。"
           "新计划没定侧的比例：" + "，".join(f"{SW_NAME[k]} {100 * und[k]:.1f}%" for k in SW) + "。")
    L = ["", "瞬移逐个场景和引导（margin 0.15 m；成功率 %、计划翻转（每回合）、窗口里每次再生的改变 %，都是 5 个种子的均值）：", "",
         "| 场景 | 引导 | 成功率：原来 / 清零 / 同侧 / 反侧 | 计划翻转：原来 / 清零 / 同侧 / 反侧 | 改变：原来 / 清零 / 同侧 / 反侧 |",
         "|---|---|---|---|---|"]
    for sc in SC4:
        for g, e in TELE:
            su = [100 * mean(by_seed(T, "success", method=SW[k], scene=sc, guide=g, eta=e)) for k in SW]
            fl = [mean(by_seed(T, "plan_flips", method=SW[k], scene=sc, guide=g, eta=e)) for k in SW]
            ch = [100 * mean(hs_on(T, SW[k], "change", [(sc, g, e)])) for k in SW]
            L.append(f"| {sc} | {g}{'' if g == 'none' else f' {e:g}'} | " + " / ".join(f"{x:.1f}" for x in su) + " | "
                     + " / ".join(f"{x:.3f}" for x in fl) + " | " + " / ".join(f"{x:.1f}" for x in ch) + " |")
    R.L += L
    R.table = False

    # ---- 6：IR-SIM，random4
    E = s12_rows()
    MM = SW_IR
    L = ["", "random4（IR-SIM，margin 0.25 m，解析代价）逐个 η：成功率 %（5 个种子的均值；同侧、反侧后面是比原来高 / 低的种子数）、"
         "绕行侧改变（每回合）和窗口里每次再生的改变：", "",
         "| 放法 | η | 原来 | 清零 | 同侧 | 反侧 | 绕行侧改变：原来 / 清零 / 同侧 / 反侧 | 改变（窗口）：同侧 / 反侧 |",
         "|---|---|---|---|---|---|---|---|"]
    for g, grid in (("interleave", WT_I), ("post", WT_P)):
        for e in grid:
            d = {k: opt_success(E, (m, g, e)) for k, m in MM.items()}

            def vs(k):
                return (f"{100 * mean(d[k]):.1f}（{seed_gap(d[k], d['keep'])[1]} / {seed_gap(d['keep'], d[k])[1]}）")
            pf = [mean(by_seed(E, "pass_flips", method=m, scene="random4", guide=g, eta=e)) for m in MM.values()]
            ch = [100 * mean(hs_on(SWP, SW[k], "change", [("random4", g, e)])) for k in ("same", "opp")]
            L.append(f"| {g} | {e:g} | {100 * mean(d['keep']):.1f} | {100 * mean(d['zero']):.1f} | {vs('same')} | {vs('opp')} | "
                     + " / ".join(f3(x) for x in pf) + f" | {ch[0]:.1f} / {ch[1]:.1f} |")
    R.L += L
    L = ["", "IR-SIM 里每次再生的改变（%，窗口 / 全程，5 个种子合起来；原来、清零来自 `s12_log_m05`）：", "",
         "| 配置 | 原来 | 清零 | 同侧 | 反侧 |", "|---|---|---|---|---|"]
    for g, e in (("interleave", 0.15), ("post", 0.05)):
        cells = []
        for k in SW:
            rows = LG if k in ("keep", "zero") else SWP
            cells.append(f"{100 * mean(hs_on(rows, SW[k], 'change', [('random4', g, e)])):.1f} / "
                         f"{100 * mean(hs_on(rows, SW[k], 'change', [('random4', g, e)], 'a')):.1f}")
        L.append(f"| {g} {e:g} | " + " | ".join(cells) + " |")
    R.L += L
    R.table = False
    i15 = {k: by_seed(E, "success", method=m, scene="random4", guide="interleave", eta=0.15) for k, m in MM.items()}
    ms = mean(i15["same"])
    R.row("6. 同侧在 interleave 0.15 上", "72–86%（约 65%）",
          f"{100 * ms:.1f}%（逐种子 {seeds_of(i15['same'], '{:.1f}', 100)}）；原来 {100 * mean(i15['keep']):.1f}%，"
          f"清零 {100 * mean(i15['zero']):.1f}%，反侧 {100 * mean(i15['opp']):.1f}%", 0.72 <= ms <= 0.86)
    c_so = s8_cmp(E, h0_opts(SW["same"]), h0_opts("nca_warm"), "random4")      # 同侧 − 原来
    c_sz = s8_cmp(E, h0_opts(SW["same"]), h0_opts(H0), "random4")             # 同侧 − 清零
    c_os = s8_cmp(E, h0_opts(SW["opp"]), h0_opts(SW["same"]), "random4")      # 反侧 − 同侧
    c_oz = s8_cmp(E, h0_opts(SW["opp"]), h0_opts(H0), "random4")              # 反侧 − 清零
    bs, bo = 100 * mean(c_so["da"]), 100 * mean(c_os["da"])
    R.row("6. 同侧最好的", "80–88%（约 60%）", f"{bs:.1f}%（{swlab(c_so['oa'])}）", 80 <= bs <= 88)
    R.row("6. 反侧最好的 ≤ 80%", "约 55%", f"{bo:.1f}%（{swlab(c_os['oa'])}）", bo <= 80)
    R.row("6. 反侧最好的比同侧最好的低", "≥ 4/5 个种子（约 70%）", sw_txt(c_os, "反侧", "同侧"), c_os["wb"] >= 4)
    pf15 = {k: by_seed(E, "pass_flips", method=m, scene="random4", guide="interleave", eta=0.15) for k, m in MM.items()}
    R.row("6. 绕行侧改变（interleave 0.15）：同侧 ≤ 0.15", "约 55%",
          f"同侧 {mean(pf15['same']):.3f}，反侧 {mean(pf15['opp']):.3f}；原来 {mean(pf15['keep']):.3f}，清零 {mean(pf15['zero']):.3f}",
          mean(pf15["same"]) <= 0.15)
    R.row("6. 反侧 ≥ 0.5", "约 50%", f"{mean(pf15['opp']):.3f}", got(mean(pf15["opp"]) >= 0.5, 50))
    g_os, w_os15, n15 = seed_gap(i15["keep"], i15["same"])                   # 原来 − 同侧
    R.row("6. 同侧在 interleave 0.15 上仍掉（比原来低 ≥ 3 个点、≥ 4/5 个种子）", "约 60%",
          f"原来 − 同侧 {g_os:+.1f} 个点，原来更高 {w_os15}/{n15}", g_os >= 3 and w_os15 >= 4)
    R.note("各自最好的配置（同第 23 节的口径，全部回合上挑和二折交叉验证，取弱的判定）：\n\n"
           f"- 同侧对原来：{sw_txt(c_so, '同侧', '原来')}\n- 同侧对清零：{sw_txt(c_sz, '同侧', '清零')}\n"
           f"- 反侧对同侧：{sw_txt(c_os, '反侧', '同侧')}\n- 反侧对清零：{sw_txt(c_oz, '反侧', '清零')}")
    fs = {k: fail_split(E, m) for k, m in MM.items()}
    R.note("interleave 0.15 上失败的回合，分成改变过绕行侧的和没改变过的（2500 个回合，5 个种子合起来；同第 23 节）："
           + "，".join(f"{SW_NAME[k]} {a + b} 个（改变过的 {a}、没改变过的 {b}）" for k, (a, b) in fs.items()) + "。")

    # ---- 决定规则
    Fz, Fs, Fo = F["zero"], F["same"], F["opp"]
    n_sz = sum(Fs[s] < Fz[s] for s in Fs if s in Fz)
    n_oz = sum(Fo[s] > Fz[s] for s in Fo if s in Fz)
    stored = n_sz >= 4 and mf["same"] <= 0.5 * mf["zero"] and n_oz >= 4 and mf["opp"] >= 1.5 * mf["zero"]
    partly = w_os >= 4 and mf["opp"] - mf["same"] >= 0.05
    v1 = "存着" if stored else ("部分" if partly else "不存")
    down = []
    if v1 == "存着" and rel["opp"] > 1.5:
        down.append(f"反侧的 rel {rel['opp']:.2f} > 1.5")
    if rel["same"] < 0.2:
        down.append(f"同侧的 rel {rel['same']:.2f} < 0.2")
    v1d = v1
    for _ in down:
        v1d = {"存着": "部分", "部分": "不存", "不存": "不存"}[v1d]
    D1 = {"存着": "论文恢复“隐藏通道守住绕行侧”，去掉“suggestive”，用换入的结果作证据；局限里那句改成已经做了",
          "部分": "论文写两组的数，保留“suggestive”一类的说法",
          "不存": "论文删掉“隐藏通道守住绕行侧”，写成清零以后翻转变多是状态被破坏了，不是丢了绕行侧"}
    g_sz, w_sz, _ = seed_gap(i15["same"], i15["zero"])                       # 同侧 − 清零
    v2 = ("状态陌生" if g_sz >= 3 and w_sz >= 4 and g_os < 3 else "这个回合自己的信息" if g_sz < 3 else "两者都有")
    D2 = {"状态陌生": "第 23 节 interleave 掉的 12 个点主要来自状态陌生",
          "这个回合自己的信息": "掉的是这个回合自己的信息（例如吸收进隐藏通道的推动），换成别的回合的不管用",
          "两者都有": "两者都有"}
    R.note("决定规则（跑之前定的）：\n\n"
           f"1. 计划翻转（论文的口径）：同侧比清零少的种子 {n_sz}/{len(Fs)}，同侧 / 清零 = {mf['same'] / mf['zero']:.2f}；"
           f"反侧比清零多的种子 {n_oz}/{len(Fo)}，反侧 / 清零 = {mf['opp'] / mf['zero']:.2f}；反侧比同侧多的种子 {w_os}/{len(Fo)}，"
           f"多 {mf['opp'] - mf['same']:.3f}。判定“{v1}”" + (f"，因为 {'、'.join(down)} 降成“{v1d}”" if down else "") +
           f"：{D1[v1d]}。\n"
           f"2. interleave 0.15：同侧 − 清零 {g_sz:+.1f} 个点（同侧更高 {w_sz}/{n15}），原来 − 同侧 {g_os:+.1f} 个点。判定“{v2}”："
           f"{D2[v2]}。\n"
           "3. 各自最好的配置上的比较见上面，论文里只用同侧、反侧最好的配置和 interleave 0.15 的数。")


GCOL = {"NCA": "#2a78d6", "DP": "#eb6834", "流匹配": "#8a5cd1", "CVAE": "#1baf7a", "ACT": "#9a7b4f"}   # 同 viz_keepout.py


# ----------------------------------------------------------------------------- 第 27 节：种子细胞里的 z

S13_N = {"s13_z_teleport": 360, "s13_zlog_m05": 10, "s13_z_m05": 225, **{f"s13_lat_m05_{sc}": 80 for sc in SC4}}
ZM = {"keep": "nca_warm_zlog", "fresh": "nca_warm_zfresh", "same": "nca_warm_zsame", "opp": "nca_warm_zopp"}
Z_NAME = {"nca_warm": "再生，z 固定", ZM["keep"]: "再生，z 固定（记录）", ZM["fresh"]: "再生，每次新 z",
          ZM["same"]: "再生，换入同侧的 z", ZM["opp"]: "再生，换入反侧的 z", "nca_fixed": "冷启动，z 固定",
          "nca_fresh": "冷启动，每次新 z"}
Z_IR = ("nca_warm", ZM["fresh"], ZM["same"], ZM["opp"], "nca_fixed", "nca_fresh")     # IR-SIM random4 上比的六种
LAT_E = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
OPP_H26 = 0.805            # 第 26 节换入反侧隐藏通道以后，窗口里每次再生的改变（瞬移，论文的口径）
Z_LAB = {"强": "a 更高（强）", "弱": "a 更高（弱）", "持平": "持平", "DP 略好": "b 更高（弱）", "DP 更好": "b 更高（强）"}


def zopts(m, guides=("interleave", "post")):
    return ([(m, "interleave", e) for e in WT_I] if "interleave" in guides else []) + \
           ([(m, "post", e) for e in WT_P] if "post" in guides else [])


def zlab(o):
    return f"{Z_NAME.get(o[0], o[0])}，{o[1]} η {o[2]:g}"


def z_txt(c, la, lb):
    """s8_cmp 的结果写成一句（同 sw_txt，名字用 zlab）。"""
    LAB = lab2(la, lb)
    return (f"{la} {100 * mean(c['da']):.1f}（{zlab(c['oa'])}）对 {lb} {100 * mean(c['db']):.1f}（{zlab(c['ob'])}）："
            f"{c['g']:+.1f} 个点，{la}更高 {c['wa']}/{c['n']}、{lb}更高 {c['wb']}/{c['n']}（逐种子 " +
            "、".join(f"{100 * (c['da'][s] - c['db'][s]):+.1f}" for s in sorted(c["da"]) if s in c["db"]) +
            f"）；交叉验证 {c['gc']:+.1f}，{c['wac']}/{c['n']}、{c['wbc']}/{c['n']}（两半挑中 {la}："
            f"{short(c['pa'][0])}、{short(c['pa'][1])}；{lb}：{short(c['pb'][0])}、{short(c['pb'][1])}）；"
            f"判定 {LAB[c['v']]}（全部回合上挑 {LAB[c['v1']]}，交叉验证 {LAB[c['v2']]}）")


def fixed_cmp(E, ma, mb, g="interleave", e=0.15, scene="random4"):
    """固定配置上 a − b 逐种子比：(差, a 更高的种子数, b 更高的种子数, 判定)。"""
    da, db = opt_success(E, (ma, g, e), scene=scene), opt_success(E, (mb, g, e), scene=scene)
    d, wa, n = seed_gap(da, db)
    wb = seed_gap(db, da)[1]
    return d, wa, wb, rule2(d, wa, wb), n


def s13_rows():
    """random4、margin 0.25 m、解析代价：再生 z 固定（s4_eta_m05 的 nca_warm），其余五种（s13_z_m05）。"""
    return [r for r in s8_rows("s4_eta_m05", "", "random4") if r["method"] == "nca_warm"] + load("s13_z_m05")


def same_unguided(rows, ref):
    """不引导时 margin 不起作用：rows 里 nca_warm 不引导的评估和 ref（s1_main）比成功、碰撞、超时、拐折和逐回合结果。"""
    keys = ("success", "collision", "timeout", "cmd_kink_x100", "exec_kink_x100", "rms_jerk", "track_max", "t_goal")
    idx = {(r["method"], r["scene"], int(r["seed"])): r for r in ref if r["guide"] == "none"}
    n, bad = 0, []
    for r in rows:
        if r["method"] != "nca_warm" or r["guide"] != "none":
            continue
        o = idx.get((r["method"], r["scene"], int(r["seed"])))
        n += 1
        if o is None or any(not same_val(r.get(k), o.get(k)) for k in keys) or (
                "episodes" in o and [(x["status"], x["steps"]) for x in r["episodes"]]
                != [(x["status"], x["steps"]) for x in o["episodes"]]):
            bad.append((r["scene"], r["seed"]))
    return n > 0 and not bad, f"{n} 次评估" + ("逐项相同" if not bad else f"，不同的 {len(bad)} 项：{bad[:3]}")


def lat_best(E, m, sc, etas=None):
    """latent 的各自最好（全部回合上挑和交叉验证），dict 同 gbest；没有 5 个种子都齐的 η 时 None。"""
    es = sorted({float(r["eta"]) for r in E if r["method"] == m and r["scene"] == sc and r["guide"] == "latent"})
    opts = [(m, "latent", e) for e in es if (etas is None or e in etas) and len(opt_success(E, (m, "latent", e), scene=sc)) == 5]
    if not opts:
        return None
    o, d = pick(E, opts, scene=sc)
    c, p = cv_pick(E, opts, sc)
    return dict(v=m, o=o, d=d, c=c, p=p, opts=opts)


def zprobe():
    for d in ("runs", "results"):
        p = os.path.join(HERE, d, "z_probe", "summary.json")
        if os.path.exists(p):
            return json.load(open(p))
    return []


def check_s13(R):
    """第 27 节：种子细胞里的 z（irsim_nav.NCAPlannerZ，z_probe.py）。① z 编码了什么；② 换不换 z（瞬移；IR-SIM random4
    的 2 × 2：冷启动 / 再生 × 每次新 z / z 固定，再生另有换入同侧 / 反侧的 z）；③ NCA 的 latent（在 z 上推）。
    预测和决定规则是跑之前写的。"""
    R.head("第 27 节：种子细胞里的 z（预测和决定规则是跑之前写的）")
    got_n = {t: len(load(t)) for t in S13_N}
    P = zprobe()
    if any(got_n[t] < S13_N[t] for t in S13_N) or len(P) < 5:
        R.note("还没跑完：" + "，".join(f"`{t}` {got_n[t]}/{S13_N[t]}" for t in S13_N if got_n[t] < S13_N[t])
               + ("" if len(P) >= 5 else f"，z_probe {len(P)}/5 个种子") + "。")
        return

    def got(ok, p):
        return ("发生了" if ok else "没发生") + f"（给的可能性约 {p}%）"

    note0 = R.note

    def note(text):                                  # 注释以后的条目另起一张表（写表头）
        note0(text)
        R.table = False
    R.note = note
    try:
        _check_s13(R, got)
    finally:
        R.note = note0


def _check_s13(R, got):
    got_n = {t: len(load(t)) for t in S13_N}
    P = zprobe()
    T, LG, ZR = load("s13_z_teleport"), load("s13_zlog_m05"), load("s13_z_m05")
    LAT = {sc: load(f"s13_lat_m05_{sc}") for sc in SC4}
    zmode = {v: k for k, v in ZM.items()}
    # ---- 核对
    bad, n_dup = [], 0
    for t, rows in [("s13_z_teleport", T), ("s13_zlog_m05", LG), ("s13_z_m05", ZR)] + [(f"s13_lat_m05_{s}", LAT[s]) for s in SC4]:
        n_dup += len(rows) - len({job_key(r) for r in rows})
        tele = t.endswith("teleport")
        for r in rows:
            ok = (r["sim"] == ("teleport" if tele else "irsim") and r["cost"] == "analytic" and not r.get("probe", False)
                  and r.get("warm_t", 50) == 50 and (r["method"] not in zmode or r.get("zs_mode") == zmode[r["method"]])
                  and (tele or (abs(float(r["margin"]) - 0.05) < 1e-9 and "episodes" in r))
                  and (r["guide"] != "latent" or "zl_a_switch" in r))
            if not ok:
                bad.append((t,) + job_key(r))
    R.row("核对：评估次数和设置", f"{len(S13_N)} 组共 {sum(S13_N.values())} 次评估；IR-SIM 的 margin 0.05、逐回合结果都存了；"
          "都不开探针；没有重复", "，".join(f"`{t}` {got_n[t]}" for t in S13_N) + f"；设置不对的 {len(bad)} 项"
          + (f"（{bad[:3]}）" if bad else "") + f"，重复的 {n_dup} 项", not bad and n_dup == 0)
    ok_a, t_a = same_job(T, load("s1_teleport"), {ZM["keep"]: "nca_warm"})
    ok_b, t_b = same_job(LG, load("s4_eta_m05"), {ZM["keep"]: "nca_warm"})
    ok_c, t_c = same_unguided([r for s in SC4 for r in LAT[s]], load("s1_main"))
    R.row("核对：zlog 和 nca_warm 逐项相同；nca_warm 不引导和 s1_main 相同", "都相同",
          f"瞬移（`s1_teleport`）：{t_a}；IR-SIM（`s4_eta_m05`）：{t_b}；不引导（`s1_main`，四个场景）：{t_c}",
          ok_a and ok_b and ok_c)

    # ---- ① z 编码了什么
    def pm(k):
        return mean({r["seed"]: r[k] for r in P})

    R.row("1. 起点处的绕行侧", "左、右各 30–65%，没定 ≤ 10%（约 75%）",
          f"左 {100 * pm('left'):.1f}%、右 {100 * pm('right'):.1f}%、没定 {100 * pm('undec'):.1f}%（逐种子左 "
          + "、".join(f"{100 * r['left']:.0f}" for r in P) + "）",
          0.30 <= pm("left") <= 0.65 and 0.30 <= pm("right") <= 0.65 and pm("undec") <= 0.10)
    R.row("2. 确定性（8 组掩码全同侧且已定的 z）", "≥ 70%（约 55%）",
          f"{100 * pm('determ'):.1f}%（逐种子 " + "、".join(f"{100 * r['determ']:.1f}" for r in P) + "）",
          got(pm("determ") >= 0.70, 55))
    R.row("3. z → 多数侧的准确率（5 折）", "线性 ≥ 90%（约 60%）；线性离上限 < 3 个点（约 60%）；最近邻比线性高 < 3 个点（约 65%）",
          f"线性 {100 * pm('lin_acc'):.1f}%（逐种子 " + "、".join(f"{100 * r['lin_acc']:.1f}" for r in P) + f"），"
          f"多数侧的占比 {100 * pm('share_mean'):.1f}%（跑之前写成“上限”，其实是单次生长的上限，预测多数侧可以超过它，"
          f"这一条按原样判，但不说明什么），最近邻 {100 * pm('knn_acc'):.1f}%；有多数侧的 z {100 * pm('maj_frac'):.1f}%",
          "；".join([got(pm("lin_acc") >= 0.90, 60), got(pm("share_mean") - pm("lin_acc") < 0.03, 60),
                    "对" if pm("knn_acc") - pm("lin_acc") < 0.03 else "错"]))
    R.row("4. 5 个位置多数侧都相同", "≥ 80%（约 60%）",
          f"{100 * pm('consist'):.1f}%（分母是 5 个位置都有多数侧的 z，平均 {pm('consist_n'):.0f} 个）",
          got(pm("consist") >= 0.80, 60))
    r2 = mean({r["seed"]: (r["r2_left"] + r["r2_right"]) / 2 for r in P})
    R.row("5. 侧以内 z 对 |x| 的 R²", "≥ 0.3（约 40%）",
          f"左 {pm('r2_left'):.2f}、右 {pm('r2_right'):.2f}（两侧平均 {r2:.2f}）", got(r2 >= 0.3, 40))
    n85 = sum(r["lin_acc"] >= 0.85 for r in P)
    if n85 >= 4 and pm("determ") >= 0.60:
        v1 = "决定" + ("，边界不是线性的" if pm("knn_acc") - pm("lin_acc") >= 0.05 else "")
    elif pm("lin_acc") < 0.70 and pm("knn_acc") < 0.70:
        v1 = "不决定"
    else:
        v1 = "部分"
    R.row("决定规则 1：z 是不是决定起点处的绕行侧", "线性 ≥ 85% 的种子 ≥ 4/5、确定性 ≥ 60% → 决定；线性和最近邻都 < 70% → 不决定",
          f"线性 ≥ 85% 的种子 {n85}/5，确定性 {100 * pm('determ'):.1f}%，最近邻 − 线性 {100 * (pm('knn_acc') - pm('lin_acc')):+.1f} 个点",
          v1)

    # ---- ② 换不换 z：瞬移
    C2 = [(sc, g, e) for sc in SC4 for g, e in TELE2]
    ch = {k: hs_on(T, ZM[k], "change", C2, p="zs") for k in ("keep", "fresh", "same", "opp")}
    fl = {k: hs_on(T, ZM[k], "follow", C2, p="zs") for k in ("fresh", "same", "opp")}
    ud = {k: hs_on(T, ZM[k], "undec", C2, p="zs") for k in ("keep", "fresh", "same", "opp")}
    rel = {k: hs_on(T, ZM[k], "rel", C2, p="zs") for k in ("fresh", "same", "opp")}
    sw = {k: hs_on(T, ZM[k], "swap", C2, p="zs") for k in ("fresh", "same", "opp")}
    FL = {m: flips_on(T, m) for m in list(ZM.values()) + ["nca_fixed", "nca_fresh"]}
    R.note("瞬移（margin 0.15 m；四个场景 × 不引导、post 0.1 合起来；改变、跟随、没定侧是窗口里的每次再生；rel 是中位数）：\n\n"
           "| 方法 | 计划翻转 | 换 z 的比例 | 改变 | 跟随换入的 z | 新计划没定侧 | rel |\n|---|---|---|---|---|---|---|\n" +
           "\n".join(f"| {Z_NAME[m]} | {mean(FL[m]):.4f}（{min(FL[m].values()):.3f}–{max(FL[m].values()):.3f}） | " +
                     (f"{100 * mean(sw[k]):.1f}% | " if k in sw else "– | ") +
                     (f"{100 * mean(ch[k]):.2f}% | " if k in ch else "– | ") +
                     (f"{100 * mean(fl[k]):.1f}% | " if k in fl else "– | ") +
                     (f"{100 * mean(ud[k]):.1f}% | " if k in ud else "– | ") +
                     (f"{mean(rel[k]):.2f} |" if k in rel else "– |")
                     for k, m in [(k, ZM[k]) for k in ("keep", "fresh", "same", "opp")] + [("cold", "nca_fixed"), ("cold", "nca_fresh")]) +
           f"\n\n参照（第 26 节）：换入反侧的隐藏通道，改变 80.5%、计划翻转 2.22；同侧 0.12%、0.0063。")
    R.row("6. 瞬移，窗口里每次再生的改变", "zsame ≤ 1%（约 80%）；zopp ≤ 26.8%（约 85%）；zfresh 在两者之间（约 75%）",
          f"zsame {100 * mean(ch['same']):.2f}%，zopp {100 * mean(ch['opp']):.2f}%（逐种子 {seeds_of(ch['opp'], '{:.1f}', 100)}），"
          f"zfresh {100 * mean(ch['fresh']):.2f}%；zlog {100 * mean(ch['keep']):.2f}%",
          "；".join(["对" if mean(ch["same"]) <= 0.01 else "错", "对" if mean(ch["opp"]) <= 0.268 else "错",
                    "对" if mean(ch["same"]) <= mean(ch["fresh"]) <= mean(ch["opp"]) else "错"]))
    R.row("7. 瞬移的计划翻转（论文的口径）", "zsame ≤ 0.02（约 70%）；zopp 在 0.024–0.74（约 60%）",
          f"zsame {mean(FL[ZM['same']]):.4f}，zopp {mean(FL[ZM['opp']]):.4f}，zfresh {mean(FL[ZM['fresh']]):.4f}；"
          f"冷启动 z 固定 {mean(FL['nca_fixed']):.4f}、每次新 z {mean(FL['nca_fresh']):.4f}",
          "；".join([got(mean(FL[ZM["same"]]) <= 0.02, 70), got(0.024 <= mean(FL[ZM["opp"]]) <= 0.74, 60)]))
    n_low = sum(v <= 0.268 for v in ch["opp"].values())
    n_high = sum(v >= 0.5 for v in ch["opp"].values())
    v2 = "不管了" if n_low >= 4 else ("还管" if n_high >= 4 else "部分")
    R.row("决定规则 2：长出来以后 z 还管不管绕行侧", "zopp 的改变 ≤ 26.8% 的种子 ≥ 4/5 → 不管了；≥ 50% 的种子 ≥ 4/5 → 还管",
          f"≤ 26.8% 的种子 {n_low}/5，≥ 50% 的 {n_high}/5（zopp {100 * mean(ch['opp']):.1f}%，第 26 节反侧隐藏通道 80.5%）", v2)

    # ---- ② 换不换 z：IR-SIM random4
    E = s13_rows()
    row = []
    for m in Z_IR:
        si = [opt_success(E, (m, "interleave", e)) for e in WT_I]
        sp = [opt_success(E, (m, "post", e)) for e in WT_P]
        un = (by_seed(load("s1_main"), "success", method="nca_warm", scene="random4", guide="none") if m == "nca_warm"
              else by_seed(ZR, "success", method=m, scene="random4", guide="none"))
        best = max(si + sp, key=lambda d: round(mean(d), 9))
        pf = [mean(by_seed(E, "pass_flips", method=m, scene="random4", guide=g, eta=e)) for g, e in (("interleave", 0.15), ("post", 0.05))]
        zc = ([mean(hs_on(E, m, "change", [("random4", g, e)], p="zs")) for g, e in (("interleave", 0.15), ("post", 0.05))]
              if m in zmode else None)
        row.append(f"| {Z_NAME[m]} | {100 * mean(un):.1f} | " + " / ".join(
            (f"**{100 * mean(d):.1f}**" if d is best else f"{100 * mean(d):.1f}") for d in si) + " | " + " / ".join(
            (f"**{100 * mean(d):.1f}**" if d is best else f"{100 * mean(d):.1f}") for d in sp) +
            f" | {pf[0]:.3f} / {pf[1]:.3f} | " + (f"{100 * zc[0]:.1f}% / {100 * zc[1]:.1f}%" if zc else "–") + " |")
    R.note("IR-SIM random4（margin 0.25 m，解析代价；成功率 %，5 个种子的均值，每一行最好的加粗；“再生，z 固定”来自 `s4_eta_m05`，"
           "它的不引导来自 `s1_main`；绕行侧改变是每回合的次数，改变是窗口里每次再生换侧的比例，都写 interleave 0.15 / post 0.05）：\n\n"
           "| 方法 | 不引导 | interleave η 0.05 / 0.1 / 0.15 / 0.2 / 0.3 | post η 0.03 / 0.05 / 0.1 | 绕行侧改变 | 改变 |\n"
           "|---|---|---|---|---|---|\n" + "\n".join(row))
    cmp = {}
    for a, b in (("nca_warm", ZM["same"]), ("nca_warm", ZM["opp"]), ("nca_warm", ZM["fresh"]), ("nca_fixed", "nca_fresh"),
                 ("nca_warm", "nca_fixed"), (ZM["fresh"], "nca_fresh")):
        cmp[(a, b)] = s8_cmp(E, zopts(a), zopts(b), "random4")
    for (a, b), c in cmp.items():
        d, wa, wb, v, n = fixed_cmp(E, a, b)
        R.note(f"- {z_txt(c, Z_NAME[a], Z_NAME[b])}。interleave 0.15：{d:+.1f} 个点，"
               f"{Z_NAME[a]}更高 {wa}/{n}、{Z_NAME[b]}更高 {wb}/{n}，{lab2(Z_NAME[a], Z_NAME[b])[v]}。")
    R.row("8a. zsame 对再生 z 固定（各自最好的）", "持平（约 60%）", lab2("z 固定", "zsame")[cmp[("nca_warm", ZM["same"])]["v"]],
          cmp[("nca_warm", ZM["same"])]["v"] == "持平")
    R.row("8b. zopp 对再生 z 固定", "z 固定更高、强（约 55%）", lab2("z 固定", "zopp")[cmp[("nca_warm", ZM["opp"])]["v"]],
          cmp[("nca_warm", ZM["opp"])]["v"] == "强")
    R.row("8c. zfresh 对再生 z 固定", "z 固定更高，弱或强（约 50%）", lab2("z 固定", "zfresh")[cmp[("nca_warm", ZM["fresh"])]["v"]],
          got(cmp[("nca_warm", ZM["fresh"])]["v"] in ("强", "弱"), 50))
    R.row("8d. 冷启动 z 固定对每次新 z", "z 固定更高、强（约 60%）", lab2("z 固定", "新 z")[cmp[("nca_fixed", "nca_fresh")]["v"]],
          cmp[("nca_fixed", "nca_fresh")]["v"] == "强")
    R.row("8e. 再生对冷启动 z 固定", "再生更高、强（约 70%）", lab2("再生", "冷启动")[cmp[("nca_warm", "nca_fixed")]["v"]],
          cmp[("nca_warm", "nca_fixed")]["v"] == "强")

    # ---- ③ NCA 的 latent
    lat_rows, nca_lat, verdicts, edges, rule1 = [], {}, {}, [], {}
    for sc in SC4:
        G = gen_rows(sc) + LAT[sc]
        for m in ("nca_warm", "nca_fixed"):
            g = lat_grid(LAT[sc], m, sc)
            un = by_seed(LAT[sc], "success", method=m, scene=sc, guide="none")
            b = lat_best(G, m, sc)
            nca_lat[(m, sc)] = b
            es = sorted(g)
            if b and b["o"][2] in (es[0], es[-1]):
                edges.append((m, sc, b["o"][2]))
            lat_rows.append(f"| {sc} | {Z_NAME[m]} | {100 * mean(un):.1f} | " + " | ".join(
                (f"**{g[e][0]:.1f}**" if b and e == b["o"][2] else f"{g[e][0]:.1f}") + (f"（{g[e][1]:.0f}）" if g[e][1] >= 1 else "")
                for e in es) + " |")
            if m == "nca_warm" and b:
                dg, wa, _ = seed_gap(b["d"], un)
                dgc, wac, _ = seed_gap(b["c"], un)
                rule1[sc] = (100 * mean(un), 100 * mean(b["d"]), wa, sum(100 * (b["d"][s] - un[s]) >= 30 for s in un))
        for v in ("CVAE", "ACT"):
            nca_lat[(v, sc)] = gbest(G, v, sc, guides=("latent",))
        nca_lat[("NCA post", sc)] = gbest(G, "NCA", sc, guides=("post",))
        nca_lat[("NCA", sc)] = gbest(G, "NCA", sc)
    es_all = sorted({float(r["eta"]) for sc in SC4 for r in LAT[sc] if r["guide"] == "latent"})
    R.note("NCA 的 latent（IR-SIM，margin 0.25 m；成功率 %，5 个种子的均值，括号里是 ≥ 1% 的超时；每一行最好的加粗）：\n\n"
           "| 场景 | 方法 | 不引导 | " + " | ".join(f"η {e:g}" for e in es_all) + " |\n|---|---|---|" + "---|" * len(es_all) + "\n" +
           "\n".join(lat_rows))
    tbl = []
    for sc in SC4:
        cells = []
        for k in (("nca_warm", sc), ("nca_fixed", sc), ("CVAE", sc), ("ACT", sc), ("NCA post", sc), ("NCA", sc)):
            b = nca_lat[k]
            cells.append(f"{100 * mean(b['d']):.1f}（{b['o'][1]} {b['o'][2]:g}；交叉验证 {100 * mean(b['c']):.1f}）" if b else "–")
        tbl.append(f"| {sc} | " + " | ".join(cells) + " |")
    R.note("各自最好的配置（%，5 个种子的均值）：\n\n| 场景 | NCA 再生 latent | NCA 冷启动 z 固定 latent | CVAE latent | ACT latent | "
           "NCA post | NCA 最好的（interleave、post） |\n|---|---|---|---|---|---|---|\n" + "\n".join(tbl))
    for sc in SC4:
        a = nca_lat[("nca_warm", sc)]
        for k in ("NCA post", "CVAE", "ACT", "nca_fixed"):
            b = nca_lat[(k, sc)]
            verdicts[(k, sc)] = gcmp(a, b)
        c = verdicts[("NCA post", sc)]
        R.note(f"- {sc}：NCA 再生 latent 对 NCA post {c['g']:+.1f} 个点（{c['wa']}/{c['wb']}），{vtxt(c['final'], 'latent', 'post')}；"
               f"对 CVAE latent {verdicts[('CVAE', sc)]['g']:+.1f}（{verdicts[('CVAE', sc)]['wa']}/{verdicts[('CVAE', sc)]['wb']}），"
               f"{vtxt(verdicts[('CVAE', sc)]['final'], 'NCA', 'CVAE')}；对 ACT latent {verdicts[('ACT', sc)]['g']:+.1f}"
               f"（{verdicts[('ACT', sc)]['wa']}/{verdicts[('ACT', sc)]['wb']}），{vtxt(verdicts[('ACT', sc)]['final'], 'NCA', 'ACT')}；"
               f"对冷启动 z 固定 latent {verdicts[('nca_fixed', sc)]['g']:+.1f}（{verdicts[('nca_fixed', sc)]['wa']}/"
               f"{verdicts[('nca_fixed', sc)]['wb']}），{vtxt(verdicts[('nca_fixed', sc)]['final'], '再生', '冷启动')}。")
    bw, bf = nca_lat[("nca_warm", "random4")], nca_lat[("nca_fixed", "random4")]
    R.row("9. random4 latent 最好的", "nca_warm 10–40%（约 55%）；nca_fixed 5–35%（约 55%）",
          f"nca_warm {100 * mean(bw['d']):.1f}%（η {bw['o'][2]:g}），nca_fixed {100 * mean(bf['d']):.1f}%（η {bf['o'][2]:g}）",
          "；".join([got(0.10 <= mean(bw["d"]) <= 0.40, 55), got(0.05 <= mean(bf["d"]) <= 0.35, 55)]))
    c = verdicts[("NCA post", "random4")]
    R.row("10. NCA latent 对 NCA post（random4）", "post 更高、强（约 95%）", vtxt(c["final"], "latent", "post") + f"（{c['g']:+.1f}）",
          c["final"] == "DP 更好")
    c = verdicts[("CVAE", "random4")]
    R.row("11. NCA 再生 latent 对 CVAE latent（random4）", "NCA 更高、强（约 45%）", vtxt(c["final"], "NCA", "CVAE") + f"（{c['g']:+.1f}）",
          got(c["final"] == "强", 45))
    n30 = sum(v[3] >= 4 for v in rule1.values())
    R.row("12. latent 最好的比不引导高 ≥ 30 个点、≥ 4/5 个种子的场景数（nca_warm）", "≤ 2（约 60%）",
          f"{n30}/4（" + "，".join(f"{sc} {v[0]:.1f} → {v[1]:.1f}（{v[3]}/5）" for sc, v in rule1.items()) + "）", got(n30 <= 2, 60))
    sw_w = mean({r["seed"]: r["zl_w_switch"] for r in sel(LAT["random4"], method="nca_warm", scene="random4", guide="latent",
                                                         eta=bw["o"][2])})
    R.row("13. 再生时推动让计划换侧（窗口里，random4 最好的 η）", "≤ 5%（约 70%）", f"{100 * sw_w:.1f}%", got(sw_w <= 0.05, 70))
    R.row("14. 最好的 η 在网格边上、要补一档", "至少一个（约 40%）",
          "，".join(f"{Z_NAME[m]} {sc} η {e:g}" for m, sc, e in edges) if edges else "没有", got(bool(edges), 40))
    R.note("决定规则 4：表 2 里 NCA 的 latent 填再生 latent 各场景最好的：" +
           "，".join(f"{sc} {100 * mean(nca_lat[('nca_warm', sc)]['d']):.1f}%" for sc in SC4) +
           "。NCA latent 对 NCA post 和对 CVAE、ACT latent 的判定见上面逐场景的几行；论文只把“强”写成结论。" +
           ("补了一档的 η 仍在边上的要加说明。" if edges else ""))


def gcol(v):
    return GCOL[v.split(" t = ")[0]]


def plot_gens():
    """第 24 节的图 gens.png：(a) random4 上不引导和各自最好的引导；(b) 四个场景各自最好的成功率；
    (c) random4 上最好的配置的绕行侧改变；(d) 修正留下的比例 r 和瞬移的计划翻转。"""
    if any(len(load(t)) < n for t, n in G_N.items()):
        return
    EE = {sc: gen_rows(sc, ext=False) for sc in ETA_SCENES}
    B = {sc: {v: gbest(EE[sc], v, sc) for v in GVARS} for sc in ETA_SCENES}
    T = gen_tele()
    plt = style()
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 9.6))
    fig.subplots_adjust(hspace=0.55, wspace=0.22, top=0.88, bottom=0.1)
    fig.suptitle("五种生成器 × 热启动深度：不引导都撞，引导后都能避开；差别在怎么把上一段计划带进下一次"
                 "（IR-SIM，margin 0.25 m，种子 0–4，每种方式 500 回合）", x=0.06, y=0.99, ha="left", fontsize=11.5,
                 color=INK, fontweight="bold")
    xs = np.arange(len(GVARS))
    labels = [v.replace(" t = ", "\nt = ") for v in GVARS]

    def seeds(a, x, d, v, scale=100, hollow=False):
        y = np.array([d[s] for s in sorted(d)], float) * scale
        if not len(y):
            return
        c = gcol(v)
        a.scatter(np.full(len(y), x) + np.linspace(-0.08, 0.08, len(y)), y, s=14, lw=1.0, zorder=3,
                  facecolor="none" if hollow else c, edgecolor=c, alpha=0.8)
        a.plot([x - 0.18, x + 0.18], [y.mean()] * 2, color=c, lw=2.4, solid_capstyle="round", zorder=4)
    # (a)
    a = ax[0, 0]
    for i, v in enumerate(GVARS):
        seeds(a, i - 0.2, unguided(v, "random4", ext=False), v, hollow=True)
        seeds(a, i + 0.2, B["random4"][v]["d"], v)
        a.text(i + 0.2, 100 * mean(B["random4"][v]["d"]) + 4, f"{100 * mean(B['random4'][v]['d']):.1f}", ha="center",
               fontsize=8, color=INK2)
    a.set_xticks(xs)
    a.set_xticklabels(labels, fontsize=8.5)
    a.set_ylim(-4, 104)
    a.set_ylabel("成功率（%）")
    a.set_title("(a) random4（四个没见过的圆）：空心 = 不引导，实心 = 各自最好的引导\nDP t = 5 在 random4 上没跑不引导",
                fontsize=9.5, loc="left")
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    # (b)
    a = ax[0, 1]
    w = 0.11
    for i, v in enumerate(GVARS):
        for j, sc in enumerate(ETA_SCENES):
            y = 100 * mean(B[sc][v]["d"])
            a.scatter(j + (i - (len(GVARS) - 1) / 2) * w, y, s=26, color=gcol(v), edgecolor=gcol(v), zorder=3,
                      facecolor="none" if v.endswith("50") else gcol(v), lw=1.2)
    a.set_xticks(range(len(ETA_SCENES)))
    a.set_xticklabels([f"{sc}\n（{N_CIRC[sc]} 个圆）" for sc in ETA_SCENES], fontsize=8.5)
    a.set_ylabel("各自最好的成功率（%，5 个种子的均值）")
    a.set_title("(b) 四个场景：圆越多，生成器之间的差别越大（空心 = t = 50）\n每个场景里从左到右：NCA、DP t = 50、DP t = 5、"
                "流匹配 t = 50、t = 10、t = 5、CVAE、ACT", fontsize=9.5, loc="left")
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    # (c)
    a = ax[1, 0]
    for i, v in enumerate(GVARS):
        b = B["random4"][v]
        seeds(a, i, gmet(EE["random4"], b["o"], "pass_flips", "random4"), v, scale=1)
    a.set_yscale("symlog", linthresh=0.01)
    a.set_xticks(xs)
    a.set_xticklabels(labels, fontsize=8.5)
    a.set_ylabel("每回合次数")
    a.set_title("(c) random4，各自最好的配置：离圆 2.5 m 以内改变绕行侧的次数", fontsize=9.5, loc="left")
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    # (d)
    a = ax[1, 1]
    for i, v in enumerate(GVARS):
        gi = gbest(EE["random4"], v, "random4", ("interleave",)) or gbest(EE["random4"], v, "random4", ("latent",))
        seeds(a, i - 0.2, probe_r(v, gi["o"]) if gi else {}, v, scale=1)
        seeds(a, i + 0.2, flips_g(T, GTELE[v]), v, scale=1, hollow=True)
    a.set_xticks(xs)
    a.set_xticklabels(labels, fontsize=8.5)
    a.set_ylabel("比例 / 每回合次数")
    a.set_title("(d) 实心 = 修正留下的比例 r（random4，最好的 interleave / latent）；\n空心 = 瞬移的计划翻转（四个场景，不引导和 post 0.1）",
                fontsize=9.5, loc="left")
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "gens.png"), dpi=150)
    plt.close(fig)


def main():
    R = Report()
    R.L.append("# 第 21 节的预测核对（viz_irsim.py 生成）")
    check_sanity(R)
    check_dp10(R)
    check_main(R)
    check_fast(R)
    check_lidar(R)
    check_moving(R)
    explore_margin(R)
    check_random4(R)
    check_keep(R)
    check_eta(R)
    check_eta_other(R)
    check_retain(R)
    check_t10(R)
    check_t5(R)
    check_margin(R)
    check_s8(R)
    check_s8b(R)
    check_h0(R)
    check_gens(R)
    check_s11(R)
    check_s12(R)
    check_s13(R)
    os.makedirs(OUT, exist_ok=True)
    text = "\n".join(R.L) + "\n"
    with open(os.path.join(OUT, "checks.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    plot()
    plot_paths()
    plot_keep()
    plot_eta()
    plot_eta_scenes()
    plot_retain()
    plot_margin()
    plot_s8()
    plot_gens()


if __name__ == "__main__":
    main()
