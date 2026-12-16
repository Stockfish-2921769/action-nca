#!/usr/bin/env python3
"""
第 27 节 ①：种子细胞里的 z 编码了什么（NOTES.md 第 27 节）。只用模型，不跑闭环，本地 CPU 几分钟。
模型同第 23、26 节：runs/precision/w1_seed<s>/nca_latent.pt（没有时读 checkpoints/precision/）。

对每个种子：抽 N 个 z ~ N(0, I)（numpy 种子 [2701, s]），在起点前的直线段上取 5 个位置（x = 0，
y = −0.85、−0.75、−0.65、−0.55、−0.45；示范在 y < −0.4 时还没开始绕），每个 (z, 位置) 用 R 组不同的随机更新掩码
各冷启动 32 步，记第一段计划的绕行侧（同 irsim_nav.plan_side：最后一个航点 |x| ≤ 0.03 算没定）和最后一个航点的 x。
量：
  1. 起点处（y = −0.85）左 / 右 / 没定的比例（全部 N × R 次生长）；
  2. 确定性：同一个 z 的 R 组掩码绕行侧全部相同且已定的 z 的比例；
  3. 线性可分：用 z 预测起点处的多数侧（R 组里占多数的已定侧；没有多数的去掉），逻辑回归，5 折交叉验证的准确率；
     对照：最近邻（k = 15，欧氏距离）的交叉验证准确率，看边界是不是非线性；
     多数侧在 R 组里的平均占比：这是“用 z 预测单次生长的侧”的上限（掩码本身的随机性）；预测的是多数侧，准确率可以超过它
     （跑之前写成了“读 z 的上限”，定义错了，看过结果后改的说明，见 NOTES 第 27 节）；
  4. 跨位置一致：同一个 z 在 5 个位置上都有多数侧、而且都相同的比例（分母是 5 个位置都有多数侧的 z）；
  5. 侧以内：每一侧里用 z 线性回归 |最后一个航点的 x|（起点处 R 组的均值，绕得多远），5 折交叉验证的 R²。
输出 results/z_probe/summary.md、summary.json、z_probe.png（每个种子：起点处最后一个航点的 x 对 z 在逻辑回归方向上的投影）。

用法
  python z_probe.py                    # 种子 0–4，N = 4096，R = 8
  python z_probe.py --n 1024 --seeds 0 # 快速试一下
"""
import argparse
import json
import os

import numpy as np
import torch

import action_nca as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "z_probe")
YS = (-0.85, -0.75, -0.65, -0.55, -0.45)
SIDE_TOL = 0.03          # 同 irsim_nav.SIDE_TOL
KNN = 15


def load_model(seed):
    for root in ("runs", "checkpoints"):
        p = os.path.join(HERE, root, "precision", f"w1_seed{seed}", "nca_latent.pt")
        if os.path.exists(p):
            m = A.ActionNCA()
            m.load_state_dict(torch.load(p, map_location="cpu"))
            return m.eval(), p
    raise FileNotFoundError(f"找不到 w1_seed{seed} 的模型（runs/precision/ 或 checkpoints/precision/）")


@torch.no_grad()
def first_plans(m, z, y, R, gen, chunk=2048):
    """z：(N, 4)。返回 (N, R) 的最后一个航点 x。每组掩码用 gen 抽，和全局随机数无关。"""
    N = len(z)
    x_end = np.zeros((N, R), np.float32)
    zt = torch.from_numpy(z.astype(np.float32))
    for r in range(R):
        for c0 in range(0, N, chunk):
            zz = zt[c0:c0 + chunk]
            o = torch.tensor([[0.0, y]], dtype=torch.float32).repeat(len(zz), 1)
            masks = (torch.rand(32, len(zz), 1, A.T_P, generator=gen) < m.fire_rate).float()
            s = m.grow(m.blank(o), o, zz, 32, masks=masks)
            x_end[c0:c0 + chunk, r] = s[:, 0, -1].numpy()
    return x_end


def side_of(x):
    return np.where(np.abs(x) > SIDE_TOL, np.sign(x), 0.0)


def majority(side):
    """(N, R) → 多数侧（已定的票里过半，且多于没定的票），没有多数时 0；以及多数侧的占比。"""
    left, right = (side < 0).sum(1), (side > 0).sum(1)
    R = side.shape[1]
    maj = np.where((left > R / 2), -1.0, np.where(right > R / 2, 1.0, 0.0))
    share = np.maximum(left, right) / R
    return maj, share


def folds(n, k, rng):
    idx = rng.permutation(n)
    return [idx[i::k] for i in range(k)]


def logreg_fit(X, y, iters=50, lam=1e-4):
    """逻辑回归（IRLS / 牛顿法，带一点 L2）。X：(n, d)，y ∈ {0, 1}。返回 (d + 1,) 权重（最后一个是偏置）。"""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + lam * w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def logreg_cv(X, y, rng, k=5):
    acc = []
    for f in folds(len(X), k, rng):
        tr = np.setdiff1d(np.arange(len(X)), f)
        w = logreg_fit(X[tr], y[tr])
        acc.append(np.mean(((np.hstack([X[f], np.ones((len(f), 1))]) @ w) > 0) == (y[f] > 0.5)))
    return float(np.mean(acc))


def knn_cv(X, y, rng, k=5, nn=KNN):
    acc = []
    for f in folds(len(X), k, rng):
        tr = np.setdiff1d(np.arange(len(X)), f)
        d = ((X[f][:, None] - X[tr][None]) ** 2).sum(-1)
        near = np.argpartition(d, nn, axis=1)[:, :nn]
        acc.append(np.mean((y[tr][near].mean(1) > 0.5) == (y[f] > 0.5)))
    return float(np.mean(acc))


def ridge_cv_r2(X, t, rng, k=5, lam=1e-3):
    if len(X) < 2 * k:
        return float("nan")
    pred = np.zeros_like(t)
    for f in folds(len(X), k, rng):
        tr = np.setdiff1d(np.arange(len(X)), f)
        Xb = np.hstack([X[tr], np.ones((len(tr), 1))])
        w = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ t[tr])
        pred[f] = np.hstack([X[f], np.ones((len(f), 1))]) @ w
    return float(1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def probe_seed(seed, n, R):
    torch.set_num_threads(max(1, os.cpu_count() // 2))
    m, path = load_model(seed)
    z = np.random.default_rng([2701, seed]).standard_normal((n, 4))
    gen = torch.Generator().manual_seed(2702 + seed)
    X = {y: first_plans(m, z, y, R, gen) for y in YS}
    side0 = side_of(X[YS[0]])
    maj0, share0 = majority(side0)
    rng = np.random.default_rng([2703, seed])
    keep = maj0 != 0
    lab = (maj0[keep] > 0).astype(np.float64)
    w = logreg_fit(z[keep], lab)
    proj = z @ (w[:4] / np.linalg.norm(w[:4]))
    majs = np.stack([majority(side_of(X[y]))[0] for y in YS], 1)
    all_dec = (majs != 0).all(1)
    cons = (majs == majs[:, :1]).all(1) & all_dec
    xm = np.abs(X[YS[0]]).mean(1)
    r2 = {}
    for name, sv in (("left", -1.0), ("right", 1.0)):
        sel = maj0 == sv
        r2[name] = ridge_cv_r2(z[sel], xm[sel], rng)
    out = dict(seed=seed, model=os.path.relpath(path, HERE), n=n, R=R,
               left=float((side0 < 0).mean()), right=float((side0 > 0).mean()), undec=float((side0 == 0).mean()),
               determ=float(((side0 == side0[:, :1]).all(1) & (side0[:, 0] != 0)).mean()),
               maj_frac=float(keep.mean()), share_mean=float(share0[keep].mean()),
               lin_acc=logreg_cv(z[keep], lab, rng), knn_acc=knn_cv(z[keep], lab, rng),
               consist=float(cons.sum() / max(all_dec.sum(), 1)), consist_n=int(all_dec.sum()),
               r2_left=r2["left"], r2_right=r2["right"],
               w=[float(v) for v in w[:4] / np.linalg.norm(w[:4])], w_norm=float(np.linalg.norm(w[:4])),
               side_by_y={f"{y:g}": dict(left=float((side_of(X[y]) < 0).mean()), right=float((side_of(X[y]) > 0).mean()))
                          for y in YS})
    fig = dict(proj=proj.astype(np.float32), x0=X[YS[0]].mean(1).astype(np.float32), maj=maj0.astype(np.int8))
    return out, fig


def plot(rows, figs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 3.0), squeeze=False, sharey=True)
    col = {-1: "#378ADD", 1: "#D85A30", 0: "#999999"}
    for ax, r, f in zip(axes[0], rows, figs):
        for v in (-1, 0, 1):
            s = f["maj"] == v
            ax.scatter(f["proj"][s], f["x0"][s], s=2, alpha=0.4, color=col[v], rasterized=True,
                       label={-1: "left", 1: "right", 0: "no majority"}[v])
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"seed {r['seed']}: linear {100 * r['lin_acc']:.1f}%, kNN {100 * r['knn_acc']:.1f}%", fontsize=9)
        ax.set_xlabel("z · w (logistic direction)")
    axes[0][0].set_ylabel("end x of first plan")
    axes[0][0].legend(fontsize=7, markerscale=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, figs = [], []
    for s in args.seeds:
        r, f = probe_seed(s, args.n, args.r)
        rows.append(r)
        figs.append(f)
        print(f"种子 {s}：左 {100 * r['left']:.1f}%，右 {100 * r['right']:.1f}%，没定 {100 * r['undec']:.1f}%；确定 {100 * r['determ']:.1f}%；"
              f"线性 {100 * r['lin_acc']:.1f}%，最近邻 {100 * r['knn_acc']:.1f}%（多数侧的占比 {100 * r['share_mean']:.1f}%）；"
              f"跨位置一致 {100 * r['consist']:.1f}%；侧以内 R² 左 {r['r2_left']:.2f}、右 {r['r2_right']:.2f}", flush=True)
    json.dump(rows, open(os.path.join(args.out, "summary.json"), "w"), ensure_ascii=False, indent=1)

    def mean(k):
        v = np.array([r[k] for r in rows], float)
        return f"{v.mean():.3f}（{v.min():.3f}–{v.max():.3f}）"
    L = ["# 第 27 节 ①：z 编码了什么（z_probe.py）\n",
         f"模型 runs/precision/w1_seed<s>（没有时 checkpoints/），种子 {', '.join(map(str, args.seeds))}；"
         f"每个种子 {args.n} 个 z ~ N(0, I)，每个 (z, 位置) {args.r} 组随机更新掩码，冷启动 32 步。"
         "比例是 0–1；括号里是种子间的范围。\n",
         "| 量 | 均值（范围） |", "|---|---|"]
    for k, name in (("left", "起点处左"), ("right", "起点处右"), ("undec", "起点处没定"), ("determ", "确定（R 组全同且已定）"),
                    ("maj_frac", "有多数侧的 z"), ("share_mean", "多数侧的平均占比（单次生长的上限）"),
                    ("lin_acc", "线性（逻辑回归）5 折准确率"), ("knn_acc", f"最近邻（k = {KNN}）5 折准确率"),
                    ("consist", "5 个位置多数侧都相同"), ("r2_left", "左侧里 |x| 的线性 R²"), ("r2_right", "右侧里 |x| 的线性 R²")):
        L.append(f"| {name} | {mean(k)} |")
    L += ["", "逐种子：", "", "| 种子 | 左 | 右 | 没定 | 确定 | 线性 | 最近邻 | 多数侧的占比 | 跨位置一致 | R² 左 | R² 右 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['seed']} | " + " | ".join(f"{r[k]:.3f}" for k in ("left", "right", "undec", "determ", "lin_acc",
                                                                        "knn_acc", "share_mean", "consist", "r2_left",
                                                                        "r2_right")) + " |")
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(L) + "\n")
    plot(rows, figs, os.path.join(args.out, "z_probe.png"))
    print("写了", os.path.join(args.out, "summary.md"))


if __name__ == "__main__":
    main()
