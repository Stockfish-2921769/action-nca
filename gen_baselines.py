#!/usr/bin/env python3
"""
第 24 节：在 IR-SIM 里补三种生成器（CVAE、ACT、流匹配），看“测试时避开没见过的障碍，靠的是引导方式，和用哪个
生成器无关”在更多生成器上成不成立，以及各个生成器怎么把上一段计划带进下一次规划。模型在这里训练，评估用 irsim_nav.py。

三种生成器都用和 NCA、小 DP 同样的示范（make_demos，同一个随机种子）、同样的观测（只有当前位置，加 0.01 的观测噪声）
和同样的目标（之后 T_P = 16 个航点的绝对位置），训练 6000 轮、batch 256，AdamW + 预热 + 余弦、梯度裁剪 1.0、EMA 0.999
（同 diffusion_baseline.train_dp）。

  流匹配（fm）：就是 diffusion_baseline.py --method flow，网络和超参同小 DP（multi_seed.py 的 SMALL_DP）。
    规划器 GuidedFlow：冷启动从噪声积分 10 步，热启动把上一段计划插值到 τ = 1 − warm_t / 100 再积分 10 步
    （同样的 t，流匹配加的噪声比 DDIM 少：t = 5 时噪声和信号之比 0.053，DDIM 是 0.106，和它相当的是 t ≈ 10）。
    interleave 每步推一步预测的终点 x̂1 = x_τ + (1 − τ)·v，推完按推之前的噪声估计 x̂0 = x_τ − τ·v 走到下一个 τ'：
    x_τ' = (1 − τ')·x̂0 + τ'·x̂1'，推动全部带进下一步（对应 GuidedDP 的 keep_eps，NOTES.md 第 21.9 节）；
    不推时就是普通的 Euler 步。post 同 GuidedDP。
  CVAE（cvae）：编码器 q(z | 观测, 动作块) 和解码器 p(动作块 | 观测, z) 都是两层 MLP（宽 128），z 4 维。
  ACT（act）：ACT 式的 CVAE + Transformer（Zhao 等，2023）。编码器是 Transformer 编码器，读 [CLS, 观测, 16 个航点]，
    CLS 的输出给出 q(z | ·)；解码器的记忆是 [观测, z] 两个 token（再过一层 Transformer 编码器），16 个可学的查询经
    Transformer 解码器（自注意力 + 交叉注意力）后各输出一个航点。d_model 32、4 头、前馈 64、各 1 层，不用 dropout。
    和 CVAE 只差骨干：损失、β 的选法、z 的用法都相同（原版 ACT 用 L1、KL 权重 10、测试时 z = 0，这里不照搬）。
  CVAE 和 ACT 的解码器输出每个航点相对当前位置的位移（最后一层零初始化，初始计划 = 停在原地，同 NCA 的冷启动）。
  动作和观测按示范的最小 / 最大值归一化到 [-1, 1]（同 DP）。损失 = 重建 MSE（归一化空间，逐元素平均）+ β·KL
  （对 z 的维数求和、对 batch 平均）。学习率 1e-3，没有另外调。β 在种子 0 上选（--stage select），之后不再调整：
    取基础任务（只有中央矩形、没有新障碍，瞬移执行，z 每个回合抽一次）闭环成功率最高的；差不到 0.5 个点时
    取小的 β（z 里留的信息多，在 z 上推的引导用得上）。起点处第一段计划双峰不双峰（同 multi_seed.py 的 H5）照实报告。
    跑之前定的规则是先只看双峰的 β，网格 {1e-5, 1e-4, 1e-3, 1e-2}；它给 CVAE 选的 β = 1e-3 在基础任务上只有 50%
    成功率（唯一好的 1e-2 因为未决 7.8% 被筛掉），所以看了选 β 的结果（还没跑 IR-SIM）以后改成上面的规则，
    网格补一档 1e-1（NOTES.md 第 24 节）。原来的结果在 runs/gens/select/select_prereg.md。

CVAE / ACT 的规划器 LatentPlanner：每个回合开头抽 z ~ N(0, I)，之后每次规划都带着它（相当于 NCA 带着状态再生、
DP 固定噪声）。它们一次解码出整段，没有生成过程，所以没有 interleave。引导：
  post：  解码以后在动作空间推（同 GuidedDP 的 post），z 不变，修正不带进下一次；
  latent：解码前沿 −η∇_z C(decode(观测, z)) 推 z（冷启动 32 次，之后 10 次，同 NCA 和 DP 的推动次数），
          推过的 z 带进下一次规划，修正留在 z 里。
  RetainProbe（irsim_nav.py）按 DP 的接口读写 prev（这里是 z）和 guide。

用法（在服务器上跑；各阶段见 main()）
  python gen_baselines.py --stage train --kind cvae --beta 1e-3 --seeds 0 --out runs/gens/select --tag_beta --device cuda
  python gen_baselines.py --stage select                      # 种子 0 上选 β（CVAE、ACT 各自选），写 runs/gens/select/select.json
  python gen_baselines.py --stage train --kind cvae --beta auto --seeds 0 1 2 3 4 --device cuda
  python gen_baselines.py --stage base                        # 基础任务上的闭环和起点处的双峰（三种生成器，5 个种子）
  python gen_baselines.py --stage check                       # GuidedFlow 不引导时和 DPPlanner 逐位相同等核对
流匹配的训练：python diffusion_baseline.py --method flow --train_only --device cuda --seed <s> \\
    --out runs/gens/fm_seed<s> --dims 8 16 32 --kernel 3 --t_dim 16 --groups 2 --lr 2e-3
输出：runs/gens/<kind>_seed<s>/gen.pt、train.json（流匹配是 dp_policy.pt）；runs/gens/select/；runs/gens/base.json、base.md。
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import action_nca as A
import diffusion_baseline as DB
import novel_obstacle as NO

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs", "gens")
BETAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]       # 1e-1 是看了选 β 的结果以后补的（见文件开头）
FM_WARM_STEPS = 10


# ----------------------------------------------------------------------------- 模型

class LatentGen(nn.Module):
    """CVAE 和 ACT 共用：归一化、损失、解码。子类给出 encode(o, x) → (μ, log σ²) 和 dec(o, z) → 归一化的计划。"""

    def __init__(self, lo, hi, z_dim, beta):
        super().__init__()
        self.z_dim, self.beta = z_dim, beta
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32))

    def norm(self, x):
        return 2 * (x - self.lo) / (self.hi - self.lo) - 1

    def unnorm(self, x):
        return (x + 1) / 2 * (self.hi - self.lo) + self.lo

    def loss(self, obs, tgt):
        o, x = self.norm(obs), self.norm(tgt)                 # (B, 2)，(B, T_P, 2)
        mu, logvar = self.encode(o, x)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        rec = F.mse_loss(self.dec(o, z), x)
        kl = 0.5 * (mu ** 2 + logvar.exp() - 1.0 - logvar).sum(1).mean()
        return rec + self.beta * kl, rec.detach(), kl.detach()

    def decode(self, obs, z):
        """策略坐标进出：obs (B, 2)，z (B, z_dim) → 计划 (B, T_P, 2)。"""
        return self.unnorm(self.dec(self.norm(obs), z))


class CVAE(LatentGen):
    def __init__(self, lo, hi, z_dim=4, beta=1e-3, width=128):
        super().__init__(lo, hi, z_dim, beta)
        n = 2 * A.T_P
        self.enc = nn.Sequential(nn.Linear(2 + n, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 2 * z_dim))
        self.dnet = nn.Sequential(nn.Linear(2 + z_dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                  nn.Linear(width, n))
        nn.init.zeros_(self.dnet[-1].weight)                  # 初始计划 = 停在原地
        nn.init.zeros_(self.dnet[-1].bias)

    def encode(self, o, x):
        return self.enc(torch.cat([o, x.flatten(1)], 1)).chunk(2, 1)

    def dec(self, o, z):
        return o[:, None] + self.dnet(torch.cat([o, z], 1)).view(-1, A.T_P, 2)


class ACT(LatentGen):
    def __init__(self, lo, hi, z_dim=4, beta=1e-3, d=32, heads=4, ff=64, layers=1):
        super().__init__(lo, hi, z_dim, beta)

        def enc_layer():
            return nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, batch_first=True)
        # 编码器（只在训练时用）：[CLS, 观测, 16 个航点]，观测和航点共用一个投影，靠位置嵌入区分
        self.e_in = nn.Linear(2, d)
        self.e_cls = nn.Parameter(torch.zeros(1, 1, d))
        self.e_pos = nn.Parameter(0.02 * torch.randn(1, 2 + A.T_P, d))
        self.e_tf = nn.TransformerEncoder(enc_layer(), layers, enable_nested_tensor=False)
        self.e_out = nn.Linear(d, 2 * z_dim)
        # 解码器：记忆 = [观测, z]，查询 = 16 个可学的位置
        self.m_obs, self.m_z = nn.Linear(2, d), nn.Linear(z_dim, d)
        self.m_pos = nn.Parameter(0.02 * torch.randn(1, 2, d))
        self.m_tf = nn.TransformerEncoder(enc_layer(), layers, enable_nested_tensor=False)
        self.query = nn.Parameter(0.02 * torch.randn(1, A.T_P, d))
        self.d_tf = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, ff, dropout=0.0, batch_first=True),
                                          layers)
        self.out = nn.Linear(d, 2)
        nn.init.zeros_(self.out.weight)                       # 初始计划 = 停在原地
        nn.init.zeros_(self.out.bias)

    def encode(self, o, x):
        B = o.shape[0]
        tok = torch.cat([self.e_cls.expand(B, -1, -1), self.e_in(o)[:, None], self.e_in(x)], 1) + self.e_pos
        return self.e_out(self.e_tf(tok)[:, 0]).chunk(2, 1)

    def dec(self, o, z):
        B = o.shape[0]
        mem = self.m_tf(torch.stack([self.m_obs(o), self.m_z(z)], 1) + self.m_pos)
        return o[:, None] + self.out(self.d_tf(self.query.expand(B, -1, -1), mem))


KINDS = {"cvae": CVAE, "act": ACT}


def decoder_params(m):
    """推理时用到的参数量（不算只在训练时用的编码器）。"""
    skip = ("enc.", "e_in.", "e_cls", "e_pos", "e_tf.", "e_out.")
    return sum(p.numel() for n, p in m.named_parameters() if not n.startswith(skip))


def load_gen(path):
    ck = torch.load(path, map_location="cpu")
    m = KINDS[ck["kind"]](ck["lo"], ck["hi"], z_dim=ck["z_dim"], beta=ck["beta"])
    m.load_state_dict(ck["state"])
    return m.eval().requires_grad_(False)


# ----------------------------------------------------------------------------- 训练（同 diffusion_baseline.train_dp）

def train_gen(kind, demos, args, beta, dev):
    torch.manual_seed(args.seed)
    D = torch.from_numpy(demos).to(dev)
    flat = D.reshape(-1, 2)
    model = KINDS[kind](flat.min(0).values, flat.max(0).values, z_dim=args.z_dim, beta=beta).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-6)
    warm = min(args.lr_warmup, args.iters // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (args.iters - warm))))
    N, B = len(demos), args.batch
    t0, run, log = time.time(), None, []
    for it in range(1, args.iters + 1):
        d = torch.randint(0, N, (B,), device=dev)
        t = torch.randint(0, A.DEMO_LEN, (B,), device=dev)
        obs = D[d, t] + args.obs_noise * torch.randn(B, 2, device=dev)
        loss, rec, kl = model.loss(obs, A.chunk_targets(D, d, t))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        decay = min(args.ema, (1 + it) / (10 + it))            # EMA 预热
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - decay)
        cur = np.array([loss.item(), rec.item(), kl.item()])
        run = cur if run is None else 0.98 * run + 0.02 * cur
        if it == 1 or it % args.log_every == 0:
            log.append(dict(it=it, loss=float(run[0]), rec=float(run[1]), kl=float(run[2]), sec=time.time() - t0))
            print(f"[{kind} β={beta:g} 种子 {args.seed}] it {it:5d}  loss {run[0]:.5f}  rec {run[1]:.5f}  "
                  f"kl {run[2]:.3f}  {time.time() - t0:.0f}s", flush=True)
    return ema.cpu(), log


# ----------------------------------------------------------------------------- 规划器

class LatentPlanner:
    """CVAE / ACT。z 每个回合抽一次，之后带进每次规划；guide：none、post、latent（见文件开头）。"""

    def __init__(self, model, pusher=None, guide="none"):
        self.m, self.pusher, self.guide = model, pusher, guide

    def reset(self, E, dev):
        self.E, self.dev, self.prev, self.calls = E, dev, None, 0

    def plan(self, obs):
        if self.prev is None:                                  # 冷启动：抽这个回合的 z
            z, total = torch.randn(self.E, self.m.z_dim, device=self.dev), NO.COLD_PUSH
        else:
            z, total = self.prev, NO.WARM_PUSH
        if self.guide == "latent":
            for _ in range(total):
                with torch.enable_grad():
                    zz = z.detach().requires_grad_(True)
                    g, = torch.autograd.grad(self.pusher.cost(self.m.decode(obs, zz), obs), zz)
                z = z - self.pusher.eta * g
            self.calls += total
        with torch.no_grad():
            plan = self.m.decode(obs, z)
        self.calls += 1
        if self.guide == "post":
            plan = self.pusher(plan, obs, total)
        self.prev = z.detach()
        return plan.detach()


class GuidedFlow(NO.GuidedDP):
    """流匹配的 GuidedDP：热启动和冷启动的流程、post、随机数的消耗顺序都和 GuidedDP 相同，只换去噪（见文件开头）。"""

    def __init__(self, policy, mode, pusher, guide, warm_t=50, warm_steps=FM_WARM_STEPS):
        super().__init__(policy, mode, pusher, guide, keep_eps=True)
        self.warm_ts = policy.warm_schedule(warm_t, warm_steps)

    def denoise(self, x, obs, sched, total):
        P, c = self.p, self.p.norm(obs)
        pushes = NO.spread(total, len(sched))
        inter = self.guide == "interleave"
        for i, (a, b) in enumerate(sched):
            v = P.net(x, torch.full((x.shape[0],), a * P.n_train, device=x.device), c)
            if inter and pushes[i]:
                x0, x1 = x - a * v, x + (1 - a) * v
                x1 = P.norm(self.pusher(P.unnorm(x1.transpose(1, 2)), obs, pushes[i])).transpose(1, 2)
                x = (1 - b) * x0 + b * x1
            else:
                x = x + (b - a) * v
        if not (inter and pushes[-1]):                         # 同 FlowPolicy.denoise；最后一步推过就不裁剪（同 GuidedDP）
            x = x.clamp(-1, 1)
        plan = P.unnorm(x.transpose(1, 2))
        if self.guide == "post":
            plan = self.pusher(plan, obs, total)
        return plan


# ----------------------------------------------------------------------------- 基础任务和核对

def bimodal(first):
    return first["undecided"] < 0.05 and min(first["left"], first["right"]) > 0.35


@torch.no_grad()
def first_plan(model, seed, n=2000):
    """起点处 n 个 z 的第一段计划：最后一个航点的横向偏移，|偏移| ≤ 0.05 算未决（同 diffusion_baseline.py）。"""
    g = torch.Generator().manual_seed(seed + 2)
    obs = torch.from_numpy(A.START[None]).repeat(n, 1)
    off = model.decode(obs, torch.randn(n, model.z_dim, generator=g))[:, -1, 0].numpy() - A.START[0]
    return dict(left=float(np.mean(off < -0.05)), right=float(np.mean(off > 0.05)),
                undecided=float(np.mean(np.abs(off) <= 0.05)))


def base_eval(planner, seed, episodes):
    """基础任务（只有中央矩形），瞬移执行，同 multi_seed.py：评估种子 = 种子 + 1，最多 72 个航点。"""
    torch.set_num_threads(1)
    m = DB.rollout(planner, episodes, 72, "cpu", seed + 1)[0]
    return {k: m[k] for k in ("success", "collision", "timeout", "left", "right", "plan_flips", "roughness_x100",
                              "max_kink_x100", "calls_per_plan", "ms_per_plan")}


def gen_path(kind, seed, root=OUT):
    return os.path.join(root, f"{kind}_seed{seed}", "dp_policy.pt" if kind == "fm" else "gen.pt")


def select_dir(kind, beta):
    return os.path.join(OUT, "select", f"{kind}_b{beta:g}_seed0")


# ----------------------------------------------------------------------------- 主程序

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["train", "select", "base", "check"], required=True)
    ap.add_argument("--kind", choices=list(KINDS), default="cvae")
    ap.add_argument("--kinds", nargs="+", default=["fm", "cvae", "act"], help="--stage base 评估哪些生成器")
    ap.add_argument("--beta", default="auto", help="KL 权重；auto = 读 runs/gens/select/select.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag_beta", action="store_true", help="输出目录名里带 β（选 β 时用）")
    ap.add_argument("--z_dim", type=int, default=4)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_warmup", type=int, default=300)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--obs_noise", type=float, default=0.01)
    ap.add_argument("--n_demos", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.stage == "train":
        if args.beta == "auto":
            beta = json.load(open(os.path.join(OUT, "select", "select.json"), encoding="utf-8"))[args.kind]["beta"]
        else:
            beta = float(args.beta)
        dev = torch.device(args.device)
        for s in args.seeds:
            args.seed = s
            d = os.path.join(args.out, f"{args.kind}_b{beta:g}_seed{s}" if args.tag_beta else f"{args.kind}_seed{s}")
            os.makedirs(d, exist_ok=True)
            demos = A.make_demos(args.n_demos, np.random.default_rng(s))     # 同 diffusion_baseline.py
            t0 = time.time()
            m, log = train_gen(args.kind, demos, args, beta, dev)
            torch.save(dict(kind=args.kind, state=m.state_dict(), lo=m.lo, hi=m.hi, z_dim=args.z_dim, beta=beta,
                            iters=args.iters, batch=args.batch, lr=args.lr, seed=s), os.path.join(d, "gen.pt"))
            json.dump(dict(kind=args.kind, beta=beta, seed=s, params_decoder=decoder_params(m),
                           params_total=sum(p.numel() for p in m.parameters()), minutes=(time.time() - t0) / 60,
                           log=log), open(os.path.join(d, "train.json"), "w", encoding="utf-8"), indent=1)
            print(f"写了 {d}（{(time.time() - t0) / 60:.1f} 分钟）", flush=True)
        return

    if args.stage == "select":
        out, L = {}, ["# 选 β（种子 0；基础任务 500 回合，起点处 2000 个 z）\n",
                      "| 生成器 | β | 成功率 | 碰撞率 | 计划翻转 | 最大拐折 | 起点：左 / 右 / 未决 | 双峰 | 重建 MSE | KL |",
                      "|---|---|---|---|---|---|---|---|---|---|"]
        for kind in KINDS:
            res = {}
            for b in BETAS:
                d = select_dir(kind, b)
                m = load_gen(os.path.join(d, "gen.pt"))
                r = base_eval(LatentPlanner(m), 0, args.episodes)
                r["first"] = first_plan(m, 0)
                tl = json.load(open(os.path.join(d, "train.json"), encoding="utf-8"))["log"][-1]
                r["rec"], r["kl"] = tl["rec"], tl["kl"]
                res[b] = r
                f = r["first"]
                L.append(f"| {kind} | {b:g} | {100 * r['success']:.1f}% | {100 * r['collision']:.1f}% | "
                         f"{r['plan_flips']:.3f} | {r['max_kink_x100']:.1f} | {100 * f['left']:.0f}% / "
                         f"{100 * f['right']:.0f}% / {100 * f['undecided']:.1f}% | {'是' if bimodal(f) else '否'} | "
                         f"{r['rec']:.5f} | {r['kl']:.2f} |")
            best = max(res[b]["success"] for b in BETAS)
            beta = min(b for b in BETAS if res[b]["success"] >= best - 0.005)
            out[kind] = dict(beta=beta, bimodal=bimodal(res[beta]["first"]), results={f"{b:g}": res[b] for b in BETAS})
            L.append(f"\n{kind} 选 β = {beta:g}（基础任务成功率最高；差不到 0.5 个点取小的）\n")
        json.dump(out, open(os.path.join(OUT, "select", "select.json"), "w", encoding="utf-8"), indent=1)
        text = "\n".join(L)
        open(os.path.join(OUT, "select", "select.md"), "w", encoding="utf-8").write(text)
        print(text)
        return

    if args.stage == "base":
        rows, L = [], ["# 基础任务（只有中央矩形，瞬移执行；每个种子 500 回合，评估种子 = 种子 + 1）\n",
                       "| 生成器 | 执行方式 | 种子 | 成功率 | 碰撞率 | 计划翻转 | 粗糙度 | 最大拐折 | 每次规划调用 | 起点：左 / 右 / 未决 |",
                       "|---|---|---|---|---|---|---|---|---|---|"]
        for kind in args.kinds:
            for s in args.seeds:
                if kind == "fm":
                    pol = NO.load_dp(gen_path(kind, s))
                    for wt in (50, 10, 5):           # t = 10 是看了基础任务以后按信噪比补的（NOTES.md 第 24 节）
                        r = base_eval(DB.DPPlanner(pol, "warm", 10, None, wt, FM_WARM_STEPS), s, args.episodes)
                        rows.append(dict(kind=kind, mode=f"热启动 t = {wt}，10 步", seed=s, **r))
                else:
                    m = load_gen(gen_path(kind, s))
                    r = base_eval(LatentPlanner(m), s, args.episodes)
                    rows.append(dict(kind=kind, mode="z 每回合抽一次", seed=s, first=first_plan(m, s),
                                     params_decoder=decoder_params(m), **r))
        for r in rows:
            f = r.get("first")
            L.append(f"| {r['kind']} | {r['mode']} | {r['seed']} | {100 * r['success']:.1f}% | "
                     f"{100 * r['collision']:.1f}% | {r['plan_flips']:.3f} | {r['roughness_x100']:.2f} | "
                     f"{r['max_kink_x100']:.1f} | {r['calls_per_plan']:.1f} | "
                     + (f"{100 * f['left']:.0f}% / {100 * f['right']:.0f}% / {100 * f['undecided']:.1f}%" if f else "–")
                     + " |")
        json.dump(rows, open(os.path.join(OUT, "base.json"), "w", encoding="utf-8"), indent=1)
        text = "\n".join(L)
        open(os.path.join(OUT, "base.md"), "w", encoding="utf-8").write(text)
        print(text)
        return

    # --stage check
    torch.set_num_threads(1)
    ok = True
    for s in args.seeds[:1]:
        pol = NO.load_dp(gen_path("fm", s))
        for wt in (50, 5):
            ref = DB.rollout(DB.DPPlanner(pol, "warm", 10, None, wt, FM_WARM_STEPS), 200, 72, "cpu", s + 1)
            mine = DB.rollout(GuidedFlow(pol, "warm", None, "none", wt), 200, 72, "cpu", s + 1)
            same = np.array_equal(ref[1], mine[1]) and np.array_equal(ref[2], mine[2])
            ok &= same
            print(f"GuidedFlow 不引导 = DPPlanner（流匹配，t = {wt}，种子 {s}，200 回合）：{'逐位相同' if same else '不同！'}")
        circles = NO.make_scene("random4", 100, np.random.default_rng(s + 100))
        obs = torch.tensor([[0.0, -0.45]]).repeat(100, 1)         # 起点上方的直线段，前面是矩形和前一排圆
        for kind in KINDS:
            m = load_gen(gen_path(kind, s))
            for guide in ("latent", "post"):              # β = 1e-2 时 η = 1 在 z 上推过了头，核对用 0.1
                push = NO.Pusher(circles, 0.1, 0.05)
                pl = LatentPlanner(m, push, guide)
                pl.reset(100, "cpu")
                torch.manual_seed(0)
                p1 = pl.plan(obs)
                pl0 = LatentPlanner(m, push, "none")
                pl0.reset(100, "cpu")
                torch.manual_seed(0)
                p0 = pl0.plan(obs)
                c0, c1 = push.cost(p0, obs).item(), push.cost(p1, obs).item()
                down = c1 < c0 if c0 > 0 else True
                ok &= down
                print(f"{kind} {guide}（种子 {s}，random4，(0, −0.45) 处，100 个 z）：代价 {c0:.4f} → {c1:.4f}"
                      f"{'' if down else '，没有下降！'}；z 变化 {float((pl.prev - pl0.prev).norm(dim=1).mean()):.3f}")
    print("核对通过" if ok else "核对没通过")


if __name__ == "__main__":
    main()
