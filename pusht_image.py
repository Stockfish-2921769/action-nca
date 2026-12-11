#!/usr/bin/env python3
"""
Push-T 图像版：观测换成图像，比较 NCA、小 DP 和流匹配（NOTES.md 第 20 节）。

观测（和原版 Diffusion Policy 的图像版一样）：当前帧和上一帧的 96×96 RGB 图像 + 推杆位置（当前帧和上一帧，x / 256 − 1）。
  T 形块的位置和角度不给，要从图像里看出来。
编码器：ResNet-18（从头训练，BatchNorm 换成 GroupNorm）→ 空间 softmax（--enc_kp 个关键点）→ 线性层，每帧 --enc_dim 维，
  两帧共用一个编码器。训练时随机裁剪 84×84（同一个样本的两帧用同一个裁剪位置），评估时取中间的 84×84。
  规划器看到的观测 = [推杆当前位置 (2), 推杆上一帧位置 (2), 当前帧特征, 上一帧特征]，前两维仍是推杆当前位置
  （NCA 的种子细胞写这两维）。编码器和规划器一起端到端训练：编码器学习率 --enc_lr，规划器的学习率和状态版相同，
  梯度裁剪各自做，EMA 同时作用于两者。
数据：pusht_cchi_v7_replay.zarr 自带的图像（data/img）。环境在线渲染的图像和它一致：按记录的状态先设角度、再设位置后
  渲染，平均只差 0.08 / 255（gym_pusht 按状态重置时先设位置、再设角度，T 块会绕重心转偏，不能用来重画数据）。
训练：和状态版（pusht.py）同一套训练目标和超参（同一组命令行参数和默认值），只是观测换成编码器的输出。
  NCA 精度损失里“附近的状态”仍按数据集里的真实状态（12 维）找：只用来确定哪些示范动作块算对，模型的输入里没有状态。
评估：环境在 CPU 上，每次规划前渲染当前帧，上一帧在执行最后一步之前渲染；编码器在 GPU 上（--gpus），规划器本身和状态版
  一样在 CPU 上。得分、成功、彻底失败、差一点、卡住的定义都和状态版（pusht_tune.py）相同。

阶段
  --stage prep    把数据集图像转成 uint8 存到 runs/pusht_image/img_u8.npy（训练时没有会自动做）。
  --stage train   训练 --variants × --seeds（VARIANTS），每个一个子进程（--job），输出在 runs/pusht_image/<变体>_seed<s>/
                  （nca.pt 或 dp.pt 是规划器，格式和状态版相同；enc.pt 是编码器；metrics.json 写完表示训练完成）。
                  按显存排队（MEM_NEED、--gpu_mem、--gpu_reserve）：每块 GPU 同时最多一个 NCA 加一个 DP，或两个 DP。
  --stage final   每个种子 --episodes 个测试回合（默认 500，测试种子 100000 起，和状态版 final 同一批初始状态），
                  结果累积在 runs/pusht_image/final.json / .md，并列出状态版同一个规划器的结果。
  --stage big     每个种子 --big_episodes 个新回合（默认 8000，种子 s 的环境种子从 600000 + 10000·s 起，每批 1000 个，
                  和状态版的大样本对比是同一批回合、同样的随机数种子），逐回合结果存在 runs/pusht_image/big/<模型>_seed<s>.npz，
                  汇总在 big.json / .md：图像版的模型两两配对，再和状态版同一个规划器在同样的回合上配对（McNemar）。
  --stage probe   线性探针：各模型编码器的特征能多准地读出 T 块的位置和角度（按示范回合分，后 20% 测；对照是随机初始化的
                  编码器），结果在 probe.json / .md。
  --stage obsnoise  位姿误差敏感度：状态版的三个规划器看到的 T 块位置和角度加误差（σ = 2、4、8 像素 / 度），每个种子
                  --episodes 个测试回合，看谁最怕位姿估计不准（obsnoise.json / .md）。

用法
  python pusht_image.py --stage prep
  python pusht_image.py --stage train                      # 3 个变体 × 种子 0–2，按显存排队
  python pusht_image.py --stage train --variants img_nca --seeds 0 --nca_iters 50 --dp_iters 50 --out_root runs/pusht_image_smoke
  python pusht_image.py --stage final
  python pusht_image.py --stage big
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn

import action_nca as A
import diffusion_baseline as DB
import pusht as P
import pusht_tune as T

HERE = os.path.dirname(os.path.abspath(__file__))
T_P, T_A, MAX_STEPS, TEST_SEED = P.T_P, P.T_A, P.MAX_STEPS, P.TEST_SEED
BIG_SEED = T.BIG_SEED                                                  # 大样本对比和状态版同一批回合
SIZE, CROP = 96, 84
SE_GLOBAL = ["--smooth_weight", "1.0", "--nca_ema", "0.999", "--nca_global", "1"]   # 状态版 se_global（pusht_tune.py）
DP_SMALL = ["--dp_dims", "12", "24", "48", "--dp_kernel", "3", "--dp_t_dim", "32", "--dp_groups", "4"]   # 状态版 dp_small
# 名字 → (pusht.py 的模型种类, 额外参数, 状态版里对应的模型)
VARIANTS = {"img_nca": ("nca", SE_GLOBAL, "se_global"),
            "img_dp_small": ("dp", DP_SMALL, "dp_small"),
            "img_fm_small": ("dp", DP_SMALL + ["--dp_method", "flow"], "fm_small")}
FINAL_MODES = {"img_fm_small": ("fresh", "fresh@1")}                    # 其余只比每次新 z / 新噪声的冷启动
BIG_PAIRS = [("img_nca", "img_dp_small"), ("img_nca", "img_fm_small"), ("img_fm_small", "img_dp_small")]


# ----------------------------------------------------------------------------- 编码器

class SpatialSoftmax(nn.Module):
    """每个关键点通道在空间上做 softmax，取期望坐标（x、y ∈ [−1, 1]）。"""

    def __init__(self, c, h, w, kp):
        super().__init__()
        self.net = nn.Conv2d(c, kp, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("pos", torch.stack([xs.reshape(-1), ys.reshape(-1)], 1))

    def forward(self, x):
        return (self.net(x).flatten(2).softmax(-1) @ self.pos).flatten(1)


def group_norm(m):
    """把 BatchNorm2d 换成 GroupNorm（每组 16 个通道），和 Diffusion Policy 的图像版一样。"""
    for name, c in m.named_children():
        if isinstance(c, nn.BatchNorm2d):
            setattr(m, name, nn.GroupNorm(c.num_features // 16, c.num_features))
        else:
            group_norm(c)
    return m


class Encoder(nn.Module):
    """ResNet-18（从头训练，GroupNorm）→ 空间 softmax → 线性层。输入 (B, 3, 84, 84)，[0, 1]；输出 (B, dim)。"""

    def __init__(self, dim=64, kp=32):
        super().__init__()
        import torchvision
        r = group_norm(torchvision.models.resnet18(weights=None))
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.pool = SpatialSoftmax(512, 3, 3, kp)                       # 84×84 输入时最后一层是 3×3
        self.fc = nn.Linear(2 * kp, dim)

    def forward(self, x):
        return self.fc(self.pool(self.trunk(x)))


def crop(img, oy, ox):
    """img (B, 3, 96, 96) uint8，oy、ox (B,) 是裁剪起点 → (B, 3, 84, 84) float，[0, 1]。"""
    d = img.device
    r = oy[:, None] + torch.arange(CROP, device=d)
    c = ox[:, None] + torch.arange(CROP, device=d)
    x = img[torch.arange(len(img), device=d)[:, None, None, None], torch.arange(3, device=d)[None, :, None, None],
            r[:, None, :, None], c[:, None, None, :]]
    return x.float() / 255.0


# ----------------------------------------------------------------------------- 数据

def out_root(a):
    return os.path.join(HERE, a.out_root) if not os.path.isabs(a.out_root) else a.out_root


def img_cache():
    return os.path.join(HERE, "runs", "pusht_image", "img_u8.npy")


def prep_images():
    """数据集图像（float32，0–255，(N, 96, 96, 3)）→ uint8 (N, 3, 96, 96)，存一次。"""
    import zarr
    path = img_cache()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = zarr.open(P.DATA, "r")["data/img"][:]
    print(f"数据集图像 {img.shape}，取整误差最大 {np.abs(img - np.round(img)).max():.4f}", flush=True)
    u8 = np.ascontiguousarray(np.clip(np.round(img), 0, 255).astype(np.uint8).transpose(0, 3, 1, 2))
    tmp = path[:-4] + ".part.npy"
    np.save(tmp, u8)
    os.replace(tmp, path)
    print(f"存到 {path}（{u8.nbytes / 2**20:.0f} MiB）", flush=True)


def load_image_data(dev):
    """O (N, 12) 真实状态（只给精度损失找附近的状态）、Y 动作块、NXT 再生用的下一个样本、PREV 上一帧的下标（回合第一帧
    就是自己，和 pusht.load_data 一致）、AG (N, 4) 推杆当前和上一帧的位置、IMG (N, 3, 96, 96) uint8，都放到 dev 上。"""
    import zarr
    O, Y, NXT = P.load_data()
    ends = zarr.open(P.DATA, "r")["meta/episode_ends"][:]
    starts = np.repeat(np.concatenate([[0], ends[:-1]]), np.diff(np.concatenate([[0], ends])))
    prev = np.maximum(np.arange(len(O)) - 1, starts)
    if not os.path.exists(img_cache()):
        prep_images()
    img = np.load(img_cache())
    assert len(img) == len(O), (img.shape, O.shape)
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev)
    return dict(O=t(O), Y=t(Y), NXT=t(NXT), PREV=t(prev), AG=t(O[:, [0, 1, 6, 7]]), IMG=t(img))


class ImgObs:
    """训练时由样本下标得到观测 [推杆当前位置, 推杆上一帧位置, 当前帧特征, 上一帧特征]（带梯度）。"""

    def __init__(self, enc, D):
        self.enc, self.IMG, self.PREV, self.AG = enc, D["IMG"], D["PREV"], D["AG"]

    def __call__(self, idx):
        B, d = len(idx), idx.device
        oy = torch.randint(0, SIZE - CROP + 1, (B,), device=d)
        ox = torch.randint(0, SIZE - CROP + 1, (B,), device=d)
        f = self.enc(torch.cat([crop(self.IMG[idx], oy, ox), crop(self.IMG[self.PREV[idx]], oy, ox)]))
        return torch.cat([self.AG[idx], f[:B], f[B:]], 1)


# ----------------------------------------------------------------------------- 训练

def ema_update(ema, net, decay):
    with torch.no_grad():
        for pe, p in zip(ema.parameters(), net.parameters()):
            pe.lerp_(p, 1 - decay)


def train_nca_img(D, a, dev):
    """和 pusht.train_nca 同一套：冷启动 min-of-K + 精度损失 + 样本池再生（+ 平滑项、EMA），观测换成编码器的输出，
    编码器一起训练。再生样本的观测和冷启动样本一起过一次编码器。返回 (EMA 后的 {enc, nca}, 最后的损失)。"""
    torch.manual_seed(a.seed)
    O, Y, NXT = D["O"], D["Y"], D["NXT"]
    N, B, K, Zd, Pn = len(O), a.batch, a.k, a.z_dim, a.pool
    enc = Encoder(a.enc_dim, a.enc_kp).to(dev)
    model = A.ActionNCA(hidden=a.nca_hidden, z_dim=Zd, emb=a.nca_emb, width=a.nca_width, fire_rate=a.fire_rate,
                        obs_dim=4 + 2 * a.enc_dim, z_emb=bool(a.z_emb), global_ch=bool(a.nca_global),
                        seed_pad=bool(a.seed_pad), noise_start=a.noise_start).to(dev)
    net = nn.ModuleDict(dict(enc=enc, nca=model))
    ema = copy.deepcopy(net).requires_grad_(False) if a.nca_ema > 0 else None
    obs_of = ImgObs(enc, D)
    wt = torch.ones(T_P, 1, device=dev)
    wt[:T_A] = a.exec_weight
    sq = lambda p, t: ((p - t) ** 2 * wt).sum((1, 2))
    rough = lambda p: ((p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) ** 2).sum((1, 2)).mean()
    opt = torch.optim.Adam([dict(params=model.parameters(), lr=a.nca_lr), dict(params=enc.parameters(), lr=a.enc_lr)])
    n_it = a.nca_iters
    sched = torch.optim.lr_scheduler.LambdaLR(                         # 同状态版：余弦降到初始的 5%（两组各按自己的初始值）
        opt, lambda i: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(i, n_it) / n_it)))
    lib_rel = (Y - O[:, None, :2]).reshape(N, -1)
    pool_s = torch.zeros(Pn, model.C, T_P, device=dev)
    pool_z = torch.zeros(Pn, Zd, device=dev)
    pool_i = torch.zeros(Pn, dtype=torch.long, device=dev)
    pool_ok = torch.zeros(Pn, dtype=torch.bool, device=dev)
    pool_n = torch.zeros(Pn, device=dev)
    if a.regrow_jitter > 0:
        import zarr
        ends = zarr.open(P.DATA, "r")["meta/episode_ends"][:]
        END = torch.as_tensor(np.repeat(ends, np.diff(np.concatenate([[0], ends]))), device=dev)
    t0 = time.time()
    for it in range(1, n_it + 1):
        idx = torch.randint(0, N, (B,), device=dev)
        live = torch.nonzero(pool_ok).squeeze(1)
        warm = live.numel() >= B
        if warm:                                                       # 再生样本先选好，和冷启动样本一起过编码器
            pi = live[torch.randperm(live.numel(), device=dev)[:B]]
            ni = NXT[pool_i[pi]]
            if a.regrow_jitter > 0:
                d = torch.randint(-a.regrow_jitter, a.regrow_jitter + 1, ni.shape, device=dev)
                ni = torch.minimum(pool_i[pi] + T_A + d, END[pool_i[pi]] - 1)
        feats = obs_of(torch.cat([idx, ni]) if warm else idx)
        obs, tgt = feats[:B], Y[idx]
        steps = int(torch.randint(a.cold_min, a.cold_max + 1, ()).item())
        with torch.no_grad():                                          # min-of-K
            zk = torch.randn(B * K, Zd, device=dev)
            ok = obs.detach().repeat_interleave(K, 0)
            ek = torch.randn(B * K, 2, T_P, device=dev) if a.noise_start > 0 else None
            sk = model.grow(model.blank(ok, ek), ok, zk, steps)
            err = sq(A.plan_of(sk), tgt.repeat_interleave(K, 0)).view(B, K)
            pick = err.argmin(1)
            z = zk.view(B, K, Zd)[torch.arange(B, device=dev), pick]
            e = ek.view(B, K, 2, T_P)[torch.arange(B, device=dev), pick] if ek is not None else None
        s = model.grow(model.blank(obs, e), obs, z, steps)
        loss_c = sq(A.plan_of(s), tgt).mean()

        loss_p = torch.zeros((), device=dev)
        if a.prec_weight > 0:                                          # 精度损失：附近的状态按真实状态找
            M = a.prec_samples
            pobs = obs.repeat_interleave(M, 0)
            zr = torch.randn(B * M, Zd, device=dev)
            ps = model.grow(model.blank(pobs), pobs, zr, steps)
            rel = (A.plan_of(ps) - pobs[:, None, :2]).reshape(B * M, -1)
            near = torch.cdist(O[idx], O) < a.prec_radius
            near[torch.arange(B, device=dev), idx] = True
            e2 = torch.cdist(rel, lib_rel) ** 2
            loss_p = e2.masked_fill(~near.repeat_interleave(M, 0), float("inf")).min(1).values.mean()

        loss_w = torch.zeros((), device=dev)
        if warm:                                                       # 再生：切掉执行过的 8 个细胞、前移、补尾巴，续长
            wsteps = int(torch.randint(a.warm_min, a.warm_max + 1, ()).item())
            prev = A.shift(pool_s[pi], T_A)
            if a.regrow_noise > 0:
                prev = torch.cat([prev[:, :2] + a.regrow_noise * torch.randn_like(prev[:, :2]), prev[:, 2:]], 1)
            ws = model.grow(prev, feats[B:], pool_z[pi], wsteps)
            loss_w = sq(A.plan_of(ws), Y[ni]).mean()
            pool_s[pi], pool_i[pi], pool_ok[pi] = ws.detach(), ni, NXT[ni] >= 0
            pool_n[pi] += 1

        loss = loss_c + loss_w + a.prec_weight * loss_p
        if a.smooth_weight > 0:
            loss = loss + a.smooth_weight * (rough(A.plan_of(s)) + (rough(A.plan_of(ws)) if warm else 0.0))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            ema_update(ema, net, min(a.nca_ema, (1 + it) / (10 + it)))

        cand_s, cand_z, cand_i = s.detach(), z, idx                    # 冷启动的结果放进样本池（同状态版）
        if a.pool_random and a.prec_weight > 0:
            cand_s, cand_z = torch.cat([cand_s, ps.detach()]), torch.cat([cand_z, zr])
            cand_i = torch.cat([cand_i, idx.repeat_interleave(a.prec_samples, 0)])
        keep = torch.nonzero(NXT[cand_i] >= 0).squeeze(1)
        if a.pool_inject is not None and keep.numel() > a.pool_inject:
            keep = keep[torch.randperm(keep.numel(), device=dev)[:a.pool_inject]]
        if keep.numel():
            free = torch.nonzero(~pool_ok).squeeze(1)
            free = free[torch.randperm(free.numel(), device=dev)]
            if free.numel() < keep.numel():
                used = torch.nonzero(pool_ok).squeeze(1)
                used = used[torch.randperm(used.numel(), device=dev)[:keep.numel() - free.numel()]]
                free = torch.cat([free, used])
            slots = free[:keep.numel()]
            pool_s[slots], pool_z[slots], pool_i[slots], pool_ok[slots] = cand_s[keep], cand_z[keep], cand_i[keep], True
            pool_n[slots] = 0
        if it == 1 or it % a.log_every == 0:
            chain = pool_n[pool_ok].mean().item() if pool_ok.any() else 0.0
            print(f"[img nca] it {it:6d}  cold {loss_c.item():.4f}  warm {loss_w.item():.4f}  prec {loss_p.item():.4f}"
                  f"  chain {chain:.1f}  {time.time() - t0:.0f}s", flush=True)
    fit = dict(cold=loss_c.item(), warm=loss_w.item(), prec=loss_p.item())
    return (ema if ema is not None else net), fit


def train_dp_img(D, a, dev):
    """和 pusht.train_dp 同一套（AdamW、500 步预热 + 余弦、EMA 0.999），观测换成编码器的输出，编码器一起训练。"""
    torch.manual_seed(a.seed)
    O, Y = D["O"], D["Y"]
    N, B, cd = len(O), a.batch, 2 + 2 * a.enc_dim
    enc = Encoder(a.enc_dim, a.enc_kp).to(dev)
    one = torch.ones(2)
    cls = DB.FlowPolicy if a.dp_method == "flow" else DB.DiffusionPolicy
    policy = cls(-one, one, dims=tuple(a.dp_dims), k=a.dp_kernel, t_dim=a.dp_t_dim, groups=a.dp_groups,
                 cond_lo=-torch.ones(cd), cond_hi=torch.ones(cd)).to(dev)   # 范围 [−1, 1] 的归一化是恒等：特征原样进去
    net = nn.ModuleDict(dict(enc=enc, head=policy))
    ema = copy.deepcopy(net).requires_grad_(False)
    obs_of = ImgObs(enc, D)
    opt = torch.optim.AdamW([dict(params=policy.parameters(), lr=a.dp_lr), dict(params=enc.parameters(), lr=a.enc_lr)],
                            weight_decay=1e-6)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (a.dp_iters - warm))))
    t0, run = time.time(), 0.0
    for it in range(1, a.dp_iters + 1):
        idx = torch.randint(0, N, (B,), device=dev)
        loss = policy.loss(obs_of(idx), Y[idx])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_update(ema, net, min(0.999, (1 + it) / (10 + it)))
        run = loss.item() if it == 1 else 0.98 * run + 0.02 * loss.item()
        if it == 1 or it % a.log_every == 0:
            print(f"[img {a.dp_method}] it {it:6d}  loss {run:.4f}  {time.time() - t0:.0f}s", flush=True)
    return ema, dict(loss=run)


def run_job(a):
    """训练一个模型，存规划器（格式和状态版相同，pusht.make_planner 能直接读）、编码器和 metrics.json（最后写）。"""
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    torch.backends.cudnn.benchmark = True
    D = load_image_data(dev)
    t0 = time.time()
    if a.job == "nca":
        net, fit = train_nca_img(D, a, dev)
        head = net["nca"].cpu().eval()
        torch.save(dict(state=head.state_dict(), hidden=a.nca_hidden, z_dim=a.z_dim, emb=a.nca_emb, width=a.nca_width,
                        fire_rate=a.fire_rate, z_emb=bool(a.z_emb), global_ch=bool(a.nca_global), seed_pad=bool(a.seed_pad),
                        noise_start=a.noise_start, obs_dim=4 + 2 * a.enc_dim), os.path.join(a.out, "nca.pt"))
    else:
        net, fit = train_dp_img(D, a, dev)
        head = net["head"].cpu().eval()
        torch.save(dict(state=head.state_dict(), dims=a.dp_dims, kernel=a.dp_kernel, t_dim=a.dp_t_dim, groups=a.dp_groups,
                        cond_dim=2 + 2 * a.enc_dim, method=a.dp_method), os.path.join(a.out, "dp.pt"))
    enc = net["enc"].cpu().eval()
    torch.save(dict(state=enc.state_dict(), dim=a.enc_dim, kp=a.enc_kp), os.path.join(a.out, "enc.pt"))
    n = lambda m: sum(p.numel() for p in m.parameters())
    res = dict(train_minutes=(time.time() - t0) / 60, params_head=n(head), params_enc=n(enc), fit=fit,
               max_mem_mib=torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0,
               args={k: v for k, v in vars(a).items() if isinstance(v, (int, float, str, list))})
    print(f"trained in {res['train_minutes']:.1f} min, head {res['params_head']} + encoder {res['params_enc']} params, "
          f"fit {fit}", flush=True)
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


# ----------------------------------------------------------------------------- 规划和评估

class ImgPlan:
    """图像观测的规划器：编码器把两帧图像（取中间 84×84）变成特征，拼上推杆位置，交给状态版的规划器（CPU）。"""

    def __init__(self, enc, inner, dev):
        self.enc, self.inner, self.dev = enc, inner, torch.device(dev)
        self.enc_time = 0.0

    def reset(self, E):
        self.inner.reset(E)

    @property
    def calls(self):
        return self.inner.calls

    @torch.no_grad()
    def plan(self, ag, img, img_prev):
        """ag (E, 4) 推杆当前和上一帧的位置（归一化）；img、img_prev (E, 96, 96, 3) uint8。"""
        tic = time.perf_counter()
        E, o = len(ag), (SIZE - CROP) // 2
        x = torch.from_numpy(np.concatenate([img, img_prev])).to(self.dev).permute(0, 3, 1, 2)
        f = torch.cat([self.enc(xc[:, :, o:o + CROP, o:o + CROP].float() / 255.0) for xc in x.split(256)]).float().cpu()   # 分块：省显存
        self.enc_time += time.perf_counter() - tic
        return self.inner.plan(torch.cat([ag, f[:E], f[E:]], 1))


def model_dir(root, m, s):
    return os.path.join(root, f"{m}_seed{s}")


def make_planner_img(root, m, s, mode, dev, dp_steps=10, dp_spacing="leading"):
    kind = VARIANTS[m][0]
    d = model_dir(root, m, s)
    inner = P.make_planner(kind, os.path.join(d, f"{kind}.pt"), mode, dp_steps=dp_steps, dp_spacing=dp_spacing)
    ck = torch.load(os.path.join(d, "enc.pt"), map_location="cpu")
    enc = Encoder(ck["dim"], ck["kp"])
    enc.load_state_dict(ck["state"])
    return ImgPlan(enc.to(dev).eval(), inner, dev)


def rollout_img(planner, episodes, seed, start=TEST_SEED):
    """同 pusht.rollout（E 个环境同步执行，返回指标和轨迹），只是规划器看到的是图像：每次规划前渲染当前帧，上一帧在
    执行最后一步之前渲染（回合开始时上一帧就是当前帧，和数据一致）。指标多一个 ms_enc（编码器的毫秒 / 次规划）。"""
    import gym_pusht  # noqa: F401  注册环境
    import gymnasium as gym
    torch.manual_seed(seed)
    E = episodes
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped for _ in range(E)]
    states = np.stack([env.reset(seed=start + i)[0] for i, env in enumerate(envs)]).astype(np.float32)
    prev = states.copy()
    img = np.stack([env._render() for env in envs])
    img_prev = img.copy()
    planner.reset(E)
    alive = np.ones(E, bool)
    best = np.zeros(E)
    success = np.zeros(E, bool)
    acts, agent, block = [[] for _ in range(E)], [[s[:2].copy()] for s in states], [[s[2:5].copy()] for s in states]
    jumps, prev_plan, plan_time, n_plans = [], None, 0.0, 0
    for t0 in range(0, MAX_STEPS, T_A):
        ag = torch.from_numpy(np.concatenate([states[:, :2], prev[:, :2]], 1) / 256.0 - 1.0)
        tic = time.perf_counter()
        plan = (planner.plan(ag, img, img_prev).numpy() + 1.0) * 256.0     # (E, 16, 2) 像素
        plan_time += time.perf_counter() - tic
        n_plans += 1
        if prev_plan is not None:
            jumps.extend(np.linalg.norm(plan[alive, 0] - prev_plan[alive, T_A], axis=1).tolist())
        prev_plan = plan
        n_exec = min(T_A, MAX_STEPS - t0)
        for k in range(n_exec):
            prev = states.copy()
            live = np.flatnonzero(alive)
            if k == n_exec - 1:                                        # 执行最后一步之前的画面 = 下次规划时的上一帧
                for e in live:
                    img_prev[e] = envs[e]._render()
            for e in live:
                s, r, term, _, info = envs[e].step(plan[e, k])
                states[e] = s
                best[e] = max(best[e], r)
                acts[e].append(plan[e, k].copy())
                agent[e].append(s[:2].copy())
                block[e].append(s[2:5].copy())
                if term:
                    success[e], alive[e] = True, False
            if not alive.any():
                break
        if not alive.any():
            break
        for e in np.flatnonzero(alive):
            img[e] = envs[e]._render()
    rough = lambda seqs: float(np.mean([np.linalg.norm(np.diff(np.array(q), 2, axis=0), axis=1).mean()
                                        for q in seqs if len(q) > 2]))
    m = dict(score=float(best.mean()), success=float(success.mean()), action_rough=rough(acts),
             agent_rough=rough(agent), chunk_jump=float(np.mean(jumps)) if jumps else float("nan"),
             calls_per_plan=planner.calls / n_plans, ms_per_plan=1000 * plan_time / n_plans,
             ms_enc=1000 * planner.enc_time / n_plans, steps=float(np.mean([len(q) for q in acts])))
    arr = lambda seqs: [np.array(q) for q in seqs]
    return m, dict(agent=arr(agent), acts=arr(acts), block=arr(block), best=best, success=success)


_DEV = "cpu"


def _init_worker(counter, gpus):
    """评估进程固定用一块 GPU 跑编码器（按进程编号轮流分）。"""
    global _DEV
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    _DEV = f"cuda:{gpus[i % len(gpus)]}" if gpus and torch.cuda.is_available() else "cpu"


def eval_pool(a):
    ctx = mp.get_context("spawn")
    return ProcessPoolExecutor(a.eval_jobs, mp_context=ctx, initializer=_init_worker, initargs=(ctx.Value("i", 0), a.gpus))


def eval_one(job):
    """模型 m（种子 s）用执行方式 mode（fresh@k = DP / 流匹配冷启动只采 k 步）闭环 n 个回合，环境种子 start 起，
    随机数种子 rng。返回指标和逐回合结果（最好覆盖率、成功、步数、彻底失败时是否卡住）。"""
    root, m, mode, s, n, rng, start = job
    torch.set_num_threads(1)
    base, _, k = mode.partition("@")
    kw = dict(dp_steps=int(k), dp_spacing="trailing") if k else {}
    met, tr = rollout_img(make_planner_img(root, m, s, base, _DEV, **kw), n, rng, start)
    best, succ = np.asarray(tr["best"], float), np.asarray(tr["success"], bool)
    stall = np.array([b < 0.5 and T.first_stall(ag) is not None for b, ag in zip(best, tr["agent"])])
    met.update(catastrophic=float(np.mean(best < 0.5)), near=float(np.mean((best >= 0.9) & ~succ)), episodes=n,
               stalled=int(stall.sum()), device=_DEV)
    return m, mode, s, start, met, dict(best=best, success=succ, steps=np.array([len(q) for q in tr["acts"]]), stall=stall)


# ----------------------------------------------------------------------------- 阶段

def train_keys():
    """传给训练子进程的参数：pusht.add_train_args 的全部，加上编码器和批大小等。"""
    ap = argparse.ArgumentParser()
    P.add_train_args(ap)
    return [x.dest for x in ap._actions if x.dest != "help"] + ["batch", "enc_lr", "enc_dim", "enc_kp", "log_every"]


MEM_NEED = {"nca": 11000, "dp": 7000}   # MiB：冒烟测试里的显存峰值（NCA 9.6 GB、DP 5.7 GB）加上 CUDA 上下文和余量


def gpu_free(g):
    """nvidia-smi 报告的空闲显存（MiB）；查不到时当作足够。"""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(g)],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 10 ** 6


def stage_train(a):
    """按显存排队：每块 GPU 上正在跑的任务的显存需求（MEM_NEED）加起来不超过 --gpu_mem，启动前 nvidia-smi 还要剩
    需求 + --gpu_reserve（给别人的任务留的）。NCA 最慢，排在前面。"""
    from concurrent.futures import FIRST_COMPLETED, wait
    root = out_root(a)
    if not os.path.exists(img_cache()):
        prep_images()
    jobs = [(v, s) for s in a.seeds for v in a.variants]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(model_dir(root, *j), "metrics.json"))]
    pending = sorted(jobs, key=lambda j: VARIANTS[j[0]][0] != "nca")
    passthrough = []
    for k in train_keys():
        v = getattr(a, k)
        if v is not None:
            passthrough += [f"--{k}", *map(str, v)] if isinstance(v, list) else [f"--{k}", str(v)]

    def launch(job, g):
        v, s = job
        d = model_dir(root, v, s)
        os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--job", VARIANTS[v][0], "--seed", str(s), "--out", d,
               "--device", f"cuda:{g}"] + passthrough + VARIANTS[v][1]   # 变体的参数在最后，覆盖前面的
        env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONIOENCODING="utf-8")
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%S')} 开始 {v}_seed{s}（cuda:{g}）", flush=True)
        with open(os.path.join(d, "log.txt"), "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=HERE).returncode
        print(f"{time.strftime('%H:%M:%S')} {'完成' if rc == 0 else '失败'} {v}_seed{s}（cuda:{g}），"
              f"{(time.time() - t0) / 60:.1f} 分钟", flush=True)

    used, running = {g: 0 for g in a.gpus}, {}
    with ThreadPoolExecutor(max(len(jobs), 1)) as ex:
        while pending or running:
            for job in list(pending):
                need = MEM_NEED[VARIANTS[job[0]][0]]
                for g in a.gpus:
                    if used[g] + need <= a.gpu_mem and gpu_free(g) >= need + a.gpu_reserve:
                        pending.remove(job)
                        used[g] += need
                        running[ex.submit(launch, job, g)] = (g, need)
                        time.sleep(30)                                 # 等它占上显存，再看下一个
                        break
            if running:
                done, _ = wait(list(running), timeout=60, return_when=FIRST_COMPLETED)
                for f in done:
                    g, need = running.pop(f)
                    used[g] -= need
            elif pending:
                time.sleep(60)                                         # 显存被别人占着：等


def state_final():
    """状态版 final 的结果（runs/pusht_tune/final.json），键 “模型/执行方式/种子”。"""
    p = os.path.join(T.OUT, "final.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def stage_final(a):
    root = out_root(a)
    jpath = os.path.join(root, "final.json")
    R = json.load(open(jpath, encoding="utf-8")) if os.path.exists(jpath) else {}
    jobs = [(root, m, mode, s, a.episodes, s + 1, TEST_SEED)                # 随机数种子 s + 1，同状态版 final
            for m in a.variants for mode in FINAL_MODES.get(m, ("fresh",)) for s in a.seeds
            if f"{m}/{mode}/{s}" not in R and os.path.exists(os.path.join(model_dir(root, m, s), "metrics.json"))]
    t0 = time.time()
    with eval_pool(a) as ex:
        for m, mode, s, _, met, _ in ex.map(eval_one, jobs):
            R[f"{m}/{mode}/{s}"] = met
            print(f"{m} {mode} seed {s}  score {met['score']:.3f}  success {met['success']:.3f}  catastrophic "
                  f"{met['catastrophic']:.3f}（卡住 {met['stalled']}）  {time.time() - t0:.0f}s", flush=True)
    json.dump(R, open(jpath, "w", encoding="utf-8"), indent=1)
    SR = state_final()
    L = [f"# 图像版最终对比（每个种子 {a.episodes} 个测试回合，测试种子 {TEST_SEED} 起，和状态版 final 同一批初始状态；"
         "均值 ± 种子间标准差）\n",
         "彻底失败 = 最好覆盖率 < 0.5；卡住 = 彻底失败的回合里推杆停住；差一点 = 最好覆盖率 ≥ 0.9 但没有成功。"
         "毫秒数是 500 个环境一批、有负载的服务器上测的，只看量级；编码器在 GPU 上，规划器在 CPU 上。"
         "“状态版”是同一个规划器在状态观测上的结果（pusht_tune.py --stage final）。\n",
         "| 模型 | 观测 | 执行方式 | 种子 | 得分 | 成功率 | 彻底失败 | 其中卡住 | 差一点 | 动作粗糙度 | 毫秒 / 次规划（编码器） |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in VARIANTS:
        for mode in FINAL_MODES.get(m, ("fresh",)):
            seeds = sorted(k.split("/")[2] for k in R if k.startswith(f"{m}/{mode}/"))
            r = [R[f"{m}/{mode}/{s}"] for s in seeds]
            if r:
                cat = sum(x["catastrophic"] * x["episodes"] for x in r)
                L.append(f"| {m} | 图像 | {mode} | {','.join(seeds)} | {P.fmt([x['score'] for x in r], nd=3)}"
                         f" | {P.fmt([x['success'] for x in r], True)} | {P.fmt([x['catastrophic'] for x in r], True)}"
                         f" | {sum(x['stalled'] for x in r) / max(cat, 1):.0%} | {P.fmt([x['near'] for x in r], True)}"
                         f" | {P.fmt([x['action_rough'] for x in r])} | {np.mean([x['ms_per_plan'] for x in r]):.0f}"
                         f"（{np.mean([x['ms_enc'] for x in r]):.0f}） |")
            sm = VARIANTS[m][2]
            seeds = sorted(k.split("/")[2] for k in SR if k.startswith(f"{sm}/{mode}/"))
            r = [SR[f"{sm}/{mode}/{s}"] for s in seeds]
            if r:
                L.append(f"| {sm} | 状态 | {mode} | {','.join(seeds)} | {P.fmt([x['score'] for x in r], nd=3)}"
                         f" | {P.fmt([x['success'] for x in r], True)} | {P.fmt([x['catastrophic'] for x in r], True)}"
                         f" | – | {P.fmt([x['near'] for x in r], True)} | {P.fmt([x['action_rough'] for x in r])}"
                         f" | {np.mean([x['ms_per_plan'] for x in r]):.0f} |")
    L.append("")
    for m in VARIANTS:
        ms = [json.load(open(os.path.join(model_dir(root, m, s), "metrics.json"), encoding="utf-8")) for s in a.seeds
              if os.path.exists(os.path.join(model_dir(root, m, s), "metrics.json"))]
        if ms:
            L.append(f"- {m}：规划器 {ms[0]['params_head']} 参数 + 编码器 {ms[0]['params_enc']} 参数；训练 "
                     f"{np.mean([x['train_minutes'] for x in ms]):.0f} 分钟（GPU，几个任务同时跑）；最后的训练损失 "
                     + "；".join(", ".join(f"{k} {v:.4f}" for k, v in x["fit"].items()) for x in ms))
    text = "\n".join(L) + "\n"
    open(os.path.join(root, "final.md"), "w", encoding="utf-8").write(text)
    print(text)


def stage_big(a):
    root = out_root(a)
    d = os.path.join(root, "big")
    os.makedirs(d, exist_ok=True)
    npz = lambda m, s: os.path.join(d, f"{m}_seed{s}.npz")
    Bb, N = 1000, a.big_episodes
    todo = [(m, s) for m in a.variants for s in a.seeds
            if not os.path.exists(npz(m, s)) and os.path.exists(os.path.join(model_dir(root, m, s), "metrics.json"))]
    jobs = [(root, m, "fresh", s, min(Bb, N - b), BIG_SEED + 10000 * s + b, BIG_SEED + 10000 * s + b)
            for m, s in todo for b in range(0, N, Bb)]                  # 随机数种子 = 环境种子起点，同状态版 big_one
    t0, parts = time.time(), {}
    with eval_pool(a) as ex:
        for m, _, s, start, met, out in ex.map(eval_one, jobs):
            out.update(rough=met["action_rough"], ms=met["ms_per_plan"], ms_enc=met["ms_enc"])
            parts.setdefault((m, s), []).append(out)
            print(f"  {m} seed {s} 环境种子 {start} 起：彻底失败 {int(np.sum(out['best'] < 0.5))}  ({time.time() - t0:.0f}s)",
                  flush=True)
            if len(parts[(m, s)]) == -(-N // Bb):
                ps = parts.pop((m, s))
                r = {k: np.concatenate([o[k] for o in ps]) for k in ("best", "success", "steps", "stall")}
                np.savez(npz(m, s), **r, rough=np.array([o["rough"] for o in ps]), ms=np.array([o["ms"] for o in ps]),
                         ms_enc=np.array([o["ms_enc"] for o in ps]), start=BIG_SEED + 10000 * s)
                st = T.big_stats(r)
                print(f"{m} seed {s}: {st['episodes']} 回合  得分 {st['score']:.3f}  成功 {st['success']:.3f}"
                      f"  彻底失败 {st['catastrophic']:.4f}（{st['n_cat']} 个，卡住 {st['stalled']}）", flush=True)
    big_report(a, root)


def big_report(a, root):
    """汇总图像版和状态版（runs/pusht_tune/big/）在同样回合上的逐回合结果。"""
    D = {}
    for tag, d in (("图像", os.path.join(root, "big")), ("状态", os.path.join(T.OUT, "big"))):
        if not os.path.isdir(d):
            continue
        names = list(VARIANTS) if tag == "图像" else [v[2] for v in VARIANTS.values()]
        for f in sorted(os.listdir(d)):
            if f.endswith(".npz") and "_seed" in f:
                m, s = f[:-4].rsplit("_seed", 1)
                if m in names:
                    D[(m, int(s))] = dict(np.load(os.path.join(d, f)))
    J = dict(models={}, pairs={})
    L = [f"# 图像版大样本对比（种子 s 的环境种子从 {BIG_SEED} + 10000·s 起，和状态版的大样本对比同一批回合）\n",
         "都用每次新 z / 新噪声的冷启动。彻底失败 = 最好覆盖率 < 0.5；卡住 = 彻底失败的回合里推杆停住（之后 8、16 步位移都 "
         "< 10 像素）；差一点 = 最好覆盖率 ≥ 0.9 但没有成功。均值 ± 种子间标准差；“合起来”把所有种子的回合放在一起算。\n",
         "| 模型 | 观测 | 种子 | 每个种子的回合 | 得分 | 成功率 | 彻底失败 | 彻底失败（合起来） | 其中卡住的 | 差一点 | 动作粗糙度 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = [x for m, v in VARIANTS.items() for x in (m, v[2])]
    for m in order:
        seeds = sorted(s for mm, s in D if mm == m)
        if not seeds:
            continue
        S = {s: T.big_stats(D[(m, s)]) for s in seeds}
        for s in seeds:
            J["models"][f"{m}/{s}"] = dict(S[s], rough=float(np.mean(D[(m, s)]["rough"])))
        allr = {k: np.concatenate([D[(m, s)][k] for s in seeds]) for k in ("best", "success", "steps", "stall")}
        A_ = T.big_stats(allr)
        J["models"][f"{m}/all"] = A_
        L.append(f"| {m} | {'图像' if m in VARIANTS else '状态'} | {','.join(map(str, seeds))}"
                 f" | {'/'.join(str(S[s]['episodes']) for s in seeds)} | {P.fmt([S[s]['score'] for s in seeds], nd=3)}"
                 f" | {P.fmt([S[s]['success'] for s in seeds], True)} | {P.fmt([S[s]['catastrophic'] for s in seeds], True)}"
                 f" | {100 * A_['catastrophic']:.2f}%（{A_['n_cat']} 个） | {A_['stalled'] / max(A_['n_cat'], 1):.0%}"
                 f" | {P.fmt([S[s]['near'] for s in seeds], True)} | {np.mean([np.mean(D[(m, s)]['rough']) for s in seeds]):.2f} |")
    L += ["\n逐种子（得分 / 成功率 / 彻底失败个数）：\n"]
    for m in order:
        seeds = sorted(s for mm, s in D if mm == m)
        if seeds:
            L.append(f"- {m}：" + "；".join(f"种子 {s} {J['models'][f'{m}/{s}']['score']:.3f} / "
                                           f"{100 * J['models'][f'{m}/{s}']['success']:.1f}% / {J['models'][f'{m}/{s}']['n_cat']}"
                                           for s in seeds))
    L += ["\n## 逐回合配对（同一个种子的两个模型跑的是同样的回合）\n",
          "差 = 前者 − 后者。得分差的 ± 是逐回合差的标准误；“只有前者 / 只有后者”是只在一个模型上发生的回合数，"
          "z = (b − c) / √(b + c)（McNemar）。“合起来”那行只算了回合的随机性，没算训练种子之间的差别。"
          "后三组是同一个规划器的图像版对状态版。\n",
          "| 前者 | 后者 | 种子 | 回合 | 得分差 | 成功率差 | 只有前者成功 / 只有后者成功 | z | 彻底失败差 | 只有前者彻底失败 / 只有后者 | z |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ma, mb in BIG_PAIRS + [(m, v[2]) for m, v in VARIANTS.items()]:
        seeds = sorted(s for mm, s in D if mm == ma and (mb, s) in D and len(D[(mb, s)]["best"]) == len(D[(ma, s)]["best"]))
        if not seeds:
            continue
        rows = [(str(s), D[(ma, s)], D[(mb, s)]) for s in seeds]
        if len(seeds) > 1:
            cat = lambda X, k: np.concatenate([x[k] for x in X])
            rows.append(("合起来", {k: cat([D[(ma, s)] for s in seeds], k) for k in ("best", "success")},
                         {k: cat([D[(mb, s)] for s in seeds], k) for k in ("best", "success")}))
        for lab, ra, rb in rows:
            p = T.big_pair(ra, rb)
            J["pairs"][f"{ma}|{mb}/{lab if lab != '合起来' else 'all'}"] = p
            sc, ca = p["success"], p["catastrophic"]
            L.append(f"| {ma} | {mb} | {lab} | {p['n']} | {p['d_score']:+.4f} ± {p['se_score']:.4f}"
                     f" | {100 * sc['diff']:+.1f} | {sc['only_a']} / {sc['only_b']} | {sc['z']:+.1f}"
                     f" | {100 * ca['diff']:+.2f} | {ca['only_a']} / {ca['only_b']} | {ca['z']:+.1f} |")
    json.dump(J, open(os.path.join(root, "big.json"), "w", encoding="utf-8"), indent=1)
    text = "\n".join(L) + "\n"
    open(os.path.join(root, "big.md"), "w", encoding="utf-8").write(text)
    print(text)


def stage_probe(a):
    """线性探针：各模型的编码器特征（当前帧，取中间 84×84）能多准地读出 T 块的位置和角度。按示范回合分：前 80% 的回合
    拟合岭回归（特征 → 块 x、y、sin θ、cos θ），后 20% 测。对照：随机初始化的编码器。结果在 probe.json / .md。"""
    import zarr
    root, dev = out_root(a), torch.device(a.device)
    z = zarr.open(P.DATA, "r")
    st, ends = z["data/state"][:], z["meta/episode_ends"][:]
    img = torch.as_tensor(np.load(img_cache()))
    n_tr = int(ends[int(len(ends) * 0.8) - 1])
    tgt = np.concatenate([st[:, 2:4], np.sin(st[:, 4:5]), np.cos(st[:, 4:5])], 1).astype(np.float64)
    o = (SIZE - CROP) // 2

    @torch.no_grad()
    def feats(enc):
        return torch.cat([enc(x.to(dev)[:, :, o:o + CROP, o:o + CROP].float() / 255.0).cpu() for x in img.split(512)]).double().numpy()

    def probe(F):
        X = np.concatenate([F, np.ones((len(F), 1))], 1)
        W = np.linalg.solve(X[:n_tr].T @ X[:n_tr] + 1e-3 * np.eye(X.shape[1]), X[:n_tr].T @ tgt[:n_tr])
        p, t = X[n_tr:] @ W, tgt[n_tr:]
        pos = np.linalg.norm(p[:, :2] - t[:, :2], axis=1)
        ang = np.degrees(np.abs((np.arctan2(p[:, 2], p[:, 3]) - np.arctan2(t[:, 2], t[:, 3]) + np.pi) % (2 * np.pi) - np.pi))
        return dict(pos_rmse=float(np.sqrt(np.mean(pos ** 2))), pos_median=float(np.median(pos)),
                    ang_median=float(np.median(ang)), ang_mean=float(ang.mean()), n_test=int(len(t)))

    def load(m, s):
        ck = torch.load(os.path.join(model_dir(root, m, s), "enc.pt"), map_location="cpu")
        enc = Encoder(ck["dim"], ck["kp"])
        enc.load_state_dict(ck["state"])
        return enc.to(dev).eval()

    torch.manual_seed(0)
    R = {"random/0": probe(feats(Encoder(a.enc_dim, a.enc_kp).to(dev).eval()))}
    for m in VARIANTS:
        for s in a.seeds:
            if os.path.exists(os.path.join(model_dir(root, m, s), "enc.pt")):
                R[f"{m}/{s}"] = probe(feats(load(m, s)))
                print(m, s, R[f"{m}/{s}"], flush=True)
    json.dump(R, open(os.path.join(root, "probe.json"), "w", encoding="utf-8"), indent=1)
    L = ["# 线性探针：编码器特征 → T 块的位置和角度\n",
         f"当前帧的 64 维特征（中间裁剪）做岭回归，拟合前 80% 的示范回合，在后 20% 的回合（{R['random/0']['n_test']} 帧）上测。"
         "位置误差是像素（环境 512 × 512），角度误差是度。均值 ± 种子间标准差。\n",
         "| 编码器 | 种子 | 位置 RMSE | 位置误差中位数 | 角度误差中位数 | 角度误差均值 |", "|---|---|---|---|---|---|"]
    for m in ["random"] + list(VARIANTS):
        seeds = sorted(k.split("/")[1] for k in R if k.split("/")[0] == m)
        r = [R[f"{m}/{s}"] for s in seeds]
        if r:
            L.append(f"| {m if m != 'random' else '随机初始化'} | {','.join(seeds)} | {P.fmt([x['pos_rmse'] for x in r], nd=1)}"
                     f" | {P.fmt([x['pos_median'] for x in r], nd=1)} | {P.fmt([x['ang_median'] for x in r], nd=1)}"
                     f" | {P.fmt([x['ang_mean'] for x in r], nd=1)} |")
    text = "\n".join(L) + "\n"
    open(os.path.join(root, "probe.md"), "w", encoding="utf-8").write(text)
    print(text)


class PoseNoise:
    """状态版规划器的观测加误差：T 块的位置加 N(0, σp²)（像素），角度加 N(0, σa²)（度）。当前帧和上一帧加同一个误差
    （从图像估计位姿时，相邻两帧的误差应该是相关的），每次规划重新抽；推杆位置不加（图像版里推杆位置是直接给的）。"""

    def __init__(self, inner, sp, sa, rng):
        self.inner, self.sp, self.sa, self.rng = inner, sp, sa, rng

    def reset(self, E):
        self.inner.reset(E)

    @property
    def calls(self):
        return self.inner.calls

    def plan(self, obs):
        o, E = obs.clone(), len(obs)
        dp = torch.as_tensor(self.rng.normal(size=(E, 2)) * self.sp / 256.0, dtype=o.dtype)
        da = torch.as_tensor(np.radians(self.rng.normal(size=E) * self.sa), dtype=o.dtype)
        for b in (2, 8):                                               # 当前帧、上一帧：块 x、y 在 b、b+1，sin θ、cos θ 在 b+2、b+3
            o[:, b:b + 2] += dp
            th = torch.atan2(o[:, b + 2], o[:, b + 3]) + da
            o[:, b + 2], o[:, b + 3] = torch.sin(th), torch.cos(th)
        return self.inner.plan(o)


OBS_NOISE = [2.0, 4.0, 8.0]                                            # σ：位置（像素）和角度（度）用同一个数


def obsnoise_one(job):
    m, s, sig, n = job
    torch.set_num_threads(1)
    pl = PoseNoise(P.make_planner(T.model_kind(m), T.model_path(m, s), "fresh"), sig, sig, np.random.default_rng(1000 + s))
    met, tr = P.rollout(pl, n, s + 1)                                  # 随机数种子、测试回合同状态版 final
    best, succ = np.asarray(tr["best"], float), np.asarray(tr["success"], bool)
    stall = np.array([b < 0.5 and T.first_stall(ag) is not None for b, ag in zip(best, tr["agent"])])
    met.update(catastrophic=float(np.mean(best < 0.5)), near=float(np.mean((best >= 0.9) & ~succ)),
               middle=float(np.mean((best >= 0.5) & (best < 0.9))), stalled=int(stall.sum()), episodes=n)
    return m, s, sig, met


def stage_obsnoise(a):
    """位姿误差敏感度：状态版的三个规划器（se_global、dp_small、fm_small），观测里 T 块的位姿加误差（PoseNoise，OBS_NOISE），
    每个种子 --episodes 个测试回合。σ = 0 取状态版 final 的结果。结果在 obsnoise.json / .md（在 --out_root 下）。"""
    root = out_root(a)
    os.makedirs(root, exist_ok=True)
    models = [v[2] for v in VARIANTS.values()]
    jobs = [(m, s, sig, a.episodes) for m in models for s in a.seeds for sig in OBS_NOISE]
    R, t0 = {}, time.time()
    with ProcessPoolExecutor(min(a.eval_jobs, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        for m, s, sig, met in ex.map(obsnoise_one, jobs):
            R[f"{m}/{sig:g}/{s}"] = met
            print(f"{m} σ {sig:g} seed {s}  score {met['score']:.3f}  success {met['success']:.3f}  "
                  f"catastrophic {met['catastrophic']:.3f}  middle {met['middle']:.3f}  {time.time() - t0:.0f}s", flush=True)
    SR = state_final()
    for m in models:
        for s in a.seeds:
            x = SR.get(f"{m}/fresh/{s}")
            if x:
                R[f"{m}/0/{s}"] = dict(x, middle=1.0 - x["success"] - x["near"] - x["catastrophic"])
    json.dump(R, open(os.path.join(root, "obsnoise.json"), "w", encoding="utf-8"), indent=1)
    L = ["# 位姿误差敏感度：状态版规划器看到的 T 块位姿加误差\n",
         f"每个种子 {a.episodes} 个测试回合（同状态版 final）。块的位置加 N(0, σ²) 像素、角度加 N(0, σ²) 度，当前帧和上一帧同一个误差，"
         "每次规划重新抽；推杆位置不加。σ = 0 是状态版 final。中间 = 最好覆盖率 0.5–0.9。均值 ± 种子间标准差。\n",
         "| 规划器 | σ | 得分 | 成功率 | 差一点 | 中间 | 彻底失败 |", "|---|---|---|---|---|---|---|"]
    for m in models:
        for sig in [0.0] + OBS_NOISE:
            r = [R[f"{m}/{sig:g}/{s}"] for s in a.seeds if f"{m}/{sig:g}/{s}" in R]
            if r:
                L.append(f"| {m} | {sig:g} | {P.fmt([x['score'] for x in r], nd=3)} | {P.fmt([x['success'] for x in r], True)}"
                         f" | {P.fmt([x['near'] for x in r], True)} | {P.fmt([x['middle'] for x in r], True)}"
                         f" | {P.fmt([x['catastrophic'] for x in r], True)} |")
    text = "\n".join(L) + "\n"
    open(os.path.join(root, "obsnoise.md"), "w", encoding="utf-8").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["prep", "train", "final", "big", "big_report", "probe", "obsnoise"])
    ap.add_argument("--job", choices=["nca", "dp"], help="训练一个模型（--stage train 调用）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=256)
    P.add_train_args(ap)
    ap.add_argument("--enc_lr", type=float, default=3e-4, help="编码器的学习率（规划器的学习率仍是 --nca_lr / --dp_lr）")
    ap.add_argument("--enc_dim", type=int, default=64, help="每帧图像特征的维数")
    ap.add_argument("--enc_kp", type=int, default=32, help="空间 softmax 的关键点数")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--big_episodes", type=int, default=8000)
    ap.add_argument("--log_every", type=int, default=1000)
    ap.add_argument("--eval_jobs", type=int, default=24, help="评估进程数")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--gpu_mem", type=int, default=19500, help="每块 GPU 上本阶段的训练任务最多占的显存（MiB，按 MEM_NEED 估）")
    ap.add_argument("--gpu_reserve", type=int, default=5000, help="启动训练任务时 GPU 上至少还要剩的显存（MiB），留给别人")
    ap.add_argument("--out", default=None, help="--job 的输出目录")
    ap.add_argument("--out_root", default=os.path.join("runs", "pusht_image"), help="各阶段的输出目录（相对本文件所在目录）")
    a = ap.parse_args()
    if a.job:
        run_job(a)
    elif a.stage == "prep":
        prep_images()
    elif a.stage == "train":
        stage_train(a)
    elif a.stage == "final":
        stage_final(a)
    elif a.stage == "big":
        stage_big(a)
    elif a.stage == "big_report":
        big_report(a, out_root(a))
    elif a.stage == "probe":
        stage_probe(a)
    elif a.stage == "obsnoise":
        stage_obsnoise(a)


if __name__ == "__main__":
    main()
