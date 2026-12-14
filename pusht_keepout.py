#!/usr/bin/env python3
"""
Push-T（状态版）上的测试时禁区（NOTES.md 第 22 节）：检验摘要第一条“避开新障碍不挑生成器，靠的是代价梯度本身”
（第 14 节，二维导航）在 Push-T 上是否也成立。

每个回合放一个圆形禁区（半径 --radius 像素），推杆（圆，半径 15）不能进去。禁区不是物体：T 块可以从上面滑过去，
仿真也不知道它。策略看不到禁区，只能在推理时修补计划：post = 生成完再沿 −η∇C 推 K 次（同第 14 节）；
normal = 只推垂直于路径方向的分量（同第 16 节）。模型不重训，都是只用示范训练的（第 18、19 节），种子 0–2：
  se_global（NCA）、dp_small（小 DP，DDIM 10 步）、fm_small（流匹配，Euler 10 步）、mlp_imle（同目标的 MLP）、dp（大 DP）。
都用每次新 z / 新噪声的冷启动，执行 8 步再重新规划。

禁区怎么放（只看初始状态，和生成器无关；--stage scenes）：
  - 推杆起点在 T 块背对目标的一侧（推杆起点 − T 块中心 和 目标中心 − T 块中心 的点积 < 0）。这样禁区挡在推杆走向
    T 块的路上，不在 T 块被推向目标的路上。T 块中心取局部坐标 (0, 45)，同 pymunk 的重心。
  - 圆心在“推杆起点 → T 块中心”的线段上。记 ρ = R + 15 + margin（代价的作用半径，按推杆圆心算），线段上满足下面三条的点里，
    取最长的连续一段的中点：离推杆起点 ≥ ρ + 10；离 T 块（初始位姿的多边形）≥ ρ + 15；离目标位姿的 T 块 ≥ ρ + 15。
    后两条保证推杆贴着 T 块（圆心离 T 块 15 像素）时不在代价的作用范围里。
  - 不满足的初始状态不用。环境种子从 SCENE_SEED 起依次试，取前 --episodes 个能放的；所有模型、种子、引导方式都用同一批
    回合，可以逐回合配对。
代价：C = Σ relu(ρ − ‖q − c‖)²，q 取“当前推杆位置 → 16 个航点”折线上的插值点（每段 4 个），同第 13 节，坐标归一化到 [−1, 1]。
违规：执行时推杆圆心离禁区圆心 < R + 15（每一步按“上一步位置 → 这一步位置”的线段算最近距离）。
受约束的指标：把第一次违规当成撞上，回合在那一刻结束。受约束得分 = 第一次违规之前（不含违规的那一步）的最好覆盖率，
受约束成功 = 违规之前就成功。仿真本身不中断，所以不引导时和 pusht.rollout 的回合完全一样（--stage check 核对）。

用法
  python pusht_keepout.py --stage scenes                  # 生成能放禁区的回合，存 runs/pusht_keepout/scenes_R30_m15.npz
  python pusht_keepout.py --stage check                   # 核对：几何、不引导时和 pusht.rollout 逐回合相同、推动能把计划推出去
  python pusht_keepout.py --stage run --jobs 16           # 模型 × 种子 × 引导方式，已有的结果跳过
  python pusht_keepout.py --stage summary                 # 汇总成 runs/pusht_keepout/summary.md / .json
输出在 runs/pusht_keepout/，汇总复制到 results/pusht_keepout/。
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

import action_nca as A
import pusht as P
import pusht_tune as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs", "pusht_keepout")
MODELS = ["se_global", "dp_small", "fm_small", "mlp_imle", "dp"]
LABEL = {"se_global": "NCA", "dp_small": "小 DP", "fm_small": "流匹配", "mlp_imle": "同目标的 MLP", "dp": "大 DP"}
SETTINGS = {"none": (0.0, "full"),
            "post0.01": (0.01, "full"), "post0.03": (0.03, "full"), "post0.1": (0.1, "full"), "post0.3": (0.3, "full"),
            "normal0.03": (0.03, "normal"), "normal0.1": (0.1, "normal"), "normal0.3": (0.3, "normal")}
GUIDED = [k for k in SETTINGS if k != "none"]
MAIN = ["se_global", "dp_small", "fm_small", "dp"]   # 判定用的四个主要模型；同目标的 MLP 没单独调（第 19.13 节），只报告
SCENE_SEED = 700000      # 环境种子从这里起试（用过的：测试 100000 起，DAgger 200000，DART 300000，两轮收集 400000、500000，大样本 600000 起）
AGENT_R = 15.0
GOAL = np.array([256.0, 256.0, np.pi / 4])
TEE_LOCAL = [np.array([[-60.0, 30.0], [60.0, 30.0], [60.0, 0.0], [-60.0, 0.0]]),       # 横条（gym_pusht add_tee 的 vertices1）
             np.array([[-15.0, 30.0], [-15.0, 120.0], [15.0, 120.0], [15.0, 30.0]])]   # 竖条（vertices2）
TEE_CENTER = np.array([[0.0, 45.0]])                                                 # pymunk 的重心（两块重心的平均）


# ----------------------------------------------------------------------------- 几何

def world(pose, V):
    """T 块局部坐标的点 V (n, 2) 在位姿 pose = (x, y, θ) 下的世界坐标（同 pymunk 的 local_to_world）。"""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * V[:, 0] - s * V[:, 1], pose[1] + s * V[:, 0] + c * V[:, 1]], 1)


def poly_dist(pts, polys):
    """点 pts (N, 2) 到若干凸多边形的并集的距离，在里面为 0。"""
    out = np.full(len(pts), np.inf)
    for V in polys:
        e = np.roll(V, -1, 0) - V
        rel = pts[:, None] - V[None]
        t = np.clip((rel * e[None]).sum(-1) / (e ** 2).sum(-1)[None], 0.0, 1.0)
        d = np.linalg.norm(rel - t[..., None] * e[None], axis=-1).min(1)
        cr = e[None, :, 0] * rel[..., 1] - e[None, :, 1] * rel[..., 0]
        inside = (cr >= 0).all(1) | (cr <= 0).all(1)
        out = np.minimum(out, np.where(inside, 0.0, d))
    return out


def place_disk(state, R, margin):
    """初始状态 → (禁区圆心, 原因)。原因：ok / side（推杆在 T 块朝目标的一侧）/ room（线段上没有满足条件的点）。"""
    a = np.asarray(state[:2], float)
    pose = np.asarray(state[2:5], float)
    Tp, Gp = [world(pose, V) for V in TEE_LOCAL], [world(GOAL, V) for V in TEE_LOCAL]
    c0, cg = world(pose, TEE_CENTER)[0], world(GOAL, TEE_CENTER)[0]
    if np.dot(a - c0, cg - c0) >= 0:
        return None, "side"
    L = np.linalg.norm(c0 - a)
    u = (c0 - a) / L
    ts = np.arange(0.0, L, 1.0)
    pts = a + ts[:, None] * u
    rho = R + AGENT_R + margin
    ok = (ts >= rho + 10) & (poly_dist(pts, Tp) >= rho + 15) & (poly_dist(pts, Gp) >= rho + 15)
    if not ok.any():
        return None, "room"
    idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    r = max(runs, key=len)
    return pts[r[len(r) // 2]], "ok"


def seg_dist(p, q, c):
    """点 c 到线段 p → q 的距离。"""
    d = q - p
    n2 = float(d @ d)
    t = 0.0 if n2 < 1e-12 else min(1.0, max(0.0, float((c - p) @ d) / n2))
    return float(np.linalg.norm(p + t * d - c))


# ----------------------------------------------------------------------------- 引导

def disk_cost(plan, pos, C, rho, n=4):
    """每条计划的禁区代价 Σ relu(ρ − ‖q − c‖)²，q 取“当前位置 → 各航点”折线上的插值点（同 action_nca.plan_cost，没有矩形）。
    plan: (B, T_P, 2)，pos: (B, 2)，C: (B, 2) 禁区圆心，都是归一化坐标。返回 (B,)。"""
    Q = torch.cat([pos[:, None], plan], 1)
    ts = torch.linspace(0.0, 1.0, n + 1, dtype=plan.dtype)[:-1].view(1, 1, -1, 1)
    pts = (Q[:, :-1, None] + ts * (Q[:, 1:, None] - Q[:, :-1, None])).flatten(1, 2)
    d = torch.sqrt(((pts - C[:, None]) ** 2).sum(-1) + 1e-12)
    return (torch.relu(rho - d) ** 2).sum(1)


class PostGuard:
    """包住一个规划器：生成完再沿 −η∇C 推 K 次（post）；proj = "normal" 时只推垂直于路径方向的分量。eta = 0 时原样返回。"""

    def __init__(self, inner, eta, proj, K, rho):
        self.inner, self.eta, self.proj, self.K, self.rho = inner, eta, proj, K, rho
        self.C = None

    @property
    def calls(self):
        return self.inner.calls

    def reset(self, E):
        self.inner.reset(E)

    def set_disks(self, C):
        self.C = torch.as_tensor(np.asarray(C), dtype=torch.float32)

    def plan(self, obs):
        p = self.inner.plan(obs)
        if self.eta <= 0 or self.C is None:
            return p
        pos = obs[:, :2]
        with torch.enable_grad():
            for _ in range(self.K):
                x = p.detach().requires_grad_(True)
                g, = torch.autograd.grad(disk_cost(x, pos, self.C, self.rho).sum(), x)
                if self.proj == "normal":
                    g = A.path_normal(g, x.detach(), pos)
                p = x.detach() - self.eta * g
        return p.detach()


# ----------------------------------------------------------------------------- 评估

def rollout_keepout(planner, seeds, centers, R, torch_seed, keep=0):
    """E 个环境同步执行（同 pusht.rollout，环境种子是 seeds 列表）。centers (E, 2) 是禁区圆心（像素），None 时没有禁区。
    返回逐回合的结果 dict（数组）和前 keep 个回合的推杆轨迹、执行的动作（补 NaN 到 301、300 步）。"""
    import gym_pusht  # noqa: F401  注册环境
    import gymnasium as gym
    torch.manual_seed(torch_seed)
    E = len(seeds)
    envs = [gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped for _ in range(E)]
    states = np.stack([env.reset(seed=int(sd))[0] for sd, env in zip(seeds, envs)]).astype(np.float32)
    prev = states.copy()
    planner.reset(E)
    has = centers is not None
    if has:
        centers = np.asarray(centers, float)
        if hasattr(planner, "set_disks"):
            planner.set_disks(centers / 256.0 - 1.0)
    lim = R + AGENT_R
    alive, best, success = np.ones(E, bool), np.zeros(E), np.zeros(E, bool)
    cbest, csucc = np.zeros(E), np.zeros(E, bool)
    viol, first_v = np.zeros(E, bool), np.full(E, -1)
    dmin, tmin = np.full(E, np.inf), np.full(E, np.inf)
    last_tgt = states[:, :2].astype(float).copy()                       # 目标折线从推杆起点开始
    acts, agent = [[] for _ in range(E)], [[s[:2].copy()] for s in states]
    plan_time, n_plans = 0.0, 0
    for t0 in range(0, P.MAX_STEPS, P.T_A):
        obs = torch.from_numpy(np.concatenate([P.feat(states), P.feat(prev)], 1))
        tic = time.perf_counter()
        plan = (planner.plan(obs).numpy() + 1.0) * 256.0                  # (E, 16, 2) 像素
        plan_time += time.perf_counter() - tic
        n_plans += 1
        for k in range(min(P.T_A, P.MAX_STEPS - t0)):
            prev = states.copy()
            for e in np.flatnonzero(alive):
                s, r, term, _, _ = envs[e].step(plan[e, k])
                if has:
                    d = seg_dist(prev[e, :2].astype(float), s[:2].astype(float), centers[e])
                    dmin[e] = min(dmin[e], d)
                    tmin[e] = min(tmin[e], seg_dist(last_tgt[e], plan[e, k].astype(float), centers[e]))
                    last_tgt[e] = plan[e, k]
                    if d < lim and not viol[e]:
                        viol[e], first_v[e] = True, len(acts[e])
                states[e] = s
                best[e] = max(best[e], r)
                if not viol[e]:
                    cbest[e] = max(cbest[e], r)
                acts[e].append(plan[e, k].copy())
                agent[e].append(s[:2].copy())
                if term:
                    success[e], alive[e] = True, False
                    csucc[e] = not viol[e]
            if not alive.any():
                break
        if not alive.any():
            break
    stall_t = np.array([-1 if (t := T.first_stall(np.array(ag))) is None else t for ag in agent])
    stall_d = np.array([np.linalg.norm(np.array(agent[e][t]) - centers[e]) if has and t >= 0 else np.nan
                        for e, t in enumerate(stall_t)])
    rough = float(np.mean([np.linalg.norm(np.diff(np.array(q), 2, axis=0), axis=1).mean() for q in acts if len(q) > 2]))
    out = dict(best=best, success=success, cbest=cbest, csucc=csucc, viol=viol, first_v=first_v, dmin=dmin, tmin=tmin,
               steps=np.array([len(q) for q in acts]), stall_t=stall_t, stall_d=stall_d,
               rough=rough, ms=1000 * plan_time / n_plans, calls=planner.calls / n_plans)
    if keep:
        pa = np.full((keep, P.MAX_STEPS + 1, 2), np.nan, np.float32)
        pc = np.full((keep, P.MAX_STEPS, 2), np.nan, np.float32)
        for e in range(min(keep, E)):
            pa[e, :len(agent[e])] = np.array(agent[e])
            pc[e, :len(acts[e])] = np.array(acts[e])
        out.update(path_agent=pa, path_act=pc)
    return out


def tseed(s, b):
    """规划器的随机数种子：同一个（模型种子, 批）在所有引导方式下相同，所以不引导和引导的随机数是对齐的。"""
    return 7 + 1000 * s + b


def make_guard(m, s, setting, R, margin, K):
    eta, proj = SETTINGS[setting]
    inner = P.make_planner(T.model_kind(m), T.model_path(m, s), "fresh")
    return PostGuard(inner, eta, proj, K, (R + AGENT_R + margin) / 256.0)


def run_one(job):
    m, s, setting, b, seeds, centers, R, margin, K, keep = job
    torch.set_num_threads(1)
    t0 = time.time()
    out = rollout_keepout(make_guard(m, s, setting, R, margin, K), seeds, centers, R, tseed(s, b), keep)
    out["sec"] = time.time() - t0
    return (m, s, setting, b), out


# ----------------------------------------------------------------------------- 阶段

def scenes_path(a):
    return os.path.join(OUT, f"scenes_R{a.radius:g}_m{a.margin:g}.npz")


def stage_scenes(a):
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    os.makedirs(OUT, exist_ok=True)
    env = gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped
    seeds, centers, states, why = [], [], [], {"ok": 0, "side": 0, "room": 0}
    sd = SCENE_SEED
    while len(seeds) < a.episodes:
        st = env.reset(seed=sd)[0]
        c, w = place_disk(st, a.radius, a.margin)
        why[w] += 1
        if c is not None:
            seeds.append(sd)
            centers.append(c)
            states.append(st)
        sd += 1
    seeds, centers, states = np.array(seeds), np.array(centers), np.array(states)
    np.savez(scenes_path(a), seeds=seeds, centers=centers, states=states, radius=a.radius, margin=a.margin,
             tried=sd - SCENE_SEED, why=json.dumps(why))
    rho = a.radius + AGENT_R + a.margin
    dA = np.linalg.norm(centers - states[:, :2], axis=1)
    dT = np.array([poly_dist(c[None], [world(s[2:5], V) for V in TEE_LOCAL])[0] for c, s in zip(centers, states)])
    dG = poly_dist(centers, [world(GOAL, V) for V in TEE_LOCAL])
    q = lambda x: " / ".join(f"{v:.0f}" for v in np.percentile(x, [0, 25, 50, 75, 100]))
    tried = sd - SCENE_SEED
    print(f"半径 {a.radius}，margin {a.margin}（代价作用半径 ρ = {rho:.0f} 像素，违规线 {a.radius + AGENT_R:.0f}）")
    print(f"试了 {tried} 个初始状态（环境种子 {SCENE_SEED}–{sd - 1}），能放 {len(seeds)} 个（{len(seeds) / tried:.1%}）；"
          f"推杆在朝目标的一侧 {why['side']}（{why['side'] / tried:.1%}），线段上没地方 {why['room']}（{why['room'] / tried:.1%}）")
    print(f"圆心离推杆起点（最小 / 四分位 / 中位 / 四分位 / 最大，像素）：{q(dA)}")
    print(f"圆心离 T 块：{q(dT)}；离目标位姿的 T 块：{q(dG)}")


def stage_check(a):
    """1) TEE_LOCAL 和环境里的 T 块一致，world() 和 pymunk 的 local_to_world 一致；2) 不引导时和 pusht.rollout 逐回合相同
    （连续的测试种子 100000 起，没有禁区）；3) 合成的计划：一条斜穿禁区的直线，推完以后代价为 0。"""
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    torch.set_num_threads(1)                                            # 同正式评估（run_one）
    res = {}
    env = gym.make("gym_pusht/PushT-v0", obs_type="state").unwrapped
    sc = np.load(scenes_path(a))
    err = 0.0
    for sd in sc["seeds"][:50]:
        st = env.reset(seed=int(sd))[0]
        for sh in env.block.shapes:
            W = np.array([tuple(env.block.local_to_world(v)) for v in sh.get_vertices()])
            L_ = np.array([tuple(v) for v in sh.get_vertices()])
            k = int(np.argmin([np.abs(np.sort(L_, 0) - np.sort(V, 0)).max() for V in TEE_LOCAL]))
            err = max(err, np.abs(np.sort(L_, 0) - np.sort(TEE_LOCAL[k], 0)).max())
            err = max(err, np.abs(world(st[2:5].astype(float), L_) - W).max())
    res["geometry_max_err_px"] = float(err)
    print(f"几何：局部顶点和世界坐标的最大误差 {err:.2e} 像素（状态是 float32，所以 1e-4 量级以内算一致）")
    n = a.check_episodes
    for m in a.check_models:
        pl = make_guard(m, 0, "none", a.radius, a.margin, a.K)
        mine = rollout_keepout(pl, list(range(P.TEST_SEED, P.TEST_SEED + n)), None, a.radius, 1, keep=n)
        met, tr = P.rollout(P.make_planner(T.model_kind(m), T.model_path(m, 0), "fresh"), n, 1, start=P.TEST_SEED)
        met2, tr2 = P.rollout(P.make_planner(T.model_kind(m), T.model_path(m, 0), "fresh"), n, 1, start=P.TEST_SEED)
        # 覆盖率奖励有 1e-16 量级的浮点误差，pusht.rollout 自己重跑两次也有（tr 对 tr2），所以和它自己重跑的差比：
        # 得分差 < 1e-9，推杆轨迹的差不超过 pusht.rollout 自己重跑的差（或 < 1e-3 像素），成功、步数完全相同
        dagent = lambda P_, tr_: max(float(np.abs(P_[e, :len(q)] - q).max()) for e, q in enumerate(tr_["agent"]))
        d_best = float(np.abs(mine["best"] - np.asarray(tr["best"])).max())
        d_agent = dagent(mine["path_agent"], tr)
        pa2 = np.full_like(mine["path_agent"], np.nan)
        for e, q in enumerate(tr2["agent"]):
            pa2[e, :len(q)] = q
        d_self = dagent(pa2, tr)
        same = bool(d_best < 1e-9 and (d_agent <= d_self or d_agent < 1e-3)
                    and np.array_equal(mine["success"], np.asarray(tr["success"]))
                    and np.array_equal(mine["steps"], np.array([len(q) for q in tr["acts"]])))
        res[f"same_as_rollout/{m}"] = dict(same=same, max_best_diff=d_best, max_agent_diff=d_agent, rollout_self_agent_diff=d_self)
        print(f"{m} 种子 0，{n} 个测试回合：不引导时和 pusht.rollout 逐回合{'相同' if same else '不同！'}"
              f"（得分最大差 {d_best:.1e}，推杆轨迹最大差 {d_agent:.1e} 像素，pusht.rollout 自己重跑 {d_self:.1e}；"
              f"得分 {mine['best'].mean():.3f} 对 {np.mean(tr['best']):.3f}）")
    # 合成的计划：从 (−0.5, −0.5) 到 (0.5, 0.52) 的直线（几乎穿过圆心），禁区在原点
    rho = (a.radius + AGENT_R + a.margin) / 256.0
    pos = torch.tensor([[-0.5, -0.5]])
    line = torch.stack([torch.linspace(-0.45, 0.5, P.T_P), torch.linspace(-0.45, 0.52, P.T_P)], 1)[None]
    C = torch.zeros(1, 2)
    for setting in GUIDED:
        eta, proj = SETTINGS[setting]

        class Fixed:
            calls = 0

            def reset(self, E):
                pass

            def plan(self, obs):
                return line.clone()
        g = PostGuard(Fixed(), eta, proj, a.K, rho)
        g.set_disks(C.numpy())
        p = g.plan(torch.cat([pos, torch.zeros(1, 10)], 1))
        c0, c1 = disk_cost(line, pos, C, rho).item(), disk_cost(p, pos, C, rho).item()
        dmin_ = float(torch.cdist(torch.cat([pos[:, None], p], 1)[0], C).min()) * 256
        res[f"synthetic/{setting}"] = dict(cost_before=c0, cost_after=c1, min_waypoint_dist_px=dmin_)
        print(f"合成计划，{setting}：代价 {c0:.4f} → {c1:.6f}，航点离圆心最近 {dmin_:.0f} 像素（ρ = {rho * 256:.0f}）")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=1, ensure_ascii=False)


def npz_path(a, m, s, setting):
    return os.path.join(OUT, a.tag, f"{m}_seed{s}_{setting}.npz")


def stage_run(a):
    sc = np.load(scenes_path(a))
    assert float(sc["radius"]) == a.radius and float(sc["margin"]) == a.margin, "scenes.npz 的半径或 margin 和参数不一致"
    seeds, centers = sc["seeds"][:a.episodes], sc["centers"][:a.episodes]
    N, B = len(seeds), a.batch
    os.makedirs(os.path.join(OUT, a.tag), exist_ok=True)
    order = sorted(a.models, key=lambda m: m != "dp")                   # 大 DP 最慢，先跑
    todo = [(m, s, st) for m in order for s in a.seeds for st in a.settings if not os.path.exists(npz_path(a, m, s, st))]
    jobs = [(m, s, st, b // B, seeds[b:b + B], centers[b:b + B], a.radius, a.margin, a.K, a.keep if (b == 0 and s == 0) else 0)
            for m, s, st in todo for b in range(0, N, B)]
    nb = -(-N // B)
    print(f"{len(todo)} 个（模型, 种子, 引导方式），{len(jobs)} 批，每批 ≤ {B} 个回合，{a.jobs} 个进程", flush=True)
    t0, parts = time.time(), {}
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        for key, out in ex.map(run_one, jobs):
            m, s, st, b = key
            parts.setdefault((m, s, st), {})[b] = out
            print(f"  {m} 种子 {s} {st} 批 {b}：违规 {out['viol'].mean():.3f}  受约束得分 {out['cbest'].mean():.3f}"
                  f"  得分 {out['best'].mean():.3f}  {out['sec']:.0f}s（总 {time.time() - t0:.0f}s）", flush=True)
            if len(parts[(m, s, st)]) == nb:
                got = parts.pop((m, s, st))
                ps = [got[i] for i in range(nb)]
                arr = {k: np.concatenate([o[k] for o in ps]) for k in ps[0] if isinstance(ps[0][k], np.ndarray) and not k.startswith("path")}
                extra = {k: ps[0][k] for k in ps[0] if k.startswith("path")}
                np.savez(npz_path(a, m, s, st), **arr, **extra, seeds=seeds, rough=np.array([o["rough"] for o in ps]),
                         ms=np.array([o["ms"] for o in ps]), calls=np.array([o["calls"] for o in ps]),
                         sec=np.array([o["sec"] for o in ps]))
    print(f"完成，用时 {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- 汇总

def load_all(a):
    D = {}
    d = os.path.join(OUT, a.tag)
    for m in MODELS:
        for s in a.seeds:
            for st in SETTINGS:
                f = npz_path(a, m, s, st)
                if os.path.exists(f):
                    D[(m, s, st)] = dict(np.load(f))
    return D


def ep_metrics(r, idx=None):
    """逐回合结果 r（可选只取 idx 里的回合）→ 指标。"""
    g = (lambda x: x) if idx is None else (lambda x: x[idx])
    best, cbest = g(r["best"]), g(r["cbest"])
    st = g(r["stall_t"])
    return dict(viol=float(g(r["viol"]).mean()), cscore=float(cbest.mean()), csucc=float(g(r["csucc"]).mean()),
                score=float(best.mean()), succ=float(g(r["success"]).mean()), cat=float((best < 0.5).mean()),
                tviol=float((g(r["tmin"]) < r["lim"]).mean()), stall=float((st >= 0).mean()),
                stall_zone=float(((st >= 0) & (g(r["stall_d"]) < r["lim"] + 30)).mean()))


def stage_summary(a):
    sc = np.load(scenes_path(a))
    lim = float(sc["radius"]) + AGENT_R
    D = load_all(a)
    for r in D.values():
        r["lim"] = lim
    N = len(next(iter(D.values()))["best"]) if D else 0               # 实际用的回合数（scenes 里的前 N 个）
    models = [m for m in MODELS if any((m, s, "none") in D for s in a.seeds)]
    seeds_of = lambda m, st: [s for s in a.seeds if (m, s, st) in D]
    J = dict(models={}, best={}, pairs={})
    pct = lambda v: f"{100 * v:.1f}"
    fm = lambda xs, f=pct: f"{f(np.mean(xs))}（{'/'.join(f(x) for x in xs)}）" if len(xs) > 1 else f(xs[0])
    L = [f"# Push-T 上的测试时禁区（tag {a.tag}）\n",
         f"半径 {float(sc['radius']):.0f} 像素，margin {float(sc['margin']):.0f}（代价作用半径 {lim + float(sc['margin']):.0f}，违规线 {lim:.0f}，按推杆圆心算），"
         f"{N} 个回合（能放禁区的前 {N} 个，环境种子 {int(sc['seeds'][0])} 起；生成时试了 {int(sc['tried'])} 个初始状态，能放 {len(sc['seeds'])} 个）。"
         "每个模型都用每次新 z / 新噪声的冷启动，post 推 K 次。括号里是逐种子。\n"]
    # 表 1：违规率和受约束得分
    for key, name, f in (("viol", "违规率（%）", pct), ("cscore", "受约束得分（第一次违规就算结束）", lambda v: f"{v:.3f}"),
                         ("score", "不算违规的得分", lambda v: f"{v:.3f}"), ("stall_zone", "停在禁区前（卡住时离禁区圆心 < 违规线 + 30，%）", pct)):
        L += [f"\n## {name}\n", "| 模型 | " + " | ".join(SETTINGS) + " |", "|---|" + "---|" * len(SETTINGS)]
        for m in models:
            cells = []
            for st in SETTINGS:
                ss = seeds_of(m, st)
                if not ss:
                    cells.append("–")
                    continue
                vals = [ep_metrics(D[(m, s, st)])[key] for s in ss]
                cells.append(fm(vals, f))
                J["models"].setdefault(m, {}).setdefault(st, {})[key] = vals
            L.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    # 表 2：每个模型最好的引导方式（按 3 个种子平均的受约束得分），以及二折交叉验证
    L += ["\n## 每个模型最好的引导方式（按受约束得分挑）\n",
          "任务代价 = 不引导时不算违规的得分（= 没有禁区时的得分，同样的回合）− 最好的引导方式的受约束得分。"
          "交叉验证：每个种子的回合分成前一半和后一半，在一半上挑（种子合起来），在另一半上算，两半交换后合起来。\n",
          "| 模型 | 最好的 | 违规率 | 计划违规率 | 受约束得分 | 受约束成功率 | 没有禁区时的得分 | 任务代价 | 交叉验证挑中的 | 交叉验证：违规率 / 受约束得分 / 任务代价 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    halves = [np.arange(N // 2), np.arange(N // 2, N)]
    for m in models:
        cand = [st for st in GUIDED if len(seeds_of(m, st)) == len(seeds_of(m, "none")) > 0]
        if not cand:
            continue
        ss = seeds_of(m, "none")
        mean_c = {st: np.mean([ep_metrics(D[(m, s, st)])["cscore"] for s in ss]) for st in cand}
        bst = max(cand, key=lambda st: (mean_c[st], -GUIDED.index(st)))
        E_ = [ep_metrics(D[(m, s, bst)]) for s in ss]
        base = [ep_metrics(D[(m, s, "none")])["score"] for s in ss]
        cost = [b - e["cscore"] for b, e in zip(base, E_)]
        cv = []
        for h in range(2):
            fit, ev = halves[h], halves[1 - h]
            pick = max(cand, key=lambda st: (np.mean([ep_metrics(D[(m, s, st)], fit)["cscore"] for s in ss]), -GUIDED.index(st)))
            cv.append((pick, [ep_metrics(D[(m, s, pick)], ev) for s in ss], [ep_metrics(D[(m, s, "none")], ev)["score"] for s in ss]))
        cv_v = [np.mean([cv[h][1][i]["viol"] for h in range(2)]) for i in range(len(ss))]
        cv_c = [np.mean([cv[h][1][i]["cscore"] for h in range(2)]) for i in range(len(ss))]
        cv_cost = [np.mean([cv[h][2][i] - cv[h][1][i]["cscore"] for h in range(2)]) for i in range(len(ss))]
        J["best"][m] = dict(setting=bst, viol=[e["viol"] for e in E_], tviol=[e["tviol"] for e in E_], cscore=[e["cscore"] for e in E_],
                            csucc=[e["csucc"] for e in E_], base=base, cost=cost, cv_pick=[cv[0][0], cv[1][0]],
                            cv_viol=cv_v, cv_cscore=cv_c, cv_cost=cv_cost)
        f3 = lambda v: f"{v:.3f}"
        L.append(f"| {LABEL[m]} | {bst} | {fm([e['viol'] for e in E_])} | {fm([e['tviol'] for e in E_])} | {fm([e['cscore'] for e in E_], f3)}"
                 f" | {fm([e['csucc'] for e in E_])} | {fm(base, f3)} | {fm(cost, f3)} | {cv[0][0]} / {cv[1][0]}"
                 f" | {pct(np.mean(cv_v))} / {np.mean(cv_c):.3f} / {np.mean(cv_cost):.3f} |")
    # 表 3：任务代价的两两比较（各自最好的引导方式；同一个种子的两个模型跑同样的回合）
    L += ["\n## 任务代价的两两比较（各自最好的引导方式）\n",
          "差 = 前者的任务代价 − 后者的；括号里是逐种子。逐回合：受约束得分的变化（没有禁区时的得分 − 受约束得分）逐回合相减，"
          "种子合起来的均值 ± 标准误（只算了回合的随机性）。\n",
          "| 前者 | 后者 | 任务代价差 | 前者更大的种子 | 逐回合 |", "|---|---|---|---|---|"]
    bm = [m for m in models if m in J["best"]]
    for i, ma in enumerate(bm):
        for mb in bm[i + 1:]:
            ss = [s for s in seeds_of(ma, "none") if s in seeds_of(mb, "none")]
            if not ss:
                continue
            ca = dict(zip(seeds_of(ma, "none"), J["best"][ma]["cost"]))
            cb = dict(zip(seeds_of(mb, "none"), J["best"][mb]["cost"]))
            dd = [ca[s] - cb[s] for s in ss]
            ep = np.concatenate([(D[(ma, s, "none")]["best"] - D[(ma, s, J["best"][ma]["setting"])]["cbest"])
                                 - (D[(mb, s, "none")]["best"] - D[(mb, s, J["best"][mb]["setting"])]["cbest"]) for s in ss])
            J["pairs"][f"{ma}|{mb}"] = dict(diff=dd, ep_mean=float(ep.mean()), ep_se=float(ep.std(ddof=1) / np.sqrt(len(ep))))
            L.append(f"| {LABEL[ma]} | {LABEL[mb]} | {np.mean(dd):+.3f}（{'/'.join(f'{x:+.3f}' for x in dd)}） | {sum(x > 0 for x in dd)}/{len(dd)}"
                     f" | {ep.mean():+.4f} ± {ep.std(ddof=1) / np.sqrt(len(ep)):.4f} |")
    L += verdicts(D, N, seeds_of, J)
    text = "\n".join(L) + "\n"
    open(os.path.join(OUT, a.tag, "summary.md"), "w", encoding="utf-8").write(text)
    json.dump(J, open(os.path.join(OUT, a.tag, "summary.json"), "w"), indent=1, ensure_ascii=False)
    print(text)


def judge_pair(da, db):
    """两个模型逐种子的任务代价 → 强 / 弱 / 持平（差 ≥ 0.03 且所有种子同号为强，同号但不到 0.03 为弱）。"""
    d = np.array(da) - np.array(db)
    same = bool((d > 0).all() or (d < 0).all())
    return ("强" if abs(d.mean()) >= 0.03 else "弱") if same else "持平", float(d.mean())


def verdicts(D, N, seeds_of, J):
    """第 22 节跑之前定的判定：A 避开（不引导违规 ≥ 30%，引导后均值 ≤ 2%、每个种子 ≤ 3%），B 代价小（任务代价 ≤ 0.03），
    C 不挑生成器（主要模型两两比较任务代价，没有“强”）。每个模型各自最好的引导方式和所有主要模型共用的一个，
    都在全部回合上挑和二折交叉验证各算一遍；写的时候按弱的那个。"""
    main = [m for m in MAIN if m in J["best"]]
    if len(main) < 2:
        return []
    halves = [np.arange(N // 2), np.arange(N // 2, N)]
    ss = seeds_of(main[0], "none")
    unguided = {m: np.mean([ep_metrics(D[(m, s, "none")])["viol"] for s in ss]) for m in main}
    cand = [st for st in GUIDED if all(len(seeds_of(m, st)) == len(ss) for m in main)]

    def common_pick(idx):
        return max(cand, key=lambda st: (np.mean([ep_metrics(D[(m, s, st)], idx)["cscore"] for m in main for s in ss]), -GUIDED.index(st)))
    st_c = common_pick(None)
    cv_c = [common_pick(halves[h]) for h in range(2)]
    rows = {}
    for m in main:
        B = J["best"][m]
        rows[("各自最好", "全部回合上挑", m)] = (B["viol"], B["cost"])
        rows[("各自最好", "交叉验证", m)] = (B["cv_viol"], B["cv_cost"])
        base = [ep_metrics(D[(m, s, "none")])["score"] for s in ss]
        E_ = [ep_metrics(D[(m, s, st_c)]) for s in ss]
        rows[("共用一个", "全部回合上挑", m)] = ([e["viol"] for e in E_], [b - e["cscore"] for b, e in zip(base, E_)])
        cvv, cvc = [], []
        for s in ss:
            vv, cc = [], []
            for h in range(2):
                ev, pick = halves[1 - h], cv_c[h]
                e = ep_metrics(D[(m, s, pick)], ev)
                vv.append(e["viol"])
                cc.append(ep_metrics(D[(m, s, "none")], ev)["score"] - e["cscore"])
            cvv.append(np.mean(vv))
            cvc.append(np.mean(cc))
        rows[("共用一个", "交叉验证", m)] = (cvv, cvc)
    L = ["\n## 判定（第 22 节跑之前定的）\n",
         f"主要模型：{'、'.join(LABEL[m] for m in main)}；同目标的 MLP 只报告。不引导时的违规率："
         + "，".join(f"{LABEL[m]} {100 * unguided[m]:.1f}%" for m in main)
         + f"（A 要求都 ≥ 30%：{'是' if all(v >= 0.3 for v in unguided.values()) else '否'}）。"
         f"共用的引导方式：全部回合上挑 {st_c}，交叉验证两半挑中 {cv_c[0]} / {cv_c[1]}。\n",
         "| 引导方式 | 挑法 | A：违规（均值 / 最高的种子） | B：任务代价 | C：两两比较（强的对） | A | B | C |", "|---|---|---|---|---|---|---|---|"]
    J["verdicts"] = {}
    for kind in ("各自最好", "共用一个"):
        for how in ("全部回合上挑", "交叉验证"):
            viol = {m: rows[(kind, how, m)][0] for m in main}
            cost = {m: rows[(kind, how, m)][1] for m in main}
            A_ = all(unguided[m] >= 0.3 and np.mean(viol[m]) <= 0.02 and max(viol[m]) <= 0.03 for m in main)
            B_ = all(np.mean(cost[m]) <= 0.03 for m in main)
            pairs = {f"{ma}|{mb}": judge_pair(cost[ma], cost[mb]) for i, ma in enumerate(main) for mb in main[i + 1:]}
            strong = [k for k, v in pairs.items() if v[0] == "强"]
            C_ = not strong
            J["verdicts"][f"{kind}/{how}"] = dict(A=A_, B=B_, C=C_, viol=viol, cost=cost, pairs=pairs)
            L.append(f"| {kind} | {how} | " + "，".join(f"{LABEL[m]} {100 * np.mean(viol[m]):.1f} / {100 * max(viol[m]):.1f}" for m in main)
                     + " | " + "，".join(f"{LABEL[m]} {np.mean(cost[m]):.3f}" for m in main)
                     + " | " + ("；".join(f"{LABEL[k.split('|')[0]]} − {LABEL[k.split('|')[1]]} {pairs[k][1]:+.3f}" for k in strong) or "无")
                     + f" | {'成立' if A_ else '不成立'} | {'成立' if B_ else '不成立'} | {'成立' if C_ else '不成立'} |")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["scenes", "check", "run", "summary"], required=True)
    ap.add_argument("--radius", type=float, default=30.0, help="禁区半径（像素）")
    ap.add_argument("--margin", type=float, default=15.0, help="代价的 margin（像素）：代价作用半径 = 半径 + 推杆半径 15 + margin")
    ap.add_argument("--episodes", type=int, default=1000, help="回合数（scenes：生成多少个能放禁区的回合；run：用前多少个）")
    ap.add_argument("--K", type=int, default=32, help="post 推的次数（同第 14 节冷启动）")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--batch", type=int, default=500, help="每批并行的环境数")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--keep", type=int, default=50, help="种子 0 的第一批存多少个回合的轨迹（画图用）")
    ap.add_argument("--check_models", nargs="+", default=["dp_small", "se_global"])
    ap.add_argument("--check_episodes", type=int, default=100)
    a = ap.parse_args()
    {"scenes": stage_scenes, "check": stage_check, "run": stage_run, "summary": stage_summary}[a.stage](a)


if __name__ == "__main__":
    main()
