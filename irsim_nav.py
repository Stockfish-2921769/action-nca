#!/usr/bin/env python3
"""
IR-SIM 闭环实验（NOTES.md 第 21 节）：把新障碍实验（novel_obstacle.py）搬进 IR-SIM（2.12.1）。
机器人有速度和加速度上限，要靠跟踪控制器去追计划；避障代价可以改从 LiDAR 扫描估计；障碍也可以动。
策略和模型都不变（NCA：runs/precision/w1_seed<s>/，小 DP：runs/novel/dp_seed<s>/），只换执行和感知。

坐标：世界坐标（米）= 策略坐标 × 5 + 5。世界 10 m × 10 m，起点 (5, 0.75)，目标 (5, 9.25)，
  中央矩形 2.2 m × 1.5 m（已知地图，始终在代价里，同训练时）。
时间：每个航点 --wp_dt 秒（默认 0.4，常速约 0.6 m/s；0.2 是快档，约 1.2 m/s），IR-SIM 步长 0.1 秒。
  每次规划执行 4 个航点，最多 18 次规划（同 novel_obstacle.py 的 72 个航点）。离目标 0.3 m（策略坐标 0.06）以内算成功。
机器人：全向（omni），圆形，半径 --radius；每轴速度上限 --v_max，加速度上限 --a_max（IR-SIM 按轴裁剪）。
  朝向固定为 +y，所以 LiDAR 扫描的接缝在正后方。
跟踪控制：参考轨迹 = 规划时的位置 → 各航点，每段 --wp_dt 秒线性插值；
  指令速度 = 前馈（这一段的航点差 / --wp_dt）+ K_p ×（参考位置 − 实际位置），K_p = 4 /s。
  加速度不限时，机器人恰好在每个航点时刻到达航点，和 novel_obstacle.py 的瞬移执行一致（--tag sanity 用来核对）。

避障代价的来源（--costs）：
  analytic：真实的圆（动的障碍取规划时刻的位置），同 novel_obstacle.py；
  lidar<厘米>：360° 2D LiDAR（1° 分辨率，量程 6 m），命中的距离加 N(0, σ²)（σ = 厘米数），
    扔掉中央矩形 0.15 m 以内的点，按相邻光束的距离跳变（> 0.5 m）分段，每段（≥ 4 个点）拟合一个圆
    （Kasa 代数拟合给初值，再做 Gauss-Newton 几何拟合），不做跟踪和时间滤波，每次规划都重新估计；
    拟合不合理时（半径不在 0.1–1.5 m，或圆心比点还近）退回成“弦长一半为半径、圆心在点后面”的圆。
场景（--scenes）：left、random2、big、random4（同 novel_obstacle.py，障碍位置种子 = 种子 + 100；
  random4 是第 21.8 节加的多圆场景，两条路线上各一前一后两个圆）；
  moving：每个回合 2–4 个半径 0.35 m 的圆，在左右两条绕行通道上横穿（y 取 2.5–7.5 m，x 在离中央矩形 0.35 m 到
  离世界边界 0.25 m 之间来回走，速度 0.3–0.6 m/s；IR-SIM 的 dash + loop），运动参数种子 = 种子 + 200。
方法（--methods）：nca_warm（NCA 再生）、dp_warm（DP 热启动，t = 50、3 步，推动分成 [3, 4, 3]）、
  dp_warm10（DP 热启动 10 步，每步推一次，和 NCA 再生每长一步推一次对齐：排除“推动放在哪几步”这个混杂因素）；
  dp_warm_keep、dp_warm10_keep（第 21.9 节的对照：interleave 推完 x0 预测以后不重算 ε，推动全部带进下一步；
  post 和不引导时同 dp_warm、dp_warm10）；另有冷启动的 nca_fixed、nca_fresh、dp_fixed、dp_fresh；
  nca_warm_h0（第 23 节：再生前把隐藏通道清零，只带动作通道）；nca_warm_swap_same、nca_warm_swap_opp
  （第 26 节：换入同侧 / 反侧回合的隐藏通道），以及只多记录的 nca_warm_log、nca_warm_h0_log。
引导（--guides）：none、interleave:<η>、post:<η>；梯度步数同 novel_obstacle.py（冷启动 32 次，再生 / 热启动 10 次）。

指标（每个回合算，再对回合平均；平滑度、跟踪和间隙只在成功回合上算，同 novel_obstacle.py）：
  航点拐折：发出的航点序列（含起点）二阶差分的最大值 × 100（策略坐标），对应 novel_obstacle.py 的最大拐折；
  执行拐折：机器人在各航点时刻的实际位置，同样算；
  RMS 加加速度（m/s³）、加速度饱和（某一轴的加速度到了上限的步数比例）；
  跟踪误差：实际位置离参考位置的距离（平均、最大）；最小间隙：机器人边缘离最近障碍表面（真实几何）的最小距离；
  绕行侧翻转（旧定义）：离障碍 2.5 m 以内、障碍还在前面时，计划里离圆心最近的航点在“机器人 → 圆心”方向的哪一侧，
    相邻两次计划变了就记一次；机器人走到圆旁边时这个方向转成竖直，会把“航点在圆心前后”也算成翻转；
  绕行侧改变（s1_lidar 起才有）：圆心还在机器人前面、距离 2.5 m + 半径以内时，计划（从当前位置连起）穿过
    “y = 圆心 y”的那一点在圆心左边还是右边，相邻两次计划变了就记一次（离圆心不到 0.05 m 不算）；到达时间。

--sim teleport：不用 IR-SIM，按 novel_obstacle.py 的瞬移执行评估同样的配置（对照，并补上 dp_warm10）。

用法（在服务器上跑）
  python irsim_nav.py --stage check
  python irsim_nav.py --tag sanity --wp_dt 0.2 --a_max inf --v_max 100 --radius 0.01 --batch 500 --scenes random2 \\
      --methods nca_warm dp_warm --guides none interleave:0.3
  python irsim_nav.py --tag s1_teleport --sim teleport --scenes left random2 big
  python irsim_nav.py --tag s1_main --scenes left random2 big                           # 常速（0.4 秒）、解析代价
  python irsim_nav.py --tag s1_fast --wp_dt 0.2 --scenes left random2 big               # 快档
  python irsim_nav.py --tag s1_lidar --costs lidar0 lidar5 lidar10 --guides interleave:0.3 post:0.1
  python irsim_nav.py --tag s2_main --scenes moving --costs analytic lidar5
  python irsim_nav.py --tag s1_main_m05 --margin 0.05 --scenes left random2 big --guides interleave:0.3 post:0.1
      # 探索：代价要求的间隙从 0.15 m 加到 0.25 m（加上机器人半径），模型不变
  python irsim_nav.py --stage paths --tag s1_main --scenes random2 --seeds 0 --guides interleave:0.3   # 画图用的轨迹
  第 21.8 节的多圆场景：上面各组换成 --scenes random4（其余参数不变，结果并进同一个 tag），例如
  python irsim_nav.py --stage check --check_scene random4
  python irsim_nav.py --tag s1_main_m05 --margin 0.05 --scenes random4 --guides interleave:0.3 post:0.1
  python irsim_nav.py --stage scenes --scenes random4      # 存各个种子的圆，viz_irsim.py 按圆和矩形之间的缝宽分组
  第 21.9 节的对照（DP 的 interleave 不重算 ε）：
  python irsim_nav.py --tag s3_keep_teleport --sim teleport --scenes left big random2 random4       --methods dp_warm_keep dp_warm10_keep --guides interleave:0.1 interleave:0.3
  python irsim_nav.py --tag s3_keep_m05 --margin 0.05 --scenes left big random2 random4       --methods dp_warm_keep dp_warm10_keep --guides interleave:0.1 interleave:0.3 --save_episodes
第 21.12 节（再生为什么更能接住修正）：
  --warm_t：DP 热启动把上一段计划加噪到第几步（默认 50，同第 9 节；越小留下的上一段计划越多）。
  --stage probe：同 --stage run，另外量修正能留多久（RetainProbe）：每次规划时从同一个状态、用同样的随机数多算一支
    不引导的计划，下一次规划时两支都不引导、用同一个观测接着生成，看引导加上的修正还剩多少。真实执行的那一支
    和 --stage run 逐回合相同。逐对的结果写 runs/irsim/<tag>/probe/，results.json 里另有汇总（probe_*）。
  python irsim_nav.py --stage probe --tag s6_probe_m05 --margin 0.05 --scenes random4 left \\
      --methods nca_warm dp_warm_keep dp_warm10_keep --guides interleave:0.15 --save_episodes
  python irsim_nav.py --tag s6_wt20_teleport --sim teleport --warm_t 20 --scenes left random2 big random4 \\
      --methods dp_warm dp_warm10
  python irsim_nav.py --stage probe --tag s6_wt20_m05 --warm_t 20 --margin 0.05 --scenes random4 \\
      --methods dp_warm_keep dp_warm10_keep --guides interleave:0.05 interleave:0.1 interleave:0.15 --save_episodes
  （完整的一组命令见 runs/irsim/run_s6.sh）
第 21.16 节（去掉修正的因果检验）：
  --carry plain（只用于 --stage probe）：执行的仍是引导过的那一支，但下一次规划从不引导的那一支接着生成，这一次引导
    加上的修正不带进下一次规划；上一段计划本身（和它选的绕行侧）照样接着用。默认 real = 不加探针时的做法。
  python irsim_nav.py --stage probe --carry plain --tag s8_drop_m05 --margin 0.05 --scenes random4 left --methods nca_warm --guides interleave:0.15 post:0.05 --save_episodes
  （完整的一组命令见 runs/irsim/run_s8.sh）
第 23 节（再生时隐藏通道承不承重）：
  方法 nca_warm_h0：同 nca_warm，但再生前把上一段状态的隐藏通道清零，只带动作通道（z 仍在种子细胞里）。
  python irsim_nav.py --stage probe --tag s9_h0_m05 --margin 0.05 --scenes random4 --methods nca_warm_h0 \\
      --guides interleave:0.15 post:0.05 --save_episodes
  python irsim_nav.py --tag s9_h0_teleport --sim teleport --scenes left random2 big random4 --methods nca_warm_h0
  （完整的一组命令见 runs/irsim/run_s9.sh）
第 24 节（补三种生成器，模型用 gen_baselines.py 训练，放在 --gen_models）：
  方法 fm_warm10_keep（流匹配，热启动加噪到 --warm_t、去噪 10 步；interleave 推完一步预测的终点后推动全部带进下一步）、
  cvae、act（z 每个回合抽一次，带进每次规划）。CVAE、ACT 一次解码出整段，没有 interleave，另有引导 latent:<η>
  （在 z 上推，推过的 z 带进下一次规划）；不合适的组合（CVAE、ACT 的 interleave，其余方法的 latent）自动跳过。
  python irsim_nav.py --tag s10_gen_m05_random4 --margin 0.05 --scenes random4 --methods fm_warm10_keep cvae act \\
      --guides none interleave:0.15 post:0.05 latent:1 --save_episodes
  （完整的一组命令见 runs/irsim/run_s10.sh）
第 26 节（换入隐藏通道：分开“隐藏通道里的信息”和“状态陌生”）：
  方法 nca_warm_swap_same / nca_warm_swap_opp：再生前把隐藏通道换成同一批里另一个回合、同一次规划时的隐藏通道，
  供体还在跑、进度相近（|Δy| < 0.1）、上一段计划的绕行侧和自己相同 / 相反；nca_warm_log、nca_warm_h0_log 同
  nca_warm、nca_warm_h0，只多记录。四种都在 results.json 里另记 hs_* 的比例（再生后换到另一侧、跟着供体的侧）。
  python irsim_nav.py --tag s12_swap_teleport --sim teleport --scenes left random2 big random4 \\
      --methods nca_warm_log nca_warm_h0_log nca_warm_swap_same nca_warm_swap_opp
  python irsim_nav.py --tag s12_swap_m05 --margin 0.05 --scenes random4 --methods nca_warm_swap_same nca_warm_swap_opp \\
      --guides interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3 post:0.03 post:0.05 post:0.1 \\
      --save_episodes
  不能开探针（--stage probe）：换入按自己规划的次数判断回合动过没有。
  （完整的一组命令见 runs/irsim/run_s12.sh）
第 27 节（种子细胞里的 z，类 NCAPlannerZ）：
  方法 nca_warm_zfresh（每次再生换一个新 z）、nca_warm_zsame / nca_warm_zopp（每次再生把 z 换成“在起点冷启动时选的
  绕行侧”和自己上一段计划相同 / 相反的 z），nca_warm_zlog（同 nca_warm，只多记录）；隐藏通道都不动。
  结果里另记 zs_* 的比例（含义同第 26 节的 hs_*，“供体的侧”换成换入的 z 在起点选的侧）。
  引导 latent:<η> 也给 nca_warm（再生）和 nca_fixed（每次冷启动、z 带进下一次）：在 z 上推，推过的 z 带进下一次规划，
  同 CVAE、ACT；结果里另记 zl_* （推动有没有让计划换侧、z 的模长）。
  python irsim_nav.py --tag s13_z_teleport --sim teleport --scenes left random2 big random4 \\
      --methods nca_warm_zlog nca_warm_zfresh nca_warm_zsame nca_warm_zopp --margin 0.03
  python irsim_nav.py --tag s13_lat_m05_random4 --margin 0.05 --scenes random4 --methods nca_warm nca_fixed \\
      --guides latent:1 latent:3 --save_episodes
  不能开探针（--stage probe）。（完整的一组命令见 runs/irsim/run_s13.sh）
输出：runs/irsim/<tag>/results.json（每跑完一次评估就写一次）、summary.md；--stage paths 写 runs/irsim/<tag>/paths/；
  --stage scenes 写 runs/irsim/<场景>_circles.npz。
同一个 tag 重跑会跳过 results.json 里已有的评估（设置不同时报错）；--fresh 从头跑。
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

import action_nca as A
import diffusion_baseline as DB
import gen_baselines as GB
import novel_obstacle as NO

HERE = os.path.dirname(os.path.abspath(__file__))
SCALE, OFFSET = 5.0, np.array([5.0, 5.0])
SIM_DT = 0.1                                # IR-SIM 步长；每个航点的时长是 --wp_dt
N_PLAN = 18                                 # 每回合最多规划次数
THETA = math.pi / 2                         # 机器人朝向（固定）
KP = 4.0
GOAL_TOL = 0.06
BOX_HW, BOX_HH = A.BOX_HW * SCALE, A.BOX_HH * SCALE
BOX_PAD, JUMP, MIN_PTS = 0.15, 0.5, 4
LIDAR_RANGE, LIDAR_N = 6.0, 361
KMAX = 6                                    # 代价里最多几个圆（不够的用远处、半径 0 的圆补）
FAR = np.array([10.0, 10.0, 0.0], np.float32)
MOV_K, MOV_R = 4, 0.35
PARK = (-20.0, -20.0)

METHODS = {   # 名字 → (显示名, 类型, 执行方式, DP 热启动的去噪步数)
    "nca_warm": ("NCA，再生", "nca", "warm", None),
    "nca_warm_h0": ("NCA，再生，隐藏通道清零", "nca", "warm", None),   # 第 23 节：再生前清零隐藏通道，只带动作通道
    "nca_warm_log": ("NCA，再生，记绕行侧", "nca", "warm", None),        # 第 26 节：同 nca_warm，只多记录
    "nca_warm_h0_log": ("NCA，再生，隐藏通道清零，记绕行侧", "nca", "warm", None),   # 同 nca_warm_h0，只多记录
    "nca_warm_swap_same": ("NCA，再生，换入同侧回合的隐藏通道", "nca", "warm", None),
    "nca_warm_swap_opp": ("NCA，再生，换入反侧回合的隐藏通道", "nca", "warm", None),
    "dp_warm": ("DP，热启动 3 步", "dp", "warm", 3),
    "dp_warm10": ("DP，热启动 10 步", "dp", "warm", 10),
    "dp_warm_keep": ("DP，热启动 3 步，不重算 ε", "dp", "warm", 3),      # 第 21.9 节：interleave 推完 x0 后不重算 ε
    "dp_warm10_keep": ("DP，热启动 10 步，不重算 ε", "dp", "warm", 10),
    "nca_fixed": ("NCA，z 固定", "nca", "cold_fixed", None),
    "nca_fresh": ("NCA，每次新 z", "nca", "cold_fresh", None),
    "dp_fixed": ("DP，固定噪声", "dp", "fixed", None),
    "dp_fresh": ("DP，每次新噪声", "dp", "fresh", None),
    # 第 24 节（gen_baselines.py）：流匹配（interleave 推完 x̂1 后推动全部带进下一步，同 _keep），CVAE、ACT（z 带进下一次）
    "fm_warm10_keep": ("流匹配，热启动 10 步", "fm", "warm", 10),
    "cvae": ("CVAE，z 带进下一次", "cvae", "warm", None),
    "act": ("ACT，z 带进下一次", "act", "warm", None),
    # 第 27 节：种子细胞里的 z（NCAPlannerZ），隐藏通道都不动
    "nca_warm_zlog": ("NCA，再生，记 z", "nca", "warm", None),                         # 同 nca_warm，只多记录
    "nca_warm_zfresh": ("NCA，再生，每次换新 z", "nca", "warm", None),
    "nca_warm_zsame": ("NCA，再生，换入同侧的 z", "nca", "warm", None),
    "nca_warm_zopp": ("NCA，再生，换入反侧的 z", "nca", "warm", None),
}
LATENT_KINDS = ("cvae", "act")              # 一次解码出整段，没有 interleave；另有 latent（在 z 上推）
NCA_LATENT = ("nca_warm", "nca_fixed")      # 第 27 节：这两种 NCA 也可以在 z 上推（latent）


def valid_job(method, guide):
    """latent 给 CVAE、ACT 和 NCA_LATENT（第 27 节）；interleave 只给有生成过程的（NCA、DP、流匹配）。"""
    kind = METHODS[method][1]
    if guide == "latent":
        return kind in LATENT_KINDS or method in NCA_LATENT
    return not (guide == "interleave" and kind in LATENT_KINDS)


def to_world(p):
    return np.asarray(p, np.float64) * SCALE + OFFSET


def to_policy(m):
    return ((np.asarray(m, np.float64) - OFFSET) / SCALE).astype(np.float32)


def circles_to_policy(c):
    """世界坐标的圆 (k, 3) → 策略坐标，补到 KMAX 个。"""
    out = np.tile(FAR, (KMAX, 1))
    c = np.asarray(c, np.float64).reshape(-1, 3)[:KMAX]
    if len(c):
        out[:len(c), :2] = to_policy(c[:, :2])
        out[:len(c), 2] = c[:, 2] / SCALE
    return out


# ----------------------------------------------------------------------------- 场景

def moving_specs(E, seed):
    """moving 场景每个回合的障碍：(E, MOV_K, 6) = 起点 x、通道 y、先去的端点 x、再去的端点 x、速度、是否启用。
    相邻的障碍在左右通道交替，所以选哪边绕都会遇到横穿的障碍。"""
    rng = np.random.default_rng(seed + 200)
    n = rng.integers(2, MOV_K + 1, E)
    s0 = np.where(rng.random(E) < 0.5, -1.0, 1.0)
    out = np.zeros((E, MOV_K, 6))
    for k in range(MOV_K):
        side = s0 * (1.0 if k % 2 == 0 else -1.0)
        near, far = 5.0 + side * (BOX_HW + MOV_R + 0.35), 5.0 + side * (5.0 - MOV_R - 0.25)
        y = rng.uniform(2.5, 7.5, E)
        x0 = near + rng.random(E) * (far - near)
        first_near = rng.random(E) < 0.5
        v = rng.uniform(0.3, 0.6, E)
        out[:, k] = np.stack([x0, y, np.where(first_near, near, far), np.where(first_near, far, near), v,
                              (k < n).astype(float)], 1)
    return out


def write_yaml(path, n_circles, r_circle, moving, a):
    L = ["world:", "  height: 10", "  width: 10", f"  step_time: {SIM_DT}", "  offset: [0, 0]",
         "  collision_mode: 'unobstructed_obstacles'", "  control_mode: 'auto'", "",
         "robot:", "  - kinematics: {name: 'omni'}", f"    shape: {{name: 'circle', radius: {a['radius']}}}",
         f"    state: [5, 0.75, {THETA}]", f"    goal: [5, 9.25, {THETA}]",
         f"    vel_min: [{-a['v_max']}, {-a['v_max']}]", f"    vel_max: [{a['v_max']}, {a['v_max']}]"]
    if math.isfinite(a["a_max"]):
        L.append(f"    acce: [{a['a_max']}, {a['a_max']}]")
    L += ["    sensors:", "      - name: 'lidar2d'", "        range_min: 0", f"        range_max: {LIDAR_RANGE}",
          f"        angle_range: {2 * math.pi}", f"        number: {LIDAR_N}", "        noise: False", "",
          "obstacle:", f"  - shape: {{name: 'rectangle', length: {2 * BOX_HW}, width: {2 * BOX_HH}}}",
          "    state: [5, 5, 0]"]
    for k in range(n_circles):
        x, y = PARK[0] - 3 * k, PARK[1]
        L += [f"  - shape: {{name: 'circle', radius: {r_circle}}}", f"    state: [{x}, {y}, 0]"]
        if moving:
            L += ["    kinematics: {name: 'omni'}", "    behavior: {name: 'dash', loop: True}",
                  "    vel_min: [-1, -1]", "    vel_max: [1, 1]", f"    goal: [[{x}, {y}, 0]]"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def make_envs(n, yaml_path):
    import irsim
    envs = []
    for _ in range(n):
        env = irsim.make(yaml_path, display=False, headless=True, log_level="ERROR")
        env._circ = [o for o in env.obstacle_list if o.shape == "circle"]
        envs.append(env)
    return envs


def reset_env(env, start_m, circ_m=None, mov=None):
    """把一个现成的环境摆成某个回合的初始状态（不重建环境）。circ_m：(K, 3) 世界坐标的静止圆；mov：(MOV_K, 6)。"""
    rob = env.robot
    rob.set_state([float(start_m[0]), float(start_m[1]), THETA], init=True)
    rob.set_velocity([0.0, 0.0], init=True)
    for k, o in enumerate(env._circ):
        park = [PARK[0] - 3 * k, PARK[1], 0.0]
        if mov is None:
            st = [float(circ_m[k, 0]), float(circ_m[k, 1]), 0.0] if k < len(circ_m) else park
            o.set_state(st, init=True)
        else:
            x0, y, g1, g2, v, on = mov[k]
            if on:
                o.set_state([x0, y, 0.0], init=True)
                o.set_goal([[g1, y, 0.0], [g2, y, 0.0]], init=True)
                o.vel_max, o.vel_min = np.c_[[v, v]], -np.c_[[v, v]]
            else:
                o.set_state(park, init=True)
                o.set_goal([park], init=True)
            o.set_velocity([0.0, 0.0], init=True)
    env.reset()


def step_env(env, v_world):
    """发世界坐标的速度指令（机体坐标 = [前进, 横向]），返回 (新位置, 是否碰撞)。"""
    c, s = math.cos(THETA), math.sin(THETA)
    env.step([v_world[0] * c + v_world[1] * s, -v_world[0] * s + v_world[1] * c])
    rob = env.robot
    return np.array([rob.state[0, 0], rob.state[1, 0]]), bool(rob.collision_flag)


def true_circles(env, scene, circ_m, mov):
    """此刻真实的圆（世界坐标，(k, 3)）。"""
    if scene != "moving":
        return circ_m
    return np.array([[o.state[0, 0], o.state[1, 0], MOV_R] for k, o in enumerate(env._circ) if mov[k, 5]])


# ----------------------------------------------------------------------------- 感知：LiDAR → 圆

def scan_points(env, sigma, rng):
    lid = env.robot.sensors[0]
    sc = lid.get_scan()
    r = np.array(sc["ranges"], np.float64)
    ok = np.array(sc["valid"], bool)
    if sigma > 0:
        r = np.where(ok, r + rng.normal(0.0, sigma, r.shape), r)
    ang = THETA + np.asarray(lid.angle_list, np.float64)
    st = np.array([env.robot.state[0, 0], env.robot.state[1, 0]])
    return st + r[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1), ok, st


def kasa(q):
    """代数圆拟合：最小化 Σ(x² + y² + Dx + Ey + F)²。返回圆心和半径（不合理时半径为 nan）。"""
    m = q.mean(0)
    x, y = (q - m).T
    M = np.stack([x, y, np.ones_like(x)], 1)
    sol = np.linalg.lstsq(M, -(x * x + y * y), rcond=None)[0]
    c = -0.5 * sol[:2]
    r2 = c @ c - sol[2]
    return c + m, (math.sqrt(r2) if r2 > 0 else float("nan"))


def fit_circle(q, iters=15):
    """Kasa 给初值，再用 Gauss-Newton 最小化几何距离 Σ(|p − c| − r)²。
    只看到一段弧又有噪声时，Kasa 会把半径压小（σ = 5 cm、0.4 m 的圆拟合成约 0.29 m），几何拟合基本没有这个偏差。"""
    c, r = kasa(q)
    for _ in range(iters):
        if not (np.isfinite(r) and 0.0 < r < 5.0):
            return c, float("nan")
        d = q - c
        rho = np.linalg.norm(d, axis=1)
        J = np.concatenate([-d / np.maximum(rho, 1e-9)[:, None], -np.ones((len(q), 1))], 1)
        step = np.linalg.lstsq(J, r - rho, rcond=None)[0]
        c, r = c + step[:2], r + step[2]
        if np.abs(step).max() < 1e-5:
            break
    return c, r


def fit_circles(pts, ok, robot):
    """LiDAR 点 → 圆（世界坐标，(k, 3)，近的在前）。"""
    box = (np.abs(pts[:, 0] - 5.0) < BOX_HW + BOX_PAD) & (np.abs(pts[:, 1] - 5.0) < BOX_HH + BOX_PAD)
    idx = np.flatnonzero(ok & ~box)
    if len(idx) == 0:
        return np.zeros((0, 3))
    segs, cur = [], [idx[0]]
    for i in idx[1:]:
        if i == cur[-1] + 1 and np.linalg.norm(pts[i] - pts[cur[-1]]) < JUMP:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)
    # 第一束（−180°）和最后一束（180°）是同一个方向：首尾两段可能是同一个物体
    if len(segs) > 1 and segs[0][0] == 0 and segs[-1][-1] == len(pts) - 1 and np.linalg.norm(pts[0] - pts[-1]) < JUMP:
        segs[0] = segs.pop() + segs[0]
    out = []
    for s in segs:
        if len(s) < MIN_PTS:
            continue
        q = pts[s]
        c, r = fit_circle(q)
        mid = q.mean(0)
        if not (np.isfinite(r) and 0.1 <= r <= 1.5 and np.linalg.norm(c - robot) > np.linalg.norm(mid - robot)):
            h = min(1.0, max(0.1, 0.5 * np.linalg.norm(q[-1] - q[0])))
            u = (mid - robot) / max(np.linalg.norm(mid - robot), 1e-6)
            c, r = mid + h * u, h
        out.append([c[0], c[1], r])
    out.sort(key=lambda z: math.hypot(z[0] - robot[0], z[1] - robot[1]))
    return np.array(out, np.float64).reshape(-1, 3)


def clearance(p, circles, radius):
    """机器人边缘离最近障碍表面（中央矩形 + 圆，真实几何）的距离。p: (2,) 世界坐标。"""
    q = np.abs(p - 5.0) - np.array([BOX_HW, BOX_HH])
    d = math.hypot(max(q[0], 0.0), max(q[1], 0.0)) + min(max(q[0], q[1]), 0.0)
    if len(circles):
        d = min(d, float((np.linalg.norm(circles[:, :2] - p, axis=1) - circles[:, 2]).min()))
    return d - radius


# ----------------------------------------------------------------------------- 规划器

class NCAPlannerH0(DB.NCAPlanner):
    """第 23 节：再生前把上一段状态的隐藏通道清零，只带动作通道（上一段计划的航点）。z 和标记位在种子细胞里，
    每一步按观测和 z 重新写，不受影响；冷启动和随机数的消耗顺序都和 NCAPlanner 相同。"""

    def plan(self, obs):
        if self.setting == "warm" and self.s is not None:
            s = A.shift(self.s)
            s = torch.cat([s[:, :2], torch.zeros_like(s[:, 2:])], 1)
            self.s = self.m.grow(s, obs, self.z, self.warm_steps)
            self.calls += self.warm_steps
            return A.plan_of(self.s)
        return super().plan(obs)


# 第 26 节：换入隐藏通道。方法名 → 再生前怎么处理上一段状态的隐藏通道
SWAP_MODES = {"nca_warm_log": "keep", "nca_warm_h0_log": "zero", "nca_warm_swap_same": "same",
              "nca_warm_swap_opp": "opp"}
SIDE_TOL = 0.03      # 计划最后一个航点离矩形中线（x = 0）不到这么多，算没定侧（同计划翻转的阈值）
SWAP_DY = 0.1        # 供体和自己的进度（y）最多差这么多（策略坐标，0.5 m）
SIDE_WIN_Y = -0.4    # 汇总的“窗口”：机器人还在 y < −0.4 时的再生，同计划翻转的统计段


def plan_side(s):
    """计划从中央矩形哪一侧过：最后一个航点在矩形中线（x = 0）左边 −1、右边 +1，|x| ≤ SIDE_TOL 时 0（没定）。
    s：NCA 状态 (E, C, T_P)，第 0 个通道是航点的 x。"""
    x = s[:, 0, -1].detach().cpu().numpy()
    return np.where(np.abs(x) > SIDE_TOL, np.sign(x), 0.0)


class NCAPlannerSwap(DB.NCAPlanner):
    """第 26 节：再生前按 swap_mode 处理上一段状态（前移之后）的隐藏通道，并记下每次再生前后计划的绕行侧。
      keep：不动（= nca_warm，只多记录）；zero：清零（= nca_warm_h0，只多记录）；
      same / opp：换成同一批里另一个回合、同一次规划时前移之后的隐藏通道。供体要在上一次规划后动过（还在跑）、
        进度相近（|Δy| < SWAP_DY）、上一段计划的绕行侧和自己相同（same）或相反（opp），在符合的回合里随机挑一个；
        自己没定侧、自己没动过（已经结束）或找不到供体时不换。
    两组换进来的都是 NCA 自己长出来的状态，只差绕行侧，用来分开“隐藏通道里的信息”和“状态陌生”（清零的混杂）。
    z 和标记位在种子细胞里，不受影响；生长、推动和 torch 随机数的消耗都和 nca_warm 相同，供体用单独的 numpy 随机数挑。
    另记换入的幅度：rel = ‖供体的隐藏通道 − 自己的‖ / ‖自己的‖（清零相当于 1），dx = 两者上一段计划最后一个航点的横向距离。"""

    def __init__(self, *args, swap_mode="keep", seed=0, **kw):
        super().__init__(*args, **kw)
        self.swap_mode, self.seed, self.log, self.n_reset = swap_mode, seed, [], 0
        self.stat_prefix, self.stat_mode = "hs", swap_mode     # swap_stats 的键前缀（第 27 节的 NCAPlannerZ 用 zs）

    def reset(self, E, dev):
        super().reset(E, dev)
        self.prev_pos = None
        self.rng = np.random.default_rng([2600, self.seed, self.n_reset])    # 每批回合（IR-SIM 每 100 个）重新播种，可复现
        self.n_reset += 1

    def plan(self, obs):
        pos = obs[:, :2].detach().cpu().numpy().astype(np.float64)
        if not (self.setting == "warm" and self.s is not None):
            self.prev_pos = pos.copy()
            return super().plan(obs)
        moved = np.linalg.norm(pos - self.prev_pos, axis=1) > 1e-6
        self.prev_pos = pos.copy()
        side0 = plan_side(self.s)
        x_end = self.s[:, 0, -1].detach().cpu().numpy().astype(np.float64)
        s = A.shift(self.s)
        donor = np.full(len(pos), -1, np.int64)
        rel, dx = np.full(len(pos), np.nan), np.full(len(pos), np.nan)
        if self.swap_mode == "zero":
            s = torch.cat([s[:, :2], torch.zeros_like(s[:, 2:])], 1)
        elif self.swap_mode in ("same", "opp"):
            want = side0 if self.swap_mode == "same" else -side0
            for i in np.flatnonzero(moved & (side0 != 0)):
                c = np.flatnonzero(moved & (side0 == want[i]) & (np.abs(pos[:, 1] - pos[i, 1]) < SWAP_DY))
                c = c[c != i]
                if len(c):
                    donor[i] = c[self.rng.integers(len(c))]
            sw = np.flatnonzero(donor >= 0)
            if len(sw):
                hid = s[:, 2:].clone()                              # 先拷一份：供体用的是换之前的隐藏通道
                own, new = hid[torch.from_numpy(sw)], hid[torch.from_numpy(donor[sw])]
                rel[sw] = ((new - own).flatten(1).norm(dim=1) / own.flatten(1).norm(dim=1).clamp_min(1e-9)).numpy()
                dx[sw] = np.abs(x_end[sw] - x_end[donor[sw]])
                s[torch.from_numpy(sw), 2:] = new
        self.s = self.m.grow(s, obs, self.z, self.warm_steps)
        self.calls += self.warm_steps
        self.log.append(dict(y=pos[:, 1].copy(), moved=moved, side0=side0, side1=plan_side(self.s),
                             dside=np.where(donor >= 0, side0[np.maximum(donor, 0)], 0.0), swap=donor >= 0,
                             rel=rel, dx=dx))
        return A.plan_of(self.s)

    def swap_stats(self):
        """汇总每次再生前后的绕行侧（只算动过、上一段已定侧的再生）。w = 窗口（y < −0.4，同计划翻转），a = 全程。
        change：新计划换到了另一侧的比例；swap：找到供体的比例；follow：换了的里面，新计划的侧和供体的侧相同的比例；
        undec：新计划没定侧的比例；rel、dx：换了的里面换入幅度的中位数（见类的说明）。"""
        if not self.log:
            return {}
        L = {k: np.concatenate([d[k] for d in self.log]) for k in self.log[0]}
        dec = L["moved"] & (L["side0"] != 0)
        ch = L["side1"] == -L["side0"]
        p = self.stat_prefix
        out = {f"{p}_mode": self.stat_mode}
        for name, m in (("w", dec & (L["y"] < SIDE_WIN_Y)), ("a", dec)):
            sw, ns = m & L["swap"], m & ~L["swap"]

            def frac(x, sel):
                return float(x[sel].mean()) if sel.any() else float("nan")
            out.update({f"{p}_{name}_n": int(m.sum()), f"{p}_{name}_swap": frac(L["swap"], m),
                        f"{p}_{name}_change": frac(ch, m), f"{p}_{name}_change_sw": frac(ch, sw),
                        f"{p}_{name}_change_nosw": frac(ch, ns),
                        f"{p}_{name}_follow": frac(L["side1"] == L["dside"], sw),
                        f"{p}_{name}_undec": frac(L["side1"] == 0, m),
                        f"{p}_{name}_rel": float(np.median(L["rel"][sw])) if sw.any() else float("nan"),
                        f"{p}_{name}_dx": float(np.median(L["dx"][sw])) if sw.any() else float("nan")})
        return out


# 第 27 节：种子细胞里的 z。方法名 → 再生前怎么处理 z（隐藏通道都不动）
Z_MODES = {"nca_warm_zlog": "keep", "nca_warm_zfresh": "fresh", "nca_warm_zsame": "same", "nca_warm_zopp": "opp"}
Z_POOL = 1024        # 候选 z 的个数（N(0, I) 的独立样本，每个规划器抽一次）


class NCAPlannerZ(NCAPlannerSwap):
    """第 27 节：种子细胞里的 z。两件事，可以单独用（不同时用）：
      z_mode（再生前怎么处理 z；隐藏通道和动作通道都不动，只换种子细胞里的 z）：
        keep：不动（= nca_warm，只多记录）；
        fresh：每次再生换一个新 z（从候选池里随机挑；候选池是 N(0, I) 的独立样本，所以等于重新抽）；
        same / opp：换成候选池里“在起点冷启动时选的绕行侧”和自己上一段计划的绕行侧相同 / 相反的 z。
        候选池：Z_POOL 个 z，用单独的随机数生成器抽，在起点（无噪声）冷启动 32 步（掩码也来自这个生成器），
        按第一段计划的绕行侧标记（同 plan_side）；没定侧的不参与 same / opp。
        换的条件同第 26 节：上一次规划后动过（还在跑），same / opp 另要求自己上一段计划已定侧。
        torch 的随机数消耗和 nca_warm 相同（候选池用单独的生成器，挑哪个用单独的 numpy 随机数），
        所以 keep 和 nca_warm 逐位相同；换了 z 的回合从换的那一刻起才不同。
        记录同第 26 节（swap_stats，键前缀 zs）：“供体的侧”是换入的 z 在起点选的侧，rel = ‖z_新 − z‖ / ‖z‖。
      latent_eta > 0（引导 latent:<η>，在 z 上推，对应 CVAE、ACT 的 latent，gen_baselines.LatentPlanner）：
        每次规划先在 z 上推 total 次（这个回合的第一次规划 32 次，之后 10 次，同 CVAE、ACT），每次 = 从这次规划的
        起始状态（冷启动：原地不动的计划；再生：前移后的上一段状态）按当前 z 长出计划，对代价求 z 的梯度（穿过全部
        生长步）、z ← z − η∇z C；最后按推过的 z 再长一次，作为执行的计划；推过的 z 带进下一次规划。
        同一次规划里所有前向用同一组随机更新掩码（这次规划开头抽一次），推动优化的就是最后执行的那一个。
        setting 可以是 warm（再生，= nca_warm + latent）或 cold_fixed（每次冷启动、z 带进下一次，= nca_fixed + latent）。
        另记（键前缀 zl）：推动让计划换了侧的比例（第一次规划、之后窗口里和全程；推之前已定侧的才算）、
        第一次规划推之前没定侧的比例、z 的模长（推之前 N(0, I) 的 4 维 z 中位数约 1.8）。"""

    def __init__(self, *args, z_mode="keep", latent_eta=0.0, pusher=None, **kw):
        super().__init__(*args, swap_mode="keep", **kw)
        self.z_mode, self.latent_eta, self.pusher = z_mode, latent_eta, pusher
        self.stat_prefix, self.stat_mode, self.pool = "zs", z_mode, None

    def reset(self, E, dev):
        super().reset(E, dev)
        self.rng = np.random.default_rng([2700, self.seed, self.n_reset - 1])
        self.zlog = []
        if self.z_mode != "keep" and self.pool is None:
            net = self.m.m
            g = torch.Generator().manual_seed(2700 + self.seed)
            zp = torch.randn(Z_POOL, self.z_dim, generator=g)
            o = torch.from_numpy(np.repeat(A.START[None], Z_POOL, 0))
            masks = (torch.rand(self.cold_steps, Z_POOL, 1, A.T_P, generator=g) < net.fire_rate).float()
            with torch.no_grad():
                side = plan_side(net.grow(net.blank(o), o, zp, self.cold_steps, masks=masks))
            self.pool, self.pool_side = zp, side
            self.pool_idx = {v: np.flatnonzero(side == v) for v in (-1.0, 1.0)}

    def plan(self, obs):
        pos = obs[:, :2].detach().cpu().numpy().astype(np.float64)
        E, first = len(pos), self.s is None
        moved = np.ones(E, bool) if first else np.linalg.norm(pos - self.prev_pos, axis=1) > 1e-6
        self.prev_pos = pos.copy()
        warm = self.setting == "warm" and not first
        if warm:
            side0 = plan_side(self.s)
            pick, rel = np.full(E, -1, np.int64), np.full(E, np.nan)
            if self.z_mode != "keep":
                for i in np.flatnonzero(moved & ((side0 != 0) | (self.z_mode == "fresh"))):
                    c = (np.arange(Z_POOL) if self.z_mode == "fresh" else
                         self.pool_idx[side0[i] if self.z_mode == "same" else -side0[i]])
                    pick[i] = c[self.rng.integers(len(c))]
                sw = np.flatnonzero(pick >= 0)
                if len(sw):
                    t = torch.from_numpy(sw)
                    new = self.pool[torch.from_numpy(pick[sw])]
                    rel[sw] = ((new - self.z[t]).norm(dim=1) / self.z[t].norm(dim=1).clamp_min(1e-9)).numpy()
                    self.z[t] = new
            start, steps = A.shift(self.s), self.warm_steps
        else:
            start, steps = self.m.blank(obs), self.cold_steps
        if self.latent_eta > 0:
            self.s = self._grow_latent(start, obs, steps, NO.COLD_PUSH if first else NO.WARM_PUSH, first, moved)
        else:
            self.s = self.m.grow(start, obs, self.z, steps)
            self.calls += steps
        if warm:
            dside = (np.where(pick >= 0, self.pool_side[np.maximum(pick, 0)], 0.0) if self.z_mode != "keep"
                     else np.zeros(E))
            self.log.append(dict(y=pos[:, 1].copy(), moved=moved, side0=side0, side1=plan_side(self.s), dside=dside,
                                 swap=pick >= 0, rel=rel, dx=np.full(E, np.nan)))
        return A.plan_of(self.s)

    def _grow_latent(self, start, obs, steps, total, first, moved):
        net = self.m.m
        masks = (torch.rand(steps, start.shape[0], 1, A.T_P) < net.fire_rate).float()
        z, side_plain = self.z.clone(), None
        for k in range(total):
            with torch.enable_grad():
                zz = z.detach().requires_grad_(True)
                sg = net.grow(start.detach(), obs, zz, steps, masks=masks)
                g, = torch.autograd.grad(self.pusher.cost(A.plan_of(sg), obs), zz)
            if k == 0:
                side_plain = plan_side(sg)          # 推之前的计划（第一次前向用的还是推之前的 z）
            z = z - self.latent_eta * g
        self.z = z.detach()
        with torch.no_grad():
            s = net.grow(start, obs, self.z, steps, masks=masks)
        self.calls += (total + 1) * steps
        self.zlog.append(dict(first=np.full(len(moved), first), y=obs[:, 1].detach().cpu().numpy().astype(np.float64),
                              moved=moved, side_plain=side_plain, side_push=plan_side(s),
                              znorm=self.z.norm(dim=1).numpy()))
        return s

    def swap_stats(self):
        out = super().swap_stats() if self.log else {}
        if self.zlog:
            L = {k: np.concatenate([d[k] for d in self.zlog]) for k in self.zlog[0]}
            F, later = L["first"], ~L["first"] & L["moved"]

            def switch(sel):
                m = sel & (L["side_plain"] != 0)
                return float((L["side_push"][m] == -L["side_plain"][m]).mean()) if m.any() else float("nan")
            out.update(zl_first_switch=switch(F), zl_first_undec=float((L["side_plain"][F] == 0).mean()),
                       zl_first_undec_after=float((L["side_push"][F] == 0).mean()),
                       zl_w_switch=switch(later & (L["y"] < SIDE_WIN_Y)), zl_a_switch=switch(later),
                       zl_znorm_med=float(np.median(L["znorm"][later])) if later.any() else float("nan"),
                       zl_znorm_p90=float(np.percentile(L["znorm"][later], 90)) if later.any() else float("nan"))
        return out


def make_planner(method, seed, pusher, guide, a):
    _, kind, setting, wsteps = METHODS[method]
    if kind == "nca":
        m = A.ActionNCA()
        m.load_state_dict(torch.load(os.path.join(a["nca_models"], f"{a['nca_tag']}_seed{seed}", "nca_latent.pt"),
                                     map_location="cpu"))
        if method in Z_MODES or guide == "latent":           # 第 27 节：z 的处理和在 z 上推都在 NCAPlannerZ 里
            net = NO.GuidedNCA(m.eval(), pusher, "none" if guide == "latent" else guide)
            return NCAPlannerZ(net, "latent", setting, z_mode=Z_MODES.get(method, "keep"), seed=seed,
                               latent_eta=pusher.eta if guide == "latent" else 0.0, pusher=pusher)
        net = NO.GuidedNCA(m.eval(), pusher, guide)
        if method in SWAP_MODES:                  # 第 26 节
            return NCAPlannerSwap(net, "latent", setting, swap_mode=SWAP_MODES[method], seed=seed)
        cls = NCAPlannerH0 if method.endswith("_h0") else DB.NCAPlanner
        return cls(net, "latent", setting)
    if kind == "fm":                          # 第 24 节：热启动加噪到 --warm_t（默认 50），去噪 wsteps 步
        return GB.GuidedFlow(NO.load_dp(GB.gen_path("fm", seed, a["gen_models"])), setting, pusher, guide,
                             a.get("warm_t", 50), wsteps)
    if kind in LATENT_KINDS:
        return GB.LatentPlanner(GB.load_gen(GB.gen_path(kind, seed, a["gen_models"])), pusher, guide)
    p = NO.GuidedDP(NO.load_dp(os.path.join(a["dp_models"], f"dp_seed{seed}", "dp_policy.pt")), setting, pusher, guide,
                    keep_eps=method.endswith("_keep"))
    wt = a.get("warm_t", 50)                  # 第 21.12 节 ②：热启动加噪到第几步（默认 50）
    if wsteps and (wsteps != 3 or wt != 50):
        p.warm_ts = p.p.warm_schedule(wt, wsteps)
    return p


class RetainProbe:
    """第 21.12 节 ①：修正能留多久。包在规划器外面，每次规划时多算几支；多算的前后都把规划器的状态和 torch 的
    随机数恢复原样，所以真实执行的那一支和不加探针时逐位相同。
      第 k 次规划：从规划前的同一个状态、用同样的随机数，一支照常引导（= 真实的计划），一支不引导，
        D0 = 两者之差，是这一次引导加上的修正；
      第 k + 1 次规划：两支各自接着生成，都不引导，观测（真实轨迹的）和随机数相同，D1 = 两支计划之差。
    计划前移了 T_A 步，所以 D1 的前 T_P − T_A 个航点和 D0 的后 T_P − T_A 个对齐。
    留下的比例 = ⟨D1, D0⟩ / ⟨D0, D0⟩（对齐的航点上求和）。状态：NCA 是全部通道（动作 + 隐藏），DP 是上一段计划。
    carry = "plain"（第 21.16 节）：下一次规划从不引导的那一支接着生成。执行的仍是引导过的计划，但修正不带进下一次。"""

    def __init__(self, planner, carry="real"):
        self.p, self.nca = planner, isinstance(planner, DB.NCAPlanner)
        self.mode = planner.m.mode if self.nca else planner.guide
        self.carry = carry

    def reset(self, E, dev):
        self.p.reset(E, dev)
        self.pend, self.D0, self.D1 = None, [], []

    def _state(self):
        x = self.p.s if self.nca else self.p.prev
        return None if x is None else x.clone()

    def _plan(self, obs, state, guided):
        """从给定的状态生成一次；guided = False 时临时关掉引导。"""
        state = None if state is None else state.clone()
        if self.nca:
            self.p.s, self.p.m.mode = state, (self.mode if guided else "none")
        else:
            self.p.prev, self.p.guide = state, (self.mode if guided else "none")
        out = self.p.plan(obs).clone()
        if self.nca:
            self.p.m.mode = self.mode
        else:
            self.p.guide = self.mode
        return out

    def plan(self, obs):
        rng, S = torch.get_rng_state(), self._state()
        if self.pend is not None:                 # 上一次开的两支，这次都不引导、用同一个观测和随机数接着生成
            a1 = self._plan(obs, self.pend[0], False)
            torch.set_rng_state(rng)
            b1 = self._plan(obs, self.pend[1], False)
            self.D1.append((a1 - b1)[:, :A.T_P - A.T_A].numpy())
        torch.set_rng_state(rng)
        real = self._plan(obs, S, True)           # 真实的一支
        rng_after, SA, calls_after = torch.get_rng_state(), self._state(), self.p.calls
        torch.set_rng_state(rng)
        plain = self._plan(obs, S, False)         # 同一个状态、同样的随机数，不引导
        SB = self._state()
        self.D0.append((real - plain)[:, A.T_A:].numpy())
        self.pend = (SA, SB)
        nxt = SB if self.carry == "plain" else SA  # 默认恢复真实的一支；第 21.16 节的 plain 从不引导的那一支接着生成
        if self.nca:
            self.p.s = nxt
        else:
            self.p.prev = nxt
        self.p.calls = calls_after
        torch.set_rng_state(rng_after)
        return real


PROBE_CM = 1.0      # 只统计 D0 足够大的那些对：对齐航点上的 RMS ≥ 1 cm（世界坐标）


def probe_pairs(probe, alive, ep0):
    """一批回合的逐对结果。第 k 对（k ≥ 1，第 0 次是冷启动不算）要求第 k、k + 1 次规划时回合都还在跑。"""
    D0, D1 = np.stack(probe.D0), np.stack(probe.D1) if probe.D1 else None
    out = {k: [] for k in ("ep", "k", "n0", "c", "n1")}
    cj, nj = np.zeros(A.T_P - A.T_A), np.zeros(A.T_P - A.T_A)
    thr = (A.T_P - A.T_A) * (PROBE_CM / 100 / SCALE) ** 2
    for k in range(1, 0 if D1 is None else len(D1)):
        i = np.flatnonzero(alive[k] & alive[k + 1])
        d0, d1 = D0[k][i].astype(np.float64), D1[k][i].astype(np.float64)
        n0, c = (d0 ** 2).sum((1, 2)), (d0 * d1).sum((1, 2))
        out["ep"].append(ep0 + i)
        out["k"].append(np.full(len(i), k))
        out["n0"].append(n0)
        out["c"].append(c)
        out["n1"].append((d1 ** 2).sum((1, 2)))
        s = n0 >= thr
        cj += (d0[s] * d1[s]).sum((0, 2))       # 逐航点（第 0 个 = 下一段计划的第一个航点）
        nj += (d0[s] ** 2).sum((0, 2))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}
    return out, cj, nj


def parse_guide(g):
    if g == "none":
        return "none", 0.0
    name, eta = g.split(":")
    return name, float(eta)


# ----------------------------------------------------------------------------- 瞬移执行（对照）

def run_teleport(job):
    torch.set_num_threads(1)
    method, scene, cost, guide, eta, seed, a = job
    circles = NO.make_scene(scene, a["episodes"], np.random.default_rng(seed + 100))
    pusher = NO.Pusher(circles, eta, a["margin"], a["proj"])
    planner = make_planner(method, seed, pusher, guide, a)
    t0 = time.time()
    r = DB.rollout(planner, a["episodes"], N_PLAN * A.T_A, "cpu", seed + 1, extra_hit=NO.circle_hits(circles))[0]
    out = dict(sim="teleport", method=method, scene=scene, cost=cost, guide=guide, eta=eta, seed=seed,
               success=r["success"], collision=r["collision"], timeout=r["timeout"],
               cmd_kink_x100=r["max_kink_x100"], roughness_x100=r["roughness_x100"], plan_flips=r["plan_flips"],
               ms_per_plan=r["ms_per_plan"], seconds=time.time() - t0)
    if a.get("warm_t", 50) != 50:
        out["warm_t"] = a["warm_t"]
    if isinstance(planner, NCAPlannerSwap):      # 第 26 节
        out.update(planner.swap_stats())
    return out


# ----------------------------------------------------------------------------- IR-SIM 闭环

def max_kink_x100(path):
    """path：(n, 2) 策略坐标。二阶差分的最大值 × 100。"""
    if len(path) < 3:
        return float("nan")
    return float(np.linalg.norm(path[2:] - 2 * path[1:-1] + path[:-2], axis=1).max() * 100)


def run_chunk(envs, planner, pusher, starts, circ, mov, scene, cost, a, rng_noise, keep=None):
    """一批回合的闭环执行，返回逐回合指标的列表。starts：(n, 2) 策略坐标；circ：(n, K, 3) 策略坐标或 None。
    keep：给一个 dict 时，把轨迹和每次的计划（世界坐标）存进去（--stage paths 画图用）。"""
    n = len(starts)
    circ_m = None if circ is None else np.concatenate([to_world(circ[..., :2]), circ[..., 2:] * SCALE], -1)
    for i in range(n):
        reset_env(envs[i], to_world(starts[i]), None if circ_m is None else circ_m[i], None if mov is None else mov[i])
    planner.reset(n, "cpu")
    sigma = float(cost[5:]) / 100 if cost.startswith("lidar") else 0.0
    wp_dt = a["wp_dt"]
    nsub = int(round(wp_dt / SIM_DT))       # 每个航点的仿真步数
    T = N_PLAN * A.T_A * nsub
    pos = to_world(starts)
    alive = np.ones(n, bool)
    status = np.zeros(n, np.int64)          # 0 超时，1 成功，2 碰撞
    nstep = np.zeros(n, np.int64)
    P = np.full((n, T + 1, 2), np.nan)
    P[:, 0] = pos
    REF = np.full((n, T, 2), np.nan)
    CLR = np.full((n, T + 1), np.nan)
    WP = [[starts[i].astype(np.float64)] for i in range(n)]
    for i in range(n):
        CLR[i, 0] = clearance(pos[i], true_circles(envs[i], scene, None if circ_m is None else circ_m[i],
                                                    None if mov is None else mov[i]), a["radius"])
    last_side = np.zeros((n, MOV_K if mov is not None else (circ.shape[1] if circ is not None else 0)))
    flips = np.zeros(n)
    last_pass, pflips = np.zeros_like(last_side), np.zeros(n)
    plan_time, n_plans, sim_time, n_sim = 0.0, 0, 0.0, 0
    t = 0
    for _ in range(N_PLAN):
        # 感知：每个还在跑的回合给出代价里的圆
        est = np.tile(FAR, (n, KMAX, 1))
        truth = [None] * n
        for i in np.flatnonzero(alive):
            truth[i] = true_circles(envs[i], scene, None if circ_m is None else circ_m[i], None if mov is None else mov[i])
            if cost == "analytic":
                est[i] = circles_to_policy(truth[i])
            else:
                pts, ok, st = scan_points(envs[i], sigma, rng_noise)
                est[i] = circles_to_policy(fit_circles(pts, ok, st))
        pusher.c = torch.from_numpy(est)
        t0 = time.perf_counter()
        with torch.no_grad():                       # 推动内部自己开梯度
            plan = planner.plan(torch.from_numpy(to_policy(pos))).numpy().astype(np.float64)
        plan_time += time.perf_counter() - t0
        n_plans += 1
        plan_m = to_world(plan)
        if keep is not None:
            keep.setdefault("plans", []).append(plan_m.copy())
            keep.setdefault("plan_pos", []).append(pos.copy())
            keep.setdefault("plan_alive", []).append(alive.copy())
            keep.setdefault("plan_t", []).append(t)
        # 绕行侧：离障碍 2.5 m 以内、障碍还在前面时，计划里离圆心最近的航点在“机器人 → 圆心”方向的哪一侧
        for i in np.flatnonzero(alive):
            for k, (cx, cy, cr) in enumerate(truth[i]):
                c = np.array([cx, cy])
                d = c - pos[i]
                if np.linalg.norm(d) > 2.5 + cr or cy + cr < pos[i, 1]:
                    continue
                w = plan_m[i, np.argmin(np.linalg.norm(plan_m[i] - c, axis=1))]
                u = d / max(np.linalg.norm(d), 1e-6)
                s = float((w - c) @ np.array([-u[1], u[0]]))
                if abs(s) < 0.05:
                    continue
                if last_side[i, k] != 0 and np.sign(s) != last_side[i, k]:
                    flips[i] += 1
                last_side[i, k] = np.sign(s)
        # 绕行侧改变（固定坐标系，NOTES 第 21.2 节加的）：圆心还在机器人前面时，计划穿过“y = 圆心 y”的那一点在圆心左边还是右边。
        # 上面的旧定义用“机器人 → 圆心”的法向：机器人走到圆旁边时法向转成竖直，会把“航点在圆心前后”也算成翻转。
        for i in np.flatnonzero(alive):
            path = np.vstack([pos[i], plan_m[i]])
            for k, (cx, cy, cr) in enumerate(truth[i]):
                if cy <= pos[i, 1] or math.hypot(cx - pos[i, 0], cy - pos[i, 1]) > 2.5 + cr:
                    continue
                j = np.flatnonzero((path[:-1, 1] - cy) * (path[1:, 1] - cy) <= 0)
                if not len(j):
                    continue                        # 计划还没走到圆心那一排
                a0, b0 = path[j[0]], path[j[0] + 1]
                u_ = (cy - a0[1]) / (b0[1] - a0[1]) if b0[1] != a0[1] else 0.0
                s = float(a0[0] + u_ * (b0[0] - a0[0]) - cx)
                if abs(s) < 0.05:
                    continue
                if last_pass[i, k] != 0 and np.sign(s) != last_pass[i, k]:
                    pflips[i] += 1
                last_pass[i, k] = np.sign(s)
        p0 = pos.copy()
        for k in range(A.T_A):
            a_m = p0 if k == 0 else plan_m[:, k - 1]
            b_m = plan_m[:, k]
            for i in np.flatnonzero(alive):
                WP[i].append(plan[i, k])
            vff = (b_m - a_m) / wp_dt
            for j in range(nsub):
                ref = a_m + (j / nsub) * (b_m - a_m)
                cmd = vff + KP * (ref - pos)
                run = np.flatnonzero(alive)
                t1 = time.perf_counter()
                for i in run:
                    pos[i], hit = step_env(envs[i], cmd[i])
                    if hit:
                        status[i] = 2
                        alive[i] = False
                sim_time += time.perf_counter() - t1
                n_sim += len(run)
                REF[run, t] = ref[run]
                P[run, t + 1] = pos[run]
                nstep[run] += 1
                for i in run:
                    CLR[i, t + 1] = clearance(pos[i], true_circles(envs[i], scene, None if circ_m is None else circ_m[i],
                                                                     None if mov is None else mov[i]), a["radius"])
                done = alive & (np.linalg.norm(to_policy(pos) - A.GOAL, axis=1) < GOAL_TOL)
                status[done] = 1
                alive &= ~done
                t += 1
        if not alive.any():
            break
    if keep is not None:
        for k in ("plans", "plan_pos", "plan_alive", "plan_t"):
            keep[k] = np.stack(keep[k]) if k != "plan_t" else np.array(keep[k])
        keep.update(P=P, REF=REF, CLR=CLR, status=status, nstep=nstep)
    rows = []
    for i in range(n):
        L = nstep[i]
        r = dict(status=int(status[i]), steps=int(L), side_flips=float(flips[i]), pass_flips=float(pflips[i]))
        if status[i] == 1:
            p = P[i, :L + 1]
            v = np.diff(p, axis=0, prepend=p[:1]) / SIM_DT          # v[0] = 0：从静止出发
            acc = np.diff(v, axis=0) / SIM_DT
            jerk = np.diff(acc, axis=0, prepend=np.zeros((1, 2))) / SIM_DT
            sat = (np.abs(acc) >= 0.999 * a["a_max"]).any(1).mean() if math.isfinite(a["a_max"]) else 0.0
            e = np.linalg.norm(REF[i, :L] - p[:L], axis=1)
            r.update(cmd_kink_x100=max_kink_x100(np.array(WP[i])),
                     exec_kink_x100=max_kink_x100(to_policy(p[::nsub])),
                     rms_jerk=float(np.sqrt((jerk ** 2).sum(1).mean())), sat_frac=float(sat),
                     track_mean=float(e.mean()), track_max=float(e.max()),
                     clear_min=float(np.nanmin(CLR[i, :L + 1])), t_goal=float(L * SIM_DT))
        rows.append(r)
    return rows, plan_time, n_plans, sim_time, n_sim


def run_irsim(job):
    torch.set_num_threads(1)
    method, scene, cost, guide, eta, seed, a = job
    E, B = a["episodes"], min(a["batch"], a["episodes"])
    rng = np.random.default_rng(seed + 1)
    starts = (A.START + rng.normal(0.0, 0.02, (E, 2))).astype(np.float32)       # 同 DB.rollout 的起点
    if scene == "moving":
        circ, mov, K, rc = None, moving_specs(E, seed), MOV_K, MOV_R
    else:
        circ = NO.make_scene(scene, E, np.random.default_rng(seed + 100))
        mov, K, rc = None, circ.shape[1], float(circ[0, 0, 2]) * SCALE
    ydir = os.path.join(a["runs"], "yaml")
    os.makedirs(ydir, exist_ok=True)
    ypath = os.path.join(ydir, f"{scene}_{os.getpid()}.yaml")
    write_yaml(ypath, K, rc, mov is not None, a)
    t0 = time.time()
    envs = make_envs(B, ypath)
    t_make = time.time() - t0
    pusher = NO.Pusher(np.tile(FAR, (B, KMAX, 1)), eta, a["margin"], a["proj"])
    planner = make_planner(method, seed, pusher, guide, a)
    probe = a.get("probe", False) and guide != "none"
    if probe:
        planner = RetainProbe(planner, a.get("carry", "real"))
        pp, pcj, pnj = [], 0.0, 0.0
    torch.manual_seed(seed + 1)
    rng_noise = np.random.default_rng(seed + 300)
    rows, pt, npl, st, nsi = [], 0.0, 0, 0.0, 0
    for c0 in range(0, E, B):
        sl = slice(c0, min(E, c0 + B))
        keep = {} if probe else None
        r, a1, a2, a3, a4 = run_chunk(envs[:sl.stop - sl.start], planner, pusher, starts[sl],
                                      None if circ is None else circ[sl], None if mov is None else mov[sl],
                                      scene, cost, a, rng_noise, keep)
        rows += r
        pt, npl, st, nsi = pt + a1, npl + a2, st + a3, nsi + a4
        if probe:
            q, cj, nj = probe_pairs(planner, keep["plan_alive"], c0)
            pp.append(q)
            pcj, pnj = pcj + cj, pnj + nj
    st_ = np.array([r["status"] for r in rows])
    ok = [r for r in rows if r["status"] == 1]

    def mean_ok(k):
        return float(np.mean([r[k] for r in ok])) if ok else float("nan")
    out = dict(sim="irsim", method=method, scene=scene, cost=cost, guide=guide, eta=eta, seed=seed,
               wp_dt=a["wp_dt"], a_max=a["a_max"], v_max=a["v_max"], radius=a["radius"],
               success=float((st_ == 1).mean()), collision=float((st_ == 2).mean()), timeout=float((st_ == 0).mean()),
               margin=a["margin"], side_flips=float(np.mean([r["side_flips"] for r in rows])),
               pass_flips=float(np.mean([r["pass_flips"] for r in rows])),
               near_miss=float(np.mean([r["clear_min"] < 0.05 for r in ok])) if ok else float("nan"),
               ms_per_plan=1000 * pt / max(npl, 1), ms_per_sim_step=1000 * st / max(nsi, 1),
               seconds=time.time() - t0, seconds_make=t_make)
    for k in ["cmd_kink_x100", "exec_kink_x100", "rms_jerk", "sat_frac", "track_mean", "track_max", "clear_min",
              "t_goal"]:
        out[k] = mean_ok(k)
    if a.get("warm_t", 50) != 50:
        out["warm_t"] = a["warm_t"]
    if a.get("probe", False):
        out["probe"] = True
    if a.get("carry", "real") != "real":         # 第 21.16 节
        out["carry"] = a["carry"]
    if probe:                                     # 第 21.12 节 ①：汇总写进 results.json，逐对的结果另存
        q = {k: np.concatenate([x[k] for x in pp]) for k in pp[0]}
        s = q["n0"] >= (A.T_P - A.T_A) * (PROBE_CM / 100 / SCALE) ** 2
        ok_ = s.any()
        out.update(probe_pairs=int(len(s)), probe_sel=int(s.sum()),
                   probe_r1=float(q["c"][s].sum() / q["n0"][s].sum()) if ok_ else float("nan"),
                   probe_ratio_med=float(np.median(q["c"][s] / q["n0"][s])) if ok_ else float("nan"),
                   probe_cos_med=float(np.median(q["c"][s] / np.sqrt(q["n0"][s] * q["n1"][s] + 1e-30))) if ok_
                   else float("nan"),
                   probe_d0_cm=float(np.median(np.sqrt(q["n0"][s] / (A.T_P - A.T_A))) * SCALE * 100) if ok_
                   else float("nan"))
        pdir = os.path.join(a["runs"], "probe")
        os.makedirs(pdir, exist_ok=True)
        np.savez_compressed(os.path.join(pdir, f"{scene}__{method}__{guide}_{eta:g}__{cost}__seed{seed}.npz"),
                            ep=q["ep"].astype(np.int16), k=q["k"].astype(np.int8), n0=q["n0"].astype(np.float32),
                            c=q["c"].astype(np.float32), n1=q["n1"].astype(np.float32), cj=pcj, nj=pnj)
    if isinstance(planner, NCAPlannerSwap):      # 第 26 节（开着探针时 planner 是 RetainProbe，不记）
        out.update(planner.swap_stats())
    if a["save_episodes"]:
        out["episodes"] = rows
    return out


# ----------------------------------------------------------------------------- 核对（--stage check）

def check(a):
    """核对几何、坐标和 LiDAR，测一步的耗时和内存。只打印，不写结果。"""
    import resource
    ydir = os.path.join(a["runs"], "yaml")
    os.makedirs(ydir, exist_ok=True)
    ypath = os.path.join(ydir, "check.yaml")
    circ = NO.make_scene(a["check_scene"], 4, np.random.default_rng(100))
    write_yaml(ypath, circ.shape[1], float(circ[0, 0, 2]) * SCALE, False, a)
    env = make_envs(1, ypath)[0]
    print("障碍：", [(o.shape, np.round(o.geometry.bounds, 3).tolist()) for o in env.obstacle_list])
    cm = np.concatenate([to_world(circ[0, :, :2]), circ[0, :, 2:] * SCALE], -1)
    reset_env(env, to_world(A.START), cm)
    print("圆（世界坐标）：", np.round(cm, 3).tolist())
    print("圆的几何：", [np.round(o.geometry.bounds, 3).tolist() for o in env._circ])
    print("机器人：", np.round(env.robot.state[:, 0], 3).tolist(), "半径", a["radius"],
          "几何", np.round(env.robot.geometry.bounds, 3).tolist())
    lid = env.robot.sensors[0]
    sc = lid.get_scan()
    print("LiDAR：", len(sc["ranges"]), "束，角度", round(float(lid.angle_list[0]), 4), "到",
          round(float(lid.angle_list[-1]), 4), "，命中", int(np.sum(sc["valid"])))
    pts, ok, st = scan_points(env, 0.0, np.random.default_rng(0))
    print("拟合的圆（无噪声）：", np.round(fit_circles(pts, ok, st), 3).tolist())
    for sg in (0.05, 0.1):
        print(f"拟合的圆（σ = {sg}）：", np.round(fit_circles(*scan_points(env, sg, np.random.default_rng(1))), 3).tolist())
    # 机体坐标换算：世界坐标指令 (0, 1) 应该往 +y 走，(1, 0) 往 +x 走
    for v in ([0.0, 1.0], [1.0, 0.0]):
        reset_env(env, to_world(A.START), cm)
        p0 = np.array([env.robot.state[0, 0], env.robot.state[1, 0]])
        traj = [step_env(env, v)[0] - p0 for _ in range(5)]
        print("指令", v, "→ 前 5 步位移", np.round(np.array(traj), 3).tolist())
    # 一个回合里每步的耗时，和 100 个环境的内存
    reset_env(env, to_world(A.START), cm)
    t0 = time.perf_counter()
    for _ in range(200):
        step_env(env, [0.0, 0.5])
    print(f"每步 {1000 * (time.perf_counter() - t0) / 200:.2f} 毫秒（1 个环境）")
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    t0 = time.time()
    envs = make_envs(100, ypath)
    print(f"建 100 个环境 {time.time() - t0:.1f} 秒，最大内存 {rss0:.0f} → "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    mv = moving_specs(4, 0)
    write_yaml(ypath, MOV_K, MOV_R, True, a)
    env = make_envs(1, ypath)[0]
    reset_env(env, to_world(A.START), None, mv[0])
    print("moving：", np.round(mv[0], 2).tolist())
    for s in range(0, 61, 20):
        print(f"  第 {s} 步：", [np.round(o.state[:2, 0], 2).tolist() for o in env._circ])
        for _ in range(20):
            step_env(env, [0.0, 0.0])


# ----------------------------------------------------------------------------- 画图用的轨迹（--stage paths）

def paths(a):
    """每个场景、种子的前 --batch 个回合（和 run_irsim 的第一批完全相同：起点、障碍、随机数都一样），
    每种方法 × 引导各跑一遍，存轨迹、参考、每次的计划。输出 runs/irsim/<tag>/paths/<场景>_seed<种子>.npz，
    键名 = 方法__引导__量（引导里的冒号换成下划线）。只支持静止的圆。
    单线程，和 run_irsim 一样，这样结果和主实验的第一批回合逐个相同。"""
    torch.set_num_threads(1)
    out_dir = os.path.join(a["runs"], "paths")
    os.makedirs(out_dir, exist_ok=True)
    B = min(a["batch"], a["episodes"])
    for scene in a["scenes"]:
        for seed in a["seeds"]:
            rng = np.random.default_rng(seed + 1)
            starts = (A.START + rng.normal(0.0, 0.02, (a["episodes"], 2))).astype(np.float32)[:B]
            circ = NO.make_scene(scene, a["episodes"], np.random.default_rng(seed + 100))[:B]
            ypath = os.path.join(a["runs"], "yaml", f"paths_{scene}_{os.getpid()}.yaml")
            os.makedirs(os.path.dirname(ypath), exist_ok=True)
            write_yaml(ypath, circ.shape[1], float(circ[0, 0, 2]) * SCALE, False, a)
            envs = make_envs(B, ypath)
            save = dict(circ=circ, starts=starts, wp_dt=a["wp_dt"], a_max=a["a_max"], radius=a["radius"])
            for m in a["methods"]:
                for g in a["guides"]:
                    guide, eta = parse_guide(g)
                    pusher = NO.Pusher(np.tile(FAR, (B, KMAX, 1)), eta, a["margin"], a["proj"])
                    planner = make_planner(m, seed, pusher, guide, a)
                    torch.manual_seed(seed + 1)
                    keep = {}
                    rows = run_chunk(envs, planner, pusher, starts, circ, None, scene, a["costs"][0], a,
                                     np.random.default_rng(seed + 300), keep)[0]
                    for k, v in keep.items():
                        save[f"{m}__{g.replace(':', '_')}__{k}"] = v
                    print(f"{scene} 种子 {seed} {m} {g}：成功 {100 * np.mean([r['status'] == 1 for r in rows]):.0f}%", flush=True)
            np.savez_compressed(os.path.join(out_dir, f"{scene}_seed{seed}.npz"), **save)


# ----------------------------------------------------------------------------- 汇总

COLS = [("success", "成功率", "pct"), ("collision", "碰撞率", "pct"), ("timeout", "超时", "pct"),
        ("cmd_kink_x100", "航点拐折", "f1"), ("exec_kink_x100", "执行拐折", "f1"),
        ("rms_jerk", "RMS 加加速度", "f1"), ("sat_frac", "加速度饱和", "pct"),
        ("track_mean", "跟踪误差（平均，cm）", "cm"), ("track_max", "跟踪误差（最大，cm）", "cm"),
        ("clear_min", "最小间隙（cm）", "cm"), ("near_miss", "间隙 < 5 cm", "pct"),
        ("side_flips", "绕行侧翻转（旧定义）", "f2"), ("pass_flips", "绕行侧改变", "f2"), ("t_goal", "到达时间（秒）", "f1"),
        ("ms_per_plan", "毫秒/次规划", "f0")]


def cell(vals, kind):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v):
        return "–"
    m, s = v.mean(), v.std()
    if kind == "pct":
        return f"{100 * m:.1f}% ± {100 * s:.1f}%"
    if kind == "cm":
        return f"{100 * m:.1f} ± {100 * s:.1f}"
    d = {"f0": 0, "f1": 1, "f2": 2}[kind]
    return f"{m:.{d}f} ± {s:.{d}f}"


def aggregate(args, rows):
    sim = rows[0]["sim"] if rows else args.sim
    cols = COLS if sim == "irsim" else [c for c in COLS if c[0] in ("success", "collision", "timeout", "cmd_kink_x100",
                                                                     "ms_per_plan")]
    if sim == "teleport":
        cols = cols + [("plan_flips", "计划翻转", "f2")]
    if any("probe_r1" in r for r in rows):        # 第 21.12 节 ①
        cols = cols + [("probe_r1", "修正留下的比例", "f2"), ("probe_d0_cm", "每次的修正（cm）", "f1")]
    a = rows[0] if rows else {}
    L = [f"# IR-SIM 闭环（{args.tag}；种子 {', '.join(map(str, args.seeds))}，每种方式 {args.episodes} 回合）\n",
         ("瞬移执行（novel_obstacle.py 的 rollout），对照用。" if sim == "teleport" else
          f"IR-SIM 2.12.1，步长 {SIM_DT} 秒，每个航点 {a.get('wp_dt')} 秒；机器人半径 {a.get('radius')} m，"
          f"每轴速度上限 {a.get('v_max')} m/s，加速度上限 {a.get('a_max')} m/s²；跟踪 K_p = {KP} /s。")
         + f" margin {args.margin}，推动方向 {args.proj}。"
         + (f"DP 热启动把上一段计划加噪到 t = {args.warm_t}（默认 50）。" if args.warm_t != 50 else "")
         + ("修正留下的比例见第 21.12 节（RetainProbe）。" if args.stage == "probe" else "")
         + ("下一次规划从不引导的那一支接着生成（--carry plain，第 21.16 节）。" if args.carry != "real" else "")
         + "单元格是种子间的均值 ± 标准差；拐折、加加速度、跟踪、间隙、到达时间只在成功回合上算。\n"]
    for scene in args.scenes:
        L += [f"## 场景 {scene}\n", "| 方法 | 代价 | 引导 | η | " + " | ".join(c[1] for c in cols) + " |",
              "|---|---|---|---|" + "---|" * len(cols)]
        for m in args.methods:
            for cost in args.costs:
                for g in args.guides:
                    guide, eta = parse_guide(g)
                    if guide == "none" and cost != args.costs[0]:
                        continue
                    r = [x for x in rows if (x["method"], x["scene"], x["guide"]) == (m, scene, guide)
                         and (guide == "none" or (x["cost"] == cost and x["eta"] == eta))]
                    if not r:
                        continue
                    L.append(f"| {METHODS[m][0]} | {cost if guide != 'none' else '–'} | {guide} | {eta:g} | "
                             + " | ".join(cell([x.get(c) for x in r], kind) for c, _, kind in cols) + " |")
        L.append("")
    text = "\n".join(L)
    with open(os.path.join(args.runs, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


SETTING_KEYS = ("wp_dt", "a_max", "v_max", "radius", "margin")     # 同一个 tag 里必须一致的 IR-SIM 设置（旧结果没有 margin）


def job_key(method, scene, cost, guide, eta, seed):
    return method, scene, cost, guide, float(eta), int(seed)


def save_rows(path, rows):
    """先写临时文件再替换，中途被杀也不会留下半个 results.json。"""
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["run", "check", "paths", "scenes", "probe"], default="run")
    ap.add_argument("--warm_t", type=int, default=50, help="DP 热启动把上一段计划加噪到第几步（第 21.12 节 ②；默认 50）")
    ap.add_argument("--carry", choices=["real", "plain"], default="real",
                    help="只用于 --stage probe（第 21.16 节）：下一次规划从哪一支接着生成。real = 真实执行的一支（默认），"
                         "plain = 不引导的一支")
    ap.add_argument("--sim", choices=["irsim", "teleport"], default="irsim")
    ap.add_argument("--tag", default="s1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scenes", nargs="+", default=["left", "random2", "big"])
    ap.add_argument("--check_scene", default="random2", help="--stage check 用哪个场景的第一个回合")
    ap.add_argument("--costs", nargs="+", default=["analytic"], help="analytic、lidar<厘米>（例如 lidar0 lidar5 lidar10）")
    ap.add_argument("--methods", nargs="+", default=["nca_warm", "dp_warm", "dp_warm10"])
    ap.add_argument("--guides", nargs="+", default=["none", "interleave:0.3", "post:0.1"])
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--proj", choices=["full", "normal"], default="full")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--batch", type=int, default=100, help="一次一起跑的回合数（= 环境个数）")
    ap.add_argument("--wp_dt", type=float, default=0.4, help="每个航点的时长（秒），是 IR-SIM 步长 0.1 的整数倍")
    ap.add_argument("--a_max", type=float, default=3.0, help="每轴加速度上限 m/s²，inf = 不限")
    ap.add_argument("--v_max", type=float, default=2.5, help="每轴速度上限 m/s")
    ap.add_argument("--radius", type=float, default=0.1, help="机器人半径 m")
    ap.add_argument("--save_episodes", action="store_true", help="results.json 里保留逐回合指标")
    ap.add_argument("--nca_models", default=os.path.join(HERE, "runs", "precision"))
    ap.add_argument("--nca_tag", default="w1")
    ap.add_argument("--dp_models", default=os.path.join(HERE, "runs", "novel"))
    ap.add_argument("--gen_models", default=GB.OUT, help="第 24 节的流匹配、CVAE、ACT（gen_baselines.py）")
    ap.add_argument("--jobs", type=int, default=15)
    ap.add_argument("--aggregate_only", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="不续跑：忽略已有的 results.json")
    args = ap.parse_args()
    args.runs = os.path.join(HERE, "runs", "irsim", args.tag)
    os.makedirs(args.runs, exist_ok=True)
    if args.stage == "check":
        check(vars(args))
        return
    if args.stage == "paths":
        paths(vars(args))
        return
    if args.stage == "scenes":            # 存各个种子的圆（策略坐标，和评估时完全相同），viz_irsim.py 按缝宽分组时用
        for scene in args.scenes:
            p = os.path.join(HERE, "runs", "irsim", f"{scene}_circles.npz")
            np.savez_compressed(p, **{f"seed{s}": NO.make_scene(scene, args.episodes, np.random.default_rng(s + 100))
                                      for s in args.seeds})
            print("写了", p)
        return
    if args.stage == "probe" and args.sim != "irsim":
        raise SystemExit("--stage probe 只支持 --sim irsim")
    if args.stage == "probe" and any(m in SWAP_MODES for m in args.methods):
        raise SystemExit("第 26 节的换入方法要按自己规划的次数判断“动过没有”，不能包在探针里（--stage probe）")
    if args.stage == "probe" and (any(m in Z_MODES for m in args.methods)
                                  or any(parse_guide(g)[0] == "latent" for g in args.guides)
                                  and any(m in NCA_LATENT for m in args.methods)):
        raise SystemExit("第 27 节的 z 方法和 NCA 的 latent 带着 z 走，探针只存 NCA 的细胞状态，不能包在探针里（--stage probe）")
    if args.carry != "real" and args.stage != "probe":
        raise SystemExit("--carry plain 只用于 --stage probe")
    out = os.path.join(args.runs, "results.json")
    if args.aggregate_only:
        rows = json.load(open(out, encoding="utf-8"))
    else:
        a = dict(vars(args))
        a["probe"] = args.stage == "probe"
        jobs = []
        for scene in args.scenes:
            for m in args.methods:
                for cost in args.costs:
                    for g in args.guides:
                        guide, eta = parse_guide(g)
                        if guide == "none" and cost != args.costs[0]:
                            continue          # 不引导时代价用不上，只跑一次
                        if not valid_job(m, guide):
                            continue          # 第 24 节：CVAE、ACT 没有 interleave，latent 只给它们
                        jobs += [(m, scene, cost, guide, eta, s, a) for s in args.seeds]
        # 续跑：results.json 里已有的评估跳过；设置不同的旧结果不混进来
        rows = [] if args.fresh or not os.path.exists(out) else json.load(open(out, encoding="utf-8"))
        for r in rows:
            if (r["sim"] != args.sim or (args.sim == "irsim" and any(r.get(k, a[k]) != a[k] for k in SETTING_KEYS))
                    or r.get("warm_t", 50) != args.warm_t or bool(r.get("probe", False)) != a["probe"]
                    or r.get("carry", "real") != args.carry):
                raise SystemExit(f"{out} 里有设置不同的结果（{r['sim']}，" +
                                 "，".join(f"{k} {r.get(k)}" for k in SETTING_KEYS) +
                                 f"，warm_t {r.get('warm_t', 50)}，probe {r.get('probe', False)}，"
                                 f"carry {r.get('carry', 'real')}）：换个 --tag，或加 --fresh")
        done = {job_key(r["method"], r["scene"], r["cost"], r["guide"], r["eta"], r["seed"]) for r in rows}
        todo = [j for j in jobs if job_key(*j[:6]) not in done]
        if len(todo) < len(jobs):
            print(f"results.json 里已有 {len(jobs) - len(todo)} 次评估，跳过", flush=True)
        fn = run_irsim if args.sim == "irsim" else run_teleport
        t0 = time.time()
        failed = []
        with ProcessPoolExecutor(args.jobs) as ex:
            futs = {ex.submit(fn, j): j for j in todo}
            for n_done, f in enumerate(as_completed(futs), 1):
                j = futs[f]
                try:
                    r = f.result()
                except Exception as e:        # 一次评估出错不连累别的，最后再报
                    failed.append(j[:6])
                    print(f"[{n_done}/{len(todo)}] 出错 {j[:6]}：{type(e).__name__}: {e}", flush=True)
                    continue
                rows.append(r)
                save_rows(out, rows)
                print(f"[{n_done}/{len(todo)} {(time.time() - t0) / 60:.1f} 分钟] {r['method']} {r['scene']} "
                      f"{r['cost']} {r['guide']} {r['eta']:g} 种子 {r['seed']}：成功 {100 * r['success']:.1f}%，"
                      f"碰撞 {100 * r['collision']:.1f}%", flush=True)
        print(f"{len(todo)} 次评估，{(time.time() - t0) / 60:.1f} 分钟" + (f"，出错 {len(failed)} 次：{failed}" if failed else ""))
    aggregate(args, rows)


if __name__ == "__main__":
    main()
