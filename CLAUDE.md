# Action NCA：用神经元胞自动机“长出”机器人动作序列

这个项目是从 claude.ai 的一次对话迁移过来的。对话里的背景、设计理由、实验结果和被修正过的判断都整理在 NOTES.md，下面这行会把它一起载入：

@NOTES.md

## 目标

探索“不从噪声出发，用细胞涌现动作序列”：用一维神经元胞自动机（NCA）代替 Diffusion Policy 的去噪过程来生成动作块，并检验：

1. 只在种子细胞里放一个低维隐变量 z，能否表达多模态动作分布；
2. 把滚动时域执行做成“再生”（切掉已执行的细胞、前移、补尾、续长），是否比每次从头生成更省步数、模态更连贯；
3. 和 Diffusion Policy 相比孰优孰劣（尚未验证，是下一步的重点）。

## 文件

- `action_nca.py`：单文件原型，包括数据生成、模型、训练、闭环评估和画图。
- `sweep_steps.py`：加载训练好的隐变量模型，扫描冷启动和再生的 NCA 步数。
- `diffusion_baseline.py`：同一任务上的 Diffusion Policy 基线（条件 1D U-Net + DDIM，或 `--method flow` 流匹配 + Euler），三种执行方式（每次新噪声、固定噪声、SDEdit 式热启动），并用同一套 `rollout()` 评估 `nca_out/` 里的 NCA 模型做对比。输出在 `dp_out/`（已加入 .gitignore）。
- `results/`：上一次默认参数运行的 `metrics.json`、`results.png`、`sweep.txt`、`train_log.txt`，作为基线结果保留。
- `results/nca_rerun_local/`：本机（torch 2.12）按默认参数重训的 NCA 结果；`results/dp_baseline/`：DP 各配置的对比表、指标、图和日志。
- `checkpoints/`：服务器 `runs/` 里全部模型的备份（2026-12-16，173 个目录、202 个模型文件，连同目录里的指标和日志，约 525 MB）。路径和 `runs/` 一一对应，用时拷回 `runs/`；说明和 md5 在 `checkpoints/README.md`、`checkpoints/MD5SUMS`。原来只在服务器上的运行脚本也拷进了对应的 `results/` 子目录（`results/irsim/*.sh`、`results/pusht_keepout/run_*.sh`、`results/pusht_tune/smoke_dart.sh`）。
- `precision_loss.py`：精度损失实验（`action_nca.py --prec_weight`），成对比较不同权重，汇总复制到 `results/precision_loss/`。
- `guidance.py`：推理时可微避障引导（interleave 边长边推、post 长完再推），加载 `runs/precision/` 里的模型评估，汇总复制到 `results/guidance/`。
- `novel_obstacle.py`：测试时新障碍（训练时没见过的圆），NCA 和小 DP 在同样的引导下比较（`--proj normal` 只推路径法向分量，结果在 `results/normal_push/`）；场景定义在 `make_scene()`，第 21.8 节为 IR-SIM 加了四个圆的 random4，默认流程不用它；`GuidedDP` 的 `keep_eps`（第 21.9 节的对照：interleave 推完 x0 预测后不重算 ε，推动全部带进下一步）默认关闭；DP 模型在 `runs/novel/dp_seed<s>/`，汇总复制到 `results/novel_obstacle/`。
- `viz_regrow.py`：画第 14 节的图（再生 / 热启动 + interleave 的路径、最大拐折分布、逐种子成功率和拐折增量）。
- `results/push_training/`：推动训练后 NCA 的指标和新障碍评估（NOTES.md 第 15 节）。
- `viz_best.py`：画第 16 节最好的四种组合（路径、逐种子成功率和最大拐折、big 场景里只推法向的作用）。
- `random_obstacle.py`：障碍随机化、策略看见障碍（观测 = 位置 + 4 个障碍参数）；NCA / DP × 看见 / 看不见，in / ood 两组评估障碍。结果在 `results/random_obstacle/`（NOTES.md 第 17 节）。
- `viz_random.py`：画第 17 节的图（随机障碍下的路径、逐种子成功率 / 拐折 / 计划翻转、看见与看不见的对比）；要在服务器上运行。
- `pusht.py`：Push-T（状态版，gym_pusht + DP 原始数据集，数据放 `data/pusht/`，已加入 .gitignore）上的 NCA、DP、小 DP；训练在 GPU、评估在 CPU，`--all` 跑种子 0–2 并汇总。结果在 `results/pusht/`（NOTES.md 第 18 节）。调参用的 NCA 训练选项（`--smooth_weight`、`--nca_ema`、`--z_emb`、`--exec_weight`、`--nca_global`、`--seed_pad`、`--noise_start` 等）和 `--extra`（额外的训练样本，DAgger 用）默认都关闭，不改变第 18 节的流程。第 19.13 节的对照另加了 `--dp_method flow`（同一个 U-Net 改用流匹配）和 `--job mlp`（和 NCA 同训练目标的 MLP 生成器）。训练超参数在 `add_train_args()` 里，`pusht_image.py` 共用同一套参数和默认值。
- `viz_pusht.py`：画第 18 节的图（闭环执行、动作随时间、抖动在块内的位置、逐种子指标）；要在服务器上运行。
- `pusht_tune.py`：Push-T 上 NCA 的调参和诊断（NOTES.md 第 19 节）：训练变体（`TRAIN_VARIANTS`，名字 → `pusht.py` 的额外参数）、评估时的设置、再生和漂移探针、彻底失败和慢启动诊断、DAgger 和 DART 补数据（`--stage dagger`、`dart`、`dagger_fit`）、闭环路径（`--stage paths`）、接管检验（`--stage takeover`：卡住时重放到那个状态，换别的规划器接手）、按结果挑标签（`--stage rescue`：学生卡住时几个规划器各接手几次，只留脱困的那段动作作标签；`--stage rescue_fit`：补数据后学会了没有）、大样本对比（`--stage big`：每个种子 8000 个新回合，同样的回合上逐回合配对比较），用 `--stage` 选择，各阶段见文件开头。输出在 `runs/pusht_tune/`，汇总复制到 `results/pusht_tune/`（不含模型和 DAgger / DART / rescue 数据）。
- `viz_tune.py`：画第 19 节的图（`tune.png`：彻底失败率、卡住时的计划剖面、吸引子、冷启动步数；`dagger.png`、`dart.png`：补数据前后，`dart.png` 下面还有接管检验；`rescue.png`：按结果挑标签，`rescue2.png`：再收集一轮；`big.png`：大样本对比；`contrast.png`：只用示范的对照（流匹配、同目标的 MLP）；`paths.png`：闭环路径），读 `runs/pusht_tune/`（没有时读 `results/pusht_tune/`）的 json，不需要模型。
- `viz_gif.py`：第 19 节的轨迹动画（`traj.gif`：第十轮的 NCA、同样处理的小 DP 和大 DP 在同样的测试回合上闭环执行，画出每次规划的 16 步计划；`stall.gif`：只用示范的 NCA 卡住的回合，和第十轮的 NCA 在同一回合上的执行）；要在服务器上运行，输出在 `results/pusht_tune/`。
- `pusht_image.py`：Push-T 图像版（NOTES.md 第 20 节）：观测 = 当前帧和上一帧的 96×96 图像 + 推杆位置，ResNet-18（GroupNorm）+ 空间 softmax 编码器和规划器一起端到端训练；规划器（NCA = se_global、小 DP、流匹配）的结构、训练目标和超参与状态版相同。训练图像用数据集自带的 `data/img`（缓存成 `runs/pusht_image/img_u8.npy`），评估时环境在线渲染（编码器在 GPU，规划器在 CPU）。`--stage train`（按显存排队）、`final`（500 个测试回合）、`big`（每个种子 8000 个新回合，和状态版的大样本对比同一批回合，图像版和状态版逐回合配对）、`probe`（线性探针：编码器特征读 T 块位姿）、`obsnoise`（状态版规划器的 T 块位姿加误差，看谁更怕位姿不准）。注意 gym_pusht 的 `reset_to_state` 先设位置再设角度，T 块会绕重心转偏，不能用来按状态重画数据。输出在 `runs/pusht_image/`，汇总复制到 `results/pusht_image/`（不含模型和图像缓存）。
- `viz_image.py`：画第 20 节的图（`results/pusht_image/image.png`：规划器看到的图像、状态版对图像版的得分和结局拆分、线性探针、位姿误差敏感度）；要在服务器上运行（左上的示例图像读 `runs/pusht_image/img_u8.npy`）。
- `irsim_nav.py`：把第 14–15 节的新障碍评估搬进 IR-SIM（2.12.1，二维导航仿真，NOTES.md 第 21 节），模型不重训（NCA 读 `runs/precision/w1_seed<s>/`，小 DP 读 `runs/novel/dp_seed<s>/`）。全向机器人（半径 0.1 m、加速度上限 3 m/s²）用跟踪控制器追计划；方法有 NCA 再生、DP 热启动 3 步和算力对齐的 DP 热启动 10 步；避障代价用真实的圆，或从 360° LiDAR 扫描拟合（`--costs lidar5` 等，噪声单位厘米）；障碍也可以动（`--scenes moving`）；第 21.8 节加了四个圆的 `--scenes random4`，结果并进原来的 tag；第 21.9 节加了方法 `dp_warm_keep`、`dp_warm10_keep`（DP 的 interleave 推完 x0 预测后不重算 ε，tag `s3_keep_teleport`、`s3_keep_m05`）；第 21.10 节在 random4、margin 0.25 m 上扫了 η（interleave 7 个、post 5 个，tag `s4_eta_m05`，脚本 `runs/irsim/run_eta.sh`）；第 21.11 节在 random2、left、big 上扫了同样的 η（每个场景一个 tag `s5_eta_m05_<场景>`，脚本 `runs/irsim/run_eta2.sh`）；第 21.12 节加了 `--warm_t`（DP 热启动把上一段计划加噪到第几步，默认 50）和下面的 `--stage probe`（tag `s6_probe_m05`、`s6_wt20_m05`、`s6_wt35_m05`、`s6_wt20_teleport`、`s6_wt35_teleport`，脚本 `runs/irsim/run_s6.sh`）；第 21.13 节把 t 降到 10（tag `s6_wt10_m05`、`s6_wt10_teleport`，脚本 `runs/irsim/run_s6b.sh`），第 21.14 节降到 5（tag `s6_wt5_m05`、`s6_wt5_teleport`，脚本 `runs/irsim/run_s6c.sh`）；第 21.15 节把代价的 margin 加大到 0.35、0.45 m，看 post 能不能在 LiDAR σ = 10 cm 下追上 interleave（`--margin 0.07`、`0.09`，tag `s7_m07`、`s7_m09`，脚本 `runs/irsim/run_s7.sh`）；第 21.16 节加了 `--carry plain`（只用于 `--stage probe`：执行的仍是引导过的计划，下一次规划从同一个状态算出的不引导的那一支接着生成，修正带不进下一次；默认 `real`），做去掉修正的因果检验（tag `s8_drop_m05`、`s8_drop_wt5_m05`），并在移动障碍、LiDAR σ = 10 cm、left、big、random2 上跑了少加噪（t = 5）的 DP（tag `s8_mov_m05`、`s8_mov_wt5_m05`、`s8_lid_m05`、`s8_lid_wt5_m05`、`s8_wt5_m05`，核对 `s8_check`，脚本 `runs/irsim/run_s8.sh`）；第 21.17 节在 LiDAR σ = 10 cm 上把 interleave 的 η 补到 0.4、0.5（tag `s8b_lid_m05`、`s8b_lid_wt5_m05`，核对 `s8b_check`，脚本 `runs/irsim/run_s8b.sh`）；第 23 节加了方法 `nca_warm_h0`（`NCAPlannerH0`：再生前把上一段状态的隐藏通道清零，只带动作通道；默认的 `nca_warm` 不变），在 random4、left（开着探针）和瞬移上检验隐藏通道承不承重（tag `s9_h0_m05`、`s9_h0_teleport`，核对 `s9_check`、`s9_check_teleport`，脚本 `runs/irsim/run_s9.sh`）；第 24 节加了方法 `fm_warm10_keep`（流匹配热启动 10 步，interleave 推完一步预测的终点后推动全部带进下一步）、`cvae`、`act`（z 每回合抽一次，带进每次规划）和引导 `latent:<η>`（CVAE、ACT 在 z 上推，推过的 z 带进下一次规划；它们没有 interleave，不合适的组合自动跳过），模型在 `--gen_models`（默认 `runs/gens/`，由 `gen_baselines.py` 训练），tag `s10_gen_m05_<场景>`、`s10_fm_wt10_m05_<场景>`、`s10_fm_wt5_m05_<场景>`、`s10_gen_teleport`、`s10_fm_wt10_teleport`、`s10_fm_wt5_teleport`，脚本 `runs/irsim/run_s10.sh`；探针 `s10_probe_m05`、`s10_fm_wt10_probe_m05`、`s10_fm_wt5_probe_m05`，看过结果后加的 β = 1e-3 探索 `s10_lat_b1e-3_m05`（`--gen_models runs/gens/b1e-3`），脚本 `runs/irsim/run_s10b.sh`；第 25 节补的 DDIM t = 5 在 random4 上不引导（tag `s11_wt5_none_m05`）、ACT 的 latent η 500、1000、3000（`s11_act_lat_m05_<场景>`，random4、random2；探针 `s11_probe_m05`）和 β = 1e-3 的 ACT 补 η 300、1000、3000（`s11_lat_b1e-3_m05`），脚本 `runs/irsim/run_s11.sh`；第 26 节加了方法 `nca_warm_swap_same`、`nca_warm_swap_opp`（`NCAPlannerSwap`：再生前把隐藏通道换成同一批里另一个绕行侧相同 / 相反、进度相近的回合的隐藏通道，分开“隐藏通道里的信息”和“状态陌生”）和只多记录的 `nca_warm_log`、`nca_warm_h0_log`（结果里另有 `hs_*` 的比例；不能和 `--stage probe` 一起用），tag `s12_swap_teleport`、`s12_log_m05`、`s12_swap_m05`，脚本 `runs/irsim/run_s12.sh`；第 27 节加了方法 `nca_warm_zfresh`、`nca_warm_zsame`、`nca_warm_zopp`（`NCAPlannerZ`：再生前只换种子细胞里的 z——每次换新 z，或换成在起点冷启动时选的绕行侧和自己相同 / 相反的 z，隐藏通道不动）和只多记录的 `nca_warm_zlog`（结果里另有 `zs_*` 的比例），并让引导 `latent:<η>` 也用于 `nca_warm`、`nca_fixed`（在种子细胞的 z 上推，梯度穿过全部生长步，推过的 z 带进下一次规划；结果里另有 `zl_*`）；`action_nca.ActionNCA.step / grow` 为此加了可选的给定随机更新掩码（不给时和原来逐位相同）；这些都不能和 `--stage probe` 一起用。tag `s13_z_teleport`、`s13_zlog_m05`、`s13_z_m05`、`s13_lat_m05_<场景>`，脚本 `runs/irsim/run_s13.sh`；`--sim teleport` 是不用 IR-SIM 的瞬移对照。`--stage run`（评估；同一个 tag 重跑会跳过已完成的评估，`--fresh` 从头跑）、`check`（核对，`--check_scene` 选场景）、`paths`（存画图用的闭环轨迹）、`scenes`（存各个种子的圆，按缝宽分组用）、`probe`（同 `run`，另外量引导加上的修正在下一次规划里留下多少：`RetainProbe`，真实执行的一支和 `run` 逐回合相同，逐对的结果存在 `runs/irsim/<tag>/probe/`）。要在服务器上运行，输出在 `runs/irsim/<tag>/`，汇总复制到 `results/irsim/`。
- `viz_irsim.py`：第 21 节的预测核对（写 `results/irsim/checks.md`，含第 21.8 节 random4 的逐回合配对、碰撞来源和按缝宽分组，第 21.9 节 DP 不重算 ε 的对照，第 21.10 节 random4 上的 η 扫描，第 21.11 节 random2、left、big 上的 η 扫描和 random2 按缝宽分组（读 `results/irsim/random2_circles.npz`），第 21.12 节修正能留多久和 DP 热启动少加噪，第 21.13 节 DP 热启动加噪到 t = 10，第 21.14 节加噪到 t = 5，第 21.15 节 post 加大 margin 的对照，第 21.16 节少加噪的 DP 在别的条件下和去掉修正的因果检验，第 21.17 节 σ = 10 cm 上补到 η 0.5 的对照，第 23 节再生前把隐藏通道清零的对照，以及第 24 节补三种生成器（流匹配、CVAE、ACT）的对照、第 25 节补的不引导和 ACT 的 latent η、第 26 节换入同侧 / 反侧回合的隐藏通道、第 27 节种子细胞里的 z（读 `results/z_probe/summary.json`）；第 24 节的核对和 `gens.png` 不含第 25 节补的数，`gen_rows`、`unguided` 默认含）和图（`irsim.png`：拐折、计划翻转和绕行侧改变、两种 margin 下的成功率、random2 和 random4 上 NCA 高出的成功率、LiDAR 噪声的代价、移动障碍；`paths.png`：同一回合三种方法的闭环路径；`keep.png`：DP 的 interleave 推完重算 ε 和保留 ε 的成功率对比；`eta.png`：random4 上成功率随 η 的变化，以及 NCA 和 DP 各自最好的配置逐种子比较；`eta_scenes.png`：四个场景的成功率随 η 的变化，以及各自最好的配置上 NCA 减 DP 的逐种子差，全部回合上挑和交叉验证都画；`retain.png`：t = 50 时修正留下的比例，DP 的修正留下的比例和 random4 成功率随热启动加噪步数 t 的变化，瞬移的计划翻转；`margin.png`：post 和 interleave 的成功率随代价的 margin 的变化，解析代价和 LiDAR σ = 10 cm；`s8.png`：各条件下 NCA、DP t = 50、DP t = 5 各自最好的配置（σ = 10 cm 用补到 η 0.5 的网格），以及去掉修正前后的成功率和绕行侧改变；`gens.png`：第 24 节五种生成器 × 热启动深度在 random4 上不引导和各自最好的引导、四个场景各自最好的成功率、绕行侧改变、修正留下的比例和瞬移的计划翻转；checks.md 里另有二折交叉验证挑 η 的结果），读 `runs/irsim/`（没有时读 `results/irsim/`）的结果文件，不需要模型，本地就能跑；第 21.12 节的逐对探针结果（`runs/irsim/<tag>/probe/*.npz`）汇总成同目录的 `probe_summary.json`，没有 npz 时读它。
- `z_probe.py`：第 27 节 ①，种子细胞里的 z 编码了什么（只用 `runs/precision/w1_seed<s>/` 的模型，没有时读 `checkpoints/precision/`）：每个种子 4096 个 z、起点前 5 个位置、每个 8 组随机更新掩码冷启动，量起点处的绕行侧、确定性、z → 绕行侧的线性 / 最近邻 5 折准确率、跨位置一致和侧以内 z 对绕行幅度的 R²；不跑闭环，CPU 就能跑，输出 `results/z_probe/`（summary.md、summary.json、z_probe.png）。
- `gen_baselines.py`：第 24 节补的三种生成器。CVAE（MLP）和 ACT 式的 CVAE + Transformer 的模型和训练（同小 DP：同一份示范、6000 轮、batch 256），它们的规划器 `LatentPlanner`（z 每回合抽一次，引导 post 或 latent），以及流匹配的规划器 `GuidedFlow`（模型用 `diffusion_baseline.py --method flow` 训练）。β 在种子 0 上按基础任务的成功率选（`--stage select`，选中 1e-2；跑之前定的规则选出的 CVAE 基础任务只有 50%，看了结果以后改的），`--stage base`（基础任务的闭环和起点处的双峰）、`check`（GuidedFlow 不引导时和 DPPlanner 逐位相同；在 z 上推和 post 都让代价下降）。要在服务器上运行，模型在 `runs/gens/`（脚本 `train_s10.sh`、`reselect_s10.sh`），汇总复制到 `results/gens/`（不含模型）。
- `pusht_keepout.py`：Push-T（状态版）上的测试时禁区（NOTES.md 第 22 节），检验“避开新障碍不需要特定的生成器”能不能推广到二维导航以外。给推杆加一个策略看不见的圆形禁区（半径 30 像素；不是物体，只算违规），只用示范训练的 NCA（se_global）、小 DP、流匹配、大 DP 和同目标的 MLP 都用生成完再修补（post，完整梯度或只推法向），看违规率、受约束得分（第一次违规就算结束）和任务代价，模型不重训。`--stage scenes`（按初始状态放禁区，只看几何）、`check`（几何、不引导时和 `pusht.rollout` 逐回合相同、合成计划）、`run`（模型 × 种子 × 引导方式，已有的跳过）、`summary`（汇总和跑之前定的判定）。主结果 margin 15 像素（tag `main`），冒烟测试后加的对照 margin 30 像素（tag `m30`）。要在服务器上运行，输出在 `runs/pusht_keepout/`，汇总复制到 `results/pusht_keepout/`。
- `viz_keepout.py`：画第 22 节的图（`results/pusht_keepout/keepout.png`：上排是同一个回合上各模型不引导和用各自最好的引导方式时的推杆路径；下排是不引导和引导后的违规率、任务代价（margin 15 空心、30 实心），以及 margin 15 时各种引导方式上的违规率）。读 `runs/pusht_keepout/` 的逐回合结果，同时把画图用的数写进 `results/pusht_keepout/<tag>/fig_data.json`，没有逐回合结果时读这个 json；不需要模型，本地就能跑。
- `multi_seed.py`：多种子实验（种子 0–4 的 NCA、小 DP、大 DP），调度训练和评估、汇总均值和波动、逐种子检验结论；中间结果在 `runs/`（已加入 .gitignore），汇总复制到 `results/multi_seed/`。
- `README.md`：对外的项目说明（GitHub 仓库首页）。
- `requirements.txt`

## 常用命令

```bash
pip install -r requirements.txt
python action_nca.py                          # 训练确定性和隐变量两个模型并评估，单核 CPU 约 11 分钟
python action_nca.py --device cuda            # 用 GPU
python sweep_steps.py --model nca_out/nca_latent.pt
python diffusion_baseline.py --device mps --train_only   # DP 基线在 Apple GPU 上训练，约 8 分钟
python diffusion_baseline.py --load dp_out/dp_policy.pt  # 在 CPU 上评估，并和 nca_out/ 里的 NCA 对比
python diffusion_baseline.py --method flow --device mps --train_only --out dp_out/flow   # 流匹配版本
python multi_seed.py                                     # 多种子实验，约 1 小时；中断后重跑会跳过已完成的步骤
```

macOS 上 PyTorch 的 NNPACK 一维卷积很慢，`diffusion_baseline.py` 里已经关掉了；U-Net 在 CPU 上训练仍然慢（大模型约 0.4 秒一轮），训练用 `--device mps`。

新的运行输出默认写到 `nca_out/`（已加入 .gitignore）。

## 代码结构（action_nca.py）

- `make_demos`、`chunk_targets`：二维玩具任务的示范和动作块目标。
- `ActionNCA`：`seed()` 种子细胞（当前位置 + z + 标记位），`blank()` 冷启动时“原地不动”的计划，`step()` 一步更新（固定核感知 → 拼上时间位置和观测编码 → 共享 MLP → 随机一半细胞更新），`grow()` 重复若干步。
- `shift()`：再生前切掉已执行的细胞、前移、补空白尾巴。
- `train()`：每一轮 = 冷启动样本（min-of-K 选 z）+ 样本池里的再生样本，两个误差相加。
  可选：`--prec_weight`（精度损失）、`--push_frac`（推动训练：放圆、边长边推、目标换成绕开圆的变形示范，见 `sample_circles`、`deform_targets`、`grow_pushed`）。
- `box_sdf`、`plan_cost`、`push`：避障代价和推动，`guidance.py`、`novel_obstacle.py` 共用。
- `run_episodes()`：闭环评估，`cold_fresh`、`cold_fixed`、`warm` 三种执行方式。
- `first_plan_offsets()`、`growth_frames()`、`plot()`：诊断和画图。

## 约定

- 用中文交流；代码注释用中文，标识符用英文。
- 保持单文件、易读的原型风格。新实验优先加命令行参数或新脚本，不要破坏现有的默认流程。
- 不要覆盖 `results/` 里的基线结果，除非明确要求更新。
- 汇报结果时写清训练轮数、评估回合数和随机种子；只有一个种子时要说明结论可能不稳。
- 结论要实事求是：预测和结果不符时直接说明（NOTES.md 里就有一个被结果修正的预测）。

## 下一步（按优先级）

1. ~~Diffusion Policy 基线~~：已完成（`diffusion_baseline.py`，结果见 NOTES.md 第 9 节）。DP 在成功率和算力上都不输 NCA，NCA 只在计划翻转（模态一致性）上明显更好。
2. ~~多种子~~：已完成（`multi_seed.py`，结果见 NOTES.md 第 11 节）。第 9 节的结论在 5 个种子上都成立；流匹配还没有做多种子。
3. ~~随机化障碍、让策略看见障碍~~：已完成（`random_obstacle.py`，NOTES.md 第 17 节）。目标位置还没有随机化。
4. Push-T：状态版已完成（`pusht.py`，NOTES.md 第 18 节），调参也做完了（`pusht_tune.py`，第 19 节）。平滑项让动作平滑度追上了小 DP；冷启动成功率超过小 DP（500 回合 × 3 个种子，se_global 62.7% 对 55.6%），但得分仍低（0.914–0.919 对 0.946），差距全部来自分布外状态上的“慢启动”吸引子，18 个训练变体都没能消除。用大 DP 当老师补数据也没有：一轮 DAgger（第 19.8 节）后彻底失败率不变；DART 扰动标注（第 19.9 节）后 NCA 能推广到没见过的卡住状态，彻底失败 8.7% → 7.3%（在波动之内），得分 0.923，剩下的卡在老师自己也出不来的地方（接管检验：老师只能救出 10%，DART 前 68%）。小 DP 补了这两种数据都变差。按结果挑标签（第 19.10 节：学生卡住时，老师、只用示范的小 DP 和 NCA 等各接手几次，只留脱困的那段动作当标签）之后，NCA 彻底失败 3.4%、得分 0.963、成功率 77.5%，3 个种子的得分都超过小 DP（只用示范 0.946，同样处理 0.956），也超过大 DP（0.952）；吸引子还在，只是卡住的回合少了 60%。再生只有 21–42%，这条线已放弃。再收集一轮（第十轮，第 19.11 节）后 NCA 彻底失败 2.7%、得分 0.970、成功率 77.9%，但同样处理的小 DP 进步更大（1.9%、0.973）。大样本对比（每个模型 24000 个新回合，逐回合配对）确认：同样的数据上两者得分持平（0.964 对 0.965），NCA 成功率高 9.2 个百分点，小 DP 彻底失败少 0.45 个点（3 个种子都少），多出来的全是 NCA 卡住的回合。从噪声出发长（第十一轮，第 19.12 节）没有消除吸引子：卡住的状态上从噪声长 32 步，计划第 8 步也缩回 8 像素，彻底失败 9.3%（se_global 8.7%），成功率反而降到 53.3%；吸引子在更新规则里，不在起点里。对照（第十二轮，第 19.13 节，只用示范，24000 个新回合）：和 NCA 训练目标完全相同的 MLP 远不如 NCA（得分 0.675 对 0.914，彻底失败 32% 对 8.6%），说明 NCA 的结构起了作用，但这个 MLP 没单独调；同一个小 U-Net 改用流匹配，成功率和 NCA 一样（60%），得分 0.923，介于 NCA 和小 DP（0.944）之间，只在 1–2 步时比 DDIM 强。卡住不是 NCA 独有的，流匹配和 MLP 也大多是卡住。只用示范时 NCA 对小 DP 的成功率优势在大样本上只有 3 个点，种子 0 反而低。下一步候选见第 19.14 节第 5 条（查小 DP 为什么得益更多、只针对卡住、更多训练种子、查为什么 DDIM 卡得最少、拆开成功率提高的来源、图像观测）；MLP 对照决定不再单独调。
5. Push-T 图像版（进入 VLA 前的最后一步）：已完成第一轮（`pusht_image.py`，NOTES.md 第 20 节）。观测换成两帧 96×96 图像 + 推杆位置，ResNet-18 编码器和规划器一起端到端训练，超参照搬状态版，只用示范，3 个种子，每个模型 24000 个新回合和状态版逐回合配对。NCA 掉得最多：得分 0.914 → 0.862、成功率 60.3% → 36.4%；小 DP 0.944 → 0.926、57.3% → 50.5%；流匹配 0.923 → 0.909、60.1% → 47.8%。图像版里 NCA 比小 DP 低 0.064、成功率低 14 个点（3 个种子都是），丢在“中间”结局（推到附近没对上，17%）。线性探针显示 NCA 的编码器读块位姿不比小 DP 的差；状态版上加位姿误差，三个规划器一样敏感，图像版 NCA 相当于加约 4 像素 / 度的误差，小 DP 约 2。下一步候选见第 20.1 节（交换编码器，分开“读特征”和“编码器泛化”；给 NCA 更宽的观测通道）。
