# checkpoints：服务器 runs/ 里全部模型的备份

2026-12-16 从服务器的 `~/action-nca/runs/` 备份。凡是直接含模型文件（`.pt`）的目录，都把目录里的文件整个拷过来：共 173 个目录、519 个文件，约 525 MB。其中模型文件 202 个，其余是同目录的 `metrics.json`、`log.txt`、`train.json`、`train_log.txt`、`results.png`。

路径和 `runs/` 一一对应：`checkpoints/<路径>` 就是服务器上的 `runs/<路径>`。脚本都按 `runs/` 读模型，用的时候先核对，再拷回 `runs/`（在仓库根目录下运行）：

```bash
(cd checkpoints && md5sum -c --quiet MD5SUMS) && echo OK
mkdir -p runs && for d in checkpoints/*/; do cp -r "$d" runs/; done
```

`MD5SUMS` 是服务器上原文件的 md5，路径相对本目录。

| 目录 | 模型 | NOTES |
|---|---|---|
| `precision/` | 隐变量 NCA（`nca_latent.pt`）和确定性 NCA（`nca_det.pt`），精度损失权重 0、1、3 × 种子 0–4。`guidance.py` 读这里的模型，`novel_obstacle.py`、`irsim_nav.py` 用 `w1_seed<s>` | 第 12 节；第 13–16、21–26 节 |
| `novel/` | 小 DP（`dp_policy.pt`），种子 0–4。`novel_obstacle.py`、`irsim_nav.py` 用 | 第 14 节；第 21–26 节 |
| `gens/` | CVAE、ACT（`gen.pt`）和流匹配（`fm_seed<s>/dp_policy.pt`），种子 0–4。`b1e-3/` 是 β = 1e-3 的 CVAE、ACT；`select/` 是在种子 0 上选 β 时训的模型。`irsim_nav.py` 用 | 第 24–25 节 |
| `push/` | 推动训练后的 NCA，种子 0–4 | 第 15 节 |
| `random/` | 障碍随机化：NCA、DP × 看见 / 看不见障碍 × 种子 0–4 | 第 17 节 |
| `pusht/` | Push-T 状态版：NCA、大 DP、小 DP × 种子 0–2 | 第 18 节 |
| `pusht_tune/` | Push-T 调参的各个变体；DAgger、DART、按结果挑标签之后的 NCA 和小 DP；流匹配和同目标 MLP 的对照 | 第 19 节 |
| `pusht_image/` | Push-T 图像版：NCA、小 DP、流匹配 × 种子 0–2（`enc.pt` 是图像编码器，每个约 45 MB） | 第 20 节 |
| `smoke_dart/` | DART 的冒烟测试 | 第 19.9 节 |
| `diag_collision/` | 第 12 节诊断碰撞时用的隐变量 NCA | 第 12 节 |

只在服务器上、没有备份到这里的：图像缓存 `runs/pusht_image/img_u8.npy`（709 MB，能从数据集重新生成），DAgger、DART 和按结果挑标签的补充数据，各实验逐回合的原始结果（汇总在 `results/`），数据集 `data/`（公开能下载）。
