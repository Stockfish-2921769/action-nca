#!/bin/bash
# NOTES.md 第 26 节：换入隐藏通道（同侧 / 反侧回合的隐藏通道），分开“隐藏通道里的信息”和“状态陌生”。
# ① 瞬移，四个场景 × 三种引导，四种方法（只多记录的原来、清零，换入同侧、反侧）；
# ② IR-SIM random4（margin 0.25 m）：同侧、反侧 × 第 23 节的 8 个引导；③ 只多记录的原来、清零在 interleave 0.15、post 0.05 上（核对用）。
# 预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 26 节开始"
T=s12_swap_teleport
python irsim_nav.py --tag $T --sim teleport --scenes left random2 big random4 \
    --methods nca_warm_log nca_warm_h0_log nca_warm_swap_same nca_warm_swap_opp --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
T=s12_log_m05
python irsim_nav.py --tag $T --margin 0.05 --scenes random4 --methods nca_warm_log nca_warm_h0_log \
    --guides interleave:0.15 post:0.05 --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
T=s12_swap_m05
python irsim_nav.py --tag $T --margin 0.05 --scenes random4 --methods nca_warm_swap_same nca_warm_swap_opp \
    --guides interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3 post:0.03 post:0.05 post:0.1 \
    --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
log "第 26 节全部结束"
