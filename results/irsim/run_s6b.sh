#!/bin/bash
# NOTES.md 第 21.13 节：DP 热启动加噪到 t = 10（--warm_t 10），配置同第 21.12 节的 t = 20、35（run_s6.sh 的 ②）。
# 预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
WT=10
INTER="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3"
POST="post:0.03 post:0.05 post:0.1"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.13 节开始（t = $WT）"
# 瞬移（同 s6_wt20_teleport）
T=s6_wt${WT}_teleport
python irsim_nav.py --tag $T --sim teleport --warm_t $WT --jobs $J --scenes left random2 big random4 \
    --methods dp_warm dp_warm10 > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
# IR-SIM random4（同 s6_wt20_m05，开着探针）
T=s6_wt${WT}_m05
python irsim_nav.py --stage probe --tag $T --warm_t $WT --margin 0.05 --jobs $J --scenes random4 \
    --methods dp_warm_keep dp_warm10_keep --guides $INTER --save_episodes > runs/irsim/${T}_inter.log 2>&1
log "$T interleave 结束，退出码 $?"
python irsim_nav.py --stage probe --tag $T --warm_t $WT --margin 0.05 --jobs $J --scenes random4 \
    --methods dp_warm dp_warm10 --guides $POST --save_episodes > runs/irsim/${T}_post.log 2>&1
log "$T post 结束，退出码 $?"
python irsim_nav.py --stage probe --tag $T --warm_t $WT --margin 0.05 --scenes random4 --aggregate_only \
    --methods dp_warm dp_warm10 dp_warm_keep dp_warm10_keep --guides $INTER $POST > /dev/null 2>&1
log "第 21.13 节全部结束"
