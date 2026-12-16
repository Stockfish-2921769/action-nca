#!/bin/bash
# NOTES.md 第 21.15 节：post 加大 margin 的对照（margin 0.35、0.45 m，解析代价和 LiDAR σ = 10 cm），其余同 s1_main_m05、s1_lidar_m05。
# 预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
COMMON="--costs analytic lidar10 --methods nca_warm dp_warm dp_warm10 --save_episodes --jobs $J"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.15 节开始（post 加大 margin）"
# 先跑主比较（left、random2、big）：post 在 0.45、0.35 m，再跑 interleave 在 0.35 m
python irsim_nav.py --tag s7_m09 --margin 0.09 --scenes left random2 big --guides post:0.1 $COMMON > runs/irsim/s7_m09_main.log 2>&1
log "s7_m09 post（left、random2、big）结束，退出码 $?"
python irsim_nav.py --tag s7_m07 --margin 0.07 --scenes left random2 big --guides post:0.1 $COMMON > runs/irsim/s7_m07_post.log 2>&1
log "s7_m07 post（left、random2、big）结束，退出码 $?"
python irsim_nav.py --tag s7_m07 --margin 0.07 --scenes left random2 big --guides interleave:0.3 $COMMON > runs/irsim/s7_m07_inter.log 2>&1
log "s7_m07 interleave（left、random2、big）结束，退出码 $?"
# random4（缝窄，另报）
python irsim_nav.py --tag s7_m09 --margin 0.09 --scenes random4 --guides post:0.1 $COMMON > runs/irsim/s7_m09_r4.log 2>&1
log "s7_m09 random4 结束，退出码 $?"
python irsim_nav.py --tag s7_m07 --margin 0.07 --scenes random4 --guides interleave:0.3 post:0.1 $COMMON > runs/irsim/s7_m07_r4.log 2>&1
log "s7_m07 random4 结束，退出码 $?"
# summary.md 按全部场景重新汇总
python irsim_nav.py --tag s7_m09 --margin 0.09 --scenes left random2 big random4 --aggregate_only > /dev/null 2>&1
python irsim_nav.py --tag s7_m07 --margin 0.07 --scenes left random2 big random4 --aggregate_only > /dev/null 2>&1
log "第 21.15 节全部结束"
