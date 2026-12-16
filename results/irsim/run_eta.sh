#!/bin/bash
# NOTES.md 第 21.10 节：random4 上的 η 扫描（预测在跑之前写进了 NOTES）。
# 重跑的 50 个已有配置最后和 s1_main_m05、s3_keep_m05 逐项比（cmp_eta.py）。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=14
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.10 节开始：η 扫描（interleave）"
python irsim_nav.py --tag s4_eta_m05 --margin 0.05 --jobs $J --scenes random4 \
    --methods nca_warm dp_warm dp_warm10 dp_warm_keep dp_warm10_keep \
    --guides interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3 interleave:0.5 interleave:1 \
    --save_episodes > runs/irsim/s4_eta_m05_inter.log 2>&1
log "s4_eta_m05 interleave 结束，退出码 $?"
python irsim_nav.py --tag s4_eta_m05 --margin 0.05 --jobs $J --scenes random4 \
    --methods nca_warm dp_warm dp_warm10 \
    --guides post:0.03 post:0.05 post:0.1 post:0.2 post:0.3 \
    --save_episodes > runs/irsim/s4_eta_m05_post.log 2>&1
log "s4_eta_m05 post 结束，退出码 $?"
python runs/irsim/cmp_eta.py > runs/irsim/s4_verify.txt 2>&1
log "核对结束，退出码 $?（0 = 50 行逐项相同）"
log "第 21.10 节全部结束"
