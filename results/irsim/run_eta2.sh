#!/bin/bash
# NOTES.md 第 21.11 节：random2、left、big 上的 η 扫描（预测在跑之前写进了 NOTES）。每个场景一个 tag。
# 重跑的 150 个已有配置最后和 s1_main_m05、s3_keep_m05 逐项比（cmp_eta2.py）。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
INTER="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3 interleave:0.5 interleave:1"
POST="post:0.03 post:0.05 post:0.1 post:0.2 post:0.3"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.11 节开始：random2、left、big 上的 η 扫描"
for SC in random2 left big; do
    T=s5_eta_m05_$SC
    python irsim_nav.py --tag $T --margin 0.05 --jobs $J --scenes $SC \
        --methods nca_warm dp_warm dp_warm10 dp_warm_keep dp_warm10_keep --guides $INTER \
        --save_episodes > runs/irsim/${T}_inter.log 2>&1
    log "$T interleave 结束，退出码 $?"
    python irsim_nav.py --tag $T --margin 0.05 --jobs $J --scenes $SC \
        --methods nca_warm dp_warm dp_warm10 --guides $POST \
        --save_episodes > runs/irsim/${T}_post.log 2>&1
    log "$T post 结束，退出码 $?"
    # summary.md 写全两种放法（只读 results.json）
    python irsim_nav.py --tag $T --margin 0.05 --scenes $SC --aggregate_only \
        --methods nca_warm dp_warm dp_warm10 dp_warm_keep dp_warm10_keep --guides $INTER $POST > /dev/null 2>&1
done
python runs/irsim/cmp_eta2.py > runs/irsim/s5_verify.txt 2>&1
log "核对结束，退出码 $?（0 = 150 行逐项相同）"
log "第 21.11 节全部结束"
