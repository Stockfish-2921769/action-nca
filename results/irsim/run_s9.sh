#!/bin/bash
# NOTES.md 第 23 节：再生前把隐藏通道清零（nca_warm_h0），只带动作通道。IR-SIM random4（η 网格）和 left（两个最好的配置），
# margin 0.25 m、解析代价、开着探针；瞬移的计划翻转同 s1_teleport。预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
INTER="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3"
POST="post:0.03 post:0.05 post:0.1"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 23 节开始"
# 核对：默认的 nca_warm 应和 s6_probe_m05（探针）逐回合相同、和 s1_teleport（瞬移）逐项相同（random4，种子 0）
python irsim_nav.py --stage probe --tag s9_check --margin 0.05 --save_episodes --scenes random4 --methods nca_warm \
    --guides interleave:0.15 --seeds 0 --jobs 1 > runs/irsim/s9_check.log 2>&1 &
P1=$!
python irsim_nav.py --tag s9_check_teleport --sim teleport --scenes random4 --methods nca_warm --seeds 0 --jobs 1 \
    > runs/irsim/s9_check_teleport.log 2>&1 &
P2=$!
# random4 的 η 网格（14 个进程，加上两个核对合计 16 个）
python irsim_nav.py --stage probe --tag s9_h0_m05 --margin 0.05 --save_episodes --scenes random4 --methods nca_warm_h0 \
    --guides $INTER $POST --jobs 14 > runs/irsim/s9_h0_m05_r4.log 2>&1
log "s9_h0_m05 random4 结束，退出码 $?"
wait $P1
log "s9_check 结束，退出码 $?"
wait $P2
log "s9_check_teleport 结束，退出码 $?"
# left 的两个配置（10 个进程）和瞬移（5 个进程）同时跑
python irsim_nav.py --stage probe --tag s9_h0_m05 --margin 0.05 --save_episodes --scenes left --methods nca_warm_h0 \
    --guides interleave:0.15 post:0.05 --jobs 10 > runs/irsim/s9_h0_m05_left.log 2>&1 &
P3=$!
python irsim_nav.py --tag s9_h0_teleport --sim teleport --scenes left random2 big random4 --methods nca_warm_h0 \
    --jobs 5 > runs/irsim/s9_h0_teleport.log 2>&1
log "s9_h0_teleport 结束，退出码 $?"
wait $P3
log "s9_h0_m05 left 结束，退出码 $?"
# summary.md 按两个场景重新汇总
python irsim_nav.py --stage probe --tag s9_h0_m05 --margin 0.05 --aggregate_only --scenes random4 left \
    --methods nca_warm_h0 --guides $INTER $POST > /dev/null 2>&1
log "第 23 节全部结束"
