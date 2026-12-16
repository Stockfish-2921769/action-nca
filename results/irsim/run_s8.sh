#!/bin/bash
# NOTES.md 第 21.16 节：B 去掉修正的因果检验（--carry plain）；A 少加噪（t = 5）的 DP 在移动障碍、LiDAR σ = 10 cm、
# left、big、random2 上。margin 0.25 m，DP 只用 10 步。预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
INTER="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3"
POST="post:0.03 post:0.05 post:0.1"
POST5="$POST post:0.2 post:0.3"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
run() {   # run <tag> <日志后缀> <其余参数>
    local T=$1 L=$2
    shift 2
    python irsim_nav.py --tag $T --margin 0.05 --save_episodes "$@" > runs/irsim/${T}_${L}.log 2>&1
    log "$T $L 结束，退出码 $?"
}
agg() {   # agg <tag> <其余参数>：summary.md 按全部方法重新汇总
    local T=$1
    shift
    python irsim_nav.py --tag $T --margin 0.05 --aggregate_only "$@" > /dev/null 2>&1
}
log "第 21.16 节开始"
# 核对：默认的 carry = real 应和 s6_probe_m05 逐回合相同（和第一组一起跑，第一组少用 2 个进程，合计不超过 16 个）
python irsim_nav.py --stage probe --tag s8_check --margin 0.05 --save_episodes --scenes random4 --methods nca_warm \
    --guides interleave:0.15 --seeds 0 --jobs 1 > runs/irsim/s8_check.log 2>&1 &
CHECK=$!
# B：去掉修正（random4，解析代价，开着探针，下一次规划从不引导的那一支接着生成）
run s8_drop_m05 nca --stage probe --carry plain --jobs 13 --scenes random4 --methods nca_warm --guides $INTER $POST
wait $CHECK
log "s8_check 结束，退出码 $?"
run s8_drop_m05 keep --stage probe --carry plain --jobs $J --scenes random4 --methods dp_warm10_keep --guides $INTER
run s8_drop_m05 post --stage probe --carry plain --jobs $J --scenes random4 --methods dp_warm10 --guides $POST
run s8_drop_wt5_m05 keep --stage probe --carry plain --warm_t 5 --jobs $J --scenes random4 --methods dp_warm10_keep --guides $INTER
run s8_drop_wt5_m05 post --stage probe --carry plain --warm_t 5 --jobs $J --scenes random4 --methods dp_warm10 --guides $POST
# A：移动障碍（解析代价）
run s8_mov_m05 nca --jobs $J --scenes moving --methods nca_warm --guides none $INTER $POST
run s8_mov_m05 keep --jobs $J --scenes moving --methods dp_warm10_keep --guides $INTER
run s8_mov_m05 post --jobs $J --scenes moving --methods dp_warm10 --guides none $POST
run s8_mov_wt5_m05 keep --warm_t 5 --jobs $J --scenes moving --methods dp_warm10_keep --guides $INTER
run s8_mov_wt5_m05 post --warm_t 5 --jobs $J --scenes moving --methods dp_warm10 --guides none $POST
# A：random4，LiDAR σ = 10 cm（不引导和解析代价的一样，不重跑）
run s8_lid_m05 nca --costs lidar10 --jobs $J --scenes random4 --methods nca_warm --guides $INTER $POST
run s8_lid_m05 keep --costs lidar10 --jobs $J --scenes random4 --methods dp_warm10_keep --guides $INTER
run s8_lid_m05 post --costs lidar10 --jobs $J --scenes random4 --methods dp_warm10 --guides $POST
run s8_lid_wt5_m05 keep --costs lidar10 --warm_t 5 --jobs $J --scenes random4 --methods dp_warm10_keep --guides $INTER
run s8_lid_wt5_m05 post --costs lidar10 --warm_t 5 --jobs $J --scenes random4 --methods dp_warm10 --guides $POST
# A：left、big、random2，只跑 DP t = 5（NCA 和 DP t = 50 用 s5_eta_m05_*）
run s8_wt5_m05 keep --warm_t 5 --jobs $J --scenes left big random2 --methods dp_warm10_keep --guides $INTER
run s8_wt5_m05 post --warm_t 5 --jobs $J --scenes left big random2 --methods dp_warm10 --guides none $POST5
# summary.md 按全部方法重新汇总
agg s8_drop_m05 --stage probe --carry plain --scenes random4 --methods nca_warm dp_warm10_keep dp_warm10 --guides $INTER $POST
agg s8_drop_wt5_m05 --stage probe --carry plain --warm_t 5 --scenes random4 --methods dp_warm10_keep dp_warm10 --guides $INTER $POST
agg s8_mov_m05 --scenes moving --methods nca_warm dp_warm10_keep dp_warm10 --guides none $INTER $POST
agg s8_mov_wt5_m05 --warm_t 5 --scenes moving --methods dp_warm10_keep dp_warm10 --guides none $INTER $POST
agg s8_lid_m05 --costs lidar10 --scenes random4 --methods nca_warm dp_warm10_keep dp_warm10 --guides $INTER $POST
agg s8_lid_wt5_m05 --costs lidar10 --warm_t 5 --scenes random4 --methods dp_warm10_keep dp_warm10 --guides $INTER $POST
agg s8_wt5_m05 --warm_t 5 --scenes left big random2 --methods dp_warm10_keep dp_warm10 --guides none $INTER $POST5
log "第 21.16 节全部结束"
