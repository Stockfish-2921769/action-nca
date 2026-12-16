#!/bin/bash
# NOTES.md 第 21.17 节：random4、LiDAR σ = 10 cm 上 interleave 的 η 补到 0.4、0.5（NCA 再生、DP t = 50、DP t = 5；
# DP 只用 10 步、保留 ε；margin 0.25 m）。预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
EXTRA="interleave:0.4 interleave:0.5"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.17 节开始"
# 核对：应和 s8_lid_m05 里 NCA interleave 0.3、种子 0 逐回合相同
python irsim_nav.py --tag s8b_check --margin 0.05 --save_episodes --costs lidar10 --scenes random4 --methods nca_warm \
    --guides interleave:0.3 --seeds 0 --jobs 1 > runs/irsim/s8b_check.log 2>&1 &
P1=$!
# 两个 tag 同时跑，加上核对合计 10 + 5 + 1 = 16 个进程
python irsim_nav.py --tag s8b_lid_m05 --margin 0.05 --save_episodes --costs lidar10 --scenes random4 \
    --methods nca_warm dp_warm10_keep --guides $EXTRA --jobs 10 > runs/irsim/s8b_lid_m05.log 2>&1 &
P2=$!
python irsim_nav.py --tag s8b_lid_wt5_m05 --margin 0.05 --save_episodes --costs lidar10 --warm_t 5 --scenes random4 \
    --methods dp_warm10_keep --guides $EXTRA --jobs 5 > runs/irsim/s8b_lid_wt5_m05.log 2>&1 &
P3=$!
wait $P1
log "s8b_check 结束，退出码 $?"
wait $P2
log "s8b_lid_m05 结束，退出码 $?"
wait $P3
log "s8b_lid_wt5_m05 结束，退出码 $?"
log "第 21.17 节全部结束"
