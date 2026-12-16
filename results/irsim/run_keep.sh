#!/bin/bash
# NOTES.md 第 21.9 节：DP 的 interleave 不重算 ε 的对照（预测在跑之前写进了 NOTES）。
# 先核对默认实现（重算 ε）的结果和原来逐项相同，不同就停下。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=14
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.9 节开始：核对默认实现"
python irsim_nav.py --tag s3_verify_teleport --sim teleport --jobs $J --scenes random2 random4 \
    --methods dp_warm dp_warm10 --guides interleave:0.3 post:0.1 --fresh > runs/irsim/s3_verify_teleport.log 2>&1
python irsim_nav.py --tag s3_verify_m05 --margin 0.05 --jobs $J --scenes random4 --seeds 0 \
    --methods dp_warm dp_warm10 --guides interleave:0.3 post:0.1 --save_episodes --fresh > runs/irsim/s3_verify_m05.log 2>&1
python runs/irsim/cmp_verify.py > runs/irsim/s3_verify.txt 2>&1
rc=$?
log "核对结束，退出码 $rc（0 = 逐项相同）"
if [ $rc -ne 0 ]; then log "核对没通过，停下"; exit 1; fi
( python irsim_nav.py --stage paths --tag s3_keep_m05 --margin 0.05 --scenes random4 --seeds 0 \
      --methods dp_warm_keep dp_warm10_keep --guides interleave:0.1 interleave:0.3 > runs/irsim/paths_s3_keep_m05.log 2>&1
  log "保留 ε 的轨迹结束，退出码 $?" ) &
python irsim_nav.py --tag s3_keep_teleport --sim teleport --jobs $J --scenes left big random2 random4 \
    --methods dp_warm_keep dp_warm10_keep --guides interleave:0.1 interleave:0.3 > runs/irsim/s3_keep_teleport.log 2>&1
log "s3_keep_teleport 结束，退出码 $?"
python irsim_nav.py --tag s3_keep_m05 --margin 0.05 --jobs $J --scenes left big random2 random4 \
    --methods dp_warm_keep dp_warm10_keep --guides interleave:0.1 interleave:0.3 --save_episodes > runs/irsim/s3_keep_m05.log 2>&1
log "s3_keep_m05 结束，退出码 $?"
wait
log "第 21.9 节全部结束"
