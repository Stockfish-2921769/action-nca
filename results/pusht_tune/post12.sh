#!/bin/sh
# 第十二轮（对照，临时）：流匹配（fm_small：小 DP 的 U-Net 和超参，训练目标换成流匹配）和同目标的 MLP（mlp_imle：
# 训练目标和超参同 se_global，生成器换成一次前向的 MLP），都只用示范，种子 0–2。
# 训练 → 500 回合复评（另测 DDIM 和流匹配只采 1、2、4 步）→ 大样本（se_global、小 DP、MLP、流匹配，每个种子
# 8000 个新回合，同样的回合逐回合配对）→ 汇总。在服务器上自动跑，不依赖本地的 ssh 连接
cd ~/action-nca || exit 1
PY=~/venvs/action-nca/bin/python
T=runs/pusht_tune
log() { echo "$(date +%H:%M) $*" >> $T/post12.log; }

log start
# 两张卡各训一种，三个种子一起（都是小模型）
$PY pusht_tune.py --stage train --variants fm_small --seeds 0 1 2 --jobs 3 --gpus 0 >> $T/train_r12.log 2>&1 &
$PY pusht_tune.py --stage train --variants mlp_imle --seeds 0 1 2 --jobs 3 --gpus 1 >> $T/train_r12.log 2>&1 &
wait
log "training done"
flock $T/.lock_final $PY pusht_tune.py --stage final --probe_models dp_small fm_small mlp_imle --seeds 0 1 2 --jobs 16 \
    >> $T/final_r12.log 2>&1
log "final done"
flock $T/.lock_big $PY pusht_tune.py --stage big --probe_models se_global dp_small mlp_imle fm_small --seeds 0 1 2 \
    --big_episodes 8000 --jobs 24 >> $T/big_r12.log 2>&1
log "big done"
$PY pusht_tune.py --stage summary > $T/summary_r12.log 2>&1
log POST12DONE
