#!/bin/bash
# 提前评估已训完的 8 个模型（第三个 NCA 还在 0 号卡上训）：只用 1 号卡；流水线最后只需补第三个 NCA
cd ~/action-nca
exec 8>runs/pusht_image/.img20_early.lock
flock -n 8 || { echo "already running"; exit 1; }
PY=~/venvs/action-nca/bin/python
export PYTHONIOENCODING=utf-8
L=runs/pusht_image
echo "$(date +%H:%M) start"
$PY pusht_image.py --stage final --gpus 1 --eval_jobs 12 > $L/final_early.log 2>&1
echo "$(date +%H:%M) final done"
$PY pusht_image.py --stage big --gpus 1 --eval_jobs 16 > $L/big_early.log 2>&1
echo "$(date +%H:%M) big done"
echo EARLYDONE
