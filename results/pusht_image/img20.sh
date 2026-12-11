#!/bin/bash
# 第 20 节：图像版训练（3 个变体 × 种子 0–2，按显存排队）→ 500 个测试回合 → 大样本（每个种子 8000 回合）
cd ~/action-nca
exec 9>runs/pusht_image/.img20.lock
flock -n 9 || { echo "already running"; exit 1; }
PY=~/venvs/action-nca/bin/python
export PYTHONIOENCODING=utf-8
L=runs/pusht_image
echo "$(date +%H:%M) start"
$PY pusht_image.py --stage train > $L/train.log 2>&1
echo "$(date +%H:%M) training done"
$PY pusht_image.py --stage final > $L/final.log 2>&1
echo "$(date +%H:%M) final done"
$PY pusht_image.py --stage big > $L/big.log 2>&1
echo "$(date +%H:%M) big done"
echo IMG20DONE
