#!/bin/bash
# NOTES.md 第 24 节：训练流匹配（5 个种子）；CVAE、ACT 先在种子 0 上选 β（各 4 个），再训练 5 个种子；最后是基础任务和核对。
# 预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=runs/gens/logs
mkdir -p $L
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 24 节训练开始"
# 流匹配：网络和超参同小 DP（multi_seed.py 的 SMALL_DP），GPU 0
for s in 0 1 2 3 4; do
  python diffusion_baseline.py --method flow --train_only --device cuda:0 --seed $s --out runs/gens/fm_seed$s \
      --dims 8 16 32 --kernel 3 --t_dim 16 --groups 2 --lr 2e-3 > $L/fm_seed$s.log 2>&1 &
done
# 选 β：种子 0，GPU 1
for k in cvae act; do
  for b in 1e-5 1e-4 1e-3 1e-2; do
    python gen_baselines.py --stage train --kind $k --beta $b --seeds 0 --out runs/gens/select --tag_beta \
        --device cuda:1 > $L/select_${k}_$b.log 2>&1 &
  done
done
wait
log "流匹配和选 β 的模型训完"
python gen_baselines.py --stage select > $L/select.log 2>&1
log "选 β：$(grep '选 β' $L/select.log | tr '\n' ' ')"
for k in cvae act; do
  for s in 0 1 2 3 4; do
    python gen_baselines.py --stage train --kind $k --beta auto --seeds $s --device cuda:$((s % 2)) \
        > $L/${k}_seed$s.log 2>&1 &
  done
done
wait
log "CVAE、ACT 训完"
python gen_baselines.py --stage check --seeds 0 > $L/check.log 2>&1 &
python gen_baselines.py --stage base > $L/base.log 2>&1 &
wait
log "第 24 节训练和核对结束：$(tail -1 $L/check.log)"
touch $L/train_s10.done
