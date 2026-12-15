#!/bin/bash
# NOTES.md 第 24 节：选 β 的规则改了以后重选（看了选 β 的结果，还没跑 IR-SIM）。补 β = 1e-1，只按基础任务成功率选，
# 重训 CVAE、ACT 的 5 个种子，再做核对和基础任务。原来的选 β 结果和 β = 1e-3 的模型留着（select_prereg.*、b1e-3/）。
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
L=runs/gens/logs
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 24 节重选 β 开始"
cp runs/gens/select/select.md runs/gens/select/select_prereg.md
cp runs/gens/select/select.json runs/gens/select/select_prereg.json
cp runs/gens/base.md runs/gens/base_b1e-3.md
cp runs/gens/base.json runs/gens/base_b1e-3.json
mkdir -p runs/gens/b1e-3
for k in cvae act; do for s in 0 1 2 3 4; do mv runs/gens/${k}_seed$s runs/gens/b1e-3/; done; done
for k in cvae act; do
  python gen_baselines.py --stage train --kind $k --beta 1e-1 --seeds 0 --out runs/gens/select --tag_beta \
      --device cuda:1 > $L/select_${k}_1e-1.log 2>&1 &
done
wait
python gen_baselines.py --stage select > $L/select2.log 2>&1
log "重选 β：$(grep '选 β' $L/select2.log | tr '\n' ' ')"
for k in cvae act; do
  for s in 0 1 2 3 4; do
    python gen_baselines.py --stage train --kind $k --beta auto --seeds $s --device cuda:$((s % 2)) \
        > $L/${k}_seed$s.log 2>&1 &
  done
done
wait
python gen_baselines.py --stage check --seeds 0 > $L/check2.log 2>&1 &
python gen_baselines.py --stage base > $L/base2.log 2>&1 &
wait
log "重选 β 以后训练和核对结束：$(tail -1 $L/check2.log)"
touch $L/reselect_s10.done
