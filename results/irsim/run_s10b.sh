#!/bin/bash
# NOTES.md 第 24 节，扫描跑完以后：探针（各方法在 random4 上最好的 interleave / latent 和 post，random4 和 left），
# ACT 的 latent 在网格边上补一档 η 300（random4、random2），以及探索：β = 1e-3 的 CVAE、ACT 在 random4 上的 latent 扫描。
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 24 节探针开始"
P="--stage probe --margin 0.05 --scenes random4 left --save_episodes --jobs 15"
python irsim_nav.py $P --tag s10_probe_m05 --methods fm_warm10_keep --guides interleave:0.15 post:0.05 > runs/irsim/s10_probe_m05.log 2>&1
python irsim_nav.py $P --tag s10_probe_m05 --methods cvae --guides latent:30 post:0.05 >> runs/irsim/s10_probe_m05.log 2>&1
python irsim_nav.py $P --tag s10_probe_m05 --methods act --guides latent:100 post:0.05 >> runs/irsim/s10_probe_m05.log 2>&1
log "s10_probe_m05 结束，退出码 $?"
python irsim_nav.py $P --tag s10_fm_wt10_probe_m05 --warm_t 10 --methods fm_warm10_keep --guides interleave:0.1 post:0.05 \
    > runs/irsim/s10_fm_wt10_probe_m05.log 2>&1
log "s10_fm_wt10_probe_m05 结束，退出码 $?"
python irsim_nav.py $P --tag s10_fm_wt5_probe_m05 --warm_t 5 --methods fm_warm10_keep --guides interleave:0.05 post:0.03 \
    > runs/irsim/s10_fm_wt5_probe_m05.log 2>&1
log "s10_fm_wt5_probe_m05 结束，退出码 $?"
for sc in random4 random2; do
  python irsim_nav.py --tag s10_gen_m05_$sc --margin 0.05 --scenes $sc --methods act --guides latent:300 --save_episodes \
      --jobs 15 > runs/irsim/s10_gen_m05_${sc}_lat300.log 2>&1
  log "s10_gen_m05_$sc 补 latent 300 结束，退出码 $?"
done
python irsim_nav.py --tag s10_lat_b1e-3_m05 --gen_models runs/gens/b1e-3 --margin 0.05 --scenes random4 --methods cvae act \
    --guides none post:0.05 latent:0.03 latent:0.1 latent:0.3 latent:1 latent:3 latent:10 latent:30 latent:100 \
    --save_episodes --jobs 15 > runs/irsim/s10_lat_b1e-3_m05.log 2>&1
log "s10_lat_b1e-3_m05 结束，退出码 $?"
log "第 24 节探针和补跑全部结束"
# 看过补跑的结果后加的（14:25 手动跑）：ACT 在 random4 上最好的 latent 变成了 η 300，在 random4、left 上补它的探针
python irsim_nav.py $P --tag s10_probe_m05 --methods act --guides latent:300 > runs/irsim/s10_probe_m05_act300.log 2>&1
