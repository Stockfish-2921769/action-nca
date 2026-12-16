#!/bin/bash
# NOTES.md 第 27 节：种子细胞里的 z。① z_probe（z 编码了什么）；② 换不换 z（瞬移四个场景；IR-SIM random4 的 2 × 2：
# 冷启动 / 再生 × 每次新 z / z 固定，再生另有换入同侧 / 反侧的 z）；③ NCA 的 latent（在 z 上推），四个场景。
# 预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=${J:-30}
G8="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3 post:0.03 post:0.05 post:0.1"
LAT="latent:0.3 latent:1 latent:3 latent:10 latent:30 latent:100 latent:300"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 27 节开始"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python z_probe.py > runs/irsim/s13_z_probe.log 2>&1 &
PROBE=$!
T=s13_z_teleport
python irsim_nav.py --tag $T --sim teleport --scenes left random2 big random4 \
    --methods nca_warm_zlog nca_warm_zfresh nca_warm_zsame nca_warm_zopp nca_fresh nca_fixed --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
T=s13_zlog_m05
python irsim_nav.py --tag $T --margin 0.05 --scenes random4 --methods nca_warm_zlog \
    --guides interleave:0.15 post:0.05 --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
T=s13_z_m05
python irsim_nav.py --tag $T --margin 0.05 --scenes random4 \
    --methods nca_warm_zfresh nca_warm_zsame nca_warm_zopp nca_fresh nca_fixed \
    --guides none $G8 --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
for S in random4 random2 left big; do
  T=s13_lat_m05_$S
  python irsim_nav.py --tag $T --margin 0.05 --scenes $S --methods nca_warm nca_fixed \
      --guides none $LAT --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
  log "$T 结束，退出码 $?"
done
wait $PROBE
log "z_probe 结束，退出码 $?"
log "第 27 节全部结束"
