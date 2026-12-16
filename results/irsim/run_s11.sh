#!/bin/bash
# NOTES.md 第 25 节：补两组评估（不重训，看过论文初稿的意见后加的）。
# ① DDIM t = 5 在 random4 上不引导；② ACT（β = 1e-2）的 latent 补 η 500、1000、3000（random4、random2）；
# ③ 这三档在 random4、left 上的探针；④ β = 1e-3 的 ACT 在 random4 上补 latent η 300、1000、3000。
# 预测和决定规则在跑之前写进了 NOTES。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
LAT="latent:500 latent:1000 latent:3000"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 25 节开始"
T=s11_wt5_none_m05
python irsim_nav.py --tag $T --warm_t 5 --margin 0.05 --scenes random4 --methods dp_warm10 --guides none \
    --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
for sc in random4 random2; do
  T=s11_act_lat_m05_$sc
  python irsim_nav.py --tag $T --margin 0.05 --scenes $sc --methods act --guides $LAT \
      --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
  log "$T 结束，退出码 $?"
done
T=s11_probe_m05
python irsim_nav.py --stage probe --tag $T --margin 0.05 --scenes random4 left --methods act --guides $LAT \
    --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
T=s11_lat_b1e-3_m05
python irsim_nav.py --tag $T --gen_models runs/gens/b1e-3 --margin 0.05 --scenes random4 --methods act \
    --guides latent:300 latent:1000 latent:3000 --save_episodes --jobs $J > runs/irsim/${T}.log 2>&1
log "$T 结束，退出码 $?"
log "第 25 节全部结束"
