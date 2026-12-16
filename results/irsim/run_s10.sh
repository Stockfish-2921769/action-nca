#!/bin/bash
# NOTES.md 第 24 节：流匹配（热启动 t = 50、10、5）、CVAE、ACT 的 η 扫描，四个场景，IR-SIM，margin 0.25 m、解析代价；
# 瞬移的计划翻转同 s1_teleport。模型在 runs/gens（gen_baselines.py，runs/gens/train_s10.sh、reselect_s10.sh）。
# 预测和决定规则在跑之前写进了 NOTES；流匹配的 t = 10 和 latent 的 η 0.03、0.1 是看了基础任务和核对以后补的（同节）。
# 探针看完扫描再跑（run_s10b.sh）。进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
INTER="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3 interleave:0.5 interleave:1"
POST="post:0.03 post:0.05 post:0.1 post:0.2 post:0.3"
LAT="latent:0.03 latent:0.1 latent:0.3 latent:1 latent:3 latent:10 latent:30 latent:100"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 24 节扫描开始"
# 冒烟：每种方法、每种引导各一次，种子 0、20 个回合（不进结果）
python irsim_nav.py --tag s10_smoke --margin 0.05 --scenes random4 --methods fm_warm10_keep cvae act --seeds 0 \
    --episodes 20 --batch 20 --guides none interleave:0.15 post:0.05 latent:0.1 --jobs 8 > runs/irsim/s10_smoke.log 2>&1
python irsim_nav.py --stage probe --tag s10_smoke_probe --margin 0.05 --scenes random4 --methods fm_warm10_keep cvae act \
    --seeds 0 --episodes 20 --batch 20 --guides interleave:0.15 latent:0.1 --jobs 8 >> runs/irsim/s10_smoke.log 2>&1
log "冒烟结束，退出码 $?"
for sc in random4 random2 left big; do
  python irsim_nav.py --tag s10_gen_m05_$sc --margin 0.05 --scenes $sc --methods fm_warm10_keep cvae act \
      --guides none $INTER $POST $LAT --save_episodes --jobs 15 > runs/irsim/s10_gen_m05_$sc.log 2>&1
  log "s10_gen_m05_$sc 结束，退出码 $?"
  for t in 10 5; do
    python irsim_nav.py --tag s10_fm_wt${t}_m05_$sc --warm_t $t --margin 0.05 --scenes $sc --methods fm_warm10_keep \
        --guides none $INTER $POST --save_episodes --jobs 15 > runs/irsim/s10_fm_wt${t}_m05_$sc.log 2>&1
    log "s10_fm_wt${t}_m05_$sc 结束，退出码 $?"
  done
done
python irsim_nav.py --tag s10_gen_teleport --sim teleport --scenes left random2 big random4 \
    --methods fm_warm10_keep cvae act --guides none interleave:0.3 post:0.1 --jobs 15 > runs/irsim/s10_gen_teleport.log 2>&1
for t in 10 5; do
  python irsim_nav.py --tag s10_fm_wt${t}_teleport --sim teleport --warm_t $t --scenes left random2 big random4 \
      --methods fm_warm10_keep --guides none interleave:0.3 post:0.1 --jobs 15 > runs/irsim/s10_fm_wt${t}_teleport.log 2>&1
done
log "第 24 节扫描全部结束"
