#!/bin/bash
# NOTES.md 第 21.12 节：① 修正能留多久（--stage probe），② DP 热启动少加噪（--warm_t 20、35）。
# 预测在跑之前写进了 NOTES。探针那一组的真实执行最后和 s4_eta_m05、s5_eta_m05_left 逐回合比（cmp_s6.py）。
# 进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=15
INTER="interleave:0.05 interleave:0.1 interleave:0.15 interleave:0.2 interleave:0.3"
POST="post:0.03 post:0.05 post:0.1"
log() { echo "=== $(date "+%F %T") $*" >> runs/irsim/progress.log; }
log "第 21.12 节开始"
# ② 瞬移（几分钟）
for WT in 20 35; do
    T=s6_wt${WT}_teleport
    python irsim_nav.py --tag $T --sim teleport --warm_t $WT --jobs $J --scenes left random2 big random4 \
        --methods dp_warm dp_warm10 > runs/irsim/${T}.log 2>&1
    log "$T 结束，退出码 $?"
done
# ① t = 50 的探针（random4、left；每种方法在 random4 上最好的 η）
T=s6_probe_m05
python irsim_nav.py --stage probe --tag $T --margin 0.05 --jobs $J --scenes random4 left \
    --methods nca_warm dp_warm_keep dp_warm10_keep --guides interleave:0.15 --save_episodes > runs/irsim/${T}_inter.log 2>&1
log "$T interleave 结束，退出码 $?"
python irsim_nav.py --stage probe --tag $T --margin 0.05 --jobs $J --scenes random4 left \
    --methods nca_warm dp_warm dp_warm10 --guides post:0.05 --save_episodes > runs/irsim/${T}_post.log 2>&1
log "$T post 结束，退出码 $?"
python irsim_nav.py --stage probe --tag $T --margin 0.05 --scenes random4 left --aggregate_only \
    --methods nca_warm dp_warm dp_warm10 dp_warm_keep dp_warm10_keep --guides interleave:0.15 post:0.05 > /dev/null 2>&1
python runs/irsim/cmp_s6.py > runs/irsim/s6_verify.txt 2>&1
log "探针的核对结束，退出码 $?（0 = 真实执行和 s4_eta_m05、s5_eta_m05_left 逐回合相同）"
# ② IR-SIM（random4，同时量 r）
for WT in 20 35; do
    T=s6_wt${WT}_m05
    python irsim_nav.py --stage probe --tag $T --warm_t $WT --margin 0.05 --jobs $J --scenes random4 \
        --methods dp_warm_keep dp_warm10_keep --guides $INTER --save_episodes > runs/irsim/${T}_inter.log 2>&1
    log "$T interleave 结束，退出码 $?"
    python irsim_nav.py --stage probe --tag $T --warm_t $WT --margin 0.05 --jobs $J --scenes random4 \
        --methods dp_warm dp_warm10 --guides $POST --save_episodes > runs/irsim/${T}_post.log 2>&1
    log "$T post 结束，退出码 $?"
    python irsim_nav.py --stage probe --tag $T --warm_t $WT --margin 0.05 --scenes random4 --aggregate_only \
        --methods dp_warm dp_warm10 dp_warm_keep dp_warm10_keep --guides $INTER $POST > /dev/null 2>&1
done
log "第 21.12 节全部结束"
