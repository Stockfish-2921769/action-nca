#!/bin/bash
# NOTES.md 第 21.12 节开跑前的核对：
#   1. 默认 --warm_t（50）时瞬移结果和 s1_teleport 逐项相同；
#   2. --stage probe 时真实执行的一支和 s4_eta_m05 逐回合相同（interleave 和 post 各两个方法）；
#   3. --warm_t 20 能跑通。比较由 cmp_s6check.py 做，结果在 runs/irsim/s6_check.txt
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python irsim_nav.py --tag s6_check_teleport --sim teleport --jobs 8 --scenes random2 random4 --seeds 0 1 \
    --methods dp_warm dp_warm10 --fresh > runs/irsim/s6_check_teleport.log 2>&1
python irsim_nav.py --tag s6_check_wt20 --sim teleport --warm_t 20 --jobs 4 --scenes random4 --seeds 0 \
    --methods dp_warm dp_warm10 --guides none post:0.1 --fresh > runs/irsim/s6_check_wt20.log 2>&1
python irsim_nav.py --stage probe --tag s6_check_probe_i --margin 0.05 --jobs 2 --scenes random4 --seeds 0 \
    --methods nca_warm dp_warm10_keep --guides interleave:0.15 --save_episodes --fresh > runs/irsim/s6_check_probe_i.log 2>&1 &
python irsim_nav.py --stage probe --tag s6_check_probe_p --margin 0.05 --jobs 2 --scenes random4 --seeds 0 \
    --methods nca_warm dp_warm --guides post:0.05 --save_episodes --fresh > runs/irsim/s6_check_probe_p.log 2>&1 &
wait
python runs/irsim/cmp_s6check.py > runs/irsim/s6_check.txt 2>&1
echo "退出码 $?" >> runs/irsim/s6_check.txt
