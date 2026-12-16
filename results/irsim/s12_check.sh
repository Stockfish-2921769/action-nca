#!/bin/bash
# 第 26 节开跑前的核对：只多记录的两种和已有结果逐项相同（瞬移 random4 种子 0；IR-SIM random4 种子 0 interleave 0.15），换入的两种能跑
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python irsim_nav.py --tag s12_check_teleport --sim teleport --scenes random4 --seeds 0     --methods nca_warm_log nca_warm_h0_log nca_warm_swap_same nca_warm_swap_opp --guides none post:0.1 --jobs 8     > runs/irsim/s12_check_teleport.log 2>&1
echo 瞬移核对退出码 $?
python irsim_nav.py --tag s12_check_m05 --margin 0.05 --scenes random4 --seeds 0 --methods nca_warm_log nca_warm_swap_opp     --guides interleave:0.15 --save_episodes --jobs 2 > runs/irsim/s12_check_m05.log 2>&1
echo IR-SIM 核对退出码 $?
