#!/bin/bash
# IR-SIM 实验（NOTES.md 第 21 节），按顺序跑；每步的输出在 runs/irsim/<tag>.log，进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=12
run() {
  tag=$1; shift
  echo "=== $(date "+%F %T") 开始 $tag" >> runs/irsim/progress.log
  python irsim_nav.py --tag $tag --jobs $J "$@" > runs/irsim/$tag.log 2>&1
  echo "=== $(date "+%F %T") 结束 $tag（退出码 $?）" >> runs/irsim/progress.log
}
run sanity --wp_dt 0.2 --a_max inf --v_max 100 --radius 0.01 --batch 500 --scenes random2 --methods nca_warm dp_warm --guides none interleave:0.3
run s1_teleport --sim teleport --scenes left random2 big
run s1_main --scenes left random2 big --save_episodes
run s1_fast --wp_dt 0.2 --scenes left random2 big
run s1_lidar --scenes left random2 big --costs lidar0 lidar5 lidar10 --guides interleave:0.3 post:0.1
run s2_main --scenes moving --costs analytic lidar5
echo "=== $(date "+%F %T") 全部结束" >> runs/irsim/progress.log
