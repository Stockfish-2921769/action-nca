#!/bin/bash
# NOTES.md 第 21.4 节追加的探索（看过 LiDAR 的结果后加的，不是预先登记的）：
# margin 0.05（加上机器人半径）时，LiDAR 噪声下 post 多出来的碰撞是不是余量不够造成的。
# 排在 run_more.sh（s1_main_m05）之后。
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until grep -q "追加的全部结束" runs/irsim/progress.log; do sleep 60; done
J=12
run() {
  tag=$1; shift
  echo "=== $(date "+%F %T") 开始 $tag" >> runs/irsim/progress.log
  python irsim_nav.py --tag $tag --jobs $J "$@" > runs/irsim/$tag.log 2>&1
  echo "=== $(date "+%F %T") 结束 $tag（退出码 $?）" >> runs/irsim/progress.log
}
run s1_lidar_m05 --margin 0.05 --costs lidar5 lidar10 --scenes left random2 big --guides interleave:0.3 post:0.1
echo "=== $(date "+%F %T") 第二批探索结束" >> runs/irsim/progress.log
