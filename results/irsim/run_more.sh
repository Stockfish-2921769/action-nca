#!/bin/bash
# NOTES.md 第 21.2 节追加的探索性实验（看过主设置的结果后加的，不是预先登记的）：
# 代价的 margin 加上机器人半径（0.03 + 0.1 m / 5 = 0.05），看 IR-SIM 里多出来的碰撞是不是机器人体积没算进代价。
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until grep -q "全部结束" runs/irsim/progress.log; do sleep 60; done
J=12
run() {
  tag=$1; shift
  echo "=== $(date "+%F %T") 开始 $tag" >> runs/irsim/progress.log
  python irsim_nav.py --tag $tag --jobs $J "$@" > runs/irsim/$tag.log 2>&1
  echo "=== $(date "+%F %T") 结束 $tag（退出码 $?）" >> runs/irsim/progress.log
}
run s1_main_m05 --margin 0.05 --scenes left random2 big --guides interleave:0.3 post:0.1
echo "=== $(date "+%F %T") 追加的全部结束" >> runs/irsim/progress.log
