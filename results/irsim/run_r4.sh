#!/bin/bash
# NOTES.md 第 21.8 节：多圆场景 random4（预测在跑之前写进了 NOTES）。结果并进原来的 tag，设置和原来完全相同。
# 每步的输出在 runs/irsim/<tag>_r4.log，进度在 runs/irsim/progress.log
cd ~/action-nca
source ~/venvs/action-nca/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
J=12
run() {
  tag=$1; shift
  echo "=== $(date "+%F %T") 开始 $tag（random4）" >> runs/irsim/progress.log
  python irsim_nav.py --tag $tag --jobs $J "$@" > runs/irsim/${tag}_r4.log 2>&1
  rc=$?
  echo "=== $(date "+%F %T") 结束 $tag（random4，退出码 $rc）" >> runs/irsim/progress.log
}
for t in s1_teleport s1_main s1_fast s1_lidar s1_main_m05 s1_lidar_m05; do
  cp -n runs/irsim/$t/results.json runs/irsim/$t/results.json.bak_1209
done
echo "=== $(date "+%F %T") random4 开始（备份了 6 个 results.json）" >> runs/irsim/progress.log
# 画图和查碰撞用的轨迹（种子 0 前 100 个回合，单进程），和下面的评估同时跑
( python irsim_nav.py --stage paths --tag s1_main_m05 --margin 0.05 --scenes random4 --seeds 0 \
      --guides interleave:0.3 > runs/irsim/paths_r4_m05.log 2>&1
  echo "=== $(date "+%F %T") random4 轨迹（margin 0.05）结束，退出码 $?" >> runs/irsim/progress.log ) &
( python irsim_nav.py --stage paths --tag s1_main --scenes random4 --seeds 0 \
      --guides interleave:0.3 > runs/irsim/paths_r4.log 2>&1
  echo "=== $(date "+%F %T") random4 轨迹（margin 0.03）结束，退出码 $?" >> runs/irsim/progress.log ) &
run s1_main_m05 --margin 0.05 --scenes random4 --guides interleave:0.3 post:0.1 --save_episodes
run s1_main --scenes random4 --save_episodes
run s1_teleport --sim teleport --scenes random4
run s1_lidar_m05 --margin 0.05 --costs lidar5 lidar10 --scenes random4 --guides interleave:0.3 post:0.1
run s1_fast --wp_dt 0.2 --scenes random4
run s1_lidar --scenes random4 --costs lidar0 lidar5 lidar10 --guides interleave:0.3 post:0.1
wait
# summary.md 放回全部四个场景
AG="--aggregate_only --scenes left random2 big random4"
python irsim_nav.py --tag s1_teleport --sim teleport $AG > /dev/null
python irsim_nav.py --tag s1_main $AG > /dev/null
python irsim_nav.py --tag s1_fast --wp_dt 0.2 $AG > /dev/null
python irsim_nav.py --tag s1_lidar $AG --costs lidar0 lidar5 lidar10 --guides interleave:0.3 post:0.1 > /dev/null
python irsim_nav.py --tag s1_main_m05 --margin 0.05 $AG --guides interleave:0.3 post:0.1 > /dev/null
python irsim_nav.py --tag s1_lidar_m05 --margin 0.05 $AG --costs lidar5 lidar10 --guides interleave:0.3 post:0.1 > /dev/null
echo "=== $(date "+%F %T") random4 全部结束" >> runs/irsim/progress.log
