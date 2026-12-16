#!/bin/bash
# 等主结果（tag main）跑完再跑 margin 30 的对照，保持同时最多 16 个进程
cd ~/action-nca
while pgrep -f "pusht_keepout.py --stage run --tag main" > /dev/null || pgrep -f "pusht_keepout.py --stage summary --tag main" > /dev/null; do sleep 30; done
~/venvs/action-nca/bin/python pusht_keepout.py --stage scenes --radius 30 --margin 30 --episodes 1000
~/venvs/action-nca/bin/python pusht_keepout.py --stage run --tag m30 --radius 30 --margin 30 --episodes 1000 --batch 500 --jobs 16
~/venvs/action-nca/bin/python pusht_keepout.py --stage summary --tag m30 --radius 30 --margin 30
