#!/bin/bash
cd ~/action-nca
~/venvs/action-nca/bin/python pusht_keepout.py --stage run --tag main --radius 30 --margin 15 --episodes 1000 --batch 500 --jobs 16
~/venvs/action-nca/bin/python pusht_keepout.py --stage summary --tag main --radius 30 --margin 15
