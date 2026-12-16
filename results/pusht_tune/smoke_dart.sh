#!/bin/sh
# DART 的冒烟测试（临时）：种子 0 收 6 个回合，NCA / 小 DP 各训练 30 轮（--scale_iters 1），再跑 dagger_fit 的两部分。
# 结束时（不管成败）把测试文件挪到 runs/smoke_dart/，不留在 runs/pusht_tune/ 里（否则正式的 --stage dart 会跳过种子 0）
cd ~/action-nca || exit 1
PY=~/venvs/action-nca/bin/python
T=runs/pusht_tune
cleanup() {
  rm -f $T/se_global_dart_seed0 $T/dp_small_dart_seed0
  [ -f $T/dart/dp_seed0.npz ] && mv $T/dart/dp_seed0.npz runs/smoke_dart/
  [ -f $T/dart.json ] && mv $T/dart.json $T/dart.md runs/smoke_dart/
  rmdir $T/dart 2>/dev/null
  true
}
trap cleanup EXIT
set -e
md5sum pusht.py pusht_tune.py
rm -rf runs/smoke_dart && mkdir -p runs/smoke_dart
# 用 spawn 的进程池要能从文件导入主模块，所以写成文件再跑（不能用 python - <<EOF）
cat > runs/smoke_dart/a.py <<'EOF'
import argparse
import sys
import numpy as np
sys.path.insert(0, ".")
import pusht_tune as T
if __name__ == "__main__":
    T.stage_dart(argparse.Namespace(seeds=[0], dart_episodes=6, jobs=1))
    d = np.load("runs/pusht_tune/dart/dp_seed0.npz")
    print({k: d[k].shape for k in d.files}, "Y", float(d["Y"].min()), float(d["Y"].max()), "O", float(d["O"].min()), float(d["O"].max()))
    print("t", d["t"][:6].tolist(), "sigma", sorted(set(d["sigma"].tolist())), "slow", sorted(set(d["slow"].tolist())), "far", int(d["far"].sum()))
    ag, y0, y7 = (d["O"][:, :2] + 1) * 256, (d["Y"][:, 0] + 1) * 256, (d["Y"][:, 7] + 1) * 256
    print("label step 1 / 8 from pusher, median px", float(np.median(np.linalg.norm(y0 - ag, axis=1))),
          float(np.median(np.linalg.norm(y7 - ag, axis=1))))
EOF
cat > runs/smoke_dart/b.py <<'EOF'
import sys
sys.path.insert(0, ".")
import pusht_tune as T
if __name__ == "__main__":
    for st in ("se_global", "dp_small"):
        m, s, out = T.dagger_fit_one((st, 0, 2, 50, "_dart"))
        print("fit", st, {k: (v["n"], round(v["label8"]), {x: round(v[x]["d8"]) for x in ("before", "after", "teacher")}) for k, v in out.items()})
    print("cover", T.stall_cover_one(("se_global_dart", "se_global", 0, 8, "_dart")))
    print("cover", T.stall_cover_one(("dp_small_dart", "dp_small", 0, 8, "_dart")))
EOF
$PY runs/smoke_dart/a.py
cat $T/dart.md
$PY pusht.py --job nca --seed 0 --out runs/smoke_dart/nca --device cuda:0 --nca_iters 30 --log_every 10 --episodes 2 \
    --smooth_weight 1 --nca_ema 0.999 --nca_global 1 --extra "runs/pusht_tune/dart/dp_seed{seed}.npz" --scale_iters 1 2>&1 | grep -E "scale_iters|trained|fresh"
$PY pusht.py --job dp --seed 0 --out runs/smoke_dart/dp --device cuda:0 --dp_iters 30 --log_every 10 --episodes 2 \
    --dp_dims 12 24 48 --dp_kernel 3 --dp_t_dim 32 --dp_groups 4 --extra "runs/pusht_tune/dart/dp_seed{seed}.npz" --scale_iters 1 2>&1 | grep -E "scale_iters|trained|fresh"
grep -oE '"n_(samples|extra)": [0-9]+|"(nca|dp)_iters": [0-9]+' runs/smoke_dart/nca/metrics.json runs/smoke_dart/dp/metrics.json
ln -s ../smoke_dart/nca $T/se_global_dart_seed0
ln -s ../smoke_dart/dp $T/dp_small_dart_seed0
$PY runs/smoke_dart/b.py
echo SMOKEDONE
