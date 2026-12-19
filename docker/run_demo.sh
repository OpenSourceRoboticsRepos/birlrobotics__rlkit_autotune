#!/bin/bash
# Quick plumbing demo: RIG on Visual Push with fixed (Optuna) and auto-tuned hyperparameters,
# all sizes shrunk (--small), 4 RL epochs each. PASS if both runs finish, the evaluation metrics
# are finite, and the auto-tuned run changed its gradient updates / exploration steps online.
set -euo pipefail
OUT=${RLKIT_OUT:-$(mktemp -d)}
EPOCHS=${DEMO_EPOCHS:-4}
EXTRA=()
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || EXTRA=(--cpu)
for v in optuna autotune; do
  echo "[demo] RIG Visual Push, variant=$v, epochs=$EPOCHS ${EXTRA[*]:-}"
  python /opt/rlkit/docker/rig_push_compare.py --variant "$v" --epochs "$EPOCHS" --vae-epochs 20 \
    --small --seed 0 --out "$OUT" "${EXTRA[@]}" > "$OUT/$v.log" 2>&1 || { tail -30 "$OUT/$v.log"; echo "[demo] RESULT: FAIL ($v crashed)"; exit 1; }
done
python /opt/rlkit/docker/summarize.py "$OUT" 2
python - "$OUT" <<'PY'
import math, sys, pandas as pd
out = sys.argv[1]
ok = True
for v in ('optuna', 'autotune'):
    df = pd.read_csv(out + '/%s_s0/progress.csv' % v)
    d = df['evaluation/env_infos/final/puck_distance Mean']
    ok &= bool(len(df) > 0 and all(math.isfinite(x) for x in d))
    if v == 'autotune':
        n = df['Numbers of Gradients Updates']
        ok &= n.nunique() > 1
        print('[demo] autotune N_theta per epoch:', list(n), 'N_e:', list(df['Exploration Steps']))
print('[demo] RESULT: %s' % ('PASS' if ok else 'FAIL'))
PY
