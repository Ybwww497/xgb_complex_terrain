#!/usr/bin/env bash
# Train XGB on mjlab rough terrain with height scan (robot: MATRiX XGB).
# Extra arguments are passed to mjlab train, e.g.
#   bash locomotion_controller/run_train.sh --agent.max-iterations 5000
set -euo pipefail
cd "$(dirname "$0")/.."  # repo root: .mjlab/ and logs/ live there
PYTHON="${XGB_PYTHON:-.mjlab/.venv/bin/python}"
if [ ! -f locomotion_controller/xgb_ct/assets/manifest.json ]; then
  "$PYTHON" -I locomotion_controller/prepare_assets.py
fi
TASK="${XGB_TASK:-Mjlab-Velocity-Rough-XGB}"  # 新运控：XGB_TASK=Mjlab-Velocity-Lidar-XGB
exec "$PYTHON" locomotion_controller/train.py "$TASK" \
  --env.scene.num-envs 4096 \
  --agent.logger tensorboard \
  "$@"
