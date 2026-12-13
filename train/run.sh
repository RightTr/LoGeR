#!/usr/bin/env bash
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="${GPUS:-2}" \
  -m train.train --config "${LOGER_CONFIG:-configs/satellite_cross_sah.yaml}" "$@"
