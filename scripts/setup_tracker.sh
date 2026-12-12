#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -d third_party/LoRAT/.git ]]; then
  git clone https://github.com/LitingLin/LoRAT.git third_party/LoRAT
fi
expected=5260744ff0a65207a73289bbda1788c377d23bcc
if [[ -n "$(git -C third_party/LoRAT status --porcelain)" ]]; then
  echo "Existing third_party/LoRAT has local changes; leaving it untouched." >&2; exit 1
fi
git -C third_party/LoRAT checkout "$expected"
if [[ ! -f third_party/LoRAT/consts.yaml ]]; then
  cp third_party/LoRAT/consts.yaml.template third_party/LoRAT/consts.yaml
fi
