#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10"'
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r inference/requirements.txt
bash scripts/setup_tracker.sh
echo "Environment installed. Prepare released weights, then run --check-only."
