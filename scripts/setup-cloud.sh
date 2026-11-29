#!/usr/bin/env bash
# Claudeのクラウド環境などのLinuxで、検査とテストを実行できるようにする。
# 記録や学習の常駐はしない。アプリの実行先はWindowsです。
# 使い方: bash scripts/setup-cloud.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Python 3.14が必要。なければuvで用意する
python -m pip install --quiet uv
python -m uv venv --quiet --python 3.14 .venv
export VIRTUAL_ENV="$PWD/.venv"
# GPUがないためCPU版のtorchを入れる。版はpyproject.tomlと同じ
python -m uv pip install --quiet --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m uv pip install --quiet --python .venv/bin/python -e ".[dev]"

.venv/bin/python -m ruff format --check .
.venv/bin/python -m ruff check .
.venv/bin/python -m pytest -p no:cacheprovider
