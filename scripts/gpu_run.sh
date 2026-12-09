#!/usr/bin/env bash
# Forge GPU benchmark, end to end, on one rented GPU (e.g. a RunPod RTX 4090 with the PyTorch template).
#   bash gpu_run.sh <usd_per_hour>          e.g. bash gpu_run.sh 0.34
# Uses the REAL Qwen/Qwen2.5-0.5B weights from Hugging Face. Stops at the first error.
# Results: forge/results/gpu/*.json and ~/forge-gpu-results.zip (results + server logs).
set -euo pipefail
RATE="${1:?usage: bash gpu_run.sh <usd_per_hour>}"
cd ~
[ -d forge ] || git clone -q https://github.com/parveen06naresh/forge.git
cd forge && git pull -q origin main
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
pip install -q -r requirements.txt huggingface_hub
python -c "import torch; assert torch.cuda.is_available(), 'CUDA GPU not visible to PyTorch'; print('GPU:', torch.cuda.get_device_name(0), 'torch', torch.__version__)"
python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen2.5-0.5B', local_dir='models/qwen2.5-0.5b-real')"
M=models/qwen2.5-0.5b-real
O=results/gpu
mkdir -p "$O" results/logs
python -m pytest -q 2>&1 | tail -2 | tee "$O/tests.txt"
python -m benchmarks.verify_device --model $M --devices cpu cuda --out $O/verify_device.json
python -m benchmarks.bench throughput --model $M --device cuda --servers forge forge-eager naive --usd-per-hour "$RATE" --out $O/throughput.json
python -m benchmarks.bench slo --model $M --device cuda --rate 0.5 1.0 2.0 4.0 8.0 --usd-per-hour "$RATE" --out $O/slo.json
python -m benchmarks.compiler_bench --model $M --device cuda --out $O/compiler.json
python -m benchmarks.compiler_bench --model $M --device cuda --dtype bfloat16 --out $O/compiler_bf16.json
python -m benchmarks.bench router --small models/forge-s --large models/forge-l --router results/router_policy.json --usd-per-hour "$RATE" --out $O/router_bench.json
nvidia-smi --query-gpu=name --format=csv,noheader > "$O/gpu.txt"
python -m benchmarks.report --results "$O" | tee "$O/report.md"
cd ~ && rm -f forge-gpu-results.zip && python -m zipfile -c forge-gpu-results.zip forge/results/gpu forge/results/logs
echo "DONE: download ~/forge-gpu-results.zip, then terminate the pod."
