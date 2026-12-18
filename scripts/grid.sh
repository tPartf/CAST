#!/usr/bin/env bash
# Each invocation runs one configuration. Use indices 0 through 35 for both models.
set -euo pipefail
index=${1:?Usage: bash scripts/grid.sh INDEX DATA OUTPUT_ROOT}
data=${2:?Missing benchmark directory}
out=${3:?Missing output root}
if ! [[ "$index" =~ ^([0-9]|[12][0-9]|3[0-5])$ ]]; then
    echo "Expected an index between 0 and 35" >&2
    exit 2
fi
models=(Qwen/Qwen3-8B meta-llama/Llama-3.1-8B)
model=${models[index / 18]}
order=$((index % 18 / 3 + 1))
seed=$((42 + index % 3))
shift 3
format=()
if [[ "$model" == Qwen/* ]]; then
    format=(--chat)
fi
python -m cast.run --model "$model" --data "$data" --order "$order" --seed "$seed" \
    --output "$out/${model##*/}/order-$order/seed-$seed" "${format[@]}" "$@"
