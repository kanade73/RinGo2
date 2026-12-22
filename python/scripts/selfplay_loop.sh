#!/usr/bin/env bash
# 自己対戦 → 学習 → 前の世代との対局 を世代ごとに繰り返す (常に最新の世代で自己対戦する)。
#
# 使い方 (python/ で): scripts/selfplay_loop.sh START_WEIGHTS RUN_NAME [GENERATIONS]
# 出力は runs/RUN_NAME/ に置く。途中で止めても、できているファイルは飛ばして再開する。
# 環境変数で設定を変えられる (括弧内は既定値):
#   GAMES (500)  SIMS (100)  TEMP_MOVES (10)  WORKERS (8)  WINDOW (3)  EPOCHS (3)
#   VAL_GAMES (50)  VALUE_WEIGHT (0.25)  MATCH_GAMES (20)  NOISE (0.25)  ALPHA (0.13)
#   MATCH_RANDOM_MOVES (4)  MATCH_TEMP_MOVES (4)  ARCH (resnet)
# ノイズは自己対戦だけに使う。前の世代との対局は、同じ棋譜の繰り返しを避けるため
# 最初の MATCH_RANDOM_MOVES 手を一様ランダムに打ち (色を入れ替えた2局で共通)、
# 続く MATCH_TEMP_MOVES 手を訪問数に比例して選ぶ。
set -euo pipefail

start=${1:?usage: selfplay_loop.sh START_WEIGHTS RUN_NAME [GENERATIONS]}
run=${2:?usage: selfplay_loop.sh START_WEIGHTS RUN_NAME [GENERATIONS]}
generations=${3:-10}
GAMES=${GAMES:-500}
SIMS=${SIMS:-100}
TEMP_MOVES=${TEMP_MOVES:-10}
WORKERS=${WORKERS:-8}
WINDOW=${WINDOW:-3}
EPOCHS=${EPOCHS:-3}
VAL_GAMES=${VAL_GAMES:-50}
VALUE_WEIGHT=${VALUE_WEIGHT:-0.25}
MATCH_GAMES=${MATCH_GAMES:-20}
MATCH_RANDOM_MOVES=${MATCH_RANDOM_MOVES:-4}
MATCH_TEMP_MOVES=${MATCH_TEMP_MOVES:-4}
ARCH=${ARCH:-resnet}
NOISE=${NOISE:-0.25}
ALPHA=${ALPHA:-0.13}

dir=runs/$run
mkdir -p "$dir"
[ -f "$dir/gen-0.safetensors" ] || cp "$start" "$dir/gen-0.safetensors"

player() { echo "mcts:sims=$SIMS,eval=nn,arch=$ARCH,weights=$1"; }

for ((g = 1; g <= generations; g++)); do
    prev=$dir/gen-$((g - 1)).safetensors
    games=$dir/selfplay-$g.jsonl
    weights=$dir/gen-$g.safetensors
    echo "=== generation $g ==="
    if [ ! -f "$games.done" ]; then
        rm -f "$games"
        uv run ringo selfplay --player "$(player "$prev"),noise=$NOISE,alpha=$ALPHA" --games "$GAMES" --size 9 \
            --seed $((g * 100000)) --temp-moves "$TEMP_MOVES" --workers "$WORKERS" \
            --out "$games" | tail -n 1
        touch "$games.done"
    fi
    if [ ! -f "$weights" ]; then
        data=$dir/train-$g.jsonl
        first=$((g - WINDOW + 1 > 1 ? g - WINDOW + 1 : 1))
        : > "$data"
        for ((k = first; k <= g; k++)); do cat "$dir/selfplay-$k.jsonl" >> "$data"; done
        uv run ringo train --data "$data" --out "$weights" --init "$prev" --arch "$ARCH" \
            --epochs "$EPOCHS" --val-games "$VAL_GAMES" --value-weight "$VALUE_WEIGHT" \
            --seed "$g" | tee "$dir/train-$g.log"
        rm -f "$data"
    fi
    if [ "$MATCH_GAMES" -gt 0 ] && [ ! -f "$dir/match-$g.log" ]; then
        uv run ringo match --a "$(player "$weights")" --b "$(player "$prev")" \
            --games "$MATCH_GAMES" --size 9 --seed "$g" \
            --random-moves "$MATCH_RANDOM_MOVES" --temp-moves "$MATCH_TEMP_MOVES" > "$dir/match-$g.log.tmp"
        mv "$dir/match-$g.log.tmp" "$dir/match-$g.log"
        grep -E "wins|distinct" "$dir/match-$g.log"
    fi
done
