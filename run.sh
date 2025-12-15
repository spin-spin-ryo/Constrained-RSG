#!/bin/bash
# run_exp1.sh - configs/exp1のすべての設定ファイルを順に実行するスクリプト
# nohup bash run.sh > run_exp1_main.log 2>&1 &

# ログディレクトリの作成
LOGDIR="logs/exp1_batch_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOGDIR"

# 設定ファイルのディレクトリ
CONFIG_DIR="configs/exp1"

# 実行状況を記録するファイル
STATUS_FILE="$LOGDIR/execution_status.txt"
echo "Execution started at $(date)" > "$STATUS_FILE"

# すべての.jsonファイルを取得してソート
configs=($(ls "$CONFIG_DIR"/*.json | sort))

total=${#configs[@]}
current=0

echo "Total configs to run: $total"
echo "Logs will be saved to: $LOGDIR"

# 各設定ファイルに対して実行
for config in "${configs[@]}"; do
    current=$((current + 1))
    config_name=$(basename "$config")
    
    echo ""
    echo "[$current/$total] Running: $config_name"
    echo "[$current/$total] Started at $(date): $config_name" >> "$STATUS_FILE"
    
    # ログファイル名
    log_file="$LOGDIR/${config_name%.json}.log"
    
    # uv run main.pyを実行
    uv run main.py "$config" > "$log_file" 2>&1
    exit_code=$?
    
    if [ $exit_code -eq 0 ]; then
        echo "[$current/$total] Completed successfully: $config_name"
        echo "[$current/$total] Completed successfully at $(date): $config_name (exit code: $exit_code)" >> "$STATUS_FILE"
    else
        echo "[$current/$total] Failed with exit code $exit_code: $config_name"
        echo "[$current/$total] Failed at $(date): $config_name (exit code: $exit_code)" >> "$STATUS_FILE"
    fi
done

echo ""
echo "All experiments completed at $(date)"
echo "All experiments completed at $(date)" >> "$STATUS_FILE"
echo "Check logs in: $LOGDIR"