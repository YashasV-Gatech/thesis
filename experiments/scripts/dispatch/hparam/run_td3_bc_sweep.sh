#!/bin/bash

# --- USAGE ---
# This script performs a hyperparameter sweep for TD3+BC's 'alpha' parameter.
#
# EXAMPLE (run in 'tmux' or 'screen'):
# nohup ./experiments/scripts/dispatch/hparam/run_td3_bc_sweep.sh > experiments/logs/dispatch/hparam/td3_bc_sweep.log 2>&1 &
# --------------------------------------------------------------------------------

echo "--- Starting TD3+BC Hyperparameter Sweep Dispatcher ---"

# --- 1. SWEEP CONFIGURATION (Updated) ---
# Sweep over all 10 benchmarks for a robust alpha selection.
BENCHMARKS=("ant_dir" "ant_param" "cheetah_vel" "cheetah_param" "hopper_vel" "hopper_param" "humanoid_dir" "humanoid_param" "walker_vel" "walker_param")
TASKS_TO_SWEEP=(40) # Use the first test task for each benchmark
DATASET_QUALITY="mixed" # A realistic, challenging scenario for tuning
ALPHA_VALUES=(0.1 0.4 1.0 2.5 5.0 10.0) # Expanded log-uniform sweep
SEEDS=(0 1 2) # 3 seeds for tuning is standard

# --- 2. GPU & JOB QUEUE SETUP ---
GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader))
NUM_GPUS=${#GPUS[@]}
MAX_JOBS_PER_GPU=3

if [ "$NUM_GPUS" -eq 0 ]; then GPUS=("cpu"); NUM_GPUS=1; MAX_JOBS_PER_GPU=4; fi
declare -A gpu_job_count; for gpu_id in "${GPUS[@]}"; do gpu_job_count[$gpu_id]=0; done

# --- 3. GENERATE ALL JOB COMMANDS (Updated with logging) ---
LOG_DIR="experiments/logs/sweep/td3_bc"
mkdir -p "$LOG_DIR"
job_queue=()
for bench in "${BENCHMARKS[@]}"; do
    for task in "${TASKS_TO_SWEEP[@]}"; do
        for alpha in "${ALPHA_VALUES[@]}"; do
            for seed in "${SEEDS[@]}"; do
                log_file="${LOG_DIR}/b-${bench}_t-${task}_q-${DATASET_QUALITY}_a-${alpha}_s-${seed}.log"
                CMD="python -u -m experiments.baselines.non_meta_rl.td3_bc.train --benchmark ${bench} --task_id ${task} --dataset_quality ${DATASET_QUALITY} --alpha ${alpha} --seed ${seed} > ${log_file} 2>&1"
                job_queue+=("$CMD")
            done
        done
    done
done

# --- 4. DISPATCHER LOGIC ---
total_jobs=${#job_queue[@]}; jobs_done=0; declare -A running_pids
cleanup() { echo -e "\nCaught signal, cleaning up..."; if [ ${#running_pids[@]} -ne 0 ]; then kill "${!running_pids[@]}" 2>/dev/null; fi; exit 1; }
trap cleanup SIGINT SIGTERM

echo "Total sweep jobs: ${total_jobs}"; echo "Detected GPUs: ${GPUS[@]}"; echo "---";

while [ $jobs_done -lt $total_jobs ]; do
    for pid in "${!running_pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            gpu_id=${running_pids[$pid]}; ((gpu_job_count[$gpu_id]--)); unset running_pids[$pid]; ((jobs_done++));
            echo "Job $pid finished. Progress: $jobs_done/$total_jobs."
        fi
    done
    for gpu_id in "${GPUS[@]}"; do
        while [ ${gpu_job_count[$gpu_id]} -lt $MAX_JOBS_PER_GPU ] && [ ${#job_queue[@]} -gt 0 ]; do
            cmd_to_run_and_log=${job_queue[0]}; job_queue=("${job_queue[@]:1}");
            if [ "$gpu_id" != "cpu" ]; then cmd_to_run_and_log="${cmd_to_run_and_log/--seed/--gpu ${gpu_id} --seed}"; fi
            echo "Dispatching job to GPU/CPU ${gpu_id}"
            eval "$cmd_to_run_and_log" &
            new_pid=$!; running_pids[$new_pid]=$gpu_id; ((gpu_job_count[$gpu_id]++))
        done
    done
    sleep 5
done
echo "--- Hyperparameter sweep finished. ---"