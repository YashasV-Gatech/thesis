#!/bin/bash

# --- USAGE ---
# This script runs the final TD3+BC experiments using the best hyperparameter.
# It supports splitting work across multiple machines via task ranges.
#
# EXAMPLE (run on 3 machines for tasks 40-49):
# Machine 1: nohup ./.../run_td3_bc_eval.sh 40 42 > .../eval_40-42.log 2>&1 &
# Machine 2: nohup ./.../run_td3_bc_eval.sh 43 46 > .../eval_43-46.log 2>&1 &
# Machine 3: nohup ./.../run_td3_bc_eval.sh 47 49 > .../eval_47-49.log 2>&1 &
# ---------------------------------------------------------------------------------

# --- 1. FINAL CONFIGURATION (Updated) ---
START_TASK=$1
END_TASK=$2

if [ -z "$START_TASK" ] || [ -z "$END_TASK" ]; then
    echo "Usage: $0 [START_TASK_ID] [END_TASK_ID]"
    echo "Example: $0 40 49"
    exit 1
fi

echo "--- Starting FINAL TD3+BC Experiment Dispatcher for Tasks ${START_TASK}-${END_TASK} ---"

# !!! IMPORTANT !!! UPDATE THIS from the analysis script output.
BEST_ALPHA=2.5

BENCHMARKS=("ant_dir" "ant_param" "cheetah_vel" "cheetah_param" "hopper_vel" "hopper_param" "humanoid_dir" "humanoid_param" "walker_vel" "walker_param")
TEST_TASKS=($(seq ${START_TASK} ${END_TASK}))
DATASET_QUALITIES=("low" "medium" "high" "expert" "mixed")
SEEDS=(10 11 12 13 14) # Disjoint from tuning seeds

# --- 2. GPU & JOB QUEUE SETUP ---
GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader))
NUM_GPUS=${#GPUS[@]}
MAX_JOBS_PER_GPU=3

if [ "$NUM_GPUS" -eq 0 ]; then GPUS=("cpu"); NUM_GPUS=1; MAX_JOBS_PER_GPU=4; fi
declare -A gpu_job_count; for gpu_id in "${GPUS[@]}"; do gpu_job_count[$gpu_id]=0; done

# --- 3. GENERATE JOB COMMANDS for this machine's task range ---
LOG_DIR="experiments/logs/eval/td3_bc"
mkdir -p "$LOG_DIR"
job_queue=()
for bench in "${BENCHMARKS[@]}"; do
    for task in "${TEST_TASKS[@]}"; do
        for quality in "${DATASET_QUALITIES[@]}"; do
            for seed in "${SEEDS[@]}"; do
                log_file="${LOG_DIR}/b-${bench}_t-${task}_q-${quality}_a-${BEST_ALPHA}_s-${seed}.log"
                CMD="python -u -m experiments.baselines.non_meta_rl.td3_bc.train --benchmark ${bench} --task_id ${task} --dataset_quality ${quality} --alpha ${BEST_ALPHA} --seed ${seed} > ${log_file} 2>&1"
                job_queue+=("$CMD")
            done
        done
    done
done

# --- 4. DISPATCHER LOGIC (Same as sweep) ---
total_jobs=${#job_queue[@]}; jobs_done=0; declare -A running_pids
cleanup() { echo -e "\nCaught signal, cleaning up..."; if [ ${#running_pids[@]} -ne 0 ]; then kill "${!running_pids[@]}" 2>/dev/null; fi; exit 1; }
trap cleanup SIGINT SIGTERM

echo "Best Alpha: ${BEST_ALPHA}"; echo "Total jobs for this node: ${total_jobs}"; echo "---";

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
echo "--- All final TD3+BC experiments for this node finished. ---"