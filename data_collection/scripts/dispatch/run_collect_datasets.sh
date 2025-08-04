#!/bin/bash

# --- USAGE ---
# This script runs the dataset collection process for all tasks within a given benchmark.
# It automatically detects available GPUs and distributes the jobs in parallel.
#
# EXAMPLE (run in a 'tmux' or 'screen' session for long-running jobs):
# nohup ./data_collection/scripts/dispatch/run_collect_datasets.sh ant_dir > data_collection/logs/dispatch/data/collect_datasets_ant_dir.log 2>&1 &

# --- 1. SCRIPT ARGUMENTS & CONFIG VALIDATION ---
BENCHMARK=$1

if [ -z "$BENCHMARK" ]; then
    echo "Usage: $0 [BENCHMARK]"
    echo 'Example: $0 ant_dir'
    exit 1
fi

CONFIG_FILE="data_collection/configs/${BENCHMARK}.csv"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Configuration file not found at ${CONFIG_FILE}"
    exit 1
fi

# Determine the number of tasks by counting lines in the CSV, excluding the header.
NUM_TASKS=$(sed '1d' "$CONFIG_FILE" | wc -l)
if [ "$NUM_TASKS" -eq 0 ]; then
    echo "Warning: No tasks found in ${CONFIG_FILE}. Exiting."
    exit 0
fi
END_TASK=$((NUM_TASKS - 1))

# --- 2. GPU & JOB QUEUE SETUP ---
GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader))
NUM_GPUS=${#GPUS[@]}
if [ "$NUM_GPUS" -eq 0 ]; then
    echo "Error: No GPUs detected by nvidia-smi. Cannot proceed."
    exit 1
fi

# Data collection is moderately GPU-intensive. Adjust if necessary.
MAX_JOBS_PER_GPU=4

tasks_to_run=()
for (( i=0; i<=${END_TASK}; i++ )); do
    tasks_to_run+=($i)
done
num_tasks_total=${#tasks_to_run[@]}

declare -A gpu_job_count
declare -A running_pids
for gpu_id in "${GPUS[@]}"; do
    gpu_job_count[$gpu_id]=0
done

echo "--- Dataset Collection Dispatcher ---"
echo "Benchmark:        $BENCHMARK"
echo "Config file:      $CONFIG_FILE"
echo "Tasks to process: $num_tasks_total (0 to $END_TASK)"
echo "Detected GPUs:    ${GPUS[@]} ($NUM_GPUS GPUs)"
echo "Max jobs/GPU:     $MAX_JOBS_PER_GPU"
echo "-------------------------------------"

# --- 3. GRACEFUL SHUTDOWN (TRAP) ---
cleanup() {
    echo -e "\nCaught signal. Killing all background data collection jobs..."
    if [ ${#running_pids[@]} -ne 0 ]; then
        kill "${!running_pids[@]}" 2>/dev/null
    fi
    echo "Cleanup complete. Exiting."
    exit 1
}
trap cleanup SIGINT SIGTERM

# --- 4. MAIN DISPATCH LOOP ---
while [ ${#tasks_to_run[@]} -gt 0 ] || [ ${#running_pids[@]} -gt 0 ]; do
    # Check for completed jobs to free up GPU slots
    for pid in "${!running_pids[@]}"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            gpu_id_of_finished_job=${running_pids[$pid]}
            ((gpu_job_count[$gpu_id_of_finished_job]--))
            unset running_pids[$pid]
            echo "Collection job with PID $pid on GPU $gpu_id_of_finished_job finished. Slot freed."
        fi
    done

    # Try to launch new jobs on available GPU slots
    if [ ${#tasks_to_run[@]} -gt 0 ]; then
        for gpu_id in "${GPUS[@]}"; do
            if [ ${gpu_job_count[$gpu_id]} -lt $MAX_JOBS_PER_GPU ] && [ ${#tasks_to_run[@]} -gt 0 ]; then
                task_id=${tasks_to_run[0]}
                tasks_to_run=("${tasks_to_run[@]:1}")

                log_dir="data_collection/logs/data/${BENCHMARK}"
                mkdir -p "$log_dir"
                log_file="${log_dir}/collect_${BENCHMARK}_${task_id}.log"

                echo "Dispatching collection for Task ${task_id} to GPU ${gpu_id}. (${#tasks_to_run[@]} tasks remaining)"

                nohup python -u -m data_collection.scripts.data.collect_task_datasets \
                    --benchmark ${BENCHMARK} \
                    --task_id ${task_id} \
                    --gpu ${gpu_id} > "$log_file" 2>&1 &

                new_pid=$!
                running_pids[$new_pid]=$gpu_id
                ((gpu_job_count[$gpu_id]++))
            fi
        done
    fi

    sleep 5
done

echo "All data collection jobs for benchmark '${BENCHMARK}' finished. Dispatcher shutting down."