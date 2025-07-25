#!/bin/bash

# --- USAGE ---
# ./run_create_checkpoints.sh [BENCHMARK] [START_TASK_ID] [END_TASK_ID]
#
# EXAMPLE
# nohup ./data_collection/scripts/dispatch/run_create_checkpoints.sh ant_dir 0 49 > data_collection/logs/dispatch/ant_dir.log 2>&1 &
# This will run all 50 Ant-Dir tasks, automatically detecting all available GPUs
# and ensuring no more than 2 jobs run on any single GPU at a time.

# --- 1. SCRIPT ARGUMENTS ---
BENCHMARK=$1
START_TASK=$2
END_TASK=$3

if [ -z "$BENCHMARK" ] || [ -z "$START_TASK" ] || [ -z "$END_TASK" ]; then
    echo "Usage: $0 [BENCHMARK] [START_TASK_ID] [END_TASK_ID]"
    echo 'Example: $0 ant_dir 0 49'
    exit 1
fi

# --- 2. GPU & JOB QUEUE SETUP ---
GPUS=($(nvidia-smi --query-gpu=index --format=csv,noheader))
NUM_GPUS=${#GPUS[@]}
MAX_JOBS_PER_GPU=3

tasks_to_run=()
for (( i=${START_TASK}; i<=${END_TASK}; i++ )); do
    tasks_to_run+=($i)
done
num_tasks_total=${#tasks_to_run[@]}

declare -A gpu_job_count
declare -A running_pids
for gpu_id in "${GPUS[@]}"; do
    gpu_job_count[$gpu_id]=0
done

echo "--- Dispatcher Configuration ---"
echo "Benchmark:       $BENCHMARK"
echo "Tasks to run:    $num_tasks_total (from $START_TASK to $END_TASK)"
echo "Detected GPUs:   ${GPUS[@]} ($NUM_GPUS GPUs)"
echo "Max jobs/GPU:    $MAX_JOBS_PER_GPU"
echo "------------------------------"

# --- 3. GRACEFUL SHUTDOWN (TRAP) ---
cleanup() {
    echo -e "\nCaught signal. Killing all background training jobs..."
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
            echo "Job with PID $pid on GPU $gpu_id_of_finished_job finished. Slot freed."
        fi
    done

    # Try to launch new jobs on available GPU slots
    if [ ${#tasks_to_run[@]} -gt 0 ]; then
        for gpu_id in "${GPUS[@]}"; do
            if [ ${gpu_job_count[$gpu_id]} -lt $MAX_JOBS_PER_GPU ] && [ ${#tasks_to_run[@]} -gt 0 ]; then
                task_id=${tasks_to_run[0]}
                tasks_to_run=("${tasks_to_run[@]:1}")

                log_dir="data_collection/logs/policy_training/${BENCHMARK}/${BENCHMARK}_${task_id}"
                mkdir -p "$log_dir"
                log_file="${log_dir}/${BENCHMARK}_${task_id}_collection_agent_training.log"
                
                echo "Dispatching Task ${task_id} to GPU ${gpu_id}. (${#tasks_to_run[@]} tasks remaining)"
                
                nohup python -u -m data_collection.scripts.checkpoints.create_checkpoints \
                    --benchmark ${BENCHMARK} \
                    --task_id ${task_id} \
                    --gpu ${gpu_id} > "$log_file" 2>&1 &
                
                new_pid=$!
                running_pids[$new_pid]=$gpu_id
                ((gpu_job_count[$gpu_id]++))
            fi
        done
    fi
    
    sleep 10
done

echo "All jobs finished. Dispatcher shutting down."