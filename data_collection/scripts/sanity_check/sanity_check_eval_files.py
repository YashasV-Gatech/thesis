import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Import env_map to dynamically get the list of all benchmark names
from ...envs.mapping import env_map

# --- Configuration ---
# The exact number of rows we expect in each evaluation CSV file.
# This corresponds to the 50 checkpoints (0 to 49) generated per task.
EXPECTED_ROWS = 50
TOTAL_TASKS = 50

def run_sanity_check():
    """
    Checks all checkpoint evaluation CSV files to verify they exist and contain the
    expected number of rows (checkpoints).
    """
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    eval_results_dir = project_root / "data_collection/results/checkpoint_evals"

    if not eval_results_dir.exists():
        print(f"ERROR: Evaluation results directory not found at:")
        print(f"  > {eval_results_dir}")
        print("Please ensure you have run the checkpoint evaluation step first.")
        return

    all_benchmarks = list(env_map.keys())
    problematic_files = []

    print("--- Starting Sanity Check for Evaluation Files ---")
    print(f"Expecting exactly {EXPECTED_ROWS} rows per file.")
    print(f"Scanning {len(all_benchmarks) * TOTAL_TASKS} total possible files...")

    # Use tqdm for a nice progress bar
    with tqdm(total=len(all_benchmarks) * TOTAL_TASKS, desc="Checking files") as pbar:
        for benchmark in all_benchmarks:
            for task_id in range(TOTAL_TASKS):
                pbar.set_postfix_str(f"{benchmark}, task {task_id}")
                
                eval_csv_path = eval_results_dir / benchmark / f"{benchmark}_{task_id}_checkpoint_evals.csv"

                if not eval_csv_path.exists():
                    problematic_files.append({
                        "path": str(eval_csv_path),
                        "reason": "File not found"
                    })
                    pbar.update(1)
                    continue

                try:
                    # We only need the number of rows, so reading just the header
                    # or using a fast CSV parser can be an option, but pandas is robust.
                    df = pd.read_csv(eval_csv_path)
                    num_rows = len(df)
                    if num_rows != EXPECTED_ROWS:
                        problematic_files.append({
                            "path": str(eval_csv_path.name),
                            "reason": f"Found {num_rows} rows, expected {EXPECTED_ROWS}"
                        })
                except pd.errors.EmptyDataError:
                    problematic_files.append({
                        "path": str(eval_csv_path.name),
                        "reason": "File is empty"
                    })
                except Exception as e:
                     problematic_files.append({
                        "path": str(eval_csv_path.name),
                        "reason": f"Error reading file: {e}"
                    })

                pbar.update(1)

    # --- Final Report ---
    print("\n--- Sanity Check Complete ---")
    if not problematic_files:
        print("\n✅ SUCCESS: All found evaluation files have exactly 50 rows.")
        print("It is safe to proceed with the simplified, hard-coded selection logic.")
    else:
        print(f"\n❌ FAILED: Found {len(problematic_files)} problematic files.")
        print("You should fix or regenerate these files before using hard-coded selection logic.")
        print("-" * 30)
        for problem in problematic_files:
            print(f"File: {problem['path']}\n  -> Reason: {problem['reason']}\n")

if __name__ == "__main__":
    run_sanity_check()