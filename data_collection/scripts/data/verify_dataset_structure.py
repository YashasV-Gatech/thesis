import pandas as pd
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "results/data"
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "results/aggregated"
EXPECTED_EPISODES = 100
EXPECTED_EPISODE_LENGTH = 200

def verify_and_extract_returns(file_path: Path) -> (list, list):
    """
    Verifies a single HDF5 file and extracts per-episode returns.
    Returns a tuple of (list_of_successful_records, list_of_errors).
    """
    errors = []
    records = []
    
    try:
        with h5py.File(file_path, 'r') as f:
            # 1. Structural Verification
            num_episodes = len(f.keys())
            if num_episodes != EXPECTED_EPISODES:
                errors.append(f"Expected {EXPECTED_EPISODES} episodes, found {num_episodes}")

            # Extract metadata once
            metadata = dict(f.attrs.items())
            benchmark = metadata.get('benchmark', 'N/A')
            task_id = metadata.get('task_id', -1)
            quality = metadata.get('quality', 'N/A')

            # 2. Content Verification
            for i in range(num_episodes):
                episode_group = f[f'episode_{i}']
                
                # Check episode length
                rewards = episode_group['rewards'][:]
                if len(rewards) != EXPECTED_EPISODE_LENGTH:
                    errors.append(f"Episode {i}: Expected length {EXPECTED_EPISODE_LENGTH}, found {len(rewards)}")
                    continue
                
                # Calculate and store return
                episode_return = np.sum(rewards)
                records.append({
                    'benchmark': benchmark,
                    'task_id': task_id,
                    'quality': quality,
                    'episode_id': i,
                    'return': episode_return,
                })

    except Exception as e:
        errors.append(f"Could not process file. Error: {e}")

    # Add file path to all errors for context
    if errors:
        return [], [{'file': str(file_path.relative_to(DATA_ROOT)), 'errors': errors}]
    else:
        return records, []

def main():
    """
    Iterates through all HDF5 files, verifies their structure and content,
    and saves the aggregated episode return data to a CSV file.
    """
    if not DATA_ROOT.exists():
        print(f"Error: Data directory not found at {DATA_ROOT}")
        return

    all_hdf5_files = list(DATA_ROOT.rglob("*.hdf5"))
    print(f"Found {len(all_hdf5_files)} HDF5 files to process.")

    all_records = []
    all_errors = []

    for file_path in tqdm(all_hdf5_files, desc="Verifying Datasets"):
        records, errors = verify_and_extract_returns(file_path)
        all_records.extend(records)
        all_errors.extend(errors)

    print("\n--- Verification Summary ---")
    if all_errors:
        print(f"❌ Found issues in {len(all_errors)} files:")
        for error_info in all_errors[:10]: # Print first 10 errors
            print(f"  - File: {error_info['file']}")
            for msg in error_info['errors']:
                print(f"    - {msg}")
    else:
        print("✅ Success! All HDF5 files passed structural and content checks.")

    # Save the detailed analysis results
    if all_records:
        OUTPUT_DIR.mkdir(exist_ok=True)
        output_csv_path = OUTPUT_DIR / "offline_dataset_episode_returns.csv"
        results_df = pd.DataFrame(all_records)
        results_df.to_csv(output_csv_path, index=False)
        print(f"\nSaved detailed episode returns for {len(results_df)} episodes to:")
        print(f"  -> {output_csv_path}")

if __name__ == "__main__":
    main()