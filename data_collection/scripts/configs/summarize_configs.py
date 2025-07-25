import pandas as pd
import numpy as np
from pathlib import Path

def get_summary_data(filepath: Path, benchmark_name: str, sampling_str: str, range_str: str, columns_to_analyze: list) -> list:
    """
    Analyze config file and return summary data.
    """
    if not filepath.exists():
        print(f"File not found at {filepath}. Skipping {benchmark_name}.")
        return []

    df = pd.read_csv(filepath)
    summary_data = []

    for col in columns_to_analyze:
        if col not in df.columns:
            print(f"Column '{col}' not found in {filepath}. Skipping.")
            continue
        
        stats = df[col].describe()
        median = df[col].median()
        
        summary_data.append({
            "Benchmark": benchmark_name,
            "Parameter": col,
            "# Samples": str(int(stats['count'])),
            "Sampling": sampling_str,
            "Range": range_str,
            "Min": f"{stats['min']:.4f}",
            "Median": f"{median:.4f}",
            "Max": f"{stats['max']:.4f}",
            "Mean": f"{stats['mean']:.4f}",
            "Std. Dev.": f"{stats['std']:.4f}",
        })
    return summary_data

def save_summary_table(all_data: list, output_path: Path):
    """
    Save markdown table.
    """
    if not all_data:
        print("No data available to generate a table.")
        return

    headers = ["Benchmark", "Parameter", "# Samples", "Sampling", "Range", "Min", "Median", "Max", "Mean", "Std. Dev."]

    # Find column widths
    column_widths = {key: len(key) for key in headers}
    for row in all_data:
        for key, value in row.items():
            column_widths[key] = max(column_widths[key], len(value))

    # Build table
    table_lines = []    
    header_line = "| " + " | ".join([f"{h:<{column_widths[h]}}" for h in headers]) + " |"
    table_lines.append(header_line)
    separator_line = "|-" + "-|-".join(['-' * column_widths[h] for h in headers]) + "-|"
    table_lines.append(separator_line)

    # Add rows
    last_benchmark_name = None
    for row in all_data:
        current_benchmark_name = row["Benchmark"]
        display_row = row.copy()
        if current_benchmark_name == last_benchmark_name:
            display_row["Benchmark"] = ""
        else:
            last_benchmark_name = current_benchmark_name
            
        row_line = "| " + " | ".join([f"{display_row[h]:<{column_widths[h]}}" for h in headers]) + " |"
        table_lines.append(row_line)
    
    output_path.write_text("\n".join(table_lines))
    print(f"Summary table successfully saved to: {output_path}")

def main():
    """
    Create summary table in a specific, grouped order.
    """
    configs_dir = Path(__file__).parent / "../../configs"
    all_data = []

    # --- Define common sampling/range strings for clarity ---
    vel_sampling_str = "Uniform(1.0, 3.0)"
    vel_range_str = "[1.0, 3.0]"
    dir_sampling_str = "Uniform(0, 2π)"
    dir_range_str = f"[{0}, {2 * np.pi:.3f})"

    param_sampling_str = "Log-Uniform(1.5^x, x ~ U[-3, 3])"
    param_range_str = f"[{1.5**-3:.3f}, {1.5**3:.3f}]"

    param_2_sampling_str = "Log-Uniform(1.5^x, x ~ U[-2, 2])"
    param_2_range_str = f"[{1.5**-2:.3f}, {1.5**2:.3f}]"

    # --- 1. Ant ---
    all_data.extend(get_summary_data(configs_dir / "ant_dir.csv", "Ant-Dir", dir_sampling_str, dir_range_str, ['direction']))
    all_data.extend(get_summary_data(configs_dir / "ant_param.csv", "Ant-Param", param_sampling_str, param_range_str, ['mass', 'damping', 'friction']))

    # --- 2. Cheetah ---
    all_data.extend(get_summary_data(configs_dir / "cheetah_vel.csv", "Cheetah-Vel", vel_sampling_str, vel_range_str, ['velocity']))
    all_data.extend(get_summary_data(configs_dir / "cheetah_param.csv", "Cheetah-Param", param_sampling_str, param_range_str, ['mass', 'damping']))

    # --- 3. Hopper ---
    all_data.extend(get_summary_data(configs_dir / "hopper_vel.csv", "Hopper-Vel", vel_sampling_str, vel_range_str, ['velocity']))
    all_data.extend(get_summary_data(configs_dir / "hopper_param.csv", "Hopper-Param", param_sampling_str, param_range_str, ['mass', 'damping', 'friction']))

    # --- 4. Humanoid ---
    all_data.extend(get_summary_data(configs_dir / "humanoid_dir.csv", "Humanoid-Dir", dir_sampling_str, dir_range_str, ['direction']))
    all_data.extend(get_summary_data(configs_dir / "humanoid_param.csv", "Humanoid-Param", param_2_sampling_str, param_2_range_str, ['mass', 'damping', 'friction']))

    # --- 5. Walker ---
    all_data.extend(get_summary_data(configs_dir / "walker_vel.csv", "Walker-Vel", vel_sampling_str, vel_range_str, ['velocity']))
    all_data.extend(get_summary_data(configs_dir / "walker_param.csv", "Walker-Param", param_2_sampling_str, param_2_range_str, ['mass', 'damping', 'friction']))
    
    summary_output_path = configs_dir / "benchmark_summary.md"
    save_summary_table(all_data, output_path=summary_output_path)
    print("\nBenchmark summary table updated.")

if __name__ == "__main__":
    main()