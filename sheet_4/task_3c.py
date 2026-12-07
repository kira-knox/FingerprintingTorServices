import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import glob
import re

# === Helper Functions ===

def parse_dl_filename(filename):
    match = re.match(r"results_(closed|open)_fp(\d+)\.json", filename)
    if match:
        scenario, count = match.groups()
        return f"DL_{scenario}_none_{count}"
    return None

def sanitize_memory(value):
    try:
        return max(0.0, float(value))
    except Exception:
        return 0.0

# === Main Function ===

def main():
    input_dir = "../logs"
    dl_files = {}

    # Discover DL result files
    for filepath in glob.glob("../results/results_*.json"):
        filename = os.path.basename(filepath)
        label = parse_dl_filename(filename)
        if label:
            dl_files[label] = filepath

    if not dl_files:
        print("⚠️ No deep learning result files matched the expected pattern.")

    runtime_phase_data = []
    memory_phase_data = []

    # Process DL JSON files
    for exp_name, json_file in dl_files.items():
        with open(json_file, "r") as f:
            data = json.load(f)

        per_fold_data = [d for d in data if not d.get("summary")]

        train_time = sum(d["training_time_sec"] for d in per_fold_data)
        test_time = sum(d["testing_time_sec"] for d in per_fold_data)

        train_mem = max(
            sanitize_memory(d.get("training_cpu_memory_mb")) + sanitize_memory(d.get("training_gpu_memory_mb"))
            for d in per_fold_data
        )
        test_mem = max(
            sanitize_memory(d.get("testing_cpu_memory_mb")) + sanitize_memory(d.get("testing_gpu_memory_mb"))
            for d in per_fold_data
        )

        runtime_phase_data.append((exp_name, "train", train_time))
        runtime_phase_data.append((exp_name, "test", test_time))
        memory_phase_data.append((exp_name, "train", train_mem))
        memory_phase_data.append((exp_name, "test", test_mem))

    # Process runtime/memory CSVs
    for filename in os.listdir(input_dir):
        if not filename.startswith("runtime_memory") or not filename.endswith(".csv"):
            continue

        path = os.path.join(input_dir, filename)
        df = pd.read_csv(path)

        parts = filename.replace(".csv", "").split("_")
        classifier = parts[2]
        scenario = parts[3]
        scaling = parts[4]
        count = parts[-1]
        experiment = f"{classifier}_{scenario}_{scaling}_{count}"

        if "training_time_sec" not in df.columns or "testing_time_sec" not in df.columns:
            print(f"⚠️ Skipping file due to missing columns: {filename}")
            continue

        mode = "tune" if "tune" in filename else "eval"
        train_sec = df["training_time_sec"].sum()
        test_sec = df["testing_time_sec"].sum()
        total_time = train_sec + test_sec
        memory = df["peak_memory_mb"].max() if "peak_memory_mb" in df.columns else 0

        if mode == "tune":
            runtime_phase_data.append((experiment, "train", total_time))
            memory_phase_data.append((experiment, "train", memory))
        else:
            runtime_phase_data.append((experiment, "test", total_time))
            memory_phase_data.append((experiment, "test", memory))

    # Create DataFrames
    runtime_df = pd.DataFrame(runtime_phase_data, columns=["Experiment", "Phase", "Time (s)"])
    memory_df = pd.DataFrame(memory_phase_data, columns=["Experiment", "Phase", "Memory (MB)"])

    # Pivot for plotting
    runtime_pivot = runtime_df.pivot_table(index="Experiment", columns="Phase", values="Time (s)", aggfunc="sum").fillna(0)
    memory_pivot = memory_df.pivot_table(index="Experiment", columns="Phase", values="Memory (MB)", aggfunc="max").fillna(0)

    # Plot runtime
    runtime_pivot.plot(kind="bar", figsize=(10, 6))
    plt.ylabel("Time (s)")
    plt.title("Training vs Testing Runtime per Experiment")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

    # Plot memory usage
    memory_pivot.plot(kind="bar", figsize=(10, 6))
    plt.ylabel("Peak Memory Usage (MB)")
    plt.title("Training vs Testing Memory per Experiment")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

# === Script entry point ===

if __name__ == "__main__":
    main()
