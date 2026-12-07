import os
import re
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === Helper Functions ===

def extract_mode_from_filename(filename):
    parts = filename.lower().split('_')
    for part in parts:
        if part in ['eval', 'tuning', 'debug']:
            return part
    return 'unknown'

def is_deep_learning_file(filename):
    return 'results_closed_fp' in filename or 'results_open_fp' in filename

def extract_fingerprints_from_filename(filename):
    match = re.search(r'fp(\d+)', filename.lower())
    return int(match.group(1)) if match else None

def extract_websites_from_filename(filename):
    match = re.search(r'web(\d+)', filename.lower())
    return int(match.group(1)) if match else None

def process_dl_closed(filepath):
    with open(filepath) as f:
        results = json.load(f)

    summary = next((entry for entry in results if entry.get("summary")), None)
    if not summary:
        raise ValueError("Summary entry not found in DL results JSON")

    acc_mean = summary["accuracy_mean"]
    acc_std = summary["accuracy_std"]

    training_mem_mean = summary["training_cpu_memory_mean"] + summary["training_gpu_memory_mean"]
    training_mem_std = (summary["training_cpu_memory_std"] ** 2 + summary["training_gpu_memory_std"] ** 2) ** 0.5

    testing_mem_mean = summary["testing_cpu_memory_mean"] + summary["testing_gpu_memory_mean"]
    testing_mem_std = (summary["testing_cpu_memory_std"] ** 2 + summary["testing_gpu_memory_std"] ** 2) ** 0.5

    fingerprints = extract_fingerprints_from_filename(filepath)

    return {
        'classifier': 'dl',
        'scenario': 'closed',
        'scaling': 'none',
        'mode': 'eval',
        'fingerprints': fingerprints,
        'websites': 50,
        'metric': 'accuracy',
        'mean': acc_mean,
        'std': acc_std,
        'train_memory_mean': training_mem_mean,
        'train_memory_std': training_mem_std,
        'test_memory_mean': testing_mem_mean,
        'test_memory_std': testing_mem_std,
    }

def process_dl_open(filepath):
    with open(filepath) as f:
        results = json.load(f)

    metrics = {'precision': [], 'recall': [], 'f1': []}
    for entry in results:
        for m in metrics:
            if m in entry and isinstance(entry[m], list) and len(entry[m]) > 1:
                metrics[m].append(entry[m][1])  # class 1 score

    fingerprints = extract_fingerprints_from_filename(filepath)
    websites = fingerprints

    rows = []
    for m in metrics:
        vals = metrics[m]
        mean = sum(vals) / len(vals)
        std = (sum((x - mean) ** 2 for x in vals) / len(vals)) ** 0.5
        rows.append({
            'classifier': 'dl',
            'scenario': 'open',
            'scaling': 'none',
            'mode': 'eval',
            'fingerprints': fingerprints,
            'websites': websites,
            'metric': m,
            'mean': mean,
            'std': std,
        })
    return rows

def process_classifier_file(filepath, filename):
    with open(filepath) as f:
        data = json.load(f)

    if 'eval' not in filename.lower() or 'summary' not in data:
        return []

    base = {
        'classifier': data.get('classifier', 'unknown'),
        'scenario': data.get('scenario', 'closed'),
        'scaling': data.get('scaling', 'none'),
        'mode': 'eval',
        'fingerprints': extract_fingerprints_from_filename(filename),
        'websites': extract_websites_from_filename(filename),
    }

    rows = []
    if data['scenario'] == 'closed':
        rows.append({
            **base,
            'metric': 'accuracy',
            'mean': data['summary']['mean_accuracy'],
            'std': data['summary']['std_accuracy'],
        })
    else:
        for m in ['precision', 'recall', 'f1']:
            rows.append({
                **base,
                'metric': m,
                'mean': data['summary'][f'{m}_mean'],
                'std': data['summary'][f'{m}_std'],
            })
    return rows

# === Main function ===

def main():
    rows = []
    result_dir = '../results'
    for file in os.listdir(result_dir):
        if not file.endswith('.json'):
            continue

        filepath = os.path.join(result_dir, file)

        if is_deep_learning_file(file):
            if 'closed' in file:
                try:
                    rows.append(process_dl_closed(filepath))
                except Exception as e:
                    print(f"⚠️ Error processing closed DL file {file}: {e}")
            elif 'open' in file:
                try:
                    rows.extend(process_dl_open(filepath))
                except Exception as e:
                    print(f"⚠️ Error processing open DL file {file}: {e}")
            continue

        if 'eval' not in file.lower():
            continue

        try:
            rows.extend(process_classifier_file(filepath, file))
        except Exception as e:
            print(f"⚠️ Error processing traditional classifier file {file}: {e}")

    df = pd.DataFrame(rows)

    # Closed-world Accuracy Plot
    cw = df[df['scenario'] == 'closed']
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=cw, x='fingerprints', y='mean', hue='classifier', style='scaling', markers=True)
    plt.title('Closed-world Accuracy vs Fingerprints per Website')
    plt.ylabel('Accuracy')
    plt.grid()
    plt.legend(title='Classifier / Scaling')
    plt.tight_layout()
    plt.savefig('closed_world_accuracy.png')

    # Open-world Metric Plots
    ow = df[df['scenario'] == 'open']
    for metric in ['precision', 'recall', 'f1']:
        plt.figure(figsize=(8, 5))
        subset = ow[ow['metric'] == metric]
        ax = sns.barplot(data=subset, x='websites', y='mean', hue='classifier', errorbar='sd')
        plt.title(f'Open-world {metric.capitalize()} vs Number of Websites')
        plt.ylabel(metric.capitalize())
        plt.grid()

        handles, labels = ax.get_legend_handles_labels()
        handles.append(plt.Line2D([0], [0], color='black', lw=2))
        labels.append('Std. Dev. (error bars)')
        plt.legend(handles=handles, labels=labels, title='Classifier')
        plt.tight_layout()
        plt.savefig(f'open_world_{metric}.png')

if __name__ == "__main__":
    main()
