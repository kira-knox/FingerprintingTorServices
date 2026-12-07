import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# === CONFIGURATION ===
importance_dir = "../feature_importance_logs"
summary_dir = "../feature_importance_logs"
output_dir = "plots"
top_n = 20  # Used only for grouped comparison plot

os.makedirs(output_dir, exist_ok=True)

# === UTILITIES ===

def parse_filename(filename, prefix_type="importance"):
    parts = filename.replace(".json", "").replace(".csv", "").split("_")
    if prefix_type == "importance":
        return parts[2], parts[3], parts[4]  # classifier, scenario, scaling
    elif prefix_type == "subset":
        return parts[2], parts[3], parts[4]
    return "unknown", "unknown", "unknown"

# === PLOTTING FUNCTIONS ===

def plot_feature_importance(json_file, classifier, scenario, scaling, top_n=None):
    with open(json_file, "r") as f:
        data = json.load(f)

    features = [f[0] for f in data] if top_n is None else [f[0] for f in data[:top_n]]
    scores = [f[1] for f in data] if top_n is None else [f[1] for f in data[:top_n]]

    plt.figure(figsize=(max(12, len(features) * 0.4), 6))
    plt.bar(features, scores)
    plt.title(f"Feature Importance – {classifier.upper()} ({scenario}, {scaling})")
    plt.ylabel("Importance Score")
    plt.xlabel("Feature")
    plt.xticks(rotation=90)
    plt.tight_layout()

    path = os.path.join(output_dir, f"feature_importance_{classifier}_{scenario}_{scaling}.png")
    plt.savefig(path)
    plt.close()
    print(f"✅ Saved: {path}")

def plot_combined_subset_accuracy(records):
    plt.figure(figsize=(12, 6))

    for record in records:
        df = record['data']
        label = f"{record['classifier'].upper()}-{record['scenario']}-{record['scaling']}"
        plt.errorbar(df["top_k"], df["mean_accuracy"],
                     fmt='-o', capsize=4, label=label)

    plt.title("Subset Accuracy Comparison")
    plt.xlabel("Number of Top Features (k)")
    plt.ylabel("Mean Accuracy")
    plt.grid(True)
    plt.legend(title="Classifier-Scenario-Scaling", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    path = os.path.join(output_dir, "subset_accuracy_combined.png")
    plt.savefig(path)
    plt.close()
    print(f"✅ Saved: {path}")

def plot_grouped_importance(df, top_n=20):
    top_dfs = []
    for clf, group in df.groupby('classifier_scaling'):
        top_feats = group.sort_values(by='importance', ascending=False).head(top_n)
        top_dfs.append(top_feats)
    combined_top = pd.concat(top_dfs, ignore_index=True)

    plt.figure(figsize=(max(16, len(combined_top) * 0.35), 8))
    sns.barplot(data=combined_top, x="feature", y="importance", hue="classifier_scaling")
    plt.title(f"Grouped Feature Importance Comparison (Top {top_n} per Classifier)")
    plt.xlabel("Feature")
    plt.ylabel("Importance Score")
    plt.xticks(rotation=45, ha='right')
    plt.legend(title="Classifier-Scenario-Scaling", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    path_bar = os.path.join(output_dir, f"grouped_feature_importance_bar_top{top_n}.png")
    plt.savefig(path_bar)
    plt.close()
    print(f"✅ Saved: {path_bar}")

    pivot_df = combined_top.pivot_table(
        index="feature", columns="classifier_scaling", values="importance", fill_value=0
    )

    plt.figure(figsize=(max(12, pivot_df.shape[1] * 1.2), max(10, pivot_df.shape[0] * 0.5)))
    sns.heatmap(pivot_df, annot=True, cmap="YlGnBu", fmt=".3f", linewidths=0.5, cbar_kws={"label": "Importance"})
    plt.title(f"Heatmap – Feature Importance (Top {top_n} per Classifier)")
    plt.xlabel("Classifier-Scenario-Scaling")
    plt.ylabel("Feature")
    plt.tight_layout()
    path_heatmap = os.path.join(output_dir, f"grouped_feature_importance_heatmap_top{top_n}.png")
    plt.savefig(path_heatmap)
    plt.close()
    print(f"✅ Saved: {path_heatmap}")

# === MAIN ===

def main():
    importance_records = []
    subset_records = []

    for file in os.listdir(importance_dir):
        if file.startswith("feature_importance_") and file.endswith(".json"):
            classifier, scenario, scaling = parse_filename(file, "importance")
            full_path = os.path.join(importance_dir, file)
            plot_feature_importance(full_path, classifier, scenario, scaling, top_n=None)

            with open(full_path, "r") as f:
                data = json.load(f)
                for (feature, score) in data:
                    importance_records.append({
                        "feature": feature,
                        "importance": score,
                        "classifier": classifier,
                        "scenario": scenario,
                        "scaling": scaling,
                        "classifier_scaling": f"{classifier.upper()}-{scenario}-{scaling}"
                    })

    for file in os.listdir(summary_dir):
        if file.startswith("summary_accuracy_") and file.endswith(".csv"):
            classifier, scenario, scaling = parse_filename(file, "subset")
            full_path = os.path.join(summary_dir, file)
            df = pd.read_csv(full_path)
            subset_records.append({
                "classifier": classifier,
                "scenario": scenario,
                "scaling": scaling,
                "data": df
            })

    if subset_records:
        plot_combined_subset_accuracy(subset_records)

    if importance_records:
        df_grouped = pd.DataFrame(importance_records)
        plot_grouped_importance(df_grouped, top_n)

if __name__ == "__main__":
    main()
