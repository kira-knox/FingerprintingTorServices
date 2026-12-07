import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib_venn import venn3
from itertools import combinations
import numpy as np

LOGS_DIR = "../logs/"

DL_PATTERN = r'^predictions_(closed|open)_(fp|web)(\d+)\.csv$'
CLF_PATTERN = r'^venn_predictions_([a-z]+)_(closed|open)_([a-z]+)_eval_(fp|web)(\d+)\.csv$'

CLF_COLORS = {
    "DL": "#1f77b4",
    "SVM": "#ff7f0e",
    "KNN": "#2ca02c",
    "RF": "#d62728",
}

def normalize_url(url):
    if pd.isna(url):
        return None
    return url.replace("https://", "https_").replace("http://", "http_").rstrip("/")

def normalize_trace_id(tid):
    return str(tid).replace('.trace', '').replace('.pcap', '').lower().strip()

def normalize_trace_ids(df):
    df = df.copy()
    df["trace_id"] = df["trace_id"].apply(normalize_trace_id)
    return df

def extract_dl_trace_info(df):
    def extract(row):
        row = str(row)
        m1 = re.match(r"clearnet_(https?_[^_]+\.[^_]+)_mode\d+_visit(\d+)", row)
        if m1:
            return m1.group(1), m1.group(2)
        m2 = re.match(r"(https?_[^_]+\.[^_]+)_visit(\d+)", row)
        if m2:
            return m2.group(1), m2.group(2)
        return None, None
    urls, ids = zip(*df["trace_id"].map(extract))
    df["url_label_norm"] = urls
    df["trace_index"] = ids
    return df

def build_label_mapping(*dfs):
    all_urls = set()
    for df in dfs:
        if "url_label" in df.columns:
            all_urls.update(normalize_url(u) for u in df["url_label"].dropna().unique())
        elif "url_label_norm" in df.columns:
            all_urls.update(df["url_label_norm"].dropna().unique())
    sorted_urls = sorted(all_urls)
    return {url: i for i, url in enumerate(sorted_urls)}

def remap_labels(df, label_map):
    if "url_label" in df.columns and df["url_label"].notna().any():
        df["url_label_norm"] = df["url_label"].apply(normalize_url)
        if "predicted_label" in df.columns:
            df["true_label"] = df["url_label_norm"].map(label_map)
            df["predicted_label"] = df["predicted_label"].map(
                {v: k for k, v in label_map.items()}
            ).map(label_map)
    return df

def create_trace_key(df):
    if "trace_index" not in df.columns:
        df["trace_index"] = df["trace_id"]

    if "url_label_norm" not in df.columns:
        if "url_label" in df.columns:
            df["url_label_norm"] = df["url_label"].apply(normalize_url)
        else:
            raise KeyError("Missing 'url_label_norm' and 'url_label' columns. Cannot build trace_key.")

    df["trace_key"] = list(zip(df["url_label_norm"], df["trace_index"].astype(str)))
    return df

def get_error_sets(df, same_label=False):
    df_err = df[df["correct"] == False]
    if same_label:
        return set(zip(df_err["trace_key"], df_err["predicted_label"]))
    else:
        return set(df_err["trace_key"])

def find_experiment_groups():
    dl_pool = {}
    rf_pool = {}
    raw_groups = {}

    for f in os.listdir(LOGS_DIR):
        m = re.match(DL_PATTERN, f)
        if m:
            scenario, _, count = m.groups()
            key = (scenario, count)
            dl_pool[key] = os.path.join(LOGS_DIR, f)
            continue

        m = re.match(CLF_PATTERN, f)
        if m:
            clf, scenario, scaling, ftype, count = m.groups()
            path = os.path.join(LOGS_DIR, f)
            group_key = (scenario, f"{ftype}{count}", scaling)
            raw_groups.setdefault(group_key, {})[clf.upper()] = path

            if clf.upper() == "RF" and scaling == "none":
                rf_key = (scenario, count)
                rf_pool[rf_key] = path

    groups = {}
    for (scenario, fullcount, scaling), clf_map in raw_groups.items():
        key = (scenario, fullcount, scaling)
        groups[key] = dict(clf_map)

        numeric_count = ''.join(filter(str.isdigit, fullcount))

        dl_path = dl_pool.get((scenario, numeric_count))
        if dl_path:
            groups[key]["DL"] = dl_path

        rf_path = rf_pool.get((scenario, numeric_count))
        if rf_path:
            groups[key]["RF"] = rf_path

    return groups

def plot_subset_venns(sets_dict, title_prefix):
    classifiers = list(sets_dict.keys())
    triplets = []

    if len(classifiers) == 2:
        triplets = [tuple(classifiers)]
    elif len(classifiers) == 3:
        triplets = [tuple(classifiers)]
    elif len(classifiers) == 4:
        triplets = list(combinations(classifiers, 3))
    else:
        print("⚠️ Venn diagrams with more than 4 classifiers are not supported.")
        return

    n = len(triplets)
    cols = 2
    rows = (n + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows))
    axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

    for ax, triplet in zip(axes, triplets):
        sets = [sets_dict[c] for c in triplet]
        colors = [CLF_COLORS.get(c, "#cccccc") for c in triplet]
        venn3(sets, set_labels=triplet, set_colors=colors, ax=ax)
        ax.set_title(" / ".join(triplet))

    for ax in axes[len(triplets):]:
        ax.axis("off")

    fig.suptitle(title_prefix, fontsize=16)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    filename = title_prefix.lower().replace(" ", "_").replace("–", "-") + ".png"
    save_path = os.path.join("./venn_plots", filename)
    os.makedirs("./venn_plots", exist_ok=True)
    plt.savefig(save_path)
    print(f"💾 Saved plot to: {save_path}")
    plt.show()

def run_group(key, files_dict):
    classifiers = sorted(files_dict.keys())
    if len(classifiers) < 2:
        print(f"⚠️ Skipping {key}: only found {classifiers}")
        return

    scenario, count, scaling = key
    if scaling == "none" and set(classifiers) == {"DL", "RF"}:
        print(f"⚠️ Skipping DL+RF-only group for scaling=none: {key}")
        return

    label = f"{scenario.upper()} – {count} – {scaling}"
    print(f"\n📊 {label}")
    print("🗂 Classifiers + Files:")
    for clf in classifiers:
        print(f"   • {clf:4}: {os.path.basename(files_dict[clf])}")

    dfs = {}
    for clf in classifiers:
        try:
            df = pd.read_csv(files_dict[clf])
            df = normalize_trace_ids(df)
            if clf == "DL":
                df = extract_dl_trace_info(df)
            dfs[clf] = df
        except Exception as e:
            print(f"   ❌ Failed to read {clf}: {e}")

    if scenario != "open":
        label_map = build_label_mapping(*dfs.values())
        for clf in dfs:
            dfs[clf] = remap_labels(dfs[clf], label_map)

    for clf in dfs:
        dfs[clf] = create_trace_key(dfs[clf])

    sets = {clf: get_error_sets(df, same_label=False) for clf, df in dfs.items()}
    if sum(bool(s) for s in sets.values()) >= 2:
        plot_subset_venns(sets, f"Prediction Errors – {label}")
    else:
        print("⚠️ Skipping Task 3a plot (fewer than 2 classifiers have errors)")

    sets2 = {clf: get_error_sets(df, same_label=True) for clf, df in dfs.items()}
    if sum(bool(s2) for s2 in sets2.values()) >= 2:
        plot_subset_venns(sets2, f"Coinciding Wrong Predictions – {label}")
    else:
        print("⚠️ Skipping Task 3b plot (fewer than 2 classifiers have label-matching errors)")

def main():
    groups = find_experiment_groups()
    print(f"🧾 Found {len(groups)} experiment groups.")
    for key, files in sorted(groups.items()):
        run_group(key, files)

if __name__ == "__main__":
    main()
