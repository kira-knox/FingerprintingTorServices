import os
import re
import json
import shutil
import random
import argparse
import pandas as pd
from collections import defaultdict

# -----------------------------
# Shared Utilities
# -----------------------------

# Filters a df to only include URLs that meet the min samples requirement
def filter_top_classes(df, label_col='url_label', min_samples=1, top_k=None):
    counts = df[label_col].value_counts()
    # filters classes with min samples
    eligible = counts[counts >= min_samples]
    # selects top k websites with the highest samples
    if top_k:
        eligible = eligible.nlargest(top_k)
    return df[df[label_col].isin(eligible.index)]

def sample_per_class(df, samples_per_class, label_col='url_label'):
    # Each group contains all the rows corresponding to a specific label
    grouped = df.groupby(label_col, group_keys=False)
    # Draws a sample of size upto samples per class. If fewer samples returns all rows.
    sampled = grouped.apply(lambda g: g.sample(n=min(len(g), samples_per_class), random_state=42))
    return sampled

def stratified_kfold(df, k, label_col='url_label', seed=42):
    random.seed(seed)
    label_to_samples = defaultdict(list)
    for _, row in df.iterrows():
        label_to_samples[row[label_col]].append(row)

    folds = [[] for _ in range(k)]
    for label, samples in label_to_samples.items():
        if len(samples) < k:
            print(f"⛔ Skipping class '{label}' (only {len(samples)} samples, less than k={k})")
            continue
        random.shuffle(samples)
        # Distributes samples in a round robin style
        for i, sample in enumerate(samples):
            folds[i % k].append(sample)
    return folds

# -----------------------------
# Trace File Utilities
# -----------------------------

# Parses whether clearnet or onion and visit id from the filename
def parse_trace_filename(filename):
    pattern = r'^(clearnet|onion)_.*_visit(\d+)\.trace$'
    match = re.match(pattern, filename)
    if match:
        return match.group(1), int(match.group(2))  # (label_type, visit_number)
    return None, None

# Returns metadata about all usable traces
def build_df_from_traces(trace_dir):
    rows = []
    for fname in os.listdir(trace_dir):
        # Ignore non trace files
        if not fname.endswith('.trace'):
            continue

        label_type, visit_number = parse_trace_filename(fname)
        if label_type is None:
            print(f"⚠️ Skipping malformed filename: {fname}")
            continue

        full_path = os.path.join(trace_dir, fname)
        # Opens the file and reads first line to extract the URL
        try:
            with open(full_path, 'r') as f:
                first_line = f.readline().strip()
                if not first_line:
                    continue
                url_label = first_line.split()[0]
        except Exception as e:
            print(f"⚠️ Could not read {fname}: {e}")
            continue

        rows.append({
            'trace_file': fname,
            'label_type': label_type,  # from filename
            'url_label': url_label,    # from trace content
            'visit_number': visit_number
        })

    return pd.DataFrame(rows)

# Label file is created where url to label mapping is shown
def write_label_csv(df, dest_dir, target_url):
    os.makedirs(dest_dir, exist_ok=True)
    csv_path = os.path.join(dest_dir, "labels.csv")
    with open(csv_path, "w") as f:
        f.write("filename,label\n")
        for _, row in df.iterrows():
            label = 1 if row['url_label'] == target_url else 0
            f.write(f"{row['trace_file']},{label}\n")

# Copies trace files to respective train and test folders
def copy_trace_split(train_df, test_df, trace_dir, fold_base, target_url=None):
    for split_name, df in [('train', train_df), ('test', test_df)]:
        dest = os.path.join(fold_base, split_name)
        os.makedirs(dest, exist_ok=True)
        for _, row in df.iterrows():
            src = os.path.join(trace_dir, row['trace_file'])
            dst = os.path.join(dest, row['trace_file'])
            if os.path.exists(src):
                shutil.copy(src, dst)
        if target_url:
            write_label_csv(df, dest, target_url)

# -----------------------------
# Trace Mode Handlers
# -----------------------------

def trace_closed_world(trace_dir, k, out_dir, fp_per_website):
    # Metadata is extracted from trace files and stored in a df which is filtered to only contain clearnet websites-
    df = build_df_from_traces(trace_dir)
    df = df[df['label_type'] == 'clearnet']
    # Only websites with at least min samples are kept
    df = filter_top_classes(df, min_samples=fp_per_website)
    # Sample exactly fp_per_website for each website
    df = sample_per_class(df, fp_per_website)

    # Maps each domain to a class number and save it to json file
    label_map = {u: i for i, u in enumerate(sorted(df['url_label'].unique()))}
    df['label'] = df['url_label'].map(label_map)

    with open(f"{out_dir}/label_mapping.json", "w") as f:
        json.dump(label_map, f, indent=2)

    folds = stratified_kfold(df, k)
    for i in range(k):
        # Creates a directory for each fold. The ith fold becomes the test set. All other folds are included in the train set
        fold_base = os.path.join(out_dir, f"fold{i+1}")
        test_df = pd.DataFrame(folds[i])
        # If jth fold = i then it is not included
        train_df = pd.DataFrame([row for j, f in enumerate(folds) if j != i for row in f])
        copy_trace_split(train_df, test_df, trace_dir, fold_base)

def trace_open_world(trace_dir, k, out_dir, target_url, total_websites, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)

    # Step 1: Build trace DataFrame
    df = build_df_from_traces(trace_dir)

    # Step 2: Filter eligible URLs with at least k samples
    counts = df['url_label'].value_counts()
    eligible = counts[counts >= k].index.tolist()

    if target_url not in eligible:
        raise ValueError(f"Target '{target_url}' must have ≥ {k} samples")

    eligible.remove(target_url)
    background_candidates = eligible[:total_websites - 1]
    selected_urls = background_candidates + [target_url]
    df = df[df['url_label'].isin(selected_urls)]

    # Step 3: Fixed train/test split of background websites
    random.shuffle(background_candidates)
    split_idx = int(0.7 * len(background_candidates))  # 70/30 split
    bg_train_urls = background_candidates[:split_idx]
    bg_test_urls = background_candidates[split_idx:]

    bg_train_df = df[df['url_label'].isin(bg_train_urls)]
    bg_test_df = df[df['url_label'].isin(bg_test_urls)]

    # Step 4: k-fold split of target_url traces
    target_df = df[df['url_label'] == target_url]
    pos_folds = stratified_kfold(target_df, k)

    # Step 5: Construct folds
    for i in range(k):
        fold_base = os.path.join(out_dir, f"fold{i+1}")

        pos_test = pd.DataFrame(pos_folds[i])
        pos_train = pd.DataFrame([x for j, f in enumerate(pos_folds) if j != i for x in f])

        train_df = pd.concat([pos_train, bg_train_df])
        test_df = pd.concat([pos_test, bg_test_df])

        copy_trace_split(train_df, test_df, trace_dir, fold_base, target_url)

        print(f"Fold {i+1} - Train: {len(train_df)} traces, Test: {len(test_df)} traces")


# -----------------------------
# CSV Mode Handlers
# -----------------------------

def csv_closed_world(df, k, out_dir, fp_per_website):
    os.makedirs(out_dir, exist_ok=True)
    df = df[~df['url_label'].str.contains(r'\.onion(?:$|[/?])', regex=True)]

    df = filter_top_classes(df, min_samples=fp_per_website)
    df = sample_per_class(df, fp_per_website)

    label_map = {u: i for i, u in enumerate(sorted(df['url_label'].unique()))}
    df['label'] = df['url_label'].map(label_map)
    with open(f"{out_dir}/label_mapping.json", "w") as f:
        json.dump(label_map, f, indent=2)

    folds = stratified_kfold(df, k)
    train_folds, test_folds = [], []

    for i in range(k):
        fold_id = i + 1
        test = pd.DataFrame(folds[i])
        train = pd.DataFrame([row for j, f in enumerate(folds) if j != i for row in f])
        test['fold_id'] = fold_id
        train['fold_id'] = fold_id
        print(f"Fold {fold_id} - Test class counts: {test['url_label'].value_counts().to_dict()}")
        train_folds.append(train)
        test_folds.append(test)

    pd.concat(train_folds).to_csv(f"{out_dir}/closed_train.csv", index=False)
    pd.concat(test_folds).to_csv(f"{out_dir}/closed_test.csv", index=False)

def csv_open_world(df, k, target_url, out_dir, total_websites, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    random.seed(seed)

    # Step 1: Filter eligible URLs (≥k samples)
    counts = df['url_label'].value_counts()
    eligible = counts[counts >= k].index.tolist()

    if target_url not in eligible:
        raise ValueError("Target must have ≥ k samples")

    eligible.remove(target_url)
    background_candidates = eligible[:total_websites - 1]
    selected_urls = background_candidates + [target_url]
    df = df[df['url_label'].isin(selected_urls)]

    # Step 2: Split background websites into fixed train/test split
    random.shuffle(background_candidates)
    split_idx = int(0.7 * len(background_candidates))  # 70/30 split
    bg_train_urls = background_candidates[:split_idx]
    bg_test_urls = background_candidates[split_idx:]

    # Step 3: Prepare background train/test data (same across all folds)
    bg_train_df = df[df['url_label'].isin(bg_train_urls)]
    bg_test_df = df[df['url_label'].isin(bg_test_urls)]

    # Step 4: Split target_url traces into k folds
    target_df = df[df['url_label'] == target_url]
    pos_folds = stratified_kfold(target_df, k)

    train_folds, test_folds = [], []

    for i in range(k):
        fold_id = i + 1

        pos_test = pd.DataFrame(pos_folds[i])
        pos_train = pd.DataFrame([x for j, f in enumerate(pos_folds) if j != i for x in f])

        # Combine fixed background and per-fold target splits
        train = pd.concat([
            pos_train.assign(label=1),
            bg_train_df.assign(label=0)
        ])
        test = pd.concat([
            pos_test.assign(label=1),
            bg_test_df.assign(label=0)
        ])

        train['fold_id'] = fold_id
        test['fold_id'] = fold_id

        print(f"Fold {fold_id}: Train ⟶ {len(train)}, Test ⟶ {len(test)}")
        train_folds.append(train)
        test_folds.append(test)

    pd.concat(train_folds).to_csv(f"{out_dir}/open_train.csv", index=False)
    pd.concat(test_folds).to_csv(f"{out_dir}/open_test.csv", index=False)

# -----------------------------
# CLI Entry Point
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_mode', choices=['csv', 'trace'], required=True)
    parser.add_argument('--csv', type=str)
    parser.add_argument('--trace_dir', type=str)
    parser.add_argument('--scenario', choices=['closed', 'open'], required=True)
    parser.add_argument('--fp_per_website', type=int)
    parser.add_argument('--target_url', type=str)
    parser.add_argument('--total_websites', type=int)
    parser.add_argument('--kfold', type=int, default=3)
    args = parser.parse_args()

    if args.input_mode == 'csv':
        if not args.csv:
            raise ValueError("CSV file required for input_mode=csv")
        df = pd.read_csv(args.csv)

        if args.scenario == 'closed':
            if args.fp_per_website is None:
                raise ValueError("Need --fp_per_website for closed-world")
            out_dir = f"closed_kfolds_features_{args.fp_per_website}"
            csv_closed_world(df, args.kfold, out_dir, args.fp_per_website)

        elif args.scenario == 'open':
            if not args.target_url or not args.total_websites:
                raise ValueError("Need --target_url and --total_websites for open-world")
            out_dir = f"open_kfolds_features_{args.total_websites}"
            csv_open_world(df, args.kfold, args.target_url, out_dir, args.total_websites)

    elif args.input_mode == 'trace':
        if args.scenario == 'closed':
            if args.fp_per_website is None:
                raise ValueError("Need --fp_per_website for closed-world")
            out_dir = f"closed_kfolds_{args.fp_per_website}"
            trace_closed_world(args.trace_dir, args.kfold, out_dir, args.fp_per_website)
        elif args.scenario == 'open':
            if not args.target_url or not args.total_websites:
                raise ValueError("Need --target_url and --total_websites for open-world")
            out_dir = f"open_kfolds_{args.total_websites}"
            trace_open_world(args.trace_dir, args.kfold, out_dir, args.target_url, args.total_websites)

if __name__ == "__main__":
    main()
