import os
import argparse
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import optuna
import numpy as np
import re
from collections import Counter
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import time
import tracemalloc

GPU_AVAILABLE = False  # default value

def init_gpu_tracking():
    global GPU_AVAILABLE, pynvml
    try:
        import pynvml
        pynvml.nvmlInit()
        GPU_AVAILABLE = True
    except ImportError:
        pass  # silently ignore if not available

def get_gpu_memory():
    if GPU_AVAILABLE:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / 1024 ** 2  # in MB
    return -1

def get_site_from_filename(fname):
    m = re.match(r'^(clearnet|onion)_(.+?)_mode\d+_visit\d+\.trace$', fname)
    return m.group(2) if m else None

def generate_trace_labels(kfold_dir, output_csv='trace_labels.csv', scenario='closed', target_site=None):
    print("⏳ Generating trace_labels.csv from kfold_dir...")
    all_traces = []
    for fold in os.listdir(kfold_dir):
        for split in ['train', 'test']:
            path = os.path.join(kfold_dir, fold, split)
            if os.path.isdir(path):
                all_traces.extend([f for f in os.listdir(path) if f.endswith('.trace')])

    if scenario == 'closed':
        sites = [get_site_from_filename(f) for f in all_traces]
        clean = [(f, s) for f, s in zip(all_traces, sites) if s]
        all_traces = [f for f, _ in clean]
        sites = [s for _, s in clean]
        site2label = {site: idx for idx, site in enumerate(sorted(set(sites)))}
        rows = [{'trace_filename': f, 'label': site2label[s], 'site': s} for f, s in zip(all_traces, sites)]
    else:
        rows = [{'trace_filename': f, 'label': 1 if target_site in f else 0} for f in all_traces]
        print("✅ Label counts (open-world):", Counter([row['label'] for row in rows]))

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"✅ Wrote {len(df)} entries to {output_csv}.")
    return df

def stratified_split(dataset, val_fraction=0.2):
    labels = np.array(dataset.labels)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=42)
    for train_idx, val_idx in sss.split(np.zeros(len(labels)), labels):
        return torch.utils.data.Subset(dataset, train_idx), torch.utils.data.Subset(dataset, val_idx)

class TraceDataset(Dataset):
    def __init__(self, data_dir, trace_length, use_cum_feats, features_df, filename_to_label, filter_to_files=None, filename_to_url=None):
        self.data_dir = data_dir
        self.trace_length = trace_length
        self.use_cum_feats = use_cum_feats
        self.features_df = features_df
        self.filename_to_label = filename_to_label
        self.filename_to_url = filename_to_url
        if filter_to_files is not None:
            self.filenames = [f for f in os.listdir(data_dir) if f.endswith('.trace') and f in filename_to_label and f in filter_to_files]
        else:
            self.filenames = [f for f in os.listdir(data_dir) if f.endswith('.trace') and f in filename_to_label]
        self.labels = [self.filename_to_label[f] for f in self.filenames]

    def __len__(self):
        return len(self.labels)

    def parse_filename(self, fname):
        m = re.match(r'(.*?)_mode(\d+)_visit(\d+)\.trace', fname)
        return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (None, None, None)

    def parse_tracefile(self, file_path):
        direction, timing = [], []
        with open(file_path) as f:
            lines = f.readlines()[1:]
        first_packet = None
        for line in lines:
            parts = line.strip().split(':')
            if len(parts) < 3:
                continue
            ts = float(parts[0])
            dir_chr = parts[2].strip()
            direction.append(1.0 if dir_chr == '+' else -1.0)
            if first_packet is None:
                first_packet = ts
            timing.append(ts - first_packet)
            if len(direction) == self.trace_length:
                break
        while len(direction) < self.trace_length:
            direction.append(0.0)
            timing.append(0.0)
        return direction, timing

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        label = self.filename_to_label[fname]
        direction, timing = self.parse_tracefile(os.path.join(self.data_dir, fname))
        trace_tensor = torch.tensor(np.stack([direction, timing]), dtype=torch.float32)
        url_label = self.filename_to_url[fname] if self.filename_to_url and fname in self.filename_to_url else ""
        if self.use_cum_feats and self.features_df is not None:
            stub, mode, tid = self.parse_filename(fname)
            match = self.features_df[(self.features_df['mode'] == mode) & (self.features_df['trace_id'] == tid)]
            if match.empty:
                cum_feats_tensor = torch.zeros(5, dtype=torch.float32)
            else:
                vals = match.iloc[0][['total_packet_count', 'incoming_packet_count', 'outgoing_packet_count', 'incoming_fraction', 'outgoing_fraction']]
                cum_feats_tensor = torch.tensor(vals.values.astype(np.float32))
            return trace_tensor, cum_feats_tensor, label, fname, url_label
        return trace_tensor, label, fname, url_label

class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        return self.conv2(F.relu(self.bn1(self.conv1(x)))) + self.skip(x)

class ResNetClassifier(nn.Module):
    def __init__(self, use_cum_feats, num_classes):
        super().__init__()
        self.use_cum_feats = use_cum_feats
        self.input_conv = nn.Conv1d(2, 64, 3, padding=1)
        self.bn = nn.BatchNorm1d(64)
        self.stage1 = nn.Sequential(ResidualBlock(64, 64), ResidualBlock(64, 64))
        self.stage2 = nn.Sequential(ResidualBlock(64, 128), ResidualBlock(128, 128))
        self.stage3 = nn.Sequential(ResidualBlock(128, 256), ResidualBlock(256, 256))
        self.stage4 = nn.Sequential(ResidualBlock(256, 512), ResidualBlock(512, 512))
        self.pool = nn.AdaptiveAvgPool1d(1)
        final_in = 512 + 5 if use_cum_feats else 512
        self.fc1 = nn.Linear(final_in, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x, cum_feats=None):
        out = F.relu(self.bn(self.input_conv(x)))
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.stage4(out)
        out = self.pool(out).squeeze(-1)
        if self.use_cum_feats and cum_feats is not None:
            out = torch.cat([out, cum_feats], dim=1)
        return self.fc2(F.relu(self.fc1(out)))

def get_weighted_criterion(train_labels):
    class_counts = np.bincount(train_labels)
    class_weights = 1. / (class_counts + 1e-8)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    return nn.CrossEntropyLoss(weight=class_weights)

def train_val_model(model, optimizer, criterion, train_loader, val_loader, max_epochs=50):
    best_acc, best_model, no_improve = 0.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            if len(batch) == 5:
                X, cum_feats, y, _, _ = batch
            elif len(batch) == 4:
                X, y, _, _ = batch
                cum_feats = None
            else:
                X, y = batch
                cum_feats = None
            X, y = X.to(device), y.to(device)
            if cum_feats is not None:
                cum_feats = cum_feats.to(device)
            out = model(X, cum_feats) if cum_feats is not None else model(X)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 5:
                    X, cum_feats, y, _, _ = batch
                elif len(batch) == 4:
                    X, y, _, _ = batch
                    cum_feats = None
                else:
                    X, y = batch
                    cum_feats = None
                X, y = X.to(device), y.to(device)
                if cum_feats is not None:
                    cum_feats = cum_feats.to(device)
                out = model(X, cum_feats) if cum_feats is not None else model(X)
                preds = out.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            best_model = model.state_dict()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 5:
            break
    if best_model:
        model.load_state_dict(best_model)
    return best_acc, best_model  # <-- Also return best_model

def add_summary_and_save_json(fold_metrics, scenario, n_fp, results_dir='results', cumfeat_tag=''):
    accs = [f['accuracy'] for f in fold_metrics]
    train_times = [f['training_time_sec'] for f in fold_metrics]
    test_times = [f['testing_time_sec'] for f in fold_metrics]
    train_cpu_mems = [f['training_cpu_memory_mb'] for f in fold_metrics]
    test_cpu_mems = [f['testing_cpu_memory_mb'] for f in fold_metrics]

    train_gpu_mems = [f['training_gpu_memory_mb'] for f in fold_metrics if f['training_gpu_memory_mb'] is not None]
    test_gpu_mems = [f['testing_gpu_memory_mb'] for f in fold_metrics if f['testing_gpu_memory_mb'] is not None]

    summary = {
        "summary": True,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "training_time_mean": float(np.mean(train_times)),
        "training_time_std": float(np.std(train_times)),
        "testing_time_mean": float(np.mean(test_times)),
        "testing_time_std": float(np.std(test_times)),
        "training_cpu_memory_mean": float(np.mean(train_cpu_mems)),
        "training_cpu_memory_std": float(np.std(train_cpu_mems)),
        "testing_cpu_memory_mean": float(np.mean(test_cpu_mems)),
        "testing_cpu_memory_std": float(np.std(test_cpu_mems)),
    }
    if train_gpu_mems:
        summary["training_gpu_memory_mean"] = float(np.mean(train_gpu_mems))
        summary["training_gpu_memory_std"] = float(np.std(train_gpu_mems))
    if test_gpu_mems:
        summary["testing_gpu_memory_mean"] = float(np.mean(test_gpu_mems))
        summary["testing_gpu_memory_std"] = float(np.std(test_gpu_mems))
    if 'precision' in fold_metrics[0]:
        precs = np.array([f['precision'] for f in fold_metrics])
        recalls = np.array([f['recall'] for f in fold_metrics])
        f1s = np.array([f['f1'] for f in fold_metrics])
        summary["precision_mean"] = np.mean(precs, axis=0).tolist()
        summary["precision_std"] = np.std(precs, axis=0).tolist()
        summary["recall_mean"] = np.mean(recalls, axis=0).tolist()
        summary["recall_std"] = np.std(recalls, axis=0).tolist()
        summary["f1_mean"] = np.mean(f1s, axis=0).tolist()
        summary["f1_std"] = np.std(f1s, axis=0).tolist()

    # Append summary as last entry in list
    output_list = list(fold_metrics) + [summary]

    os.makedirs(results_dir, exist_ok=True)
    metrics_fname = os.path.join(results_dir, f"results_{scenario}_fp{n_fp}{cumfeat_tag}.json")
    with open(metrics_fname, 'w') as f:
        json.dump(output_list, f, indent=2)
    print(f"✅ Saved fold metrics AND summary to {metrics_fname}")

    # Also print to terminal
    print("\n=== Summary Statistics ===")
    for k, v in summary.items():
        if k != "summary":
            print(f"{k}: {v}")

def main(trace_length, kfold_dir, scenario, target_site):
    df = generate_trace_labels(kfold_dir, scenario=scenario, target_site=target_site)
    file_to_label = dict(zip(df['trace_filename'], df['label']))
    file_to_url = dict(zip(df['trace_filename'], df['site'])) if 'site' in df.columns else {}
    use_feats = input("Include the 5 cumulative features? (yes/no): ").strip().lower() == 'yes'
    cumfeat_tag = '' if use_feats else '_no_cumfeats'
    features_df = pd.read_csv('tor_cell_trace_features.csv') if use_feats else None

    folds = sorted([f for f in os.listdir(kfold_dir) if os.path.isdir(os.path.join(kfold_dir, f))])
    n_fp = int(re.search(r'\d+', os.path.basename(kfold_dir)).group()) if re.search(r'\d+', os.path.basename(kfold_dir)) else 0
    classnames = sorted(list(set(file_to_label.values())))

    all_preds = []
    fold_metrics = []
    all_y_true, all_y_pred = [], []

    for fold_idx, fold in enumerate(folds):
        print(f"\n=== Fold {fold_idx+1}/{len(folds)}: {fold} ===")
        train_dir = os.path.join(kfold_dir, fold, 'train')
        test_dir = os.path.join(kfold_dir, fold, 'test')
        train_set = TraceDataset(train_dir, trace_length, use_feats, features_df, file_to_label, filename_to_url=file_to_url)
        test_set = TraceDataset(test_dir, trace_length, use_feats, features_df, file_to_label, filename_to_url=file_to_url)
        train_data, val_data = stratified_split(train_set, val_fraction=0.2)

        # --- TRAINING PHASE: Peak time/memory measurement ---
        train_time0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()

        # Fix 1: Save best model's state dict for later loading
        best_model_state = {}

        def objective(trial):
            lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
            beta1 = trial.suggest_float('beta1', 0.85, 0.95)
            beta2 = trial.suggest_float('beta2', 0.98, 0.9999)
            wd = trial.suggest_float('weight_decay', 1e-8, 1e-3, log=True)
            model = ResNetClassifier(use_feats, len(set(train_set.labels))).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(beta1, beta2), weight_decay=wd)
            crit = get_weighted_criterion(list(train_set.labels))
            tl = DataLoader(train_data, batch_size=batch_size, shuffle=True)
            vl = DataLoader(val_data, batch_size=batch_size)
            acc, best_state = train_val_model(model, opt, crit, tl, vl)
            # Save best model to variable for outer scope
            nonlocal best_model_state
            if acc is not None and best_state is not None:
                best_model_state = best_state
            return -acc

        study = optuna.create_study()
        study.optimize(objective, n_trials=10)
        bp = study.best_params

        train_time1 = time.perf_counter()
        current, peak = tracemalloc.get_traced_memory()
        peak_train_cpu_mem = peak / 1024 ** 2
        tracemalloc.stop()
        peak_train_gpu_mem = torch.cuda.max_memory_allocated() / 1024 ** 2

        training_time = train_time1 - train_time0

        # Use best model state found during tuning
        model = ResNetClassifier(use_feats, len(set(train_set.labels))).to(device)
        if best_model_state:
            model.load_state_dict(best_model_state)
        else:
            print("Warning: Best model state not found from Optuna. This should not happen.")

        # --- TESTING PHASE: Peak time/memory measurement ---
        test_loader = DataLoader(test_set, batch_size=32)
        test_time0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in test_loader:
                if len(batch) == 5:
                    X, cum_feats, y, _, _ = batch
                elif len(batch) == 4:
                    X, y, _, _ = batch
                    cum_feats = None
                else:
                    X, y = batch
                    cum_feats = None
                X, y = X.to(device), y.to(device)
                if cum_feats is not None:
                    cum_feats = cum_feats.to(device)
                out = model(X, cum_feats) if cum_feats is not None else model(X)
                pred = out.argmax(dim=1)
                y_true.extend(y.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())

        test_time1 = time.perf_counter()
        current, peak = tracemalloc.get_traced_memory()
        peak_test_cpu_mem = peak / 1024 ** 2
        tracemalloc.stop()
        peak_test_gpu_mem = torch.cuda.max_memory_allocated() / 1024 ** 2

        testing_time = test_time1 - test_time0
        print(f"Testing time (sec): {testing_time:.2f}, CPU Peak Mem (MB): {peak_test_cpu_mem:.2f}, GPU Peak Mem (MB): {peak_test_gpu_mem:.2f}")

        print("Predicted class distribution:", np.bincount(y_pred))
        print("True class distribution:", np.bincount(y_true))

        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average=None, zero_division=0)
        rec = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

        print(f"✅ Fold {fold_idx+1} →")
        if scenario == "open":
            for c in range(len(prec)):
                print(f"    Class {c}: Precision={prec[c]:.4f}, Recall={rec[c]:.4f}, F1={f1[c]:.4f}")
        print(f"    Accuracy: {acc:.4f}")

        # Store JSON according to scenario:
        fold_info = {
            "fold": fold,
            "accuracy": acc,
            "best_params": bp,
            "training_time_sec": training_time,
            "training_cpu_memory_mb": peak_train_cpu_mem,
            "training_gpu_memory_mb": peak_train_gpu_mem,
            "testing_time_sec": testing_time,
            "testing_cpu_memory_mb": peak_test_cpu_mem,
            "testing_gpu_memory_mb": peak_test_gpu_mem,
        }
        if scenario == "open":
            fold_info.update({
                "precision": prec.tolist(),
                "recall": rec.tolist(),
                "f1": f1.tolist(),
            })
        fold_metrics.append(fold_info)

        # Save predictions for all folds
        test_loader_full = DataLoader(test_set, batch_size=32)
        preds_data = []
        with torch.no_grad():
            for batch in test_loader_full:
                if len(batch) == 5:
                    X, cum_feats, y, fnames, url_labels = batch
                elif len(batch) == 4:
                    X, y, fnames, url_labels = batch
                    cum_feats = None
                else:
                    X, y = batch
                    fnames = url_labels = [""] * len(y)
                    cum_feats = None
                X = X.to(device)
                y = y.to(device)
                if cum_feats is not None:
                    cum_feats = cum_feats.to(device)
                out = model(X, cum_feats) if cum_feats is not None else model(X)
                pred = out.argmax(dim=1).cpu().numpy()
                y_np = y.cpu().numpy()
                for i in range(len(y_np)):
                    preds_data.append({
                        "fold_id": fold,
                        "classifier": "DL-ResNet",
                        "true_label": int(y_np[i]),
                        "predicted_label": int(pred[i]),
                        "correct": int(y_np[i] == pred[i]),
                        "trace_id": fnames[i],
                        "url_label": url_labels[i],
                    })
        all_preds.extend(preds_data)

    # --- Output Saving (safe directory creation) ---
    if not os.path.exists('log'):
        os.makedirs('log')
    if not os.path.exists('results'):
        os.makedirs('results')

    fname = os.path.join('log', f"predictions_{scenario}_fp{n_fp}{cumfeat_tag}.csv")
    pd.DataFrame(all_preds).to_csv(fname, index=False)
    print(f"✅ Saved predictions for all folds to {fname}")

    metrics_fname = os.path.join('results', f"results_{scenario}_fp{n_fp}{cumfeat_tag}.json")
    with open(metrics_fname, 'w') as f:
        json.dump(fold_metrics, f, indent=2)
    print(f"✅ Saved fold metrics and hyperparameters to {metrics_fname}")

    # Final average metrics (open world: 2 classes)
    if scenario == "open":
        print("\n=== Average (All folds, Open World) ===")
        acc = accuracy_score(all_y_true, all_y_pred)
        prec = precision_score(all_y_true, all_y_pred, average=None, zero_division=0)
        rec = recall_score(all_y_true, all_y_pred, average=None, zero_division=0)
        f1 = f1_score(all_y_true, all_y_pred, average=None, zero_division=0)
        for c in range(len(prec)):
            print(f"    Class {c}: Precision={prec[c]:.4f}, Recall={rec[c]:.4f}, F1={f1[c]:.4f}")
        print(f"    Accuracy: {acc:.4f}")

    add_summary_and_save_json(fold_metrics, scenario, n_fp, results_dir='results', cumfeat_tag=cumfeat_tag)

if __name__ == '__main__':
    if not torch.cuda.is_available():
        raise EnvironmentError("CUDA not available!")
    device = torch.device('cuda')
    print(f"✅ Using device: {device} — {torch.cuda.get_device_name(0)}")
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace_length', type=int, required=True)
    parser.add_argument('--kfold_dir', type=str, required=True)
    parser.add_argument('--scenario', type=str, choices=['closed', 'open'], default='closed')
    parser.add_argument('--target_site', type=str, help='Required in open scenario')
    args = parser.parse_args()

    if args.scenario == 'open' and not args.target_site:
        raise ValueError("You must provide --target_site for open-world experiments.")

    main(args.trace_length, args.kfold_dir, args.scenario, args.target_site)
