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
import psutil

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
    open(output_csv, 'w').close()
    df.to_csv(output_csv, index=False)
    print(f"✅ Wrote {len(df)} entries to {output_csv}.")
    return df

def stratified_split(dataset, val_fraction=0.2):
    labels = np.array(dataset.labels)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=42)
    for train_idx, val_idx in sss.split(np.zeros(len(labels)), labels):
        return torch.utils.data.Subset(dataset, train_idx), torch.utils.data.Subset(dataset, val_idx)

class TraceDataset(Dataset):
    def __init__(self, data_dir, trace_length, filename_to_label, filter_to_files=None, filename_to_url=None):
        self.data_dir = data_dir
        self.trace_length = trace_length
        self.filename_to_label = filename_to_label
        self.filename_to_url = filename_to_url
        if filter_to_files is not None:
            self.filenames = [f for f in os.listdir(data_dir) if f.endswith('.trace') and f in filename_to_label and f in filter_to_files]
        else:
            self.filenames = [f for f in os.listdir(data_dir) if f.endswith('.trace') and f in filename_to_label]
        self.labels = [self.filename_to_label[f] for f in self.filenames]

    def __len__(self):
        return len(self.labels)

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
        return trace_tensor, label, fname, url_label

# ================= CNN Model (NO residuals, NO cumulative features) ==================
class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        return x

class CNNClassifier(nn.Module):
    def __init__(self, num_classes, dropout):
        super().__init__()
        self.block1 = CNNBlock(2, 64, dropout)
        self.block2 = CNNBlock(64, 128, dropout)
        self.block3 = CNNBlock(128, 256, dropout)
        self.block4 = CNNBlock(256, 512, dropout)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(512, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_pool(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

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
            X, y, *_ = batch
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                X, y, *_ = batch
                X, y = X.to(device), y.to(device)
                out = model(X)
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
    return best_acc, best_model

def add_summary_and_save_json(fold_metrics, scenario, n_fp, results_dir='results'):
    accs = [f['accuracy'] for f in fold_metrics]


    summary = {
        "summary": True,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),

    }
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
    metrics_fname = os.path.join(results_dir, f"results_{scenario}_fp{n_fp}_cnn.json")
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

    folds = sorted([f for f in os.listdir(kfold_dir) if os.path.isdir(os.path.join(kfold_dir, f))])
    n_fp = int(re.search(r'\d+', os.path.basename(kfold_dir)).group()) if re.search(r'\d+', os.path.basename(kfold_dir)) else 0

    all_preds = []
    fold_metrics = []
    all_y_true, all_y_pred = [], []

    process = psutil.Process(os.getpid())

    for fold_idx, fold in enumerate(folds):
        print(f"\n=== Fold {fold_idx+1}/{len(folds)}: {fold} ===")
        train_dir = os.path.join(kfold_dir, fold, 'train')
        test_dir = os.path.join(kfold_dir, fold, 'test')
        train_set = TraceDataset(train_dir, trace_length, file_to_label, filename_to_url=file_to_url)
        test_set = TraceDataset(test_dir, trace_length, file_to_label, filename_to_url=file_to_url)
        train_data, val_data = stratified_split(train_set, val_fraction=0.2)

        best_model_state = {}

        def objective(trial):
            lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
            beta1 = trial.suggest_float('beta1', 0.85, 0.95)
            beta2 = trial.suggest_float('beta2', 0.98, 0.9999)
            wd = trial.suggest_float('weight_decay', 1e-8, 1e-3, log=True)
            dropout = trial.suggest_float('dropout', 0.1, 0.5)
            model = CNNClassifier(len(set(train_set.labels)), dropout).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(beta1, beta2), weight_decay=wd)
            crit = get_weighted_criterion(list(train_set.labels))
            tl = DataLoader(train_data, batch_size=batch_size, shuffle=True)
            vl = DataLoader(val_data, batch_size=batch_size)
            acc, best_state = train_val_model(model, opt, crit, tl, vl)
            nonlocal best_model_state
            if acc is not None and best_state is not None:
                best_model_state = best_state
            return -acc

        study = optuna.create_study()
        study.optimize(objective, n_trials=10)
        bp = study.best_params

        model = CNNClassifier(len(set(train_set.labels)), bp['dropout']).to(device)
        if best_model_state:
            model.load_state_dict(best_model_state)
        else:
            print("Warning: Best model state not found from Optuna. This should not happen.")

        opt = torch.optim.Adam(model.parameters(), lr=bp['lr'], betas=(bp['beta1'], bp['beta2']), weight_decay=bp['weight_decay'])
        crit = get_weighted_criterion(list(train_set.labels))



        test_loader = DataLoader(test_set, batch_size=32)


        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in test_loader:
                X, y, *_ = batch
                X, y = X.to(device), y.to(device)
                out = model(X)
                pred = out.argmax(dim=1)
                y_true.extend(y.cpu().numpy())
                y_pred.extend(pred.cpu().numpy())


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

        fold_info = {
            "fold": fold,
            "accuracy": acc,
            "best_params": bp,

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
                X, y, fnames, url_labels = batch
                X = X.to(device)
                y = y.to(device)
                out = model(X)
                pred = out.argmax(dim=1).cpu().numpy()
                y_np = y.cpu().numpy()
                for i in range(len(y_np)):
                    preds_data.append({
                        "fold_id": fold,
                        "classifier": "DL-CNN",
                        "true_label": int(y_np[i]),
                        "predicted_label": int(pred[i]),
                        "correct": int(y_np[i] == pred[i]),
                        "trace_id": fnames[i],
                        "url_label": url_labels[i],
                    })
        all_preds.extend(preds_data)

    if not os.path.exists('log'):
        os.makedirs('log')
    if not os.path.exists('results'):
        os.makedirs('results')

    fname = os.path.join('log', f"predictions_{scenario}_fp{n_fp}_cnn.csv")
    pd.DataFrame(all_preds).to_csv(fname, index=False)
    print(f"✅ Saved predictions for all folds to {fname}")

    metrics_fname = os.path.join('results', f"results_{scenario}_fp{n_fp}_cnn.json")
    with open(metrics_fname, 'w') as f:
        json.dump(fold_metrics, f, indent=2)
    print(f"✅ Saved fold metrics and hyperparameters to {metrics_fname}")

    if scenario == "open":
        print("\n=== Average (All folds, Open World) ===")
        acc = accuracy_score(all_y_true, all_y_pred)
        prec = precision_score(all_y_true, all_y_pred, average=None, zero_division=0)
        rec = recall_score(all_y_true, all_y_pred, average=None, zero_division=0)
        f1 = f1_score(all_y_true, all_y_pred, average=None, zero_division=0)
        for c in range(len(prec)):
            print(f"    Class {c}: Precision={prec[c]:.4f}, Recall={rec[c]:.4f}, F1={f1[c]:.4f}")
        print(f"    Accuracy: {acc:.4f}")

    add_summary_and_save_json(fold_metrics, scenario, n_fp)

if __name__ == '__main__':
    init_gpu_tracking()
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
