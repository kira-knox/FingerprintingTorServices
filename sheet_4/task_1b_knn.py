import numpy as np
import pandas as pd
from collections import Counter
import argparse
import json
import os
import time
from memory_profiler import memory_usage
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def get_output_prefix(classifier, scenario, scaling, mode, fingerprints=None, websites=None):
    prefix = f"{classifier}_{scenario}_{scaling}_{mode}"
    if scenario == 'closed' and fingerprints is not None:
        prefix += f"_fp{fingerprints}"
    elif scenario == 'open' and websites is not None:
        prefix += f"_web{websites}"
    return prefix

def get_default_param_file(output_prefix):
    return f"params/params_{output_prefix}.json"

def get_default_result_file(output_prefix):
    return f"results/results_{output_prefix}.json"

def get_default_runtime_file(output_prefix):
    return f"logs/runtime_memory_{output_prefix}.csv"

def get_default_venn_file(output_prefix):
    return f"logs/venn_predictions_{output_prefix}.csv"

def load_data(train_csv, test_csv):
    return pd.read_csv(train_csv), pd.read_csv(test_csv)

def get_default_proba_file(output_prefix, fold_id):
    return f"logs/probabilities/proba_{output_prefix}_fold_{fold_id}.csv"

def scale_features(X_train, X_test, method='standard'):
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        return X_train.values, X_test.values
    return scaler.fit_transform(X_train), scaler.transform(X_test)

def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))

def knn_predict(X_train, y_train, x_test, k=3):
    distances = [euclidean_distance(x_test, x_train) for x_train in X_train]
    k_indices = np.argsort(distances)[:k]
    y_train_array = np.array(y_train)
    k_labels = [y_train_array[i] for i in k_indices]
    most_common = Counter(k_labels).most_common(1)
    return most_common[0][0]

from collections import Counter
import numpy as np

def knn_predict_proba(X_train, y_train, x_test, k=3, class_order=None):
    # Step 1: Compute Euclidean distance from x_test to each training sample
    distances = [euclidean_distance(x_test, x_train) for x_train in X_train]

    # Step 2: Get indices of the k nearest neighbors (smallest distances)
    k_indices = np.argsort(distances)[:k]

    # Step 3: Extract the labels of the k nearest neighbors
    y_train_array = np.array(y_train)
    k_labels = [y_train_array[i] for i in k_indices]

    # Step 4: Count the frequency of each class in the k neighbors
    counts = Counter(k_labels)
    total = sum(counts.values())  # Should always be k unless duplicates are involved

    # Step 5: Ensure consistent class order in output probabilities
    # If no order is given, sort the set of labels in training data
    if class_order is None:
        class_order = sorted(set(y_train))

    # Step 6: Compute normalized probabilities for each class in the specified order
    # If a class is not in the k neighbors, assign it 0 probability
    return [counts.get(c, 0) / total for c in class_order]

def tune_knn_on_fold(X_train, y_train, X_val, y_val, k_values, scenario):
    best_score = 0.0
    best_k = k_values[0]
    for k in k_values:
        y_pred = [knn_predict(X_train, y_train, x, k) for x in X_val]
        if scenario == 'closed':
            score = accuracy_score(y_val, y_pred)
        else:
            report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
            score = report['1']['f1-score']
        if score >= best_score:
            best_score = score
            best_k = k
    return best_k

def run_fold(train, test, scaling, scenario, mode, param_file, fold_id, classifier_name, output_prefix):
    drop_cols = ['label', 'fold_id', 'mode', 'trace_id']
    if 'url_label' in train.columns:
        drop_cols.append('url_label')

    trace_ids = test['trace_id'].tolist() if 'trace_id' in test.columns else [None] * len(test)
    url_labels = test['url_label'].tolist() if 'url_label' in test.columns else [None] * len(test)

    X_train = train.drop(columns=drop_cols).values
    y_train = train['label'].values
    X_test = test.drop(columns=drop_cols).values
    y_test = test['label'].values

    if scaling == 'standard':
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    elif scaling == 'minmax':
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    if mode == 'tune':
        k_values = [1, 3, 5, 7, 9]
        best_k = tune_knn_on_fold(X_train, y_train, X_test, y_test, k_values, scenario)
    else:
        with open(param_file, 'r') as f:
            best_k = json.load(f)[str(fold_id)]

    test_start = time.time()
    y_pred = [knn_predict(X_train, y_train, x, best_k) for x in X_test]
    test_time = time.time() - test_start
    test_mem = max(memory_usage((lambda: [knn_predict(X_train, y_train, x, best_k) for x in X_test],)))

    preds_log = []
    proba_log = []
    class_order = sorted(set(y_train))

    for i, (true, pred, x_test_row, trace_id) in enumerate(zip(y_test, y_pred, X_test, trace_ids)):
        preds_log.append({
            'fold_id': int(fold_id),
            'sample_index': int(i),
            'classifier': classifier_name,
            'true_label': str(true),
            'predicted_label': str(pred),
            'correct': bool(true == pred),
            'trace_id': trace_id,
            'url_label': url_labels[i]
        })

        if mode == 'eval':
            proba = knn_predict_proba(X_train, y_train, x_test_row, k=best_k, class_order=class_order)
            row = {
                'fold_id': int(fold_id),
                'trace_id': trace_id,
                'true_label': true,
                'pred_label': pred
            }
            row.update({f'class_{c}': float(p) for c, p in zip(class_order, proba)})
            proba_log.append(row)

    if mode == 'eval':
        proba_df = pd.DataFrame(proba_log)
        os.makedirs("logs/probabilities", exist_ok=True)
        file_path = f"logs/probabilities/proba_{output_prefix}.csv"
        proba_df.to_csv(file_path, mode='a', index=False, header=not os.path.exists(file_path))

    if scenario == 'closed':
        acc = accuracy_score(y_test, y_pred)
        print(f"📊 Fold {fold_id} Accuracy: {acc:.4f}")
        return {'accuracy': float(acc)}, best_k if mode == 'tune' else None, preds_log, 0, test_time, 0, test_mem
    else:
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        print(f"📊 Fold {fold_id} Precision: {report['1']['precision']:.4f}, Recall: {report['1']['recall']:.4f}, F1: {report['1']['f1-score']:.4f}")
        return {
            'precision': float(report['1']['precision']),
            'recall': float(report['1']['recall']),
            'f1': float(report['1']['f1-score'])
        }, best_k if mode == 'tune' else None, preds_log, 0, test_time, 0, test_mem


def main():
    parser = argparse.ArgumentParser(description="k-NN Classifier with Logging")
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--test_csv', required=True)
    parser.add_argument('--scenario', choices=['closed', 'open'], required=True)
    parser.add_argument('--mode', choices=['tune', 'eval'], required=True)
    parser.add_argument('--scaling', default='standard', choices=['standard', 'minmax', 'none'])
    parser.add_argument('--fingerprints_per_class', type=int)
    parser.add_argument('--websites_total', type=int)
    parser.add_argument('--param_file', type=str, help='Path to JSON file with best k per fold (required for eval mode)')
    args = parser.parse_args()

    classifier_name = 'knn'
    output_prefix = get_output_prefix(classifier_name, args.scenario, args.scaling, args.mode,
                                      fingerprints=args.fingerprints_per_class,
                                      websites=args.websites_total)

    # Automatically set param_file for tune mode
    if args.mode == 'tune':
        args.param_file = get_default_param_file(output_prefix)
    elif not args.param_file:
        parser.error("--param_file is required in eval mode.")

    result_file = get_default_result_file(output_prefix)
    venn_file = get_default_venn_file(output_prefix)
    runtime_file = get_default_runtime_file(output_prefix)

    os.makedirs(os.path.dirname(args.param_file), exist_ok=True)
    os.makedirs(os.path.dirname(result_file), exist_ok=True)
    os.makedirs(os.path.dirname(venn_file), exist_ok=True)
    os.makedirs(os.path.dirname(runtime_file), exist_ok=True)

    print(f"\n🔧 Scenario: {args.scenario} | Mode: {args.mode} | Scaling: {args.scaling}")
    train_df, test_df = load_data(args.train_csv, args.test_csv)
    fold_ids = sorted(train_df['fold_id'].unique())

    metrics = []
    all_preds = []
    best_params_all = {}
    total_train_time = 0
    total_test_time = 0
    peak_memory = 0

    for fid in fold_ids:
        print(f"\n========== Fold {fid} ==========")
        train = train_df[train_df['fold_id'] == fid]
        test = test_df[test_df['fold_id'] == fid]
        fold_metrics, best_k, preds_log, tr_time, te_time, tr_mem, te_mem = run_fold(
            train, test, args.scaling, args.scenario, args.mode, args.param_file, fid, classifier_name, output_prefix
        )
        metrics.append(fold_metrics)
        all_preds.extend(preds_log)
        total_train_time += tr_time
        total_test_time += te_time
        peak_memory = max(peak_memory, tr_mem, te_mem)
        if best_k:
            best_params_all[str(fid)] = best_k

    if args.mode == 'tune':
        with open(args.param_file, 'w') as f:
            json.dump(best_params_all, f, indent=2)

    pd.DataFrame(all_preds).to_csv(venn_file, mode='a', index=False)

    runtime_df = pd.DataFrame([{
        'classifier': classifier_name,
        'scenario': args.scenario,
        'classification': 'multi' if args.scenario == 'closed' else 'binary',
        'fingerprints_per_class': args.fingerprints_per_class,
        'websites_total': args.websites_total,
        'scaling': args.scaling,
        'training_time_sec': float(total_train_time),
        'testing_time_sec': float(total_test_time),
        'peak_memory_mb': float(peak_memory)
    }])
    try:
        runtime_df.to_csv(runtime_file, mode='a', index=False, header=not os.path.exists(runtime_file))
    except:
        runtime_df.to_csv(runtime_file, index=False)

    results = {
        'classifier': classifier_name,
        'scenario': args.scenario,
        'classification': 'multi' if args.scenario == 'closed' else 'binary',
        'fingerprints_per_class': args.fingerprints_per_class,
        'websites_total': args.websites_total,
        'scaling': args.scaling,
        'per_fold': [],
        'summary': {}
    }

    for fid, m in zip(fold_ids, metrics):
        entry = {'fold_id': int(fid)}
        if args.scenario == 'closed':
            entry['accuracy'] = float(m['accuracy'])
        else:
            entry.update({
                'precision': float(m['precision']),
                'recall': float(m['recall']),
                'f1': float(m['f1'])
            })
        if args.mode == 'tune':
            entry['hyperparams'] = {'k': best_params_all[str(fid)]}
        results['per_fold'].append(entry)

    if args.scenario == 'closed':
        accs = [m['accuracy'] for m in metrics]
        results['summary']['mean_accuracy'] = float(np.mean(accs))
        results['summary']['std_accuracy'] = float(np.std(accs))
    else:
        precs = [m['precision'] for m in metrics]
        recs = [m['recall'] for m in metrics]
        f1s = [m['f1'] for m in metrics]
        results['summary'] = {
            'precision_mean': float(np.mean(precs)),
            'precision_std': float(np.std(precs)),
            'recall_mean': float(np.mean(recs)),
            'recall_std': float(np.std(recs)),
            'f1_mean': float(np.mean(f1s)),
            'f1_std': float(np.std(f1s))
        }

    with open(result_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Results saved to {result_file} and runtime stats to {runtime_file}")

if __name__ == '__main__':
    main()