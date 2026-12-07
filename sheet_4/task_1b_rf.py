import numpy as np
import pandas as pd
import argparse
import json
import os
import time
from memory_profiler import memory_usage
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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

def get_default_proba_file(output_prefix, fold_id):
    return f"logs/probabilities/proba_{output_prefix}_fold_{fold_id}.csv"

def load_data(train_csv, test_csv):
    return pd.read_csv(train_csv), pd.read_csv(test_csv)

def tune_rf_on_fold(X_train, y_train, X_val, y_val, param_grid, scenario):
    best_score = 0.0
    best_params = {}

    for n in param_grid['n_estimators']:
        for d in param_grid['max_depth']:
            for f in param_grid['max_features']:
                clf = RandomForestClassifier(n_estimators=n, max_depth=d, max_features=f, random_state=42)
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_val)
                if scenario == 'closed':
                    score = accuracy_score(y_val, y_pred)
                else:
                    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
                    score = report['1']['f1-score']
                if score >= best_score:
                    best_score = score
                    best_params = {'n_estimators': n, 'max_depth': d, 'max_features': f}

    return best_params

def run_fold(train, test, scenario, mode, param_file, fold_id, classifier_name, output_prefix):
    drop_cols = ['label', 'fold_id', 'mode', 'trace_id']
    if 'url_label' in train.columns:
        drop_cols.append('url_label')

    trace_ids = test['trace_id'].tolist() if 'trace_id' in test.columns else [None] * len(test)
    url_labels = test['url_label'].tolist() if 'url_label' in test.columns else [None] * len(test)

    X_train = train.drop(columns=drop_cols).values
    y_train = train['label'].values
    X_test = test.drop(columns=drop_cols).values
    y_test = test['label'].values

    def train_model():
        nonlocal clf, best_params
        if mode == 'tune':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'max_features': ['sqrt', 'log2', None]
            }
            best_params = tune_rf_on_fold(X_train, y_train, X_test, y_test, param_grid, scenario)
            clf = RandomForestClassifier(**best_params, random_state=42)
            clf.fit(X_train, y_train)
        else:
            with open(param_file, 'r') as f:
                best_params = json.load(f)[str(fold_id)]
            clf = RandomForestClassifier(**best_params, random_state=42)
            clf.fit(X_train, y_train)

    clf = None
    best_params = None

    train_start = time.time()
    train_mem = max(memory_usage((train_model,)))
    train_time = time.time() - train_start

    test_start = time.time()
    y_pred = clf.predict(X_test)
    test_time = time.time() - test_start
    test_mem = max(memory_usage((clf.predict, (X_test,))))

    preds_log = []
    for i, (true, pred, trace_id) in enumerate(zip(y_test, y_pred, trace_ids)):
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
        y_proba = clf.predict_proba(X_test)
        proba_log = []
        class_labels = clf.classes_.tolist()

        for i, (true, pred, proba, trace_id) in enumerate(zip(y_test, y_pred, y_proba, trace_ids)):
            row = {
                'fold_id': int(fold_id),
                'trace_id': trace_id,
                'true_label': true,
                'pred_label': pred
            }
            row.update({f'class_{c}': float(p) for c, p in zip(class_labels, proba)})
            proba_log.append(row)

        proba_df = pd.DataFrame(proba_log)
        os.makedirs("logs/probabilities", exist_ok=True)

        file_path = f"logs/probabilities/proba_{output_prefix}.csv"
        proba_df.to_csv(file_path, mode='a', index=False, header=not os.path.exists(file_path))

    if scenario == 'closed':
        acc = accuracy_score(y_test, y_pred)
        print(f"📊 Fold {fold_id} Accuracy: {acc:.4f}")
        return {'accuracy': float(acc)}, best_params if mode == 'tune' else None, preds_log, train_time, test_time, train_mem, test_mem
    else:
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        print(f"📊 Fold {fold_id} Precision: {report['1']['precision']:.4f}, Recall: {report['1']['recall']:.4f}, F1: {report['1']['f1-score']:.4f}")
        return {
            'precision': float(report['1']['precision']),
            'recall': float(report['1']['recall']),
            'f1': float(report['1']['f1-score'])
        }, best_params if mode == 'tune' else None, preds_log, train_time, test_time, train_mem, test_mem

def main():
    parser = argparse.ArgumentParser(description="Random Forest Grid Search & Eval Script with Logging")
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--test_csv', required=True)
    parser.add_argument('--scenario', choices=['closed', 'open'], required=True)
    parser.add_argument('--mode', choices=['tune', 'eval'], required=True)
    parser.add_argument('--fingerprints_per_class', type=int)
    parser.add_argument('--websites_total', type=int)
    parser.add_argument('--param_file', type=str, help='Path to JSON file with best parameters (required for eval mode)')
    args = parser.parse_args()

    classifier_name = 'rf'
    output_prefix = get_output_prefix(classifier_name, args.scenario, 'none', args.mode,
                                      fingerprints=args.fingerprints_per_class,
                                      websites=args.websites_total)

    # Handle param_file logic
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

    print(f"\n🔧 Scenario: {args.scenario} | Mode: {args.mode}")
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
        fold_metrics, best_params, preds_log, tr_time, te_time, tr_mem, te_mem = run_fold(
            train, test, args.scenario, args.mode, args.param_file, fid, classifier_name, output_prefix
        )
        metrics.append(fold_metrics)
        all_preds.extend(preds_log)
        total_train_time += tr_time
        total_test_time += te_time
        peak_memory = max(peak_memory, tr_mem, te_mem)
        if best_params:
            best_params_all[str(fid)] = best_params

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
        'scaling': 'none',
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
        'scaling': 'none',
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
            entry['hyperparams'] = best_params_all[str(fid)]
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
