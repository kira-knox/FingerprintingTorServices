import argparse
import pandas as pd
import numpy as np
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def drop_exploded_columns(df):
    return df[[col for col in df.columns if not (
        col.startswith("chunk_incoming_counts_") or
        col.startswith("incoming_iat_list_") or
        col.startswith("outgoing_iat_list_")
    )]]


def get_output_prefix(mode, fingerprints=None):
    prefix = f"rf_closed_noscaling_{mode}"
    if fingerprints is not None:
        prefix += f"_fp{fingerprints}"
    return prefix


def load_data(train_csv, test_csv=None):
    train = pd.read_csv(train_csv)
    if test_csv:
        test = pd.read_csv(test_csv)
        return train, test
    return train, None


def run_importance(train_df, output_prefix):
    importance_scores = {}
    best_params_all = {}
    fold_ids = sorted(train_df['fold_id'].unique())

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'max_features': ['sqrt', 'log2', None]
    }

    for fid in fold_ids:
        print(f"\n🔍 Fold {fid}")
        fold_data = train_df[train_df['fold_id'] == fid].copy()
        y_train = fold_data['label']
        X_train = fold_data.drop(columns=['label', 'fold_id', 'mode', 'trace_id'], errors='ignore')
        if 'url_label' in X_train.columns:
            X_train = X_train.drop(columns=['url_label'])

        X_train = drop_exploded_columns(X_train)
        feature_names = X_train.columns.tolist()

        best_score = 0.0
        best_params = None

        for n in param_grid['n_estimators']:
            for d in param_grid['max_depth']:
                for f in param_grid['max_features']:
                    clf = RandomForestClassifier(n_estimators=n, max_depth=d, max_features=f, random_state=42)
                    clf.fit(X_train, y_train)
                    acc = accuracy_score(y_train, clf.predict(X_train))
                    if acc >= best_score:
                        best_score = acc
                        best_params = {'n_estimators': n, 'max_depth': d, 'max_features': f}

        print(f"✅ Best Params: {best_params}")
        best_params_all[str(fid)] = best_params
        clf = RandomForestClassifier(**best_params, random_state=42)
        clf.fit(X_train, y_train)
        importances = clf.feature_importances_

        for feat, score in zip(feature_names, importances):
            importance_scores.setdefault(feat, []).append(score)

    avg_scores = {feat: float(np.mean(scores)) for feat, scores in importance_scores.items()}
    sorted_features = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)

    os.makedirs("feature_importance_logs", exist_ok=True)
    with open(f"feature_importance_logs/feature_importance_{output_prefix}.json", "w") as f:
        json.dump(sorted_features, f, indent=2)

    os.makedirs("params_sheet5", exist_ok=True)
    with open(f"params_sheet5/params_{output_prefix}.json", "w") as f:
        json.dump(best_params_all, f, indent=2)

    print(f"💾 Saved feature importances to feature_importance_logs/feature_importance_{output_prefix}.json")
    print(f"💾 Saved best params to params_sheet5/params_{output_prefix}.json")


def run_subset_eval(train_df, test_df, importance_file, param_file, output_prefix):
    with open(importance_file, "r") as f:
        ranked_features = [f[0] for f in json.load(f)]

    with open(param_file, "r") as f:
        param_map = json.load(f)

    fold_ids = sorted(train_df['fold_id'].unique())
    summary_results = []

    print(f"\n🧪 Evaluating subsets of top-{len(ranked_features)} features...")

    for k in list(range(4, len(ranked_features), 4)) + [len(ranked_features)]:
        top_k = ranked_features[:k]
        fold_accuracies = []

        for fid in fold_ids:
            train = train_df[train_df['fold_id'] == fid]
            test = test_df[test_df['fold_id'] == fid]

            y_train = train['label']
            y_test = test['label']

            drop_cols = ['label', 'fold_id', 'mode', 'trace_id']
            if 'url_label' in train.columns:
                drop_cols.append('url_label')

            X_train = drop_exploded_columns(train.drop(columns=drop_cols))
            X_test = drop_exploded_columns(test.drop(columns=drop_cols))

            X_tr_k = X_train[top_k]
            X_te_k = X_test[top_k]

            params = param_map[str(fid)]
            clf = RandomForestClassifier(**params, random_state=42)
            clf.fit(X_tr_k, y_train)
            acc = accuracy_score(y_test, clf.predict(X_te_k))
            fold_accuracies.append(acc)

        mean_acc = np.mean(fold_accuracies)
        std_acc = np.std(fold_accuracies)
        print(f"🎯 Top-{k} features → Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        summary_results.append({'top_k': k, 'mean_accuracy': mean_acc, 'std_accuracy': std_acc})

    summary_df = pd.DataFrame(summary_results)
    os.makedirs("feature_importance_logs", exist_ok=True)
    summary_df.to_csv(f"feature_importance_logs/summary_accuracy_{output_prefix}.csv", index=False)
    print(f"\n📊 Saved summary accuracy to feature_importance_logs/summary_accuracy_{output_prefix}.csv")


def main():
    parser = argparse.ArgumentParser(description="Sheet 5: Feature Importance + Subset Eval (Random Forest)")
    parser.add_argument('--mode', required=True, choices=['importance', 'subset_eval'])
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--test_csv', help="Only required for subset_eval")
    parser.add_argument('--fingerprints_per_class', type=int, required=True)
    parser.add_argument('--importance_file', help="Required for subset_eval")
    parser.add_argument('--param_file', help="Required for subset_eval")
    args = parser.parse_args()

    prefix = get_output_prefix(args.mode, args.fingerprints_per_class)
    train_df, test_df = load_data(args.train_csv, args.test_csv)

    if args.mode == 'importance':
        run_importance(train_df, prefix)
    elif args.mode == 'subset_eval':
        if not args.importance_file or not args.param_file:
            raise ValueError("importance_file and param_file are required for subset_eval mode.")
        run_subset_eval(train_df, test_df, args.importance_file, args.param_file, prefix)


if __name__ == "__main__":
    main()
