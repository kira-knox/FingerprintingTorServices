import argparse
import pandas as pd
import numpy as np
import json
import os
from collections import Counter
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier

# Suppress Joblib physical core detection warning
os.environ["LOKY_MAX_CPU_COUNT"] = "8"  # or any reasonable number

def drop_exploded_columns(df):
    return df[[col for col in df.columns if not (
        col.startswith("chunk_incoming_counts_") or
        col.startswith("incoming_iat_list_") or
        col.startswith("outgoing_iat_list_")
    )]]


def scale_features(X_train, X_test, method='standard'):
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        return X_train.values, X_test.values
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def get_output_prefix(scaling, mode, fingerprints=None):
    prefix = f"knn_closed_{scaling}_{mode}"
    if fingerprints is not None:
        prefix += f"_fp{fingerprints}"
    return prefix


def load_data(train_csv, test_csv=None):
    train = pd.read_csv(train_csv)
    if test_csv:
        test = pd.read_csv(test_csv)
        return train, test
    return train, None


def run_importance(train_df, scaling, output_prefix):
    importance_scores = {}
    best_params_all = {}

    fold_ids = sorted(train_df['fold_id'].unique())
    for fid in fold_ids:
        print(f"\n🔍 Fold {fid}")
        fold_data = train_df[train_df['fold_id'] == fid].copy()
        y_train = fold_data['label']
        X_train = fold_data.drop(columns=['label', 'fold_id', 'mode', 'trace_id'], errors='ignore')
        if 'url_label' in X_train.columns:
            X_train = X_train.drop(columns=['url_label'])

        X_train = drop_exploded_columns(X_train)
        feature_names = X_train.columns.tolist()
        X_train, _ = scale_features(X_train, X_train, method=scaling)
        X_train = pd.DataFrame(X_train, columns=feature_names)

        param_grid = {'n_neighbors': [1, 3, 5, 7, 9]}
        grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid.fit(X_train, y_train)

        best_k = grid.best_params_['n_neighbors']
        best_params_all[str(fid)] = {'n_neighbors': best_k}
        print(f"✅ Best k: {best_k}")

        clf = grid.best_estimator_
        r = permutation_importance(clf, X_train, y_train, n_repeats=10, random_state=42, n_jobs=-1)
        fold_scores = dict(zip(X_train.columns, r.importances_mean))

        for feat, score in fold_scores.items():
            importance_scores.setdefault(feat, []).append(score)

    avg_scores = {feat: float(np.mean(scores)) for feat, scores in importance_scores.items()}
    sorted_features = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)

    os.makedirs("feature_importance_logs", exist_ok=True)
    with open(f"feature_importance_logs/feature_importance_{output_prefix}.json", "w") as f:
        json.dump(sorted_features, f, indent=2)

    os.makedirs("params_sheet5", exist_ok=True)
    with open(f"params_sheet5/params_{output_prefix}.json", "w") as f:
        json.dump(best_params_all, f, indent=2)

    print(f"💾 Saved feature importances and params for {output_prefix}")


def run_subset_eval(train_df, test_df, scaling, importance_file, param_file, output_prefix):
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
            X_tr_k, X_te_k = scale_features(X_tr_k, X_te_k, method=scaling)

            best_k = param_map[str(fid)]['n_neighbors']
            clf = KNeighborsClassifier(n_neighbors=best_k)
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
    parser = argparse.ArgumentParser(description="Sheet 5: Feature Importance + Subset Eval (k-NN)")
    parser.add_argument('--mode', required=True, choices=['importance', 'subset_eval'])
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--test_csv', help="Only required for subset_eval")
    parser.add_argument('--scaling', choices=['standard', 'minmax', 'none'], default='standard')
    parser.add_argument('--fingerprints_per_class', type=int, required=True)
    parser.add_argument('--importance_file', help="Required for subset_eval")
    parser.add_argument('--param_file', help="Required for subset_eval")
    args = parser.parse_args()

    prefix = get_output_prefix(args.scaling, args.mode, args.fingerprints_per_class)
    train_df, test_df = load_data(args.train_csv, args.test_csv)

    if args.mode == 'importance':
        run_importance(train_df, args.scaling, prefix)
    elif args.mode == 'subset_eval':
        if not args.importance_file or not args.param_file:
            raise ValueError("importance_file and param_file are required for subset_eval mode.")
        run_subset_eval(train_df, test_df, args.scaling, args.importance_file, args.param_file, prefix)


if __name__ == "__main__":
    main()
