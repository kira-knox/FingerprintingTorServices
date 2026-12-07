import argparse
import pandas as pd
import numpy as np
import os
import random
from sklearn.metrics import accuracy_score, classification_report


def load_probabilities(file_path):
    df = pd.read_csv(file_path)
    if 'fold_id' not in df.columns:
        raise ValueError(f"Missing 'fold_id' column in {file_path}")
    return df


def merge_probabilities(knn_df, rf_df, svm_df):
    dfs = [knn_df, rf_df, svm_df]
    for df in dfs:
        df.set_index(['fold_id', 'trace_id'], inplace=True)
    merged = pd.concat(dfs, axis=1, keys=['knn', 'rf', 'svm'])
    merged.reset_index(inplace=True)
    return merged


def ensemble_predict(row, method, class_labels):
    preds = []
    probas = []

    for clf in ['knn', 'rf', 'svm']:
        pred = row[(clf, 'pred_label')]
        preds.append(pred)
        proba = np.array([row[(clf, f'class_{c}')] for c in class_labels])
        probas.append(proba)

    if method == 'random':
        return random.choice(preds)

    elif method == 'confidence':
        confidences = [max(p) for p in probas]
        return preds[np.argmax(confidences)]

    elif method == 'p1p2diff':
        diffs = [np.sort(p)[-1] - np.sort(p)[-2] if len(p) > 1 else 0 for p in probas]
        return preds[np.argmax(diffs)]

    else:
        raise ValueError(f"Unknown ensemble method: {method}")


def main():
    parser = argparse.ArgumentParser(description="Ensemble Classifier")
    parser.add_argument('--knn_proba', required=True, help='Path to KNN probabilities CSV')
    parser.add_argument('--rf_proba', required=True, help='Path to RF probabilities CSV')
    parser.add_argument('--svm_proba', required=True, help='Path to SVM probabilities CSV')
    parser.add_argument('--method', required=True, choices=['random', 'confidence', 'p1p2diff'])
    args = parser.parse_args()

    output_path = f"ensemble_classifier_output_{args.method}.csv"

    knn_df = load_probabilities(args.knn_proba)
    rf_df = load_probabilities(args.rf_proba)
    svm_df = load_probabilities(args.svm_proba)

    merged = merge_probabilities(knn_df, rf_df, svm_df)

    class_labels = sorted([int(col.split('_')[1]) for col in knn_df.columns if col.startswith('class_')])

    merged['ensemble_pred'] = merged.apply(lambda row: ensemble_predict(row, args.method, class_labels), axis=1)

    y_true = merged[('knn', 'true_label')].astype(int).tolist()
    y_pred = merged['ensemble_pred'].astype(int).tolist()

    acc = accuracy_score(y_true, y_pred)
    print(f"\n✅ Ensemble Method: {args.method}")
    print(f"Accuracy: {acc:.4f}\n")
    print(classification_report(y_true, y_pred))

    merged['true_label'] = y_true
    merged['predicted_label'] = y_pred
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    merged.to_csv(output_path, index=False)
    print(f"\n📁 Saved ensemble predictions to: {output_path}")


if __name__ == '__main__':
    main()
