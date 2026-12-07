import sys
from pathlib import Path
import argparse

# WSL-safe: Add project root to Python module search path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Task imports
import sheet_1.task_1 as task1
import sheet_1.task_2a as task2a
import sheet_1.task_2b as task2b
import sheet_1.task_2f as task2f
import sheet_1.task_2c_2d_2e as task2cde
import sheet_1.task_3 as task3
import sheet_2.task_1 as latency_measurement
import sheet_2.task_2 as network_traces_collection
import sheet_3.task_2 as feature_generation_from_traces
import sheet_3.task_3 as deep_learning_classifier
import sheet_4.task_1a as kfold_split
import sheet_4.task_1a_pp as data_preprocessing
import sheet_4.task_1b_knn as knn_classifier
import sheet_4.task_1b_rf as random_forest_classifier
import sheet_4.task_1b_svm as svm_classifier
import sheet_4.task_1b_ensemble as ensemble_voting
import sheet_4.task_2_plots as evaluation_plots
import sheet_4.task_3ab as venn_diagram_analysis
import sheet_4.task_3c as runtime_memory_comparison
import sheet_5.task_1_knn as sheet5_knn
import sheet_5.task_1_rf as sheet5_rf
import sheet_5.task_1_svm as sheet5_svm
import sheet_5.task_1_plots as sheet5_feature_plots
import sheet_5.task_2 as sheet5_cnn


def main():
    parser = argparse.ArgumentParser(
        description="""
    📦 Toolbox for Fingerprinting Tor Onion Services

    Usage:
      python toolbox.py -s <task_keyword> [arguments]

    ───────────────────────────────────────────────────────
    Task: s2_task2_trace_collection
    ───────────────────────────────────────────────────────
    Arguments:
      --mode     (int)    : Mode of trace collection
                             1=wget+Tor, 2=wget, 3=browser+Tor, 4=browser
      --limit    (int)    : Number of URLs per type (clearnet/onion) to visit
      --timeout  (int)    : Timeout per visit in seconds (default: 30)
      --visits   (int)    : Number of visits per URL (default: 3)

    ───────────────────────────────────────────────────────
    Task: s3_task3_deep_learning
    ───────────────────────────────────────────────────────
    Arguments:
      --trace_length (int) : Number of Tor cells per trace (required)
      --traces_path  (str) : Path to .trace files (required)

    ───────────────────────────────────────────────────────
    Task: s4_task1_kfold_split
    ───────────────────────────────────────────────────────
    Arguments:
      --input_mode        (str)   : Input format ('csv' or 'trace') [required]
      --csv               (str)   : Path to input CSV file (for input_mode=csv)
      --trace_dir         (str)   : Path to directory with .trace files (for input_mode=trace)
      --scenario          (str)   : Evaluation scenario ('closed' or 'open') [required]
      --fp_per_website    (int)   : # of fingerprints per class (for closed-world)
      --target_url        (str)   : Target website domain (for open-world)
      --total_websites    (int)   : Total # of sites including target (for open-world)
      --kfold             (int)   : Number of folds (default: 3)

    ───────────────────────────────────────────────────────
    Task: s4_task1b_svm / s4_task1b_knn / s4_task1b_rf
    ───────────────────────────────────────────────────────
    Arguments:
      --train_csv               (str)  : Path to training CSV [required]
      --test_csv                (str)  : Path to testing CSV [required]
      --scenario                (str)  : 'closed' or 'open' [required]
      --mode                    (str)  : 'tune' (grid search) or 'eval' (fixed params)
      --scaling                 (str)  : 'standard', 'minmax', or 'none' (default: standard)
      --fingerprints_per_class (int)  : # of fingerprints per class (for closed-world)
      --websites_total          (int)  : Total websites (for open-world)
      --param_file              (str)  : JSON file with best params (required for eval mode)
      
    ───────────────────────────────────────────────────────
    Task: s4_task1b_ensemble
    ───────────────────────────────────────────────────────
    Arguments:
      --knn_proba (str)  : Path to k-NN probability prediction CSV
      --rf_proba  (str)  : Path to Random Forest probability prediction CSV
      --svm_proba (str)  : Path to SVM probability prediction CSV
      --method    (str)  : Voting method to use [random, confidence, p1p2diff]
    
    ───────────────────────────────────────────────────────
    Task: s5_task1_feature_importance
    ───────────────────────────────────────────────────────
    Arguments:
      --csv_path     (str)   : Path to feature CSV
      --model        (str)   : One of 'knn', 'svm', 'rf'
      --subset_eval  (flag)  : Evaluate model on top-N subsets of features
    
    ───────────────────────────────────────────────────────
    Task: s5_task2_cnn_classification
    ───────────────────────────────────────────────────────
    Arguments:
      --trace_length (int)   : Length of input traces
      --kfold_dir    (str)   : Folder containing k-fold trace files
      --scenario     (str)   : 'closed' or 'open'
      --target_site  (str)   : Target domain for open-world (optional)
""",
        formatter_class=argparse.RawTextHelpFormatter
    )

    parser.add_argument(
        "-s", "--subtask", required=True, help="Select one of the following subtasks:\n\n"
        "  s1_task1_collect_domains       → Task Sheet 1 – Task 1: Tranco sampling\n"
        "  s1_task2_validate_urls         → Task Sheet 1 – Task 2a: Validate URLs via Tor\n"
        "  s1_task2_find_onions           → Task Sheet 1 – Task 2b: Detect onion addresses\n"
        "  s1_task2_stats_summary         → Task Sheet 1 – Task 2f: Domain/Onion statistics\n"
        "  s1_task2_analyze_resources     → Task Sheet 1 – Task 2c/2d/2e: Scrape resources + protocols\n"
        "  s1_task3_plot_analysis         → Task Sheet 1 – Task 3a/3b/3c: Plot CDF/CCDF\n"
        "  s2_task1_latency_measure       → Task Sheet 2 – Task 1: TTFB/TTLB + Tor circuits\n"
        "  s2_task2_trace_collection      → Task Sheet 2 – Task 2: Tor cell trace + PCAP capture\n"
        "  s3_task2_features_collection   → Task Sheet 3 – Task 2: Generation of Features\n"
        "  s3_task3_deep_learning         → Task Sheet 3 – Task 3: Deep Learning based classifier\n"
        "  s4_task1a_dataset_preprocess   → Task Sheet 4 – Task 1a: Pre-processing dataset\n"
        "  s4_task1a_split_kfold          → Task Sheet 4 – Task 1a: Split traces/CSV into k-fold\n"
        "  s4_task1b_knn                  → Task Sheet 4 – Task 1b: k-NN classifier\n"
        "  s4_task1b_rf                   → Task Sheet 4 – Task 1b: Random Forest classifier\n"
        "  s4_task1b_svm                  → Task Sheet 4 – Task 1b: SVM classifier\n"
        "  s4_task1b_ensemble             → Task Sheet 4 – Task 1b: Ensemble Voting\n"
        "  s4_task2_metric_plots          → Task Sheet 4 – Task 2: Accuracy/F1/Recall plots\n"
        "  s4_task3ab_venn_error_sets     → Task Sheet 4 – Task 3a/3b: Venn error plots\n"
        "  s4_task3c_runtime_memory       → Task Sheet 4 – Task 3c: Runtime and memory plot\n"
        "  s5_task1_knn_importance        → Task Sheet 5 – Task 1a: Feature importance + subset eval (k-NN)\n"
        "  s5_task1_rf_importance         → Task Sheet 5 – Task 1a: Feature importance + subset eval (RF)\n"
        "  s5_task1_svm_importance        → Task Sheet 5 – Task 1a: Feature importance + subset eval (SVM)\n"
        "  s5_task1_feature_plots         → Task Sheet 5 – Task 1b: Feature importance & subset plots\n"
        "  s5_task2_cnn_classification    → Task Sheet 5 – Task 2: CNN-based classifier (raw traces)\n"

    )

    known_args, remaining_args = parser.parse_known_args()
    subtask = known_args.subtask

    if subtask == "s2_task2_trace_collection":
        parser.add_argument("--limit", type=int)
        parser.add_argument("--timeout", type=int)
        parser.add_argument("--visits", type=int)
        parser.add_argument("--mode", type=int, choices=[1, 2, 3, 4])

    elif subtask == "s3_task3_deep_learning":
        parser.add_argument("--trace_length", type=int, required=True)
        parser.add_argument("--traces_path", type=str, required=True)

    elif subtask == "s4_task1a_split_kfold":
        parser.add_argument("--input_mode", choices=["csv", "trace"], required=True)
        parser.add_argument("--scenario", choices=["closed", "open"], required=True)
        parser.add_argument("--csv", type=str)
        parser.add_argument("--trace_dir", type=str)
        parser.add_argument("--fp_per_website", type=int)
        parser.add_argument("--target_url", type=str)
        parser.add_argument("--total_websites", type=int)
        parser.add_argument("--kfold", type=int, default=3)

    elif subtask == "s4_task1b_knn" or subtask == "s4_task1b_rf" or subtask == "s4_task1b_svm":
        parser.add_argument("--train_csv", required=True)
        parser.add_argument("--test_csv", required=True)
        parser.add_argument("--scenario", choices=["closed", "open"], required=True)
        parser.add_argument("--mode", choices=["tune", "eval"], required=True)
        parser.add_argument("--scaling", choices=["standard", "minmax", "none"], default="standard")
        parser.add_argument("--fingerprints_per_class", type=int)
        parser.add_argument("--websites_total", type=int)
        parser.add_argument("--param_file", type=str)

    elif subtask == "s4_task1b_ensemble":
        parser.add_argument("--knn_proba", required=True)
        parser.add_argument("--rf_proba", required=True)
        parser.add_argument("--svm_proba", required=True)
        parser.add_argument("--method", required=True, choices=["random", "confidence", "p1p2diff"])

    elif subtask in ["s5_task1_knn_importance", "s5_task1_rf_importance", "s5_task1_svm_importance"]:
        parser.add_argument("--mode", required=True, choices=["importance", "subset_eval"])
        parser.add_argument("--train_csv", required=True)
        parser.add_argument("--test_csv", help="Only required for subset_eval")
        parser.add_argument("--scaling", choices=["standard", "minmax", "none"], default="standard")
        parser.add_argument("--fingerprints_per_class", type=int, required=True)
        parser.add_argument("--importance_file", help="Required for subset_eval")
        parser.add_argument("--param_file", help="Required for subset_eval")

    elif subtask == "s5_task2_cnn_classification":
        parser.add_argument("--trace_length", type=int, required=True)
        parser.add_argument("--kfold_dir", type=str, required=True)
        parser.add_argument("--scenario", choices=["closed", "open"], required=True)
        parser.add_argument("--target_site", type=str, help="Only required for open-world")

    args = parser.parse_args()

    if subtask == "s1_task1_collect_domains":
        task1.main()

    elif subtask == "s1_task2_validate_urls":
        task2a.main()

    elif subtask == "s1_task2_find_onions":
        task2b.main()

    elif subtask == "s1_task2_stats_summary":
        task2f.main()

    elif subtask == "s1_task2_analyze_resources":
        task2cde.main()

    elif subtask == "s1_task3_plot_analysis":
        task3.main()

    elif subtask == "s2_task1_latency_measure":
        latency_measurement.main()

    elif subtask == "s2_task2_trace_collection":
        sys.argv = [
            "toolbox.py",
            "--mode", str(args.mode or 1),
            "--limit", str(args.limit or 10),
            "--timeout", str(args.timeout or 30),
            "--visits", str(args.visits or 3)
        ]
        network_traces_collection.main()

    elif subtask == "s3_task2_features_collection":
        feature_generation_from_traces.main()

    elif subtask == "s3_task3_deep_learning":
        sys.argv = [
            "toolbox.py",
            "--trace_length", str(args.trace_length),
            "--traces_path", args.traces_path
        ]
        deep_learning_classifier.main()

    elif subtask == "s4_task1a_dataset_preprocess":
        data_preprocessing.main()

    elif subtask == "s4_task1a_split_kfold":
        sys.argv = [
            "toolbox.py",
            "--input_mode", args.input_mode,
            "--scenario", args.scenario,
            "--kfold", str(args.kfold)
        ]
        if args.input_mode == "csv":
            sys.argv += ["--csv", args.csv]
        if args.input_mode == "trace":
            sys.argv += ["--trace_dir", args.trace_dir]
        if args.scenario == "closed":
            sys.argv += ["--fp_per_website", str(args.fp_per_website)]
        elif args.scenario == "open":
            sys.argv += [
                "--target_url", args.target_url,
                "--total_websites", str(args.total_websites)
            ]
        kfold_split.main()

    elif subtask == "s4_task1b_knn":
        sys.argv = [
            "toolbox.py",
            "--train_csv", args.train_csv,
            "--test_csv", args.test_csv,
            "--scenario", args.scenario,
            "--mode", args.mode,
            "--scaling", args.scaling
        ]
        if args.fingerprints_per_class:
            sys.argv += ["--fingerprints_per_class", str(args.fingerprints_per_class)]
        if args.websites_total:
            sys.argv += ["--websites_total", str(args.websites_total)]
        if args.param_file:
            sys.argv += ["--param_file", args.param_file]
        knn_classifier.main()

    elif subtask == "s4_task1b_rf":
        sys.argv = [
            "toolbox.py",
            "--train_csv", args.train_csv,
            "--test_csv", args.test_csv,
            "--scenario", args.scenario,
            "--mode", args.mode,
            "--scaling", args.scaling
        ]
        if args.fingerprints_per_class:
            sys.argv += ["--fingerprints_per_class", str(args.fingerprints_per_class)]
        if args.websites_total:
            sys.argv += ["--websites_total", str(args.websites_total)]
        if args.param_file:
            sys.argv += ["--param_file", args.param_file]
        random_forest_classifier.main()
    elif subtask == "s4_task1b_svm":
        sys.argv = [
            "toolbox.py",
            "--train_csv", args.train_csv,
            "--test_csv", args.test_csv,
            "--scenario", args.scenario,
            "--mode", args.mode,
            "--scaling", args.scaling
        ]
        if args.fingerprints_per_class:
            sys.argv += ["--fingerprints_per_class", str(args.fingerprints_per_class)]
        if args.websites_total:
            sys.argv += ["--websites_total", str(args.websites_total)]
        if args.param_file:
            sys.argv += ["--param_file", args.param_file]
        svm_classifier.main()
    elif subtask == "s4_task1b_ensemble":
        sys.argv = [
            "toolbox.py",
            "--knn_proba", args.knn_proba,
            "--rf_proba", args.rf_proba,
            "--svm_proba", args.svm_proba,
            "--method", args.method
        ]
        ensemble_voting.main()
    elif subtask == "s4_task2_metric_plots":
        evaluation_plots.main()
    elif subtask == "s4_task3ab_venn_error_sets":
        venn_diagram_analysis.main()
    elif subtask == "s4_task3c_runtime_memory":
        runtime_memory_comparison.main()

    elif subtask == "s5_task1_knn_importance":
        sheet5_knn.main()

    elif subtask == "s5_task1_rf_importance":
        sheet5_rf.main()

    elif subtask == "s5_task1_svm_importance":
        sheet5_svm.main()

    elif subtask == "s5_task1_feature_plots":
        sheet5_feature_plots.main()

    elif subtask == "s5_task2_cnn_classification":
        if args.scenario == "open" and not args.target_site:
            raise ValueError("You must provide --target_site for open-world experiments.")
        sheet5_cnn.main(args.trace_length, args.kfold_dir, args.scenario, args.target_site)

    else:
        print("❌ Unknown subtask. Use -h to see available options.")

if __name__ == "__main__":
    main()
