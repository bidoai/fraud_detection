"""Entry point for the fraud detection pipeline.

Usage
-----
    python main.py                          # full pipeline, KFold
    python main.py --no-kfold               # faster, no cross-validation
    python main.py --data path/to/data.csv  # custom data path
    python main.py --no-plot                # suppress all plots
    python main.py --epochs 50              # fewer NN training epochs
"""
import argparse
from fraud_detection.pipeline import run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection Pipeline")
    parser.add_argument(
        "--data", default="creditcard.csv",
        help="Path to creditcard.csv (default: %(default)s)"
    )
    parser.add_argument(
        "--no-kfold", action="store_true",
        help="Use non-KFold stacking (faster, higher variance)"
    )
    parser.add_argument(
        "--folds", type=int, default=10,
        help="Number of KFold splits (default: %(default)s)"
    )
    parser.add_argument(
        "--multiplier", type=int, default=9,
        help="Non-fraud to fraud ratio for undersampling (default: %(default)s)"
    )
    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Neural network training epochs (default: %(default)s)"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Suppress all plots"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        data_path=args.data,
        use_kfold=not args.no_kfold,
        n_fold=args.folds,
        undersample_multiplier=args.multiplier,
        nn_epochs=args.epochs,
        plot=not args.no_plot,
    )
