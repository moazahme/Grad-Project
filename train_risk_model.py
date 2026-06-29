"""
Training Entry Point — Sprint Risk Decision Tree

Offline script that wires the ML layers together to produce the trained model:

    synthetic data  ->  ML preparation dataset  ->  Decision Tree  ->  saved model

Run from the project root:

    python train_risk_model.py [n_synthetic] [seed]

It generates clearly-flagged synthetic sprints (stored separately from real
history), combines them with any real saved sprints, builds the dataset via the ML
preparation layer, validates it, trains and evaluates a Decision Tree, and saves
the model plus metadata. No existing analytics are modified.
"""

import sys

from core.ml_dataset import (
    build_dataset,
    dataset_statistics,
    save_dataset_csv,
    validate_dataset,
)
from core.ml_model import train_and_save
from core.ml_synthetic import generate_synthetic_records, save_synthetic_history


def main(n_synthetic: int = 300, seed: int = 42) -> None:
    """
    Generate data, build the dataset, train, evaluate, and save the model.

    Args:
        n_synthetic: Number of synthetic sprints to generate.
        seed: Random seed for reproducibility.
    """
    print(f"[1/5] Generating {n_synthetic} synthetic sprint records (seed={seed})...")
    synthetic = generate_synthetic_records(n_synthetic, seed)
    syn_path = save_synthetic_history(synthetic)
    print(f"      Saved synthetic history -> {syn_path}")

    # Combine synthetic data with any real sprint history (kept separate on disk).
    from utils.history_storage import load_sprint_history
    real = load_sprint_history()
    records = synthetic + real
    print(f"      Records for training: {len(synthetic)} synthetic + {len(real)} real "
          f"= {len(records)} total")

    print("[2/5] Building ML dataset via the preparation layer...")
    rows = build_dataset(records)
    csv_path = save_dataset_csv(rows=rows)
    print(f"      Dataset rows: {len(rows)}  |  CSV -> {csv_path}")

    print("[3/5] Validating dataset...")
    validation = validate_dataset(rows)
    print(f"      is_valid={validation['is_valid']}  errors={len(validation['errors'])}  "
          f"warnings={len(validation['warnings'])}")
    for error in validation['errors']:
        print(f"        ERROR: {error}")

    stats = dataset_statistics(rows)
    print(f"      Class balance: {stats['class_balance']}  |  ready={stats['readiness']['ready']}")

    if not validation['is_valid']:
        print("      Aborting: dataset failed validation.")
        sys.exit(1)

    print("[4/5] Training Decision Tree classifier...")
    report = train_and_save(rows)
    meta = report['metadata']
    ev = meta['evaluation']

    print("[5/5] Evaluation:")
    if ev.get('sufficient'):
        print(f"      Accuracy : {ev['accuracy']:.3f}")
        print(f"      Precision: {ev['precision_macro']:.3f} (macro)")
        print(f"      Recall   : {ev['recall_macro']:.3f} (macro)")
        print(f"      F1-score : {ev['f1_macro']:.3f} (macro)")
        print(f"      Labels   : {ev['labels']}")
        print("      Confusion matrix (rows=true, cols=pred):")
        for label, row in zip(ev['labels'], ev['confusion_matrix']):
            print(f"        {label:>7}: {row}")
    else:
        print(f"      {ev.get('message')}")

    print(f"\nModel saved   -> {report['paths']['model_path']}")
    print(f"Metadata saved -> {report['paths']['metadata_path']}")
    print(f"Trained at     -> {meta['training_timestamp']}")


if __name__ == "__main__":
    args = sys.argv[1:]
    n = int(args[0]) if len(args) >= 1 else 300
    s = int(args[1]) if len(args) >= 2 else 42
    main(n, s)
