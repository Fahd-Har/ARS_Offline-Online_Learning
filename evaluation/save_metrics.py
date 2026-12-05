import csv
import numpy as np
from pathlib import Path

# Get File Paths
METRICS_DIR = Path(__file__).resolve().parent / "metrics"
ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / 'checkpoints'

def save_training_metrics(result, experiment_name):

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Episode-level metrics
    episode_path = METRICS_DIR / f"{experiment_name}_episodes.csv"

    scores = result["returns"]
    steps = result["interactions"]

    with episode_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "online_steps",
            "score",
            "average_score",
            "best_score"
        ])

        running_total = 0
        best_score = float("-inf")

        for i, (score, step) in enumerate(zip(scores, steps), start=1):
            running_total += score
            best_score = max(best_score, score)

            writer.writerow([
                i,
                step,
                score,
                running_total / i,
                best_score
            ])

    # Evaluation checkpoint metrics
    evaluation_path = METRICS_DIR / f"{experiment_name}_evaluation.csv"

    with evaluation_path.open("w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "online_steps",
            "mean_return",
            "std_return",
            "best_mean_return"
        ])

        best_mean = float("-inf")

        for step, mean, std in zip(
            result["eval_steps"],
            result["eval_means"],
            result["eval_stds"]
        ):
            best_mean = max(best_mean, mean)

            writer.writerow([
                step,
                mean,
                std,
                best_mean
            ])

    print(f"Metrics saved to: {METRICS_DIR}")

def save_ood_metrics(name, monitor, threshold, batch_size=100):
    METRICS_DIR.mkdir(exist_ok=True)
    errors = np.asarray(monitor.errors, dtype=float)
    with (METRICS_DIR / f'{name}_ood_batches.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['online_steps', 'mean_prediction_error', 'ood_flag_rate', 'ood_threshold'])
        for end in range(batch_size, len(errors) + 1, batch_size):
            batch = errors[end-batch_size:end]
            w.writerow([end, float(batch.mean()), float((batch > threshold).mean()), threshold])
    return errors