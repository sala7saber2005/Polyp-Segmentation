# experiment_log.py
# CSV tables and the shared experiment log (experiments/experiment_log.csv)


import csv
import json
from datetime import datetime

from src.config import project_path

LOG_PATH = project_path("experiments") / "experiment_log.csv"


def save_csv(rows, path):
    """Save a list of dictionaries with the same keys as a CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Read a CSV file as a list of dictionaries of strings."""
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def log_experiment(author, pipeline, stage, method, parameters, seed, seconds,
                   metric_name, metric_value):
    """Append one run to the experiment log."""
    count = len(read_csv(LOG_PATH)) if LOG_PATH.exists() else 0
    row = {
        "run_id": f"run_{count + 1:04d}",
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "author": author,
        "pipeline": pipeline,
        "stage": stage,
        "method": method,
        "parameters": json.dumps(parameters),
        "random_seed": seed,
        "processing_time_s": round(seconds, 4),
        "metric_name": metric_name,
        "metric_value": round(metric_value, 6),
    }
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if count == 0:
            writer.writeheader()
        writer.writerow(row)
