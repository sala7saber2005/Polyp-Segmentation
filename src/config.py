# config.py
# The only place that reads configs/*.json. Every other file gets its settings here.
# The meaning of every setting, and why it was chosen, is in configs/README.md.


import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def read_json(path):
    """Read one JSON file."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
    """Write one JSON file, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


SETTINGS = read_json(CONFIG_DIR / "settings.json")
IMAGE_SIZE = tuple(SETTINGS["image_size"])                  # (width, height)
WORK_SIZE = tuple(SETTINGS["learning"]["work_size"])        # input size of D and F


def project_path(name):
    """Return an absolute path from the "paths" section of settings.json."""
    return PROJECT_ROOT / SETTINGS["paths"][name]


def load_pipeline_config(name):
    """
    Return all parameters of one pipeline as a dictionary.
    A file with "base" starts from the parameters of that pipeline and changes or adds
    only its own, so a shared value is written once.
    """
    data = read_json(CONFIG_DIR / f"{name}.json")
    base = load_pipeline_config(data["base"]) if "base" in data else {}
    return {**base, **data["config"]}


def load_final_config():
    """Return (pipeline name, parameters) of the final pipeline."""
    data = read_json(CONFIG_DIR / "final.json")
    return data["pipeline"], data["config"]


def save_final_config(name, notes):
    """Write every parameter of the chosen final pipeline to configs/final.json."""
    write_json(CONFIG_DIR / "final.json", {
        "pipeline": name, "config": load_pipeline_config(name), "notes": notes,
    })
