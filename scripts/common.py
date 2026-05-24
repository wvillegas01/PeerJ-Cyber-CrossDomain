import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_config_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="config/config.example.json",
        help="Path to JSON configuration file.",
    )
    return parser.parse_args()


def load_config(config_path):
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["base_path"] = str(Path(cfg["base_path"]))
    cfg["output_root"] = str(Path(cfg.get("output_root", Path(cfg["base_path"]) / "PeerJ-CrossDomain-Outputs")))
    return cfg


def stage_dir(cfg, stage_name):
    path = Path(cfg["output_root"]) / stage_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_file(base_path, keyword):
    base = Path(base_path)
    for path in base.rglob("*.csv"):
        if any(part.lower().startswith("resultados") for part in path.parts):
            continue
        if keyword.lower() in path.name.lower():
            return path
    return None


def dataset_paths(cfg):
    paths = {}
    for name, meta in cfg["datasets"].items():
        path = find_file(cfg["base_path"], meta["keyword"])
        if path is None:
            raise FileNotFoundError(f"Could not find dataset {name} using keyword {meta['keyword']}")
        paths[name] = path
    return paths
