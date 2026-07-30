import os
from pathlib import Path

import yaml
from dotenv import load_dotenv


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_taxonomy(taxonomy_file: str) -> dict:
    with open(taxonomy_file) as f:
        return yaml.safe_load(f)


def load_all_taxonomies(config: dict) -> dict[str, dict]:
    taxonomies_dir = Path(config["taxonomies_dir"])
    taxonomies = {}
    for path in sorted(taxonomies_dir.glob("*.yaml")):
        taxonomy = load_taxonomy(path)
        taxonomies[path.stem] = taxonomy
    return taxonomies


def load_api_keys() -> dict[str, str]:
    load_dotenv()
    return {
        "openai": os.getenv("OPENAI_API_KEY", ""),
        "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),
    }
