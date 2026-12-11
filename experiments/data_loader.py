"""Verified experiment dataset reader for the shared trainer."""
import json
from pathlib import Path
from car_v2.contracts import Position
from car_v2.training import TrainingExample
from .data_pipeline import digest


def load_split(root, split):
    root = Path(root)
    if split not in ("train","val"):
        raise ValueError("Only development splits are registered")
    manifest = json.loads((root / "manifest.json").read_text())
    path = root / f"{split}.jsonl"
    meta = manifest["splits"][split]
    if digest(path) != meta["sha256"]:
        raise ValueError("Prepared data changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != meta["rows"]:
        raise ValueError("Split row count mismatch")
    examples = tuple(TrainingExample(r["sample_id"], r["game_id"],
                     Position(r["initial_fen"],tuple(r["moves"])),
                     r["target_action"],r["target_value"]) for r in rows)
    for example in examples:
        example.validate()
    return examples
