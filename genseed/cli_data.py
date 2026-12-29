"""Read built-in and JSONL CLI dataset splits."""
import json

from .train.training import Document


def read_data(directory):
    if directory is None:
        return {
            "train": [Document("나무가 자라요. 나무가 자라요. 새가 앉아요.", "demo-korean"),
                      Document("바람이 불어요. 하늘이 맑아요. 바람이 불어요.", "demo-korean"),
                      Document("A small tree grows. A bird sits in the tree.", "demo-english")],
            "validation": [Document("나무가 자라요. 바람이 불어요.", "demo-korean-validation")],
            "test": [Document("작은 나무 위에 새가 앉아요.", "demo-korean-test"),
                     Document("Birds sing in the wind.", "demo-english-test")],
        }
    splits = {}
    for name in ("train", "validation", "test"):
        lines = (directory / f"{name}.jsonl").read_text(encoding="utf-8-sig").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        splits[name] = [Document(**row) if "text" in row else Document.from_pair(**row)
                        for row in rows]
    return splits
