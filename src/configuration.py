"""Configuration validation without a Spark dependency."""
import json
from pathlib import Path


def load_config(path):
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_config(config)
    words = path.parent / config["stopwords"]
    config["stopwords_list"] = sorted({
        line.strip().lower() for line in words.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    })
    return config


def validate_config(c):
    for key in ("input", "output", "stopwords"):
        if not isinstance(c.get(key), str) or not c[key].strip():
            raise ValueError("Missing string setting: " + key)
    if not c["output"].startswith("hdfs://"):
        raise ValueError("Training output must be an explicitly versioned HDFS URI")
    if c["output"].rstrip("/") == c["input"].rstrip("/"):
        raise ValueError("Input and output must differ")
    for key in ("train_fraction", "inner_train_fraction"):
        if not 0 < c[key] < 1:
            raise ValueError(key + " must be between zero and one")
    for key in ("seed", "max_labels", "shuffle_partitions"):
        if type(c[key]) is not int or (key != "seed" and c[key] < 1):
            raise ValueError("Invalid integer: " + key)
    if c["features"]["vocab_size"] < 1 or c["features"]["min_df"] <= 0:
        raise ValueError("Invalid vocabulary settings")
    if c["lr"]["maxIter"] < 1 or c["lr"]["regParam"] < 0:
        raise ValueError("Invalid LR settings")
    if not 0 <= c["lr"]["elasticNetParam"] <= 1 or c["nb"]["smoothing"] <= 0:
        raise ValueError("Invalid regularization/smoothing")
