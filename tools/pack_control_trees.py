# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "lightgbm==4.6.0"]
# ///
"""Convert the frozen image-feature control models to the release's Metal forest layout."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np


def pack(paths, dest):
    nodes, values, roots = [], [], []

    def visit(t):
        i = len(nodes)
        nodes.append([-1, 0, 0, 0])
        values.append(0)
        if "leaf_value" in t:
            values[i] = t["leaf_value"]
        else:
            if t["decision_type"] != "<=":
                raise ValueError("Unsupported tree predicate")
            threshold = t["threshold"]
            v = np.float32(threshold)
            values[i] = np.nextafter(v, np.float32(-np.inf)) if float(v) > threshold else v
            nodes[i] = [t["split_feature"], visit(t["left_child"]), visit(t["right_child"]), 0]
        return i

    for path in paths:
        trees = lgb.Booster(model_file=str(path)).dump_model()["tree_info"]
        if len(trees) != 96:
            raise ValueError("Each control channel must have 96 trees")
        roots.extend(visit(tree["tree_structure"]) for tree in trees)
    np.savez_compressed(
        dest,
        nodes=np.asarray(nodes, np.int32),
        values=np.asarray(values, np.float32),
        roots=np.asarray(roots, np.int32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text_models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for arm in ["image", "hybrid_image"]:
        pack([args.text_models / f"{arm}-{i}.txt" for i in range(3)], args.output / f"{arm}.npz")
