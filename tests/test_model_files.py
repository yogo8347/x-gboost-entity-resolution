"""The shipped LightGBM models must load on every platform (no challenge data needed)."""
import json
import os

import lightgbm as lgb
import numpy as np
import pytest

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@pytest.mark.parametrize("name, trees, n_features", [("model.txt", 1486, 69), ("model2v12_lgb.txt", 600, 129)])
def test_shipped_model_loads_and_predicts(name, trees, n_features):
    path = os.path.join(DATA, name)
    # checked first: LightGBM aborts the whole Python process on a CRLF-converted model instead of raising
    with open(path, "rb") as f:
        assert b"\r" not in f.read(), f"{name} has CRLF line endings; see .gitattributes"
    m = lgb.Booster(model_file=path)
    assert (m.num_trees(), m.num_feature()) == (trees, n_features)
    p = m.predict(np.zeros((2, n_features)))
    assert ((p > 0) & (p < 1)).all()


def test_final_stage2_config_matches_its_model():
    with open(os.path.join(DATA, "stage2v12_final.json")) as f:
        n = len(json.load(f)["feats"])
    assert n == lgb.Booster(model_file=os.path.join(DATA, "model2v12_lgb.txt")).num_feature()
