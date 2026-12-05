"""A pyfunc model that gives every entry the same score, for hot-swap tests."""

import mlflow.pyfunc
import pandas as pd


class ConstantModel(mlflow.pyfunc.PythonModel):
    def __init__(self, score: float):
        self.score = score

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        ids = sorted(model_input["posting_id"].unique())
        return pd.DataFrame({"posting_id": ids, "score": [float(self.score)] * len(ids)})

    def score_with_features(self, lines):
        out = self.predict(None, lines)
        return out, lines

    def explain_features(self, lines):
        return dict.fromkeys(lines["posting_id"])
