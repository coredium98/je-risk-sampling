"""A pyfunc model that gives every entry the same score, for hot-swap tests."""

import mlflow.pyfunc
import pandas as pd

from jerisk.training.risk_model import EntryExplanation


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
        return {posting_id: EntryExplanation(None, False) for posting_id in lines["posting_id"]}
