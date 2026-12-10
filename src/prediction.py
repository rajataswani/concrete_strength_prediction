import numpy as np
import pandas as pd
from .data_loader import FEATURES

def predict_strength(model, values, bounds):
    if set(values) != set(FEATURES):
        raise ValueError('Supply exactly the eight named predictors.')
    row = pd.DataFrame([{k:float(values[k]) for k in FEATURES}])
    for k in FEATURES:
        v=row.at[0,k]; lo,hi=bounds[k]
        if not np.isfinite(v) or not lo<=v<=hi:
            raise ValueError(f'{k} must be within observed training range [{lo}, {hi}].')
    return float(model.predict(row)[0])
