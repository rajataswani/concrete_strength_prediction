"""Acquire and validate the original UCI dataset, not a substitute."""
import pandas as pd
import numpy as np
FEATURES = ['Cement','Blast Furnace Slag','Fly Ash','Water','Superplasticizer','Coarse Aggregate','Fine Aggregate','Age']
TARGET = 'Concrete compressive strength'
URL = 'https://archive.ics.uci.edu/static/public/165/data.csv'

def load_data():
    errors = []
    try:
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=165)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        return validate(df), 'ucimlrepo: UCI ID 165'
    except Exception as exc:
        errors.append(str(exc))
    try:
        return validate(pd.read_csv(URL)), URL
    except Exception as exc:
        errors.append(str(exc))
    raise RuntimeError('Both official UCI retrieval methods failed. Check internet access. ' + ' | '.join(errors))

def validate(df):
    expected = FEATURES + [TARGET]
    normalized = {c.strip().casefold(): c for c in df.columns}
    if set(normalized) != {c.casefold() for c in expected} or df.shape != (1030,9):
        raise ValueError(f'Unexpected UCI schema or shape: {df.shape}, {list(df.columns)}')
    df = df[[normalized[c.casefold()] for c in expected]].copy()
    df.columns = expected
    df = df.apply(pd.to_numeric, errors='raise').astype(float)
    if df.isna().any().any() or not np.isfinite(df.to_numpy()).all():
        raise ValueError('Unexpected missing or non-finite values; investigate before fitting.')
    if (df[FEATURES] < 0).any().any() or (df['Age'] <= 0).any() or (df[TARGET] <= 0).any():
        raise ValueError('Unexpected negative ingredients or nonpositive age/strength.')
    return df
