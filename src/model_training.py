"""Train and select on training data only. Identical predictor rows stay together."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from .data_loader import FEATURES, TARGET
SEED = 42

def split_data(df):
    X, y = df[FEATURES], df[TARGET]
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(X,y,groups))
    assert not set(groups[tr]) & set(groups[te])
    return X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te], groups[tr]

def train_models(X, y, groups):
    cv = GroupKFold(n_splits=5)
    specs = {
      'Linear Regression': (make_pipeline(StandardScaler(), LinearRegression()), {}),
      'Decision Tree': (DecisionTreeRegressor(random_state=SEED), {'max_depth':[5,10,None], 'min_samples_leaf':[1,3]}),
      'Random Forest': (RandomForestRegressor(n_estimators=180,random_state=SEED,n_jobs=1), {'max_features':[.7,1.0], 'min_samples_leaf':[1,2,4]}),
      'Gradient Boosting': (GradientBoostingRegressor(random_state=SEED), {'n_estimators':[150,300], 'max_depth':[2,3], 'learning_rate':[.05,.1]})
    }
    scoring = {'RMSE':'neg_root_mean_squared_error','MAE':'neg_mean_absolute_error','R2':'r2'}
    models, records = {}, []
    for name,(model,grid) in specs.items():
        search = GridSearchCV(model,grid,cv=cv,scoring=scoring,refit='RMSE',n_jobs=2,error_score='raise')
        search.fit(X,y,groups=groups)
        i=search.best_index_; r=search.cv_results_
        models[name]=search.best_estimator_
        records.append({'Model':name,'CV RMSE':-r['mean_test_RMSE'][i],'CV RMSE SD':r['std_test_RMSE'][i], 'CV MAE':-r['mean_test_MAE'][i],'CV R2':r['mean_test_R2'][i], 'Parameters':str(search.best_params_)})
    scores=pd.DataFrame(records).sort_values('CV RMSE').reset_index(drop=True)
    return models,scores,scores.iloc[0]['Model']
