"""Training-only follow-up experiments and descriptive held-out error analysis."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_validate, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data_loader import load_data
from .model_training import split_data


def engineered_features(X):
    out = X.copy()
    binder = X['Cement'] + X['Blast Furnace Slag'] + X['Fly Ash']
    out['Total binder'] = binder
    out['Water/cement'] = X['Water'] / X['Cement']
    out['Water/binder'] = X['Water'] / binder
    out['Log age'] = np.log1p(X['Age'])
    return out


def strength_errors(root='.'):
    results = Path(root) / 'results'
    p = pd.read_csv(results / 'test_predictions.csv')
    p['Band'] = pd.cut(p.Observed, [0,25,50,np.inf], right=False,
                       labels=['Below 25','25 to below 50','50 and above'])
    import json
    selected = json.loads((results/'metadata.json').read_text())['selected']
    p['Error'] = p[selected] - p.Observed
    summary = p.groupby('Band', observed=True).Error.agg(
        N='size', MAE=lambda x: x.abs().mean(),
        RMSE=lambda x: np.sqrt(np.mean(x**2)), Bias='mean').reset_index()
    summary.to_csv(results / 'strength_band_errors.csv', index=False)
    ax = summary.plot.bar(x='Band', y='RMSE', legend=False, rot=0, color='#346b91')
    ax.set(ylabel='RMSE (MPa)', xlabel='Observed strength (MPa)', title=f'{selected}: error by strength range')
    for bar, n in zip(ax.patches, summary.N):
        ax.annotate(f'n={n}', (bar.get_x()+bar.get_width()/2,bar.get_height()), ha='center', va='bottom')
    ax.figure.tight_layout()
    ax.figure.savefig(results/'figures'/'13_strength_band_errors.png', dpi=160)
    plt.close(ax.figure)
    return summary


def run_training_experiments(root='.', df=None):
    results = Path(root)/'results'
    if df is None:
        df, _ = load_data()
    X, _, y, _, groups = split_data(df)
    cv = GroupKFold(n_splits=5)
    gb = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=.1, random_state=42)
    linear = make_pipeline(StandardScaler(), LinearRegression())
    fold_rows = []
    def score(model, data, experiment, variant):
        s = cross_validate(model, data, y, groups=groups, cv=cv,
            scoring='neg_root_mean_squared_error', return_train_score=True, n_jobs=2)
        for i, (tr, va) in enumerate(zip(s['train_score'], s['test_score'])):
            fold_rows.append({'Experiment':experiment,'Variant':variant,'Fold':i+1,'Train RMSE':-tr,'Validation RMSE':-va})
        return {'CV RMSE':-s['test_score'].mean(), 'CV SD':s['test_score'].std(), 'Train RMSE':-s['train_score'].mean()}
    rows = []
    for name, model in [('Linear Regression',linear),('Gradient Boosting',gb)]:
        for variant, data in [('Original',X),('Engineered',engineered_features(X))]:
            rows.append({'Model':name,'Features':variant,**score(model,data,'Feature engineering',name+' / '+variant)})
    pd.DataFrame(rows).to_csv(results/'feature_engineering.csv',index=False)
    rows = [{'Removed':'No removal',**score(gb,X,'Ablation','No removal')}]
    for feature in X.columns:
        rows.append({'Removed':feature,**score(gb,X.drop(columns=feature),'Ablation',feature)})
    pd.DataFrame(rows).to_csv(results/'feature_ablation.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(results/'extension_fold_scores.csv',index=False)
    rows=[]
    for name, model in [('Linear Regression',linear),('Gradient Boosting',gb)]:
        for fraction in [.2,.4,.6,.8,1.]:
            for fold,(tr,va) in enumerate(cv.split(X,y,groups)):
                if fraction<1:
                    sub,_=next(GroupShuffleSplit(n_splits=1,train_size=fraction,random_state=42+fold).split(X.iloc[tr],y.iloc[tr],groups[tr]))
                    tr=tr[sub]
                fit=clone(model).fit(X.iloc[tr],y.iloc[tr])
                rmse=lambda idx: np.sqrt(np.mean((fit.predict(X.iloc[idx])-y.iloc[idx])**2))
                rows.append({'Model':name,'Fraction':fraction,'Fold':fold,'Training rows':len(tr),'Train RMSE':rmse(tr),'Validation RMSE':rmse(va)})
    curves=pd.DataFrame(rows); curves.to_csv(results/'learning_curves.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    for name, frame in curves.groupby('Model'):
        avg=frame.groupby('Fraction').mean(numeric_only=True)
        for col,style in [('Train RMSE','--'),('Validation RMSE','-')]:
            ax.plot(avg['Training rows'],avg[col],style,marker='o',label=f'{name}: {col}')
    ax.set(xlabel='Mean training samples',ylabel='RMSE (MPa)'); ax.legend();fig.tight_layout()
    fig.savefig(results/'figures'/'14_learning_curves.png',dpi=160);plt.close(fig)
    eng = pd.read_csv(results/'feature_engineering.csv')
    abl = pd.read_csv(results/'feature_ablation.csv')
    abl['RMSE change'] = abl['CV RMSE'] - abl.loc[abl.Removed.eq('No removal'),'CV RMSE'].iloc[0]
    abl.to_csv(results/'feature_ablation.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4))
    eng.pivot(index='Model',columns='Features',values='CV RMSE').plot.bar(ax=ax,rot=0)
    ax.set(ylabel='Mean CV RMSE (MPa)',title='Original versus engineered features');fig.tight_layout();fig.savefig(results/'figures'/'15_feature_engineering.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    abl[abl.Removed.ne('No removal')].sort_values('RMSE change').plot.barh(x='Removed',y='RMSE change',legend=False,ax=ax)
    ax.axvline(0,color='black',linewidth=.8);ax.set(xlabel='Change in mean CV RMSE (MPa)',title='Retraining after removing one predictor');fig.tight_layout();fig.savefig(results/'figures'/'16_ablation.png',dpi=160);plt.close(fig)
    for name in ['feature_engineering','feature_ablation','learning_curves']:
        print(name, '\n', pd.read_csv(results/f'{name}.csv').to_string(index=False))


if __name__ == '__main__':
    strength_errors()
    run_training_experiments()
