from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from .data_loader import FEATURES,TARGET

sns.set_theme(style='whitegrid', palette='colorblind')

def save(fig, folder, name):
    path=Path(folder)/f'{name}.png'; path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig); return path

def eda(df,folder):
    units={k:'kg/m³' for k in FEATURES}; units.update({'Age':'days',TARGET:'MPa'})
    fig,ax=plt.subplots(figsize=(7,4)); ax.hist(df[TARGET],bins=25,edgecolor='white'); ax.set(xlabel='Compressive strength (MPa)',title='Training strength distribution'); save(fig,folder,'01_target')
    fig,axes=plt.subplots(2,4,figsize=(15,7));
    for k,ax in zip(FEATURES,axes.flat):
        ax.hist(df[k],bins=20,edgecolor='white'); ax.set(xlabel=f'{k} ({units[k]})')
    fig.tight_layout(); save(fig,folder,'02_features')
    fig,ax=plt.subplots(figsize=(10,8)); sns.heatmap(df.corr(),annot=True,fmt='.2f',cmap='vlag',center=0,vmin=-1,vmax=1,ax=ax); save(fig,folder,'03_correlation')
    fig,axes=plt.subplots(2,3,figsize=(14,8));
    for k,ax in zip(['Cement','Water','Age','Blast Furnace Slag','Fly Ash','Superplasticizer'],axes.flat):
        sns.scatterplot(data=df,x=k,y=TARGET,alpha=.55,s=18,ax=ax); ax.set(xlabel=f'{k} ({units[k]})',ylabel='Strength (MPa)')
    fig.tight_layout(); save(fig,folder,'04_relationships')
    axes=pd.plotting.scatter_matrix(df[['Cement','Water','Age',TARGET]],figsize=(10,10),alpha=.45,diagonal='hist',hist_kwds={'bins':20}); save(axes[0,0].figure,folder,'05_pairwise')
    fig,axes=plt.subplots(3,3,figsize=(13,9));
    for k,ax in zip(FEATURES+[TARGET],axes.flat):
        ax.boxplot(df[k],vert=False); ax.set(xlabel=f'{k} ({units[k]})')
    fig.tight_layout(); save(fig,folder,'06_boxplots')

def evaluate(models, X, y, folder):
    rows=[]; predictions={}
    for name,model in models.items():
        p=model.predict(X); predictions[name]=p; mse=mean_squared_error(y,p)
        rows.append({'Model':name,'MAE':mean_absolute_error(y,p),'MSE':mse,'RMSE':np.sqrt(mse),'R2':r2_score(y,p)})
    metrics=pd.DataFrame(rows).sort_values('RMSE').reset_index(drop=True)
    for metric in ['MAE','RMSE','R2']:
        fig,ax=plt.subplots(figsize=(8,4)); ax.barh(metrics['Model'],metrics[metric]); ax.invert_yaxis(); ax.set(xlabel=metric+(' (MPa)' if metric!='R2' else ''),title=f'Held-out test {metric}'); save(fig,folder,f'07_{metric}')
    for kind in ['actual','residual_hist','residual_scatter']:
        fig,axes=plt.subplots(2,2,figsize=(10,8))
        for (name,p),ax in zip(predictions.items(),axes.flat):
            residual=y.to_numpy()-p
            if kind=='actual':
                ax.scatter(y,p,s=13,alpha=.65); lo=min(y.min(),p.min()); hi=max(y.max(),p.max()); ax.plot([lo,hi],[lo,hi],'k--'); ax.set(xlabel='Observed (MPa)',ylabel='Predicted (MPa)')
            elif kind=='residual_hist': ax.hist(residual,bins=20,edgecolor='white'); ax.set(xlabel='Observed − predicted (MPa)')
            else: ax.scatter(p,residual,s=13,alpha=.65); ax.axhline(0,color='k',ls='--'); ax.set(xlabel='Predicted (MPa)',ylabel='Residual (MPa)')
            ax.set_title(name)
        fig.tight_layout(); save(fig,folder,'08_'+kind)
    return metrics,predictions

def interpret(model,X_train,X_test,y_test,folder):
    pi=permutation_importance(model,X_test,y_test,scoring='neg_root_mean_squared_error',n_repeats=20,random_state=42,n_jobs=2)
    importance=pd.DataFrame({'Feature':FEATURES,'Permutation RMSE increase':pi.importances_mean,'Permutation SD':pi.importances_std})
    if hasattr(model,'feature_importances_'): importance['Impurity importance']=model.feature_importances_
    importance=importance.sort_values('Permutation RMSE increase',ascending=False)
    fig,ax=plt.subplots(figsize=(8,5)); ax.barh(importance.Feature,importance['Permutation RMSE increase'],xerr=importance['Permutation SD']); ax.invert_yaxis(); ax.axvline(0,color='k',lw=.8); ax.set(xlabel='Increase in test RMSE after shuffling (MPa)',title='Permutation importance (20 repeats)'); save(fig,folder,'09_permutation')
    if 'Impurity importance' in importance:
        fig,ax=plt.subplots(figsize=(8,5)); ax.barh(importance.Feature,importance['Impurity importance']); ax.invert_yaxis(); ax.set(xlabel='Normalized impurity reduction',title='Tree-based importance'); save(fig,folder,'10_impurity')
    fig,ax=plt.subplots(figsize=(13,4)); PartialDependenceDisplay.from_estimator(model,X_train,['Age','Water','Cement'],ax=ax,grid_resolution=35,method='brute'); save(fig,folder,'11_partial_dependence')
    fig,ax=plt.subplots(figsize=(7,5)); PartialDependenceDisplay.from_estimator(model,X_train,[('Cement','Water')],ax=ax,grid_resolution=25,method='brute'); save(fig,folder,'12_interaction')
    return importance
