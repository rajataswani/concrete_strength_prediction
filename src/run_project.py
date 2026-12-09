from pathlib import Path
import json, platform
import pandas as pd
import sklearn, joblib
from .data_loader import load_data, FEATURES, TARGET
from .model_training import split_data,train_models
from .evaluation import eda,evaluate,interpret
from .prediction import predict_strength
from .additional_experiments import strength_errors

def run(root='.'):
    root=Path(root); results=root/'results'; figures=results/'figures'; models_dir=results/'models'; models_dir.mkdir(parents=True,exist_ok=True)
    df,source=load_data()
    print('Source:',source,'\nShape:',df.shape,'\n',df.head(),'\n',df.dtypes,'\nMissing:',df.isna().sum(),'\nRepeated complete rows:',df.duplicated().sum())
    Xtr,Xte,ytr,yte,groups=split_data(df); train=Xtr.assign(**{TARGET:ytr}); test=Xte.assign(**{TARGET:yte})
    print('Training / test:',len(train),len(test)); eda(train,figures)
    models,cv,selected=train_models(Xtr,ytr,groups); print(cv.to_string(index=False))
    metrics,predictions=evaluate(models,Xte,yte,figures); print(metrics.to_string(index=False))
    importance=interpret(models[selected],Xtr,Xte,yte,figures); print(importance.to_string(index=False))
    cv.to_csv(results/'cross_validation.csv',index=False); metrics.to_csv(results/'model_comparison.csv',index=False); importance.to_csv(results/'feature_importance.csv',index=False)
    train.describe().T.to_csv(results/'training_summary.csv'); pd.DataFrame({'Observed':yte,**predictions}).to_csv(results/'test_predictions.csv',index_label='Original row')
    for name,model in models.items(): joblib.dump(model,models_dir/(name.lower().replace(' ','_')+'.joblib'))
    joblib.dump(models[selected],models_dir/'selected.joblib')
    bounds={k:[float(Xtr[k].min()),float(Xtr[k].max())] for k in FEATURES}; example={k:float(Xtr.iloc[0][k]) for k in FEATURES}; prediction=predict_strength(models[selected],example,bounds)
    metadata={'source':source,'selected':selected,'train_rows':len(train),'test_rows':len(test),'bounds':bounds,'example':example,'estimated_MPa':prediction,'python':platform.python_version(),'sklearn':sklearn.__version__}
    (results/'metadata.json').write_text(json.dumps(metadata,indent=2)); print('Illustrative prediction:',prediction,'MPa')
    strength_errors(root)
    return df,models,cv,metrics,importance,metadata

if __name__=='__main__': run()
