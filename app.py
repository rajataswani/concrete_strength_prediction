"""BeyondDimension dashboard. Uses the original saved models and evidence."""
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import sklearn
from src.data_loader import FEATURES
from src.prediction import predict_strength

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
st.set_page_config(page_title='BeyondDimension | Concrete Strength', page_icon='🏗️', layout='wide')

@st.cache_data
def csv(name, index_col=None):
    return pd.read_csv(RESULTS / name, index_col=index_col)

@st.cache_data
def read_json(name):
    return json.loads((RESULTS / name).read_text())

@st.cache_resource
def load_model(name):
    return joblib.load(RESULTS / 'models' / (name.lower().replace(' ', '_') + '.joblib'))

meta = read_json('metadata.json')
audit = read_json('dataset_audit.json')
metrics = csv('model_comparison.csv')
cv = csv('cross_validation.csv')
models = metrics['Model'].tolist()

def table(df):
    st.dataframe(df.round(4), hide_index=isinstance(df.index, pd.RangeIndex), use_container_width=True)

def figure(filename, caption=None):
    st.image(str(RESULTS / 'figures' / filename), caption=caption, use_container_width=True)

def download(name):
    st.download_button('Download ' + name, (RESULTS / name).read_bytes(), file_name=name, key='download_'+name)

with st.sidebar:
    st.title('BeyondDimension')
    st.caption('IIIT Bangalore · AIT 511 · Project 4.4')
    page = st.radio('Explore the study', ['Overview','Live prediction','Data & EDA','Model comparison','Prediction diagnostics','Interpretability','Feature engineering','Feature ablation','Learning curves','Methodology & limitations'], label_visibility='collapsed')
    st.divider()
    st.markdown('[GitHub repository](https://github.com/rajataswani/concrete_strength_prediction) · [UCI dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)')
    st.caption('Saved experimental evidence • No retraining required')

st.caption('BEYONDDIMENSION  /  CONCRETE COMPRESSIVE STRENGTH')
if page == 'Overview':
    st.title('Predicting concrete strength')
    st.markdown('A comparative study of regression algorithms, nonlinear relationships and domain-specific feature engineering.')
    best = metrics.loc[metrics.Model == meta['selected']].iloc[0]
    for col, label, value in zip(st.columns(4), ['Observations','Best model','Test RMSE','Test R²'], [f"{audit['shape'][0]:,}",meta['selected'],f"{best.RMSE:.3f} MPa",f"{best.R2:.3f}"]):
        col.metric(label,value)
    st.subheader('Experimental workflow')
    st.markdown('**UCI dataset → validation → grouped split → training-only EDA → 5-fold grouped CV → held-out evaluation → interpretation & extensions**')
    a,b = st.columns(2)
    with a:
        st.subheader('Model performance'); figure('07_RMSE.png')
    with b:
        st.subheader('Key findings')
        st.markdown('''- Gradient Boosting outperformed the other three tested models.
- Curing age and cement dominate predictive importance.
- Domain-derived features improved linear validation RMSE by 34.2%.
- High-strength samples have larger absolute errors.
- Learning curves suggest more data may help boosting.''')
    st.info('Use Live prediction to enter a concrete mix and run the original trained models. Other pages present the actual saved experiment outputs.')
    st.caption('Rajat Aswani · Rishabh Maurya · Sanjiv Mishra')
elif page == 'Live prediction':
    st.title('Concrete mix simulator')
    st.write('Enter ingredient quantities and curing age to generate a live prediction from the saved model.')
    if sklearn.__version__ != meta['sklearn']:
        st.error(f"Model requires scikit-learn {meta['sklearn']}; installed: {sklearn.__version__}. Install requirements.txt in a clean environment.")
        st.stop()
    with st.form('mix'):
        cols=st.columns(2); values={}
        for i,k in enumerate(FEATURES):
            lo,hi=meta['bounds'][k]
            with cols[i%2]:
                values[k]=st.number_input(f'{k} ({"days" if k=="Age" else "kg/m³"})', min_value=float(lo), max_value=float(hi), value=float(meta['example'][k]), step=1.0 if k=='Age' else 0.1, format='%.1f')
        selected=st.selectbox('Prediction model',models,index=models.index(meta['selected']))
        compare=st.checkbox('Compare predictions from all four models',value=True)
        submitted=st.form_submit_button('Predict compressive strength',type='primary')
    if submitted:
        try:
            chosen= models if compare else [selected]
            preds={name:predict_strength(load_model(name),values,meta['bounds']) for name in chosen}
            st.session_state['prediction_result']=(selected,preds,values.copy())
        except Exception as exc:
            st.error(f'Prediction failed: {exc}')
            st.session_state.pop('prediction_result',None)
    if 'prediction_result' in st.session_state:
        chosen,preds,last=st.session_state['prediction_result']
        st.metric(f'{chosen} · predicted strength',f'{preds[chosen]:.3f} MPa')
        st.caption('Results correspond to the last submitted mix.')
        table(pd.DataFrame({'Model':list(preds),'Predicted strength (MPa)':list(preds.values())}))
        if len(preds)>1: st.bar_chart(pd.Series(preds,name='MPa'))
        binder=last['Cement']+last['Blast Furnace Slag']+last['Fly Ash']
        for c,l,v in zip(st.columns(4),['Total binder','Water/cement','Water/binder','Log age'],[f'{binder:.1f}',f'{last["Water"]/last["Cement"]:.3f}',f'{last["Water"]/binder:.3f}',f'{np.log1p(last["Age"]):.3f}']): c.metric(l,v)
        with st.expander('Submitted mix'): table(pd.DataFrame({'Feature':list(last),'Value':list(last.values())}))
    st.caption(f"Default values reproduce the saved illustrative mix (Gradient Boosting: {meta['estimated_MPa']:.3f} MPa). Derived features are displayed for interpretation only; the saved models use eight original inputs.")
    st.warning('Estimates are not laboratory measurements or structural safety certifications. Individual input ranges do not guarantee a physically feasible mix.')
elif page == 'Data & EDA':
    st.title('Dataset & exploratory analysis')
    for c,l,v in zip(st.columns(4),['Training rows','Test rows','Repeated input rows','Distinct input groups'],[meta['train_rows'],meta['test_rows'],audit['duplicate_predictor_rows'],audit['distinct_predictor_groups']]): c.metric(l,v)
    st.write(f"Missing cells: {sum(audit['missing'].values())} · Repeated complete rows: {audit['duplicate_complete_rows']} · Training groups: {audit['train_groups']} · Test groups: {audit['test_groups']}")
    tabs=st.tabs(['Distributions','Correlations','Relationships','Summary & audit'])
    with tabs[0]:
        figure('01_target.png'); figure('02_features.png'); figure('06_boxplots.png')
    with tabs[1]:
        figure('03_correlation.png'); table(csv('training_correlations.csv',0)); st.info('Pearson correlation captures linear association only, not nonlinear dependence or causation.')
    with tabs[2]:
        figure('04_relationships.png'); figure('05_pairwise.png')
        st.write('Age exhibits diminishing gains; water and cement show different associations with strength. Multiple inputs vary simultaneously.')
    with tabs[3]:
        table(csv('training_summary.csv',0)); st.json(audit); download('training_summary.csv'); download('split_indices.csv')
elif page == 'Model comparison':
    st.title('Model selection & evaluation')
    st.write('Selected by lowest mean five-fold grouped validation RMSE, not by test performance.')
    table(cv); download('cross_validation.csv')
    st.subheader('Held-out performance'); table(metrics); download('model_comparison.csv')
    metric=st.radio('Metric to visualize',['RMSE','MAE','R2'],horizontal=True)
    figure('07_'+metric+'.png')
    baseline=metrics.set_index('Model').loc['Linear Regression','RMSE']; best=metrics.set_index('Model').loc[meta['selected'],'RMSE']
    st.metric('Test RMSE reduction versus linear baseline',f'{100*(baseline-best)/baseline:.2f}%')
    st.caption('R² is not classification accuracy. CV standard deviation describes variation across folds, not a confidence interval.')
elif page == 'Prediction diagnostics':
    st.title('Prediction quality & error analysis')
    tabs=st.tabs(['Interactive test predictions','Saved diagnostics','Strength bands'])
    with tabs[0]:
        df=csv('test_predictions.csv'); name=st.selectbox('Model',models); view=df[['Original row','Observed',name]].copy(); view['Residual (actual − predicted)']=view.Observed-view[name]
        st.scatter_chart(view,x='Observed',y=name); table(view); download('test_predictions.csv')
    with tabs[1]:
        for f in ['08_actual.png','08_residual_hist.png','08_residual_scatter.png']: figure(f)
    with tabs[2]:
        table(csv('strength_band_errors.csv')); figure('13_strength_band_errors.png'); download('strength_band_errors.csv')
        st.info('High-strength observations have the largest absolute RMSE. Bias here means prediction minus observed strength.')
elif page == 'Interpretability':
    st.title('What did the model learn?')
    tabs=st.tabs(['Feature importance','Partial dependence','Cement–water interaction'])
    with tabs[0]:
        table(csv('feature_importance.csv')); download('feature_importance.csv')
        a,b=st.columns(2)
        with a: figure('09_permutation.png')
        with b: figure('10_impurity.png')
        st.write('Permutation importance measures the RMSE increase after shuffling a feature 20 times without retraining. Impurity importance summarizes split improvements. Neither proves causation.')
    with tabs[1]:
        figure('11_partial_dependence.png'); st.write('The learned age response rises quickly and then flattens; cement generally increases and water decreases predicted strength.')
    with tabs[2]:
        figure('12_interaction.png'); st.caption('Partial dependence may average over physically implausible combinations; this is a model interpretation, not a causal experiment.')
elif page == 'Feature engineering':
    st.title('Domain-specific feature engineering')
    st.markdown('**Four new features:** total binder = cement + slag + fly ash; water/cement; water/binder; log(1 + age). The original eight inputs are retained.')
    df=csv('feature_engineering.csv'); table(df); figure('15_feature_engineering.png'); download('feature_engineering.csv')
    p=df.pivot(index='Model',columns='Features',values='CV RMSE')
    for c,(name,row) in zip(st.columns(len(p)),p.iterrows()): c.metric(name+' · CV RMSE reduction',f"{100*(1-row['Engineered']/row['Original']):.2f}%")
    st.info('These are training-only CV comparisons. The engineered boosting model has no fresh held-out result; the original eight-feature model remains the live predictor.')
elif page == 'Feature ablation':
    st.title('What if a feature is unavailable?')
    st.write('Remove one original predictor, retrain Gradient Boosting with fixed hyperparameters and compare mean grouped validation RMSE.')
    table(csv('feature_ablation.csv')); figure('16_ablation.png'); download('feature_ablation.csv')
    st.info('Removing age causes the largest deterioration. Water has high permutation importance but a smaller ablation penalty, potentially because other features provide substitute information.')
elif page == 'Learning curves':
    st.title('Bias, variance & data sufficiency')
    figure('14_learning_curves.png')
    df=csv('learning_curves.csv'); name=st.selectbox('Model',['Gradient Boosting','Linear Regression']); subset=df[df.Model==name].groupby('Fraction')[['Training rows','Train RMSE','Validation RMSE']].mean()
    table(subset); st.line_chart(subset[['Train RMSE','Validation RMSE']]); download('learning_curves.csv'); download('extension_fold_scores.csv')
    st.write('Linear Regression retains high training and validation errors. Boosting validation error declines with additional data, suggesting further representative samples may help.')
else:
    st.title('Methodology & limitations')
    st.markdown('''**Protocol**\n\n- Validate the original UCI dataset; retain repeated measurements.\n- Hash identical eight-feature predictor vectors and keep groups together in the 80/20 split and five-fold GroupKFold.\n- Fit StandardScaler within the Linear Regression pipeline; trees use raw inputs.\n- Tune via GridSearchCV and negative RMSE, then refit the selected configurations.\n- Evaluate the original models on the 207 held-out rows.\n- Extensions use fixed hyperparameters and training-only folds; the strength-band analysis is descriptive.\n\n**Limitations**\n\n- Exact-vector grouping cannot separate all related formulations measured at different ages.\n- A single held-out split is not independent laboratory validation.\n- Non-nested CV can be optimistic; the engineered model has no fresh test score.\n- Feature importance and partial dependence do not establish causation.\n- Individual input bounds do not establish physical mix feasibility.\n- The live example is an estimate, not a physical test.''')
    table(cv[['Model','Parameters']]); st.caption(f"Saved model environment: Python {meta['python']}, scikit-learn {meta['sklearn']}")
    st.download_button('Download project report (PDF)',(ROOT/'BeyondDimension_4.4.pdf').read_bytes(),file_name='BeyondDimension_4.4.pdf')
