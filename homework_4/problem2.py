import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

BASE='https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/'
COLS=['treatment','age','education','black','hispanic','married','nodegree','RE74','RE75','RE78']

def load(directory=None):
    frames=[pd.read_csv(str(Path(directory)/name) if directory else BASE+name,sep=r'\s+',header=None,names=COLS) for name in ['psid_controls.txt','nswre74_treated.txt']]
    df=pd.concat(frames,ignore_index=True).drop(columns='nodegree')
    for year in [74,75]: df[f'pos{year}']=(df[f'RE{year}']>0).astype(int)
    return df

def estimate(df):
    X=df.drop(columns=['RE78','treatment']).assign(A=df.treatment)
    model=RandomForestRegressor(n_estimators=500,max_depth=None,random_state=42,n_jobs=-1)
    model.fit(X,df.RE78)
    treated=X.loc[df.treatment==1]
    return np.mean(model.predict(treated.assign(A=1))-model.predict(treated.assign(A=0)))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',default=str(Path(__file__).parent)); p.add_argument('--bootstrap',type=int,default=500); args=p.parse_args()
    df=load(args.data_dir); point=estimate(df); rng=np.random.default_rng(42)
    draws=[]
    for _ in range(args.bootstrap):
        sample=df.iloc[rng.integers(0,len(df),len(df))]
        if sample.treatment.nunique()==2: draws.append(estimate(sample))
    lo,hi=np.quantile(draws,[.025,.975]); ref=1300.9807431649592; half=1622.6924287596182
    print(f'Plug-in ATT: {point:.2f}; bootstrap CI: [{lo:.2f}, {hi:.2f}]')
    print(f'Notebook ATT: {ref:.2f}; CI: [{ref-half:.2f}, {ref+half:.2f}]')
    out=Path(__file__).parent
    pd.DataFrame({'att':draws}).to_csv(out/'bootstrap_draws.csv',index=False)
    text=rf'The plug-in ATT is \${point:,.2f}, compared with the notebook estimate of \${ref:,.2f}. The difference (plug-in minus notebook) is \${point-ref:,.2f}. The bootstrap 95\% interval is $[{lo:,.2f}, {hi:,.2f}]$, with width ${hi-lo:,.2f}$ versus ${2*half:,.2f}$ for the notebook.'
    (out/'att_results.tex').write_text(text)
if __name__=='__main__': main()
