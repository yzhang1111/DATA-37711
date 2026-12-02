import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

def metrics(y,z,p):
    def gap(v,mask):
        return v[mask & (z==1)].mean()-v[mask & (z==0)].mean()
    all_rows=np.ones(len(y),dtype=bool)
    return [np.mean((p>=.5)==y),gap(p,all_rows),gap(p,y==1),gap(abs(y-p),all_rows)]

def main(path):
    df=pd.read_csv(path).astype(float)
    train,test=train_test_split(df,test_size=.2,random_state=42,stratify=df.income)
    rows=[]
    for sensitive in ['Z','sex']:
        drop=['income']+(['Z'] if sensitive=='sex' else [])
        X=train.drop(columns=drop); T=test.drop(columns=drop)
        y=train.income.to_numpy(); yt=test.income.to_numpy(); z=T[sensitive].to_numpy()
        def model(): return HistGradientBoostingClassifier(max_iter=200,learning_rate=.1,random_state=42)
        f=model().fit(X.drop(columns=sensitive),y)
        p=f.predict_proba(T.drop(columns=sensitive))[:,1]
        rows.append([sensitive,'FTU',*metrics(yt,z,p)])
        f=model().fit(X,y)
        p=np.mean([f.predict_proba(T.assign(**{sensitive:k}))[:,1] for k in [0,1]],axis=0)
        rows.append([sensitive,'INV',*metrics(yt,z,p)])
    results=pd.DataFrame(rows,columns=['attribute','model','accuracy','DP','EO','PP'])
    print(results.to_string(index=False)); results.to_csv(Path(__file__).with_name('fairness_results.csv'),index=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('data',nargs='?',default='fairness_data.csv'); main(parser.parse_args().data)
