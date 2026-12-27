"""Time-ordered forecasting experiments, no randomized splits."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

def features(close,horizon=1):
    """At close t, use only observations <= t; target is t to t+horizon return."""
    p=pd.Series(close,dtype=float)
    if not p.index.is_monotonic_increasing or not p.index.is_unique or (p<=0).any() or not np.isfinite(p).all() or horizon<1: raise ValueError("invalid chronological prices")
    r=p.pct_change()
    x=pd.DataFrame({"return_1":r,"return_5":p.pct_change(5),"return_20":p.pct_change(20),
                    "volatility_10":r.rolling(10).std(),"volatility_20":r.rolling(20).std(),
                    "distance_ma20":p/p.rolling(20).mean()-1})
    return x,p.shift(-horizon)/p-1

def folds(n,min_train=150,test_size=50,gap=1):
    """Expanding train window with label purge before every test block."""
    if min_train<2 or test_size<1 or gap<0: raise ValueError("invalid split")
    for start in range(min_train+gap,n,test_size):
        yield np.arange(start-gap),np.arange(start,min(start+test_size,n))

def walk_forward(close,horizon=1,min_train=150,test_size=50):
    X,y=features(close,horizon); joined=X.assign(target=y).dropna()
    X=joined.drop(columns="target"); y=joined.target
    predictions=[]; boundaries=[]
    for tr,te in folds(len(X),min_train,test_size,horizon):
        models={"ridge":make_pipeline(StandardScaler(),Ridge(alpha=10)),
                "random_forest":RandomForestRegressor(n_estimators=60,max_depth=3,min_samples_leaf=12,random_state=42,n_jobs=1),
                "gradient_boosting":HistGradientBoostingRegressor(max_iter=60,max_depth=2,learning_rate=.04,random_state=42)}
        actual=y.iloc[te].to_numpy(); row=pd.DataFrame({"actual":actual,"zero":0.,"mean":float(y.iloc[tr].mean())},index=X.index[te])
        for name,m in models.items():
            m.fit(X.iloc[tr],y.iloc[tr]); row[name]=m.predict(X.iloc[te])
        predictions.append(row); boundaries.append({"train_end":str(X.index[tr[-1]]),"test_start":str(X.index[te[0]]),"test_end":str(X.index[te[-1]]),"train_n":len(tr),"test_n":len(te)})
    if not predictions: raise ValueError("insufficient observations")
    p=pd.concat(predictions); metrics={}
    for model in p.columns.drop("actual"):
        a,b=p.actual,p[model]
        mse=mean_squared_error(a,b); base=mean_squared_error(a,p.zero)
        metrics[model]={"rmse":float(np.sqrt(mse)),"mae":float(mean_absolute_error(a,b)),"direction_accuracy":float((np.sign(a)==np.sign(b)).mean()),"r2_vs_zero":float(1-mse/base) if base>0 else None}
    return {"metrics":metrics,"folds":boundaries},p
