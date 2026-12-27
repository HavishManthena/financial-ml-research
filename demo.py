import numpy as np
import pandas as pd
from learning import *
def run():
    rng=np.random.default_rng(42); innovations=rng.normal(0,.012,650); ret=innovations.copy()
    for t in range(1,len(ret)): ret[t]+=.15*ret[t-1]
    p=pd.Series(100*np.exp(np.cumsum(ret)),index=pd.date_range("2020-01-01",periods=len(ret),freq="B"))
    result,pred=walk_forward(p,min_train=250,test_size=75)
    result["data"]="synthetic AR(1)-like log returns; not evidence of predictive edge"
    result["prediction_sample"]=pred.head(5).to_dict(orient="records")
    return result

if __name__ == "__main__":
    import json
    print(json.dumps(run(),indent=2,allow_nan=False))
