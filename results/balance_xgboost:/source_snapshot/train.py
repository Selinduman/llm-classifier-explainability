"""Training code used to fit the XGBoost experiment model."""
import joblib
from xgboost import XGBClassifier

def train(X_train,y_train,model_path):
    model=XGBClassifier(objective='binary:logistic',booster='gbtree',n_estimators=10,max_depth=2,learning_rate=0.3,base_score=0.5,tree_method='hist',subsample=1,colsample_bytree=1,random_state=42,n_jobs=1,eval_metric='logloss')
    model.fit(X_train,y_train)
    joblib.dump(model,model_path)
    return model
