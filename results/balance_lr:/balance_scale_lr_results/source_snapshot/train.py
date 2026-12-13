"""Training code used to fit the LR experiment model."""
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

def train(X_train,y_train,model_path):
    model=Pipeline([('preprocessor',StandardScaler()),('classifier',LogisticRegression(C=1.0,solver='lbfgs',max_iter=2000,random_state=42))])
    model.fit(X_train,y_train)
    joblib.dump(model,model_path)
    return model
