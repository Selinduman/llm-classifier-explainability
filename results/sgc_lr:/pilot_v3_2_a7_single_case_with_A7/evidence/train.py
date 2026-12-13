"""Training artifact C1. Exactly this function is used to fit the experiment model."""
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

NUMERIC = ['duration','amount','age']
CATEGORICAL = ['status','credit_history','purpose','savings','employment_duration',
 'installment_rate','personal_status_sex','other_debtors','present_residence','property',
 'other_installment_plans','housing','number_credits','job','people_liable','telephone','foreign_worker']

def train(X_train, y_train, model_path):
    preprocessing = ColumnTransformer([
        ('num', StandardScaler(), NUMERIC),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL)
    ], remainder='drop')
    pipeline = Pipeline([
        ('preprocessor', preprocessing),
        ('classifier', LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, model_path)
    return pipeline
