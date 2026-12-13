"""Deterministic reconstruction of UCI Balance Scale (DOI 10.24432/C5488X)."""
from itertools import product
import pandas as pd
FEATURES=['left_weight','left_distance','right_weight','right_distance']
NUMERIC=FEATURES.copy(); CATEGORICAL=[]
LABELS={0:'left',1:'right'}
SOURCE='https://doi.org/10.24432/C5488X'

def physical_label(row):
    a=row['left_weight']*row['left_distance']; b=row['right_weight']*row['right_distance']
    return 'L' if a>b else 'R' if a<b else 'B'

def original():
    df=pd.DataFrame(product(range(1,6),repeat=4),columns=FEATURES)
    df.insert(0,'row_id',range(625)); df['original_label']=df.apply(physical_label,axis=1)
    assert df.original_label.value_counts().to_dict()=={'L':288,'R':288,'B':49}
    return df

def binary():
    df=original(); df=df[df.original_label!='B'].copy(); df['target']=df.original_label.map({'L':0,'R':1}); return df

def feature_dictionary():
    return {'features':[{'feature_id':f,'description':f.replace('_',' '),'raw_type':'integer','allowed_values':[1,2,3,4,5]} for f in FEATURES], 'class_mapping':LABELS, 'note':'These descriptions identify physical quantities; they do not supply the labeling formula or fitted model.'}
