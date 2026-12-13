"""South German Credit (UCI 573), not Statlog German Credit."""
from pathlib import Path
import io, zipfile
import numpy as np
import pandas as pd

SOURCE = 'https://archive.ics.uci.edu/static/public/573/south%2Bgerman%2Bcredit%2Bupdate.zip'
DOI = 'https://doi.org/10.24432/C5QG88'
FEATURES = ['status','duration','credit_history','purpose','amount','savings',
 'employment_duration','installment_rate','personal_status_sex','other_debtors',
 'present_residence','property','age','other_installment_plans','housing',
 'number_credits','job','people_liable','telephone','foreign_worker']
NUMERIC = ['duration','amount','age']
CATEGORICAL = [f for f in FEATURES if f not in NUMERIC]
GERMAN = 'laufkont laufzeit moral verw hoehe sparkont beszeit rate famges buerge wohnzeit verm alter weitkred wohn bishkred beruf pers telef gastarb kredit'.split()
# Semantic descriptions are not used in training or in non-F prompts.
CATEGORY = {
 'status': {1:'no checking account',2:'negative balance',3:'0 to below 200 DM',4:'at least 200 DM or salary for at least one year'},
 'credit_history': {0:'past payment delays',1:'critical account or other credits elsewhere',2:'no credits or all paid duly',3:'existing credits paid duly so far',4:'all credits at this bank paid duly'},
 'purpose': {0:'other',1:'new car',2:'used car',3:'furniture or equipment',4:'radio or television',5:'domestic appliances',6:'repairs',7:'education',8:'vacation',9:'retraining',10:'business'},
 'savings': {1:'unknown or no savings account',2:'below 100 DM',3:'100 to below 500 DM',4:'500 to below 1000 DM',5:'at least 1000 DM'},
 'employment_duration': {1:'unemployed',2:'under one year',3:'one to under four years',4:'four to under seven years',5:'at least seven years'},
 'installment_rate': {1:'at least 35 percent',2:'25 to below 35 percent',3:'20 to below 25 percent',4:'below 20 percent'},
 'personal_status_sex': {1:'male divorced or separated',2:'female non-single OR male single (ambiguous)',3:'male married or widowed',4:'female single'},
 'other_debtors': {1:'none',2:'co-applicant',3:'guarantor'},
 'present_residence': {1:'under one year',2:'one to under four years',3:'four to under seven years',4:'at least seven years'},
 'property': {1:'unknown or no property',2:'car or other property',3:'building society savings or life insurance',4:'real estate'},
 'other_installment_plans': {1:'bank',2:'stores',3:'none'},
 'housing': {1:'free housing',2:'rented',3:'owned'},
 'number_credits': {1:'one',2:'two or three',3:'four or five',4:'six or more'},
 'job': {1:'unemployed or unskilled non-resident',2:'unskilled resident',3:'skilled employee or official',4:'manager, self-employed or highly qualified employee'},
 'people_liable': {1:'three or more dependents',2:'zero to two dependents'},
 'telephone': {1:'no',2:'yes, registered in debtor name'},
 'foreign_worker': {1:'yes',2:'no'} }
DESCRIPTIONS = dict(zip(FEATURES,[
 'Checking account status','Loan term in months','Prior credit contract compliance',
 'Loan purpose','Recorded credit amount in DM, subject to an unknown monotonic transformation',
 'Savings','Time with current employer','Installments as share of disposable income',
 'Combined marital status and sex code; sex cannot be uniquely recovered',
 'Other debtor or guarantor','Time at current residence','Most valuable recorded property',
 'Age in years','Installment plans with other providers','Housing arrangement',
 'Number of credits at this bank including current credit (binned)','Job category',
 'Number of financial dependents (binned)','Registered landline in historical dataset','Foreign worker indicator']))

def feature_evidence():
    return {'schema_version':'1.0','evidence_type':'feature_dictionary',
      'features':[{'feature_id':f,'description':DESCRIPTIONS[f],
       'raw_type':'numeric' if f in NUMERIC else 'category_code',
       **({'categories':{str(k):v for k,v in CATEGORY[f].items()}} if f in CATEGORY else {})} for f in FEATURES]}

def load_sgc(path=None, cache='data'):
    """Only original raw codes accepted: credit_risk 0 bad, 1 good."""
    if path is None:
        cache=Path(cache); cache.mkdir(parents=True,exist_ok=True)
        path=cache/'SouthGermanCredit.asc'
        if not path.exists():
            import requests
            r=requests.get(SOURCE,timeout=60); r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                name=next(n for n in z.namelist() if n.lower().endswith('southgermancredit.asc'))
                path.write_bytes(z.read(name))
    path=Path(path)
    if path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as z:
            name=next(n for n in z.namelist() if n.lower().endswith('southgermancredit.asc'))
            raw=pd.read_csv(io.BytesIO(z.read(name)),sep=r'\s+')
    else:
        raw=pd.read_csv(path,sep=r'\s+' if path.suffix.lower()!='.csv' else ',')
    raw=raw.rename(columns=dict(zip(GERMAN,FEATURES+['credit_risk'])))
    expected=FEATURES+['credit_risk']
    if set(raw.columns)!=set(expected) or raw.shape!=(1000,21):
        raise ValueError(f'Expected official 1000 x 21 raw SGC file, got {raw.shape}, {list(raw.columns)}')
    raw=raw[expected].apply(pd.to_numeric,errors='raise')
    if raw.isna().any().any() or not np.isfinite(raw.to_numpy()).all(): raise ValueError('Missing/nonfinite values')
    if raw.credit_risk.value_counts().to_dict()!={1:700,0:300}:
        raise ValueError('Unexpected source target coding/counts; do not silently invert a recoded dataset.')
    for f in CATEGORICAL:
        if not set(raw[f]).issubset(CATEGORY[f]): raise ValueError(f'Unknown category code: {f}')
    X=raw[FEATURES].astype(int)
    y=(1-raw.credit_risk).astype(int).rename('bad_credit')
    return X,y


def synthetic_fixture():
    """Only for offline smoke testing. NOT South German Credit or research data."""
    rng=np.random.default_rng(42); n=1000
    X=pd.DataFrame({f:rng.choice(list(CATEGORY[f]),n) for f in CATEGORICAL})
    X['duration']=rng.integers(6,61,n); X['amount']=rng.integers(250,15000,n); X['age']=rng.integers(18,76,n)
    s=.05*X.duration+.00015*X.amount-.04*X.age+1*(X.status==2)+rng.normal(0,1.4,n)
    y=pd.Series(np.zeros(n,dtype=int),name='bad_credit'); y.iloc[np.argsort(s.to_numpy())[-300:]]=1
    return X[FEATURES],y
