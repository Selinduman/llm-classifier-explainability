"""Model-independent marginal summaries of the training split only.
D1 uses X_train only. D2 prompt includes the exact D1 payload plus a separate y_train association block.
No codebook, fitted estimator, test rows or case-specific model outputs are used.
"""
import numpy as np
import pandas as pd
from dataset import FEATURES, NUMERIC


def _groups(x, feature):
    """Fixed training-derived quartile bins for numeric features; observed codes otherwise."""
    observed = x.dropna()
    if feature not in NUMERIC:
        return [{'value': int(v)} for v in sorted(observed.unique())], [x.eq(v).fillna(False) for v in sorted(observed.unique())]
    if observed.empty:
        return [], []
    cuts = sorted({float(v) for v in observed.quantile([.25,.5,.75], interpolation='linear')
                   if observed.min() < v < observed.max()})
    edges = [None, *cuts, None]
    groups, masks = [], []
    for lo, hi in zip(edges, edges[1:]):
        mask = x.notna()
        if lo is not None: mask &= x.gt(lo)
        if hi is not None: mask &= x.le(hi)
        groups.append({'lower_exclusive':lo,'upper_inclusive':hi})
        masks.append(mask)
    return groups, masks


def _numeric_summary(x):
    x=x.dropna()
    if x.empty: return {k:None for k in ['mean','std_population','median','min','max','q1','q3']}
    return {'mean':float(x.mean()),'std_population':float(x.std(ddof=0)),
            'median':float(x.median()),'min':float(x.min()),'max':float(x.max()),
            'q1':float(x.quantile(.25)),'q3':float(x.quantile(.75))}


def feature_distribution_statistics(X_train):
    """D1: no target parameter; frequencies and descriptive statistics only."""
    if list(X_train.columns)!=FEATURES or len(X_train)==0: raise ValueError('Expected nonempty original training features in canonical order')
    features=[]
    for f in FEATURES:
        x=X_train[f]; n=int(x.notna().sum()); groups,masks=_groups(x,f)
        entry={'feature_id':f,'feature_type':'numerical' if f in NUMERIC else 'categorical',
               'nonmissing_count':n,'missing_count':int(x.isna().sum())}
        if f in NUMERIC: entry['summary']=_numeric_summary(x)
        entry['groups']=[{**g,'count':int(m.sum()),'proportion_of_nonmissing':float(m.sum()/n) if n else None} for g,m in zip(groups,masks)]
        assert sum(g['count'] for g in entry['groups'])==n
        features.append(entry)
    return {'schema_version':'1.0','evidence_type':'training_feature_distributions',
            'source':'training inputs only','n_train':len(X_train),
            'grouping':'Numeric intervals use training quartiles (duplicate/end-point cuts removed), lower-exclusive and upper-inclusive; null bound is unbounded. Categorical groups use observed raw codes. Proportions exclude missing feature values. Standard deviation uses ddof=0.',
            'features':features}


def feature_target_statistics(X_train,y_train,d1=None):
    """D2: identical D1 plus target prevalence and univariate associations."""
    if not X_train.index.equals(y_train.index) or y_train.isna().any() or set(y_train.unique())!={0,1}:
        raise ValueError('Expected aligned training labels containing both classes 0 and 1')
    if d1 is None: d1=feature_distribution_statistics(X_train)
    else:
        if d1!=feature_distribution_statistics(X_train): raise ValueError('D1 does not match training features')
    n=len(y_train); total1=int(y_train.eq(1).sum()); associations=[]
    for f in FEATURES:
        x=X_train[f]; groups,masks=_groups(x,f)
        entry={'feature_id':f}
        if f in NUMERIC:
            entry['class_conditional_mean']={str(c):float(x[y_train.eq(c)].mean()) if x[y_train.eq(c)].notna().any() else None for c in (0,1)}
        entry['groups']=[]
        for g,m in zip(groups,masks):
            k=int(m.sum()); n1=int((m & y_train.eq(1)).sum())
            entry['groups'].append({**g,'count':k,'class_0_count':k-n1,'class_1_count':n1,
                                    'empirical_class_1_rate':n1/k if k else None})
        associations.append(entry)
    return {'schema_version':'1.0','evidence_type':'training_feature_target_statistics',
            'target_statistics':{'n_train':n,'class_0_count':n-total1,'class_1_count':total1,'overall_empirical_class_1_rate':total1/n},
            'feature_target_associations':associations,
            'rate_definition':'Observed fraction of training labels equal to 1 in the specified group. Rates are univariate empirical frequencies.'}


def observed_group_reference(raw,d1,d2):
    """Private per-instance lookup for manual statistical claim review; never sent."""
    rows=[]; overall=d2['target_statistics']['overall_empirical_class_1_rate']
    for dist,assoc in zip(d1['features'],d2['feature_target_associations']):
        f=dist['feature_id']; v=raw[f]; assert f==assoc['feature_id']
        for g,a in zip(dist['groups'],assoc['groups']):
            if 'value' in g: match=v==g['value']
            else: match=(g['lower_exclusive'] is None or v>g['lower_exclusive']) and (g['upper_inclusive'] is None or v<=g['upper_inclusive'])
            if match:
                rate=a['empirical_class_1_rate']
                rows.append({'feature_id':f,'observed_value':v,'category_code':g.get('value'),'lower_exclusive':g.get('lower_exclusive'),'upper_inclusive':g.get('upper_inclusive'),
                             'training_group_count':g['count'],'training_group_proportion':g['proportion_of_nonmissing'],
                             'class_0_count':a['class_0_count'],'class_1_count':a['class_1_count'],'empirical_class_1_rate':rate,
                             'overall_empirical_class_1_rate':overall,'rate_minus_overall':None if rate is None else rate-overall})
                break
        else:
            rows.append({'feature_id':f,'observed_value':v,'training_group_count':0,'overall_empirical_class_1_rate':overall})
    return rows
