"""Versioned, model-agnostic envelopes; LR-specific implementation via adapter."""
from abc import ABC, abstractmethod
import numpy as np
from dataset import FEATURES, NUMERIC, CATEGORICAL
from predict import THRESHOLD, LABELS, predict

SCHEMA_VERSION='3.0'
EPS=1e-10

def envelope(scope, model_type, representation, payload):
    return {'schema_version':SCHEMA_VERSION,'scope':scope,'model_type':model_type,
            'representation':representation,'target_class':1,'payload':payload}

def absolute_top_k(group, k=3):
    """Rank grouped original features, independent of predicted label; accept boundary ties."""
    ranked = sorted((f for f,v in group.items() if abs(v)>EPS), key=lambda f:(-abs(group[f]),f))
    top = ranked[:k]
    cutoff = abs(group[top[-1]]) if top else None
    must = [f for f in ranked if cutoff is not None and abs(group[f])>cutoff+EPS]
    tied = [f for f in ranked if cutoff is not None and abs(abs(group[f])-cutoff)<=EPS]
    return top, must, tied

class EvidenceAdapter(ABC):
    """Implement for each classifier; prompt runner is unchanged.
    Attribution reference must explicitly declare scale and method. Do not equate
    tree path, SHAP and linear decomposition without defining a common estimand.
    """
    @abstractmethod
    def global_evidence(self): ...
    @abstractmethod
    def local_evidence(self, X_one): ...
    @abstractmethod
    def ground_truth(self, X_one): ...

class LogisticRegressionAdapter(EvidenceAdapter):
    model_type='logistic_regression'
    def __init__(self, pipeline):
        self.pipeline=pipeline
        self.pre=pipeline.named_steps['preprocessor']
        self.clf=pipeline.named_steps['classifier']
        assert list(self.clf.classes_)==[0,1]
        scaler=self.pre.named_transformers_['num']
        encoder=self.pre.named_transformers_['cat']
        self.terms=[]
        for f,mean,scale in zip(NUMERIC,scaler.mean_,scaler.scale_):
            self.terms.append({'feature_id':f,'term_id':f+'__scaled','transform':{'type':'standardize','mean':float(mean),'scale':float(scale)}})
        for f,cats in zip(CATEGORICAL,encoder.categories_):
            for v in cats:
                self.terms.append({'feature_id':f,'term_id':f+'__'+str(int(v)), 'transform':{'type':'indicator_equals','category_code':int(v)}})
        assert len(self.terms)==self.clf.coef_.shape[1]
        self.beta=self.clf.coef_[0].astype(float)
        self.intercept=float(self.clf.intercept_[0])

    def global_evidence(self):
        return envelope('global',self.model_type,'linear_binary_logit',{
            'input_feature_ids':FEATURES,'class_mapping':{str(k):v for k,v in LABELS.items()},
            'score_scale':'bad_credit_log_odds','intercept':self.intercept,
            'attribution_reference':'zero transformed vector',
            'decision_rule':{'link':'sigmoid','bad_credit_if_probability_at_least':THRESHOLD},
            'unknown_category_policy':'all indicators zero',
            'terms':[dict(t,coefficient=float(b)) for t,b in zip(self.terms,self.beta)]})

    def _compute(self,X_one):
        assert len(X_one)==1
        z=np.asarray(self.pre.transform(X_one))[0]
        raw=X_one.iloc[0]
        # Independently validate the serialized transformation mapping.
        expected=[]
        for t in self.terms:
            v=raw[t['feature_id']]; tr=t['transform']
            expected.append((v-tr['mean'])/tr['scale'] if tr['type']=='standardize' else float(v==tr['category_code']))
        np.testing.assert_allclose(z,expected,rtol=0,atol=1e-12)
        c=z*self.beta
        group={f:0.0 for f in FEATURES}
        terms=[]
        for t,zi,bi,ci in zip(self.terms,z,self.beta,c):
            f=t['feature_id']; group[f]+=float(ci)
            terms.append({'feature_id':f,'term_id':t['term_id'],'transformed_value':float(zi),'coefficient':float(bi),'contribution':float(ci)})
        score=float(self.intercept+sum(group.values()))
        np.testing.assert_allclose(score,self.clf.decision_function(z.reshape(1,-1))[0],atol=1e-10)
        pred,p=predict(self.pipeline,X_one)
        prob=float(1/(1+np.exp(-score)))
        np.testing.assert_allclose(prob,p[0],atol=1e-10)
        assert int(prob>=THRESHOLD)==pred[0]
        return group,terms,score,prob,int(pred[0])

    def local_evidence(self,X_one):
        group,_,_,_,_=self._compute(X_one)
        # Deliberately omit coefficients, transformed vector, rank, directions and final explanation.
        return envelope('local',self.model_type,'additive_feature_contributions',{
            'method':'exact_linear_term_decomposition_grouped_by_original_feature',
            'score_scale':'bad_credit_log_odds','reference':'zero transformed vector; not a causal or population baseline',
            'aggregation':'sum contributions of all encoded terms for each original feature',
            'intercept':self.intercept,'decision_rule':{'link':'sigmoid','bad_credit_if_probability_at_least':THRESHOLD},
            'feature_contributions':[{'feature_id':f,'value':group[f]} for f in FEATURES]})

    def ground_truth(self,X_one):
        group,terms,score,prob,pred=self._compute(X_one)
        top, must, tied = absolute_top_k(group)
        return {'model_type':self.model_type,'prediction':LABELS[pred], 'bad_credit_probability':prob,
          'decision_score':score,'score_scale':'bad_credit_log_odds','intercept':self.intercept,
            'attribution_reference':'zero transformed vector',
          'method':'exact_linear_term_decomposition_grouped_by_original_feature',
          'feature_contributions':group,'term_contributions':terms,'top_absolute_features':top,
          'top_k_required':len(top),'top_k_must_include':must,'top_k_boundary_ties':tied,
          'directions':{f:('toward_class_1' if v>EPS else 'toward_class_0' if v< -EPS else 'zero') for f,v in group.items()}}

class SerializedLogisticRegressionAdapter(LogisticRegressionAdapter):
    """Portable replay of the exact fitted V2 LR representation, no pickle execution.

    All preprocessing, coefficients and intercept are taken from the saved evidence.
    Caller verifies against recorded V2 scores, contributions and labels. Fresh training
    still uses LogisticRegressionAdapter and independent sklearn checks.
    """
    def __init__(self, evidence):
        if evidence['model_type']!='logistic_regression' or evidence['representation']!='linear_binary_logit':
            raise ValueError('Expected fitted binary LR evidence')
        payload=evidence['payload']
        if payload['input_feature_ids']!=FEATURES or payload['decision_rule']!={'link':'sigmoid','bad_credit_if_probability_at_least':THRESHOLD} or payload['unknown_category_policy']!='all indicators zero':
            raise ValueError('Unsupported archived preprocessing/decision rule')
        self.terms=[{k:v for k,v in t.items() if k!='coefficient'} for t in payload['terms']]
        self.beta=np.asarray([t['coefficient'] for t in payload['terms']],dtype=float)
        self.intercept=float(payload['intercept'])
        if not np.isfinite(self.beta).all() or not np.isfinite(self.intercept): raise ValueError('Nonfinite parameter')
        if set(t['feature_id'] for t in self.terms)!=set(FEATURES): raise ValueError('Unexpected feature mapping')
    def _compute(self,X_one):
        assert len(X_one)==1
        raw=X_one.iloc[0]; group={f:0.0 for f in FEATURES}; terms=[]
        for t,b in zip(self.terms,self.beta):
            f=t['feature_id']; v=raw[f]; tr=t['transform']
            if tr['type']=='standardize': z=float((v-tr['mean'])/tr['scale'])
            elif tr['type']=='indicator_equals': z=float(v==tr['category_code'])
            else: raise ValueError('Unsupported transform')
            c=float(z*b); group[f]+=c
            terms.append({'feature_id':f,'term_id':t['term_id'],'transformed_value':z,'coefficient':float(b),'contribution':c})
        score=float(self.intercept+sum(group.values()))
        prob=float(np.exp(-np.logaddexp(0.,-score)))
        return group,terms,score,prob,int(prob>=THRESHOLD)
