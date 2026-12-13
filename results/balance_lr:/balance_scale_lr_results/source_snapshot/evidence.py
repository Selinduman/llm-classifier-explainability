"""Shared envelope, classifier-specific adapters. No ground truth is included in prompts."""
from abc import ABC,abstractmethod
import json, math
import numpy as np
from dataset import FEATURES,LABELS
from predict import predict
SCALE='class_1_log_odds'; EPS=1e-10

def sigmoid(s): return float(np.exp(-np.logaddexp(0.,-s)))
def direction(v): return 'toward_class_1' if v>EPS else 'toward_class_0' if v< -EPS else 'zero'
def envelope(scope,model_type,representation,payload):
    return dict(schema_version='3.0',scope=scope,model_type=model_type,representation=representation,target_class=1,payload=payload)
class EvidenceAdapter(ABC):
    @abstractmethod
    def global_evidence(self): ...
    @abstractmethod
    def local_evidence(self,X): ...
    @abstractmethod
    def ground_truth(self,X): ...

class LogisticRegressionAdapter(EvidenceAdapter):
    model_type='logistic_regression'
    def __init__(self,model):
        self.model=model; pre=model.named_steps['preprocessor']; clf=model.named_steps['classifier']; self.base=float(clf.intercept_[0]); self.terms=[dict(feature_id=f,term_id=f+'__scaled',transform=dict(type='standardize',mean=float(m),scale=float(s)),coefficient=float(b)) for f,m,s,b in zip(FEATURES,pre.mean_,pre.scale_,clf.coef_[0])]
    def global_evidence(self):
        return envelope('global',self.model_type,'linear_binary_logit',dict(input_feature_ids=FEATURES,class_mapping=LABELS,score_scale=SCALE,intercept=self.base,attribution_reference='zero transformed vector',decision_rule=dict(link='sigmoid',threshold=0.5),terms=self.terms))
    def ground_truth(self,X):
        z=self.model.named_steps['preprocessor'].transform(X)[0]; ts=[dict(term_id=t['term_id'],feature_id=t['feature_id'],transformed_value=float(v),contribution=float(v*t['coefficient'])) for t,v in zip(self.terms,z)]; c={t['feature_id']:t['contribution'] for t in ts}; s=self.base+sum(c.values()); p=sigmoid(s); y,pr=predict(self.model,X); np.testing.assert_allclose(s,self.model.decision_function(X)[0],atol=1e-10); np.testing.assert_allclose(p,pr[0],atol=1e-10)
        top=sorted((f for f in c if abs(c[f])>EPS),key=lambda f:(-abs(c[f]),f))[:3]
        return dict(model_type=self.model_type,prediction=LABELS[int(y[0])],decision_score=s,probability=p,score_scale=SCALE,reference_score=self.base,feature_contributions=c,term_contributions=ts,top_features=top,directions={f:direction(v) for f,v in c.items()})
    def local_evidence(self,X):
        g=self.ground_truth(X); return envelope('local',self.model_type,'additive_feature_contributions',dict(method='exact_linear_term_decomposition_grouped_by_original_feature',reference='zero transformed vector; not causal or population baseline',score_scale=SCALE,intercept=self.base,decision_rule=dict(link='sigmoid',threshold=.5),feature_contributions=[dict(feature_id=f,value=v) for f,v in g['feature_contributions'].items()]))

class XGBoostAdapter(EvidenceAdapter):
    model_type='xgboost'
    def __init__(self,model):
        self.model=model; self.booster=model.get_booster(); config=json.loads(self.booster.save_config())['learner']; assert config['objective']['name']=='binary:logistic'
        raw=config['learner_model_param']['base_score']; b=float(str(raw).strip('[]')); assert 0<b<1; self.base=math.log(b/(1-b)); self.trees=[json.loads(t) for t in self.booster.get_dump(dump_format='json')]
    def global_evidence(self):
        return envelope('global',self.model_type,'binary_gbtree_logit',dict(input_feature_ids=FEATURES,class_mapping=LABELS,preprocessing='identity',score_scale=SCALE,base_margin=self.base,decision_rule=dict(link='sigmoid',threshold=.5),aggregation='base_margin plus sum of selected leaf scores; leaf scores already include learning-rate shrinkage',branch_rule='strict less-than follows yes, otherwise no; missing follows missing node',trees=[dict(tree_id=i,root=t) for i,t in enumerate(self.trees)]))
    def _walk(self,node,raw):
        path=[]
        while 'leaf' not in node:
            f=node['split']; v=float(raw[f]); threshold=float(node['split_condition']); nxt=node['missing'] if math.isnan(v) else node['yes'] if np.float32(v)<np.float32(threshold) else node['no']; path.append(dict(node_id=node['nodeid'],feature_id=f,threshold=threshold,next_node_id=nxt)); node=next(c for c in node['children'] if c['nodeid']==nxt)
        return dict(leaf_id=node['nodeid'],leaf_score=float(node['leaf']),path=path)
    def ground_truth(self,X):
        from xgboost import DMatrix
        raw=X.iloc[0]; paths=[dict(tree_id=i,**self._walk(t,raw)) for i,t in enumerate(self.trees)]; s=self.base+sum(t['leaf_score'] for t in paths); p=sigmoid(s); y,pr=predict(self.model,X); dm=DMatrix(X); np.testing.assert_allclose(s,self.booster.predict(dm,output_margin=True)[0],atol=2e-6); np.testing.assert_allclose(p,pr[0],atol=2e-6); np.testing.assert_array_equal([t['leaf_id'] for t in paths],self.booster.predict(dm,pred_leaf=True).reshape(-1)); assert int(p>=.5)==int(y[0]) or abs(p-.5)<1e-7
        return dict(model_type=self.model_type,prediction=LABELS[int(y[0])],decision_score=s,probability=p,score_scale=SCALE,reference_score=self.base,tree_paths=paths)
    def local_evidence(self,X):
        g=self.ground_truth(X); return envelope('local',self.model_type,'selected_tree_paths_and_leaf_scores',dict(method='exact_observed_tree_traversal',score_scale=SCALE,base_margin=self.base,decision_rule=dict(link='sigmoid',threshold=.5),aggregation='base_margin plus sum of supplied leaf scores',branch_rule='strict less-than follows yes, otherwise no',tree_paths=g['tree_paths']))
