"""Meaningful microbatch weighting, overflow replay and selection-boundary tests."""
from __future__ import annotations
import copy
import math
import unittest
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from run_comparison import training_step, select_candidates


class SmallClassifier(nn.Module):
    def __init__(self, dropout=0.):
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.linear=nn.Linear(3,2)
    def forward_bundle(self, inputs, return_maps=False):
        return {'logits':self.linear(self.dropout(inputs))}


class ReplayScaler:
    """CPU stand-in with real overflow skip semantics, not a numeric AMP test."""
    def is_enabled(self): return True
    def scale(self,value): return value
    def unscale_(self,optimizer): pass
    def step(self,optimizer):
        if all(torch.isfinite(p.grad).all() for g in optimizer.param_groups for p in g['params'] if p.grad is not None):
            optimizer.step()
    def update(self): pass


class SmallArcClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.arc=nn.Conv2d(1,1,3,padding=1)
    def forward_bundle(self,inputs,return_maps=False):
        arc=self.arc(inputs)
        mean=arc.mean((2,3))
        return {'logits':torch.cat([-mean,mean],1),'arc_logits80':arc}


class TrainingContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(713)
        self.config=dict(microbatch_size=2,amp=False,gradient_clip_norm=1.)
        self.inputs=torch.randn(5,3)
        self.targets=torch.tensor([0,0,1,1,1])
        self.weights=torch.tensor([.7,1.6])

    def test_partial_microbatches_match_full_weighted_objective_and_update(self):
        model=SmallClassifier(); reference=copy.deepcopy(model)
        optimizer=torch.optim.SGD(model.parameters(),lr=.03)
        expected_optimizer=torch.optim.SGD(reference.parameters(),lr=.03)
        loss=F.cross_entropy(reference.forward_bundle(self.inputs)['logits'],self.targets,weight=self.weights)
        loss.backward(); torch.nn.utils.clip_grad_norm_(reference.parameters(),1.); expected_optimizer.step()
        result=training_step(model,'baseline',self.inputs,self.targets,optimizer,ReplayScaler(),self.weights,self.config,torch.device('cpu'))
        self.assertAlmostEqual(result['ce'],float(loss),places=6)
        self.assertAlmostEqual(result['ce_numerator']/result['ce_denominator'],float(loss),places=6)
        for name,parameter in model.named_parameters():
            torch.testing.assert_close(parameter,dict(reference.named_parameters())[name],rtol=1e-6,atol=1e-7)

    def test_overflow_retry_restores_stochastic_forward_and_does_not_step_twice(self):
        model=SmallClassifier(.3); reference=copy.deepcopy(model)
        optimizer=torch.optim.SGD(model.parameters(),lr=.03)
        expected_optimizer=torch.optim.SGD(reference.parameters(),lr=.03)
        calls=[0]
        def inject_once(gradient):
            calls[0]+=1
            return gradient*float('inf') if calls[0]==1 else gradient
        handle=model.linear.weight.register_hook(inject_once)
        torch.manual_seed(816)
        result=training_step(model,'baseline',self.inputs,self.targets,optimizer,ReplayScaler(),self.weights,self.config,torch.device('cpu'))
        actual_rng=torch.random.get_rng_state().clone()
        torch.manual_seed(816)
        expected=training_step(reference,'baseline',self.inputs,self.targets,expected_optimizer,ReplayScaler(),self.weights,self.config,torch.device('cpu'))
        handle.remove()
        self.assertEqual(result['retries'],1)
        self.assertTrue(torch.equal(result['logits'],expected['logits']))
        self.assertTrue(torch.equal(actual_rng,torch.random.get_rng_state()))
        for name,parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter,dict(reference.named_parameters())[name]))

    def test_cldice_mixed_empty_targets_match_full_effective_batch_loss_and_gradient(self):
        # The first microbatch has no valid skeleton, the second has two and
        # the final partial microbatch has one. Sample-weighting each local
        # valid-only mean would incorrectly dilute the effective-batch loss.
        torch.manual_seed(1129)
        inputs=torch.randn(5,1,9,9)
        target=torch.zeros_like(inputs)
        target[2:,0,4,1:8]=1.
        labels=torch.tensor([0,1,0,1,1])
        weights=torch.tensor([.7,1.6])
        model=SmallArcClassifier(); reference=copy.deepcopy(model)
        config=dict(microbatch_size=2,amp=False,gradient_clip_norm=1e9,
            skeleton_iterations=3,auxiliary_loss_weight=.1,cldice_extra_weight=.1)
        actual_optimizer=torch.optim.SGD(model.parameters(),lr=.03)
        expected_optimizer=torch.optim.SGD(reference.parameters(),lr=.03)
        with patch('structure_supervision.ridge_target',return_value=target):
            actual=training_step(model,'cldice',inputs,labels,actual_optimizer,ReplayScaler(),weights,config,torch.device('cpu'))
            expected=training_step(reference,'cldice',inputs,labels,expected_optimizer,ReplayScaler(),weights,dict(config,microbatch_size=5),torch.device('cpu'))
        self.assertAlmostEqual(actual['auxiliary'],expected['auxiliary'],places=6)
        self.assertAlmostEqual(actual['auxiliary_terms']['soft_cldice'],expected['auxiliary_terms']['soft_cldice'],places=6)
        for name,parameter in model.named_parameters():
            other=dict(reference.named_parameters())[name]
            torch.testing.assert_close(parameter.grad,other.grad,rtol=1e-5,atol=1e-7)
            torch.testing.assert_close(parameter,other,rtol=1e-6,atol=1e-7)

    @staticmethod
    def results(qualified=True):
        arms=['baseline','highres','dsconv','c4','graph','ridge_bce','cldice','dino']
        data=[]
        for index,arm in enumerate(arms):
            f1=.1 if not qualified else [.10,.13,.17,.11,.09,.08,.07,.06][index]
            tp=2 if not qualified else [2,3,4,2,2,2,2,2][index]
            data.append(dict(arm=arm,localization_summaries=[dict(fold='development',map='M3_PSA_x_SAF',gate='ungated',f1=f1,tp=tp,fp=20,fn=32-tp)],
                negative_summaries=[dict(map='M3_PSA_x_SAF',gate='ungated',fp_per_image=1.)],
                parameter_count=100+index,classification={'accuracy':.8},checkpoint_sha256=str(index)*64))
        data.append(dict(arm='source',checkpoint_sha256='f'*64))
        return data

    @staticmethod
    def ranking_config():
        return dict(arms=['baseline','highres','dsconv','c4','graph','ridge_bce','cldice','dino'],seed=2026,confirmation_seeds=[26,42],
            maximum_selected_candidates=2,epochs=12,maximum_arm_epochs=192,mechanism_strengths=[0.,.25,.5,.75],
            localization_folds={'historical_exposure':'historical internal confirmation, not a blind test'},
            selection=dict(minimum_f1_absolute_gain=.02,minimum_tp_gain=1,maximum_negative_fp_per_image_increase=.25))

    def test_rank_lock_bounds_training_and_explicitly_plans_source(self):
        value=select_candidates(self.results(),self.ranking_config())
        self.assertEqual(value['candidate_arms'],['dsconv','highres'])
        self.assertEqual(value['diagnostic_arm'],'dsconv')
        self.assertFalse(value['fallback_unqualified_candidate'])
        self.assertLessEqual(value['planned_training_arm_epochs'],192)
        self.assertEqual(value['confirmation_plan'][0],dict(arm='source',seed=2026,stage='confirmation',training_required=False))
        self.assertEqual({x['seed'] for x in value['confirmation_plan']},{2026,26,42})

    def test_no_gain_has_one_predeclared_fallback_not_an_improvement_claim(self):
        value=select_candidates(self.results(False),self.ranking_config())
        self.assertEqual(value['candidate_arms'],['highres'])
        self.assertTrue(value['fallback_unqualified_candidate'])
        self.assertTrue(value['no_third_search_round'])
        self.assertEqual(value['planned_training_arm_epochs'],144)


if __name__=='__main__':
    unittest.main(verbosity=2)
