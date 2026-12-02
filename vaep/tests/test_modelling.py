"""Leakage-relevant model contracts and metric behavior on controlled outcomes."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from vaep.modelling import feature_columns, make_model, match_bootstrap, metrics, reliability
from vaep.evaluate import run as evaluate_run


class ModellingTests(unittest.TestCase):
    def test_test_partition_cannot_be_opened_implicitly(self):
        with self.assertRaisesRegex(ValueError, 'unseal-test'):
            evaluate_run(Path('/nonexistent'),Path('/nonexistent'),'test')

    def test_constant_prior_is_training_only(self):
        model=make_model('constant').fit(pd.DataFrame({'x':[1,2,3,4]}),[0,0,0,1])
        np.testing.assert_allclose(model.predict_proba(pd.DataFrame({'x':[100,200]}))[:,1],[.25,.25])

    def test_perfect_and_constant_probability_scores(self):
        constant=metrics([0,0,1,1],[.5]*4,.5)
        perfect=metrics([0,0,1,1],[0,0,1,1],.5)
        self.assertEqual(constant['brier_skill'],0)
        self.assertEqual(perfect['brier_skill'],1)
        self.assertEqual(perfect['roc_auc'],1)

    def test_single_class_match_metrics_remain_defined(self):
        result=metrics([0,0],[.01,.02],.01)
        self.assertIsNone(result['roc_auc'])
        self.assertIsNone(result['average_precision'])
        self.assertGreater(result['log_loss'],0)

    def test_match_resampling_keeps_paired_cluster_gains(self):
        result=match_bootstrap([0,1,0,1],[0,1,0,1],['a','a','b','b'],.5,draws=100)
        self.assertEqual(result['matches'],2)
        self.assertAlmostEqual(result['brier_gain']['estimate'],.25)
        self.assertAlmostEqual(result['brier_gain']['low_95'],.25)

    def test_tied_probabilities_not_split_across_calibration_bins(self):
        result=reliability([0,1,0],[.1]*3)
        self.assertEqual(len(result),1)
        self.assertEqual(result.n.iloc[0],3)

    def test_ablation_excludes_identity_and_future_context(self):
        columns=['a0_start_x','a0_end_y','a0_type_pass','a0_result_success','goals_for']
        self.assertEqual(feature_columns(columns,'location_type'),columns[:3])


if __name__=='__main__':unittest.main()
