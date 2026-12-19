"""Regression checks for checkpoint timing and held-out baseline reporting."""

import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from meadow.graph import SpeciesGraph
from meadow.model import MultiSpeciesResistanceModel
from meadow.train import _edge_smoothing_penalty, split_pairs, train_model


class ScalarPredictionModel(nn.Module):
    """An optimizable scalar prediction makes checkpoint errors observable."""

    def __init__(self, num_species, edge_feat_dim, hidden_dim=32):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(num_species))
        self.alpha = nn.Parameter(torch.zeros(num_species), requires_grad=False)
        self.beta = nn.Parameter(torch.ones(num_species), requires_grad=False)

    def resistance_matrix(self, species_idx, edge_index, edge_feat, num_nodes,
                          edge_support_weight=None):
        theta = self.theta[species_idx]
        matrix = theta.expand(num_nodes, num_nodes)
        logits = (theta * 0).expand(len(edge_index))
        return matrix, logits, logits


def graph(name="example", train=1., validation=(0., 0.)):
    result = SpeciesGraph(
        name=name,
        edge_index=np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64),
        edge_features=np.array([[.2], [.5], [.7]], dtype=np.float64),
        node_coords=np.array([[0., 0.], [0., 1.], [1., 0.]]),
        sample_coords=np.array([[0., 0.], [0., 1.], [1., 0.]]),
        pair_i=np.array([0]), pair_j=np.array([1]),
        pair_dist=np.array([train], dtype=np.float64), num_nodes=3,
        edge_support_weight=np.array([.5, 1., .25]),
    )
    if validation is not None:
        result.val_pair_i = np.array([0, 1])
        result.val_pair_j = np.array([2, 2])
        result.val_pair_dist = np.array(validation, dtype=np.float64)
    return result


def path_graph(name="example"):
    return SpeciesGraph(
        name=name,
        edge_index=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64),
        edge_features=np.array([[.1, -.5], [.9, .8], [.3, 1.2]], dtype=np.float64),
        node_coords=np.array([[0., 0.], [0., 1.], [0., 2.], [0., 3.]]),
        sample_coords=np.array([[0., 0.], [0., 1.], [0., 2.], [0., 3.]]),
        pair_i=np.array([0, 0, 0]), pair_j=np.array([1, 2, 3]),
        pair_dist=np.ones(3), num_nodes=4,
        edge_support_weight=np.array([1., .5, 1.]),
        val_pair_i=np.array([1, 2]), val_pair_j=np.array([2, 3]),
        val_pair_dist=np.ones(2),
    )


def uniform_matrix(g):
    model = MultiSpeciesResistanceModel(1, g.edge_features.shape[1])
    with torch.no_grad():
        return model.resistance_matrix(
            0, torch.from_numpy(g.edge_index), torch.from_numpy(g.edge_features),
            g.num_nodes, None if g.edge_support_weight is None
            else torch.from_numpy(g.edge_support_weight),
        )[0].numpy()


class TestOccupiedSiteHoldout(unittest.TestCase):
    def test_empty_mesh_nodes_do_not_change_site_holdout_or_allow_site_overlap(self):
        # Sparse node IDs and a much larger empty mesh must give the same split.
        sites = 100 + 7 * np.arange(64)
        i, j = np.triu_indices(len(sites), 1)
        pair_i, pair_j = sites[i], sites[j]
        targets = pair_i.astype(float) * 1000 + pair_j
        first = split_pairs(pair_i, pair_j, targets, num_nodes=600, seed=0)
        larger = split_pairs(pair_i, pair_j, targets, num_nodes=100_000, seed=0)
        for a, b in zip(first, larger):
            np.testing.assert_array_equal(a, b)
        train_sites = np.unique(np.r_[first[0], first[1]])
        val_sites = np.unique(np.r_[first[3], first[4]])
        self.assertEqual(len(train_sites), 51)
        self.assertEqual(len(val_sites), 13)
        self.assertEqual(len(first[2]), 1275)
        self.assertEqual(len(first[5]), 78)
        self.assertEqual(np.intersect1d(train_sites, val_sites).size, 0)
        np.testing.assert_array_equal(np.union1d(train_sites, val_sites), sites)
        for offset in (0, 3):
            np.testing.assert_array_equal(first[offset+2],
                                          first[offset].astype(float)*1000+first[offset+1])


class TestTrainingInitialization(unittest.TestCase):
    def initialize(self, graphs, **kwargs):
        options = dict(epochs=0, val_fraction=0, log_every=0, report_validation=False)
        options.update(kwargs)
        return train_model(graphs, **options)

    def test_initial_edge_resistances_are_uniform_across_features_and_species(self):
        features = torch.tensor([[-100., 20.], [0., 0.], [9., -4.], [100., 1.]])
        hidden_weights = []
        for seed in [0, 1]:
            torch.manual_seed(seed)
            model = MultiSpeciesResistanceModel(2, 2)
            hidden_weights.append(model.shared.net[0].weight.detach().clone())
            for species in [0, 1]:
                resistance, shared, specific = model.edge_resistance(species, features)
                torch.testing.assert_close(shared, torch.zeros(4), rtol=0, atol=0)
                torch.testing.assert_close(specific, torch.zeros(4), rtol=0, atol=0)
                torch.testing.assert_close(resistance, torch.full((4,), np.log(2.) + 1e-4))
        self.assertFalse(torch.equal(*hidden_weights))

    def test_calibration_recovers_training_relationship_with_support_weights(self):
        g = path_graph()
        R = uniform_matrix(g)
        g.pair_dist = .3 + .2 * R[g.pair_i, g.pair_j]
        model = self.initialize([g])
        self.assertAlmostEqual(float(model.alpha[0].detach()), .3)
        self.assertAlmostEqual(float(model.beta[0].detach()), .2)
        self.assertTrue(model.alpha.requires_grad)
        self.assertTrue(model.beta.requires_grad)

    def test_each_species_gets_its_own_initial_calibration(self):
        first, second = path_graph("first"), path_graph("second")
        R = uniform_matrix(first)
        first.pair_dist = .3 + .2 * R[first.pair_i, first.pair_j]
        second.pair_dist = 4. + .8 * R[second.pair_i, second.pair_j]
        model = self.initialize([first, second])
        np.testing.assert_allclose(model.alpha.detach().numpy(), [.3, 4.], atol=1e-12)
        np.testing.assert_allclose(model.beta.detach().numpy(), [.2, .8], atol=1e-12)

    def test_validation_targets_do_not_affect_initialization(self):
        first = path_graph()
        first.pair_dist = np.array([2., 3., 7.])
        second = copy.deepcopy(first)
        second.val_pair_dist = np.array([1e8, -1e8])
        torch.manual_seed(0)
        first_model = self.initialize([first])
        torch.manual_seed(0)
        second_model = self.initialize([second])
        for key, value in first_model.state_dict().items():
            torch.testing.assert_close(value, second_model.state_dict()[key], rtol=0, atol=0)

    def test_automatic_validation_split_precedes_calibration(self):
        g = path_graph()
        R = uniform_matrix(g)
        g.pair_i, g.pair_j = np.triu_indices(g.num_nodes, 1)
        g.pair_dist = .3 + .2 * R[g.pair_i, g.pair_j]
        split = split_pairs(g.pair_i, g.pair_j, g.pair_dist, g.num_nodes,
                            val_fraction=1/3, strategy="pair", seed=0)
        held_out = set(zip(split[3], split[4]))
        for index, pair in enumerate(zip(g.pair_i, g.pair_j)):
            if pair in held_out:
                g.pair_dist[index] = 1e6
        g.val_pair_i = g.val_pair_j = g.val_pair_dist = None
        model = self.initialize([g], val_fraction=1/3, val_strategy="pair", seed=0)
        self.assertTrue(np.all(g.val_pair_dist == 1e6))
        self.assertAlmostEqual(float(model.alpha[0].detach()), .3)
        self.assertAlmostEqual(float(model.beta[0].detach()), .2)

    def test_single_training_pair_falls_back_to_training_mean(self):
        model = self.initialize([graph(train=2.)])
        self.assertEqual(float(model.alpha[0].detach()), 2.)
        self.assertEqual(float(model.beta[0].detach()), 0.)

    def test_nearly_equal_resistances_do_not_produce_a_huge_multiplier(self):
        g = graph()
        g.edge_support_weight = None
        g.pair_i = np.array([0, 1])
        g.pair_j = np.array([1, 2])
        g.pair_dist = np.array([2., 4.])
        model = self.initialize([g])
        self.assertEqual(float(model.alpha[0].detach()), 3.)
        self.assertEqual(float(model.beta[0].detach()), 0.)

    def test_negative_initial_slope_falls_back_to_constant_prediction(self):
        g = path_graph()
        R = uniform_matrix(g)
        g.pair_dist = 10. - .2 * R[g.pair_i, g.pair_j]
        model = self.initialize([g])
        self.assertAlmostEqual(float(model.alpha[0].detach()), g.pair_dist.mean())
        self.assertEqual(float(model.beta[0].detach()), 0.)

    def test_constant_targets_stay_constant_without_an_artificial_map(self):
        g = path_graph()
        g.pair_dist[:] = g.val_pair_dist[:] = 1.5
        model = train_model([g], epochs=5, val_fraction=0, log_every=0,
                            report_validation=False)
        self.assertEqual(float(model.alpha[0].detach()), 1.5)
        self.assertEqual(float(model.beta[0].detach()), 0.)
        self.assertEqual(model.validation_metrics[g.name]["model_mse"], 0.)
        values = model.edge_resistance(0, torch.from_numpy(g.edge_features))[0].detach().numpy()
        self.assertEqual(float(np.ptp(values)), 0.)

    def test_uniform_start_can_learn_nonuniform_edges(self):
        torch.manual_seed(0)
        g = path_graph()
        g.pair_dist = np.array([2., 3., 7.])
        model = train_model([g], epochs=4, val_fraction=0, patience=0,
                            restore_best=False, lr=1e-3, log_every=0,
                            report_validation=False)
        values = model.edge_resistance(0, torch.from_numpy(g.edge_features))[0].detach().numpy()
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(float(np.ptp(values)), 1e-8)


class TestTrainingContinuation(unittest.TestCase):
    def train(self, graphs, **kwargs):
        options = dict(epochs=3, lr=1e-3, patience=0, log_every=0,
                       report_validation=False, restore_best=False)
        options.update(kwargs)
        return train_model(graphs, **options)

    def test_supplied_weights_and_calibration_are_retained_without_resplitting(self):
        g = path_graph()
        g.pair_dist = np.array([2., 3., 7.])
        model = self.train([g], hidden_dim=7)
        state = copy.deepcopy(model.state_dict())
        model.validation_metrics = {"stale": {}}
        with patch("meadow.train._initialize_calibration", side_effect=AssertionError), \
                patch("meadow.train.split_pairs", side_effect=AssertionError):
            returned = self.train([g], model=model, epochs=0, hidden_dim=99)
        self.assertIs(returned, model)
        for key, value in state.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        self.assertNotIn("stale", model.validation_metrics)
        self.assertIn(g.name, model.validation_metrics)

    def test_continuation_updates_weights_and_preserves_automatic_holdout(self):
        g = path_graph()
        g.pair_i, g.pair_j = np.triu_indices(g.num_nodes, 1)
        g.pair_dist = np.array([1., 2., 5., 3., 6., 4.])
        g.val_pair_i = g.val_pair_j = g.val_pair_dist = None
        model = self.train([g], val_strategy="pair", val_fraction=1/3)
        pairs = {name: getattr(g, name).copy() for name in
                 ["pair_i", "pair_j", "pair_dist", "val_pair_i", "val_pair_j", "val_pair_dist"]}
        state = copy.deepcopy(model.state_dict())
        with patch("meadow.train.split_pairs", side_effect=AssertionError):
            self.train([g], model=model, lr=3e-4, edge_smoothing=.3,
                       val_fraction=.8, seed=999)
        self.assertTrue(any(not torch.equal(value, model.state_dict()[key])
                            for key, value in state.items()))
        for name, value in pairs.items():
            np.testing.assert_array_equal(getattr(g, name), value)
        with torch.no_grad():
            R = model.resistance_matrix(
                0, torch.from_numpy(g.edge_index), torch.from_numpy(g.edge_features),
                g.num_nodes, torch.from_numpy(g.edge_support_weight),
            )[0]
            pred = model.alpha[0] + model.beta[0] * R[g.val_pair_i, g.val_pair_j]
            mse = float(torch.mean((pred - torch.from_numpy(g.val_pair_dist)) ** 2))
        self.assertAlmostEqual(model.validation_metrics[g.name]["model_mse"], mse)

    def test_continuation_without_validation_does_not_create_a_split(self):
        g = path_graph()
        g.pair_dist = np.array([2., 3., 7.])
        g.val_pair_i = g.val_pair_j = g.val_pair_dist = None
        model = self.train([g], val_fraction=0)
        with patch("meadow.train.split_pairs", side_effect=AssertionError):
            self.train([g], model=model)
        self.assertIsNone(g.val_pair_i)
        self.assertEqual(model.validation_metrics, {})

    def test_worse_continuation_restores_incoming_checkpoint(self):
        g = path_graph()
        g.pair_dist = np.array([2., 3., 7.])
        model = self.train([g])
        with torch.no_grad():
            R = model.resistance_matrix(
                0, torch.from_numpy(g.edge_index), torch.from_numpy(g.edge_features),
                g.num_nodes, torch.from_numpy(g.edge_support_weight),
            )[0]
            g.val_pair_dist = (model.alpha[0] + model.beta[0] *
                               R[g.val_pair_i, g.val_pair_j]).numpy().copy()
        state = copy.deepcopy(model.state_dict())
        self.train([g], model=model, lr=.1, epochs=4, restore_best=True)
        for key, value in state.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(model.validation_metrics[g.name]["model_mse"], 0.)

    def test_incompatible_model_is_rejected_before_graphs_are_changed(self):
        g = path_graph()
        for model, message in [(MultiSpeciesResistanceModel(2, 2), "number of species"),
                               (MultiSpeciesResistanceModel(1, 3), "feature width")]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.train([g], model=model)

    def test_second_order_smoothing_blend(self):
        logits = torch.tensor([0., 1., 2.], dtype=torch.float64)
        nbr_i = torch.tensor([0, 1], dtype=torch.int64)
        nbr_j = torch.tensor([1, 2], dtype=torch.int64)
        first = _edge_smoothing_penalty(logits, nbr_i, nbr_j, second_order_smoothing=False)
        blended = _edge_smoothing_penalty(logits, nbr_i, nbr_j, second_order_smoothing=True)
        # First-order: mean([(0-1)^2, (1-2)^2]) = 1.0
        # Second-order: nbr means are [1, 1, 1], diffs are [-1, 0, 1] -> mean = 2/3
        self.assertAlmostEqual(float(first), 1.0)
        self.assertAlmostEqual(float(blended), 0.2 * 1.0 + 0.8 * (2.0 / 3.0))

        g = path_graph()
        g.edge_nbr_i = np.array([0, 1], dtype=np.int64)
        g.edge_nbr_j = np.array([1, 2], dtype=np.int64)
        model = self.train([g], edge_smoothing=.3, second_order_smoothing=True, epochs=5)
        self.assertIsInstance(model, MultiSpeciesResistanceModel)


class TestTrainingCheckpoints(unittest.TestCase):
    def run_scalar(self, graphs, **kwargs):
        options = dict(lr=.1, epochs=8, patience=1, val_fraction=0,
                       log_every=0, report_validation=False)
        options.update(kwargs)
        # These tests deliberately fix the starting prediction to isolate
        # checkpoint/reporting behavior from the initialization policy.
        with patch("meadow.train.MultiSpeciesResistanceModel", ScalarPredictionModel), \
                patch("meadow.train._initialize_calibration"):
            return train_model(graphs, **options)

    def test_early_stop_restores_weights_that_produced_the_score(self):
        # Training moves the initial zero prediction toward one. Validation
        # prefers zero, so the correct best checkpoint is the initial model.
        model = self.run_scalar([graph()])
        self.assertEqual(float(model.theta[0].detach()), 0.)
        self.assertEqual(model.validation_metrics["example"]["model_mse"], 0.)

    def test_epoch_limit_also_restores_best_checkpoint(self):
        model = self.run_scalar([graph()], epochs=2, patience=0)
        self.assertEqual(float(model.theta[0].detach()), 0.)

    def test_restore_best_false_keeps_final_updated_weights(self):
        model = self.run_scalar([graph()], epochs=2, patience=0, restore_best=False)
        self.assertGreater(float(model.theta[0].detach()), .1)
        self.assertAlmostEqual(model.validation_metrics["example"]["model_mse"],
                               float(model.theta[0].detach()) ** 2)

    def test_reports_returned_model_and_training_mean_on_same_validation_pairs(self):
        g = graph(train=2., validation=(3., 4.))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            model = self.run_scalar([g], epochs=2, patience=0, report_validation=True)
        prediction = float(model.theta[0].detach())
        expected_model = float(np.mean((prediction - g.val_pair_dist) ** 2))
        expected_constant = float(np.mean((g.pair_dist.mean() - g.val_pair_dist) ** 2))
        metrics = model.validation_metrics["example"]
        self.assertAlmostEqual(metrics["model_mse"], expected_model)
        self.assertEqual(metrics["constant_mse"], 2.5)
        self.assertAlmostEqual(metrics["improvement_percent"],
                               100 * (1 - expected_model / expected_constant))
        self.assertIn("Validation [example]: model MSE=", output.getvalue())
        self.assertIn("constant MSE=2.5", output.getvalue())
        self.assertIn("improvement=", output.getvalue())

    def test_each_species_uses_its_own_training_mean(self):
        model = self.run_scalar([graph("first", 2., (3., 4.)),
                                 graph("second", 10., (14., 16.))], epochs=1)
        self.assertEqual(model.validation_metrics["first"]["constant_mse"], 2.5)
        self.assertEqual(model.validation_metrics["second"]["constant_mse"], 26.)

    def test_zero_baseline_error_has_no_percentage(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            model = self.run_scalar([graph(train=0.)], report_validation=True)
        metrics = model.validation_metrics["example"]
        self.assertEqual(metrics["constant_mse"], 0.)
        self.assertIsNone(metrics["improvement_percent"])
        self.assertIn("improvement=n/a", output.getvalue())

    def test_without_validation_no_summary_is_reported(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            model = self.run_scalar([graph(validation=None)], epochs=2, report_validation=True)
        self.assertEqual(model.validation_metrics, {})
        self.assertEqual(output.getvalue(), "")
        self.assertGreater(float(model.theta[0].detach()), 0.)

    def test_summary_can_be_silenced_without_losing_metrics(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            model = self.run_scalar([graph()])
        self.assertEqual(output.getvalue(), "")
        self.assertIn("example", model.validation_metrics)

    def test_real_resistance_model_metrics_include_support_weights(self):
        g = path_graph()
        g.pair_dist = np.array([2., 3., 7.])
        g.val_pair_dist = np.array([3., 4.])
        torch.manual_seed(3)
        model = train_model([g], epochs=3, val_fraction=0, log_every=0,
                            report_validation=False)
        with torch.no_grad():
            matrix = model.resistance_matrix(
                0, torch.from_numpy(g.edge_index), torch.from_numpy(g.edge_features),
                g.num_nodes, torch.from_numpy(g.edge_support_weight),
            )[0]
            pred = model.alpha[0] + model.beta[0] * matrix[g.val_pair_i, g.val_pair_j]
            mse = float(torch.mean((pred - torch.from_numpy(g.val_pair_dist)) ** 2))
            unweighted_matrix = model.resistance_matrix(
                0, torch.from_numpy(g.edge_index), torch.from_numpy(g.edge_features), g.num_nodes,
            )[0]
            unweighted_pred = model.alpha[0] + model.beta[0] * unweighted_matrix[g.val_pair_i, g.val_pair_j]
            unweighted_mse = float(torch.mean((unweighted_pred - torch.from_numpy(g.val_pair_dist)) ** 2))
        self.assertAlmostEqual(model.validation_metrics["example"]["model_mse"], mse)
        self.assertNotAlmostEqual(mse, unweighted_mse, places=6)

    def test_small_scale_targets_still_learn_under_regularization(self):
        g = path_graph()
        g.pair_dist = np.array([2., 3., 7.]) * 1e-3
        g.val_pair_dist = np.array([3., 4.]) * 1e-3
        torch.manual_seed(0)
        model = train_model(
            [g],
            epochs=5,
            val_fraction=0,
            patience=0,
            restore_best=False,
            lr=1e-2,
            l2_shared=1e-4,
            l2_species=1e-4,
            edge_smoothing=0.2,
            log_every=0,
            report_validation=False,
        )
        values = model.edge_resistance(0, torch.from_numpy(g.edge_features))[0].detach().numpy()
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(float(np.ptp(values)), 1e-5)


if __name__ == "__main__":
    unittest.main()
