"""Regression checks for fixed-grid CV, baseline comparisons, and edge variation."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import torch

from meadow.cv import _evaluate_fold_model, build_graph_cv_folds, choose_edge_smoothing_cv
from meadow.data import SpeciesData
from meadow.graph import SpeciesGraph
from meadow.model import MultiSpeciesResistanceModel
from meadow.train import build_species_graphs


def graph():
    coords = np.column_stack([np.full(8, 40.), -73. + .01*np.arange(8)])
    edges = np.column_stack([np.arange(7), np.arange(1, 8)]).astype(np.int64)
    pi, pj = np.triu_indices(8, 1)
    return SpeciesGraph(
        name="example", node_coords=coords, sample_coords=coords.copy(), num_nodes=8,
        edge_index=edges, edge_features=np.column_stack([np.linspace(-1., 1., 7), np.ones(7)]),
        pair_i=pi, pair_j=pj, pair_dist=.2 + .03*abs(pi-pj),
        edge_support_weight=np.linspace(.25, 1., 7),
    )


OPTIONS = dict(n_folds=2, min_train_pairs=1, min_val_pairs=1,
               min_train_nodes=2, min_val_nodes=2, min_supported_species=1,
               show_progress=False, outdir=None)


class TestFixedGridSmoothing(unittest.TestCase):
    def fake_search(self, **kwargs):
        calls = []

        def train(graphs, *, epochs, edge_smoothing, **options):
            calls.append((id(graphs[0]), edge_smoothing, epochs, float(torch.rand(())), options))
            return SimpleNamespace(value=edge_smoothing)

        def score(model, graphs):
            return dict(model_mse=.2 + (model.value - .05)**2, constant_mse=.5,
                        edge_cv=.3, edge_q90_q10=2.)

        with patch("meadow.cv.train_model", side_effect=train), \
                patch("meadow.cv._evaluate_fold_model", side_effect=score):
            result = choose_edge_smoothing_cv([graph()], **dict(OPTIONS, **kwargs))
        return result, calls

    def test_ten_fixed_defaults_share_initialization_and_keep_training_settings(self):
        state = torch.get_rng_state().clone()
        result, calls = self.fake_search(epochs=7, patience=3, min_delta=.02)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(set(result.edge_smoothing), {0., .01, .025, .05, .075, .1, .15, .2, .3, .5})
        self.assertEqual(len(calls), 20)  # One fresh fit per value and fold; no pilot or continuation.
        self.assertTrue(all(c[2] == 7 and c[4]["patience"] == 3 and c[4]["min_delta"] == .02
                            for c in calls))
        self.assertTrue(all("model" not in c[4] for c in calls))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for fold in {call[0] for call in calls}:
            self.assertEqual(len({c[3] for c in calls if c[0] == fold}), 1)
        self.assertEqual(result.iloc[0].edge_smoothing, .05)
        self.assertTrue(result.model_mse.is_monotonic_increasing)
        np.testing.assert_allclose(result.improvement_percent, 100*(1-result.model_mse/result.constant_mse))
        self.assertTrue((result.edge_cv == .3).all())
        self.assertTrue((result.edge_q90_q10 == 2.).all())
        self.assertEqual(len(result.attrs["fold_assignments"]), 8)
        self.assertEqual(len(result.attrs["fold_summaries"]), 2)

    def test_explicit_numpy_grid_is_not_refined(self):
        result, calls = self.fake_search(smoothing_values=np.array([.3, .1]))
        self.assertEqual(list(result.edge_smoothing), [.1, .3])
        self.assertEqual(len(calls), 4)

    def test_bad_values_are_rejected(self):
        for values in ([], [-.1], [1.1], [np.nan]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                choose_edge_smoothing_cv([graph()], smoothing_values=values, **OPTIONS)

    def test_fold_aggregation_and_zero_baseline(self):
        metrics = [dict(model_mse=2., constant_mse=1., edge_cv=.1, edge_q90_q10=2.),
                   dict(model_mse=4., constant_mse=9., edge_cv=.3, edge_q90_q10=4.)]
        with patch("meadow.cv.train_model"), \
                patch("meadow.cv._evaluate_fold_model", side_effect=metrics):
            result = choose_edge_smoothing_cv([graph()], smoothing_values=[.1], **OPTIONS)
        row = result.iloc[0]
        self.assertEqual(row.model_mse, 3.)
        self.assertEqual(row.model_mse_std, 1.)
        self.assertEqual(row.constant_mse, 5.)
        self.assertAlmostEqual(row.improvement_percent, 40.)
        self.assertAlmostEqual(row.edge_cv, .2)
        self.assertEqual(row.edge_q90_q10, 3.)
        with patch("meadow.cv.train_model"), \
                patch("meadow.cv._evaluate_fold_model", return_value=dict(metrics[0], constant_mse=0.)):
            result = choose_edge_smoothing_cv([graph()], smoothing_values=[.1], **OPTIONS)
        self.assertTrue(np.isnan(result.iloc[0].improvement_percent))


class TestSmoothingIntegration(unittest.TestCase):
    def test_fold_score_includes_support_weights(self):
        g = graph()
        g.val_pair_i, g.val_pair_j, g.val_pair_dist = g.pair_i[-5:], g.pair_j[-5:], g.pair_dist[-5:]
        model = MultiSpeciesResistanceModel(1, 2, hidden_dim=4)
        with torch.no_grad():
            model.alpha.fill_(.2); model.beta.fill_(.3)
            errors = []
            for support in (torch.from_numpy(g.edge_support_weight), None):
                R = model.resistance_matrix(0, torch.from_numpy(g.edge_index),
                    torch.from_numpy(g.edge_features), g.num_nodes, support)[0]
                pred = model.alpha[0]+model.beta[0]*R[g.val_pair_i,g.val_pair_j]
                errors.append(float(torch.mean((pred-torch.from_numpy(g.val_pair_dist))**2)))
        metrics = _evaluate_fold_model(model, [g])
        self.assertAlmostEqual(metrics["model_mse"], errors[0])
        self.assertNotAlmostEqual(metrics["model_mse"], errors[1])
        expected_constant = np.mean((g.pair_dist.mean()-g.val_pair_dist)**2)
        self.assertAlmostEqual(metrics["constant_mse"], expected_constant)
        self.assertNotAlmostEqual(expected_constant, np.var(g.val_pair_dist))
        self.assertAlmostEqual(metrics["edge_cv"], 0.)
        self.assertAlmostEqual(metrics["edge_q90_q10"], 1.)

    def test_species_balancing_indices_and_nonuniform_edges(self):
        training_only, first, second = graph(), graph(), graph()
        first.val_pair_i, first.val_pair_j = first.pair_i[:3], first.pair_j[:3]
        first.val_pair_dist = np.array([1., 2., 3.])
        second.val_pair_i, second.val_pair_j = second.pair_i[:1], second.pair_j[:1]
        second.val_pair_dist = np.array([4.])

        class Model:
            alpha = torch.zeros(3)
            beta = torch.ones(3)

            def eval(self):
                pass

            def resistance_matrix(self, index, edge_index, edge_feat, num_nodes, **kwargs):
                return torch.full((num_nodes, num_nodes), float(index)), None, None

            def edge_resistance(self, index, edge_feat):
                return torch.arange(1., 8.) * index, None, None

        metrics = _evaluate_fold_model(Model(), [training_only, first, second])
        self.assertAlmostEqual(metrics["model_mse"], (np.mean((1.-first.val_pair_dist)**2)+4.)/2)
        expected = np.mean([np.mean((g.pair_dist.mean()-g.val_pair_dist)**2) for g in (first, second)])
        self.assertAlmostEqual(metrics["constant_mse"], expected)
        edges = np.arange(1., 8.)
        self.assertAlmostEqual(metrics["edge_cv"], edges.std()/edges.mean())
        low, high = np.percentile(edges, [10, 90])
        self.assertAlmostEqual(metrics["edge_q90_q10"], high/low)

    def test_real_training_returns_ten_candidates_without_mutating_input(self):
        g = graph(); original = copy.deepcopy(g)
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            result = choose_edge_smoothing_cv([g], epochs=2, hidden_dim=4, lr=.001, **OPTIONS)
        finally:
            torch.set_num_threads(threads)
        self.assertEqual(len(result), 10)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        self.assertTrue(result.model_mse.is_monotonic_increasing)
        self.assertTrue((result.constant_mse == result.constant_mse.iloc[0]).all())
        self.assertTrue((result.edge_cv >= 0.).all())
        self.assertTrue((result.edge_q90_q10 >= 1.).all())
        np.testing.assert_array_equal(g.pair_dist, original.pair_dist)
        np.testing.assert_array_equal(g.pair_i, original.pair_i)
        self.assertIsNone(g.val_pair_i)

    def test_midpoint_features_default_to_true(self):
        g = graph()
        with tempfile.TemporaryDirectory() as tmp:
            network = nx.Graph()
            for i, (lat, lon) in enumerate(g.node_coords):
                network.add_node(str(i), lat=float(lat), lon=float(lon))
            network.add_edges_from((str(i), str(j)) for i,j in g.edge_index)
            path = Path(tmp)/"mesh.gml"; nx.write_gml(network, path)
            species = [SpeciesData("example", np.arange(32).reshape(8,4), g.sample_coords)]
            default, _ = build_species_graphs(species, input_graph=path)
            disabled, _ = build_species_graphs(species, input_graph=path, include_coord_midpoint=False)
        self.assertEqual(default[0].edge_features.shape[1], disabled[0].edge_features.shape[1]+2)
        np.testing.assert_array_equal(default[0].pair_dist, disabled[0].pair_dist)


class TestCVFigureOutputs(unittest.TestCase):
    def test_final_refits_recombine_supplied_pairs_and_preserve_cv_scores(self):
        g = graph()
        g.val_pair_i, g.val_pair_j, g.val_pair_dist = (g.pair_i[-5:].copy(),
            g.pair_j[-5:].copy(), g.pair_dist[-5:].copy())
        g.pair_i, g.pair_j, g.pair_dist = g.pair_i[:-5].copy(), g.pair_j[:-5].copy(), g.pair_dist[:-5].copy()
        original = copy.deepcopy(g)
        calls = []

        def train(graphs, *, edge_smoothing, **options):
            calls.append((graphs, edge_smoothing, options, float(torch.rand(()))))
            return SimpleNamespace(value=edge_smoothing, eval=lambda: None)

        def score(model, graphs):
            self.assertIsNotNone(graphs[0].val_pair_i)
            return dict(model_mse=.2+model.value, constant_mse=1., edge_cv=.1, edge_q90_q10=1.5)

        state = torch.get_rng_state().clone()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"nested"/"figures"
            with patch("meadow.cv.train_model", side_effect=train), \
                    patch("meadow.cv._evaluate_fold_model", side_effect=score) as scorer, \
                    patch("meadow.cv._save_cv_figures") as save:
                result = choose_edge_smoothing_cv([g], smoothing_values=[.1, .3], epochs=7,
                    patience=3, min_delta=.02, **dict(OPTIONS, outdir=output))
            self.assertTrue((output/"shared").is_dir())
            self.assertTrue((output/"multi").is_dir())
            self.assertEqual(result.attrs["outdir"], str(output.resolve()))
            self.assertEqual(len(calls), 6)
            self.assertEqual(scorer.call_count, 4)  # Refit errors never enter held-out scores.
            self.assertEqual(save.call_count, 2)
            refits = [call for call in calls if call[0][0].val_pair_i is None]
            self.assertEqual(len(refits), 2)
            self.assertEqual(refits[0][3], refits[1][3])
            for graphs, value, options, draw in refits:
                self.assertIsNot(graphs[0], g)
                np.testing.assert_array_equal(graphs[0].pair_dist,
                    np.concatenate([original.pair_dist, original.val_pair_dist]))
                self.assertIsNone(graphs[0].val_pair_dist)
                self.assertEqual(options["epochs"], 7)
                self.assertEqual(options["val_fraction"], 0.)
                self.assertEqual(options["seed"], 0)
            np.testing.assert_allclose(result.model_mse, [.3, .5])
            np.testing.assert_allclose(result.improvement_percent, [70., 50.])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for name in ("pair_i", "pair_j", "pair_dist", "val_pair_i", "val_pair_j", "val_pair_dist"):
            np.testing.assert_array_equal(getattr(g, name), getattr(original, name))

    def test_cv_folds_recombine_existing_validation_pairs(self):
        unsplit = graph()
        split = copy.deepcopy(unsplit)
        split.val_pair_i, split.val_pair_j, split.val_pair_dist = (
            split.pair_i[-10:].copy(),
            split.pair_j[-10:].copy(),
            split.pair_dist[-10:].copy(),
        )
        split.pair_i, split.pair_j, split.pair_dist = (
            split.pair_i[:-10].copy(),
            split.pair_j[:-10].copy(),
            split.pair_dist[:-10].copy(),
        )
        original_split = copy.deepcopy(split)

        unsplit_folds, unsplit_summaries = build_graph_cv_folds(
            [unsplit], n_folds=2, min_train_pairs=6, min_val_pairs=6, min_train_nodes=2, min_val_nodes=2
        )
        split_folds, split_summaries = build_graph_cv_folds(
            [split], n_folds=2, min_train_pairs=6, min_val_pairs=6, min_train_nodes=2, min_val_nodes=2
        )
        np.testing.assert_array_equal(split_folds, unsplit_folds)
        for expected, actual in zip(unsplit_summaries, split_summaries):
            self.assertEqual(
                actual.species_stats["example"].train_pairs,
                expected.species_stats["example"].train_pairs,
            )
            self.assertEqual(
                actual.species_stats["example"].val_pairs,
                expected.species_stats["example"].val_pairs,
            )

        for name in ("pair_i", "pair_j", "pair_dist", "val_pair_i", "val_pair_j", "val_pair_dist"):
            np.testing.assert_array_equal(getattr(split, name), getattr(original_split, name))

    def test_real_plots_save_one_titled_shared_and_multi_png_per_value(self):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        from PIL import Image

        first, second = graph(), graph()
        second.name = "second"
        second.pair_dist = second.pair_dist + .1
        caller_figure = plt.figure()
        before = set(plt.get_fignums())
        original_save = Figure.savefig
        titles = {}

        def save(figure, path, **kwargs):
            titles[str(Path(path).relative_to(output))] = figure._suptitle.get_text()
            return original_save(figure, path, **kwargs)

        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp)
                # Keep the real plotting/rendering path; tile downloads are not part of this test.
                with patch("contextily.add_basemap"), patch.object(Figure, "savefig", new=save):
                    result = choose_edge_smoothing_cv([first, second], smoothing_values=[.1, .3],
                        epochs=2, hidden_dim=4, lr=.001, **dict(OPTIONS, outdir=output))
                expected = {f"{folder}/edge_smoothing_{value}.png"
                            for folder in ("shared", "multi") for value in (.1, .3)}
                self.assertEqual({str(p.relative_to(output)) for p in output.rglob("*.png")}, expected)
                for name in expected:
                    value = name.split("edge_smoothing_")[1][:-4]
                    self.assertIn(f"edge_smoothing={value}", titles[name])
                    self.assertIn("Final fit on all supplied pairs", titles[name])
                    with Image.open(output/name) as image:
                        image.verify()
                self.assertTrue(np.isfinite(result.to_numpy()).all())
                self.assertIsNone(first.val_pair_i)
                self.assertIsNone(second.val_pair_i)
            self.assertEqual(set(plt.get_fignums()), before)
        finally:
            torch.set_num_threads(threads)
            plt.close(caller_figure)


if __name__ == "__main__":
    unittest.main()
