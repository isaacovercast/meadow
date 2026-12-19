import csv
import functools
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch

from meadow import test_smoothing_and_decay as run_sweep
from meadow.cv import _decay_defaults
from meadow.data import SpeciesData
from meadow.model import MultiSpeciesResistanceModel
from meadow.train import build_species_graphs, split_pairs, train_model


def species_at(coords, name="example"):
    coords = np.asarray(coords, dtype=float)
    return SpeciesData(name, np.zeros((len(coords), 2)), coords)


class TestDecayDefaults(unittest.TestCase):
    def test_replicates_do_not_change_sampling_scale(self):
        coords = [[0, 0], [0, .1], [0, .2], [0, 1]]
        expected, diagnostics = _decay_defaults([species_at(coords)], 1.)
        repeated, repeated_diagnostics = _decay_defaults([species_at(coords * 20)], 1.)
        self.assertEqual(expected, repeated)
        self.assertEqual(diagnostics, repeated_diagnostics)
        self.assertTrue(0 < expected[0] < expected[1] < expected[2])

    def test_larger_extent_and_sampling_gaps_increase_defaults(self):
        coords = np.array([[0, 0], [0, .1], [0, .2], [0, 1]])
        small, _ = _decay_defaults([species_at(coords)], .1)
        large, _ = _decay_defaults([species_at(coords * 10)], .1)
        np.testing.assert_allclose(large, np.array(small) * 10)

    def test_extent_guard_handles_two_dense_distant_clusters(self):
        coords = [[0, lon + shift] for lon in [0, .001, .002] for shift in [0, 10]]
        values, diagnostics = _decay_defaults([species_at(coords)], 1.)
        self.assertGreaterEqual(values[0], .05 * diagnostics["study_extent_km"])
        self.assertLess(diagnostics["nearest_site_q75_km"], 1.)
        self.assertGreater(values[0], 50.)

    def test_mesh_resolution_and_sparse_extent_bound(self):
        values, _ = _decay_defaults([species_at([[0, 0], [0, 1]])], 28.3)
        self.assertGreaterEqual(values[0], 28.3)
        sparse, diag = _decay_defaults([species_at([[0, 0], [0, 10]])], 1.)
        self.assertLessEqual(sparse[-1], 1.05 * diag["study_extent_km"])

    def test_geodesic_distances_handle_high_latitudes_and_dateline(self):
        _, diagnostics = _decay_defaults([species_at([[70, 179.5], [70, -179.5], [70, 179.6]])], 1.)
        self.assertLess(diagnostics["study_extent_km"], 40.)
        self.assertGreater(diagnostics["study_extent_km"], 30.)
        aliased = species_at([[0, -180], [0, 180], [0, 179]])
        ordinary = species_at([[0, -180], [0, 179]])
        self.assertEqual(_decay_defaults([aliased], 1.), _decay_defaults([ordinary], 1.))

    def test_invalid_coordinates_and_no_distinct_sites(self):
        for coords in ([[0, 0], [0, 0]], [[100, 0], [0, 0]], [[0, np.nan], [0, 0]]):
            with self.subTest(coords=coords), self.assertRaises(ValueError):
                _decay_defaults([species_at(coords)], 1.)


class TestSmoothingDecaySweep(unittest.TestCase):
    def fixture(self, folder):
        coords = np.array([[10 + .2 * row, 20 + .2 * col] for row in range(2) for col in range(4)])
        graph = nx.Graph()
        for index, (lat, lon) in enumerate(coords):
            graph.add_node(str(index), lat=float(lat), lon=float(lon))
        for i in range(8):
            for j in range(i + 1, 8):
                if np.linalg.norm(coords[i] - coords[j]) < .3:
                    graph.add_edge(str(i), str(j))
        graph_path = folder / "mesh.gml"
        nx.write_gml(graph, graph_path)
        rng = np.random.default_rng(3)
        species = [SpeciesData("alpha", rng.normal(size=(6, 4)), coords[:6].copy()),
                   SpeciesData("beta", rng.normal(size=(6, 4)), coords[2:].copy())]
        graph_kwargs = dict(input_graph=graph_path, mesh_env=np.arange(8, dtype=float)[:, None])
        training = dict(epochs=2, hidden_dim=4, min_val_pairs=1, val_strategy="pair", log_every=0)
        plot = dict(basemap=False, figsize=(5, 4))
        return species, graph_kwargs, training, plot

    def test_default_grid_outputs_fixed_splits_and_correct_weighted_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            species, graph_kwargs, training, plot = self.fixture(folder)
            original = [(sp.genotypes.copy(), sp.sample_coords.copy()) for sp in species]
            splits = []

            @functools.wraps(train_model)
            def recording_train(graphs, **kwargs):
                splits.append([(g.pair_i.copy(), g.pair_j.copy(), g.pair_dist.copy(),
                                g.val_pair_i.copy(), g.val_pair_j.copy(), g.val_pair_dist.copy()) for g in graphs])
                return train_model(graphs, **kwargs)

            torch.manual_seed(123)
            rng_state, threads = torch.get_rng_state().clone(), torch.get_num_threads()
            with patch("meadow.cv.train_model", recording_train):
                result = run_sweep(species, folder / "sweep", graph_kwargs=graph_kwargs,
                                   train_kwargs=training, multi_plot_kwargs=plot, shared_plot_kwargs=plot,
                                   show_progress=False)
            self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
            self.assertEqual(threads, torch.get_num_threads())
            self.assertEqual(len(result.candidates), 18)
            self.assertEqual(len(splits), 18)
            for current in splits[1:]:
                for expected_species, actual_species in zip(splits[0], current):
                    for expected, actual in zip(expected_species, actual_species):
                        np.testing.assert_array_equal(expected, actual)
            for sp, (genotypes, coords) in zip(species, original):
                np.testing.assert_array_equal(sp.genotypes, genotypes)
                np.testing.assert_array_equal(sp.sample_coords, coords)
            expected = {f"{int(d) if d.is_integer() else d}-{s}-{m}.png" for d, s, m in
                        itertools.product(result.support_decay_km, [.1, .5, .9], [True, False])}
            for kind in ("multi", "shared"):
                self.assertEqual({p.name for p in (result.output_dir / kind).glob("*.png")}, expected)
            with (result.output_dir / "figure_manifest.csv").open() as file:
                manifest = list(csv.DictReader(file))
            self.assertEqual(len(manifest), 38)
            self.assertTrue(json.loads((result.output_dir / "progress.json").read_text())["finished"])
            with (result.output_dir / "results.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 18)
            self.assertEqual(len(result.comparison_figures), 2)
            self.assertEqual(result.best.mean_validation_mse,
                             min(c.mean_validation_mse for c in result.candidates))
            # Recompute held-out error independently from the saved checkpoint.
            # Unsupported nodes must attenuate conductance during scoring, too.
            best = result.best
            checkpoint = torch.load(result.output_dir / best.model_file, weights_only=True)
            model = MultiSpeciesResistanceModel(**checkpoint["model_kwargs"])
            model.load_state_dict(checkpoint["state_dict"])
            graphs, _ = build_species_graphs(species, include_coord_midpoint=best.include_coord_midpoint,
                                              support_decay_km=best.support_decay_km, **graph_kwargs)
            unweighted = []
            with torch.no_grad():
                for index, graph in enumerate(graphs):
                    split = split_pairs(graph.pair_i, graph.pair_j, graph.pair_dist, graph.num_nodes,
                                        strategy="pair", min_val_pairs=1, seed=index)
                    features = torch.from_numpy(graph.edge_features)
                    edges = torch.from_numpy(graph.edge_index)
                    target = torch.from_numpy(split[5])
                    for support in [torch.from_numpy(graph.edge_support_weight), None]:
                        matrix, _, _ = model.resistance_matrix(index, edges, features, graph.num_nodes,
                                                               edge_support_weight=support)
                        prediction = model.alpha[index] + model.beta[index] * matrix[split[3], split[4]]
                        loss = float(torch.mean((prediction - target) ** 2))
                        if support is None:
                            unweighted.append(loss)
                        else:
                            self.assertAlmostEqual(loss, best.validation_mse[graph.name], places=10)
            self.assertFalse(np.allclose(unweighted, list(best.validation_mse.values())))

    def test_spawned_workers_and_explicit_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            species, graph_kwargs, training, plot = self.fixture(folder)
            result = run_sweep(species, folder / "parallel", support_decay_km=(150,),
                               edge_smoothing=(.1, .5), include_coord_midpoint=(False,),
                               graph_kwargs=graph_kwargs, train_kwargs=training,
                               multi_plot_kwargs=plot, shared_plot_kwargs=plot, n_jobs=2, show_progress=False)
            self.assertEqual(result.support_decay_km, (150.,))
            self.assertEqual(len(result.candidates), 2)
            self.assertEqual(len(list(result.output_dir.rglob("*.png"))), 5)
            self.assertEqual(result.decay_diagnostics["method"], "explicit values")

    def test_invalid_options_rejected_before_creating_outputs(self):
        invalid = [dict(edge_smoothing=[]), dict(edge_smoothing=[np.nan]),
                   dict(edge_smoothing=[1.1]), dict(edge_smoothing=[.1, .1]),
                   dict(support_decay_km=[0]), dict(support_decay_km=[np.inf]),
                   dict(include_coord_midpoint=[1]), dict(include_coord_midpoint=[True, True]),
                   dict(n_jobs=0), dict(torch_threads=0), dict(seed=-1),
                   dict(train_kwargs={"val_fraction": 0}), dict(train_kwargs={"edge_smoothing": .1}),
                   dict(graph_kwargs={"support_decay_km": 50}),
                   dict(shared_plot_kwargs={"outfile": "oops.png"})]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "sweep"
            for kwargs in invalid:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    run_sweep([species_at([[0, 0], [0, 1]])], output, **kwargs)
                self.assertFalse(output.exists())

    def test_existing_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            sentinel = output / "keep.txt"
            sentinel.write_text("previous results")
            with self.assertRaisesRegex(ValueError, "empty"):
                run_sweep([species_at([[0, 0], [0, 1]])], output)
            self.assertEqual(sentinel.read_text(), "previous results")

    def test_failed_fit_keeps_error_log_and_marks_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            species, graph_kwargs, training, plot = self.fixture(folder)
            output = folder / "failure"
            rng_state, threads = torch.get_rng_state().clone(), torch.get_num_threads()
            with patch("meadow.cv._sweep_plot", side_effect=ValueError("deliberate render failure")):
                with self.assertRaisesRegex(RuntimeError, "150-0.1-False"):
                    run_sweep(species, output, support_decay_km=(150,), edge_smoothing=(.1,),
                              include_coord_midpoint=(False,), graph_kwargs=graph_kwargs,
                              train_kwargs=training, multi_plot_kwargs=plot, shared_plot_kwargs=plot,
                              show_progress=False)
            self.assertEqual(json.loads((output / "progress.json").read_text())["status"], "failed")
            self.assertIn("deliberate render failure", (output / "run_details/150-0.1-False.log").read_text())
            self.assertTrue(torch.equal(rng_state, torch.get_rng_state()))
            self.assertEqual(threads, torch.get_num_threads())


if __name__ == "__main__":
    unittest.main()
