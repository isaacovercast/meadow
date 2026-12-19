"""Archive integrity and interactive explorer regression checks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from meadow.explore_meadow import (
    _demo_input,
    _demo_species,
    compute_pca,
    discover_data_directories,
    filter_species_samples,
    graph_diagnostics,
    load_explorer_input,
    prepare_graphs,
    save_explorer_input,
)


class TestExplorerInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs, cls.species, cls.metadata = _demo_input()

    def test_round_trip_and_remeshing_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "graphs.npz"
            save_explorer_input(
                path,
                self.graphs,
                mesh_spacing_km=50,
                species_list=self.species,
                graph_kwargs=self.metadata["graph_kwargs"],
            )
            graphs, species, metadata = load_explorer_input(path.read_bytes())
        np.testing.assert_array_equal(graphs[0].edge_features, self.graphs[0].edge_features)
        np.testing.assert_array_equal(graphs[0].pair_dist, self.graphs[0].pair_dist)
        np.testing.assert_array_equal(species[0].genotypes, self.species[0].genotypes)
        self.assertEqual(metadata["graph_kwargs"]["buffer_km"], 50)

    def test_support_changes_without_mutating_source(self):
        original = self.graphs[0]
        original_weights = original.edge_support_weight.copy()
        near = prepare_graphs(self.graphs, 10)[0]
        far = prepare_graphs(self.graphs, 1000)[0]
        self.assertTrue(np.all(near.edge_support_weight <= far.edge_support_weight))
        self.assertTrue(np.any(near.edge_support_weight < far.edge_support_weight))
        near.pair_dist[:] = 0
        self.assertTrue(np.any(original.pair_dist > 0))
        np.testing.assert_array_equal(original.edge_support_weight, original_weights)
        self.assertGreater(len(near.edge_nbr_i), 0)

    def test_validation_targets_are_recombined(self):
        graph = prepare_graphs(self.graphs, 150)[0]
        expected = graph.pair_dist.copy()
        graph.val_pair_i, graph.val_pair_j, graph.val_pair_dist = (
            graph.pair_i[-3:],
            graph.pair_j[-3:],
            graph.pair_dist[-3:],
        )
        graph.pair_i, graph.pair_j, graph.pair_dist = (
            graph.pair_i[:-3],
            graph.pair_j[:-3],
            graph.pair_dist[:-3],
        )
        prepared = prepare_graphs([graph], 150)[0]
        np.testing.assert_array_equal(prepared.pair_dist, expected)
        self.assertIsNone(prepared.val_pair_dist)
        self.assertIsNotNone(graph.val_pair_dist)

    def test_diagnostics_and_invalid_rebuild_settings(self):
        diagnostics = graph_diagnostics(prepare_graphs(self.graphs, 150))
        self.assertEqual(diagnostics.iloc[0].components, 1)
        self.assertGreater(diagnostics.iloc[0].target_pairs, 0)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "input_graph"):
                save_explorer_input(
                    Path(folder) / "bad.npz",
                    self.graphs,
                    mesh_spacing_km=50,
                    species_list=self.species,
                    graph_kwargs={"input_graph": "fixed.gml"},
                )

    def test_qc_sample_filtering_and_pca(self):
        sp = _demo_species()[0]
        filtered = filter_species_samples(sp, {"sample_00", "sample_01"})
        self.assertEqual(len(filtered.sample_coords), len(sp.sample_coords) - 2)
        self.assertNotIn("sample_00", filtered.sample_names)
        coords_pca, ratios = compute_pca(filtered.genotypes)
        self.assertEqual(coords_pca.shape, (len(filtered.sample_coords), 2))
        self.assertEqual(len(ratios), 2)
        self.assertTrue(np.all(np.isfinite(coords_pca)))

    def test_discover_data_directories(self):
        dirs = discover_data_directories(Path(__file__).parents[1])
        self.assertIsInstance(dirs, list)


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "optional Streamlit dependency")
class TestExplorerUI(unittest.TestCase):
    def test_three_tabs_render_and_fit_workflow(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).parents[1] / "src/meadow/explore_meadow.py"),
            default_timeout=60,
        ).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.tabs), 3)
        # Set small epoch budget and update_every in Tab 3 and start training
        app.number_input[1].set_value(4)  # Epochs
        app.number_input[2].set_value(2)  # Update every N epochs
        start_btn = next(b for b in app.button if b.label == "Start training")
        start_btn.click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertIn("fit_snapshots", app.session_state)
        self.assertGreaterEqual(len(app.session_state["fit_snapshots"]), 2)


if __name__ == "__main__":
    unittest.main()
