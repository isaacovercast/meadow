"""Reject disconnected constructed and imported meshes before sample assignment."""
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np

from meadow.data import SpeciesData
from meadow.train import _check_graph_connected, build_species_graphs


class TestGraphConnectivity(unittest.TestCase):
    def setUp(self):
        self.coords = np.column_stack([np.zeros(5), np.arange(5.)])
        self.chain = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
        self.species = [SpeciesData(name, np.array([[0., 1.], [1., 0.]]), self.coords[:2])
                        for name in ("first", "second")]

    def build(self, source, coords, edges, **kwargs):
        with ExitStack() as stack:
            if source == "input_graph":
                tmp = stack.enter_context(tempfile.TemporaryDirectory())
                graph = nx.Graph()
                for i, (lat, lon) in enumerate(coords):
                    graph.add_node(i, lat=float(lat), lon=float(lon))
                graph.add_edges_from(edges)
                path = Path(tmp) / "mesh.gml"
                nx.write_gml(graph, path)
                kwargs["input_graph"] = str(path)
            else:
                stack.enter_context(patch(f"meadow.train.build_{source}_mesh_graph",
                                          return_value=(coords, edges)))
                kwargs["mesh_builder"] = source
            return build_species_graphs(self.species, mesh_spacing_km=10,
                                        support_decay_km=None, **kwargs)

    def test_disconnected_components_and_unoccupied_isolates_fail_before_assignment(self):
        for source in ("input_graph", "dggrid", "geodesic"):
            for edges, sizes in ((np.array([[0, 1], [1, 2], [3, 4]]), "[3, 2]"),
                                 (self.chain[:3], "[4, 1]")):
                with self.subTest(source=source, sizes=sizes):
                    with patch("meadow.train.aggregate_site_genotypes") as aggregate:
                        with self.assertRaises(ValueError) as error:
                            self.build(source, self.coords, edges)
                        self.assertIn("2 connected components", str(error.exception))
                        self.assertIn(f"sizes: {sizes}", str(error.exception))
                        self.assertIn("duplicate mesh vertices", str(error.exception))
                        aggregate.assert_not_called()

    def test_masking_is_checked_in_both_paths(self):
        # Removing the middle of a connected chain leaves two separate pieces.
        remaining = self.coords[[0, 1, 3, 4]]
        for source in ("input_graph", "dggrid", "geodesic"):
            with self.subTest(source=source):
                with patch("meadow.train.classify_land_points", return_value=np.ones(2, dtype=bool)), \
                     patch("meadow.train.apply_coastline_mask", return_value=(remaining, np.array([[0, 1], [2, 3]]))):
                    with self.assertRaisesRegex(ValueError, r"sizes: \[2, 2\]"):
                        self.build(source, self.coords, self.chain, mask_coastline="terrestrial")

    def test_connected_mesh_succeeds_with_one_check_for_multiple_species(self):
        for source in ("input_graph", "dggrid", "geodesic"):
            with self.subTest(source=source):
                with patch("meadow.train._check_graph_connected", wraps=_check_graph_connected) as check:
                    graphs, _ = self.build(source, self.coords, self.chain)
                    check.assert_called_once()
                self.assertEqual(len(graphs), 2)
                for graph in graphs:
                    self.assertEqual(graph.num_nodes, 5)
                    np.testing.assert_array_equal(graph.edge_index, self.chain)

    def test_edgeless_graph_reports_all_isolates(self):
        for source in ("input_graph", "dggrid", "geodesic"):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, r"5 connected components \(sizes: \[1, 1, 1, 1, 1\]\)"):
                    self.build(source, self.coords, np.empty((0, 2), dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
