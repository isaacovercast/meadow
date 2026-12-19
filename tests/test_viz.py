"""Checks for raw and median-relative resistance displays."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from meadow.viz import plot_multi_edge_resistance, plot_shared_resistance


class TestResistanceScale(unittest.TestCase):
    def setUp(self):
        coords = np.array([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])
        self.graph = SimpleNamespace(
            node_coords=coords, sample_coords=coords,
            edge_index=np.array([[0, 1], [1, 2], [2, 3]]),
            edge_features=np.ones((3, 1)), edge_support_weight=np.array([.2, .5, 1.]),
        )
        self.species = [SimpleNamespace(name="first", sample_coords=coords),
                        SimpleNamespace(name="second", sample_coords=coords)]
        self.values = np.array([[1., 2., 8.], [8., 4., 2.]])
        self.model = SimpleNamespace(
            edge_resistance=lambda idx, _: (torch.from_numpy(self.values[idx]), None, None),
            edge_logits=lambda idx, _: (None, torch.tensor([-2., 0., 2.])),
        )
        self.options = dict(basemap=False, figsize=(3, 3))

    def tearDown(self):
        plt.close("all")

    def plot(self, **kwargs):
        return plot_multi_edge_resistance(self.species, [self.graph]*2, self.model,
                                         **dict(self.options, **kwargs))

    def test_raw_default_and_species_logits_are_unchanged(self):
        axes, gdfs = self.plot()
        for idx, gdf in enumerate(gdfs):
            np.testing.assert_array_equal(gdf.edge_value, self.values[idx])
            self.assertEqual(axes[idx].figure.axes[-1].get_ylabel(), "Edge resistance")
        _, gdfs = self.plot(combine_with_shared=False)
        np.testing.assert_array_equal(gdfs[0].edge_value, [-2., 0., 2.])

    def test_log2_values_zero_centered_colors_support_and_interactive(self):
        original = self.values.copy()
        with patch("meadow.viz._explore_safe", return_value="map") as explore:
            axes, gdfs, maps = self.plot(resistance_scale="log2_median", explore=True,
                                         show_support_decay=True)
        for idx, expected in enumerate(([-1., 0., 2.], [1., 0., -1.])):
            np.testing.assert_allclose(gdfs[idx].edge_value, expected)
            collection = axes[idx].collections[0]
            self.assertEqual(collection.norm(0.), .5)
            np.testing.assert_allclose(collection.get_alpha(), .8*self.graph.edge_support_weight)
            kwargs = explore.call_args_list[idx].args[-1]
            limit = max(abs(np.asarray(expected)))
            self.assertEqual((kwargs["vmin"], kwargs["vmax"]), (-limit, limit))
        self.assertEqual(maps, ["map", "map"])
        self.assertEqual(axes[0].figure.axes[-1].get_ylabel(), "log2(resistance / median)")
        np.testing.assert_array_equal(self.values, original)
        axes[0].figure.canvas.draw()

    def test_overlay_aggregates_normalized_species_and_uniform_is_neutral(self):
        expected = np.array([[-1., 0., 2.], [1., 0., -1.]])
        for stat in ("mean", "std"):
            with self.subTest(stat=stat):
                ax, gdf = self.plot(resistance_scale="log2_median", overlay=True, overlay_stat=stat)
                np.testing.assert_allclose(gdf.edge_value, getattr(expected, stat)(axis=0))
                self.assertEqual(ax.collections[0].norm(0.), .5)
        self.values[:] = 5.
        axes, gdfs = self.plot(resistance_scale="log2_median")
        np.testing.assert_array_equal(gdfs[0].edge_value, [0., 0., 0.])
        self.assertEqual(axes[0].collections[0].norm(0.), .5)
        axes[0].figure.canvas.draw()

    def test_invalid_scale_and_nonpositive_values_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "resistance_scale must"):
            self.plot(resistance_scale="log")
        with self.assertRaisesRegex(ValueError, "requires combine_with_shared"):
            self.plot(resistance_scale="log2_median", combine_with_shared=False)
        self.values[0, 0] = 0.
        with self.assertRaisesRegex(ValueError, "finite, positive"):
            self.plot(resistance_scale="log2_median")


class TestSharedResistanceScale(unittest.TestCase):
    def setUp(self):
        coords = np.array([[0., 0.], [0., 1.], [1., 1.], [1., 0.]])
        self.graph = SimpleNamespace(
            node_coords=coords, sample_coords=coords,
            edge_index=np.array([[0, 1], [1, 2], [2, 3]]),
            edge_features=np.ones((3, 1)), edge_support_weight=np.array([.2, .5, 1.]),
        )
        self.logits = torch.log(torch.expm1(torch.tensor([1., 2., 8.], dtype=torch.float64) - 1e-4))
        self.model = SimpleNamespace(shared=lambda _: self.logits[:, None])

    def tearDown(self):
        plt.close("all")

    def plot(self, **kwargs):
        return plot_shared_resistance([self.graph], [self.graph], self.model,
                                      basemap=False, figsize=(3, 3), **kwargs)

    def test_raw_and_log2_edges_with_support_and_interactive_limits(self):
        ax, gdf = self.plot()
        np.testing.assert_allclose(gdf.edge_value, [1., 2., 8.])
        self.assertEqual(ax.figure.axes[-1].get_ylabel(), "Edge resistance")
        original = self.logits.clone()
        with patch("meadow.viz._explore_safe", return_value="map") as explore:
            ax, gdf, map_ = self.plot(resistance_scale="log2_median", explore=True,
                                      show_support_decay=True)
        np.testing.assert_allclose(gdf.edge_value, [-1., 0., 2.])
        self.assertEqual(ax.collections[0].norm(0.), .5)
        np.testing.assert_allclose(ax.collections[0].get_alpha(), [.16, .4, .8])
        self.assertAlmostEqual(explore.call_args.args[-1]["vmin"], -2.)
        self.assertAlmostEqual(explore.call_args.args[-1]["vmax"], 2.)
        self.assertEqual(map_, "map")
        self.assertEqual(ax.figure.axes[-1].get_ylabel(), "log2(resistance / median)")
        self.assertTrue(torch.equal(original, self.logits))
        ax.figure.canvas.draw()

    def test_raster_interpolates_chosen_scale_and_centers_static_and_interactive(self):
        for scale, expected in (("raw", [1., 2., 8.]), ("log2_median", [-1., 0., 2.])):
            with self.subTest(scale=scale):
                ax, surface, map_ = self.plot(resistance_scale=scale, rasterize=True,
                                              grid_size=9, interp_method="nearest", explore=True)
                # Independently select the nearest edge midpoint at each pixel.
                x, y = np.meshgrid(surface["x"], surface["y"])
                midpoints = np.array([[.5, 0.], [1., .5], [.5, 1.]])
                distances = (x[..., None]-midpoints[:, 0])**2 + (y[..., None]-midpoints[:, 1])**2
                target = np.asarray(expected)[distances.argmin(axis=-1)]
                finite = np.isfinite(surface["grid"])
                np.testing.assert_allclose(surface["grid"][finite], target[finite])
                if scale == "log2_median":
                    self.assertEqual(ax.images[0].norm(0.), .5)
                    self.assertEqual(ax.figure.axes[-1].get_ylabel(), "log2(resistance / median)")
                self.assertIsNotNone(map_)
                ax.figure.canvas.draw()

    def test_uniform_edges_and_raster_are_neutral_and_invalid_scale_is_rejected(self):
        self.logits[:] = 1.
        ax, gdf = self.plot(resistance_scale="log2_median")
        np.testing.assert_array_equal(gdf.edge_value, [0., 0., 0.])
        self.assertEqual(ax.collections[0].norm(0.), .5)
        ax, surface = self.plot(resistance_scale="log2_median", rasterize=True, grid_size=9)
        np.testing.assert_array_equal(surface["grid"][np.isfinite(surface["grid"])], 0.)
        self.assertEqual(ax.images[0].norm(0.), .5)
        with self.assertRaisesRegex(ValueError, "resistance_scale must"):
            self.plot(resistance_scale="log")


if __name__ == "__main__":
    unittest.main()
