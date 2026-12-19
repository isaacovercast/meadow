import unittest
import torch

from meadow.model import MultiSpeciesResistanceModel


class TestSupportNeutralShrinkage(unittest.TestCase):
    def test_low_support_shrinks_toward_baseline_instead_of_increasing_resistance(self):
        torch.manual_seed(0)
        model = MultiSpeciesResistanceModel(num_species=1, edge_feat_dim=3, hidden_dim=8)
        # Perturb output weights so edges have distinct logits
        with torch.no_grad():
            for p in model.shared.parameters():
                p.normal_(0.0, 1.0)
            for p in model.species[0].parameters():
                p.normal_(0.0, 1.0)

        edge_feat = torch.tensor(
            [
                [1.0, 0.0, -1.0],
                [0.5, 0.5, 0.5],
                [-2.0, 3.0, 1.0],
                [4.0, -3.0, 2.0],
            ],
            dtype=torch.float64,
        )
        support = torch.tensor([1.0, 1.0, 0.01, 0.01], dtype=torch.float64)

        raw_r, shared, species = model.edge_resistance(0, edge_feat)
        shrunk_r, _, _ = model.edge_resistance(0, edge_feat, edge_support_weight=support)

        combined = shared + species
        expected_baseline = (support * combined).sum() / support.sum()
        expected_neutral_r = torch.nn.functional.softplus(expected_baseline) + 1e-4

        # Supported edges (w=1.0) should be unchanged
        self.assertTrue(torch.allclose(shrunk_r[:2], raw_r[:2], atol=1e-6))
        # Unsupported edges (w=0.01) should be close to neutral baseline, NOT ~100x raw_r
        self.assertTrue(torch.allclose(shrunk_r[2:], expected_neutral_r.expand(2), atol=0.15))

    def test_resistance_matrix_does_not_inflate_distant_edges(self):
        torch.manual_seed(1)
        model = MultiSpeciesResistanceModel(num_species=1, edge_feat_dim=2, hidden_dim=8)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_feat = torch.zeros((2, 2), dtype=torch.float64)
        support = torch.tensor([1.0, 0.01], dtype=torch.float64)

        R_no_support, _, _ = model.resistance_matrix(0, edge_index, edge_feat, num_nodes=3)
        R_shrunk, _, _ = model.resistance_matrix(
            0, edge_index, edge_feat, num_nodes=3, edge_support_weight=support
        )

        # With uniform features, shrinking toward the baseline leaves effective resistance unchanged
        self.assertTrue(torch.allclose(R_shrunk, R_no_support, atol=1e-5))

    def test_zero_support_mode_attenuates_conductance(self):
        torch.manual_seed(1)
        model = MultiSpeciesResistanceModel(
            num_species=1, edge_feat_dim=2, hidden_dim=8, support_mode="zero"
        )
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_feat = torch.zeros((2, 2), dtype=torch.float64)
        support = torch.tensor([1.0, 0.01], dtype=torch.float64)

        R_no_support, _, _ = model.resistance_matrix(0, edge_index, edge_feat, num_nodes=3)
        R_zero, _, _ = model.resistance_matrix(
            0, edge_index, edge_feat, num_nodes=3, edge_support_weight=support
        )

        # In zero mode, edge (1, 2) conductance is multiplied by 0.01 -> resistance ~100x larger
        self.assertTrue(torch.allclose(R_zero[0, 1], R_no_support[0, 1], atol=1e-5))
        self.assertTrue(torch.allclose(R_zero[1, 2], R_no_support[1, 2] * 100.0, rtol=1e-4))

    def test_invalid_support_mode_raises(self):
        with self.assertRaises(ValueError):
            MultiSpeciesResistanceModel(num_species=1, edge_feat_dim=2, support_mode="invalid")


if __name__ == "__main__":
    unittest.main()
