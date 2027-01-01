from collections import namedtuple
import unittest

import torch
import torch.nn as nn

from layerlens import describe_shapes, extract_tensors, inspect_architecture

PairOut = namedtuple("PairOut", ["logits", "hidden"])


class DualBranchModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch_a = nn.Sequential(nn.Linear(4, 6), nn.ReLU())
        self.branch_b = nn.Sequential(nn.Linear(4, 6), nn.Tanh())
        self.fusion = nn.Linear(12, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([self.branch_a(x), self.branch_b(x)], dim=-1))


class TiedWeightModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = nn.Linear(4, 4, bias=False)
        self.second = nn.Linear(4, 4, bias=False)
        self.second.weight = self.first.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))


class DirectParamContainer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(4))
        self.proj = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x) * self.scale


class ArchitectureInspectorTest(unittest.TestCase):
    def test_rejects_non_module(self) -> None:
        with self.assertRaises(TypeError):
            inspect_architecture("not a model")

    def test_mlp_leaf_only_reconciles_totals(self) -> None:
        model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
        summary = inspect_architecture(model, leaf_only=True)
        expected_total = sum(p.numel() for p in model.parameters())
        self.assertEqual(summary.total_params, expected_total)
        self.assertEqual(summary.trainable_params, expected_total)
        self.assertEqual(sum(m.total_params for m in summary.modules), expected_total)
        self.assertEqual([m.name for m in summary.modules], ["0", "1", "2"])

    def test_container_mode_includes_parents(self) -> None:
        model = DualBranchModel()
        summary = inspect_architecture(model, leaf_only=False)
        names = [m.name for m in summary.modules]
        self.assertIn("branch_a", names)
        self.assertIn("branch_a.0", names)
        self.assertIn("fusion", names)

    def test_tied_weights_counted_once(self) -> None:
        model = TiedWeightModel()
        summary = inspect_architecture(model, leaf_only=True)
        self.assertEqual(summary.total_params, 16)
        self.assertEqual(summary.shared_params, 16)
        self.assertEqual(summary.modules[0].total_params, 16)
        self.assertEqual(summary.modules[1].total_params, 0)
        self.assertEqual(summary.modules[1].shared_params, 16)

    def test_direct_param_container_included_in_totals(self) -> None:
        model = DirectParamContainer()
        summary = inspect_architecture(model, leaf_only=True)
        expected_total = sum(p.numel() for p in model.parameters())
        self.assertEqual(summary.total_params, expected_total)
        self.assertEqual(sum(m.total_params for m in summary.modules), expected_total)

    def test_root_leaf_module(self) -> None:
        layer = nn.Linear(4, 2)
        summary = inspect_architecture(layer)
        self.assertEqual(len(summary.modules), 1)
        self.assertEqual(summary.modules[0].name, "<root>")
        self.assertEqual(summary.total_params, 10)

    def test_gru_and_lstm_inventory(self) -> None:
        for rnn in (nn.GRU(4, 8, batch_first=True), nn.LSTM(4, 8, batch_first=True)):
            summary = inspect_architecture(rnn)
            self.assertEqual(summary.total_params, sum(p.numel() for p in rnn.parameters()))
            self.assertEqual(len(summary.modules), 1)

    def test_nested_tensor_extraction_and_shapes(self) -> None:
        nested = {
            "pair": PairOut(torch.zeros(2, 3), (torch.zeros(2, 4), [torch.zeros(1)])),
            "meta": "ignored",
        }
        tensors = extract_tensors(nested)
        self.assertEqual(
            [name for name, _ in tensors],
            ["out['pair'].logits", "out['pair'].hidden[0]", "out['pair'].hidden[1][0]"],
        )
        shapes = describe_shapes(nested)
        self.assertEqual(shapes[0], "out['pair'].logits:[2, 3]:float32")


if __name__ == "__main__":
    unittest.main()
