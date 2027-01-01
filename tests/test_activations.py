import unittest

import torch
import torch.nn as nn

from layerlens import (
    DiagnosticStatus,
    HookManager,
    compute_activation_record,
    inspect_architecture,
)


class SharedBlockModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shared(self.shared(x))


class ActivationsAndHooksTest(unittest.TestCase):
    def test_normal_float_stats(self) -> None:
        t = torch.tensor([0.0, 3.0, 4.0], dtype=torch.float32)
        rec = compute_activation_record(0, "fc", "Linear", 0, "out", t)
        self.assertEqual(rec.status, DiagnosticStatus.NORMAL)
        self.assertEqual(rec.numel, 3)
        self.assertAlmostEqual(rec.mean, 7.0 / 3.0, places=5)
        self.assertAlmostEqual(rec.min_val, 0.0, places=5)
        self.assertAlmostEqual(rec.max_val, 4.0, places=5)
        self.assertAlmostEqual(rec.l1_norm, 7.0, places=5)
        self.assertAlmostEqual(rec.l2_norm, 5.0, places=5)
        self.assertAlmostEqual(rec.zero_fraction, 1.0 / 3.0, places=5)
        self.assertEqual(rec.nan_count, 0)
        self.assertEqual(rec.inf_count, 0)

    def test_single_element_tensor_std_is_zero(self) -> None:
        rec = compute_activation_record(0, "fc", "Linear", 0, "out", torch.tensor([5.0]))
        self.assertEqual(rec.status, DiagnosticStatus.NORMAL)
        self.assertEqual(rec.std, 0.0)

    def test_empty_integer_and_complex_tensors_are_unavailable(self) -> None:
        empty = compute_activation_record(0, "a", "T", 0, "out", torch.tensor([]))
        self.assertEqual(empty.status, DiagnosticStatus.UNAVAILABLE)
        self.assertEqual(empty.reason, "empty tensor")

        ints = compute_activation_record(0, "b", "T", 0, "out", torch.tensor([0, 1, 0, 2]))
        self.assertEqual(ints.status, DiagnosticStatus.UNAVAILABLE)
        self.assertAlmostEqual(ints.zero_fraction, 0.5, places=5)
        self.assertIsNone(ints.mean)

        cplx = compute_activation_record(
            0, "c", "T", 0, "out", torch.tensor([1 + 2j], dtype=torch.complex64)
        )
        self.assertEqual(cplx.status, DiagnosticStatus.UNAVAILABLE)

    def test_nan_and_inf_detection(self) -> None:
        partial = torch.tensor([1.0, float("nan"), float("inf"), 3.0])
        rec = compute_activation_record(0, "fc", "Linear", 0, "out", partial)
        self.assertEqual(rec.status, DiagnosticStatus.CRITICAL)
        self.assertEqual(rec.nan_count, 1)
        self.assertEqual(rec.inf_count, 1)
        self.assertAlmostEqual(rec.mean, 2.0, places=5)

        all_bad = torch.tensor([float("nan"), float("-inf")])
        rec_bad = compute_activation_record(0, "fc", "Linear", 0, "out", all_bad)
        self.assertEqual(rec_bad.status, DiagnosticStatus.CRITICAL)
        self.assertIsNone(rec_bad.mean)

    def test_zero_tolerance(self) -> None:
        t = torch.tensor([-1e-4, 0.0, 1e-4, 1.0])
        rec = compute_activation_record(0, "fc", "Linear", 0, "out", t, zero_tolerance=1e-3)
        self.assertAlmostEqual(rec.zero_fraction, 0.75, places=5)

    def test_shared_module_invocation_indices(self) -> None:
        model = SharedBlockModel()
        summary = inspect_architecture(model)
        records = []

        manager = HookManager(
            model,
            [m.name for m in summary.modules],
            on_forward=lambda step, name, mtype, idx, _inp, _out, tensors: records.extend(
                compute_activation_record(step, name, mtype, idx, path, tensor)
                for path, tensor in tensors
            ),
        )
        manager.attach()
        try:
            manager.set_step(0, active=True)
            _ = model(torch.randn(2, 4))
        finally:
            manager.detach()

        self.assertEqual([r.invocation_index for r in records], [0, 1])
        self.assertEqual(manager.total_invocations["shared"], 2)

    def test_hook_equivalence_and_cleanup(self) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
        x = torch.randn(5, 4)

        baseline = model(x).clone()

        summary = inspect_architecture(model)
        records = []
        manager = HookManager(
            model,
            [m.name for m in summary.modules],
            on_forward=lambda step, name, mtype, idx, _inp, _out, tensors: records.extend(
                compute_activation_record(step, name, mtype, idx, path, tensor)
                for path, tensor in tensors
            ),
        )
        manager.attach()
        with self.assertRaises(RuntimeError):
            manager.attach()

        observed = model(x).clone()
        manager.detach()
        manager.detach()

        self.assertTrue(torch.allclose(baseline, observed, atol=0.0, rtol=0.0))
        self.assertEqual(len(records), 3)
        for module in model.modules():
            self.assertEqual(len(module._forward_hooks), 0)

    def test_lstm_nested_output_hook(self) -> None:
        lstm = nn.LSTM(4, 6, batch_first=True)
        summary = inspect_architecture(lstm)
        records = []
        manager = HookManager(
            lstm,
            [m.name for m in summary.modules],
            on_forward=lambda step, name, mtype, idx, _inp, _out, tensors: records.extend(
                compute_activation_record(step, name, mtype, idx, path, tensor)
                for path, tensor in tensors
            ),
        )
        manager.attach()
        try:
            _ = lstm(torch.randn(2, 5, 4))
        finally:
            manager.detach()

        self.assertEqual([r.tensor_path for r in records], ["out[0]", "out[1][0]", "out[1][1]"])
        self.assertTrue(all(r.status == DiagnosticStatus.NORMAL for r in records))

    def test_unknown_module_name_raises(self) -> None:
        model = nn.Linear(4, 2)
        manager = HookManager(model, ["does_not_exist"])
        with self.assertRaises(ValueError):
            manager.attach()
        self.assertFalse(manager.is_attached)


if __name__ == "__main__":
    unittest.main()
