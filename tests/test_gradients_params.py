import unittest

import torch
import torch.nn as nn

from layerlens import (
    DiagnosticStatus,
    HookManager,
    PerformanceTracker,
    collect_parameter_gradient_records,
    collect_parameter_records,
    compute_output_gradient_record,
    inspect_architecture,
)


class TiedLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4, bias=False)
        self.b = nn.Linear(4, 4, bias=False)
        self.b.weight = self.a.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x))


class GradientsAndParametersTest(unittest.TestCase):
    def test_gradient_equivalence_with_tensor_hooks(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(4, 5)
        target = torch.randn(4, 2)

        model_base = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 2))
        model_inst = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 2))
        model_inst.load_state_dict(model_base.state_dict())

        loss_base = nn.functional.mse_loss(model_base(x), target)
        loss_base.backward()

        summary = inspect_architecture(model_inst)
        out_grads = []
        manager = HookManager(
            model_inst,
            [m.name for m in summary.modules],
            on_output_grad=lambda step, name, mtype, _idx, path, grad: out_grads.append(
                compute_output_gradient_record(step, name, mtype, path, grad)
            ),
        )
        manager.attach()
        try:
            loss_inst = nn.functional.mse_loss(model_inst(x), target)
            loss_inst.backward()
        finally:
            manager.detach()

        self.assertTrue(torch.allclose(loss_base, loss_inst, atol=0.0, rtol=0.0))
        for p_base, p_inst in zip(model_base.parameters(), model_inst.parameters()):
            self.assertTrue(torch.allclose(p_base.grad, p_inst.grad, atol=0.0, rtol=0.0))
        self.assertEqual(len(out_grads), 3)
        self.assertTrue(all(g.status == DiagnosticStatus.NORMAL for g in out_grads))

    def test_missing_frozen_and_disabled_gradients_are_unavailable(self) -> None:
        model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        model[0].weight.requires_grad = False

        disabled = collect_parameter_gradient_records(0, model, collect_gradients=False)
        self.assertTrue(all(r.status == DiagnosticStatus.UNAVAILABLE for r in disabled))

        no_backward = collect_parameter_gradient_records(0, model, collect_gradients=True)
        by_key = {(r.module_name, r.target): r for r in no_backward}
        self.assertEqual(by_key[("0", "weight")].status, DiagnosticStatus.UNAVAILABLE)
        self.assertIn("frozen", by_key[("0", "weight")].reason)
        self.assertEqual(by_key[("1", "weight")].status, DiagnosticStatus.UNAVAILABLE)
        self.assertIn("no gradient", by_key[("1", "weight")].reason)

    def test_nan_in_gradient_and_parameter_flagged_critical(self) -> None:
        layer = nn.Linear(3, 2)
        with torch.no_grad():
            layer.weight[0, 0] = float("nan")
        layer.bias.grad = torch.tensor([0.0, float("inf")])

        grad_recs = collect_parameter_gradient_records(0, layer)
        param_recs, _ = collect_parameter_records(0, layer)

        bias_grad = next(r for r in grad_recs if r.target == "bias")
        self.assertEqual(bias_grad.status, DiagnosticStatus.CRITICAL)
        self.assertEqual(bias_grad.inf_count, 1)

        weight_param = next(r for r in param_recs if r.param_name == "weight")
        self.assertEqual(weight_param.status, DiagnosticStatus.CRITICAL)
        self.assertEqual(weight_param.nan_count, 1)

    def test_tied_weights_and_update_tracking(self) -> None:
        model = TiedLinear()
        recs_0, snaps_0 = collect_parameter_records(0, model, track_updates=True)
        self.assertEqual(len(recs_0), 2)
        self.assertFalse(recs_0[0].is_shared)
        self.assertTrue(recs_0[1].is_shared)
        self.assertIsNone(recs_0[0].update_l2_norm)

        with torch.no_grad():
            model.a.weight.add_(0.1)

        recs_1, _ = collect_parameter_records(
            1, model, track_updates=True, prev_snapshots=snaps_0
        )
        self.assertIsNotNone(recs_1[0].update_l2_norm)
        self.assertGreater(recs_1[0].update_l2_norm, 0.0)

        no_track, no_snaps = collect_parameter_records(2, model, track_updates=False)
        self.assertEqual(no_snaps, {})
        self.assertIsNone(no_track[0].update_l2_norm)

    def test_lstm_unused_hidden_grad_is_not_captured_as_zero(self) -> None:
        lstm = nn.LSTM(4, 6, batch_first=True)
        summary = inspect_architecture(lstm)
        out_grads = []
        manager = HookManager(
            lstm,
            [m.name for m in summary.modules],
            on_output_grad=lambda step, name, mtype, _idx, path, grad: out_grads.append(
                compute_output_gradient_record(step, name, mtype, path, grad)
            ),
        )
        manager.attach()
        try:
            seq_out, _ = lstm(torch.randn(2, 5, 4))
            seq_out.sum().backward()
        finally:
            manager.detach()

        self.assertEqual([g.target for g in out_grads], ["out[0]"])

    def test_performance_tracker_summary(self) -> None:
        tracker = PerformanceTracker(device="cpu")
        self.assertEqual(tracker.summary()["steps_timed"], 0)
        tracker.start_step()
        elapsed = tracker.stop_step()
        self.assertIsNotNone(elapsed)
        summary = tracker.summary()
        self.assertEqual(summary["steps_timed"], 1)
        self.assertIn("asynchronous CUDA", summary["timing_note"])


if __name__ == "__main__":
    unittest.main()
