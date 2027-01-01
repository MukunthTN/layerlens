import csv
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from layerlens import DiagnosticStatus, LayerLens, RuleThresholds


class AuditorAndReportingTest(unittest.TestCase):
    def test_end_to_end_training_and_reports(self) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(6, 12), nn.ReLU(), nn.Linear(12, 3))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "report"
            with LayerLens(
                model=model,
                output_dir=out_dir,
                run_name="mlp_e2e",
                max_batches=3,
                track_parameter_updates=True,
                include_plots=True,
            ) as auditor:
                for step in range(5):
                    x = torch.randn(8, 6)
                    y = torch.randint(0, 3, (8,))
                    opt.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(model(x), y)
                    loss.backward()
                    auditor.record_step(step=step, loss=float(loss.detach()))
                    opt.step()

            for expected in (
                "architecture.json",
                "layer_metrics.csv",
                "gradient_metrics.csv",
                "parameter_metrics.csv",
                "diagnostic_summary.json",
                "diagnostic_report.md",
            ):
                self.assertTrue((out_dir / expected).exists(), msg=expected)

            self.assertTrue((out_dir / "plots" / "activation_l2.png").exists())
            summary = json.loads((out_dir / "diagnostic_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["metadata"]["status"], "COMPLETED")
            self.assertEqual(len(summary["step_history"]), 3)

            with (out_dir / "layer_metrics.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 9)

            for module in model.modules():
                self.assertEqual(len(module._forward_hooks), 0)

            table = auditor.format_report()
            self.assertIn("LayerLens Summary", table)
            self.assertIn("mlp_e2e", table)
            self.assertIn("Linear", table)
            self.assertIn("Saved full report to:", table)

            self.assertEqual(auditor.close(), auditor.report_paths)

    def test_forward_only_marks_gradients_unavailable_not_zero(self) -> None:
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fwd"
            with LayerLens(
                model=model,
                output_dir=out_dir,
                run_name="fwd_only",
                collect_gradients=False,
                include_plots=False,
            ) as auditor:
                _ = model(torch.randn(2, 4))
                auditor.record_step(step=0)

            with (out_dir / "gradient_metrics.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(rows)
            self.assertTrue(all(r["status"] == "UNAVAILABLE" for r in rows))
            self.assertTrue(all(r["l2_norm"] == "" for r in rows))

    def test_exception_writes_partial_report_and_cleans_hooks(self) -> None:
        model = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "fail"
            with self.assertRaises(ValueError):
                with LayerLens(model=model, output_dir=out_dir, include_plots=False) as auditor:
                    _ = model(torch.randn(2, 4))
                    auditor.record_step(step=0)
                    raise ValueError("boom")

            summary = json.loads((out_dir / "diagnostic_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overall_status"], DiagnosticStatus.CRITICAL.value)
            self.assertEqual(summary["metadata"]["status"], "FAILED")
            self.assertTrue(any("boom" in e for e in summary["metadata"]["errors"]))
            for module in model.modules():
                self.assertEqual(len(module._forward_hooks), 0)

    def test_persistence_rule_and_nan_detection(self) -> None:
        class ConstantBad(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = nn.Linear(3, 3)
                with torch.no_grad():
                    self.fc.weight.zero_()
                    self.fc.bias.zero_()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.fc(x)

        model = ConstantBad()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rules"
            with LayerLens(
                model=model,
                output_dir=out_dir,
                include_plots=False,
                thresholds=RuleThresholds(persistence_steps=2),
            ) as auditor:
                for step in range(2):
                    _ = model(torch.randn(2, 3))
                    auditor.record_step(step=step)

            rule_ids = {f.rule_id for f in auditor.findings}
            self.assertIn("ACT_LOW_STD", rule_ids)
            self.assertIn("ACT_HIGH_ZERO_FRACTION", rule_ids)
            self.assertEqual(auditor.overall_status, DiagnosticStatus.INSPECT)

        with torch.no_grad():
            model.fc.weight[0, 0] = float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(model=model, output_dir=Path(tmp) / "nan", include_plots=False) as auditor:
                _ = model(torch.randn(2, 3))
                auditor.record_step(step=0)
            self.assertEqual(auditor.overall_status, DiagnosticStatus.CRITICAL)
            self.assertIn("PARAM_NON_FINITE", {f.rule_id for f in auditor.findings})

    def test_full_equivalence_through_auditor(self) -> None:
        torch.manual_seed(123)
        x = torch.randn(5, 4)
        target = torch.randn(5, 2)

        base = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 2))
        inst = nn.Sequential(nn.Linear(4, 6), nn.Tanh(), nn.Linear(6, 2))
        inst.load_state_dict(base.state_dict())

        loss_b = nn.functional.mse_loss(base(x), target)
        loss_b.backward()

        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(inst, output_dir=Path(tmp) / "eq", include_plots=False) as auditor:
                loss_i = nn.functional.mse_loss(inst(x), target)
                loss_i.backward()
                auditor.record_step(step=0, loss=float(loss_i.detach()))

        self.assertTrue(torch.allclose(loss_b, loss_i, atol=0.0, rtol=0.0))
        for pb, pi in zip(base.parameters(), inst.parameters()):
            self.assertTrue(torch.allclose(pb.grad, pi.grad, atol=0.0, rtol=0.0))

    def test_duplicate_attach_raises_and_post_close_attach_raises(self) -> None:
        model = nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as tmp:
            auditor = LayerLens(model, output_dir=Path(tmp) / "dup", include_plots=False)
            auditor.attach()
            with self.assertRaises(RuntimeError):
                auditor.attach()
            auditor.close()
            with self.assertRaises(RuntimeError):
                auditor.attach()


if __name__ == "__main__":
    unittest.main()
