from dataclasses import fields
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn

from layerlens import DiagnosticStatus, LayerLens, RuleThresholds


class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, padding=1),
            nn.BatchNorm2d(6),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(6, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualBranchNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.audio = nn.Sequential(nn.Linear(4, 6), nn.ReLU())
        self.sensor = nn.Sequential(nn.Linear(3, 6), nn.Tanh())
        self.fusion = nn.Linear(12, 2)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([self.audio(a), self.sensor(s)], dim=-1))


class SharedStepNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cell = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cell(self.cell(x))


class DictOutputNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head_a = nn.Linear(4, 2)
        self.head_b = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logits": self.head_a(x), "aux": self.head_b(x)}


class FullMatrixTest(unittest.TestCase):
    def test_cnn_end_to_end(self) -> None:
        torch.manual_seed(0)
        model = SimpleCNN()
        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(model, output_dir=Path(tmp) / "cnn", include_plots=False) as auditor:
                loss = nn.functional.cross_entropy(model(torch.randn(8, 3, 6, 6)), torch.randint(0, 3, (8,)))
                loss.backward()
                auditor.record_step(step=0, loss=float(loss.detach()))
            self.assertNotEqual(auditor.overall_status, DiagnosticStatus.CRITICAL)
            self.assertTrue(all(m.invocation_count == 1 for m in auditor.architecture.modules))

    def test_gru_and_lstm_end_to_end(self) -> None:
        for rnn_cls in (nn.GRU, nn.LSTM):
            model = rnn_cls(4, 6, batch_first=True)
            with tempfile.TemporaryDirectory() as tmp:
                with LayerLens(model, output_dir=Path(tmp) / "rnn", include_plots=False) as auditor:
                    out, _ = model(torch.randn(4, 5, 4))
                    loss = out.mean()
                    loss.backward()
                    auditor.record_step(step=0, loss=float(loss.detach()))
                out_grads = [g for g in auditor.gradients if g.source == "output_grad"]
                self.assertEqual([g.target for g in out_grads], ["out[0]"])
                self.assertEqual(auditor.overall_status, DiagnosticStatus.NORMAL)

    def test_dual_branch_and_frozen_branch(self) -> None:
        model = DualBranchNet()
        for p in model.sensor.parameters():
            p.requires_grad = False

        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(model, output_dir=Path(tmp) / "dual", include_plots=False) as auditor:
                out = model(torch.randn(4, 4), torch.randn(4, 3))
                loss = out.sum()
                loss.backward()
                auditor.record_step(step=0, loss=float(loss.detach()))

            names = {m.name for m in auditor.architecture.modules}
            self.assertIn("audio.0", names)
            self.assertIn("sensor.0", names)
            self.assertIn("fusion", names)

            sensor_grads = [
                g for g in auditor.gradients if g.module_name == "sensor.0" and g.source == "param_grad"
            ]
            self.assertTrue(sensor_grads)
            self.assertTrue(all(g.status == DiagnosticStatus.UNAVAILABLE for g in sensor_grads))

    def test_shared_module_and_no_tensor_retention(self) -> None:
        model = SharedStepNet()
        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(model, output_dir=Path(tmp) / "shared", include_plots=False) as auditor:
                out = model(torch.randn(4, 4))
                out.sum().backward()
                auditor.record_step(step=0)

            self.assertEqual(auditor.architecture.modules[0].invocation_count, 2)
            self.assertEqual([a.invocation_index for a in auditor.activations], [0, 1])

            for collection in (auditor.activations, auditor.gradients, auditor.parameters):
                for rec in collection:
                    for field in fields(rec):
                        self.assertNotIsInstance(getattr(rec, field.name), torch.Tensor)

    def test_dict_output_and_spike_finding_includes_step(self) -> None:
        class SpikeNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = DictOutputNet()

            def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
                return self.net(x)

        model = SpikeNet()
        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(
                model,
                output_dir=Path(tmp) / "spike",
                include_plots=False,
                thresholds=RuleThresholds(grad_to_weight_low=1e-8, grad_to_weight_high=1e-5),
            ) as auditor:
                out = model(torch.randn(4, 4))
                loss = out["logits"].sum() + out["aux"].sum()
                loss.backward()
                auditor.record_step(step=0, loss=float(loss.detach()))

            ratio_findings = [f for f in auditor.findings if f.rule_id == "GRAD_TO_WEIGHT_HIGH"]
            self.assertTrue(ratio_findings)
            self.assertEqual(ratio_findings[0].observed_value["step"], 0)
            self.assertIn("ratio", ratio_findings[0].observed_value)

    def test_no_unwanted_labels_in_findings(self) -> None:
        model = nn.Sequential(nn.Linear(3, 3))
        with torch.no_grad():
            model[0].weight.zero_()
            model[0].bias.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            with LayerLens(
                model,
                output_dir=Path(tmp) / "wording",
                include_plots=False,
                thresholds=RuleThresholds(persistence_steps=1),
            ) as auditor:
                _ = model(torch.randn(2, 3))
                auditor.record_step(step=0)
            for f in auditor.findings:
                text = f"{f.message} {f.suggestion}".lower()
                self.assertNotIn("broken", text)
                self.assertNotIn("dead", text)


if __name__ == "__main__":
    unittest.main()
