import math
import unittest

from layerlens import DiagnosticStatus, LayerLensConfig, RuleThresholds, SCHEMA_VERSION


class ConfigAndSchemasTest(unittest.TestCase):
    def test_valid_config_and_sampling(self) -> None:
        config = LayerLensConfig(max_batches=2, sample_every_n_steps=2)
        self.assertTrue(config.should_sample_step(0, 0))
        self.assertFalse(config.should_sample_step(1, 1))
        self.assertTrue(config.should_sample_step(2, 1))
        self.assertFalse(config.should_sample_step(4, 2))
        self.assertEqual(config.to_dict()["run_name"], "run")

    def test_invalid_config_values(self) -> None:
        for kwargs in (
            {"output_dir": ""},
            {"output_dir": "   "},
            {"run_name": "  "},
            {"max_batches": 0},
            {"max_batches": True},
            {"sample_every_n_steps": 0},
            {"sample_every_n_steps": 1.5},
        ):
            with self.assertRaises(ValueError):
                LayerLensConfig(**kwargs)

        with self.assertRaises(TypeError):
            LayerLensConfig(output_dir=None)
        with self.assertRaises(TypeError):
            LayerLensConfig(thresholds="bad")

    def test_invalid_sampling_arguments(self) -> None:
        config = LayerLensConfig()
        with self.assertRaises(ValueError):
            config.should_sample_step(-1, 0)
        with self.assertRaises(ValueError):
            config.should_sample_step(0, -1)
        with self.assertRaises(ValueError):
            config.should_sample_step(True, 0)

    def test_invalid_thresholds(self) -> None:
        for kwargs in (
            {"zero_tolerance": -0.1},
            {"activation_low_std": -1.0},
            {"activation_high_zero_fraction": 1.5},
            {"activation_high_zero_fraction": math.nan},
            {"activation_high_abs_max": 0.0},
            {"grad_low_norm": 10.0, "grad_high_norm": 1.0},
            {"grad_to_weight_low": 2.0, "grad_to_weight_high": 1.0},
            {"grad_high_norm": math.inf},
            {"persistence_steps": 0},
            {"persistence_steps": False},
            {"eps": 0.0},
            {"eps": math.nan},
        ):
            with self.assertRaises(ValueError):
                RuleThresholds(**kwargs)

    def test_status_values_and_schema_version(self) -> None:
        self.assertEqual(SCHEMA_VERSION, "0.1.0")
        self.assertEqual(
            [s.value for s in DiagnosticStatus],
            ["NORMAL", "INSPECT", "CRITICAL", "UNAVAILABLE"],
        )


if __name__ == "__main__":
    unittest.main()
