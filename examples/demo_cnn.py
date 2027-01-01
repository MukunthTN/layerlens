import torch
import torch.nn as nn

from layerlens import LayerLens


class SimpleCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def main() -> None:
    torch.manual_seed(0)
    model = SimpleCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    with LayerLens(
        model=model,
        output_dir="reports/demo_cnn",
        run_name="demo_cnn",
        max_batches=5,
        track_parameter_updates=True,
    ) as auditor:
        for step in range(5):
            x = torch.randn(32, 3, 8, 8)
            y = torch.randint(0, 4, (32,))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            auditor.record_step(step=step, loss=float(loss.detach()))
            optimizer.step()

    print(auditor.summary())
    print(f"Report: {auditor.report_paths['report']}")


if __name__ == "__main__":
    main()
