import torch
import torch.nn as nn

from layerlens import LayerLens


class DualBranchClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.branch_a = nn.Sequential(nn.Linear(8, 12), nn.ReLU())
        self.branch_b = nn.Sequential(nn.Linear(6, 12), nn.Tanh())
        self.fusion = nn.Linear(24, 3)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        return self.fusion(torch.cat([self.branch_a(xa), self.branch_b(xb)], dim=-1))


def main() -> None:
    torch.manual_seed(0)
    model = DualBranchClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    with LayerLens(
        model=model,
        output_dir="reports/demo_dual_branch",
        run_name="demo_dual_branch",
        max_batches=5,
    ) as auditor:
        for step in range(5):
            xa = torch.randn(24, 8)
            xb = torch.randn(24, 6)
            y = torch.randint(0, 3, (24,))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xa, xb), y)
            loss.backward()
            auditor.record_step(step=step, loss=float(loss.detach()))
            optimizer.step()

    print(auditor.summary())
    print(f"Report: {auditor.report_paths['report']}")


if __name__ == "__main__":
    main()
