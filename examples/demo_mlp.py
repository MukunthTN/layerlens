import torch
import torch.nn as nn

from layerlens import LayerLens


def main() -> None:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(8, 16),
        nn.ReLU(),
        nn.Linear(16, 4),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    with LayerLens(
        model=model,
        output_dir="reports/demo_mlp",
        run_name="demo_mlp",
        max_batches=5,
        track_parameter_updates=True,
    ) as auditor:
        for step in range(5):
            x = torch.randn(32, 8)
            y = torch.randint(0, 4, (32,))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            auditor.record_step(step=step, loss=float(loss.detach()))
            optimizer.step()

    auditor.print_report()


if __name__ == "__main__":
    main()
