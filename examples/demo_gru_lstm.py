import torch
import torch.nn as nn

from layerlens import LayerLens


class SequenceClassifier(nn.Module):
    def __init__(self, rnn_type: str = "gru") -> None:
        super().__init__()
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(6, 16, num_layers=2, batch_first=True)
        else:
            self.rnn = nn.GRU(6, 16, num_layers=2, batch_first=True)
        self.head = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


def run_demo(rnn_type: str) -> None:
    torch.manual_seed(0)
    model = SequenceClassifier(rnn_type=rnn_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()

    with LayerLens(
        model=model,
        output_dir=f"reports/demo_{rnn_type}",
        run_name=f"demo_{rnn_type}",
        max_batches=5,
    ) as auditor:
        for step in range(5):
            x = torch.randn(16, 12, 6)
            y = torch.randint(0, 3, (16,))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            auditor.record_step(step=step, loss=float(loss.detach()))
            optimizer.step()

    print(auditor.summary())


def main() -> None:
    run_demo("gru")
    run_demo("lstm")


if __name__ == "__main__":
    main()
