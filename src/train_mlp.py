"""Part C: sentence embeddings + PyTorch network for ticket routing."""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.embeddings import embed_texts
from src.text import clean_text, get_ticket_split
from src.train_text import print_report


class TicketMLP(nn.Module):
    def __init__(self, n_in=384, n_hidden=128, n_out=6, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def light_clean(s):
    """Lightly cleaned (lowercase, no URLs/mentions/hashtags/order refs/punctuation), NOT stemmed."""
    return " ".join(clean_text(s))


def train_mlp(epochs=200, lr=0.01, weight_decay=1e-4):
    torch.manual_seed(42)
    np.random.seed(42)

    train, test = get_ticket_split()
    labels = sorted(train["category"].unique())
    idx = {l: i for i, l in enumerate(labels)}

    Xtr = torch.tensor(embed_texts([light_clean(t) for t in train["ticket_text"]]))
    Xte = torch.tensor(embed_texts([light_clean(t) for t in test["ticket_text"]]))
    ytr = torch.tensor(train["category"].map(idx).values, dtype=torch.long)
    yte = torch.tensor(test["category"].map(idx).values, dtype=torch.long)
    print("embedding matrix shapes:", tuple(Xtr.shape), tuple(Xte.shape))

    model = TicketMLP(n_out=len(labels))
    criterion = nn.CrossEntropyLoss()  # takes raw logits and integer class indices
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    print(f"\nOptimiser AdamW, lr={lr}, weight_decay={weight_decay}, dropout=0.3, epochs={epochs}")
    print("\n| Epoch | Training loss |")
    print("|---|---|")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()            # 1. clear gradients
        logits = model(Xtr)              # 2. forward pass
        loss = criterion(logits, ytr)    # 3. loss
        loss.backward()                  # 4. backward pass
        optimizer.step()                 # 5. parameter update
        if epoch % 10 == 0:
            print(f"| {epoch} | {loss.item():.4f} |")

    model.eval()
    with torch.no_grad():
        train_acc = (model(Xtr).argmax(1) == ytr).float().mean().item()
        probs = torch.softmax(model(Xte), dim=1)
    pred_idx = probs.argmax(1)
    test_acc = (pred_idx == yte).float().mean().item()
    print(f"\nTrain accuracy: {train_acc:.4f} | Test accuracy: {test_acc:.4f}")

    y_true = [labels[i] for i in yte.tolist()]
    y_pred = [labels[i] for i in pred_idx.tolist()]
    print()
    print_report(y_true, y_pred, labels)

    torch.save(model.state_dict(), "models/ticket_mlp_v1.pt")
    with open("models/ticket_labels.json", "w") as f:
        json.dump(labels, f)
    out = test.copy()
    out["pred_mlp"] = y_pred
    out["conf_mlp"] = probs.max(dim=1).values.numpy()
    out.to_csv("data/processed/ticket_preds_mlp.csv", index=False)
    print("\nSaved models/ticket_mlp_v1.pt, models/ticket_labels.json, data/processed/ticket_preds_mlp.csv")
    return model


if __name__ == "__main__":
    train_mlp()
