from pathlib import Path
from typing import Tuple

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from models.mlp_custom import CustomMLP
from utils.gpu_utils import get_device
from utils.metrics import evaluate
from utils.preprocessing import load_breast_cancer_data
from utils.save_load import save_model

MODEL_DIR = Path("saved_models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "mlp_model.pth"


def build_model(
    input_size: int = 30,
    hidden_sizes: Tuple[int, int] = (128, 64),
    output_size: int = 2,
) -> nn.Module:
    return CustomMLP(
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * features.size(0)

    return total_loss / len(loader.dataset)


def train_mlp(
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    test_size: float = 0.2,
    random_state: int = 42,
    model_path: str = str(MODEL_PATH),
) -> dict[str, float]:
    device = get_device()
    torch.manual_seed(random_state)

    X_train, X_test, y_train, y_test = load_breast_cancer_data(
        test_size=test_size,
        random_state=random_state,
    )

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    model = build_model().to(device)

    print("\nParamètres du modèle")
    for name, parameter in model.named_parameters():
        print(f"{name}: {parameter.shape}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(1, epochs + 1):
        epoch_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs} - loss: {epoch_loss:.4f}")

    model.eval()
    with torch.no_grad():
        X_test = X_test.to(device)
        outputs = model(X_test)
        predicted = outputs.argmax(dim=1).cpu()

    metrics = evaluate(y_test.cpu(), predicted)
    save_model(model, model_path)

    print("\nEntraînement terminé.")
    return metrics
