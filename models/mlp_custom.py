import torch
import torch.nn as nn
from typing import Tuple


class CustomMLP(nn.Module):

    def __init__(
        self,
        input_size: int = 30,
        hidden_sizes: Tuple[int, int] = (128, 64),
        output_size: int = 2,
    ):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_sizes[0])
        self.fc2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = nn.Linear(hidden_sizes[1], output_size)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)
