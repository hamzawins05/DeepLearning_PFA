from pathlib import Path
from typing import Union

import torch
from torch.nn import Module

PathLike = Union[str, Path]


def save_model(model: Module, path: PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(
    model: Module,
    path: PathLike,
    map_location: Union[str, torch.device] = "cpu",
) -> Module:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Le fichier de modèle '{path}' est introuvable.")

    model.load_state_dict(torch.load(path, map_location=map_location))
    print(f"Modèle chargé depuis : {path}")
    return model
