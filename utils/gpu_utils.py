import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Device sélectionné : cuda")
    else:
        device = torch.device("cpu")
        print("Device sélectionné : cpu")

    return device
