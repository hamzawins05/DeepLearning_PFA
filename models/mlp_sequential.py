import torch.nn as nn

def create_mlp_sequential():

    model = nn.Sequential(

        nn.Linear(30, 128),

        nn.ReLU(),

        nn.Linear(128, 64),

        nn.ReLU(),

        nn.Linear(64, 2)

    )

    return model