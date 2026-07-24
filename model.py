import torch
import torch.nn as nn


class DQN(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(state_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256,128),
            nn.ReLU(),

            nn.Linear(128, action_dim)

        )

    def forward(self, x):
        return self.network(x)
    
if __name__ == "__main__":
    model = DQN(state_dim=4, action_dim=2)

    sample_state = torch.randn(1, 4)

    output = model(sample_state)

    print(output)

    best_action = torch.argmax(output).item()

    print("Q-values :", output)
    print("Best Action :", best_action)