"""Networks. The convolutional trunk is the same "Nature DQN" CNN used for DQN,
so the three algorithms differ only in the learning rule, not the model capacity."""
import torch
import torch.nn as nn
from torch.distributions import Categorical


def nature_cnn(in_ch=4):
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 8, stride=4), nn.ReLU(),
        nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
        nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512), nn.ReLU(),
    )


def _init(m, gain=2 ** 0.5):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(m.weight, gain)
        nn.init.zeros_(m.bias)


class PolicyNet(nn.Module):
    """Actor only (REINFORCE)."""

    def __init__(self, n_actions, in_ch=4):
        super().__init__()
        self.body = nature_cnn(in_ch)
        self.pi = nn.Linear(512, n_actions)
        self.apply(_init)
        _init(self.pi, gain=0.01)          # near-uniform initial policy

    def dist(self, x):
        return Categorical(logits=self.pi(self.body(x)))


class ActorCritic(nn.Module):
    """Shared trunk with policy and value heads (A2C)."""

    def __init__(self, n_actions, in_ch=4):
        super().__init__()
        self.body = nature_cnn(in_ch)
        self.pi = nn.Linear(512, n_actions)
        self.v = nn.Linear(512, 1)
        self.apply(_init)
        _init(self.pi, gain=0.01)
        _init(self.v, gain=1.0)

    def forward(self, x):
        h = self.body(x)
        return Categorical(logits=self.pi(h)), self.v(h).squeeze(-1)

    def dist(self, x):
        return self.forward(x)[0]