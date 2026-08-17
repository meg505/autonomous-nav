import torch
import torch.nn as nn


class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim):
        super().__init__()

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh()
        )

        # Actor: decides which action to take
        self.actor = nn.Linear(64, action_dim)

        # Critic: estimates how good the current state is
        self.critic = nn.Linear(64, 1)

    def forward(self, state):
        features = self.shared(state)

        action_logits = self.actor(features)
        value = self.critic(features)

        return action_logits, value