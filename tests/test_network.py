import torch
from agents.networks import ActorCritic


state_dim = 4
action_dim = 2

model = ActorCritic(state_dim, action_dim)

state = torch.randn(1, state_dim)

action_logits, value = model(state)

print("State shape:", state.shape)
print("Action logits shape:", action_logits.shape)
print("Value shape:", value.shape)