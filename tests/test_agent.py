import gymnasium as gym

from agents.ppo_agent import PPOAgent


env = gym.make("CartPole-v1")

state, info = env.reset()

agent = PPOAgent(
    state_dim=4,
    action_dim=2
)

action, log_probability, value = agent.select_action(state)

print("State:", state)
print("Action:", action)
print("Log probability:", log_probability)
print("State value:", value)

env.close()