import torch

from agents.buffer import RolloutBuffer
from agents.gae import calculate_gae


buffer = RolloutBuffer()


for i in range(5):

    state = [i, i + 1, i + 2, i + 3]

    buffer.add(
        state=state,
        action=i % 2,
        reward=1.0,
        log_prob=-0.5,
        value=0.5,
        done=False
    )


(
    states,
    actions,
    rewards,
    log_probs,
    values,
    dones
) = buffer.get_data()


print("States shape:", states.shape)
print("Actions shape:", actions.shape)
print("Rewards shape:", rewards.shape)
print("Values shape:", values.shape)


advantages, returns = calculate_gae(
    rewards,
    values,
    dones,
    next_value=0.5
)


print("Advantages:", advantages)
print("Returns:", returns)