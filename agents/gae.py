import torch


def calculate_gae(
    rewards,
    values,
    dones,
    next_value,
    gamma=0.99,
    gae_lambda=0.95
):

    advantages = []

    gae = 0.0

    values = torch.cat([
        values,
        torch.tensor([next_value])
    ])

    for step in reversed(range(len(rewards))):

        if step == len(rewards) - 1:
            next_non_terminal = 1.0 - dones[step]
        else:
            next_non_terminal = 1.0 - dones[step + 1]

        delta = (
            rewards[step]
            + gamma
            * values[step + 1]
            * next_non_terminal
            - values[step]
        )

        gae = (
            delta
            + gamma
            * gae_lambda
            * next_non_terminal
            * gae
        )

        advantages.insert(
            0,
            gae
        )

    advantages = torch.tensor(
        advantages,
        dtype=torch.float32
    )

    returns = advantages + values[:-1]

    return advantages, returns