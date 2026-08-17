import torch


class RolloutBuffer:

    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()

    def add(
        self,
        state,
        action,
        reward,
        log_prob,
        value,
        done
    ):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def get_data(self):

        states = torch.tensor(
            self.states,
            dtype=torch.float32
        )

        actions = torch.tensor(
            self.actions,
            dtype=torch.long
        )

        rewards = torch.tensor(
            self.rewards,
            dtype=torch.float32
        )

        log_probs = torch.tensor(
            self.log_probs,
            dtype=torch.float32
        )

        values = torch.tensor(
            self.values,
            dtype=torch.float32
        )

        dones = torch.tensor(
            self.dones,
            dtype=torch.float32
        )

        return (
            states,
            actions,
            rewards,
            log_probs,
            values,
            dones
        )