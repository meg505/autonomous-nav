import torch
import torch.optim as optim
from torch.distributions import Categorical

from agents.networks import ActorCritic
from agents.buffer import RolloutBuffer
from agents.gae import calculate_gae


class PPOAgent:

    def __init__(
        self,
        state_dim,
        action_dim,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        update_epochs=10
    ):

        # Select GPU if available, otherwise CPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # PPO hyperparameters
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.update_epochs = update_epochs

        # Actor-Critic neural network
        self.model = ActorCritic(
            state_dim,
            action_dim
        ).to(self.device)

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        # Rollout buffer
        self.buffer = RolloutBuffer()

    def select_action(self, state):

        state = torch.tensor(
            state,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        # Get actor output and critic value
        action_logits, value = self.model(state)

        # Convert logits into probability distribution
        distribution = Categorical(
            logits=action_logits
        )

        # Sample an action
        action = distribution.sample()

        # Probability of selected action
        log_probability = distribution.log_prob(action)

        return (
            action.item(),
            log_probability.item(),
            value.item()
        )

    def update(self, next_value=0.0):

        # Get experience from buffer
        (
            states,
            actions,
            rewards,
            old_log_probs,
            values,
            dones
        ) = self.buffer.get_data()

        # Move data to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        old_log_probs = old_log_probs.to(self.device)
        values = values.to(self.device)

        # Calculate advantages using GAE
        advantages, returns = calculate_gae(
            rewards,
            values,
            dones,
            next_value,
            self.gamma,
            self.gae_lambda
        )

        advantages = advantages.to(self.device)
        returns = returns.to(self.device)

        # Normalize advantages
        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std() + 1e-8
        )

        # PPO update
        for _ in range(self.update_epochs):

            # Forward pass
            action_logits, state_values = self.model(states)

            # Create probability distribution
            distribution = Categorical(
                logits=action_logits
            )

            # Get new log probabilities
            new_log_probs = distribution.log_prob(
                actions
            )

            # Entropy encourages exploration
            entropy = distribution.entropy().mean()

            # Probability ratio
            ratio = torch.exp(
                new_log_probs - old_log_probs
            )

            # Original PPO objective
            objective_1 = (
                ratio * advantages
            )

            # Clipped PPO objective
            objective_2 = (
                torch.clamp(
                    ratio,
                    1 - self.clip_epsilon,
                    1 + self.clip_epsilon
                )
                * advantages
            )

            # PPO actor loss
            actor_loss = -torch.min(
                objective_1,
                objective_2
            ).mean()

            # Critic loss
            critic_loss = (
                returns - state_values.squeeze()
            ).pow(2).mean()

            # Total loss
            loss = (
                actor_loss
                + 0.5 * critic_loss
                - 0.01 * entropy
            )

            # Reset gradients
            self.optimizer.zero_grad()

            # Calculate gradients
            loss.backward()

            # Update neural network
            self.optimizer.step()

        # Clear buffer
        self.buffer.clear()

        return (
            actor_loss.item(),
            critic_loss.item(),
            entropy.item()
        )