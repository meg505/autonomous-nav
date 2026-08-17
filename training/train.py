import gymnasium as gym

from agents.ppo_agent import PPOAgent


def train():

    # Create environment
    env = gym.make("CartPole-v1")

    # CartPole observation size
    state_dim = env.observation_space.shape[0]

    # CartPole number of actions
    action_dim = env.action_space.n

    # Create PPO agent
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim
    )

    num_episodes = 1000

    for episode in range(num_episodes):

        state, info = env.reset()

        episode_reward = 0

        done = False

        while not done:

            # Select action
            (
                action,
                log_prob,
                value
            ) = agent.select_action(state)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(
                action
            )

            done = terminated or truncated

            # Store experience
            agent.buffer.add(
                state=state,
                action=action,
                reward=reward,
                log_prob=log_prob,
                value=value,
                done=done
            )

            state = next_state

            episode_reward += reward

        # Update PPO after each episode
        actor_loss, critic_loss, entropy = agent.update()

        print(
            f"Episode {episode + 1} | "
            f"Reward: {episode_reward:.0f} | "
            f"Actor Loss: {actor_loss:.4f} | "
            f"Critic Loss: {critic_loss:.4f} | "
            f"Entropy: {entropy:.4f}"
        )

    env.close()


if __name__ == "__main__":
    train()