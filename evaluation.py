import gymnasium as gym
import torch

from agent import DQNAgent


CHECKPOINT_PATH = "checkpoints/latest.pth"
NUM_EPISODES = 5


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    # Create environment with rendering enabled
    env = gym.make(
        "LunarLander-v3",
        render_mode="human"
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Create agent
    agent = DQNAgent(state_dim, action_dim)

    # Load checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )

    agent.policy_net.load_state_dict(checkpoint["model"])
    agent.target_net.load_state_dict(checkpoint["target"])

    # Evaluation mode
    agent.policy_net.eval()
    agent.target_net.eval()

    # Disable exploration
    agent.epsilon = 0.0

    print(f"\nLoaded model from Episode {checkpoint['episode']}")
    print(f"Best Reward : {checkpoint['reward']}")
    print()

    # Run evaluation
    for episode in range(NUM_EPISODES):

        state, _ = env.reset()

        done = False
        episode_reward = 0

        while not done:

            action = agent.select_action(state)

            state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            episode_reward += reward

        print(
            f"Evaluation Episode {episode+1}: Reward = {episode_reward}"
        )

    env.close()


if __name__ == "__main__":
    main()