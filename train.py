import os
import gymnasium as gym
import torch
import matplotlib.pyplot as plt

from agent import DQNAgent

NUM_EPISODES = 800
TARGET_UPDATE = 5
CHECKPOINT_PATH = "checkpoints/latest.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    env = gym.make("LunarLander-v3")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    print(f"State Dimension  : {state_dim}")
    print(f"Action Dimension : {action_dim}")

    agent = DQNAgent(state_dim, action_dim)

    rewards = []
    best_reward = 0

    for episode in range(1, NUM_EPISODES + 1):

        state, _ = env.reset()

        done = False
        episode_reward = 0

        while not done:

            action = agent.select_action(state)

            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            agent.memory.push(
                state,
                action,
                reward,
                next_state,
                done
            )

            agent.learn()

            state = next_state

            episode_reward += reward


        rewards.append(episode_reward)

        if episode % TARGET_UPDATE == 0:
            agent.target_net.load_state_dict(
                agent.policy_net.state_dict()
            )

        if agent.epsilon > agent.epsilon_min:
            agent.epsilon *= agent.epsilon_decay
            agent.epsilon = max(
                agent.epsilon,
                agent.epsilon_min
            )

        avg_reward_100 = sum(rewards[-100:]) / len(rewards[-100:])

        if episode % 50 == 0:
            checkpoint_data = {
                "episode": episode,
                "model": agent.policy_net.state_dict(),
                "target": agent.target_net.state_dict(),
                "optimizer": agent.optimizer.state_dict(),
                "epsilon": agent.epsilon,
                "reward": episode_reward,
                "avg_reward_100": avg_reward_100
            }
            torch.save(checkpoint_data, CHECKPOINT_PATH)
            torch.save(checkpoint_data, f"checkpoints/checkpoint_ep{episode}.pth")
            print(f" Saved checkpoint at Episode {episode} (100-Ep Avg: {avg_reward_100:.1f})")

        print(
            f"Episode {episode:3d} | "
            f"Reward: {episode_reward:4.0f} | "
            f"100-Ep Avg: {avg_reward_100:6.1f} | "
            f"Epsilon: {agent.epsilon:.3f}"
        )

    env.close()

    # Calculate 100-episode moving average curve
    moving_avg = [
        sum(rewards[max(0, i - 99):i + 1]) / (i + 1 - max(0, i - 99))
        for i in range(len(rewards))
    ]

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, color="gray", label="Raw Episode Reward")
    plt.plot(moving_avg, color="#1f77b4", linewidth=2, label="100-Episode Moving Average")
    plt.title("Episode Reward & 100-Episode Moving Average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("results/training_results.png")
    print("\nTraining complete!")
    print(f"  Checkpoint → {CHECKPOINT_PATH}")
    print("  Plot       → results/training_results.png")

if __name__ == "__main__":
    main()