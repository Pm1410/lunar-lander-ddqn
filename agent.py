import random
import torch
import torch.nn as nn
import torch.optim as optim

from model import DQN
from replay_buffer import ReplayBuffer

class DQNAgent:
    def __init__(self,state_dim,action_dim,):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net = DQN(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=5e-4)
        self.criterion = nn.SmoothL1Loss()
        self.memory = ReplayBuffer(capacity=50000)
        self.action_dim = action_dim
        self.gamma = 0.99
        self.batch_size = 128
        self.min_memory_size = 1000
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01

    def select_action(self, state):

        # Exploration
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        # Exploitation
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values = self.policy_net(state)

        action = q_values.argmax(dim=1).item()

        return action

    def learn(self):

        if len(self.memory) < self.min_memory_size:
            return

        batch = self.memory.sample(self.batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        current_q = self.policy_net(states).gather(
            1,
            actions.unsqueeze(1)
        )

        with torch.no_grad():
            # Double DQN:
            # 1. Select the action with highest Q-value using policy_net (online network)
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            # 2. Evaluate the Q-value of that selected action using target_net (target network)
            next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)

        target_q = rewards + (1 - dones) * self.gamma * next_q_values

        loss = self.criterion(
            current_q.squeeze(),
            target_q
        )

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(),1.0)
        self.optimizer.step()