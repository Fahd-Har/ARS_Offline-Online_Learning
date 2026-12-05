
import numpy as np

from core.environment import create_environment
from config import OFFLINE_EPISODES, SEED

# Collect offline data by interacting with the environment
def collect_offline_data():
    env = create_environment()

    transitions = []
    episode_returns = []

    for episode in range(OFFLINE_EPISODES):

        state, _ = env.reset(seed=SEED + episode)
        env.action_space.seed(SEED + episode)

        done = False
        total_reward = 0

        while not done:
            action = env.action_space.sample()

            next_state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            transitions.append((
                state.copy(),
                action,
                reward,
                next_state.copy(),
                terminated,
                truncated
            ))

            total_reward += reward
            state = next_state

            done = terminated or truncated

        episode_returns.append(total_reward)

    env.close()

    np.save(
        "offline_dataset.npy",
        np.array(transitions, dtype=object),
        allow_pickle=True
    )

    print("Offline dataset collected")
    print("Transitions:", len(transitions))
    print("Mean behavior return:", np.mean(episode_returns))

    return transitions

# Load offline data from a saved file
def load_offline_data():
    data = np.load(
        "offline_dataset.npy",
        allow_pickle=True
    )

    return list(data)
