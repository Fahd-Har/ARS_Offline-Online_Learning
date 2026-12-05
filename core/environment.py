
import gymnasium as gym # type: ignore
import numpy as np

from config import ENV_ID, NUM_BINS, STATE_BOUNDS

# Create and configure the environment
def create_environment(render=False):
    mode = "human" if render else None

    return gym.make(
        ENV_ID,
        render_mode=mode
    )


# Discretization of continuous state space
def discretize_state(observation):
    discrete = []

    for value, (lower, upper) in zip(
        observation, STATE_BOUNDS
    ):
        boundaries = np.linspace(
            lower, upper, NUM_BINS + 1
        )[1:-1]

        index = np.digitize(value, boundaries)

        discrete.append(int(index))

    return tuple(discrete)
