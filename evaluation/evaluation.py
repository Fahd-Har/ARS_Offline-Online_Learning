import numpy as np

from core.environment import create_environment, discretize_state
from config import EVAL_EPISODES, SEED


def evaluate_agent(agent, seed=SEED + 10000):

    env = create_environment()

    returns = []
    evaluation_steps = 0

    for episode in range(EVAL_EPISODES):

        observation, _ = env.reset(seed=seed + episode)

        done = False
        total_reward = 0

        while not done:
            state = discretize_state(observation)

            action = agent.choose_action(
                state, explore=False
            )

            observation, reward, terminated, truncated, _ = (
                env.step(action)
            )

            total_reward += reward
            evaluation_steps += 1

            done = terminated or truncated

        returns.append(total_reward)

    env.close()

    return {
        "mean": float(np.mean(returns)),
        "std": float(np.std(returns)),
        "min": float(np.min(returns)),
        "max": float(np.max(returns)),
        "evaluation_steps": evaluation_steps
    }

# Can delete later?
def steps_to_target(result, target_return=200):

    steps = result["eval_steps"]
    rewards = result["eval_means"]

    for step, reward in zip(steps, rewards):

        if reward >= target_return:
            return step

    return None
