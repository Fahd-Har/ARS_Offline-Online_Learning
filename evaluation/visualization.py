import matplotlib.pyplot as plt
import gymnasium as gym # type: ignore
import numpy as np
import imageio.v2 as imageio # type: ignore

from pathlib import Path
from core.environment import create_environment, discretize_state
from config import ENV_ID, SEED

OUTPUT_DIR = Path("visualization")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def visualize_agent(agent, episodes=3):

    env = create_environment(render=True)

    for episode in range(episodes):
        observation, _ = env.reset()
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
            done = terminated or truncated

        print(
            f"Rendered episode {episode + 1}: "
            f"Return = {total_reward}"
        )

    env.close()


def plot_demo_learning_curves(online, standard, proposed, offline_mean, target, output):
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, result in [('Online-only', online), ('Standard hybrid', standard),
                         ('Value-aware hybrid', proposed)]:
        ax.plot(result['eval_steps'], result['eval_means'], marker='o', label=name)
    ax.axhline(offline_mean, linestyle=':', label='Offline-only baseline')
    ax.axhline(target, linestyle='--', label=f'Target reward {target:g}')
    ax.set(xlabel='Cumulative online training interactions', ylabel='Mean evaluation return',
           title='CartPole: online sample efficiency', ylim=(0, 500))
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def plot_steps_to_target(standard, proposed, target, output):
    from evaluation.evaluation import steps_to_target
    vals = [steps_to_target(r, target) for r in (standard, proposed)]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(['Standard hybrid', 'Value-aware hybrid'],
                  [v if v is not None else 0 for v in vals])
    for bar, value in zip(bars, vals):
        label = 'Not reached' if value is None else f'{value:,}'
        ax.annotate(label, (bar.get_x()+bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', xytext=(0, 5), textcoords='offset points')
    ax.set(ylabel='First observed online steps to target',
           title=f'Interactions to evaluation return {target:g}')
    ax.set_ylim(0, max([v or 0 for v in vals] + [1]) * 1.2)
    fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def plot_ood_diagnostics(standard_errors, proposed_errors, threshold, output, batch_size=100):
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, errors in [('Standard hybrid', standard_errors),
                          ('Value-aware hybrid', proposed_errors)]:
        errors = np.asarray(errors)
        n = len(errors) // batch_size
        if n:
            rates = (errors[:n*batch_size].reshape(n, batch_size) > threshold).mean(axis=1)
            ax.plot(np.arange(1, n+1)*batch_size, rates, label=label, alpha=.85)
    ax.set(xlabel='Cumulative online training interactions', ylabel='OOD flag rate per 100 transitions',
           title='Prediction-error OOD diagnostics', ylim=(0, 1))
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(output, dpi=180); plt.close(fig)


def save_agent_gif(
    q_table,
    output,
    episodes=1,
    fps=30,
    seed=SEED
):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    env = gym.make(
        ENV_ID,
        render_mode="rgb_array"
    )

    frames = []

    try:
        for episode in range(episodes):

            observation, info = env.reset(
                seed=seed + episode
            )

            done = False
            total_reward = 0

            while not done:

                frame = env.render()
                frames.append(frame)

                state = discretize_state(observation)

                action = int(
                    np.argmax(q_table[state])
                )

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                total_reward += reward
                done = terminated or truncated

            print(
                f"Episode {episode + 1}: "
                f"Reward = {total_reward}"
            )

    finally:
        env.close()

    imageio.mimsave(
        output,
        frames,
        fps=fps,
        loop=0
    )

    print(f"\nGIF saved to: {output}")

    return output
