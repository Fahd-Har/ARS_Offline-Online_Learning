import argparse
import csv
import numpy as np
from pathlib import Path
from core.agent import QLearningAgent
from config import SEED
from training.dataset import collect_offline_data, load_offline_data
from evaluation.evaluation import evaluate_agent, steps_to_target
from training.training import train_offline, train_online, train_hybrid
from novelty.world_model import split_dataset_by_episode, calculate_delta_scale, calculate_errors, calibrate_ood_threshold, train_world_model
from novelty.OOD import PredictionOODMonitor
from evaluation.save_metrics import save_training_metrics, save_ood_metrics, ROOT, CHECKPOINTS, METRICS_DIR
from evaluation.visualization import plot_demo_learning_curves, plot_steps_to_target, plot_ood_diagnostics, visualize_agent, save_agent_gif

VISUALIZATION_DIR = Path("visualization")
VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--render', choices=['offline', 'standard_hybrid', 'value_aware_hybrid'])
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--target', type=float, default=200)
    args = parser.parse_args()

    METRICS_DIR.mkdir(exist_ok=True)
    # CHECKPOINTS.mkdir(exist_ok=True)

    if args.render:
        path = CHECKPOINTS / f'{args.render}_best.npy'
        if not path.exists():
            parser.error(f'Missing checkpoint {path}. Run python main.py first.')
        agent = QLearningAgent(SEED)
        agent.q_table = np.load(path)
        visualize_agent(agent, episodes=args.episodes)
        return

    dataset_path = ROOT / 'offline_dataset.npy'
    dataset = load_offline_data() if dataset_path.exists() else collect_offline_data()
    print('Offline transitions:', len(dataset))

    train_data, calibration_data, test_data = split_dataset_by_episode(dataset, seed=SEED)
    world_model = train_world_model(train_data, seed=SEED)
    scale = calculate_delta_scale(train_data)
    threshold, calibration_errors = calibrate_ood_threshold(world_model, calibration_data, scale)
    test_errors = calculate_errors(world_model, test_data, scale)
    print(f'Prediction-error OOD threshold: {threshold:.4f}; held-out flag rate: {np.mean(test_errors > threshold):.2%}')

    offline_agent, td_history = train_offline(dataset, seed=SEED)
    offline_metrics = evaluate_agent(offline_agent, seed=SEED + 10000)
    # np.save(CHECKPOINTS / 'offline_best.npy', offline_agent.q_table)
    with (METRICS_DIR / 'offline_summary.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['mean_return', 'std_return', 'offline_transitions', 'offline_epochs'])
        w.writerow([offline_metrics['mean'], offline_metrics['std'], len(dataset), len(td_history)])

    online = train_online(seed=SEED)
    standard_monitor = PredictionOODMonitor(world_model, scale, threshold)
    standard = train_hybrid(offline_agent, seed=SEED, prediction_monitor=standard_monitor,
                            exploration_strategy='epsilon_greedy')
    proposed_monitor = PredictionOODMonitor(world_model, scale, threshold)
    proposed = train_hybrid(offline_agent, seed=SEED, prediction_monitor=proposed_monitor,
                            exploration_strategy='value_aware', world_model=world_model,
                            scale=scale, value_penalty=0.5)

    runs = {'online': online, 'standard_hybrid': standard, 'value_aware_hybrid': proposed}
    for name, result in runs.items():
        save_training_metrics(result, name)
        # np.save(CHECKPOINTS / f'{name}_best.npy', result['best_q_table'])
        print(f'{name}: final={result["eval_means"][-1]:.2f}, '
              f'best={result["best_eval_return"]:.2f} at {result["best_step"]} steps')

    standard_errors = save_ood_metrics('standard_hybrid', standard_monitor, threshold)
    proposed_errors = save_ood_metrics('value_aware_hybrid', proposed_monitor, threshold)
    plot_demo_learning_curves(online, standard, proposed, offline_metrics['mean'], args.target,
                              VISUALIZATION_DIR / 'learning_curves.png')
    plot_steps_to_target(standard, proposed, args.target, VISUALIZATION_DIR / 'steps_to_target.png')
    plot_ood_diagnostics(standard_errors, proposed_errors, threshold,
                         VISUALIZATION_DIR / 'ood_diagnostics.png')

    save_agent_gif(
        q_table=proposed["best_q_table"],
        output=VISUALIZATION_DIR / 'value_aware_cartpole.gif',
        episodes=1,
        fps=30
    )
    
    with (METRICS_DIR / 'sample_efficiency.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'target_return', 'first_observed_steps', 'best_mean_return',
                    'best_checkpoint_steps', 'total_training_steps'])
        for name, result in [('standard_hybrid', standard), ('value_aware_hybrid', proposed)]:
            w.writerow([name, args.target, steps_to_target(result, args.target),
                        result['best_eval_return'], result['best_step'], result['total_online_steps']])
    print('Saved figures, CSV metrics and Q-tables under metrics/ and checkpoints/.')
    print('Note: this is uncertainty-guided exploration, not explicit OOD-triggered collection.')


if __name__ == '__main__':
    main()
