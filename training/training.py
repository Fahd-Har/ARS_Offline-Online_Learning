
import numpy as np

from core.agent import QLearningAgent
from core.environment import create_environment, discretize_state
from evaluation.evaluation import evaluate_agent
from novelty.learning_benefit import estimate_learning_benefit

from config import (
    SEED,
    OFFLINE_EPOCHS,
    MAX_ONLINE_STEPS,
    EVAL_INTERVAL,
)


# ============================================================
# 1. OFFLINE Q-LEARNING
# ============================================================

def train_offline(dataset, seed=SEED):

    agent = QLearningAgent(seed)
    rng = np.random.default_rng(seed)

    td_history = []

    for epoch in range(OFFLINE_EPOCHS):

        errors = []

        for i in rng.permutation(len(dataset)):

            (
                observation,
                action,
                reward,
                next_observation,
                terminated,
                truncated
            ) = dataset[i]

            state = discretize_state(observation)
            next_state = discretize_state(next_observation)

            td_error = agent.update(
                state,
                int(action),
                float(reward),
                next_state,
                bool(terminated)
            )

            errors.append(abs(td_error))

        td_history.append(
            float(np.mean(errors))
        )

    return agent, td_history


# ============================================================
# 2. ONLINE Q-LEARNING
# ============================================================

def train_online(
    agent=None,
    seed=SEED,
    ood_monitor=None,
    prediction_monitor=None,
    controller=None,
    world_model=None,
    scale=None,
    batch_size=100,
    exploration_strategy="epsilon_greedy",
    value_penalty=0.5
):

    if agent is None:
        agent = QLearningAgent(seed)

    if controller is not None:
        if world_model is None or scale is None:
            raise ValueError(
                "world_model and scale are required "
                "when using an interaction controller."
            )

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

    env = create_environment()

    total_interactions = 0
    episode = 0

    returns = []
    interaction_counts = []

    eval_steps = []
    eval_means = []
    eval_stds = []

    ood_rates = []

    batch_benefits = []
    stopped_early = False

    # --------------------------------------------------------
    # Initial evaluation
    # --------------------------------------------------------

    initial_eval = evaluate_agent(
        agent,
        seed=seed + 10000
    )

    eval_steps.append(0)
    eval_means.append(initial_eval["mean"])
    eval_stds.append(initial_eval["std"])

    best_eval_return = initial_eval["mean"]
    best_step = 0
    best_q_table = agent.q_table.copy()

    # --------------------------------------------------------
    # Main training loop
    # --------------------------------------------------------

    while total_interactions < MAX_ONLINE_STEPS:

        observation, _ = env.reset(
            seed=seed + episode
        )

        state = discretize_state(observation)

        done = False
        episode_reward = 0

        while (
            not done
            and total_interactions < MAX_ONLINE_STEPS
        ):

            # ------------------------------------------------
            # Choose action
            # ------------------------------------------------


            if exploration_strategy == "value_aware":

                if world_model is None or scale is None:
                    raise ValueError(
                        "Value-aware exploration requires "
                        "world_model and scale."
                    )

                action = agent.choose_value_aware_action(
                    observation=observation,
                    world_model=world_model,
                    scale=scale,
                    value_penalty=value_penalty
                )

            elif exploration_strategy == "epsilon_greedy":

                action = agent.choose_action(
                    state,
                    explore=True
                )

            else:
                raise ValueError(
                    f"Unknown exploration strategy: {exploration_strategy}"
                )


            # ------------------------------------------------
            # Visitation-based OOD monitoring
            # ------------------------------------------------

            if ood_monitor is not None:
                ood_monitor.is_ood(
                    state,
                    action
                )

            # ------------------------------------------------
            # Estimate learning benefit BEFORE interaction
            # ------------------------------------------------

            if controller is not None:

                benefit_result = estimate_learning_benefit(
                    model=world_model,
                    agent=agent,
                    state=observation,
                    action=action,
                    scale=scale
                )

                batch_benefits.append(
                    benefit_result["benefit"]
                )

            # ------------------------------------------------
            # Real environment interaction
            # ------------------------------------------------

            (
                next_observation,
                reward,
                terminated,
                truncated,
                _
            ) = env.step(action)

            # ------------------------------------------------
            # Prediction-error OOD monitoring
            # ------------------------------------------------

            if prediction_monitor is not None:

                prediction_monitor.observe(
                    observation,
                    action,
                    next_observation
                )

            # ------------------------------------------------
            # Q-learning update
            # ------------------------------------------------

            next_state = discretize_state(
                next_observation
            )

            agent.update(
                state,
                action,
                reward,
                next_state,
                terminated
            )

            # ------------------------------------------------
            # Update counters and state
            # ------------------------------------------------

            total_interactions += 1
            episode_reward += reward

            observation = next_observation
            state = next_state

            done = terminated or truncated

            # ------------------------------------------------
            # Evaluation checkpoint
            # ------------------------------------------------

            if total_interactions % EVAL_INTERVAL == 0:

                metrics = evaluate_agent(
                    agent,
                    seed=seed + 10000
                )

                eval_steps.append(total_interactions)
                eval_means.append(metrics["mean"])
                eval_stds.append(metrics["std"])

                print(
                    f"Step {total_interactions}: "
                    f"Mean return = {metrics['mean']:.2f}"
                )

                if metrics["mean"] > best_eval_return:

                    best_eval_return = metrics["mean"]
                    best_step = total_interactions

                    best_q_table = (
                        agent.q_table.copy()
                    )

                    print(
                        "New best checkpoint! "
                        f"Step={best_step}, "
                        f"Return={best_eval_return:.2f}"
                    )

            # ------------------------------------------------
            # Benefit-aware interaction controller
            # ------------------------------------------------

            if (
                controller is not None
                and total_interactions % batch_size == 0
            ):

                should_continue = (
                    controller.should_continue(
                        benefit_scores=batch_benefits,
                        total_interactions=total_interactions
                    )
                )

                batch_benefits = []

                if not should_continue:

                    stopped_early = True

                    print(
                        "\nInteraction controller stopped "
                        f"training at {total_interactions} steps."
                    )

                    break

        # ----------------------------------------------------
        # Completed episode accounting
        # ----------------------------------------------------

        if done:

            returns.append(
                episode_reward
            )

            interaction_counts.append(
                total_interactions
            )

            agent.decay_epsilon()

        episode += 1

        # Exit outer loop if controller stopped training
        if stopped_early:
            break

    env.close()

    # --------------------------------------------------------
    # Final evaluation at exact stopping point
    # --------------------------------------------------------

    if eval_steps[-1] != total_interactions:

        metrics = evaluate_agent(
            agent,
            seed=seed + 10000
        )

        eval_steps.append(total_interactions)
        eval_means.append(metrics["mean"])
        eval_stds.append(metrics["std"])

        print(
            f"Final step {total_interactions}: "
            f"Mean return = {metrics['mean']:.2f}"
        )

        if metrics["mean"] > best_eval_return:

            best_eval_return = metrics["mean"]
            best_step = total_interactions

            best_q_table = (
                agent.q_table.copy()
            )

    # --------------------------------------------------------
    # Visitation-based OOD statistics
    # --------------------------------------------------------

    if ood_monitor is not None:

        ood_rates.append(
            ood_monitor.ood_rate()
        )

    # --------------------------------------------------------
    # Prediction-error OOD statistics
    # --------------------------------------------------------

    prediction_stats = None

    if prediction_monitor is not None:

        prediction_stats = {
            "total_checks": prediction_monitor.total_checks,
            "ood_count": prediction_monitor.ood_count,
            "ood_rate": prediction_monitor.ood_rate(),
            "mean_error": prediction_monitor.mean_error(),
            "errors": prediction_monitor.errors.copy()
        }

    # --------------------------------------------------------
    # Controller statistics
    # --------------------------------------------------------

    stop_reason = None
    benefit_history = []

    if controller is not None:

        stop_reason = controller.stop_reason

        benefit_history = (
            controller.history.copy()
        )

    # --------------------------------------------------------
    # Return results
    # --------------------------------------------------------

    return {
        "agent": agent,

        "returns": returns,
        "interactions": interaction_counts,

        "eval_steps": eval_steps,
        "eval_means": eval_means,
        "eval_stds": eval_stds,

        "ood_rates": ood_rates,

        "total_online_steps": total_interactions,

        "prediction_ood": prediction_stats,

        "best_eval_return": best_eval_return,
        "best_step": best_step,
        "best_q_table": best_q_table,

        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "benefit_history": benefit_history
    }


# ============================================================
# 3. OFFLINE-TO-ONLINE Q-LEARNING (Used for both standard and proposed value-aware hybrid training)
# ============================================================

def train_hybrid(
    offline_agent,
    seed=SEED,
    ood_monitor=None,
    prediction_monitor=None,
    controller=None,
    world_model=None,
    scale=None,
    batch_size=100,
    exploration_strategy="epsilon_greedy",
    value_penalty=0.5
):

    # Create a new agent
    hybrid_agent = QLearningAgent(seed)

    # Initialize using the offline pretrained Q-table
    hybrid_agent.q_table = (
        offline_agent.q_table.copy()
    )

    # Reduce initial exploration
    hybrid_agent.epsilon = 0.3

    # Continue training using online interactions
    return train_online(
        agent=hybrid_agent,
        seed=seed,

        ood_monitor=ood_monitor,
        prediction_monitor=prediction_monitor,
        
        exploration_strategy=exploration_strategy,
        value_penalty=value_penalty,

        controller=controller,
        world_model=world_model,
        scale=scale,
        batch_size=batch_size
    )
