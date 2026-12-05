import numpy as np

from core.environment import discretize_state


# ============================================================
# 1. MODEL UNCERTAINTY
# ============================================================

def estimate_uncertainty(model, state, action, scale):
    """
    Estimate uncertainty using disagreement between
    individual trees in a RandomForestRegressor.

    The model predicts changes in the four CartPole
    observation variables.
    """

    state = np.asarray(state, dtype=float)
    scale = np.asarray(scale, dtype=float)

    if np.any(scale <= 0):
        raise ValueError("Scale values must be positive.")

    model_input = np.concatenate([
        state,
        [float(action)]
    ]).reshape(1, -1)

    predictions = np.array([
        tree.predict(model_input)[0]
        for tree in model.estimators_
    ])

    normalized_predictions = predictions / scale

    variance = np.var(
        normalized_predictions,
        axis=0
    )

    return float(np.mean(variance))


# ============================================================
# 2. DECISION SENSITIVITY
# ============================================================

def estimate_decision_sensitivity(
    agent,
    discrete_state
):
    """
    Estimate sensitivity from the difference between
    the Q-values of CartPole's two actions.

    Smaller Q-value gap -> higher sensitivity.
    """

    q_values = agent.q_table[discrete_state]

    q_gap = abs(
        float(q_values[0]) - float(q_values[1])
    )

    sensitivity = 1.0 / (1.0 + q_gap)

    return float(sensitivity)


# ============================================================
# 3. ESTIMATED LEARNING BENEFIT
# ============================================================

def estimate_learning_benefit(
    model,
    agent,
    state,
    action,
    scale
):
    """
    Combine model uncertainty and decision sensitivity.

    B(s,a) = U(s,a) * D(s)
    """

    uncertainty = estimate_uncertainty(
        model=model,
        state=state,
        action=action,
        scale=scale
    )

    discrete_state = discretize_state(state)

    sensitivity = estimate_decision_sensitivity(
        agent=agent,
        discrete_state=discrete_state
    )

    benefit = uncertainty * sensitivity

    return {
        "uncertainty": uncertainty,
        "sensitivity": sensitivity,
        "benefit": benefit
    }

# ============================================================
# 4. VALUE-AWARE ACTION SCORING
# ============================================================

def calculate_action_scores(
    model,
    agent,
    observation,
    scale,
    value_penalty=0.5
):
    """
    Calculate a value-aware exploration score for
    each available action.

    Score(s,a) =
        normalized_uncertainty(s,a)
        - value_penalty * normalized_disadvantage(s,a)

    Higher score means the action is preferred for
    exploratory data collection.

    This is a heuristic, not a direct estimate of
    expected improvement in return.
    """

    discrete_state = discretize_state(observation)

    q_values = np.asarray(
        agent.q_table[discrete_state],
        dtype=float
    )

    n_actions = len(q_values)

    # --------------------------------------------------------
    # Estimate uncertainty for every action
    # --------------------------------------------------------

    uncertainties = np.array([
        estimate_uncertainty(
            model=model,
            state=observation,
            action=action,
            scale=scale
        )
        for action in range(n_actions)
    ])

    # --------------------------------------------------------
    # Normalize uncertainty to [0, 1]
    # --------------------------------------------------------

    uncertainty_range = np.ptp(uncertainties)

    if uncertainty_range > 1e-12:

        normalized_uncertainty = (
            uncertainties - uncertainties.min()
        ) / uncertainty_range

    else:

        normalized_uncertainty = np.zeros_like(
            uncertainties
        )

    # --------------------------------------------------------
    # Calculate action-value disadvantage
    # --------------------------------------------------------

    disadvantages = (
        q_values.max() - q_values
    )

    disadvantage_range = np.ptp(disadvantages)

    if disadvantage_range > 1e-12:

        normalized_disadvantage = (
            disadvantages / disadvantage_range
        )

    else:

        normalized_disadvantage = np.zeros_like(
            disadvantages
        )

    # --------------------------------------------------------
    # Combine uncertainty and action value
    # --------------------------------------------------------

    scores = (
        normalized_uncertainty
        - value_penalty * normalized_disadvantage
    )

    preferred_action = int(
        np.argmax(scores)
    )

    return {
        "q_values": q_values,
        "uncertainties": uncertainties,
        "normalized_uncertainty": normalized_uncertainty,
        "disadvantages": disadvantages,
        "normalized_disadvantage": normalized_disadvantage,
        "scores": scores,
        "preferred_action": preferred_action
    }
