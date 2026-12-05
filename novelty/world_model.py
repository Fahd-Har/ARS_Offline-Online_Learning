
import numpy as np

from config import SEED
from sklearn.ensemble import RandomForestRegressor # type: ignore

# Train a random forest world model using the offline dataset to predict the next state after an action.
# -----------------------------------------------------------
# Prepare data for training the world model
def prepare_world_model_data(dataset):

    X = []
    Y = []

    for transition in dataset:
        state, action, reward, next_state, terminated, truncated = transition

        state = np.asarray(state, dtype=float)
        next_state = np.asarray(next_state, dtype=float)

        # Input: four observations + one action
        model_input = np.concatenate([
            state,
            [float(action)]
        ])

        # Target: change in state
        delta_state = next_state - state

        X.append(model_input)
        Y.append(delta_state)

    return np.asarray(X), np.asarray(Y)

# Train the world model
def train_world_model(dataset, seed=SEED):

    X, Y = prepare_world_model_data(dataset)

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X, Y)

    return model

# Predict the next state given the current state and action
def predict_next_state(model, state, action):

    state = np.asarray(state, dtype=float)

    model_input = np.concatenate([
        state,
        [float(action)]
    ]).reshape(1, -1)

    predicted_delta = model.predict(model_input)[0]

    predicted_next_state = state + predicted_delta

    return predicted_next_state

# Split the dataset into training, calibration, and test sets based on episodes
def split_dataset_by_episode(dataset, seed=SEED):
    episodes = []
    current_episode = []

    for transition in dataset:
        current_episode.append(transition)

        terminated = bool(transition[4])
        truncated = bool(transition[5])

        if terminated or truncated:
            episodes.append(current_episode)
            current_episode = []

    if current_episode:
        raise ValueError(
            "Dataset ends with an incomplete episode."
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(episodes)

    n = len(episodes)

    n_train = int(0.70 * n)
    n_calibration = int(0.15 * n)

    train_episodes = episodes[:n_train]

    calibration_episodes = episodes[
        n_train:n_train + n_calibration
    ]

    test_episodes = episodes[
        n_train + n_calibration:
    ]

    def flatten(groups):
        return [
            transition
            for episode in groups
            for transition in episode
        ]

    return (
        flatten(train_episodes),
        flatten(calibration_episodes),
        flatten(test_episodes)
    )


# Calculate the scale of state changes
def calculate_delta_scale(train_data):
    _, delta_states = prepare_world_model_data(train_data)

    scale = np.std(delta_states, axis=0)

    return np.maximum(scale, 1e-8)

# Calculate the prediction error for a given transition
def prediction_error(model, transition, scale):
    state, action, reward, next_state, terminated, truncated = (
        transition
    )

    predicted = predict_next_state(
        model,
        state,
        int(action)
    )

    actual = np.asarray(next_state, dtype=float)

    normalized_error = (actual - predicted) / scale

    return float(np.linalg.norm(normalized_error))

# Calculate prediction errors for a dataset
def calculate_errors(model, dataset, scale):
    return np.array([
        prediction_error(model, transition, scale)
        for transition in dataset
    ])

# Calibrate the OOD threshold based on prediction errors
def calibrate_ood_threshold(
    model,
    calibration_data,
    scale,
    percentile=95
):
    errors = calculate_errors(
        model,
        calibration_data,
        scale
    )

    threshold = float(np.percentile(
        errors,
        percentile
    ))

    return threshold, errors