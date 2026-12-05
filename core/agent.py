
import numpy as np

from config import (NUM_BINS, ALPHA, GAMMA, EPSILON_START, EPSILON_MIN, EPSILON_DECAY, SEED)
from core.environment import discretize_state
from novelty.learning_benefit import calculate_action_scores


class QLearningAgent:
    """
    Tabular Q-Learning agent

    It supports two action-selection strategies:
    1. Standard epsilon-greedy exploration.
    2. Value-aware exploration using a learned world model.
    """

    # Initialization of the Q-learning agent
    def __init__(self, seed=SEED):

        # Q-table stores the estimated future reward Q(s, a).
        #
        # CartPole has four observation dimensions:
        # 1. Cart position
        # 2. Cart velocity
        # 3. Pole angle
        # 4. Pole angular velocity
        #
        # Each dimension is divided into NUM_BINS categories.
        # The final dimension represents two actions:
        # 0 = push left, 1 = push right.
        #
        # Example with NUM_BINS = 8 (from config.py):
        # Q-table shape = (8, 8, 8, 8, 2)
        self.q_table = np.zeros(
            (NUM_BINS,) * 4 + (2,)
        )

        # Alpha: learning rate.
        # Controls how strongly new information changes Q-values.
        self.alpha = ALPHA

        # Gamma: discount factor.
        # Controls the importance of estimated future rewards.
        self.gamma = GAMMA

        # Epsilon: probability of exploring instead of exploiting.
        self.epsilon = EPSILON_START

        # Random number generator for reproducible exploration.
        self.rng = np.random.default_rng(seed)

    # Action selection using epsilon-greedy strategy
    def choose_action(self, state, explore=True):

        # EXPLORATION:
        # Sometimes choose a random action to discover potentially better strategies.
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(2))

        # Retrieve Q-values for both actions in this state.
        values = self.q_table[state]

        # EVALUATION:
        # Choose the action with the highest estimated reward.
        # No random exploration is performed.
        if not explore:
            return int(np.argmax(values))

        # EXPLOITATION:
        # Find all actions sharing the maximum Q-value.
        # Random tie-breaking prevents always selecting action 0
        # when both actions have equal Q-values.
        best = np.flatnonzero(values == values.max())

        return int(self.rng.choice(best))

    # Update the Q-table based on the observed transition
    def update(self, state, action, reward, next_state, terminated):

        # STEP 1: Retrieve the current estimated Q-value.
        # This represents the agent's existing estimate of
        # future cumulative reward for the selected action.
        current_q = self.q_table[state + (action,)]

        # STEP 2: Calculate the target Q-value.
        if terminated:

            # Terminal state:
            # The episode has ended, so there are no future
            # rewards to include in the target.
            target = reward

        else:

            # Non-terminal state:
            # Combine the immediate reward with the highest
            # estimated future Q-value from the next state.
            target = reward + self.gamma * np.max(
                self.q_table[next_state]
            )

        # STEP 3: Calculate the Temporal Difference (TD) error.
        #
        # Positive TD error:
        # The outcome was better than previously estimated.
        #
        # Negative TD error:
        # The outcome was worse than previously estimated.
        td_error = target - current_q

        # STEP 4: Update the Q-value.
        #
        # Alpha determines how much of the TD error is used
        # to correct the previous Q-value estimate.
        self.q_table[state + (action,)] += (
            self.alpha * td_error
        )

        # Return TD error for training diagnostics.
        return float(td_error)

    # Gradually reduce random exploration during training
    def decay_epsilon(self):

        # Multiply epsilon by a decay factor after training
        # updates, but never allow it below EPSILON_MIN.
        self.epsilon = max(
            EPSILON_MIN,
            self.epsilon * EPSILON_DECAY
        )

    # Value-aware action selection using model uncertainty and Q-value disadvantage
    def choose_value_aware_action(
        self,
        observation,
        world_model,
        scale,
        value_penalty=0.5
    ):
        
        # Convert continuous CartPole observations into
        # discrete indices for Q-table access.
        state = discretize_state(observation)

        # EXPLOITATION:
        # With probability (1 - epsilon), choose the action
        # with the highest Q-value, as in standard Q-learning.
        if self.rng.random() >= self.epsilon:
            return int(np.argmax(self.q_table[state]))

        # VALUE-AWARE EXPLORATION:
        # Instead of selecting a random action, calculate an exploration score for each available action.
        #
        # Higher uncertainty increases the exploration score.
        # Greater Q-value disadvantage reduces the score.
        result = calculate_action_scores(
            model=world_model,
            agent=self,
            observation=observation,
            scale=scale,
            value_penalty=value_penalty
        )

        # Select the action with the highest exploration score.
        return int(np.argmax(result["scores"]))
