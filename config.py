
SEED = 42

ENV_ID = "CartPole-v1"

# State discretization
NUM_BINS = 8
STATE_BOUNDS = [
    (-2.4, 2.4),
    (-3.0, 3.0),
    (-0.2095, 0.2095),
    (-3.0, 3.0)
]

# Q-learning
ALPHA = 0.1
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.995

# Dataset collection
OFFLINE_EPISODES = 1000

# Offline training
OFFLINE_EPOCHS = 100

# Online training
MAX_ONLINE_STEPS = 20000

# Evaluate the agent every 2000 training interactions
EVAL_INTERVAL = 2000

# Number of episodes per evaluation checkpoint
EVAL_EPISODES = 30

# Predefined target return for future comparisons
TARGET_RETURN = 400