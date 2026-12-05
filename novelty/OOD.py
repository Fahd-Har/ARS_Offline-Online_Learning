import numpy as np
from novelty.world_model import prediction_error

class PredictionOODMonitor:

    def __init__(self, model, scale, threshold):
        self.model = model
        self.scale = scale
        self.threshold = threshold

        self.total_checks = 0
        self.ood_count = 0
        self.errors = []

    def observe(self, state, action, next_state):

        transition = (
            state,
            action,
            0.0,
            next_state,
            False,
            False
        )

        error = prediction_error(
            self.model,
            transition,
            self.scale
        )

        is_ood = error > self.threshold

        self.total_checks += 1
        self.ood_count += int(is_ood)
        self.errors.append(error)

        return {
            "error": error,
            "is_ood": is_ood
        }

    def ood_rate(self):
        if self.total_checks == 0:
            return 0.0

        return self.ood_count / self.total_checks

    def mean_error(self):
        if len(self.errors) == 0:
            return 0.0

        return float(np.mean(self.errors))