import numpy as np

STYLES = ["formal", "casual", "academic", "publicistic", "artistic"]


def apply_linear_calibrators(P, cals):
    Pc = P.copy()

    for j, s in enumerate(STYLES):
        a, b = cals[s]

        Pc[:, j] = a * P[:, j] + b

    return np.clip(Pc, 0.0, 1.0)


class CalibratedPerStyleModel:
    def __init__(self, models, cals, use_calibration=True):
        self.models = models
        self.cals = cals

        self.use_calibration = use_calibration

    def predict(self, X):
        X = np.atleast_2d(X)

        P = np.zeros((len(X), len(STYLES)))

        for j, s in enumerate(STYLES):
            P[:, j] = self.models[s].predict(X)

        if self.use_calibration and self.cals:
            P = apply_linear_calibrators(P, self.cals)

        return np.clip(P, 0.0, 1.0)
