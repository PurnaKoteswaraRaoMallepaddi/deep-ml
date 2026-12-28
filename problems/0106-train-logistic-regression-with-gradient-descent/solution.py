import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    X = np.column_stack((np.ones(X.shape[0], dtype=X.dtype), X))
    params = np.zeros(X.shape[1], dtype=X.dtype)
    losses = []
    for iter in range(iterations):
        eq = X @ params
        sigmoid = 1/(1+np.exp(-1*eq))
        sigmoid = np.clip(sigmoid, 1e-15, 1 - 1e-15)
        losses.append(round(float(-np.sum(y * np.log(sigmoid) + (1 - y) * np.log(1-sigmoid))), 4))
        params = params - learning_rate * np.transpose(X)@(sigmoid - y)
    return [round(float(v), 4) for v in params], losses