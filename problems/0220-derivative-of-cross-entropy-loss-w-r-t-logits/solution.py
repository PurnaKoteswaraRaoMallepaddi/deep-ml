import numpy as np

def cross_entropy_derivative(logits: list[float], target: int) -> list[float]:
    # Convert to a float array so we can do vectorized math
    z = np.array(logits, dtype=float)

    # Shift by the max for numerical stability (softmax is unchanged by shifts)
    exp_z = np.exp(z - np.max(z))

    # Softmax: normalize so the probabilities sum to 1
    grad = exp_z / np.sum(exp_z)

    # Subtract the one-hot target: only the true class entry gets -1
    grad[target] -= 1.0

    # Convert back to a plain Python list to match the signature
    return grad.tolist()