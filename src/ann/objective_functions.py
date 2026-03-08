import numpy as np
from .activations import softmax

def cross_entropy(logits, labels):
    probs = softmax(logits)
    probs = np.clip(probs, 1e-12, 1.0)
    log_probs = np.log(probs)
    loss = -np.mean(log_probs[range(len(labels)), labels])
    return loss

def mean_squared_error(logits, labels):
    pass