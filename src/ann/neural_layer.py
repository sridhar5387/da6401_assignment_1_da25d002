"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""
import numpy as np

class NeuralLayer():
  def __init__(self, fan_in, fan_out):
    self.W = np.random.randn(fan_in, fan_out) * np.sqrt(2/(fan_in+fan_out))
    self.b = np.zeros(fan_out)

  def __call__(self, x):
    return x @ self.W + self.b