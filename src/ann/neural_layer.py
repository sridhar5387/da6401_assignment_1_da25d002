"""
Neural Layer Implementation
Handles weight initialization, forward pass, and gradient computation
"""
import numpy as np

class NeuralLayer():
  def __init__(self, fan_in, fan_out, initialization='xavier'):
    if initialization == 'xavier':
      self.W = np.random.randn(fan_in, fan_out) * np.sqrt(2/(fan_in+fan_out))
    elif initialization == 'zeros':
      self.W = np.zeros((fan_in, fan_out))
    elif initialization == 'random':
      self.W = np.random.randn(fan_in, fan_out) * 0.01
    else:
      raise ValueError("Unsupported weight initialization method")

    self.b = np.zeros(fan_out)
    
    self.grad_W = np.zeros_like(self.W)
    self.grad_b = np.zeros_like(self.b)

  def __call__(self, x):
    return x @ self.W + self.b