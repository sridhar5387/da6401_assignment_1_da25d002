"""
Activation Functions and Their Derivatives
Implements: ReLU, Sigmoid, Tanh, Softmax
"""
import numpy as np

def sigmoid(z):
  return 1/(1+np.exp(-z))

def relu(z):
  return np.maximum(z, 0)

def tanh(z):
  return np.tanh(z)

def softmax(logits):
  logits = logits-logits.max(axis=1, keepdims=True)
  counts = np.exp(logits)
  return counts/counts.sum(axis=1, keepdims=True)

def d_sigmoid(z):
  return sigmoid(z)*(1-sigmoid(z))

def d_tanh(z):
  t = np.tanh(z)
  return 1 - t**2

def d_relu(z):
    return (z > 0).astype(float)