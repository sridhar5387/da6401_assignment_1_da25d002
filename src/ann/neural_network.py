"""
Main Neural Network Model class
Handles forward and backward propagation loops
"""
import numpy as np
from . import activations
from .objective_functions import cross_entropy
from .neural_layer import NeuralLayer

class NeuralNetwork:
    """
    Main model class that orchestrates the neural network training and inference.
    """

    def __init__(self, cli_args):
        self.n_input = 784
        self.n_output = 10
        self.num_layers = cli_args.num_layers
        self.weight_init = cli_args.weight_init

        if len(cli_args.hidden_size) == 1:
            self.n_hidden = [cli_args.hidden_size[0]] * self.num_layers
        elif len(cli_args.hidden_size) == self.num_layers:
            self.n_hidden = cli_args.hidden_size
        else:
            raise ValueError("hidden_size must be either a single integer or a list of integers with length equal to num_layers")

        self.layers = [NeuralLayer(self.n_input, self.n_hidden[0], initialization=self.weight_init)]
        for i in range(self.num_layers-1):
            self.layers.append(NeuralLayer(self.n_hidden[i], self.n_hidden[i+1], initialization=self.weight_init))
        self.layers.append(NeuralLayer(self.n_hidden[-1], self.n_output, initialization=self.weight_init))

        if cli_args.activation == 'relu':
            self.activation = activations.relu
            self.d_activation = activations.d_relu

        elif cli_args.activation == 'sigmoid':
            self.activation = activations.sigmoid
            self.d_activation = activations.d_sigmoid

        elif cli_args.activation == 'tanh':
            self.activation = activations.tanh
            self.d_activation = activations.d_tanh

        else:
            raise ValueError("Unsupported activation function")
        
        self.loss = cli_args.loss
        self.optimizer = cli_args.optimizer
        self.lr = cli_args.learning_rate

        

    def forward(self, X):
        """
        Forward propagation through all layers.
        Returns logits (no softmax applied)
        X is shape (b, D_in) and output is shape (b, D_out).
        b is batch size, D_in is input dimension, D_out is output dimension.
        """

        if self.optimizer == 'nag':
            for layer in self.layers:
                if not hasattr(layer, 'v_W'):
                    layer.v_W = np.zeros_like(layer.W)
                    layer.v_b = np.zeros_like(layer.b)
                layer.W -= 0.9 * layer.v_W
                layer.b -= 0.9 * layer.v_b

        self.z = []
        self.a = []
        self.a.append(X)
        for layer in self.layers[:-1]:
            X = layer(X)
            self.z.append(X)
            X = self.activation(X)
            self.a.append(X)
        return self.layers[-1](X)

    def backward(self, y_true, y_pred):
        """
        Backward propagation to compute gradients.
        Returns two numpy arrays: grad_Ws, grad_bs.
        - `grad_Ws[0]` is gradient for the last (output) layer weights,
          `grad_bs[0]` is gradient for the last layer biases, and so on.
        """

        grad_W_list = []
        grad_b_list = []

        # Backprop through layers in reverse; collect grads so that index 0 = last layer
        n = len(y_true)
        if self.loss == 'cross_entropy':
            dlogits = activations.softmax(y_pred)/n
            dlogits[np.arange(n), y_true] -= 1/n

        if self.loss == 'mse':
            probs = activations.softmax(y_pred)
            one_hot_labels = np.zeros_like(probs)
            one_hot_labels[np.arange(n), y_true] = 1
            dlogits = 2 * (probs - one_hot_labels) / n

        grad_W_list.append((self.a[-1].T) @ dlogits)
        grad_b_list.append(dlogits.sum(axis=0))

        delta = dlogits
        for i in range(self.num_layers):

          W_next = self.layers[self.num_layers-i].W
          z_l = self.z[self.num_layers-1-i]
          a_l = self.a[self.num_layers-1-i]

          delta = (delta @ W_next.T) * self.d_activation(z_l)
          grad_W_list.append((a_l.T) @ delta)
          grad_b_list.append(delta.sum(axis=0))

        # create explicit object arrays to avoid numpy trying to broadcast shapes
        self.grad_W = np.empty(len(grad_W_list), dtype=object)
        self.grad_b = np.empty(len(grad_b_list), dtype=object)
        for i, (gw, gb) in enumerate(zip(grad_W_list, grad_b_list)):
            self.grad_W[i] = gw
            self.grad_b[i] = gb

        return self.grad_W, self.grad_b

    def update_weights(self):
        if self.optimizer == 'sgd':
            for (i, layer) in enumerate(self.layers[::-1]):
                layer.W -= self.lr * self.grad_W[i]
                layer.b -= self.lr * self.grad_b[i]
        
        if self.optimizer == 'momentum':
            for (i, layer) in enumerate(self.layers[::-1]):
                if not hasattr(layer, 'v_W'):
                    layer.v_W = np.zeros_like(layer.W)
                    layer.v_b = np.zeros_like(layer.b)
                layer.v_W = 0.9 * layer.v_W + self.lr * self.grad_W[i]
                layer.v_b = 0.9 * layer.v_b + self.lr * self.grad_b[i]
                layer.W -= layer.v_W
                layer.b -= layer.v_b

        if self.optimizer == 'nag':
            for (i, layer) in enumerate(self.layers[::-1]):
                layer.v_W = 0.9 * layer.v_W + self.lr * self.grad_W[i]
                layer.v_b = 0.9 * layer.v_b + self.lr * self.grad_b[i]
                layer.W -= layer.v_W
                layer.b -= layer.v_b

        if self.optimizer == 'rmsprop':
            for (i, layer) in enumerate(self.layers[::-1]):
                if not hasattr(layer, 's_W'):
                    layer.s_W = np.zeros_like(layer.W)
                    layer.s_b = np.zeros_like(layer.b)
                layer.s_W = 0.9 * layer.s_W + 0.1 * (self.grad_W[i] ** 2)
                layer.s_b = 0.9 * layer.s_b + 0.1 * (self.grad_b[i] ** 2)
                layer.W -= self.lr * self.grad_W[i] / (np.sqrt(layer.s_W) + 1e-8)
                layer.b -= self.lr * self.grad_b[i] / (np.sqrt(layer.s_b) + 1e-8)

    def train(self, X_train, y_train, epochs=1, batch_size=32, X_test=None, y_test=None, wandb_run=None):
        for epoch in range(epochs):
            for i in range(0, len(X_train), batch_size):
                X_batch = X_train[i:i+batch_size]
                y_batch = y_train[i:i+batch_size]

                logits = self.forward(X_batch)
                self.backward(y_batch, logits)
                self.update_weights()

            train_metrics = self.evaluate(X_train, y_train)

            if X_test is not None and y_test is not None:
                test_metrics = self.evaluate(X_test, y_test)
                print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_metrics["loss"]:.4f}, Train F1 Score: {train_metrics["f1"]:.4f}, Test Loss: {test_metrics["loss"]:.4f}, Test F1 Score: {test_metrics["f1"]:.4f}')
            else:
                print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_metrics["loss"]:.4f}, Train F1 Score: {train_metrics["f1"]:.4f}')
            
            if wandb_run is not None:  
                wandb_run.log({'epoch': epoch+1, 'train_loss': train_metrics['loss'], 'train_accuracy': train_metrics['accuracy'], 'train_f1': train_metrics['f1'], 
                               'test_loss': test_metrics['loss'], 'test_accuracy': test_metrics['accuracy'], 'test_f1': test_metrics['f1'], 'grad_norm': np.linalg.norm(self.grad_W[-1])}) 

        if wandb_run is not None:
            final_metrics = self.evaluate(X_test, y_test)
            wandb_run.log({'final_test_accuracy': final_metrics['accuracy'], 'final_test_f1': final_metrics['f1']})  
                    
    def evaluate(self, X, y):
        logits = self.forward(X)
        loss = cross_entropy(logits, y)
        y_pred = logits.argmax(axis=1) 
        accuracy = np.count_nonzero(y_pred == y) / len(y)

        precision_scores = np.zeros(self.n_output)  
        recall_scores = np.zeros(self.n_output)
        f1_scores = np.zeros(self.n_output)
        for i in range(self.n_output):
            tp_i = np.count_nonzero((y_pred == i) & (y == i))
            pred_i = np.count_nonzero(y_pred == i)
            true_i = np.count_nonzero(y == i)

            precision_scores[i] = tp_i / pred_i if pred_i > 0 else 0.0
            recall_scores[i] = tp_i / true_i if true_i > 0 else 0.0

            p = precision_scores[i]
            r = recall_scores[i]
            f1_scores[i] = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        return {'loss':loss, 'accuracy':accuracy, 'precision':np.mean(precision_scores), 'recall':np.mean(recall_scores), 'f1':np.mean(f1_scores)}

    def get_weights(self):
        d = {}
        for i, layer in enumerate(self.layers):
            d[f"W{i}"] = layer.W.copy()
            d[f"b{i}"] = layer.b.copy()
        return d

    def set_weights(self, weight_dict):
        for i, layer in enumerate(self.layers):
            w_key = f"W{i}"
            b_key = f"b{i}"
            if w_key in weight_dict:
                layer.W = weight_dict[w_key].copy()
            if b_key in weight_dict:
                layer.b = weight_dict[b_key].copy()

