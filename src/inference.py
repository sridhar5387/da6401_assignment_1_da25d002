"""
Inference Script
Evaluate trained models on test sets
"""
import numpy as np
import argparse
import keras
from ann.neural_network import NeuralNetwork

def parse_arguments():
    """
    Parse command-line arguments for inference.
    
    TODO: Implement argparse with:
    - model_path: Path to saved model weights(do not give absolute path, rather provide relative path)
    - dataset: Dataset to evaluate on
    - batch_size: Batch size for inference
    - hidden_layers: List of hidden layer sizes
    - num_neurons: Number of neurons in hidden layers
    - activation: Activation function ('relu', 'sigmoid', 'tanh')
    """

    parser = argparse.ArgumentParser(description='Run inference on test set')
    parser = argparse.ArgumentParser(description='Train a neural network')
    parser.add_argument('-d', '--dataset', metavar='', choices=['mnist', 'fashion_mnist'], default='mnist')
    parser.add_argument('-e', '--epochs', type=int, metavar='', default=5)
    parser.add_argument('-b', '--batch_size', type=int, metavar='', default=64)
    parser.add_argument('-l', '--loss', metavar='', choices=['cross_entropy', 'mean_squared_error'], default='cross_entropy')
    parser.add_argument('-o', '--optimizer', metavar='', choices = ['sgd', 'momentum', 'nag', 'rmsprop'], default='rmsprop')
    parser.add_argument('-lr', '--learning_rate', type=float, metavar='', default=0.001)
    parser.add_argument('-wd', '--weight_decay', type=float, metavar='', default=0.0)
    parser.add_argument('-nhl', '--num_layers', type=int, metavar='', default=3)
    parser.add_argument('-sz', '--hidden_size', type=int, nargs='+', metavar='', default=[256])
    parser.add_argument('-a', '--activation', metavar='', choices=['relu', 'sigmoid', 'tanh'], default='relu')
    parser.add_argument('-w_i', '--weight_init', type=str, metavar='', choices=['zeros', 'random', 'xavier'], default='xavier')
    parser.add_argument('-w_p', '--wandb_project', type=str, metavar='', default=None)
    parser.add_argument('-m', '--model_path', type=str, metavar='', default=None)
    return parser.parse_args()


def load_model(model_path):
    """
    Load trained model from disk.
    """
    weights = np.load(model_path, allow_pickle=True).item()
    return weights


def main():
    """
    Main inference function.
    """
    cli_args = parse_arguments()
    model = NeuralNetwork(cli_args)
    weights = load_model(cli_args.model_path)
    model.set_weights(weights)

    if cli_args.dataset == 'mnist':
        _, (X_test, y_test) = keras.datasets.mnist.load_data() 
    else:
        _, (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

    X_test = X_test.reshape(-1, 28*28).astype('float32') / 255.0
    results = model.evaluate(X_test, y_test)

    print("Evaluation complete!")
    #print(f"Logits: {results['logits']}")
    print(f"Loss: {results['loss']}, Accuracy: {results['accuracy']}, Precision: {results['precision']}, Recall: {results['recall']}, F1 score: {results['f1']} ")
    return results

if __name__ == '__main__':
    main()