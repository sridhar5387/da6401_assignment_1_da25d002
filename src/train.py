import argparse
import numpy as np
import keras
from ann.neural_network import NeuralNetwork


def parse_arguments():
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

def __main__():
    cli_args = parse_arguments()

    model = NeuralNetwork(cli_args)

    if cli_args.dataset == 'mnist':
        (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data() 

    else:
        (X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

    X_train = X_train.reshape(-1, 28*28).astype('float32') / 255.0
    X_test = X_test.reshape(-1, 28*28).astype('float32') / 255.0
    model.train(X_train, y_train, epochs=cli_args.epochs, batch_size=cli_args.batch_size)
    results = model.evaluate(X_test, y_test)
    print("Performance on test set:")
    print(f"Loss: {results['loss']:.4f}, Accuracy: {results['accuracy']:.4f}, Precision: {results['precision']:.4f}, Recall: {results['recall']:.4f}, F1 score: {results['f1']:.4f}")
    
    if cli_args.model_path is not None:
        weights = model.get_weights()
        np.save(cli_args.model_path, weights)
    pass

if __name__ == "__main__":
    __main__()