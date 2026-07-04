import numpy as np
import matplotlib.pyplot as plot
from sys import argv

# Linear Regression with Gradient Descent
# Data used: https://www.kaggle.com/datasets/andonians/random-linear-regression

def train(epochs=20, plot_graphs="00"):
    X = np.loadtxt("train.csv", delimiter=',', skiprows=1, usecols=0)
    Y = np.loadtxt("train.csv", delimiter=',', skiprows=1, usecols=1, dtype=np.float64)

    w = 0
    b = 0
    lr = 0.0001

    losses = []

    for _ in range(epochs):
        predictions = w * X + b
        errors = predictions - Y
        loss = (errors ** 2).mean()
        losses.append(loss)
        dLdw = (X * errors).mean()
        dLdb = errors.mean()
        w -= lr * dLdw
        b -= lr * dLdb


    if plot_graphs[0] == '1':
        plot.figure()
        plot.title('loss graph')
        plot.xlabel('epoch')
        plot.ylabel('loss')
        plot.plot(losses)

    if plot_graphs[1] == '1':
        plot.figure()
        plot.title('LOBF')
        plot.xlabel('x')
        plot.ylabel('y')
        plot.scatter(X, Y)
        plot.plot(X, b + w * X)

    plot.show()

    predictions = b + w * X
    errors = predictions - Y

    mse = (errors ** 2).mean()
    square_error_sum = np.sum((Y - predictions) ** 2)
    mean = np.mean(Y)
    square_mean_sum = np.sum((Y - mean) ** 2)

    r_squared = 1 - square_error_sum / square_mean_sum

    print(f"Training MSE: {mse}")
    print(f"Training R^2: {r_squared}")
    print()

    return (b, w)


def test(b, w):
    X = np.loadtxt("test.csv", delimiter=',', usecols=0, skiprows=1)
    Y = np.loadtxt("test.csv", delimiter=',', usecols=1, skiprows=1)

    predictions = b + w * X
    errors = predictions - Y

    mse = (errors ** 2).mean()
    square_error_sum = np.sum((Y - predictions) ** 2)
    mean = np.mean(Y)
    square_mean_sum = np.sum((Y - mean) ** 2)

    r_squared = 1 - square_error_sum / square_mean_sum

    print(f"Testing MSE: {mse}")
    print(f"Testing R^2: {r_squared}")
    print()


def main():
    b = 0
    w = 0

    b, w = train(epochs=int(argv[2]), plot_graphs=argv[1])
    test(b, w)

if __name__ == "__main__":
    main()