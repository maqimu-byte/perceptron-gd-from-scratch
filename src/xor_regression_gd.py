import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# PARAMETERS
# -------------------------------------------------

random_training_order = False       # present input in random order
random_initial_weights = False      # start with random weights (not 0's)
print_intermediate_results = False  # print intermediate values in the inner loop
lr = 0.2                            # learning rate
epochs = 40                         # epochs, or passes through the training set

# -------------------------------------------------
# XOR DATASET (same X as perceptron), labels in {0,1}
# -------------------------------------------------

X = np.array([[0.0, 0.0],
              [0.0, 1.0],
              [1.0, 0.0],
              [1.0, 1.0]])

y = np.array([0.0, 1.0, 1.0, 0.0])

# -------------------------------------------------
# LINEAR REGRESSION TRAINING VIA (STOCHASTIC) GRADIENT DESCENT
#
# Model:     y_hat = w·x + b
# Loss:      L = (y_hat - y)^2
#
# Gradient:
#   dL/dw = 2 (y_hat - y) x
#   dL/db = 2 (y_hat - y)
# Update:
#   w <- w - lr * dL/dw
#   b <- b - lr * dL/db
# -------------------------------------------------

if random_initial_weights:
    w = np.random.randn(2) * 0.1   # small random weights
    b = np.random.randn() * 0.1    # small random bias
else:
    w = np.zeros(2)
    b = 0.0

w_history = []
b_history = []
loss_per_epoch = []

for _ in range(epochs):
    if random_training_order:
        indices = np.random.permutation(len(X)) # randomize input order
    else:
        indices = np.arange(len(X)) # use fixed input order
    for i in indices:
        y_hat = np.dot(w, X[i]) + b
        err = y_hat - y[i]
        w -= lr * 2.0 * err * X[i]
        b -= lr * 2.0 * err
        if print_intermediate_results:
            print(f"Training Input {i+1}={X[i]}: w={w}, b={b}")
    w_history.append(w.copy())
    b_history.append(b)
    # Compute total squared loss over the full dataset
    y_hat_all = X @ w + b
    loss = np.sum((y_hat_all - y)**2)
    loss_per_epoch.append(loss)

# -------------------------------------------------
# GRID FOR PREDICTION CONTOURS
# -------------------------------------------------

xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 400),
                     np.linspace(-0.5, 1.5, 400))

grid = np.column_stack([xx.ravel(), yy.ravel()])
yhat_grid = (grid @ w + b).reshape(xx.shape)

# -------------------------------------------------
# PLOT
# -------------------------------------------------

plt.figure()

plt.scatter(X[y==0, 0], X[y==0, 1], label="Class 0 (y=0)")
plt.scatter(X[y==1, 0], X[y==1, 1], label="Class 1 (y=1)")

# Threshold contour y_hat = 0.5 (if you want to view it as a naive classifier)
plt.contour(xx, yy, yhat_grid, levels=[0.5], linewidths=2)

# Optional reference contours at 0 and 1
plt.contour(xx, yy, yhat_grid, levels=[0.0, 1.0], linewidths=1, linestyles="--")

plt.xlabel(r"$x_1$")
plt.ylabel(r"$x_2$")
plt.title("Linear Regression on XOR via SGD (ŷ = w·x + b)")
plt.legend()
plt.show()

#-- Plot Loss
plt.figure()
plt.plot(np.arange(1, epochs+1), loss_per_epoch)
plt.xlabel("Epoch")
plt.ylabel("Total Squared Loss")
plt.title("Regression on XOR: Training Loss per Epoch")
plt.show()

# -------------------------------------------------
# PRINT PARAMETERS + PREDICTIONS AT DATA POINTS
# -------------------------------------------------

print("Learned weight vector:", w)
print("Learned bias:", b)

y_hat_all = X @ w + b
loss = np.sum((y_hat_all - y)**2)
print("Final total squared loss:", loss)

y_pred_points = X @ w + b
print("\nPredictions at the four XOR inputs (in the same order as X):")
for x_i, y_i, yhat_i in zip(X, y, y_pred_points):
    print(f"x={x_i}, y={y_i:.0f}, y_hat={yhat_i:.6f}")