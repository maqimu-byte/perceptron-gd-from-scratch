import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# PARAMETERS
# -------------------------------------------------

random_training_order = False       # present input in random order
random_initial_weights = False     # start with random weights (not 0's)
print_intermediate_results = False  # print intermediate values in inner loop
lr = 1.0                            # learning rate
epochs = 40                         # num. of epochs (passes through training set)

# -------------------------------------------------
# XOR DATASET
# -------------------------------------------------

X = np.array([[0.0, 0.0],
              [0.0, 1.0],
              [1.0, 0.0],
              [1.0, 1.0]])

# XOR labels in {-1, +1} form
# (0,1) and (1,0) are +1; (0,0) and (1,1) are -1
y = np.array([-1, 1, 1, -1])

# -------------------------------------------------
# PERCEPTRON TRAINING
# -------------------------------------------------

if random_initial_weights:
    w = np.random.randn(2) * 0.1   # small random weights
    b = np.random.randn() * 0.1    # small random bias
else:
    w = np.zeros(2)
    b = 0.0

mistakes_per_epoch = []
w_history = []
b_history = []

for _ in range(epochs):
    if random_training_order:
        indices = np.random.permutation(len(X)) # randomize input order
    else:
        indices = np.arange(len(X)) # use fixed input order
    mistakes = 0
    for i in indices:
        if y[i] * (np.dot(w, X[i]) + b) <= 0:
            w += lr * y[i] * X[i]
            b += lr * y[i]
            mistakes += 1
        if print_intermediate_results:
            print(f"Training Input {i+1}={X[i]}: w={w}, b={b}")
    mistakes_per_epoch.append(mistakes)
    w_history.append(w.copy())
    b_history.append(b)

# -------------------------------------------------
# GRID FOR DECISION BOUNDARY
# -------------------------------------------------

xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 400),
                     np.linspace(-0.5, 1.5, 400))

grid = np.column_stack([xx.ravel(), yy.ravel()])
scores = (grid @ w + b).reshape(xx.shape)

# -------------------------------------------------
# PLOT 1: XOR points + final decision boundary
# -------------------------------------------------

plt.figure()

plt.scatter(X[y==-1, 0], X[y==-1, 1], label="Class -1")
plt.scatter(X[y==1, 0], X[y==1, 1], label="Class +1")

# Decision boundary (w·x + b = 0)
plt.contour(xx, yy, scores, levels=[0], linewidths=2)

plt.xlabel(r"$x_1$")
plt.ylabel(r"$x_2$")
plt.title("Single-Layer Perceptron for XOR (w·x + b = 0)")
plt.legend()
plt.show()

# -------------------------------------------------
# PLOT 2: mistakes per epoch (non-convergence signal)
# -------------------------------------------------

plt.figure()
plt.plot(np.arange(1, epochs+1), mistakes_per_epoch, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Number of updates (mistakes) in epoch")
plt.title("Perceptron on XOR: Updates per Epoch")
plt.show()

# -------------------------------------------------
# PRINT PARAMETERS
# -------------------------------------------------

print("Learned weight vector:", w)
print("Learned bias:", b)