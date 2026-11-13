# Perceptron and Gradient Descent from Scratch (NumPy)

Implements two of the simplest learning algorithms by hand, without ML libraries (built on instructor-provided starter code), and uses the classic **OR vs. XOR** problem to show what a linear model can and cannot learn.

| Script | What it does |
|---|---|
| [`src/or_perceptron.py`](src/or_perceptron.py) | Single-layer perceptron (labels in {-1, +1}) trained on OR; plots the decision boundary and updates per epoch |
| [`src/xor_perceptron.py`](src/xor_perceptron.py) | The same perceptron on XOR. It never converges, because XOR is not linearly separable |
| [`src/or_regression_gd.py`](src/or_regression_gd.py) | Linear regression on OR trained with stochastic gradient descent on squared loss |
| [`src/xor_regression_gd.py`](src/xor_regression_gd.py) | The same on XOR; the best linear fit cannot separate the classes |

## Results

| | OR (linearly separable) | XOR (not linearly separable) |
|---|---|---|
| Perceptron: final boundary | ![](images/or_perceptron_boundary.png) | ![](images/xor_perceptron_boundary.png) |
| Perceptron: mistakes per epoch | ![](images/or_perceptron_curve.png) | ![](images/xor_perceptron_curve.png) |
| SGD linear regression: fit | ![](images/or_regression_boundary.png) | ![](images/xor_regression_boundary.png) |
| SGD linear regression: loss per epoch | ![](images/or_regression_curve.png) | ![](images/xor_regression_curve.png) |

**Takeaways**
- **OR:** the perceptron stops making mistakes after a few epochs and finds a separating line, as the perceptron convergence theorem predicts for linearly separable data.
- **XOR:** the perceptron makes 4 mistakes in every epoch, and with zero initial weights the updates cancel out and the weights return to zero each epoch, so no boundary exists. Gradient descent on squared loss converges to a stable but useless compromise: total loss stays at about 1.67, against about 0.42 on OR.
- Solving XOR needs non-linearity, such as a hidden layer or a feature like x₁·x₂. That is the motivation for multi-layer networks.

## Run it

```bash
pip install -r requirements.txt
python src/or_perceptron.py
```

Each script has switches at the top (random training order, random initial weights, learning rate, epochs, verbose output) for experimenting.

---
*Coursework for MAI102 Mathematics for AI, Master of AI, Seneca Polytechnic (Fall 2026). Starter code provided by the course instructor; adapted for the OR/XOR experiments, run and analyzed by Qianmeng (Laura) Ma.*
