# Linear Regression, MSE & Gradient Descent

Beginner's notebook — from prediction to learning.

![Handwritten-style notebook](study-notes.svg)

## 1. Linear regression — make predictions

A simple linear regression model predicts a numerical output:

$$\hat y=mx+c$$

- $x$: input; $y$: actual output; $\hat y$: predicted output.
- $m$: weight or slope; $c$: bias or intercept.
- $\theta$ (theta): general notation for a trainable parameter or collection of parameters.

Example dataset:

| x | Actual y | Prediction at m=1, c=0 | Error |
|---:|---:|---:|---:|
| 1 | 2 | 1 | 1 |
| 2 | 4 | 2 | 2 |
| 3 | 6 | 3 | 3 |

The model does not initially know that $y=2x$. We want to learn $m=2,c=0$.

## 2. MSE — measure mistakes

$$L=\frac1n\sum_{i=1}^n(y_i-\hat y_i)^2$$

For the dataset above, keep $c=0$ for simplicity:

| Weight m | Predictions | MSE calculation | Loss |
|---:|---|---|---:|
| 1 | 1, 2, 3 | (1+4+9)/3 | 4.6667 |
| 1.5 | 1.5, 3, 4.5 | (0.25+1+2.25)/3 | 1.1667 |
| 2 | 2, 4, 6 | (0+0+0)/3 | 0 |

These are manually selected weights to demonstrate the objective, not actual gradient descent steps.

## 3. Gradient descent — learn the parameters

**Question:** How does the model know whether to increase or decrease the weight?

The derivative is the slope of the **loss curve**, not the slope of the regression line. It tells us how changing the parameter affects loss locally.

- Negative derivative: increase the parameter.
- Positive derivative: decrease the parameter.
- Zero derivative: no update at that point (not always a minimum in general).

The instructor's formula from the screenshot:

$$\boxed{\theta_{n+1}=\theta_n-\eta\frac{\partial L}{\partial\theta}}$$

| Symbol | Meaning |
|---|---|
| $\theta_n$ | Current parameter |
| $\theta_{n+1}$ | Updated parameter |
| $\eta$ (eta) | Learning rate |
| $L$ | Loss function |
| $\partial L/\partial\theta$ | Derivative of loss with respect to the parameter |

For multiple parameters, use the gradient vector $\nabla_\theta L$. The subtraction moves in the opposite direction of the gradient. A suitable learning rate is required for loss to decrease.

**In words:** New weight = old weight − learning rate × gradient.

## 4. Example from our discussion: a simple loss curve

Let $L=(\theta-4)^2$, starting $\theta_0=1$ and learning rate $\eta=0.1$.

1. Initial loss: $(1-4)^2=9$.
2. Differentiate by the chain rule: $dL/d\theta=2(\theta-4)$.
3. At $\theta=1$, derivative = $2(1-4)=-6$.
4. Update: $\theta_1=1-0.1(-6)=1.6$.
5. New loss: $(1.6-4)^2=5.76$.

| Iteration | Old theta | Gradient | New theta | New loss |
|---:|---:|---:|---:|---:|
| 1 | 1 | -6 | 1.6 | 5.76 |
| 2 | 1.6 | -4.8 | 2.08 | 3.6864 |
| 3 | 2.08 | -3.84 | 2.464 | 2.359296 |
| 4 | 2.464 | -3.072 | 2.7712 | 1.50994944 |

Eventually theta approaches 4 and loss approaches zero.

## 5. Actual linear regression gradient descent — one training example

Training pair: $x=2,y=8$. Keep bias zero. Start $m=1$ and choose learning rate 0.1.

$$\hat y=2m,\quad L=(8-2m)^2$$

To see where the derivative comes from, let $u=8-2m$. Then $L=u^2$.

$$\frac{dL}{dm}=\frac{dL}{du}\frac{du}{dm}=2u(-2)=-4(8-2m)=8(m-4)$$

At $m=1$:
- Prediction = 2; loss = 36.
- Gradient = $8(1-4)=-24$.
- New weight = $1-0.1(-24)=3.4$.
- New prediction = $2(3.4)=6.8$.
- New loss = $(8-6.8)^2=1.44$.

| Iteration | m | Prediction | Loss |
|---:|---:|---:|---:|
| 0 | 1 | 2 | 36 |
| 1 | 3.4 | 6.8 | 1.44 |
| 2 | 3.88 | 7.76 | 0.0576 |
| 3 | 3.976 | 7.952 | 0.002304 |

The model is learning; these are actual gradient descent updates, not guesses.

## 6. Partial derivatives: learn both m and c

For $L=\frac1n\sum_i[y_i-(mx_i+c)]^2$:

$$\frac{\partial L}{\partial m}=-\frac2n\sum_i x_i(y_i-\hat y_i)$$

$$\frac{\partial L}{\partial c}=-\frac2n\sum_i (y_i-\hat y_i)$$

Hold $c$ constant when differentiating with respect to $m$, and hold $m$ constant when differentiating with respect to $c$.

Update both using the gradients calculated at the same old parameter values:

$$m_{\text{new}}=m-\eta\frac{\partial L}{\partial m}$$

$$c_{\text{new}}=c-\eta\frac{\partial L}{\partial c}$$

## 7. Training flow

```mermaid
flowchart TD
 A[Initialize m and c] --> B[Predict y hat = mx + c]
 B --> C[Calculate MSE loss]
 C --> D[Calculate gradients for m and c]
 D --> E[Update both parameters]
 E --> F{Converged or iteration limit reached?}
 F -->|No| B
 F -->|Yes| G[Evaluate model on unseen data]
```

## 8. Python practice

```python
import numpy as np

x = np.array([1., 2., 3.])
y = np.array([2., 4., 6.])
m, c = 1., 0.
eta = 0.05

for epoch in range(1000):
    prediction = m * x + c
    error = prediction - y
    loss = np.mean(error ** 2)
    dm = 2 * np.mean(x * error)
    dc = 2 * np.mean(error)
    m -= eta * dm
    c -= eta * dc

print(m, c)  # approximately 2 and 0
print(np.mean((m * x + c - y) ** 2))
```

## 9. Your questions — quick revision

| Question | Answer |
|---|---|
| Why gradient descent? | To automatically improve parameters and reduce loss. |
| Why derivative? | To identify the local direction and rate of change of loss. |
| Why subtract the derivative? | The gradient points toward increasing loss; subtract to move opposite it. |
| What is theta? | A general name for a parameter such as m or c. |
| What is eta? | Learning rate, controlling update size. |
| How does this relate to MSE? | MSE defines what to minimize; gradient descent minimizes it. |
| If m=2 gives loss 16 and m=3 gives loss 4 in our single-example table, which direction? | Increase m (toward 4). |

Practice: For the toy loss $L=(\theta-4)^2$, if theta=6 and eta=0.1, calculate the gradient, new theta and new loss.

Answer: gradient=4, new theta=5.6, new loss=2.56.

**Remember:** Linear regression predicts. MSE measures mistakes. Derivatives guide updates. Gradient descent improves the model.
