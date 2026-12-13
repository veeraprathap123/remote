# Optimization in Machine Learning — SGD, Mini-Batch, Momentum & Adam

![Handwritten-style revision notebook](study-notes.svg)

These are beginner study notes based on our discussion and the available lesson chapter titles, with independently worked examples. The uploaded transcript did not contain the instructor's spoken words.

## 1. First understand the training loop

Model → prediction → loss → gradient → optimizer updates parameters → repeat.

For linear regression, $\hat y=mx+c$ and $J=\frac1N\sum_i(\hat y_i-y_i)^2$. An optimizer minimizes the chosen loss; it is not itself a loss function.

**Two separate decisions:** Which records contribute to the gradient? How should that gradient update the parameters?

## 2. Batch vs stochastic vs mini-batch

Let $B_t$ be the selected batch and $b=|B_t|$.

$$g_t=\frac1b\sum_{i\in B_t}\nabla_\theta \ell_i(\theta_{t-1}),\qquad \theta_t=\theta_{t-1}-\eta g_t$$

| Method | Records per update | Updates per epoch (1,000 records) | Trade-off |
|---|---:|---:|---|
| Full-batch GD | 1000 | 1 | Stable full gradient; potentially expensive |
| Strict SGD | 1 | 1000 | Frequent but noisy updates |
| Mini-batch GD | 100 | 10 | Balances noise, memory and vectorized computation |

An epoch is one pass through the training dataset. An iteration is one update. Shuffling is common before each epoch; a final smaller batch may remain. In practice, the name SGD often includes mini-batch training.

## 3. Work through all three methods manually

Dataset: (1,2), (2,4), (3,6), (4,8). Model: $\hat y=mx$, bias fixed at zero. Start $m=1$; learning rate $\eta=0.05$. Each example has squared loss $\ell_i=(mx_i-y_i)^2$ and gradient $2x_i(mx_i-y_i)$.

### Full-batch (one update)

Initial gradients = [-2,-8,-18,-32]; average = -15. New weight = $1-0.05(-15)=1.75$. Full-dataset MSE = $7.5(1.75-2)^2=0.46875$.

### Strict SGD (four updates)

Use records in the stated order for demonstration, recomputing the gradient with the current weight.

| Record | Old m | Gradient | New m |
|---|---:|---:|---:|
| (1,2) | 1 | -2 | 1.1 |
| (2,4) | 1.1 | -7.2 | 1.46 |
| (3,6) | 1.46 | -9.72 | 1.946 |
| (4,8) | 1.946 | -1.728 | 2.0324 |

### Mini-batch (two updates, size 2)

| Batch | Old m | Individual gradients | Mean gradient | New m |
|---|---:|---|---:|---:|
| First two | 1 | -2, -8 | -5 | 1.25 |
| Last two | 1.25 | -13.5, -24 | -18.75 | 2.1875 |

All three start with the same model and loss (7.5), but their update paths differ. A single epoch is not a fair universal ranking of optimizers: compare validation performance and computational cost.

## 4. Learning rate

$\eta$ controls the step size. Too small: slow progress. Suitable: converges efficiently. Too large: can overshoot, oscillate or diverge. Tune it on validation data. For $J=(\theta-4)^2$, gradient $2(\theta-4)$, starting at 1, learning rate 0.1 gives new theta 1.6 and loss 5.76 instead of 9.

## 5. Momentum

Plain SGD uses the current gradient only. Momentum keeps a running direction:

$$v_t=\beta v_{t-1}+(1-\beta)g_t,\qquad \theta_t=\theta_{t-1}-\eta v_t$$

Here $v_0=0$ and $\beta$ is often 0.9. Some implementations use an unnormalized velocity instead; the learning rate scale differs. This notebook uses the exponentially averaged convention.

Example: gradients -10, -6, +2; beta=0.9. The smoothed gradients are -1, -1.5, -1.15. Despite the third gradient changing sign, the accumulated direction remains negative. This can reduce zigzags, but may overshoot.

## 6. AdaGrad

Accumulates squared gradients independently for each parameter:

$$s_t=s_{t-1}+g_t^2,\qquad \theta_t=\theta_{t-1}-\eta\frac{g_t}{\sqrt{s_t}+\epsilon}$$

Start $s_0=0$. Repeated large gradients shrink effective step sizes; can help sparse features. Accumulation can eventually make steps too small.

## 7. RMSProp (Root Mean Square Propagation)

Uses an exponential average instead of AdaGrad's unbounded sum:

$$s_t=\rho s_{t-1}+(1-\rho)g_t^2,\qquad \theta_t=\theta_{t-1}-\eta\frac{g_t}{\sqrt{s_t}+\epsilon}$$

Example: $s_0=0,\rho=0.9,g_1=4,g_2=2$. Then $s_1=1.6$, $s_2=1.84$. Effective steps adapt independently for each parameter. Epsilon avoids division by zero. Squaring and division are elementwise for parameter vectors.

## 8. Adam (Adaptive Moment Estimation)

Combines an exponential average of gradients (first moment) and squared gradients (second raw moment), with bias correction.

$$a_t=\beta_1 a_{t-1}+(1-\beta_1)g_t$$

$$s_t=\beta_2 s_{t-1}+(1-\beta_2)g_t^2$$

$$\hat a_t=\frac{a_t}{1-\beta_1^t},\qquad \hat s_t=\frac{s_t}{1-\beta_2^t}$$

$$\theta_t=\theta_{t-1}-\eta\frac{\hat a_t}{\sqrt{\hat s_t}+\epsilon}$$

Common starting settings: $\eta=0.001,\beta_1=0.9,\beta_2=0.999,\epsilon=10^{-8}$. These are defaults, not universal optimum settings.

First update example: theta=1, gradient=-4. Then a=-0.4, s=0.016; corrected a=-4, corrected s=16. New theta is approximately 1.001. Adam does not guarantee faster convergence or better generalization.

## 9. Noise, seed and contours

Noisy observations deviate from the underlying relationship; noisy stochastic gradients arise from sampling subsets even when data are accurate. A random seed makes randomized initialization or shuffling reproducible under the same procedure and environment. A contour joins points with equal loss; the negative gradient points toward steepest local descent in Euclidean parameter coordinates. Momentum can be understood as a rolling ball building velocity.

## 10. Decision tree

```mermaid
flowchart TD
 A[Choose training batch size] --> B[Full batch]
 A --> C[One record]
 A --> D[Mini-batch]
 B --> E[Choose parameter update rule]
 C --> E
 D --> E
 E --> F[Plain gradient descent]
 E --> G[Momentum: smooth direction]
 E --> H[AdaGrad: accumulated squares]
 E --> I[RMSProp: recent squares]
 E --> J[Adam: both moment estimates]
 F --> K[Train and validate]
 G --> K
 H --> K
 I --> K
 J --> K
```

**Do we run SGD, Momentum, RMSProp, then Adam? No.** Learn them in that order, but choose an optimizer for training. Mini-batch + MSE + Adam is a valid configuration. Optimizer comparisons should use the same validation split, metrics and comparable tuning budget.

## 11. NumPy practice — same data, different batch sizes

```python
import numpy as np

x = np.array([1., 2., 3., 4.])
y = 2 * x

for batch_size in [4, 1, 2]:
    m = 1.
    eta = 0.05
    for start in range(0, len(x), batch_size):
        xb = x[start:start + batch_size]
        yb = y[start:start + batch_size]
        g = 2 * np.mean(xb * (m * xb - yb))
        m -= eta * g
    print(batch_size, m, np.mean((m * x - y)**2))
# 4: m=1.75; 1: m=2.0324; 2: m=2.1875
```

## 12. Practice questions

1. 1,000 records, batch size 50: how many updates per epoch?
2. Is Adam a loss function?
3. Can we use mini-batches with Adam?
4. Why can strict SGD zigzag?
5. Which method smooths previous gradients?
6. Why can AdaGrad slow down?
7. What does RMSProp average?
8. What two estimates does Adam use?
9. Does a positive gradient increase a parameter in plain GD?
10. Must we run all optimizers in order?

Answers: 1. 20. 2. No. 3. Yes. 4. Sample gradients vary. 5. Momentum. 6. Squared-gradient accumulator grows. 7. Recent squared gradients. 8. Gradients and squared gradients (with bias correction). 9. No, subtract a positive gradient. 10. No; learn in sequence, select an update rule in practice.

**Learning sequence:** Full-batch → strict SGD → mini-batch → learning rate → Momentum → AdaGrad → RMSProp → Adam.
