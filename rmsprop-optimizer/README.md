# RMSProp — Root Mean Square Propagation

![Handwritten-style study notebook](study-notes.svg)

These notes cover our RMSProp discussion, numerical calculation, and the questions about decay rate, epsilon and learning rate. For the preceding derivative and vanilla gradient descent lessons, see [Vanilla Gradient Descent](../vanilla-gradient-descent/README.md).

## 1. Why RMSProp?

Plain gradient descent updates a weight using the current gradient:

$$m_{\text{new}}=m_{\text{old}}-\eta g$$

At learning rate 0.1, gradients of 2, 10 and 100 give update magnitudes 0.2, 1 and 10. Large updates may overshoot; excessively small updates can make learning slow.

RMSProp adapts the effective step size of each parameter using an exponential moving average of its squared gradients. It is an optimizer, not a loss function. The prediction, loss and derivative calculations do not change.

## 2. Two formulas

$$s_t=\beta s_{t-1}+(1-\beta)g_t^2$$

$$m_t=m_{t-1}-\frac{\eta g_t}{\sqrt{s_t}+\epsilon}$$

| Symbol | Meaning | Who provides it? |
|---|---|---|
| $m$ | Trainable weight | Initialized, then updated during training |
| $g_t$ | Current derivative of loss | Calculated at the current weight |
| $s_t$ | Exponentially averaged squared gradients | Calculated by RMSProp |
| $\eta$ | Base learning rate | Developer or framework |
| $\beta$ | Decay coefficient | Developer or framework |
| $\epsilon$ | Numerical stability constant | Developer or framework |

We initialize $s_0=0$. The square root converts squared-gradient units back to gradient units. Squaring removes the sign from the accumulator; the numerator retains the gradient sign and therefore determines update direction. For multiple weights and biases, RMSProp maintains a separate accumulator per parameter.

Some RMSProp implementations put epsilon inside the square root instead. These notes use the outside-square-root convention.

## 3. Complete worked example

Data: $x=2,y=8$. Model $\hat y=mx$; bias fixed at zero. Initialize $m=1,s_0=0,\eta=0.1,\beta=0.9,\epsilon=10^{-8}$. The learning rate 0.1 is for manual illustration, not a general recommendation.

**Step 1 — Prediction:** $\hat y=1\times 2=2$.

**Step 2 — Loss:** $L=(8-2)^2=36$.

**Step 3 — Gradient:** Keep m symbolic until differentiating.

$$L=(8-2m)^2$$

$$g=\frac{dL}{dm}=2(8-2m)(-2)=-4(8-2m)$$

At $m=1$, $g=-24$.

**Step 4 — Squared-gradient average:**

$$s_1=0.9(0)+0.1(-24)^2=57.6$$

**Step 5 — Square root:** $\sqrt{57.6}\approx7.589466$.

**Step 6 — Update:**

$$m_1=1-\frac{0.1(-24)}{\sqrt{57.6}+10^{-8}}\approx1.316228$$

**Step 7 — New prediction and loss:**

$$\hat y\approx2.632456,\quad L\approx28.810534$$

## 4. Repeat the update

The next iteration uses the updated weight AND the stored accumulator. Recalculate the gradient at the new weight; do not reuse the old gradient.

At iteration 2, $g_2=8(1.316228-4)\approx-21.470178$.

$$s_2=0.9(57.6)+0.1(-21.470178)^2\approx97.936854$$

$$m_2=1.316228-\frac{0.1(-21.470178)}{\sqrt{97.936854}+10^{-8}}\approx1.533179$$

New loss $\approx24.3408$. The detailed values below use unrounded state between updates.

| Update | Starting weight | Gradient | New accumulator | Updated weight | New loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.000000 | -24.000000 | 57.600000 | 1.316228 | 28.810534 |
| 2 | 1.316228 | -21.470178 | 97.936854 | 1.533179 | 24.340819 |
| 3 | 1.533179 | -19.734566 | 127.088479 | 1.708234 | 21.008762 |
| 4 | 1.708234 | -18.334126 | 147.993650 | 1.858943 | 18.336500 |
| 5 | 1.858943 | -17.128456 | 162.532684 | 1.993296 | 16.107441 |

## 5. Compare with vanilla gradient descent

Same starting weight, gradient and base learning rate:

| | Vanilla GD | RMSProp |
|---|---:|---:|
| Gradient | -24 | -24 |
| Base learning rate | 0.1 | 0.1 |
| Gradient denominator | 1 | 7.589466 |
| Update magnitude | 2.4 | 0.316228 |
| New weight | 3.4 | 1.316228 |
| New loss | 1.44 | 28.810534 |

For this particular example, vanilla gradient descent reduces loss more in the first step. RMSProp does not guarantee smaller updates, faster convergence or better validation performance. Its advantage is adapting to differing gradient scales and changing conditions.

## 6. Who chooses beta? Why 0.9?

Beta is a hyperparameter, not a model weight. Developers may use framework defaults or tune it based on validation results.

| Beta | Previous accumulator | Current squared gradient |
|---:|---:|---:|
| 0.5 | 50% | 50% |
| 0.8 | 80% | 20% |
| 0.9 | 90% | 10% |
| 0.99 | 99% | 1% |

Larger beta preserves history longer and reacts more slowly. Smaller beta reacts more rapidly to new gradient magnitudes. The previous accumulator is itself a summary of earlier squared gradients, not just the previous gradient.

Example: suppose previous accumulator = 100 and current gradient = 20, so current squared gradient = 400.
- Beta 0.9: new accumulator = 90 + 40 = 130.
- Beta 0.5: new accumulator = 50 + 200 = 250.
- Beta 0.99: new accumulator = 99 + 4 = 103.

## 7. Who chooses epsilon? Why do we need it?

Epsilon is another hyperparameter. A common value is $\epsilon=10^{-8}=0.00000001$.

If both gradient and accumulator are zero, without epsilon the update involves 0/0, which is undefined. With epsilon, $0/(0+10^{-8})=0$, so the parameter remains unchanged. It also helps numerical stability when the denominator is very small.

Epsilon is not the learning rate. It normally stays at a sensible framework default unless there is a numerical reason to change it. Defaults differ between implementations and numerical precisions.

## 8. Learning rate and hyperparameter choices

Common starting configuration: learning rate 0.001, beta 0.9, epsilon 1e-8. These are illustrative starting values; tune learning rate and possibly decay using validation results. The model does not ordinarily learn these hyperparameters.

Effective learning rate for a parameter at step t:

$$\eta_{\text{effective},t}=\frac{\eta}{\sqrt{s_t}+\epsilon}$$

For the first worked update it is about 0.013176. The base learning rate is still 0.1.

## 9. Python implementation from scratch

```python
import math

x, y = 2.0, 8.0
m, s = 1.0, 0.0
eta, beta, eps = 0.1, 0.9, 1e-8

for step in range(1, 6):
    prediction = m * x
    g = 2 * x * (prediction - y)
    s = beta * s + (1 - beta) * g ** 2
    m -= eta * g / (math.sqrt(s) + eps)
    loss = (y - m * x) ** 2
    print(step, m, g, s, loss)
```

PyTorch configuration example (model must already exist):

```python
import torch

optimizer = torch.optim.RMSprop(
    model.parameters(), lr=0.001, alpha=0.9, eps=1e-8
)
# alpha is the decay coefficient called beta in these notes.
```

## 10. Training flow

```mermaid
flowchart TD
 A[Initialize weights and zero accumulators] --> B[Predict using selected training batch]
 B --> C[Calculate loss and gradient]
 C --> D[Update moving average of squared gradients]
 D --> E[Take square root and add epsilon]
 E --> F[Scale gradient and update weights]
 F --> G{Training finished?}
 G -->|No| B
 G -->|Yes| H[Evaluate validation performance]
```

## 11. Quick revision

- Vanilla GD: current gradient only.
- Momentum: smooth gradient direction using previous gradients.
- AdaGrad: sum of squared gradients.
- RMSProp: exponential moving average of squared gradients.
- Adam: first and second moment estimates with bias correction.
- Batch size controls which records are used to compute the gradient; RMSProp controls how that gradient is used.

Practice: if beta=0.9, previous accumulator=16, gradient=-6, learning rate=0.1 and weight=2, find the next weight.

Answer: accumulator=0.9(16)+0.1(36)=18; new weight = 2+0.6/sqrt(18) ≈ 2.141421 (ignoring tiny epsilon).

**Remember:** Square the gradient → average the squares → take the root → add epsilon → scale the signed gradient → update the weight.
