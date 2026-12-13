# Adam Optimizer — Adaptive Moment Estimation

![Handwritten-style revision notebook](study-notes.svg)

A beginner's study guide based on our Adam discussion, with the same linear regression example used in [Vanilla GD](../vanilla-gradient-descent/README.md) and [RMSProp](../rmsprop-optimizer/README.md). The multi-step table and practice questions extend that discussion.

## 1. What is Adam?

Adam combines a Momentum-like exponential moving average of signed gradients with an RMSProp-like exponential moving average of squared gradients. It applies bias correction to both averages and uses them to update each parameter independently.

- Loss measures prediction error.
- Gradient describes the local rate of change of loss.
- Adam determines how to update the parameters.
- Adam does not require running Momentum or RMSProp separately first.

## 2. Formulas and symbols

At update t, calculate gradient g_t at the old parameter value.

$$v_t=\beta_1v_{t-1}+(1-\beta_1)g_t$$

$$s_t=\beta_2s_{t-1}+(1-\beta_2)g_t^2$$

$$\hat v_t=\frac{v_t}{1-\beta_1^t},\qquad \hat s_t=\frac{s_t}{1-\beta_2^t}$$

$$\theta_t=\theta_{t-1}-\eta\frac{\hat v_t}{\sqrt{\hat s_t}+\epsilon}$$

| Symbol | Meaning | Common starting value |
|---|---|---|
| eta | Base learning rate | 0.001 |
| beta1 | First-moment decay | 0.9 |
| beta2 | Second-moment decay | 0.999 |
| epsilon | Numerical stability constant | 1e-8 |
| v | Moving average of signed gradients | Initially 0 |
| s | Moving average of squared gradients | Initially 0 |
| t | Update counter | First update = 1 |

The developer or framework supplies the hyperparameters. The optimizer calculates v, s, and the corrected estimates. The first moment is a weighted mean of gradients; the second raw moment is a weighted mean of their squares, not their variance. All operations are elementwise for vectors of parameters.

## 3. Worked example — prediction, loss, gradient

Training pair x=2, y=8; model y_hat=mx; bias fixed at zero.
Initialize weight m=1, v_0=s_0=0. Use eta=0.1 for comparison with the earlier manual examples, beta1=0.9, beta2=0.999 and epsilon=1e-8.

Prediction = 1 × 2 = 2.

$$L=(8-2)^2=36$$

Keep the weight symbolic before differentiating:

$$L=(8-2m)^2,\qquad g=\frac{dL}{dm}=2(8-2m)(-2)$$

At m=1, g=-24. This is the same gradient that vanilla GD and RMSProp use.

## 4. First moment — remember signed gradients

$$v_1=0.9(0)+0.1(-24)=-2.4$$

90% of the previous average plus 10% of the current gradient. The signed average can smooth noisy directions, but it can also lag behind changes.

## 5. Second moment — remember squared gradients

$$s_1=0.999(0)+0.001(-24)^2=0.576$$

99.9% of the previous average plus 0.1% of the current squared gradient. This tracks gradient magnitude.

## 6. Why do we need bias correction?

The two moving averages are initialized at zero. At early updates they contain less than a full unit of weight on observed gradients. For a constant gradient g, the uncorrected averages are (1-beta1^t)g and (1-beta2^t)g². Dividing by the respective factors removes this initialization effect.

First update:

$$\hat v_1=\frac{-2.4}{1-0.9}=-24$$

$$\hat s_1=\frac{0.576}{1-0.999}=576$$

This is correction of the moment estimates, not the bias/intercept c of a regression model. Store the uncorrected v and s for the next iteration, not the corrected estimates.

## 7. Update the weight and measure the new loss

$$m_1=1-\frac{0.1(-24)}{\sqrt{576}+10^{-8}}\approx1.1$$

New prediction = 2.2. New loss = (8-2.2)² = 33.64 (rounded).

On the second update, gradient is approximately -23.2. Carry forward v=-2.4 and s=0.576, then calculate v_2=-4.48 and s_2=1.113664. Correct using t=2, then update.

| Step | Old m | Gradient | New v | New s | Updated m | Updated loss |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.000000 | -24.000000 | -2.400000 | 0.576000 | 1.100000 | 33.640000 |
| 2 | 1.100000 | -23.200000 | -4.480000 | 1.113664 | 1.199897 | 31.362301 |
| 3 | 1.199897 | -22.400822 | -6.272082 | 1.614347 | 1.299618 | 29.168241 |
| 4 | 1.299618 | -21.603052 | -7.805179 | 2.079425 | 1.399086 | 27.059005 |
| 5 | 1.399086 | -20.807308 | -9.105392 | 2.510289 | 1.498221 | 25.035602 |

Values are rounded for display; each calculation carries unrounded state forward.

## 8. Compare the first update

Same starting point, gradient and base learning rate of 0.1; RMSProp decay=0.9.

| | Vanilla GD | RMSProp | Adam |
|---|---:|---:|---:|
| Gradient | -24 | -24 | -24 |
| Update magnitude | 2.4 | 0.316228 | 0.1 |
| New weight | 3.4 | 1.316228 | 1.1 |
| New loss | 1.44 | 28.810534 | 33.64 |

Smaller steps are not automatically better. This particular example favors vanilla GD at the first update. Adam is useful for adaptive per-parameter updates and gradient smoothing; compare training stability, validation performance and resource cost rather than assuming one optimizer always wins.

## 9. Python from scratch

```python
import math

x, y = 2.0, 8.0
m, v, s = 1.0, 0.0, 0.0
eta, beta1, beta2, eps = 0.1, 0.9, 0.999, 1e-8

for t in range(1, 6):
    prediction = m * x
    g = 2 * x * (prediction - y)
    v = beta1 * v + (1 - beta1) * g
    s = beta2 * s + (1 - beta2) * g**2
    v_hat = v / (1 - beta1**t)
    s_hat = s / (1 - beta2**t)
    m -= eta * v_hat / (math.sqrt(s_hat) + eps)
    print(t, m, (y - m * x)**2)
```

Example configuration for a neural network (model must already exist):

```python
import torch
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8
)
```

The usual training loop calculates a loss and its gradients, then calls the optimizer's step method. Batch size is a separate decision from the optimizer.

## 10. Quick revision

1. Is Adam a loss function? No, it is an optimizer.
2. Who chooses beta1, beta2, epsilon and learning rate? Developer or framework.
3. What does the first moment track? Signed gradients.
4. What does the second raw moment track? Squared gradients.
5. Why correct the moments? To account for zero initialization.
6. Does bias correction change the model's bias parameter? No.
7. At the first step, g=-4 and eta=0.001. What is the update? Approximately +0.001 for negligible epsilon.
8. Do you need to run RMSProp first? No.

**Remember:** Calculate gradient → update both moving averages → bias-correct both → update parameters → repeat.
