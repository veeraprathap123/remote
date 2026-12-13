# Vanilla Gradient Descent — Step-by-Step Calculation

![Handwritten-style notebook](study-notes.svg)

These notes combine our last two discussions: Vanilla Gradient Descent and the detailed explanation of Step 4 (calculating a derivative using the chain rule).

## 1. What is Vanilla Gradient Descent?

Vanilla means basic or standard. It updates a parameter using the current gradient, without momentum or adaptive scaling.

$$\theta_{\text{new}}=\theta_{\text{old}}-\eta g,\qquad g=\frac{\partial L}{\partial\theta}$$

| Symbol | Meaning |
|---|---|
| $\theta$ | Model parameter, such as weight or bias |
| $\eta$ | Learning rate |
| $L$ | Loss function |
| $g$ | Current gradient: local rate of change of loss |

The same basic update can use a full-batch, stochastic or mini-batch gradient.

## 2. Our linear regression example

Training pair: $x=2,y=8$. Model: $\hat y=mx$. Keep the bias fixed at zero. Start with $m=1$, learning rate $\eta=0.1$.

### Step 1: Initialize
$m=1,\eta=0.1$.

### Step 2: Predict
$\hat y=mx=1\times2=2$.

### Step 3: Calculate MSE
For one example, $L=(y-\hat y)^2=(8-2)^2=36$.

### Step 4: Calculate the gradient (the important part)

Do not substitute the current weight before differentiating. We need to know how loss changes as a function of the weight.

$$L=(y-mx)^2=(8-2m)^2$$

**A. Identify the inner and outer functions.**

Let $u=8-2m$. Then $L=u^2$.

**B. Differentiate the outer function.**

Using the power rule, $dL/du=2u$. Replace $u$ with $8-2m$: $2(8-2m)$.

**C. Differentiate the inner function.**

$$\frac{du}{dm}=\frac{d}{dm}(8-2m)=0-2=-2$$

The derivative of constant 8 is zero. The derivative of $-2m$ is -2.

**D. Multiply the two derivatives (chain rule).**

$$\frac{dL}{dm}=\frac{dL}{du}\frac{du}{dm}=2(8-2m)(-2)=-4(8-2m)=8(m-4)$$

**E. Substitute the current weight, $m=1$.**

$$g=-4(8-2(1))=-4(6)=-24$$

The gradient is **-24**, not the loss (36). It means a small increase in m decreases loss locally.

#### Alternative: expand first, then differentiate

$$L=(8-2m)^2=64-32m+4m^2$$

$$\frac{dL}{dm}=0-32+8m$$

At $m=1$: $-32+8=-24$. Both methods give the same result.

#### What does the sign mean?

| Gradient | Plain gradient descent action |
|---|---|
| Negative | Increase weight |
| Positive | Decrease weight |
| Zero | No update at that point; not always a minimum |

The gradient is the slope of the **loss curve**, not the slope of the regression line. A suitable learning rate is needed to avoid overshooting.

### Step 5: Update the weight

$$m_{\text{new}}=1-0.1(-24)=1+2.4=3.4$$

Subtracting a negative number increases the weight.

### Step 6: Predict again and calculate new loss

$$\hat y=3.4\times2=6.8,\qquad L=(8-6.8)^2=1.44$$

The loss decreased from 36 to 1.44.

## 3. Repeat the training loop

| Iteration | Old m | Gradient | New m | New loss |
|---:|---:|---:|---:|---:|
| 1 | 1 | -24 | 3.4 | 1.44 |
| 2 | 3.4 | -4.8 | 3.88 | 0.0576 |
| 3 | 3.88 | -0.96 | 3.976 | 0.002304 |
| 4 | 3.976 | -0.192 | 3.9952 | 0.00009216 |

As iterations continue, m approaches 4 and the loss approaches zero.

```mermaid
flowchart TD
 A[Initialize m and learning rate] --> B[Predict y hat = mx]
 B --> C[Calculate squared loss]
 C --> D[Differentiate loss with respect to m]
 D --> E[Evaluate gradient at current m]
 E --> F[Update m = m - learning rate times gradient]
 F --> G{Stopping criterion met?}
 G -->|No| B
 G -->|Yes| H[Evaluate model]
```

## 4. Batch sizes and optimizers

| Approach | Meaning |
|---|---|
| Batch GD | Use all records to estimate gradient |
| Strict SGD | Use one record per update |
| Mini-batch GD | Use a subset of records per update |
| Vanilla update | Use current gradient only |
| Momentum | Also uses previous gradient information |
| AdaGrad | Accumulated squared gradients |
| RMSProp | Moving average of squared gradients |
| Adam | Moving averages of gradients and squared gradients, with bias correction |

Batch size determines the records used to estimate the gradient; optimizer determines the update rule.

## 5. Python practice

```python
x, y, m, eta = 2, 8, 1.0, 0.1
for step in range(4):
    prediction = m * x
    loss = (y - prediction) ** 2
    gradient = -2 * x * (y - prediction)
    new_m = m - eta * gradient
    print(step + 1, m, loss, gradient, new_m)
    m = new_m
```

## 6. Practice questions with answers

1. For $L=(10-3m)^2$, what is the outer derivative? **2(10-3m)**.
2. What is the inner derivative? **-3**.
3. What is the complete derivative? **-6(10-3m)**.
4. Evaluate it at $m=1$. **-42**.
5. With learning rate 0.05, what is the next weight? **3.1**.
6. Does a gradient of -24 mean a loss of -24? **No; gradient is rate of change.**
7. Why not substitute m=1 before differentiating? **That would turn the loss expression into a constant and hide its dependence on m.**

**Remember:** Predict → calculate loss → differentiate → evaluate gradient → update → repeat.
