# Quadratic Loss vs Quadratic Gradient

![Handwritten-style study notebook](study-notes.svg)

Beginner revision notes based on the instructor's quadratic-loss screenshot and our subsequent discussion. Numerical examples, optimizer comparisons and the testing analogy below are additional teaching examples, not a transcript of the instructor.

## 1. Quadratic loss: how much loss do we have?

The instructor defines a function of two adjustable variables:

$$L(x,y)=x^2+10y^2$$

It is called quadratic because its highest polynomial degree is two. The coefficient 10 is part of this deliberately chosen example, not a required machine-learning constant.

At x=2 and y=3:

$$L=2^2+10(3^2)=4+90=94$$

The loss function returns a single number. Our aim is to minimize it. Because both squared terms are nonnegative and both coefficients are positive, the minimum is L=0 at x=0,y=0.

Here x and y are adjustable parameters, not the input and target of a supervised learning dataset.

## 2. Quadratic gradient: how does the loss change?

A gradient is a vector containing the partial derivatives of a scalar function.

$$\nabla L=\left[\frac{\partial L}{\partial x},\frac{\partial L}{\partial y}\right]$$

Differentiate with respect to x, holding y fixed:

$$\frac{\partial L}{\partial x}=2x+0=2x$$

Differentiate with respect to y, holding x fixed:

$$\frac{\partial L}{\partial y}=0+10(2y)=20y$$

Therefore:

$$\boxed{\nabla L=[2x,20y]}$$

At x=2,y=3:

$$g_x=2(2)=4,\qquad g_y=20(3)=60$$

The gradient is [4,60], not the loss 94. Positive partial derivatives mean that increasing the corresponding parameter slightly, with the other fixed, increases the loss locally. Plain gradient descent moves in the opposite direction.

## 3. Python functions

```python
import numpy as np

def quadratic_loss(x, y):
    return x**2 + 10 * y**2

def quadratic_grad(x, y):
    dx = 2 * x
    dy = 20 * y
    return np.array([dx, dy])

print(quadratic_loss(2, 3))  # 94
print(quadratic_grad(2, 3))  # [ 4 60]
```

| Question | Quadratic loss | Quadratic gradient |
|---|---|---|
| Formula | x² + 10y² | [2x, 20y] |
| Output | Scalar | Vector |
| Example | 94 | [4, 60] |
| Purpose | Measure objective value | Describe local rate and direction of change |
| Used for | Monitoring loss | Optimizer parameter updates |

## 4. Apply vanilla gradient descent

Let learning rate eta=0.05. Start at (2,3) and use both partial derivatives evaluated at the old point.

$$x_{\text{new}}=2-0.05(4)=1.8$$

$$y_{\text{new}}=3-0.05(60)=0$$

New loss:

$$L(1.8,0)=1.8^2+10(0)^2=3.24$$

The gradient helps update the parameters; calling the loss function again measures the result.

| Stage | x | y | Loss |
|---|---:|---:|---:|
| Before update | 2 | 3 | 94 |
| After update | 1.8 | 0 | 3.24 |

## 5. Why use x² + 10y²?

A simple quadratic is useful as a controlled optimizer test because we know its gradient and minimum exactly. Multiplying y² by 10 makes its curvature ten times that of the x direction. Contours are ellipses rather than circles.

At x=y=1:

| Test function | Loss | Gradient |
|---|---:|---|
| x²+y² | 2 | [2,2] |
| x²+10y² | 11 | [2,20] |
| x²+100y² | 101 | [2,200] |

A larger coefficient produces a more challenging difference in curvature. The gradient magnitudes have the stated ratio at equal nonzero parameter values; their ratio generally depends on both x and y.

Software testing analogy: a sorting algorithm can be tested with a deliberately chosen array. Similarly, a quadratic objective is deliberately chosen to test an optimization algorithm. This is a teaching interpretation of the example, not a claim about the instructor's unrecorded words.

## 6. How does this help compare optimizers?

At x=y=2, the loss is 44 and the gradient is [4,40]. With vanilla GD and learning rate 0.1:

- x_new=2-0.1(4)=1.6
- y_new=2-0.1(40)=-2
- new loss=1.6²+10(-2)²=42.56

The y parameter crosses the minimum and, with this learning rate, continues oscillating between +2 and -2 in exact arithmetic.

RMSProp maintains a separate squared-gradient average for each parameter:

$$s_x\leftarrow\beta s_x+(1-\beta)g_x^2,\quad s_y\leftarrow\beta s_y+(1-\beta)g_y^2$$

For beta=0.9 and initial accumulators zero, s_x=1.6 and s_y=160. With learning rate 0.1 and negligible epsilon:

$$x_{\rm new}=2-\frac{0.1(4)}{\sqrt{1.6}}\approx1.683772$$

$$y_{\rm new}=2-\frac{0.1(40)}{\sqrt{160}}\approx1.683772$$

Both updates have magnitude about 0.316228 on this first step. New loss is approximately 31.1860. Later update magnitudes need not remain equal.

This is an example of adaptive scaling, not a universal guarantee that RMSProp is better. Learning rate, initialization, validation results and training budget matter.

## 7. Which equation should I use in real machine learning?

| Task | Example objective |
|---|---|
| Numerical prediction | MSE, MAE or Huber, depending on error treatment |
| Classification | Cross-entropy |
| Controlled optimizer demonstration | A simple quadratic objective |

The instructor's example does not need an actual dataset. In real supervised learning, the objective usually depends on model predictions and target values. Many different objectives can be differentiated and optimized.

Model predicts → loss measures errors → gradient describes changes → optimizer updates parameters.

## 8. Practice

1. At x=1,y=2, calculate the quadratic loss and gradient.
2. At x=-2,y=1, find the gradient and the direction of each vanilla GD update.
3. Why does the gradient return two numbers?
4. Is the coefficient 10 mandatory?
5. At x=y=0, what are the loss and gradient?

Answers: 1. Loss=41; gradient=[2,40]. 2. [-4,20]; increase x, decrease y with positive learning rate. 3. One partial derivative per parameter. 4. No. 5. Loss=0; gradient=[0,0].

**Remember:** The loss is the value of the function. The gradient is the vector of its derivatives. The optimizer uses the gradient to update the parameters.
