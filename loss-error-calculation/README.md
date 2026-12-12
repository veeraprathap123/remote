# Machine Learning — Loss & Error Calculation

Beginner-friendly study notes | Regression, classification, and choosing a loss

![Handwritten-style study notebook](study-notes.svg)

## 1. What is error? What is loss?

A prediction error (residual) is actual value minus predicted value: e = y − ŷ. It can be positive or negative. A loss function converts errors into a number that measures how bad predictions are. Training tries to minimize the average loss by adjusting model parameters.

**Example:** Actual flower demand = 100 kg; prediction = 80 kg; error = 20 kg; squared loss = 400 kg². If the model later predicts 95 kg, squared loss becomes 25 kg².

```mermaid
flowchart LR
 A[Input data] --> B[Model]
 B --> C[Prediction]
 C --> D[Compare with actual value]
 D --> E[Calculate loss]
 E --> F[Gradient descent updates parameters]
 F --> B
```

## 2. Numerical vs categorical prediction

| Prediction | Type | Example loss |
|---|---|---|
| How much? How many? | Regression | MSE, MAE, Huber |
| Which of two classes? | Binary classification | Binary cross-entropy |
| Which of several mutually exclusive classes? | Multiclass classification | Categorical cross-entropy |

Rose robot examples: distance to flower = 15 cm (numerical); ready to harvest = yes/no (categorical); bud/mature/overbloomed = multiclass. A numeric class code (0 or 1) is still categorical.

## 3. Calculate regression losses

| Actual | Prediction | Error | Absolute error | Squared error |
|---:|---:|---:|---:|---:|
| 10 | 8 | 2 | 2 | 4 |
| 20 | 17 | 3 | 3 | 9 |
| 30 | 25 | 5 | 5 | 25 |

- **MAE** = mean of |e| = (2 + 3 + 5)/3 = **3.33**.
- **MSE** = mean of e² = (4 + 9 + 25)/3 = **12.67**.
- **RMSE** = square root of MSE = **3.56**. Same units as original values; useful for evaluation.
- **Huber** = 0.5e² if |e| ≤ δ; otherwise δ(|e| − 0.5δ). With δ = 1, losses are 1.5, 2.5, 4.5; mean = **2.83**. Quadratic near zero, linear for large errors.

## 4. When should I choose which loss?

| Loss | Choose when | Example |
|---|---|---|
| MSE | Large mistakes deserve disproportionately high penalties | Large demand forecast errors cause expensive shortages |
| MAE | Each extra unit of error has roughly equal cost, or large residuals should have less influence | Forecasting with occasional unusual observations |
| RMSE | Want squared-error sensitivity in original units | Report forecast accuracy in kg or dollars |
| Huber | Want smooth quadratic loss for small errors and reduced sensitivity to large residuals | Noisy distance sensors |
| Binary cross-entropy | Two classes | Harvest yes/no |
| Categorical cross-entropy | One of multiple mutually exclusive classes | Customer intent: claims, payment, policy status |

For classification, a true class assigned probability 0.9 has loss −ln(0.9) ≈ 0.105; probability 0.1 gives loss ≈ 2.303. Higher confidence in the correct class means lower loss.

**Important:** MSE is not selected just because large errors exist. It is selected when large errors should matter disproportionately. Choose based on the problem, costs and data, then test on validation data.

## 5. What is an outlier?

An observation unusually far from the rest: salaries 50k, 55k, 60k, 65k, **500k**. The 500k salary may be genuine, not necessarily wrong. An unusually large residual is not always the same thing as an outlier in the raw dataset.

For errors 2, 2, 2, 2, 100:
- MAE = 108/5 = 21.6.
- MSE = 10016/5 = 2003.2.

Investigate unusual values; correct verified data errors, and keep valid observations when relevant. MAE or Huber may be more robust.

## 6. How do we know an error is large?

There is no universal threshold. Compare error to the scale, typical residuals, and business tolerance.

| Actual | Prediction | Absolute error | Relative error |
|---:|---:|---:|---:|
| $500,000 | $499,950 | $50 | 0.01% |
| 100 kg | 50 kg | 50 kg | 50% |

Relative error = |actual − prediction| / |actual| × 100%, for nonzero actual values. Near-zero actual values can make percentages misleading.

If the rose business tolerates 10 kg error, a 5 kg error is acceptable and a 50 kg error is not. The threshold is an illustrative business decision, not a universal ML rule.

## 7. Do we identify errors before choosing a loss?

Identify the **desired treatment of errors**, not every future prediction error. Before training, identify the task, inspect data quality, and define the business cost. After training, inspect actual validation residuals and compare models fairly.

| Residuals | MAE | MSE |
|---|---:|---:|
| 10, 10 | 10 | 100 |
| 0, 20 | 10 | 200 |

MAE treats both models equally; MSE prefers the first. If overprediction and underprediction have different costs, consider an asymmetric loss rather than assuming MSE or MAE is sufficient.

## 8. Python practice

```python
import numpy as np

actual = np.array([10, 20, 30])
predicted = np.array([8, 17, 25])
error = actual - predicted
mae = np.mean(np.abs(error))
mse = np.mean(error ** 2)
rmse = np.sqrt(mse)
delta = 1
huber = np.mean(np.where(np.abs(error) <= delta,
                         0.5 * error ** 2,
                         delta * (np.abs(error) - 0.5 * delta)))
print(mae, mse, rmse, huber)
# 3.3333 12.6667 3.5590 2.8333
```

## 9. Self-test

1. Predict tomorrow's temperature: numerical or categorical?
2. Predict fraud or not fraud: which loss?
3. Actual demand 100 kg, prediction 75 kg. Find absolute error and squared loss.
4. Why not always choose MSE?
5. Is a $500k salary always incorrect if most salaries are $50k–$70k?
6. Which loss is less sensitive to occasional large sensor errors, while retaining quadratic behavior for small errors?
7. Must we know all future errors before selecting a loss?
8. Which model does MSE prefer: errors [10,10] or [0,20]?

**Answers:** 1. Numerical. 2. Binary cross-entropy. 3. 25 kg and 625 kg². 4. Large residuals can dominate training; business costs may differ. 5. No. 6. Huber. 7. No; identify how errors should be treated, then validate. 8. [10,10].

> Key takeaway: Pick the loss according to the prediction type, error cost, data quality, and validation results.
