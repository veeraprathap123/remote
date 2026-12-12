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

## 10. Decision tree — choosing a loss function

![Loss selection decision tree and formula sheet](loss-decision-tree.svg)

```mermaid
flowchart TD
 A["What are you predicting?"] --> B["Numerical quantity (regression)"]
 A --> C["Category (classification)"]
 B --> D{"How should prediction errors be penalized?"}
 D -->|"Large errors deserve much greater cost"| E["MSE"]
 D -->|"Each additional unit has equal cost"| F["MAE"]
 D -->|"Quadratic for small errors; linear for large"| G["Huber loss"]
 D -->|"Overprediction and underprediction have different costs"| Q["Quantile loss"]
 B -.->|"Report squared-error-sensitive results in original units"| H["RMSE (evaluation)"]
 C --> I{"What type of labels?"}
 I -->|"Two classes"| J["Binary cross-entropy"]
 I -->|"One of many classes"| K["Categorical cross-entropy"]
 I -->|"Multiple labels may be true"| L["Binary cross-entropy per label"]
 K -.->|"Labels are integer IDs"| M["Sparse categorical cross-entropy"]
 K -.->|"Labels are one-hot vectors"| N["Categorical cross-entropy"]
 E --> V["Train and compare on validation data"]
 F --> V
 G --> V
 Q --> V
 J --> V
 K --> V
 L --> V
```

**Rule:** This is a starting point, not a rigid rule. Check data quality, business costs, the model's output, and validation performance before selecting the final loss.

## 11. Formula reference — loss names and equations

### Symbols

- $y_i$: actual value (or true class label).
- $\hat y_i$: predicted numerical value.
- $e_i=y_i-\hat y_i$: signed residual.
- $n$: number of observations.
- $p_i$: predicted probability of the positive class.
- $p_{ic}$: predicted probability of class $c$ for observation $i$.
- $y_{ic}$: one-hot label (1 for the true class, 0 otherwise).
- $C$: number of classes; $\delta>0$: Huber threshold.

### Regression

| Full name (abbreviation) | Formula | When to use |
|---|---|---|
| Mean Squared Error (MSE) | $\frac{1}{n}\sum_{i=1}^{n}e_i^2$ | Large mistakes deserve disproportionately high cost |
| Mean Absolute Error (MAE) | $\frac{1}{n}\sum_{i=1}^{n}\lvert e_i\rvert$ | Linear cost; lower sensitivity to unusually large residuals |
| Root Mean Squared Error (RMSE) | $\sqrt{\frac{1}{n}\sum_{i=1}^{n}e_i^2}$ | Common evaluation metric; original units |
| Huber Loss | $\frac{1}{n}\sum_{i=1}^{n}h_\delta(e_i)$ | Quadratic near zero; linear for large residuals |
| Mean Absolute Percentage Error (MAPE) | $\frac{100}{n}\sum_{i=1}^{n}\left\lvert\frac{e_i}{y_i}\right\rvert$ | Relative percentage errors; actuals must be nonzero, avoid near-zero actuals |
| Mean Squared Logarithmic Error (MSLE) | $\frac{1}{n}\sum_{i=1}^{n}[\ln(1+y_i)-\ln(1+\hat y_i)]^2$ | Nonnegative values spanning different scales |
| Quantile (Pinball) Loss | $\frac{1}{n}\sum_{i=1}^{n}\max(\tau e_i,(\tau-1)e_i)$ | Asymmetric under/overprediction costs; $0<\tau<1$ |

Huber per observation:

$$
h_\delta(e)=
\begin{cases}
\frac{1}{2}e^2,& |e|\le\delta\\
\delta(|e|-\frac{1}{2}\delta),& |e|>\delta
\end{cases}
$$

### Classification

| Full name | Formula | When to use |
|---|---|---|
| Binary Cross-Entropy (BCE) | $-\frac1n\sum_{i=1}^n[y_i\ln p_i+(1-y_i)\ln(1-p_i)]$ | Binary classification; also per label for multilabel |
| Categorical Cross-Entropy (CCE) | $-\frac1n\sum_{i=1}^n\sum_{c=1}^C y_{ic}\ln p_{ic}$ | Mutually exclusive classes with one-hot labels |
| Sparse Categorical Cross-Entropy | $-\frac1n\sum_{i=1}^n\ln p_{i,y_i}$ | Same objective as CCE, with integer class IDs |
| Hinge Loss | $\frac1n\sum_{i=1}^n\max(0,1-y_i s_i)$ | Margin classification, e.g. SVM; $y_i\in\{-1,+1\}$, $s_i$ is a score |
| Focal Loss (binary, unweighted) | $-\frac1n\sum_{i=1}^n(1-p_{t,i})^\gamma\ln p_{t,i}$ | Focus on hard examples; $p_{t,i}$ is probability of the true label, $\gamma\ge0$ |

Use numerically stable logits-based cross-entropy implementations in production rather than taking logarithms of rounded probabilities.

### Embedding learning

| Full name | Formula (one pair/triplet) | When to use |
|---|---|---|
| Contrastive Loss (distance-based variant) | $t d^2+(1-t)\max(0,m-d)^2$ | Pull similar pairs together; push dissimilar pairs apart. $t=1$ for similar, $d$ is embedding distance, $m>0$ is margin |
| Triplet Loss | $\max(0,d(a,p)-d(a,q)+m)$ | Anchor $a$, positive $p$, negative $q$; encourage closer positive embeddings |

### Quick worked example

Actual values = [10,20,30]; predictions = [8,17,25]; errors = [2,3,5].

| Loss | Calculation | Result |
|---|---|---:|
| MSE | (4 + 9 + 25) / 3 | 12.67 |
| MAE | (2 + 3 + 5) / 3 | 3.33 |
| RMSE | square root of 12.6667 | 3.56 |
| Huber ($\delta=1$) | (1.5 + 2.5 + 4.5) / 3 | 2.83 |
| MAPE | (20% + 15% + 16.67%) / 3 | 17.22% |

For classification: true class = Policy Status. Predicted probabilities = [0.8, 0.15, 0.05]. Categorical cross-entropy = −ln(0.8) ≈ 0.2231.

> Remember: choose based on how errors should be treated, not whether large errors already exist. Use the same evaluation metrics for all candidate models.
