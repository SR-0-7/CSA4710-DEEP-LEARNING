# Task 7 — Model Capacity, Overfitting and Underfitting

**A M RAKESH · 192424393 · B.Tech AIDS (3rd Year)**
Department of Artificial Intelligence and Data Science
CSA4710 — Deep Learning · Slot C · Date: 29-12-2026

## Definitions
- **Model capacity**: the range of functions a model can represent. Increases with more parameters, deeper/wider networks, higher polynomial degree, weaker regularization, longer training. *Effective* capacity (after training procedure) is what matters in practice.
- **Underfitting**: model too simple / over-regularized / under-trained. High training error AND high validation error, small gap. Dominated by **bias**.
- **Overfitting**: model memorizes training data including noise. Low training error, high validation error, large growing gap. Dominated by **variance**.

## Bias–variance decomposition
Expected error = Bias² + Variance + Irreducible noise.
As capacity ↑, bias ↓ but variance ↑ → validation error is U-shaped; optimum where marginal bias reduction = marginal variance increase. More data lowers variance, shifting optimum to higher capacity.

## Worked example (illustrative synthetic numbers, irreducible noise = 0.040)
| Degree | Training MSE | Validation MSE | Gap | Diagnosis |
|---|---|---|---|---|
| 1 | 0.182 | 0.191 | 0.009 | Underfitting |
| 2 | 0.124 | 0.131 | 0.007 | Underfitting |
| 3 | 0.082 | 0.088 | 0.006 | Near-optimal |
| 4 | 0.061 | 0.064 | 0.003 | Near-optimal |
| 5 | 0.052 | 0.059 | 0.007 | **Best fit** |
| 6 | 0.043 | 0.063 | 0.020 | Near-optimal |
| 7 | 0.034 | 0.078 | 0.044 | Overfitting |
| 8 | 0.026 | 0.101 | 0.075 | Overfitting |
| 9 | 0.018 | 0.132 | 0.114 | Overfitting |

- Training MSE falls monotonically (0.182 → 0.018): training error alone can never select the model.
- Validation MSE minimum **0.059 at degree 5** → degree 5 selected. Gap widens sharply after degree 5 (0.007 → 0.114): overfitting signature.
- Bias–variance check: degree 1: 0.130 + 0.021 + 0.040 = 0.191 (bias-dominated); degree 5: 0.012 + 0.007 + 0.040 = 0.059; degree 9: 0.002 + 0.090 + 0.040 = 0.132 (variance-dominated).
- Select by validation error (or k-fold cross-validation); test set used once at the end.

## Causes / signs / fixes
- **Underfitting**: too-small model, excessive regularization, too-brief training, missing features. Fix: bigger model, train longer, weaker regularization, better features.
- **Overfitting**: capacity ≫ data, too little data, training too long, no regularization, noisy labels. Fix: regularization, dropout, early stopping, augmentation, more data, smaller model, ensembling.

## Controlling effective capacity
- **Regularization / weight decay** (L2, AdamW; L1 for sparsity): λ is a direct capacity dial, tuned on validation.
- **Early stopping**: monitor validation error, restore best checkpoint; cheapest reliable regularizer.
- **Dropout** (p ≈ 0.2–0.5): prevents co-adaptation, approximates ensemble averaging.
- **More data / augmentation / transfer learning**: lowers variance fundamentally; augmentation teaches invariances.
- Also: architecture/inductive bias, normalization, ensembling, validation-based hyperparameter tuning.

## Conclusion
Match effective capacity to the task; judge capacity by **validation error, never training error**.

## References
- Goodfellow, Bengio & Courville (2016), *Deep Learning*, MIT Press, Ch. 5 & 7.
- Bishop (2006), *Pattern Recognition and Machine Learning*, Springer, Ch. 1.3 & 3.2.
- Srivastava et al. (2014), Dropout, *JMLR* 15, 1929–1958.
- Hastie, Tibshirani & Friedman (2009), *The Elements of Statistical Learning*, 2nd ed., Springer, Ch. 7.
