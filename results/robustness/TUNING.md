# Equal-budget sensitivity analysis

Exploratory additional analysis, 12 December 2026. The fixed configuration results were already inspected. This is a separate comparison with no deployment changes. The previously evaluated Test partition cannot provide fresh external confirmation.

Compare the same 20 chronological seeds and 5 folds × 4 seeds. Each algorithm has three candidates, with the original first. Select by highest Dev average precision (first on ties), then apply the threshold maximizing F1 on the selection portion only. Report all selection scores and the selected configuration's Test metrics. Do not choose a winner based on Test. Use the same causal filter and reset at every gap. For supervised learning use a within-scenario early 60% of Dev for training and a late 40% for selection after purging 60 windows from the early side. Refit the selected model on Dev. Keep supervision separate. Folds change normal reference data, not the supervised labels. Do not treat repeats as independent Test sets.

- EWIDS Student degrees 3/2/5. MSE-DAE hidden width 16/12/24. PCA dimensions 8/4/12. Mahalanobis covariance Ledoit-Wolf/OAS/empirical.
- Isolation Forest trees 200/100/300. HBOS bins 24/12/48. LOF neighbors 35/15/55. SVM gamma scale/0.01/0.1. ECOD and COPOD tail pseudo-count 1/0.5/2.
- Deep SVDD, KitNET, VIME and MCM training epochs at default, half, and 1.5 times default. GMM components 4/2/6. kNN neighbors 15/5/35.
- Decision Tree depth 10/5/15. Random Forest and ExtraTrees depth 14/7/unlimited. LightGBM leaves 31/15/63. XGBoost depth 6/3/9. MLP widths (64,32)/(32,16)/(96,48).
- Fixed configuration compute timings remain separate. Compare means descriptively. Log convergence warnings. No grid expansion based on any score.
