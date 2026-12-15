# Ringkasan Hasil — run 13 December 2026 23:14:28

Dihasilkan dari `Klasifikasi_Niat_Pembelian_NaiveBayes.ipynb`.

## Hasil CategoricalNB (tuned)
| Metrik | Nilai |
|---|---|
| Accuracy | 0.8480 |
| Precision (beli) | 0.9346 |
| Recall (beli) | 0.8815 |
| F1 (beli) | 0.9073 |
| ROC-AUC | 0.8685 |
| CV F1 | 0.5753 ± 0.0188 |

## Confusion matrix (data uji)
| | Prediksi tidak membeli | Prediksi membeli |
|---|---|---|
| Aktual tidak membeli | TN 1932 | FP 127 |
| Aktual membeli | FN 244 | TP 1815 |

## Tabel semua model
```
                             Accuracy  Precision (beli)  Recall (beli)  F1 (beli)  ROC-AUC            CV F1  Waktu latih (s)
Model                                                                                                                       
Naive Bayes (GaussianNB)       0.2773            0.1756         0.9791     0.2978   0.7502  0.2969 ± 0.0059           0.0697
Naive Bayes (CategoricalNB)    0.8460            0.5060         0.6675     0.5756   0.8684  0.5748 ± 0.0179           0.0659
Logistic Regression            0.8869            0.7524         0.4136     0.5338   0.8996  0.4956 ± 0.0282           0.2384
Decision Tree                  0.8566            0.5392         0.5759     0.5570   0.7423  0.5655 ± 0.0291           0.1716
GaussianNB (tuned)             0.8161            0.4419         0.6675     0.5318   0.8418  0.5165 ± 0.0187           0.1088
CategoricalNB (tuned)          0.8480            0.5110         0.6675     0.5789   0.8685  0.5753 ± 0.0188           0.1426
```
