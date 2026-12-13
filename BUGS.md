# Bug Fix Report

| # | Function | What goes wrong | Cause in code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `encode_labels()` | Uppercase and space-padded Yes/No values cause KeyError. | Values were used directly as dictionary keys. | Used `strip().lower()` before dictionary lookup. | Pytest with mixed-case and whitespace inputs. |
| 2 | `split_and_scale()` | Test data influences the scaler. | Scaler was fitted before splitting the dataset. | Split first, then fit the scaler only on training data. | Pytest checked training data has mean approximately zero. |
| 3 | `apply_threshold()` | A probability exactly equal to the threshold is classified as 0. | Used `>` instead of `>=`. | Changed comparison to `>=`. | Pytest with probability exactly 0.5. |
| 4 | `confusion_counts()` | False positives and false negatives are counted incorrectly. | FP and FN conditions were reversed. | Corrected the two classification conditions. | Pytest using known actual and predicted labels. |
| 5 | `precision_recall()` | Division by zero occurs when a denominator is zero. | No zero-denominator handling. | Return 0.0 when the corresponding denominator is zero. | Pytest with no positive predictions. |
| 6 | `f1()` | F1 score is calculated incorrectly. | Arithmetic mean was used instead of harmonic mean. | Used `2 * precision * recall / (precision + recall)`, returning 0 when both are zero. | Pytest with known precision and recall values. |

## Test Result

All 19 tests passed using `python -m pytest -v`.