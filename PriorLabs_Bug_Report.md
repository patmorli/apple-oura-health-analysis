# TabPFN Server Error Bug Report

**Date:** January 9, 2025  
**Reporter:** Patrick Mayerhofer  
**Issue:** InternalServerError with health data but not synthetic data  

## Summary

TabPFN works perfectly with simple synthetic data but fails with a specific `InternalServerError` when using health data, even with very small samples (5 rows). The error occurs during prediction, not during model fitting.

## Error Details

```
InternalServerError: An unexpected error occurred on our server, sorry about that! 
Please report this error on GitHub (https://github.com/automl/tabpfn-client) or Discord 
(https://discord.gg/hBB8RF4e). Please include the following error message: 
TypeError: 'NoneType' object is not subscriptable
```

## Test Cases

### ✅ Test Case 1: Simple Synthetic Data (WORKS)
- **Data:** 10 samples, 3 features, random values
- **Result:** ✅ Model fits and predicts successfully
- **Files:** `working_data_X.csv`, `working_data_y.csv`

### ❌ Test Case 2: Health Data (FAILS)
- **Data:** 5 samples, 101 features, health metrics
- **Result:** ✅ Model fits successfully, ❌ Prediction fails with server error
- **Files:** `not_working_data_X.csv`, `not_working_data_y.csv`

## Key Observations

1. **Model Fitting Works:** Both test cases successfully fit the TabPFNRegressor
2. **Prediction Fails:** The error occurs specifically during the `predict()` call
3. **Data Characteristics:** Health data has 101 features vs 3 for synthetic data
4. **Missing Values:** Health data has 108 missing values across 5 samples
5. **Feature Types:** Health data contains various data types (numeric, some with special characters in names)

## Reproducible Code

The exact code used is in `tabpfn_reproducible_test.py` and can be run with:

```bash
python3 tabpfn_reproducible_test.py
```

## Data Files

- `working_data_X.csv` - Synthetic features that work
- `working_data_y.csv` - Synthetic targets that work  
- `not_working_data_X.csv` - Health features that cause server error
- `not_working_data_y.csv` - Health targets that cause server error

## Environment

- **Python:** 3.13
- **TabPFN Client:** Latest version
- **OS:** macOS 24.6.0
- **Data Source:** Apple Health + Oura Ring combined dataset

## Hypothesis

The server error appears to be triggered by:
1. **High dimensionality** (101 features vs 3)
2. **Missing values** (108 missing values in 5 samples)
3. **Feature name characteristics** (special characters, long names)
4. **Data value ranges** (health metrics may have different scales)

## Request

Please investigate why the TabPFN server handles simple synthetic data but fails with health data during prediction, even when the model fits successfully. The error suggests a server-side issue with data processing during inference.

## Contact

For questions or additional information, please contact Patrick Mayerhofer.
