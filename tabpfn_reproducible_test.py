#!/usr/bin/env python3
"""
TabPFN Reproducible Test Cases for PriorLabs
============================================

This script demonstrates the issue where TabPFN works with simple synthetic data
but fails with health data, even with small samples.

Author: Patrick Mayerhofer
Date: 2025-01-09
"""

import pandas as pd
import numpy as np
from tabpfn_client import init, set_access_token, TabPFNRegressor
from tabpfn_config import get_access_token
import warnings
warnings.filterwarnings('ignore')

def test_case_1_working():
    """Test Case 1: Simple synthetic data - WORKS"""
    print("=" * 60)
    print("TEST CASE 1: SIMPLE SYNTHETIC DATA (SHOULD WORK)")
    print("=" * 60)
    
    # Initialize TabPFN
    set_access_token(get_access_token())
    init()
    
    # Create simple synthetic data
    np.random.seed(42)
    X = np.random.rand(10, 3)  # 10 samples, 3 features
    y = np.random.rand(10)     # 10 target values
    
    print(f"Data shape: X={X.shape}, y={y.shape}")
    print(f"X sample:\n{X[:3]}")
    print(f"y sample: {y[:3]}")
    
    try:
        # Test TabPFN regressor
        reg = TabPFNRegressor(random_state=42)
        print("\nFitting model...")
        reg.fit(X, y)
        print("✅ Model fitted successfully!")
        
        # Test prediction
        print("Testing prediction...")
        X_test = np.random.rand(2, 3)
        predictions = reg.predict(X_test)
        print(f"✅ Predictions successful: {predictions}")
        
        return True, "SUCCESS: Simple synthetic data works perfectly"
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False, f"ERROR: {e}"

def test_case_2_not_working():
    """Test Case 2: Health data - FAILS"""
    print("\n" + "=" * 60)
    print("TEST CASE 2: HEALTH DATA (FAILS WITH SERVER ERROR)")
    print("=" * 60)
    
    # Initialize TabPFN
    set_access_token(get_access_token())
    init()
    
    # Load health data
    print("Loading health data...")
    train_df = pd.read_csv('../../Apple and Oura Data/combined_apple_oura_daily_train.csv')
    test_df = pd.read_csv('../../Apple and Oura Data/combined_apple_oura_daily_test.csv')
    
    combined_df = pd.concat([train_df, test_df], ignore_index=True)
    combined_df = combined_df.dropna(subset=['dailyreadiness_score'])
    
    exclude_cols = ['date', 'dailyreadiness_score', 'dailyreadiness_id', 'dailyactivity_id', 
                    'dailycardiovascularage_id', 'dailyresilience_id', 'dailysleep_id', 
                    'dailyspo2_id', 'dailystress_id', 'dailyactivity_timestamp', 
                    'dailyreadiness_timestamp', 'dailysleep_timestamp']
    
    feature_cols = [col for col in combined_df.columns if col not in exclude_cols]
    X = combined_df[feature_cols]
    y = combined_df['dailyreadiness_score']
    
    # Convert to numeric and take small sample
    X_numeric = X.apply(pd.to_numeric, errors='coerce')
    X_small = X_numeric.iloc[:5]  # Only 5 samples
    y_small = y.iloc[:5]
    
    print(f"Data shape: X={X_small.shape}, y={y_small.shape}")
    print(f"Missing values: {X_small.isnull().sum().sum()}")
    print(f"Feature names (first 10): {list(X_small.columns[:10])}")
    print(f"Target range: {y_small.min():.2f} to {y_small.max():.2f}")
    
    try:
        # Test TabPFN regressor
        reg = TabPFNRegressor(random_state=42)
        print("\nFitting model...")
        reg.fit(X_small, y_small)
        print("✅ Model fitted successfully!")
        
        # Test prediction
        print("Testing prediction...")
        predictions = reg.predict(X_small)
        print(f"✅ Predictions successful: {predictions}")
        
        return True, "SUCCESS: Health data works"
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        return False, f"ERROR: {e}"

if __name__ == "__main__":
    print("TabPFN Reproducible Test Cases")
    print("==============================")
    print("This script tests TabPFN with different types of data to reproduce the server error.")
    print()
    
    # Run all test cases
    results = []
    
    # Test Case 1: Working
    success, message = test_case_1_working()
    results.append(("Simple Synthetic Data", success, message))
    
    # Test Case 2: Not working
    success, message = test_case_2_not_working()
    results.append(("Health Data (5 samples)", success, message))
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY OF RESULTS")
    print("=" * 60)
    
    for test_name, success, message in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}: {message}")
    
    print("\n" + "=" * 60)
    print("CONCLUSION")
    print("=" * 60)
    print("The issue appears to be specific to the health dataset structure,")
    print("even with small samples. Simple synthetic data works fine.")
    print("This suggests a server-side issue with certain data characteristics.")