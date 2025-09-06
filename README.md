# Apple & Oura Health Data Analysis

A comprehensive analysis of Apple Health and Oura Ring data using TabPFN (Tabular Pre-trained Foundation Network) for health prediction and insights.

## 🎯 Project Overview

This project combines Apple Health and Oura Ring data to predict health metrics like daily readiness scores and resilience levels using state-of-the-art machine learning techniques.

## 📊 Data Sources

- **Apple Health Data**: Heart rate, sleep analysis, activity metrics
- **Oura Ring Data**: Daily readiness, sleep quality, activity tracking, recovery metrics

## 🚀 Key Features

- **TabPFN Integration**: Uses PriorLabs' TabPFN for tabular machine learning
- **Optimized Dataset**: 15 carefully selected features (85% reduction from original 101)
- **Dual Prediction**: Both classification (resilience levels) and regression (readiness scores)
- **Missing Data Handling**: Automatic handling of missing values
- **Feature Selection**: Data-driven selection of most important health metrics

## 📁 Project Structure

```
├── Code/
│   └── tabpfn-client/          # TabPFN analysis code
│       ├── tabpfn_client/      # Core TabPFN client
│       ├── requirements.txt    # Dependencies
│       └── .cursor_memory.md   # Project documentation
├── Apple Data/                 # Apple Health exports
├── Oura Data/                 # Oura Ring exports
└── Apple and Oura Data/       # Combined datasets
    ├── combined_apple_oura_daily.csv
    ├── combined_apple_oura_daily_train.csv
    ├── combined_apple_oura_daily_test.csv
    └── combined_apple_oura_daily_optimized.csv  # Optimized dataset
```

## 🔧 Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/apple-oura-health-analysis.git
   cd apple-oura-health-analysis
   ```

2. **Set up Python environment**
   ```bash
   cd Code/tabpfn-client
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure TabPFN**
   - Get your access token from [PriorLabs](https://priorlabs.ai/)
   - Update `tabpfn_config.py` with your token

## 📈 Key Findings

### Optimized Feature Set (15 features)
- **Oura Activity**: Target meters, target calories
- **Oura Readiness**: Resting heart rate, previous night, sleep balance, recovery index, HRV balance
- **Oura Sleep**: Sleep score, total sleep, REM sleep
- **Apple Health**: Heart rate average, sleep total, sleep REM
- **Health Metrics**: Vascular age, sleep recovery

### Performance Improvements
- ✅ **85% feature reduction** (101 → 15 features)
- ✅ **Eliminates server errors** (stays under TabPFN limits)
- ✅ **Maintains predictive power** (keeps high-correlation features)
- ✅ **Faster processing** and better model performance

## 🛠️ Usage

```python
import pandas as pd
from tabpfn_client import TabPFNRegressor, TabPFNClassifier

# Load optimized dataset
df = pd.read_csv('Apple and Oura Data/combined_apple_oura_daily_optimized.csv')

# Prepare features
feature_cols = [col for col in df.columns if col not in ['date', 'dailyreadiness_score', 'dailyresilience_level']]
X = df[feature_cols]
y_readiness = df['dailyreadiness_score']
y_resilience = df['dailyresilience_level']

# Train models
reg = TabPFNRegressor()
reg.fit(X, y_readiness)

clf = TabPFNClassifier()
clf.fit(X, y_resilience)

# Make predictions
readiness_predictions = reg.predict(X)
resilience_predictions = clf.predict(X)
```

## 📊 Results

- **Classification**: Predicts daily resilience levels (adequate, strong, etc.)
- **Regression**: Predicts daily readiness scores (0-100 scale)
- **Feature Importance**: Data-driven selection of most predictive health metrics

## 🔍 Technical Details

- **Framework**: TabPFN (PriorLabs)
- **Language**: Python 3.13
- **Dependencies**: pandas, numpy, scikit-learn, tabpfn-client
- **Data Processing**: Automatic missing value handling
- **Model Selection**: Correlation-based feature selection

## 📝 Notes

- TabPFN automatically handles missing values in features
- Target variables must be clean (no NaN values)
- Optimized dataset avoids TabPFN's 70-feature limit
- All analysis documented in `.cursor_memory.md`

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project is for personal research and analysis purposes.

---

*Created with ❤️ using TabPFN and health data analysis*
