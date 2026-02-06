# Smart Demand Forecasting System

A comprehensive demand forecasting system for retail/e-commerce that combines machine learning and time series analysis.

## Features

- **Exploratory Data Analysis**: Time series plots, distribution analysis, seasonal patterns
- **Time Series Decomposition**: Trend, seasonal, and residual component analysis
- **Multiple ML Models**:
  - Random Forest Regressor
  - Gradient Boosting Regressor
  - Linear Regression
  - SARIMA Time Series Model
- **Feature Engineering**: Lag features, rolling statistics, cyclical encoding
- **Model Comparison**: Comprehensive performance metrics (MAE, RMSE, R², MAPE)
- **Future Forecasting**: Predict demand for next 30 days
- **Comprehensive Reporting**: Detailed analysis reports and visualizations

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. **Extract the files** to your desired directory

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Simply run the main script:

```bash
python forecaster.py
```

The system will:
1. Generate sample e-commerce data (1050 days)
2. Perform exploratory data analysis
3. Train multiple ML models
4. Compare model performance
5. Generate 30-day forecast
6. Create comprehensive visualizations and reports

## Output Files

All outputs are saved in the `outputs/` directory:

- `eda_analysis.png` - Exploratory data analysis visualizations
- `seasonal_decomposition.png` - Time series decomposition
- `feature_importance.png` - Feature importance for tree-based models
- `model_comparison.png` - Model performance comparison charts
- `model_comparison.csv` - Detailed performance metrics
- `predictions_comparison.png` - Actual vs predicted demand
- `future_forecast.png` - 30-day future forecast
- `forecast_results.csv` - Forecast data in CSV format
- `analysis_report.txt` - Comprehensive text report

## Customization

### Using Your Own Data

Replace the `generate_sample_data()` call in the `main()` function with your own data:

```python
# Load your data
data = pd.read_csv('your_data.csv')
# Ensure it has 'date' and 'demand' columns
forecaster = DemandForecaster(data=data)
```

### Adjust Forecast Period

Change the number of days to forecast:

```python
forecaster.forecast_future(days=60, model_name='Random Forest')
```

### Model Selection

Choose different models for forecasting:
- 'Random Forest'
- 'Gradient Boosting'
- 'Linear Regression'
- 'SARIMA'

## Model Performance Metrics

- **MAE (Mean Absolute Error)**: Average magnitude of errors
- **RMSE (Root Mean Square Error)**: Square root of average squared errors
- **R² Score**: Proportion of variance explained by the model
- **MAPE (Mean Absolute Percentage Error)**: Average percentage error

## Requirements

- numpy >= 1.21.0
- pandas >= 1.3.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- scikit-learn >= 1.0.0
- statsmodels >= 0.13.0

## Troubleshooting

**Issue**: Module not found errors
**Solution**: Ensure all dependencies are installed: `pip install -r requirements.txt`

**Issue**: Permission errors when saving files
**Solution**: Run the script from a directory where you have write permissions

**Issue**: Memory errors with large datasets
**Solution**: Reduce the number of days in sample data generation or use a subset of your data

## License

Free to use for educational and commercial purposes.

## Support

For issues or questions, please check the error messages in the console output. The system provides detailed feedback during execution.