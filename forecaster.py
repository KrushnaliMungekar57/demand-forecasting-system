"""
SMART DEMAND FORECASTING SYSTEM
Retail/E-commerce Demand Prediction with ML & Time-Series Analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
import os

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Time Series
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class DemandForecaster:
    """
    A comprehensive demand forecasting system that combines:
    - Exploratory Data Analysis
    - Feature Engineering
    - Multiple ML Models (Random Forest, Gradient Boosting, Linear Regression)
    - Time Series Analysis (SARIMA)
    - Model Comparison and Evaluation
    """
    
    def __init__(self, data=None):
        """Initialize the forecaster with optional data"""
        self.data = data
        self.models = {}
        self.predictions = {}
        self.feature_importance = {}
        self.scaler = StandardScaler()
        
        # Create output directory
        self.output_dir = 'outputs'
        os.makedirs(self.output_dir, exist_ok=True)
        
    def generate_sample_data(self, days=1050, start_date='2021-01-31'):
        """
        Generate realistic e-commerce sales data with:
        - Trend
        - Seasonality (weekly, monthly, yearly)
        - Promotions
        - Random noise
        """
        print("\nGenerating sample e-commerce data...")
        
        dates = pd.date_range(start=start_date, periods=days, freq='D')
        
        # Base demand
        base_demand = 100
        
        # Trend component (gradual increase over time)
        trend = np.linspace(0, 50, days)
        
        # Seasonal components
        # Weekly seasonality (weekends higher)
        weekly_season = 20 * np.sin(2 * np.pi * np.arange(days) / 7)
        
        # Monthly seasonality
        monthly_season = 15 * np.sin(2 * np.pi * np.arange(days) / 30)
        
        # Yearly seasonality (holiday peaks)
        yearly_season = 30 * np.sin(2 * np.pi * np.arange(days) / 365)
        
        # Random promotions (10% of days)
        promotions = np.random.choice([0, 1], size=days, p=[0.9, 0.1])
        promotion_boost = promotions * np.random.uniform(20, 50, days)
        
        # Random noise
        noise = np.random.normal(0, 10, days)
        
        # Combine all components
        demand = (base_demand + trend + weekly_season + monthly_season + 
                 yearly_season + promotion_boost + noise)
        
        # Ensure no negative values
        demand = np.maximum(demand, 0)
        
        # Create DataFrame
        self.data = pd.DataFrame({
            'date': dates,
            'demand': demand.round(0).astype(int),
            'promotion': promotions
        })
        
        print(f"✓ Generated {days} days of sales data")
        print(f"  Date range: {dates[0].date()} to {dates[-1].date()}")
        print(f"  Avg daily demand: {demand.mean():.0f} units")
        
        return self.data
    
    def add_features(self):
        """
        Engineer features for machine learning models:
        - Time-based features (day, month, year, day of week)
        - Lag features (previous days' demand)
        - Rolling statistics (moving averages)
        - Cyclical features (sin/cos transformations)
        """
        df = self.data.copy()
        
        # Time-based features
        df['day'] = df['date'].dt.day
        df['month'] = df['date'].dt.month
        df['year'] = df['date'].dt.year
        df['day_of_week'] = df['date'].dt.dayofweek
        df['quarter'] = df['date'].dt.quarter
        df['week_of_year'] = df['date'].dt.isocalendar().week
        
        # Weekend flag
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclical features (better for ML models)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        
        # Lag features (previous days)
        for lag in [1, 7, 14, 30]:
            df[f'demand_lag_{lag}'] = df['demand'].shift(lag)
        
        # Rolling statistics
        for window in [7, 14, 30]:
            df[f'demand_rolling_mean_{window}'] = df['demand'].rolling(window=window).mean()
            df[f'demand_rolling_std_{window}'] = df['demand'].rolling(window=window).std()
        
        # Drop rows with NaN (due to lag and rolling features)
        df = df.dropna()
        
        self.data_with_features = df
        return df
    
    def exploratory_analysis(self):
        """
        Perform comprehensive EDA:
        - Time series plot
        - Distribution analysis
        - Seasonal decomposition
        - Correlation heatmap
        """
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Demand Forecasting - Exploratory Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Time series plot
        axes[0, 0].plot(self.data['date'], self.data['demand'], linewidth=1, alpha=0.7)
        axes[0, 0].set_title('Daily Demand Over Time', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Demand (units)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Distribution
        axes[0, 1].hist(self.data['demand'], bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_title('Demand Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Demand (units)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(self.data['demand'].mean(), color='red', linestyle='--', 
                          label=f'Mean: {self.data["demand"].mean():.1f}')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Day of week pattern
        daily_avg = self.data.copy()
        daily_avg['day_of_week'] = daily_avg['date'].dt.dayofweek
        day_demand = daily_avg.groupby('day_of_week')['demand'].mean()
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        axes[1, 0].bar(range(7), day_demand.values, color='skyblue', edgecolor='black')
        axes[1, 0].set_title('Average Demand by Day of Week', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Day of Week')
        axes[1, 0].set_ylabel('Average Demand')
        axes[1, 0].set_xticks(range(7))
        axes[1, 0].set_xticklabels(day_names)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Monthly pattern
        monthly_avg = self.data.copy()
        monthly_avg['month'] = monthly_avg['date'].dt.month
        month_demand = monthly_avg.groupby('month')['demand'].mean()
        axes[1, 1].plot(month_demand.index, month_demand.values, marker='o', linewidth=2, markersize=8)
        axes[1, 1].set_title('Average Demand by Month', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('Average Demand')
        axes[1, 1].set_xticks(range(1, 13))
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'eda_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ EDA visualization saved to '{output_path}'")
        plt.close()
        
        # Print summary statistics
        print("\nSummary Statistics:")
        print(self.data['demand'].describe())
        
    def seasonal_decomposition(self):
        """
        Decompose time series into:
        - Trend
        - Seasonal
        - Residual components
        """
        print("\n" + "="*60)
        print("SEASONAL DECOMPOSITION")
        print("="*60)
        
        # Set date as index
        ts_data = self.data.set_index('date')['demand']
        
        # Perform decomposition
        decomposition = seasonal_decompose(ts_data, model='additive', period=365)
        
        # Plot
        fig, axes = plt.subplots(4, 1, figsize=(16, 12))
        fig.suptitle('Time Series Decomposition (Additive Model)', fontsize=16, fontweight='bold')
        
        decomposition.observed.plot(ax=axes[0], title='Original Time Series')
        axes[0].set_ylabel('Demand')
        
        decomposition.trend.plot(ax=axes[1], title='Trend Component')
        axes[1].set_ylabel('Trend')
        
        decomposition.seasonal.plot(ax=axes[2], title='Seasonal Component')
        axes[2].set_ylabel('Seasonality')
        
        decomposition.resid.plot(ax=axes[3], title='Residual Component')
        axes[3].set_ylabel('Residuals')
        
        for ax in axes:
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'seasonal_decomposition.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Seasonal decomposition saved to '{output_path}'")
        plt.close()
    
    def train_ml_models(self, test_size=0.2):
        """
        Train multiple ML models:
        - Random Forest
        - Gradient Boosting
        - Linear Regression
        """
        print("\n" + "="*60)
        print("TRAINING MACHINE LEARNING MODELS")
        print("="*60)
        
        # Prepare features
        df = self.data_with_features.copy()
        
        # Define features (exclude date and target)
        feature_cols = [col for col in df.columns if col not in ['date', 'demand']]
        X = df[feature_cols]
        y = df['demand']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Store test data for later use
        self.X_test = X_test
        self.y_test = y_test
        self.test_dates = df.loc[X_test.index, 'date'].reset_index(drop=True)
        
        # 1. Random Forest
        print("\n1. Training Random Forest...")
        rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        
        self.models['Random Forest'] = rf_model
        self.predictions['Random Forest'] = rf_pred
        self.feature_importance['Random Forest'] = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   MAE: {mean_absolute_error(y_test, rf_pred):.2f}")
        print(f"   RMSE: {np.sqrt(mean_squared_error(y_test, rf_pred)):.2f}")
        print(f"   R²: {r2_score(y_test, rf_pred):.4f}")
        
        # 2. Gradient Boosting
        print("\n2. Training Gradient Boosting...")
        gb_model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        gb_model.fit(X_train, y_train)
        gb_pred = gb_model.predict(X_test)
        
        self.models['Gradient Boosting'] = gb_model
        self.predictions['Gradient Boosting'] = gb_pred
        self.feature_importance['Gradient Boosting'] = pd.DataFrame({
            'feature': feature_cols,
            'importance': gb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"   MAE: {mean_absolute_error(y_test, gb_pred):.2f}")
        print(f"   RMSE: {np.sqrt(mean_squared_error(y_test, gb_pred)):.2f}")
        print(f"   R²: {r2_score(y_test, gb_pred):.4f}")
        
        # 3. Linear Regression
        print("\n3. Training Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(X_train_scaled, y_train)
        lr_pred = lr_model.predict(X_test_scaled)
        
        self.models['Linear Regression'] = lr_model
        self.predictions['Linear Regression'] = lr_pred
        
        print(f"   MAE: {mean_absolute_error(y_test, lr_pred):.2f}")
        print(f"   RMSE: {np.sqrt(mean_squared_error(y_test, lr_pred)):.2f}")
        print(f"   R²: {r2_score(y_test, lr_pred):.4f}")
        
    def train_sarima(self, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
        """
        Train SARIMA time series model
        """
        print("\n4. Training SARIMA Time Series Model...")
        
        # Use the same data as ML models (data_with_features)
        ts_data = self.data_with_features.set_index('date')['demand']
        
        # Use same split size as ML models
        train_size = len(ts_data) - len(self.y_test)
        train, test = ts_data[:train_size], ts_data[train_size:]
        
        # Fit SARIMA
        model = SARIMAX(
            train,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        
        sarima_fit = model.fit(disp=False)
        
        # Forecast - ensure same length as other models
        sarima_pred = sarima_fit.forecast(steps=len(self.y_test))
        
        self.models['SARIMA'] = sarima_fit
        self.predictions['SARIMA'] = sarima_pred.values
        
        print(f"   MAE: {mean_absolute_error(self.y_test, sarima_pred):.2f}")
        print(f"   RMSE: {np.sqrt(mean_squared_error(self.y_test, sarima_pred)):.2f}")
        print(f"   R²: {r2_score(self.y_test, sarima_pred):.4f}")
        
    def plot_feature_importance(self):
        """
        Visualize feature importance for tree-based models
        """
        print("\n" + "="*60)
        print("FEATURE IMPORTANCE ANALYSIS")
        print("="*60)
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Feature Importance Comparison', fontsize=16, fontweight='bold')
        
        # Random Forest
        top_features_rf = self.feature_importance['Random Forest'].head(15)
        axes[0].barh(range(len(top_features_rf)), top_features_rf['importance'].values)
        axes[0].set_yticks(range(len(top_features_rf)))
        axes[0].set_yticklabels(top_features_rf['feature'].values)
        axes[0].set_xlabel('Importance')
        axes[0].set_title('Random Forest - Top 15 Features', fontweight='bold')
        axes[0].invert_yaxis()
        axes[0].grid(True, alpha=0.3)
        
        # Gradient Boosting
        top_features_gb = self.feature_importance['Gradient Boosting'].head(15)
        axes[1].barh(range(len(top_features_gb)), top_features_gb['importance'].values)
        axes[1].set_yticks(range(len(top_features_gb)))
        axes[1].set_yticklabels(top_features_gb['feature'].values)
        axes[1].set_xlabel('Importance')
        axes[1].set_title('Gradient Boosting - Top 15 Features', fontweight='bold')
        axes[1].invert_yaxis()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'feature_importance.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Feature importance plot saved to '{output_path}'")
        plt.close()
    
    def compare_models(self):
        """
        Compare all models' performance
        """
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        # Calculate metrics for each model
        results = []
        for model_name, predictions in self.predictions.items():
            mae = mean_absolute_error(self.y_test, predictions)
            rmse = np.sqrt(mean_squared_error(self.y_test, predictions))
            r2 = r2_score(self.y_test, predictions)
            mape = np.mean(np.abs((self.y_test.values - predictions) / self.y_test.values)) * 100
            
            results.append({
                'Model': model_name,
                'MAE': mae,
                'RMSE': rmse,
                'R²': r2,
                'MAPE (%)': mape
            })
        
        results_df = pd.DataFrame(results)
        print("\n" + results_df.to_string(index=False))
        
        # Save to file
        output_path = os.path.join(self.output_dir, 'model_comparison.csv')
        results_df.to_csv(output_path, index=False)
        print(f"\n✓ Model comparison saved to '{output_path}'")
        
        # Visualization
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        models = results_df['Model'].values
        x = np.arange(len(models))
        width = 0.6
        
        # MAE
        axes[0, 0].bar(x, results_df['MAE'], width, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Mean Absolute Error (MAE)', fontweight='bold')
        axes[0, 0].set_ylabel('MAE')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 0].grid(True, alpha=0.3)
        
        # RMSE
        axes[0, 1].bar(x, results_df['RMSE'], width, color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('Root Mean Square Error (RMSE)', fontweight='bold')
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(models, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # R²
        axes[1, 0].bar(x, results_df['R²'], width, color='lightgreen', edgecolor='black')
        axes[1, 0].set_title('R² Score', fontweight='bold')
        axes[1, 0].set_ylabel('R²')
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(models, rotation=45, ha='right')
        axes[1, 0].grid(True, alpha=0.3)
        
        # MAPE
        axes[1, 1].bar(x, results_df['MAPE (%)'], width, color='gold', edgecolor='black')
        axes[1, 1].set_title('Mean Absolute Percentage Error (MAPE)', fontweight='bold')
        axes[1, 1].set_ylabel('MAPE (%)')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(models, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'model_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Model comparison plot saved to '{output_path}'")
        plt.close()
        
        return results_df
    
    def plot_predictions(self):
        """
        Plot actual vs predicted values for all models
        """
        print("\n" + "="*60)
        print("PREDICTIONS VISUALIZATION")
        print("="*60)
        
        n_models = len(self.predictions)
        fig, axes = plt.subplots(n_models, 1, figsize=(16, 4*n_models))
        if n_models == 1:
            axes = [axes]
        
        fig.suptitle('Actual vs Predicted Demand', fontsize=16, fontweight='bold')
        
        for idx, (model_name, predictions) in enumerate(self.predictions.items()):
            axes[idx].plot(self.test_dates, self.y_test.values, 
                          label='Actual', linewidth=2, alpha=0.7, color='blue')
            axes[idx].plot(self.test_dates, predictions, 
                          label='Predicted', linewidth=2, alpha=0.7, color='red', linestyle='--')
            axes[idx].set_title(f'{model_name}', fontweight='bold')
            axes[idx].set_xlabel('Date')
            axes[idx].set_ylabel('Demand')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'predictions_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Predictions plot saved to '{output_path}'")
        plt.close()
    
    def forecast_future(self, days=30, model_name='Random Forest'):
        """
        Forecast future demand for specified number of days
        """
        print("\n" + "="*60)
        print(f"FORECASTING NEXT {days} DAYS")
        print("="*60)
        
        # Get the last date in dataset
        last_date = self.data['date'].max()
        future_dates = pd.date_range(start=last_date + timedelta(days=1), 
                                     periods=days, freq='D')
        
        # Create future dataframe
        future_df = pd.DataFrame({'date': future_dates})
        
        # Add features
        future_df['day'] = future_df['date'].dt.day
        future_df['month'] = future_df['date'].dt.month
        future_df['year'] = future_df['date'].dt.year
        future_df['day_of_week'] = future_df['date'].dt.dayofweek
        future_df['quarter'] = future_df['date'].dt.quarter
        future_df['week_of_year'] = future_df['date'].dt.isocalendar().week
        future_df['is_weekend'] = (future_df['day_of_week'] >= 5).astype(int)
        future_df['month_sin'] = np.sin(2 * np.pi * future_df['month'] / 12)
        future_df['month_cos'] = np.cos(2 * np.pi * future_df['month'] / 12)
        future_df['day_sin'] = np.sin(2 * np.pi * future_df['day'] / 31)
        future_df['day_cos'] = np.cos(2 * np.pi * future_df['day'] / 31)
        future_df['promotion'] = 0  # Assume no promotions
        
        # For lag features, use recent historical data
        recent_demand = self.data['demand'].tail(30).values
        
        # Simple approach: use last known values for lag features
        for lag in [1, 7, 14, 30]:
            if lag <= len(recent_demand):
                future_df[f'demand_lag_{lag}'] = recent_demand[-lag]
            else:
                future_df[f'demand_lag_{lag}'] = recent_demand[-1]
        
        # Rolling features (use recent historical mean/std)
        for window in [7, 14, 30]:
            if window <= len(recent_demand):
                future_df[f'demand_rolling_mean_{window}'] = recent_demand[-window:].mean()
                future_df[f'demand_rolling_std_{window}'] = recent_demand[-window:].std()
            else:
                future_df[f'demand_rolling_mean_{window}'] = recent_demand.mean()
                future_df[f'demand_rolling_std_{window}'] = recent_demand.std()
        
        # Get features in same order as training
        feature_cols = [col for col in self.data_with_features.columns 
                       if col not in ['date', 'demand']]
        X_future = future_df[feature_cols]
        
        # Make predictions
        model = self.models[model_name]
        future_predictions = model.predict(X_future)
        
        # Create results dataframe
        forecast_df = pd.DataFrame({
            'date': future_dates,
            'predicted_demand': future_predictions.round(0).astype(int)
        })
        
        print(f"\n✓ Forecast generated using {model_name}")
        print(f"\nFirst 10 days forecast:")
        print(forecast_df.head(10).to_string(index=False))
        
        # Save to CSV
        output_path = os.path.join(self.output_dir, 'forecast_results.csv')
        forecast_df.to_csv(output_path, index=False)
        print(f"\n✓ Full forecast saved to '{output_path}'")
        
        # Visualization
        fig, ax = plt.subplots(figsize=(16, 6))
        
        # Plot recent historical data
        recent_data = self.data.tail(60)
        ax.plot(recent_data['date'], recent_data['demand'], 
               label='Historical Demand', linewidth=2, color='blue', alpha=0.7)
        
        # Plot forecast
        ax.plot(forecast_df['date'], forecast_df['predicted_demand'],
               label='Forecast', linewidth=2, color='red', linestyle='--', alpha=0.7)
        
        # Add vertical line at forecast start
        ax.axvline(x=last_date, color='green', linestyle=':', linewidth=2, 
                  label='Forecast Start')
        
        ax.set_title(f'Demand Forecast - Next {days} Days ({model_name})', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Demand (units)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'future_forecast.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Forecast visualization saved to '{output_path}'")
        plt.close()
        
        return forecast_df
    
    def generate_report(self):
        """
        Generate a comprehensive text report
        """
        print("\n" + "="*60)
        print("GENERATING ANALYSIS REPORT")
        print("="*60)
        
        report = []
        report.append("="*70)
        report.append("DEMAND FORECASTING ANALYSIS REPORT")
        report.append("="*70)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("\n" + "-"*70)
        report.append("1. DATA SUMMARY")
        report.append("-"*70)
        report.append(f"Total records: {len(self.data):,}")
        report.append(f"Date range: {self.data['date'].min().date()} to {self.data['date'].max().date()}")
        report.append(f"\nDemand Statistics:")
        report.append(f"  Mean: {self.data['demand'].mean():.2f}")
        report.append(f"  Median: {self.data['demand'].median():.2f}")
        report.append(f"  Std Dev: {self.data['demand'].std():.2f}")
        report.append(f"  Min: {self.data['demand'].min():.2f}")
        report.append(f"  Max: {self.data['demand'].max():.2f}")
        
        report.append("\n" + "-"*70)
        report.append("2. MODEL PERFORMANCE")
        report.append("-"*70)
        for model_name, predictions in self.predictions.items():
            mae = mean_absolute_error(self.y_test, predictions)
            rmse = np.sqrt(mean_squared_error(self.y_test, predictions))
            r2 = r2_score(self.y_test, predictions)
            mape = np.mean(np.abs((self.y_test.values - predictions) / self.y_test.values)) * 100
            
            report.append(f"\n{model_name}:")
            report.append(f"  MAE:  {mae:.2f}")
            report.append(f"  RMSE: {rmse:.2f}")
            report.append(f"  R²:   {r2:.4f}")
            report.append(f"  MAPE: {mape:.2f}%")
        
        if 'Random Forest' in self.feature_importance:
            report.append("\n" + "-"*70)
            report.append("3. TOP 10 IMPORTANT FEATURES (Random Forest)")
            report.append("-"*70)
            top_features = self.feature_importance['Random Forest'].head(10)
            for idx, row in top_features.iterrows():
                report.append(f"  {row['feature']:30s}: {row['importance']:.4f}")
        
        report.append("\n" + "-"*70)
        report.append("4. KEY INSIGHTS")
        report.append("-"*70)
        
        # Find best model
        best_model = min(self.predictions.items(), 
                        key=lambda x: mean_absolute_error(self.y_test, x[1]))
        report.append(f"\n• Best performing model: {best_model[0]}")
        report.append(f"  (MAE: {mean_absolute_error(self.y_test, best_model[1]):.2f})")
        
        # Weekly pattern
        daily_avg = self.data.copy()
        daily_avg['day_of_week'] = daily_avg['date'].dt.dayofweek
        day_demand = daily_avg.groupby('day_of_week')['demand'].mean()
        peak_day = day_demand.idxmax()
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        report.append(f"\n• Highest demand day: {day_names[peak_day]}")
        report.append(f"  (Average: {day_demand[peak_day]:.1f} units)")
        
        # Monthly pattern
        monthly_avg = self.data.copy()
        monthly_avg['month'] = monthly_avg['date'].dt.month
        month_demand = monthly_avg.groupby('month')['demand'].mean()
        peak_month = month_demand.idxmax()
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        report.append(f"\n• Highest demand month: {month_names[peak_month-1]}")
        report.append(f"  (Average: {month_demand[peak_month]:.1f} units)")
        
        report.append("\n" + "="*70)
        report.append("END OF REPORT")
        report.append("="*70)
        
        # Save report
        report_text = '\n'.join(report)
        output_path = os.path.join(self.output_dir, 'analysis_report.txt')
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n✓ Report saved to '{output_path}'")


def main():
    """
    Main execution function
    """
    print("\n" + "="*70)
    print("="*18 + " SMART DEMAND FORECASTING SYSTEM " + "="*19)
    print("="*70)
    print("\nRetail/E-commerce Demand Prediction with ML & Time-Series Analysis")
    print("-"*70)
    
    # Initialize forecaster
    forecaster = DemandForecaster()
    
    # Generate sample data
    forecaster.generate_sample_data(days=1050)
    
    # Exploratory analysis
    forecaster.exploratory_analysis()
    
    # Seasonal decomposition
    forecaster.seasonal_decomposition()
    
    # Add features
    forecaster.add_features()
    
    # Train models
    forecaster.train_ml_models()
    forecaster.train_sarima()
    
    # Feature importance
    forecaster.plot_feature_importance()
    
    # Compare models
    forecaster.compare_models()
    
    # Plot predictions
    forecaster.plot_predictions()
    
    # Future forecast
    forecaster.forecast_future(days=30, model_name='Random Forest')
    
    # Generate report
    forecaster.generate_report()
    
    print("\n" + "="*70)
    print("✓ ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\nAll outputs saved to: '{forecaster.output_dir}/' directory")
    print("\nGenerated files:")
    print("  • eda_analysis.png - Exploratory data analysis")
    print("  • seasonal_decomposition.png - Time series decomposition")
    print("  • feature_importance.png - Feature importance plots")
    print("  • model_comparison.png - Model performance comparison")
    print("  • model_comparison.csv - Detailed metrics")
    print("  • predictions_comparison.png - Actual vs predicted")
    print("  • future_forecast.png - 30-day forecast")
    print("  • forecast_results.csv - Forecast data")
    print("  • analysis_report.txt - Complete analysis report")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()