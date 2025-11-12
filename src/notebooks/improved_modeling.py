"""
Advanced Coral Bleaching Prediction Model
==========================================
This script implements several improvements over the baseline model:
1. Feature engineering (interactions, polynomials)
2. Advanced ensemble methods (stacking, voting)
3. Better hyperparameter tuning with RandomizedSearchCV
4. LightGBM and CatBoost models
5. Feature importance analysis
"""

import os
import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                              VotingRegressor, StackingRegressor, ExtraTreesRegressor)
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import randint, uniform
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*80)
print("IMPROVED CORAL BLEACHING PREDICTION MODEL")
print("="*80)

# ============================================================================
# STEP 1: Load Data
# ============================================================================
print("\n[1/12] Loading data...")

df_cleaned = pd.read_csv('../data/coral_students_cleaned.csv')
df_blinded = pd.read_csv('../data/coral_students_blinded.csv', on_bad_lines='skip')

# Clean up any 'Unnamed: 0' columns
if 'Unnamed: 0' in df_cleaned.columns:
    df_cleaned = df_cleaned.drop(columns=['Unnamed: 0'])
if 'Unnamed: 0' in df_blinded.columns:
    df_blinded = df_blinded.drop(columns=['Unnamed: 0'])

print(f"✓ Cleaned data loaded: {df_cleaned.shape}")
print(f"✓ Blinded data loaded: {df_blinded.shape}")

target_col = 'Percent_Bleached'
categorical_cols = ['Exposure']
exclude_cols = ['Sample_ID', 'Site_ID', target_col] + categorical_cols
numeric_cols = [col for col in df_cleaned.columns 
                if df_cleaned[col].dtype in [np.float64, np.int64] 
                and col not in exclude_cols]

print(f"✓ Numeric features: {len(numeric_cols)}")
print(f"✓ Categorical features: {len(categorical_cols)}")

# ============================================================================
# STEP 2: Advanced Feature Engineering
# ============================================================================
print("\n[2/12] Creating engineered features...")

def create_features(df):
    """Create additional features from existing ones"""
    df_new = df.copy()
    
    # Temperature-related features
    if 'Temperature_Mean' in df.columns and 'Temperature_Maximum' in df.columns:
        df_new['Temp_Range'] = df['Temperature_Maximum'] - df['Temperature_Minimum']
        df_new['Temp_Deviation'] = df['Temperature_Mean'] - df['ClimSST']
    
    # SSTA (Sea Surface Temperature Anomaly) aggregations
    if 'SSTA_DHW' in df.columns and 'SSTA_Frequency' in df.columns:
        df_new['SSTA_DHW_per_Freq'] = df['SSTA_DHW'] / (df['SSTA_Frequency'] + 1)
        df_new['SSTA_Intensity'] = df['SSTA_DHW'] * df['SSTA_Frequency']
    
    # TSA (Thermal Stress Anomaly) aggregations
    if 'TSA_DHW' in df.columns and 'TSA_Frequency' in df.columns:
        df_new['TSA_DHW_per_Freq'] = df['TSA_DHW'] / (df['TSA_Frequency'] + 1)
        df_new['TSA_Intensity'] = df['TSA_DHW'] * df['TSA_Frequency']
    
    # Environmental stress combinations
    if 'Depth_m' in df.columns and 'Turbidity' in df.columns:
        df_new['Depth_Turbidity'] = df['Depth_m'] * df['Turbidity']
    
    if 'Windspeed' in df.columns and 'Temperature_Mean' in df.columns:
        df_new['Wind_Temp_Interaction'] = df['Windspeed'] * df['Temperature_Mean']
    
    # Cyclone and temperature stress
    if 'Cyclone_Frequency' in df.columns and 'SSTA_DHW' in df.columns:
        df_new['Cyclone_SSTA_Interaction'] = df['Cyclone_Frequency'] * df['SSTA_DHW']
    
    return df_new

# Apply feature engineering
df_cleaned_fe = create_features(df_cleaned)
df_blinded_fe = create_features(df_blinded)

# Update numeric columns list with new features
new_features = [col for col in df_cleaned_fe.columns 
                if col not in df_cleaned.columns and col != target_col]
numeric_cols_fe = numeric_cols + new_features

print(f"✓ Created {len(new_features)} new features")
print(f"  New features: {new_features[:5]}..." if len(new_features) > 5 else f"  New features: {new_features}")

# ============================================================================
# STEP 3: Data Splitting
# ============================================================================
print("\n[3/12] Splitting data...")

X = df_cleaned_fe[numeric_cols_fe + categorical_cols]
y = df_cleaned_fe[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.25,  # Reduced test size to have more training data
    random_state=42
)

print(f"✓ Train set: {X_train.shape}")
print(f"✓ Test set: {X_test.shape}")

# ============================================================================
# STEP 4: Build Enhanced Preprocessing Pipeline
# ============================================================================
print("\n[4/12] Building preprocessing pipeline...")

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols_fe),
        ('cat', categorical_transformer, categorical_cols)
    ])

print("✓ Preprocessing pipeline created")

# ============================================================================
# STEP 5: Define Advanced Models
# ============================================================================
print("\n[5/12] Defining advanced models...")

models = {
    'Random Forest': RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    ),
    'Extra Trees': ExtraTreesRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    ),
    'XGBoost': xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0.1,
        min_child_weight=1,
        random_state=42,
        n_jobs=-1,
        verbosity=0
    ),
    'LightGBM': lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=7,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1
    ),
    'Gradient Boosting': GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        random_state=42
    )
}

print(f"✓ Models defined: {len(models)}")
for name in models.keys():
    print(f"  - {name}")

# ============================================================================
# STEP 6: Hyperparameter Tuning for Individual Models
# ============================================================================
print("\n[6/12] Hyperparameter tuning for individual models...")
print("="*80)

tuned_models = {}
results = []

# Define parameter distributions for each model
param_grids = {
    'Random Forest': {
        'model__n_estimators': randint(150, 300),
        'model__max_depth': randint(15, 30),
        'model__min_samples_split': randint(2, 10),
        'model__min_samples_leaf': randint(1, 5),
        'model__max_features': ['sqrt', 'log2']
    },
    'Extra Trees': {
        'model__n_estimators': randint(150, 300),
        'model__max_depth': randint(15, 30),
        'model__min_samples_split': randint(2, 10),
        'model__min_samples_leaf': randint(1, 5),
    },
    'XGBoost': {
        'model__n_estimators': randint(150, 300),
        'model__learning_rate': uniform(0.01, 0.09),
        'model__max_depth': randint(5, 10),
        'model__subsample': uniform(0.7, 0.29),
        'model__colsample_bytree': uniform(0.7, 0.29),
        'model__gamma': uniform(0, 0.5),
    },
    'LightGBM': {
        'model__n_estimators': randint(150, 300),
        'model__learning_rate': uniform(0.01, 0.09),
        'model__max_depth': randint(5, 10),
        'model__num_leaves': randint(20, 50),
        'model__subsample': uniform(0.7, 0.29),
    },
    'Gradient Boosting': {
        'model__n_estimators': randint(150, 300),
        'model__learning_rate': uniform(0.01, 0.09),
        'model__max_depth': randint(3, 8),
        'model__subsample': uniform(0.7, 0.29),
    }
}

for name, model in models.items():
    print(f"\nTuning {name}...")
    
    # Create pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('variance_filter', VarianceThreshold(threshold=0.01)),
        ('model', model)
    ])
    
    # Tune with RandomizedSearchCV
    random_search = RandomizedSearchCV(
        pipeline,
        param_grids[name],
        n_iter=20,  # 20 iterations per model
        cv=5,
        scoring='neg_mean_absolute_error',
        n_jobs=-1,
        random_state=42,
        verbose=0
    )
    
    random_search.fit(X_train, y_train)
    
    # Store best model
    best_pipeline = random_search.best_estimator_
    tuned_models[name] = best_pipeline
    
    # Predictions
    y_train_pred = best_pipeline.predict(X_train)
    y_test_pred = best_pipeline.predict(X_test)
    
    # Metrics
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    results.append({
        'Model': name,
        'Train_MAE': train_mae,
        'Test_MAE': test_mae,
        'Train_R2': train_r2,
        'Test_R2': test_r2,
        'Overfit_Gap': train_mae - test_mae
    })
    
    print(f"  ✓ Best params: {random_search.best_params_}")
    print(f"  ✓ Test MAE: {test_mae:.3f}% | Test R²: {test_r2:.3f}")

# Display results
print("\n" + "="*80)
print("[7/12] TUNED INDIVIDUAL MODEL RESULTS")
print("="*80)
results_df = pd.DataFrame(results).sort_values('Test_MAE')
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]['Model']
best_test_mae = results_df.iloc[0]['Test_MAE']
best_test_r2 = results_df.iloc[0]['Test_R2']

print(f"\n🏆 BEST TUNED MODEL: {best_model_name}")
print(f"   Test MAE: {best_test_mae:.3f}%")
print(f"   Test R²: {best_test_r2:.3f}")

# ============================================================================
# STEP 8: Create Ensemble Models (Using Tuned Models)
# ============================================================================
print("\n[8/12] Creating ensemble models using tuned base models...")

# Voting Regressor (simple averaging) - Using pre-trained tuned models
voting_estimators = [
    ('rf', tuned_models['Random Forest']),
    ('xgb', tuned_models['XGBoost']),
    ('lgb', tuned_models['LightGBM']),
]

print("Building Voting Regressor from tuned models...")
voting_reg = VotingRegressor(estimators=voting_estimators, n_jobs=-1)
voting_reg.fit(X_train, y_train)

y_test_pred_voting = voting_reg.predict(X_test)
voting_mae = mean_absolute_error(y_test, y_test_pred_voting)
voting_r2 = r2_score(y_test, y_test_pred_voting)

print(f"✓ Voting Regressor - Test MAE: {voting_mae:.3f}% | Test R²: {voting_r2:.3f}")

# Stacking Regressor (meta-learner) - Using tuned individual models as base
print("\nBuilding Stacking Regressor from tuned models...")

# Extract the actual model objects from tuned pipelines
base_estimators = [
    ('rf', tuned_models['Random Forest'].named_steps['model']),
    ('xgb', tuned_models['XGBoost'].named_steps['model']),
    ('lgb', tuned_models['LightGBM'].named_steps['model']),
    ('et', tuned_models['Extra Trees'].named_steps['model'])
]

stacking_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('stacker', StackingRegressor(
        estimators=base_estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1
    ))
])

stacking_pipeline.fit(X_train, y_train)

y_test_pred_stacking = stacking_pipeline.predict(X_test)
stacking_mae = mean_absolute_error(y_test, y_test_pred_stacking)
stacking_r2 = r2_score(y_test, y_test_pred_stacking)

print(f"✓ Stacking Regressor - Test MAE: {stacking_mae:.3f}% | Test R²: {stacking_r2:.3f}")

# ============================================================================
# STEP 8: Compare All Models (Individual + Ensemble)
# ============================================================================
print("\n[9/12] FINAL MODEL COMPARISON (Including Ensembles)")
print("="*80)

ensemble_results = results_df.copy()
ensemble_results = pd.concat([
    ensemble_results,
    pd.DataFrame([{
        'Model': 'Voting Ensemble',
        'Test_MAE': voting_mae,
        'Test_R2': voting_r2
    }]),
    pd.DataFrame([{
        'Model': 'Stacking Ensemble',
        'Test_MAE': stacking_mae,
        'Test_R2': stacking_r2
    }])
], ignore_index=True)

ensemble_results = ensemble_results.sort_values('Test_MAE')
print(ensemble_results[['Model', 'Test_MAE', 'Test_R2']].to_string(index=False))

final_best_model = ensemble_results.iloc[0]['Model']
final_best_mae = ensemble_results.iloc[0]['Test_MAE']
final_best_r2 = ensemble_results.iloc[0]['Test_R2']

print(f"\n🏆 BEST OVERALL MODEL: {final_best_model}")
print(f"   Test MAE: {final_best_mae:.3f}%")
print(f"   Test R²: {final_best_r2:.3f}")

# ============================================================================
# STEP 10: Select Final Model
# ============================================================================
print(f"\n[10/12] Selecting final model...")

if 'Stacking' in final_best_model:
    print("✓ Using Stacking Ensemble as final model")
    final_pipeline = stacking_pipeline
    
elif 'Voting' in final_best_model:
    print("✓ Using Voting Ensemble as final model")
    final_pipeline = voting_reg
    
else:
    print(f"✓ Using tuned {final_best_model} as final model")
    final_pipeline = tuned_models[final_best_model]

# Final evaluation
y_final_pred = final_pipeline.predict(X_test)
final_mae = mean_absolute_error(y_test, y_final_pred)
final_r2 = r2_score(y_test, y_final_pred)

print(f"\nFinal Model Performance:")
print(f"  Test MAE: {final_mae:.3f}%")
print(f"  Test R²: {final_r2:.3f}")

# ============================================================================
# STEP 10: Generate Predictions for Blinded Dataset
# ============================================================================
print("\n[11/12] Generating predictions for blinded dataset...")

X_blinded = df_blinded_fe[numeric_cols_fe + categorical_cols]
blinded_predictions = final_pipeline.predict(X_blinded)
blinded_predictions = np.clip(blinded_predictions, 0, 100)

submission_df = pd.DataFrame({
    'Sample_ID': df_blinded['Sample_ID'],
    'Site_ID': df_blinded['Site_ID'],
    'Predicted_Percent_Bleached': blinded_predictions
})

print(f"\n✓ Predictions generated for {len(submission_df)} samples")
print(f"\nPrediction statistics:")
print(submission_df['Predicted_Percent_Bleached'].describe())

# Save predictions
os.makedirs('../results', exist_ok=True)
submission_df.to_csv('../results/improved_blinded_predictions.csv', index=False)
print("\n✓ Predictions saved to: ../results/improved_blinded_predictions.csv")

# ============================================================================
# STEP 12: Feature Importance Analysis
# ============================================================================
print("\n[12/12] Analyzing feature importance...")

try:
    # Get feature names after preprocessing
    feature_names = (numeric_cols_fe + 
                    list(preprocessor.named_transformers_['cat']
                         .named_steps['onehot']
                         .get_feature_names_out(categorical_cols)))
    
    # Extract feature importances from the model
    if hasattr(final_pipeline, 'named_steps') and 'model' in final_pipeline.named_steps:
        model = final_pipeline.named_steps['model']
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            print("\nTop 15 Most Important Features:")
            print(feature_importance_df.head(15).to_string(index=False))
            
            # Save feature importance
            feature_importance_df.to_csv('../results/feature_importance.csv', index=False)
            print("\n✓ Feature importance saved to: ../results/feature_importance.csv")
        else:
            print("\n✓ Model doesn't provide feature importances (ensemble meta-learner)")
    else:
        print("\n✓ Feature importance not available for this model type")
        
except Exception as e:
    print(f"\n⚠ Could not extract feature importance: {e}")

print("\n" + "="*80)
print("✓ MODELING COMPLETE!")
print("="*80)
print(f"\nFinal Model: {final_best_model}")
print(f"Best Test MAE: {final_best_mae:.3f}%")
print(f"Best Test R²: {final_best_r2:.3f}")
print(f"\nPredictions saved to: ../results/improved_blinded_predictions.csv")
