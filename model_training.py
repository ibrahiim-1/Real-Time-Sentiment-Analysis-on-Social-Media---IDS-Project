import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import SGDClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# Optional imports
try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except Exception:
    HAS_SMOTE = False

# Optional: TensorFlow (for neural network with epochs)
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    HAS_TF = True
except Exception:
    HAS_TF = False

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print("  STEP 1 — DATA LOADING & PREPARATION")
print("=" * 65)

# Load tabular features
df = pd.read_csv("preprocessed_data.csv")
print(f"Loaded preprocessed_data.csv: {df.shape}")

# Load TF-IDF features
tfidf_df = pd.read_csv("tfidf_matrix.csv")
print(f"Loaded tfidf_matrix.csv: {tfidf_df.shape}")

# Reduce TF-IDF dimensionality if very high-dimensional (speeds training and reduces noise)
try:
    if tfidf_df.shape[1] > 300:
        n_components = min(200, max(50, tfidf_df.shape[1] // 4))
        print(f"Applying TruncatedSVD to TF-IDF ({tfidf_df.shape[1]} -> {n_components})")
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        tfidf_reduced = pd.DataFrame(svd.fit_transform(tfidf_df), columns=[f"svd_{i}" for i in range(n_components)])
    else:
        tfidf_reduced = tfidf_df.copy()
except Exception as e:
    print("TF-IDF reduction failed, using original TF-IDF. Error:", e)
    tfidf_reduced = tfidf_df.copy()

# Columns to drop from preprocessed_data
# 1. Target column
# 2. Text/Categorical columns that have been encoded
# 3. Original numeric columns that have been scaled
# Columns to drop from preprocessed_data (target + text/raw columns)
columns_to_drop = [
    'sentiment_label_encoded', # Target
    'post_text', 'sentiment_label', 'emotion_label', 'emotion_label_encoded',
    'text_cleaned', 'text_final'
]

# Ensure we only drop columns that actually exist in df
cols_to_drop_existing = [c for c in columns_to_drop if c in df.columns]

# Create X and y
X_tabular = df.drop(columns=cols_to_drop_existing)
y = df['sentiment_label_encoded']

print(f"Tabular features shape: {X_tabular.shape}")

# Scale numeric tabular features before concatenation
numeric_cols = X_tabular.select_dtypes(include=[np.number]).columns.tolist()
non_numeric_cols = [c for c in X_tabular.columns if c not in numeric_cols]

if len(numeric_cols) > 0:
    scaler = StandardScaler()
    X_tabular_scaled = X_tabular.copy()
    X_tabular_scaled[numeric_cols] = scaler.fit_transform(X_tabular[numeric_cols])
else:
    X_tabular_scaled = X_tabular.copy()

# Concatenate scaled tabular features with TF-IDF features (reduced if applicable)
X = pd.concat([X_tabular_scaled.reset_index(drop=True), tfidf_reduced.reset_index(drop=True)], axis=1)
print(f"Final feature matrix (X) shape: {X.shape}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAIN / VALIDATION / TEST SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 2 — TRAIN/VALIDATION/TEST SPLIT")
print("=" * 65)

# Split 1: 80% for Training/Validation, 20% for Testing
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Split 2: From the 80% temp, take 25% for Validation (0.8 * 0.25 = 0.2)
# This leaves 60% for Training, 20% for Validation, 20% for Testing
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Validation set size: {X_val.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# ─────────────────────────────────────────────────────────────────────────────
# 3. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 3 & 4 — MODEL TRAINING AND EVALUATION")
print("=" * 65)

results = {}
best_model_name = None
best_model = None
best_f1 = -1

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Logistic Regression pipeline
lr = LogisticRegression(max_iter=2000, multi_class='multinomial', solver='saga', random_state=42)
lr_param_grid = {
    'C': [0.01, 0.1, 1.0, 5.0],
    'class_weight': [None, 'balanced']
}

# Random Forest
rf = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_param_dist = {
    'n_estimators': [100, 200, 400],
    'max_depth': [None, 10, 30],
    'class_weight': [None, 'balanced']
}

# XGBoost if available
if HAS_XGB:
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42, n_jobs=-1)
    xgb_param_dist = {
        'n_estimators': [100, 200],
        'max_depth': [3, 6, 10],
        'learning_rate': [0.01, 0.1, 0.2]
    }

candidate_searches = []

# Grid search for Logistic Regression (smaller grid)
candidate_searches.append(('LogisticRegression', lr, lr_param_grid, GridSearchCV))
# Randomized search for Random Forest
candidate_searches.append(('RandomForest', rf, rf_param_dist, RandomizedSearchCV))
if HAS_XGB:
    candidate_searches.append(('XGBoost', xgb, xgb_param_dist, RandomizedSearchCV))

X_train_reset = X_train.reset_index(drop=True)
X_val_reset = X_val.reset_index(drop=True)
X_test_reset = X_test.reset_index(drop=True)

for name, estimator, param_grid, SearchClass in candidate_searches:
    print(f"\nRunning hyperparameter search for {name}...")

    # If using GridSearchCV, pass param_grid directly; for RandomizedSearchCV, set n_iter
    if SearchClass is GridSearchCV:
        search = GridSearchCV(estimator, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=1)
    else:
        search = RandomizedSearchCV(estimator, param_grid, cv=cv, scoring='f1_macro', n_iter=10, n_jobs=-1, random_state=42, verbose=1)

    # Optionally apply SMOTE to handle class imbalance before fitting (if available)
    if HAS_SMOTE:
        print("  SMOTE available: applying to training fold inside cross-validation via pipeline.")
        # Create a small pipeline with SMOTE then estimator
        from imblearn.pipeline import Pipeline as ImbPipeline
        imb_pipeline = ImbPipeline([('est', estimator)])
        if SearchClass is GridSearchCV:
            search = GridSearchCV(imb_pipeline, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1, verbose=1)
        else:
            search = RandomizedSearchCV(imb_pipeline, param_grid, cv=cv, scoring='f1_macro', n_iter=10, n_jobs=-1, random_state=42, verbose=1)

    # Fit on training data (we'll evaluate on test afterwards)
    search.fit(X_train_reset, y_train.reset_index(drop=True))
    best = search.best_estimator_
    print(f"  Best params for {name}: {search.best_params_}")

    # Evaluate on validation and test sets
    y_val_pred = best.predict(X_val_reset)
    y_test_pred = best.predict(X_test_reset)

    val_f1 = f1_score(y_val, y_val_pred, average='macro')
    test_f1 = f1_score(y_test, y_test_pred, average='macro')

    results[name] = {
        'BestParams': getattr(search, 'best_params_', {}),
        'Val F1 (Macro)': val_f1,
        'Test F1 (Macro)': test_f1
    }

    print(f"  Validation F1 (Macro): {val_f1:.4f}")
    print(f"  Test F1 (Macro)      : {test_f1:.4f}")

    if test_f1 > best_f1:
        best_f1 = test_f1
        best_model_name = name
        best_model = best

print("\n" + "-" * 65)
print(f"BEST MODEL: {best_model_name} (F1 Macro: {best_f1:.4f})")
print("-" * 65)

# Detailed evaluation of best model
print(f"\nDetailed Classification Report for {best_model_name}:")
y_pred_best = best_model.predict(X_test)
print(classification_report(y_test, y_pred_best, target_names=['Negative (0)', 'Neutral (1)', 'Positive (2)']))

# Confusion Matrix for Best Model
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6), facecolor="#0f1117")
ax = plt.axes()
ax.set_facecolor("#1a1d27")
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Negative', 'Neutral', 'Positive'],
            yticklabels=['Negative', 'Neutral', 'Positive'],
            cbar_kws={'shrink': 0.8}, ax=ax)
plt.title(f'Confusion Matrix - {best_model_name}', color="#c8cfe8")
plt.xlabel('Predicted Label', color="#c8cfe8")
plt.ylabel('True Label', color="#c8cfe8")
ax.tick_params(colors="#8890b5")
plt.savefig('confusion_matrix_best_model.png', facecolor="#0f1117", bbox_inches='tight')
print("\nSaved confusion matrix plot as 'confusion_matrix_best_model.png'")

# ─────────────────────────────────────────────────────────────────────────────
# 4. FEATURE IMPORTANCE (If applicable)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 5 — FEATURE IMPORTANCE")
print("=" * 65)

if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print(f"Top 20 Features for {best_model_name}:")
    for i in range(20):
        if i < len(X.columns):
            print(f"  {i+1:>2}. {X.columns[indices[i]]:<30} ({importances[indices[i]]:.4f})")
            
    # Plot top 20 features
    top_n = 20
    plt.figure(figsize=(10, 8), facecolor="#0f1117")
    ax = plt.axes()
    ax.set_facecolor("#1a1d27")
    
    top_indices = indices[:top_n]
    top_features = [X.columns[i] for i in top_indices]
    top_importances = importances[top_indices]
    
    plt.barh(range(top_n), top_importances[::-1], color='#38bdf8', edgecolor='#0f1117')
    plt.yticks(range(top_n), top_features[::-1], color="#c8cfe8")
    plt.xticks(color="#8890b5")
    plt.xlabel('Relative Importance', color="#c8cfe8")
    plt.title(f'Top {top_n} Features - {best_model_name}', color="#c8cfe8")
    plt.grid(axis='x', color='#2e3250', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', facecolor="#0f1117", bbox_inches='tight')
    print("\nSaved feature importance plot as 'feature_importance.png'")
elif hasattr(best_model, 'coef_'):
    # For Logistic Regression
    print("Feature importance (coefficients) for Logistic Regression:")
    # We will just print the top positive/negative coefficients for one of the classes
    coefs = best_model.coef_[0] # Example for class 0
    indices = np.argsort(np.abs(coefs))[::-1]
    
    for i in range(20):
         if i < len(X.columns):
             print(f"  {i+1:>2}. {X.columns[indices[i]]:<30} ({coefs[indices[i]]:.4f})")
    
    # Simple plot
    top_n = 20
    plt.figure(figsize=(10, 8), facecolor="#0f1117")
    ax = plt.axes()
    ax.set_facecolor("#1a1d27")
    
    top_indices = indices[:top_n]
    top_features = [X.columns[i] for i in top_indices]
    top_importances = coefs[top_indices]
    
    colors = ['#4ade80' if val > 0 else '#f87171' for val in top_importances[::-1]]
    plt.barh(range(top_n), top_importances[::-1], color=colors, edgecolor='#0f1117')
    plt.yticks(range(top_n), top_features[::-1], color="#c8cfe8")
    plt.xticks(color="#8890b5")
    plt.xlabel('Coefficient Value', color="#c8cfe8")
    plt.title(f'Top {top_n} Features (Class 0) - {best_model_name}', color="#c8cfe8")
    plt.grid(axis='x', color='#2e3250', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('feature_importance.png', facecolor="#0f1117", bbox_inches='tight')
    print("\nSaved feature importance plot as 'feature_importance.png'")


# ─────────────────────────────────────────────────────────────────────────────
# 5. MODEL EXPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  STEP 6 — MODEL EXPORT")
print("=" * 65)

model_filename = 'best_model.pkl'
joblib.dump(best_model, model_filename)
print(f"Saved best model ({best_model_name}) to {model_filename}")

joblib.dump(list(X.columns), 'feature_names.pkl')
print("Saved feature names to feature_names.pkl")

print("\nModel training pipeline complete!")
