import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, confusion_matrix
import warnings

warnings.filterwarnings('ignore') # ignore scikit-learn warnings for cleaner output

class MLEngine:
    def __init__(self):
        self.reg_model = None
        self.clf_model = None
        self.reg_features = 0
        self.clf_features = 0

    def _get_reg_model(self, model_type):
        if model_type == 'random_forest':
            return RandomForestRegressor(random_state=42)
        elif model_type == 'svr':
            return SVR()
        elif model_type == 'decision_tree':
            return DecisionTreeRegressor(random_state=42)
        elif model_type == 'gradient_boosting':
            return GradientBoostingRegressor(random_state=42)
        elif model_type == 'knn':
            return KNeighborsRegressor()
        else:
            return LinearRegression()

    def _get_clf_model(self, model_type):
        if model_type == 'random_forest':
            return RandomForestClassifier(random_state=42)
        elif model_type == 'svc':
            return SVC()
        elif model_type == 'decision_tree':
            return DecisionTreeClassifier(random_state=42)
        elif model_type == 'gradient_boosting':
            return GradientBoostingClassifier(random_state=42)
        elif model_type == 'knn':
            return KNeighborsClassifier()
        else:
            return LogisticRegression()

    def load_default_dataset(self, task_type):
        if task_type == 'regression':
            data = load_diabetes()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            return df
        elif task_type == 'classification':
            data = load_iris()
            df = pd.DataFrame(data.data, columns=data.feature_names)
            df['target'] = data.target
            return df
        raise ValueError("Invalid task type for default dataset")

    def train_regression(self, df: pd.DataFrame, target_column: str, model_type: str = 'linear'):
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")
            
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Handle simple missing values
        X = X.fillna(X.mean())
        y = y.fillna(y.mean())
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.reg_features = X.shape[1]
        self.reg_model = self._get_reg_model(model_type)
        self.reg_model.fit(X_train, y_train)
        
        y_pred = self.reg_model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Data for visualization
        y_test_sample = y_test.values[:100].tolist() if isinstance(y_test, pd.Series) else y_test[:100].tolist()
        y_pred_sample = y_pred[:100].tolist()
        
        feature_importance = []
        if hasattr(self.reg_model, 'feature_importances_'):
            importances = self.reg_model.feature_importances_
            feature_importance = [{"feature": f, "importance": float(i)} for f, i in zip(X.columns, importances)]
            feature_importance = sorted(feature_importance, key=lambda x: x["importance"], reverse=True)[:10] # Top 10
        
        return {
            "model": model_type,
            "metrics": {
                "mse": float(mse),
                "r2": float(r2)
            },
            "num_features": self.reg_features,
            "feature_names": list(X.columns),
            "visualizations": {
                "actual_vs_predicted": {
                    "actual": y_test_sample,
                    "predicted": y_pred_sample
                },
                "feature_importance": feature_importance
            }
        }

    def train_classification(self, df: pd.DataFrame, target_column: str, model_type: str = 'logistic'):
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")
            
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X = X.fillna(X.mean())
        # Drop rows with NaN targets for classification
        mask = y.notna()
        X = X[mask]
        y = y[mask]
        
        n_classes = len(np.unique(y))
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.clf_features = X.shape[1]
        self.clf_model = self._get_clf_model(model_type)
        self.clf_model.fit(X_train, y_train)
        
        y_pred = self.clf_model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        if n_classes == 2:
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
        else:
            prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
            rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
            
        # Data for visualization
        cm = confusion_matrix(y_test, y_pred)
        
        feature_importance = []
        if hasattr(self.clf_model, 'feature_importances_'):
            importances = self.clf_model.feature_importances_
            feature_importance = [{"feature": f, "importance": float(i)} for f, i in zip(X.columns, importances)]
            feature_importance = sorted(feature_importance, key=lambda x: x["importance"], reverse=True)[:10]
            
        return {
            "model": model_type,
            "metrics": {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec)
            },
            "num_features": self.clf_features,
            "feature_names": list(X.columns),
            "num_classes": n_classes,
            "visualizations": {
                "confusion_matrix": cm.tolist(),
                "classes": [str(c) for c in np.unique(y_test)],
                "feature_importance": feature_importance
            }
        }

    def predict_regression(self, features):
        if not self.reg_model:
            raise ValueError("Regression model is not trained yet. Train it first.")
        if len(features) != self.reg_features:
            raise ValueError(f"Expected {self.reg_features} features, got {len(features)}")
        X = np.array(features).reshape(1, -1)
        pred = self.reg_model.predict(X)
        return float(pred[0])

    def predict_classification(self, features):
        if not self.clf_model:
            raise ValueError("Classification model is not trained yet. Train it first.")
        if len(features) != self.clf_features:
            raise ValueError(f"Expected {self.clf_features} features, got {len(features)}")
        X = np.array(features).reshape(1, -1)
        pred = self.clf_model.predict(X)
        
        # Try to convert to int if it's a numeric class, otherwise return the string
        try:
            return int(pred[0])
        except ValueError:
            return str(pred[0])

engine = MLEngine()
