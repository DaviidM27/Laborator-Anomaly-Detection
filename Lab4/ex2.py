import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score

data = loadmat('cardio.mat')
X = data['X']
y_pyod = data['y'].ravel()

X_train, X_test, y_train_pyod, y_test_pyod = train_test_split(
    X, y_pyod, train_size=0.4, stratify=y_pyod
)

y_train_sk = 1 - 2 * y_train_pyod
y_test_sk = 1 - 2 * y_test_pyod

train_contamination = np.mean(y_train_pyod)
print(f"Contamination rate: {train_contamination:.4f}")

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ocsvm', OneClassSVM())
])

param_grid = [
    {
        'ocsvm__kernel': ['rbf', 'poly', 'sigmoid'],
        'ocsvm__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0],
        'ocsvm__nu': [0.05, 0.1, float(train_contamination), 0.2, 0.3]
    },
    {
        'ocsvm__kernel': ['linear'],
        'ocsvm__nu': [0.05, 0.1, float(train_contamination), 0.2, 0.3]
    }
]

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='balanced_accuracy',
    cv=5,
    n_jobs=-1
)

grid_search.fit(X_train, y_train_sk)

best_model = grid_search.best_estimator_
y_test_pred_sk = best_model.predict(X_test)
test_ba = balanced_accuracy_score(y_test_sk, y_test_pred_sk)

print("\nBest parametres:")
print(grid_search.best_params_)
print(f"Balanced Accuracy (CV Train): {grid_search.best_score_:.4f}")
print(f"Balanced Accuracy (Test Set): {test_ba:.4f}")