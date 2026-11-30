import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.utils.utility import standardizer
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

data = loadmat('shuttle.mat')
X = data['X']
y = data['y'].ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, stratify=y
)

X_train_norm, X_test_norm = standardizer(X_train, X_test)

contamination = np.mean(y_train)
n_features = X_train_norm.shape[1]
print(f"train: {X_train_norm.shape}, contamination: {contamination:.4f}\n")

ocsvm = OCSVM(kernel='rbf', contamination=contamination)
ocsvm.fit(X_train_norm)

y_pred_ocsvm = ocsvm.predict(X_test_norm)
y_scores_ocsvm = ocsvm.decision_function(X_test_norm)

ba_ocsvm = balanced_accuracy_score(y_test, y_pred_ocsvm)
auc_ocsvm = roc_auc_score(y_test, y_scores_ocsvm)
print(f"OC-SVM (RBF) -> Balanced Accuracy: {ba_ocsvm:.4f} | ROC AUC: {auc_ocsvm:.4f}\n")

architectures = [
    [32, 16],
    [64, 32],
    [64, 32, 16],
    [128, 64, 32]
]

print("DeepSVDD results on different architectures:")
for arch in architectures:
    model = DeepSVDD(
        n_features=n_features,
        hidden_neurons=arch,
        contamination=contamination,
        epochs=30,
        batch_size=128,
        verbose=0
    )
    model.fit(X_train_norm)

    y_pred = model.predict(X_test_norm)
    y_scores = model.decision_function(X_test_norm)

    ba = balanced_accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_scores)
    print(f"Architecture {str(arch):<15} -> Balanced Accuracy: {ba:.4f} | ROC AUC: {auc:.4f}")