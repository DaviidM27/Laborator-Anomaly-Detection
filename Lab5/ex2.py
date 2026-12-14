import os
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from pyod.utils.utility import standardizer
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA

data = loadmat('shuttle.mat')
X = data['X']
y = data['y'].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6, stratify=y)
X_train_norm, X_test_norm = standardizer(X_train, X_test)

contamination = float(np.mean(y_train))

pca = PCA(contamination=contamination)
pca.fit(X_train_norm)

explained_var = pca.explained_variance_
explained_var_ratio = explained_var / np.sum(explained_var)
cumulative_var = np.cumsum(explained_var_ratio)

plt.figure(figsize=(9, 5))
comps = np.arange(1, len(explained_var) + 1)
plt.bar(comps, explained_var_ratio, alpha=0.6, label='Individual variance')
plt.step(comps, cumulative_var, where='mid', color='red', label='Cumulative explained variance')
plt.xticks(comps)
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Shuttle Dataset - PCA Explained Variance")
plt.legend()
plt.show()

y_train_pred_pca = pca.labels_
y_test_pred_pca = pca.predict(X_test_norm)

ba_train_pca = balanced_accuracy_score(y_train, y_train_pred_pca)
ba_test_pca = balanced_accuracy_score(y_test, y_test_pred_pca)
print(f"PCA  -> Train Balanced Accuracy: {ba_train_pca:.4f} | Test Balanced Accuracy: {ba_test_pca:.4f}")

kpca = KPCA(contamination=contamination,n_components=5)
kpca.fit(X_train_norm)

y_train_pred_kpca = kpca.labels_
y_test_pred_kpca = kpca.predict(X_test_norm)

ba_train_kpca = balanced_accuracy_score(y_train, y_train_pred_kpca)
ba_test_kpca = balanced_accuracy_score(y_test, y_test_pred_kpca)
print(f"KPCA -> Train Balanced Accuracy: {ba_train_kpca:.4f} | Test Balanced Accuracy: {ba_test_kpca:.4f}")