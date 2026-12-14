import numpy as np
import matplotlib.pyplot as plt

mean = [5, 10, 2]
cov = [[3, 2, 2], [2, 10, 1], [2, 1, 2]]
X = np.random.multivariate_normal(mean, cov, size=500)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[:, 0], X[:, 1], X[:, 2], c='blue', alpha=0.6)
ax.set_title("3D Dataset")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_zlabel("X3")
plt.show()

X_centered = X - np.mean(X, axis=0)
N = X_centered.shape[0]
Sigma = (X_centered.T @ X_centered) / N

eigenvalues, eigenvectors = np.linalg.eigh(Sigma)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
cumulative_variance = np.cumsum(explained_variance_ratio)

plt.figure(figsize=(8, 5))
components = np.arange(1, len(eigenvalues) + 1)
plt.bar(components, explained_variance_ratio, alpha=0.6, label='Individual explained variance')
plt.step(components, cumulative_variance, where='mid', color='red', label='Cumulative explained variance')
plt.xticks(components)
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("Explained Variance")
plt.legend()
plt.show()

X_proj = X_centered @ eigenvectors
contamination = 0.1

def plot_outliers_3d(data, labels, title):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    inliers = data[labels == 0]
    outliers = data[labels == 1]
    ax.scatter(inliers[:, 0], inliers[:, 1], inliers[:, 2], c='blue', label='Inliers', alpha=0.6)
    ax.scatter(outliers[:, 0], outliers[:, 1], outliers[:, 2], c='red', label='Outliers', alpha=0.8, marker='^')
    ax.set_title(title)
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_zlabel("X3")
    ax.legend()
    plt.show()

dev_pc3 = np.abs(X_proj[:, 2] - np.mean(X_proj[:, 2]))
thresh_pc3 = np.quantile(dev_pc3, 1 - contamination)
labels_pc3 = (dev_pc3 > thresh_pc3).astype(int)
plot_outliers_3d(X, labels_pc3, "Outliers - 3rd Principal Component")

dev_pc2 = np.abs(X_proj[:, 1] - np.mean(X_proj[:, 1]))
thresh_pc2 = np.quantile(dev_pc2, 1 - contamination)
labels_pc2 = (dev_pc2 > thresh_pc2).astype(int)
plot_outliers_3d(X, labels_pc2, "Outliers - 2nd Principal Component")

X_norm = X_proj / np.sqrt(eigenvalues)
centroid = np.mean(X_norm, axis=0)
scores_all = np.sum((X_norm - centroid) ** 2, axis=1)
thresh_all = np.quantile(scores_all, 1 - contamination)
labels_all = (scores_all > thresh_all).astype(int)
plot_outliers_3d(X, labels_all, "Outliers - All Principal Components")