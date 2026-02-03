import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Load Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
labels = iris.target_names

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Explained variance ratios:", pca.explained_variance_ratio_)
print("Total variance explained:", np.sum(pca.explained_variance_ratio_))

plt.figure(figsize=(6,5))
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=y,
    palette="Set1"
)

tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)


plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA – First Two Principal Components")
plt.legend(labels)
plt.show()

### PCA vs t-SNE Comparison

- PCA preserves global variance and is easier to interpret.
- t-SNE emphasizes local structure and often produces clearer clusters.
- PCA provides explained variance ratios, while t-SNE does not.
- t-SNE is mainly used for visualization, not feature reduction for modeling.

### Ethical Reflection

Dimensionality reduction techniques like PCA can unintentionally introduce bias because they prioritize features with the highest variance rather than features that are socially or ethically important. If sensitive attributes or proxy variables have high variance, they may dominate the reduced representation and influence downstream models.

Visualization choices can also affect interpretation. For example, t-SNE can exaggerate cluster separation, which may lead to overconfidence in patterns that do not generalize. PCA may hide meaningful subgroup differences when too much information is compressed into fewer dimensions.

Including diverse perspectives in feature selection and dimensionality reduction helps identify potential bias, missing context, and unfair assumptions. A diverse team can better ensure that reduced features remain fair, transparent, and appropriate for real-world use.
