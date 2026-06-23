from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

readData = pd.read_csv('Data\\iris.csv')
data = readData.iloc[:,:4]
label = readData.iloc[:, 4] 

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

pca = PCA()
pca.fit(X_scaled)


print(pca.explained_variance_ratio_)
cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
print(cumulative_variance)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

pd=pd.DataFrame(X_pca , columns=["x","y"])
pd["label"] = label
print(pd)

sns.scatterplot(data=pd, x="x", y="y", hue="label")
plt.show()