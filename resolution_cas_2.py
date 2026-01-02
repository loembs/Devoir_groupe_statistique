import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Création du DataFrame
data = {
    "IDEN": ["MA2","EM2","CA2","MA3","EM3","CA3","MA4","EM4","CA4","MA5","EM5","CA5"],
    "pain": [332,293,372,406,386,438,534,460,385,655,584,515],
    "légumes": [428,559,767,563,608,843,660,699,789,776,995,1097],
    "fruits": [354,388,562,341,396,689,367,484,621,423,548,887],
    "viande": [1437,1527,1948,1507,1501,2345,1620,1856,2366,1848,2056,2630],
    "volaille": [526,567,927,544,568,1148,638,762,1149,759,893,561],
    "lait": [247,239,235,324,319,243,414,400,304,495,518,561],
    "vin": [427,258,433,407,363,341,407,416,282,486,319,284]
}

df = pd.DataFrame(data)
df.set_index("IDEN", inplace=True)

# 2. Statistiques sommaires
stats_summary = df.describe()
print("Statistiques sommaires :\n", stats_summary)

# 3. Matrice de corrélation
corr_matrix = df.corr()
print("\nMatrice de corrélation :\n", corr_matrix)

# Visualisation des corrélations
plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Matrice de corrélation")
plt.show()

# 4. ACP normée
# Standardisation
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

# Application PCA
pca = PCA()
pca_fit = pca.fit(df_scaled)

# Valeurs propres (variance expliquée)
explained_variance = pca.explained_variance_ratio_
print("\nVariance expliquée par chaque composante :\n", explained_variance)

# Projection des individus
pca_scores = pca.transform(df_scaled)
df_pca_scores = pd.DataFrame(pca_scores, index=df.index, columns=[f"PC{i+1}" for i in range(len(df.columns))])
print("\nScores ACP :\n", df_pca_scores)

# Biplot (optionnel)
plt.figure(figsize=(8,6))
plt.scatter(df_pca_scores["PC1"], df_pca_scores["PC2"])
for i, txt in enumerate(df.index):
    plt.annotate(txt, (df_pca_scores["PC1"][i], df_pca_scores["PC2"][i]))
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Projection des individus sur les 2 premières composantes principales")
plt.grid(True)
plt.show()

