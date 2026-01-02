import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis

df = pd.read_excel('PROBA.xlsx', sheet_name='Feuil1', index_col=0)
M = df.values

# Normalization des données

scaler = StandardScaler()
M_norme = scaler.fit_transform(M)

# Analyse en comp
n_factors = 2

#Analyse factorielle
fa = FactorAnalysis(n_components=n_factors)
F = fa.fit_transform(M_norme)

loadings = fa.components_.T
df_loadings = pd.DataFrame(
    loadings,
    index=df.columns,
    columns=['Facteur 1', 'Facteur 2']
)

df_loadings

df_F = pd.DataFrame(F, index=df.index, columns=['F1','F2'])

plt.figure(figsize=(8,8))
plt.scatter(df_F.F1, df_F.F2)
for i in df_F.index:
    plt.text(df_F.F1[i], df_F.F2[i], i)

plt.axhline(0, color='grey', linestyle='--')
plt.axvline(0, color='grey', linestyle='--')
plt.xlabel('Facteur 1')
plt.ylabel('Facteur 2')
plt.title('Carte factorielle des individus (Analyse Factorielle)')
plt.grid()
plt.show()

plt.figure(figsize=(8,8))

for i, var in enumerate(df.columns):
    plt.arrow(0, 0, df_loadings.iloc[i,0], df_loadings.iloc[i,1],
              color='r', alpha=0.6)
    plt.text(df_loadings.iloc[i,0]*1.1,
             df_loadings.iloc[i,1]*1.1,
             var, color='r')

plt.axhline(0, color='grey', linestyle='--')
plt.axvline(0, color='grey', linestyle='--')
plt.xlabel('Facteur 1')
plt.ylabel('Facteur 2')
plt.title('Charges factorielles des variables')
plt.grid()
plt.show()
