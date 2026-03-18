#!/usr/bin/env python
# coding: utf-8

# **Lecture des données**

# In[27]:


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Lecture des données
df = pd.read_csv('ecommerce_product_performance.csv')
df.info()


# In[28]:


df.shape


# In[29]:


df.duplicated().sum()


# **gestion des valeurs manquantes**

# In[30]:


df.isna().sum() 


# In[31]:


#histogramme des variables
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[numerical_cols].hist(bins=30, figsize=(15, 10))
plt.tight_layout()
plt.show()


# In[15]:


# Imputer les valeurs manquantes de la colonne « Product_Price » à l'aide du prix médian de chaque catégorie dans « Category_ID »

# Regrouper par Category_ID et calculer la médiane de Product_Price pour chaque catégorie
category_medians = df.groupby('Category_ID')['Product_Price'].transform('median')

# Créer un masque pour les lignes où la colonne Product_Price est vide
mask = df['Product_Price'].isna()

# Remplacer les valeurs manquantes par la médiane de leur catégorie respective
df.loc[mask, 'Product_Price'] = category_medians[mask]


# In[16]:


#imputation de la médiane aux valeurs manquantes des variables quantitatives
df['Discount_Rate'].fillna(df['Discount_Rate'].median(), inplace=True)
df['Product_Rating'].fillna(df['Product_Rating'].median(), inplace=True)
df['Number_of_Reviews'].fillna(df['Number_of_Reviews'].median(), inplace=True)
df['Days_to_Deliver'].fillna(df['Days_to_Deliver'].median(), inplace=True)
df['Return_Rate'].fillna(df['Return_Rate'].median(), inplace=True)

#imputation du mode  aux valeurs manquantes de la variable qualitative
df['Stock_Availability'].fillna(df['Stock_Availability'].mode()[0], inplace=True)


# In[17]:


df.isnull().sum()


# In[12]:


# Generate boxplots for numerical columns
import matplotlib.pyplot as plt
import seaborn as sns 
numerical_cols = ['Product_Price', 'Discount_Rate', 'Product_Rating', 'Number_of_Reviews', 
                 'Days_to_Deliver', 'Return_Rate']
plt.figure(figsize=(12, 8))
for i, col in enumerate(numerical_cols, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(y=df[col])
    plt.title(f'Boxplot of {col}')
plt.tight_layout()
plt.show()


# In[19]:


# convertir les variables aux types appropriés
df['Number_of_Reviews'] = df['Number_of_Reviews'].astype('int64')
df['Stock_Availability'] = df['Stock_Availability'].astype(bool)
df['Days_to_Deliver'] = df['Days_to_Deliver'].astype('int64')

# Vcérification des types
print("types des données après conversion:")
print(df.dtypes)


# **suppression de la variable Category_ID du dataset pour la suite des analyses**

# In[22]:


df = df.drop('Category_ID', axis=1)


# In[23]:


df.describe()


# **Analyse des corrélations**

# In[24]:


# Heatmap
plt.figure(figsize=(12,7))
sns.heatmap(df.corr(),annot=True,linewidth=0.5,cmap = 'summer')
plt.title('Correlation Between Features')
plt.show()


# **Standardisation des données**

# In[25]:


# Standardisation des données avec le package standarScaler de Scikitlearn
from sklearn.preprocessing import StandardScaler
import pandas as pd

scaler = StandardScaler()  # Z-score
scaler.fit(df)

# Transformation des données 
newdata = scaler.transform(df) 
newdata_df = pd.DataFrame(newdata, columns=df.columns, index=df.index)
newdata_df.head(5)


# In[ ]:




