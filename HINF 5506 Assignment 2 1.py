#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
print(os.getcwd())


# In[2]:


import pandas as pd
df = pd.read_csv("oral_cancer_prediction_dataset.csv")
print(df.shape)


# In[3]:


# List column names
print(df.columns)


# In[4]:


# Quick overview of data types and missing values
print(df.info())


# In[5]:


# Show first 5 rows
print(df.head())


# In[6]:


# Data types and missing values
print(df.info())
print(df.isnull().sum())


# In[7]:


# Encode Gender
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

# Encode Yes/No type columns (Tobacco, Alcohol, HPV, etc.)
yes_no_cols = ['Tobacco Use', 'Alcohol Consumption', 'HPV Infection', 'Betel Quid Use',
               'Chronic Sun Exposure', 'Poor Oral Hygiene', 'Family History of Cancer',
               'Compromised Immune System', 'Oral Lesions', 'Unexplained Bleeding',
               'Difficulty Swallowing', 'White or Red Patches in Mouth', 'Early Diagnosis',
               'Oral Cancer (Diagnosis)']

for col in yes_no_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})


# In[8]:


import matplotlib.pyplot as plt
import seaborn as sns

sns.histplot(df['Age'], bins=30)
plt.title("Age Distribution of Patients")
plt.show()

sns.countplot(x='Tobacco Use', data=df)
plt.title("Patients Using Tobacco")
plt.show()


# In[9]:


sns.countplot(x='Oral Cancer (Diagnosis)', data=df)
plt.title("Oral Cancer Diagnosis Counts")
plt.show()


# In[10]:


numeric_df = df.select_dtypes(include=['int64', 'float64']).drop(columns=['ID'])

plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features")
plt.show()


# In[11]:


# Identify numeric and categorical columns
numeric_cols = df.select_dtypes(include='number').columns
categorical_cols = df.select_dtypes(include='object').columns

# Fill missing numeric values with median
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Fill missing categorical values with mode
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Verify missing values are fixed
print("Missing values after cleaning:\n", df.isnull().sum())


# In[12]:


import matplotlib.pyplot as plt

# Boxplots for numeric columns
df[numeric_cols].boxplot(figsize=(12,6))
plt.title("Boxplot of Numeric Columns to Detect Outliers")
plt.show()


# In[13]:


from sklearn.preprocessing import MinMaxScaler

# Normalize numeric columns to 0–1
scaler = MinMaxScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# Preview normalized numeric columns
print(df[numeric_cols].head())


# In[14]:


from sklearn.preprocessing import MinMaxScaler

# Normalize numeric columns to 0–1
scaler = MinMaxScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# Preview normalized numeric columns
print(df[numeric_cols].head())


# In[15]:


df[numeric_cols].describe()


# In[16]:


for col in categorical_cols:
    print(f"{col} value counts:\n{df[col].value_counts()}\n")


# In[17]:


import matplotlib.pyplot as plt

# Plot histograms for all numeric columns
df[numeric_cols].hist(figsize=(12,10), bins=20, color='skyblue')
plt.suptitle("Distribution of Numeric Features", fontsize=16)
plt.show()


# In[18]:


import seaborn as sns

plt.figure(figsize=(12,8))
sns.boxplot(data=df[numeric_cols])
plt.title("Boxplots of Numeric Features")
plt.show()


# In[19]:


# Example: Country distribution
plt.figure(figsize=(12,6))
df['Country'].value_counts().plot(kind='bar', color='lightgreen')
plt.title("Number of Patients by Country")
plt.xlabel("Country")
plt.ylabel("Number of Records")
plt.show()


# In[20]:


df['Treatment Type'].value_counts().plot(kind='pie', autopct='%1.1f%%', figsize=(8,8))
plt.title("Treatment Type Distribution")
plt.ylabel("")
plt.show()


# In[21]:


df[numeric_cols].hist(figsize=(12,10), bins=20)
plt.show()


# In[22]:


df.describe()


# In[ ]:




