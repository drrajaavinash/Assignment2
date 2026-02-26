#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install biopython')


# In[2]:


from Bio import Entrez
import pandas as pd


# In[3]:


Entrez.email = "dr.rajaavinash@gmail.com"


# In[4]:


handle = Entrez.esearch(
    db="pubmed",
    term="Oral Cancer Risk Factors",
    retmax=500
)

record = Entrez.read(handle)
id_list = record["IdList"]

print("Number of records collected:", len(id_list))


# In[5]:


papers = []

for pubmed_id in id_list:
    fetch_handle = Entrez.efetch(
        db="pubmed",
        id=pubmed_id,
        rettype="abstract",
        retmode="text"
    )
    
    abstract = fetch_handle.read()
    papers.append(abstract)

df_pubmed = pd.DataFrame({
    "PubMed_ID": id_list,
    "Abstract": papers
})




# In[6]:


df_pubmed.head()


# In[7]:


df_pubmed.to_csv("pubmed_oral_cancer_abstracts.csv", index=False)


# In[8]:


print(df_pubmed.shape)


# In[9]:


# Check missing abstracts
print(df_pubmed.isnull().sum())


# In[10]:


df_pubmed = df_pubmed.dropna()
print("After removing missing values:", df_pubmed.shape)


# In[11]:


import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Lowercase
df_pubmed['Abstract'] = df_pubmed['Abstract'].str.lower()

# Remove punctuation
df_pubmed['Abstract'] = df_pubmed['Abstract'].apply(lambda x: re.sub(r'[^\w\s]', '', x))

# Remove stopwords
def clean_text(text):
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)

df_pubmed['Cleaned_Abstract'] = df_pubmed['Abstract'].apply(clean_text)




# In[12]:


df_pubmed.head()


# In[13]:


from collections import Counter
import matplotlib.pyplot as plt

all_words = " ".join(df_pubmed['Cleaned_Abstract']).split()
word_counts = Counter(all_words)
top_20 = word_counts.most_common(20)

words, counts = zip(*top_20)
plt.figure(figsize=(12,6))
plt.bar(words, counts)
plt.xticks(rotation=45)
plt.title("Top 20 Most Frequent Words in PubMed Abstracts")
plt.show()


# In[14]:


df_pubmed.to_csv("pubmed_oral_cancer_abstracts_cleaned.csv", index=False)


# In[18]:


df_pubmed['Abstract'].head()


# In[17]:


import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Define a text cleaning function
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'[^\w\s]', '', text)  # remove punctuation
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]  # remove stopwords
    return " ".join(words)

# Apply cleaning to abstracts
df_pubmed['Cleaned_Abstract'] = df_pubmed['Abstract'].apply(clean_text)

# Preview cleaned abstracts
print(df_pubmed[['Abstract','Cleaned_Abstract']].head())


# In[19]:


from collections import Counter

# Combine all cleaned abstracts
all_words = " ".join(df_pubmed['Cleaned_Abstract']).split()
word_counts = Counter(all_words)

# Top 10 most common words
word_counts.most_common(10)


# In[23]:


get_ipython().system('pip install wordcloud')
from wordcloud import WordCloud

wordcloud = WordCloud(width=800, height=400, background_color='white').generate(" ".join(df_pubmed['Cleaned_Abstract']))

plt.figure(figsize=(15,7))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title("Word Cloud of PubMed Abstracts")
plt.show()


# In[24]:


df_pubmed['Abstract_Length'] = df_pubmed['Cleaned_Abstract'].apply(lambda x: len(x.split()))

plt.figure(figsize=(10,6))
plt.hist(df_pubmed['Abstract_Length'], bins=20, color='skyblue')
plt.title("Distribution of Abstract Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.show()


# In[ ]:




