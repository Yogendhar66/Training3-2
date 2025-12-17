#!/usr/bin/env python
# coding: utf-8

# In[2]:


from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd
import numpy as np


# In[8]:


data = load_breast_cancer()

X = data.data       
y = data.target       
feature_names = data.feature_names


# In[9]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# In[10]:


model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)


# In[11]:


y_pred = model.predict(X_test)


# In[12]:


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)


# In[13]:


coefficients = model.coef_[0]
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Absolute_Value": np.abs(coefficients)
})
feature_importance = feature_importance.sort_values(
    by="Absolute_Value", ascending=False
)
print(feature_importance.head(5))


# In[ ]:




