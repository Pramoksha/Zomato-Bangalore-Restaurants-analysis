#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# In[2]:


df = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive.zip")

print(df.head())


# In[3]:


print(df.shape)


# In[4]:


print(df.info())


# In[5]:


df.describe()


# In[6]:


df.columns = df.columns.str.strip()

df['rate'] = pd.to_numeric(
    df['rate'].astype(str).str.split('/').str[0],
    errors='coerce'
)

df['approx_cost(for two people)'] = pd.to_numeric(
    df['approx_cost(for two people)']
    .astype(str).str.replace(',', '', regex=False),
    errors='coerce'
)

df['votes'] = pd.to_numeric(df['votes'], errors='coerce')

df = df.dropna(subset=['rate'])

df = df[df['rate'].between(0, 5)]

print(df.head())


# top = df['location'].value_counts().head(10)
# 
# fig = px.bar(x=top.index, y=top.values,
#              title="Top 10 Restaurant Locations")
# fig.show()

# In[8]:


fig = px.pie(df, names='online_order',
             title="Online Order Analysis")
fig.show()


# In[9]:


fig = px.histogram(df, x='rate',
                   title="Restaurant Rating Distribution")
fig.show()


# In[10]:


features = [
    'online_order',
    'book_table',
    'votes',
    'location',
    'rest_type',
    'cuisines',
    'approx_cost(for two people)'
]

X = df[features]
y = df['rate']


# In[11]:


categorical = X.select_dtypes(include='object').columns
numerical = X.select_dtypes(exclude='object').columns

preprocessor = ColumnTransformer([
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]), categorical),

    ('num', SimpleImputer(strategy='median'), numerical)
])


# In[12]:


model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])


# In[13]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# In[14]:


model.fit(X_train, y_train)


# In[15]:


y_pred = model.predict(X_test)

print(y_pred)


# In[16]:


print("MAE:", mean_absolute_error(y_test, y_pred))

print("RMSE:", np.sqrt(
    mean_squared_error(y_test, y_pred)
))

print("R2 Score:", r2_score(y_test, y_pred))


# In[17]:


result = pd.DataFrame({
    'Actual Rating': y_test,
    'Predicted Rating': y_pred
})

fig = px.scatter(
    result,
    x='Actual Rating',
    y='Predicted Rating',
    title='Actual vs Predicted Ratings'
)

fig.show()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




