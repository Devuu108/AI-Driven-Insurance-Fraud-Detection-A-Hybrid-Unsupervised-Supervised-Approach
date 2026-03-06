#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from math import radians, sin, cos, sqrt, atan2 #Haversine distance formula


# In[2]:


df = pd.read_csv("C:\\Users\\ANKIT ANAND\\Downloads\\insurance_claims.csv")


# In[3]:


df.head()


# In[4]:


df['fraud_reported'] = df['fraud_reported'].map({'Y': 1, 'N': 0})
y= df['fraud_reported']


# In[5]:


numeric_df = df.select_dtypes(include=['int64', 'float64']) #select only numeric columns


# In[6]:


corr_matrix = numeric_df.corr()


# In[7]:


plt.figure(figsize=(14,10))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5
)
plt.title("Correlation Heatmap – Insurance Fraud Dataset")
plt.show()


# In[8]:


df['policy_bind_date'] = pd.to_datetime(df['policy_bind_date'])
df['incident_date'] = pd.to_datetime(df['incident_date'])

df['days_to_claim'] = (df['incident_date'] - df['policy_bind_date']).dt.days

df['honeymoon_flag'] = np.where(df['days_to_claim'] <= 14, 1, 0)


# In[9]:


df['state_mismatch_flag'] = np.where(
    df['policy_state'] != df['incident_state'],
    1,
    0
)
# Accident occurs in a different state than the policy state → suspicious


# In[ ]:





# In[10]:


df['police_inconsistency_flag'] = np.where(
    (df['authorities_contacted'].str.contains('Police', na=False)) &
    (df['police_report_available'] == 'NO'),
    1,
    0
)
# Police contacted BUT police report not available → suspicious


# In[11]:


df['claim_concentration_ratio'] = (
    df['vehicle_claim'] / df['total_claim_amount']
)
# Very high ratio → suspicious single-component inflation


# In[12]:


df['witness_suspicious_flag'] = np.where(
    (df['witnesses'] == 0) | (df['witnesses'] > 3),
    1,
    0
)
# Fraud claims often have zero or excessive witnesses


# In[13]:


df['behavioral_fraud_score'] = (
    3 * df['honeymoon_flag'] +
    2 * df['state_mismatch_flag'] +
    2 * df['police_inconsistency_flag'] +
    1 * df['witness_suspicious_flag']
)
# Risk Interpretation
#  Score   	Fraud Risk
 #  0–2	      Low
 #  3–5	     Medium
 #   ≥6	      High


# In[14]:


behavioral_features = [
    'days_to_claim',
    'honeymoon_flag',
    'state_mismatch_flag',
    'police_inconsistency_flag',
    'witness_suspicious_flag',
    'behavioral_fraud_score'
]
# Feature set


# In[15]:


feature_cols = [
    'months_as_customer',
    'age',
    'policy_annual_premium',
    'umbrella_limit',
    'capital-gains',
    'capital-loss',
    'incident_hour_of_the_day',
    'number_of_vehicles_involved',
    'bodily_injuries',
    'witnesses',
    'total_claim_amount',

    # Behavioral features
    'days_to_claim',
    'honeymoon_flag',
    'state_mismatch_flag',
    'police_inconsistency_flag',
    'witness_suspicious_flag',
    'behavioral_fraud_score'
]

X = df[feature_cols]


# # Part A-Unsupervised Model

# In[16]:


from sklearn.ensemble import IsolationForest

iso_forest = IsolationForest(
    n_estimators=200,     # number of boosting rounds (trees)
    contamination=0.05,   # assume 5% abnormal behavior
    random_state=42
)

df['anomaly_score'] = iso_forest.fit_predict(X)

df['anomaly_score'] = df['anomaly_score'].map({1: 0, -1: 1})



# # PART B — Supervised Model (XGBoost)

# In[17]:


X = df[feature_cols].copy()
X.loc[:, 'anomaly_score'] = df['anomaly_score']

df['anomaly_score'] = df['anomaly_score']  # already exists

feature_cols.append('anomaly_score')
X = df[feature_cols]


# In[18]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


# In[19]:


import xgboost as xgb

model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=10,  #  fraud ≈ 1:10 imbalance, this helps the model pay more attention to fraud cases.
    eval_metric='logloss', #Optimizes for log loss, metric for classification tasks.
    random_state=42 #ensures reproductibility
)

model.fit(X_train, y_train)


# In[20]:


df.loc[X_test.index, 'fraud_probability'] = model.predict_proba(X_test)[:, 1]


# # Graph-Feature injection(Neo4j intelligence)

# In[21]:


#Nodes:

#Claimant

#Physician

#Vehicle

#Address

#Edges:

#TREATED_BY

#FILED_CLAIM

#LIVES_AT


# In[ ]:





# # Evaluation Using Cost-Benefit Matrix (REAL WORLD)

# In[22]:


FALSE_POSITIVE_COST = 200      # investigator review
FALSE_NEGATIVE_COST = 10000    # missed fraud payout


# In[23]:


import numpy as np
from sklearn.metrics import confusion_matrix

def business_loss(threshold):
    preds = (df.loc[X_test.index, 'fraud_probability'] >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    loss = (fp * FALSE_POSITIVE_COST) + (fn * FALSE_NEGATIVE_COST)
    return loss


# In[24]:


thresholds = np.linspace(0.1, 0.9, 50)
losses = [business_loss(t) for t in thresholds]

optimal_threshold = thresholds[np.argmin(losses)]


# In[ ]:





# ## Checking

# In[25]:


y.mean()


# In[26]:


df['fraud_probability'].describe()


# In[27]:


from sklearn.metrics import confusion_matrix, classification_report

threshold = optimal_threshold  # from cost optimization

y_pred = (df.loc[X_test.index, 'fraud_probability'] >= threshold).astype(int)

cm = confusion_matrix(y_test, y_pred)
print(cm)


# In[ ]:


#For good model: FN is low(missing fraud is expensive), FP acceptable(manual reviews cost less)
#[[TN  FP]
 #[FN  TP]]


# In[28]:


print(classification_report(y_test, y_pred))

#Focus on fraud class (1):
#Recall ≥ 0.70 → good
#Precision ≥ 0.30 → realistic
#Fraud is rare → precision will NOT be high.


# In[29]:


# Fraud Capture Rate @ Top K%
#“If I investigate only top 10% risky claims, how much fraud do I catch?”

test_df = df.loc[X_test.index].copy()
test_df['actual'] = y_test.values

top_10 = test_df.sort_values(
    'fraud_probability', ascending=False
).head(int(0.10 * len(test_df)))

fraud_capture_rate = top_10['actual'].mean()
print("Fraud capture rate (Top 10%):", fraud_capture_rate)


# In[31]:


#Business Validation (Critical)


# Baseline: pay all fraud
baseline_loss = y_test.sum() * FALSE_NEGATIVE_COST


model_loss = business_loss(optimal_threshold)

print("Baseline loss:", baseline_loss)
print("Model loss:", model_loss)
print("Savings:", baseline_loss - model_loss)


# In[ ]:


# If Savings > 0, model WORKS // If savings are large → model is valuable


# In[ ]:


##Feature Logic Validation (Human Check):


# In[33]:


df.groupby('honeymoon_flag')['fraud_reported'].value_counts(normalize=True)




# In[34]:


df.groupby('behavioral_fraud_score')['fraud_reported'].mean()   #Fraud rate increase as score increase


# In[ ]:


##Model Explainability (Trust Check):


# In[35]:


xgb.plot_importance(model, max_num_features=10)  


# In[ ]:


# in the above, If nonsense features dominate → model leakage or bug.

