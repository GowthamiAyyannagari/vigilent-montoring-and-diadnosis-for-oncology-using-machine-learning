#!/usr/bin/env python
# coding: utf-8

# In[1]:


#  Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import warnings
warnings.filterwarnings('ignore')
get_ipython().run_line_magic('matplotlib', 'inline')


# In[2]:


# Load dataset
df = pd.read_csv('Indian Liver Patient Dataset (ILPD).csv', header=None)
df.columns = ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase',
              'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Total_Proteins',
              'Albumin', 'Albumin_and_Globulin_Ratio', 'Liver_Disease']


# In[3]:


#  Display first few rows
print("First few rows of the dataset:")
df.head()


# In[4]:


#  Check dataset shape
print("Dataset shape:", df.shape)


# In[5]:


#Descriptive statistics
print("Descriptive statistics:")
df.describe()


# In[6]:


# : Check for missing values
print("Missing values:")
df.isnull().sum()


# In[8]:


#  Create synthetic targets for Disease_Type and Oncology_Subtype
# Disease_Type: Adjusted to produce Hepatitis, NAFLD, Cirrhosis, None
df['Disease_Type'] = 'None'
df.loc[(df['Total_Bilirubin'] > 10) & (df['Alkaline_Phosphotase'] > 300), 'Disease_Type'] = 'Hepatitis'
df.loc[(df['Total_Bilirubin'] <= 10) & (df['Alkaline_Phosphotase'] > 400), 'Disease_Type'] = 'NAFLD'
df.loc[(df['Total_Bilirubin'] > 10) & (df['Alkaline_Phosphotase'] <= 300), 'Disease_Type'] = 'Cirrhosis'
# Oncology_Subtype: Adjusted to produce HCC, Cholangiocarcinoma, None
df['Oncology_Subtype'] = 'None'
df.loc[(df['Aspartate_Aminotransferase'] > 200) & (df['Albumin'] < 2.5), 'Oncology_Subtype'] = 'HCC'
df.loc[(df['Aspartate_Aminotransferase'] > 200) & (df['Albumin'] >= 2.5), 'Oncology_Subtype'] = 'Cholangiocarcinoma'


# In[9]:


#  Visualize gender distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', data=df)
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()


# In[10]:


#  Visualize target distribution (Liver Disease)
df['Liver_Disease'] = df['Liver_Disease'].map({1: 1, 2: 0})  # Convert 1=Yes, 2=No to 1=Yes, 0=No
plt.figure(figsize=(6, 4))
sns.countplot(x='Liver_Disease', data=df)
plt.title('Liver Disease Distribution')
plt.xlabel('Liver Disease (0=No, 1=Yes)')
plt.ylabel('Count')
plt.show()


# In[11]:


# : Visualize target distribution (Disease Type)
plt.figure(figsize=(8, 4))
sns.countplot(x='Disease_Type', data=df)
plt.title('Disease Type Distribution')
plt.xlabel('Disease Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()


# In[12]:


#  Visualize target distribution (Oncology Subtype)
plt.figure(figsize=(8, 4))
sns.countplot(x='Oncology_Subtype', data=df)
plt.title('Oncology Subtype Distribution')
plt.xlabel('Oncology Subtype')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()


# In[13]:


# Plot age distribution
plt.figure(figsize=(8, 4))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()


# In[14]:


#  Boxplot for Alkaline_Phosphotase
plt.figure(figsize=(6, 4))
sns.boxplot(y='Alkaline_Phosphotase', data=df)
plt.title('Boxplot of Alkaline Phosphatase')
plt.ylabel('Alkaline Phosphatase')
plt.show()


# In[15]:


#  Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()


# In[16]:


# Scatterplot for Albumin vs. A/G Ratio
plt.figure(figsize=(8, 6))
sns.scatterplot(x='Albumin', y='Albumin_and_Globulin_Ratio', hue='Liver_Disease', data=df)
plt.title('Albumin vs. Albumin/Globulin Ratio')
plt.xlabel('Albumin')
plt.ylabel('Albumin/Globulin Ratio')
plt.show()


# In[17]:


#  Skewness of features
print("Skewness of numerical features:")
skewness = df.select_dtypes(include=np.number).skew()
print(skewness)
plt.figure(figsize=(8, 4))
skewness.plot(kind='bar')
plt.title('Skewness of Features')
plt.ylabel('Skewness')
plt.xticks(rotation=45)
plt.show()


# In[18]:


# : Handle missing values
df['Albumin_and_Globulin_Ratio'].fillna(df['Albumin_and_Globulin_Ratio'].mean(), inplace=True)
print("Missing values after imputation:")
df.isnull().sum()


# In[19]:


# : Encode Gender
le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])  # Male=1, Female=0


# In[22]:


# Define features and targets
features = ['Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase',
            'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 'Total_Proteins',
            'Albumin', 'Albumin_and_Globulin_Ratio']
X = df[features]
y = df['Liver_Disease']
y_dt = df['Disease_Type']
y_oncology = df['Oncology_Subtype']


# In[23]:


#Scale features and split data
scaler = StandardScaler()

# Liver disease
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Disease type
X_train_dt, X_test_dt, y_train_dt, y_test_dt = train_test_split(X, y_dt, test_size=0.2, random_state=42)
X_train_dt = scaler.fit_transform(X_train_dt)
X_test_dt = scaler.transform(X_test_dt)

# Oncology subtype
X_train_onco, X_test_onco, y_train_onco, y_test_onco = train_test_split(X, y_oncology, test_size=0.2, random_state=42)
X_train_onco = scaler.fit_transform(X_train_onco)
X_test_onco = scaler.transform(X_test_onco)


# In[24]:


#: Encode categorical targets
le_dt = LabelEncoder()
y_train_dt_encoded = le_dt.fit_transform(y_train_dt)
y_test_dt_encoded = le_dt.transform(y_test_dt)

le_onco = LabelEncoder()
y_train_onco_encoded = le_onco.fit_transform(y_train_onco)
y_test_onco_encoded = le_onco.transform(y_test_onco)


# In[25]:


#  Define models
models = {
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'RF': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGB': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

models_dt = {
    'KNN_dt': KNeighborsClassifier(n_neighbors=5),
    'RF_dt': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGB_dt': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
}

models_onco = {
    'KNN_onco': KNeighborsClassifier(n_neighbors=5),
    'RF_onco': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGB_onco': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
}


# In[26]:


#  Train models for liver disease
print(f"y_train shape: {y_train.shape}, type: {type(y_train)}, sample: {y_train[:5].values}")
for name, model in models.items():
    print(f"Training {name} with y_train shape: {y_train.shape}")
    model.fit(X_train, y_train)


# In[27]:


#  Train models for disease type
for name, model in models_dt.items():
    print(f"Training {name} with y_train_dt shape: {y_train_dt_encoded.shape}")
    model.fit(X_train_dt, y_train_dt_encoded)


# In[28]:


# Train models for oncology subtype
for name, model in models_onco.items():
   print(f"Training {name} with y_train_onco shape: {y_train_onco_encoded.shape}")
   model.fit(X_train_onco, y_train_onco_encoded)


# In[29]:


#  Confusion matrix for liver disease (KNN)
y_pred_knn = models['KNN'].predict(X_test)
cm = confusion_matrix(y_test, y_pred_knn)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - KNN (Liver Disease)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()


# In[30]:


#  Confusion matrix for disease type (RF)
y_pred_rf_dt = models_dt['RF_dt'].predict(X_test_dt)
cm_dt = confusion_matrix(y_test_dt_encoded, y_pred_rf_dt)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - RF (Disease Type)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()


# In[31]:


#  Confusion matrix for oncology subtype (XGB)
y_pred_xgb_onco = models_onco['XGB_onco'].predict(X_test_onco)
cm_onco = confusion_matrix(y_test_onco_encoded, y_pred_xgb_onco)
plt.figure(figsize=(8, 6))
sns.heatmap(cm_onco, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - XGB (Oncology Subtype)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()


# In[32]:


# ROC Curve for liver disease (KNN)
y_prob_knn = models['KNN'].predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob_knn)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve - KNN (Liver Disease)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.show()


# In[33]:


#  ROC Curve for disease type (RF, multiclass)
plt.figure(figsize=(8, 6))
for i, label in enumerate(le_dt.classes_):
    y_test_bin = (y_test_dt_encoded == i).astype(int)
    y_prob_rf = models_dt['RF_dt'].predict_proba(X_test_dt)[:, i]
    fpr, tpr, _ = roc_curve(y_test_bin, y_prob_rf)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve - RF (Disease Type)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.show()


# In[34]:


#  ROC Curve for oncology subtype (XGB, multiclass)
plt.figure(figsize=(8, 6))
for i, label in enumerate(le_onco.classes_):
    y_test_bin = (y_test_onco_encoded == i).astype(int)
    y_prob_xgb = models_onco['XGB_onco'].predict_proba(X_test_onco)[:, i]
    fpr, tpr, _ = roc_curve(y_test_bin, y_prob_xgb)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'{label} (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve - XGB (Oncology Subtype)')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.show()


# In[35]:


#  Feature importance for RandomForest (Liver Disease)
rf_model = models['RF']
importances = rf_model.feature_importances_
plt.figure(figsize=(8, 4))
sns.barplot(x=importances, y=features)
plt.title('Feature Importance - RF (Liver Disease)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.show()


# In[36]:


#  Boxplot for all numerical features
plt.figure(figsize=(12, 6))
df[features].boxplot()
plt.title('Boxplot of Numerical Features')
plt.xticks(rotation=45)
plt.show()


# In[37]:


# Heatmap of missing values
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.title('Heatmap of Missing Values')
plt.show()


# In[38]:


# Scatter matrix for top correlated features
top_features = ['Albumin', 'Albumin_and_Globulin_Ratio', 'Total_Bilirubin']
sns.pairplot(df[top_features + ['Liver_Disease']], hue='Liver_Disease')
plt.suptitle('Scatter Matrix of Top Features', y=1.02)
plt.show()


# In[39]:


# Bar plot of model performance metrics
metrics = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': []}
for name, model in models.items():
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    metrics['Model'].append(name)
    metrics['Accuracy'].append(report['accuracy'])
    metrics['Precision'].append(report['weighted avg']['precision'])
    metrics['Recall'].append(report['weighted avg']['recall'])

metrics_df = pd.DataFrame(metrics)
metrics_df.plot(x='Model', kind='bar', figsize=(10, 6))
plt.title('Model Performance Metrics (Liver Disease)')
plt.ylabel('Score')
plt.xticks(rotation=0)
plt.show()


# In[40]:


#  Manual input for patient details
print("Enter patient details (suggested values for expected output):")
print("Age: 26, Gender: 1 (Male=1, Female=0), Total_Bilirubin: 42.8, Direct_Bilirubin: 19.7")
print("Alkaline_Phosphotase: 390, Alamine_Aminotransferase: 75, Aspartate_Aminotransferase: 138")
print("Total_Proteins: 7.5, Albumin: 2.6, Albumin_and_Globulin_Ratio: 0.5")
patient = []
for feature in features:
    value = float(input(f"{feature}: "))
    patient.append(value)
patient = np.array(patient).reshape(1, -1)
patient_scaled = scaler.transform(patient)


# In[41]:


# Predict liver disease
print("\nLiver Disease Prediction:")
best_model, best_pred, best_prob = None, None, -1
for name, model in models.items():
   pred = model.predict(patient_scaled)[0]
   prob = model.predict_proba(patient_scaled)[0][pred]
   print(f"{name}: {'Liver Disease' if pred == 1 else 'No Disease'} (Prob: {prob:.2f})")
   if prob > best_prob:
       best_model, best_pred, best_prob = name, pred, prob
print(f"Best: {best_model} predicts {'Liver Disease' if best_pred == 1 else 'No Disease'} (Prob: {best_prob:.2f}). {'Further tests needed' if best_pred == 1 else 'Monitor periodically'}.")


# In[42]:


# Predict disease type
print("\nLiver Disease Type Prediction:")
best_model_dt, best_pred_dt, best_prob_dt = None, None, -1
for name, model in models_dt.items():
    pred = model.predict(patient_scaled)[0]
    prob = max(model.predict_proba(patient_scaled)[0])
    pred_label = le_dt.inverse_transform([pred])[0]
    print(f"{name.replace('_dt', '')}: {pred_label} (Prob: {prob:.2f})")
    if prob > best_prob_dt:
        best_model_dt, best_pred_dt, best_prob_dt = name, pred, prob
print(f"Best: {best_model_dt.replace('_dt', '')} predicts {le_dt.inverse_transform([best_pred_dt])[0]} (Prob: {best_prob_dt:.2f}). {'Specific treatment required' if le_dt.inverse_transform([best_pred_dt])[0] in ['Hepatitis', 'Cirrhosis'] else 'Manage lifestyle'}.")


# In[43]:


#  Predict oncology subtype
print("\nOncology Subtype Prediction:")
best_model_onco, best_pred_onco, best_prob_onco = None, None, -1
for name, model in models_onco.items():
    pred = model.predict(patient_scaled)[0]
    prob = max(model.predict_proba(patient_scaled)[0])
    pred_label = le_onco.inverse_transform([pred])[0]
    print(f"{name.replace('_onco', '')}: {pred_label} (Prob: {prob:.2f})")
    if prob > best_prob_onco:
        best_model_onco, best_pred_onco, best_prob_onco = name, pred, prob
print(f"Best: {best_model_onco.replace('_onco', '')} predicts {le_onco.inverse_transform([best_pred_onco])[0]} (Prob: {best_prob_onco:.2f}). {'Urgent oncology referral' if le_onco.inverse_transform([best_pred_onco])[0] in ['HCC', 'Cholangiocarcinoma'] else 'Continue monitoring'}.")


# In[ ]:




