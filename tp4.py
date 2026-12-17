import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("heart.csv")
print("Taille of dataset :",df.shape)
print("the first 5 rows:",df.head())
print(" data type:",df.dtypes)
print("missing values:",df.isnull().sum())
print("Nombre of duplicated rows :", df.duplicated().sum() )
df = df.drop_duplicates()
print("number of the rest of lignes is :", len(df))
X = df.drop(columns=[ "HeartDisease"])
y = df[ "HeartDisease"]
print("Target variable:","HeartDisease")
print("Features:",X.columns)
print("\nTarget distribution:")
print(y.value_counts())
numerical = ["Age","RestingBP","Cholesterol","FastingBS","MaxHR","Oldpeak"]
categorical = ["Sex","ChestPainType","RestingECG","ExerciseAngina","ST_Slope"]
print(" the Numerical variables:",numerical)
print("\nthe Categorical variables:",categorical)
# Descriptive statistics
print("Descriptive Statistics:")
print(df[numerical].describe())
# Median
print("\nMedian:")
print(df[numerical].median())
# Check for zero values
print("number of zeros in restingBP row:", (df["RestingBP"] == 0).sum())
print("number of zeros in cholesterol row:", (df["Cholesterol"] == 0).sum())
# Replace zeros with nan
for col in ["RestingBP", "Cholesterol"]:
    df[col] = df[col].replace(0, np.nan)
print("Missing values after replacing zeros:")
print(df.isnull().sum())
# Histograms
df[numerical].hist(figsize=(5, 8), bins=15)
plt.suptitle("Distribution of Numerical Variables")
plt.tight_layout()
plt.show()
# Boxplots for numerical variables
plt.figure(figsize=(9, 6))
for i, col in enumerate(numerical):
    plt.subplot(3, 2, i + 1)
    plt.boxplot(df[col])
    plt.title(col)
    plt.ylabel("Values")
plt.suptitle("Boxplots of Numerical Variables")
plt.tight_layout()
plt.show()
# Correlation
correlation = df.select_dtypes(include="number").corr()
plt.figure(figsize=(6,4))
plt.imshow(correlation, cmap="coolwarm", interpolation="nearest")
plt.colorbar()
plt.xticks(range(len(correlation.columns)),correlation.columns, rotation=45)
plt.yticks(range(len(correlation.columns)),correlation.columns)
plt.title("Correlation Matrix of Numerical Variables")
for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(j, i, round(correlation.iloc[i, j], 2),ha="center", va="center")
plt.tight_layout()
plt.show()
# Categorical variables distribution
plt.figure(figsize=(6, 4))
for i, col in enumerate(categorical):
    plt.subplot(3, 2, i + 1)
    sns.countplot(data=df, x=col)
    plt.title(f"Distribution of {col}")
    plt.xticks(rotation=15)
plt.tight_layout()
plt.show()
from sklearn.model_selection import train_test_split
#train/validation/test
X_train, X_temp, y_train, y_temp = train_test_split(X, y,test_size=0.2,random_state=42,stratify=y)
X_val, X_test_final, y_val, y_test_final = train_test_split(X_temp, y_temp,test_size=0.5,random_state=42,stratify=y_temp)
print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test_final.shape)
#Traitement for outlier
num_cols = ["Age", "RestingBP", "Cholesterol","MaxHR", "Oldpeak"]
for col in num_cols:
    Q1 = X_train[col].quantile(0.25)
    Q3 = X_train[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = X_train[(X_train[col] < lower) | (X_train[col] > upper)]
    print("\nVariable:", col)
    print("Lower bound:", lower)
    print("Upper bound:", upper)
    print("Number of outliers:", len(outliers))
from scipy.stats import zscore
for col in ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]:
    values = X_train[col].dropna()
    z_scores = zscore(values)
    outliers = values[abs(z_scores) > 3]
    print("\nVariable:", col)
    print("Number of outliers:", len(outliers))
    print("Outliers:", outliers.to_list())
#Separate nominal and ordinal variables
nominal = ["Sex","ChestPainType","RestingECG","ExerciseAngina"]
ordinal = ["ST_Slope"]
#Preprocessing
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
#Numerical pipeline
num_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())])
#Nominal pipeline
cat_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))])
#Ordinal pipeline
ordinal_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[["Down", "Flat", "Up"]]))])
#Column transformer
preprocessor = ColumnTransformer(transformers=[
    ("num", num_pipeline, numerical),
    ("cat", cat_pipeline, nominal),
    ("ordinal", ordinal_pipeline, ordinal)])
#Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test_final)
print("Training data after preprocessing:")
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)
#Models comparison(knn.svd.decision tree.random forest)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
models = {"Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(probability=True,random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)}
results = []
for name, model in models.items():
    model.fit(X_train_processed, y_train)
    y_pred = model.predict(X_val_processed)
    accuracy = accuracy_score(y_val, y_pred)
    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)
    results.append({"Model": name,"Accuracy": accuracy,"Precision": precision,"Recall": recall,"F1-score": f1 })
results_df = pd.DataFrame(results)
print("Model Comparison:")
print(results_df.sort_values(by="F1-score", ascending=False))
#find the best model
best_model= results_df.sort_values(by="F1-score", ascending=False).iloc[0]["Model"]
print("\nthe best model:", best_model)
#Final evaluation on test
from sklearn.metrics import confusion_matrix, classification_report
best_model = models[best_model]
y_test_pred = best_model.predict(X_test_processed)
#Accuracy
test_accuracy = accuracy_score(y_test_final, y_test_pred)
print("Best Model:", best_model)
print("Test Accuracy:", test_accuracy)
#Confusion matrix
cm = confusion_matrix(y_test_final, y_test_pred)
print("\nConfusion Matrix:",cm)
#Classification Report
print("\nClassification Report:")
print(classification_report(y_test_final, y_test_pred))
#advanced evaluation metrics
from sklearn.metrics import (roc_auc_score,balanced_accuracy_score,matthews_corrcoef)
#Predicted probabilities
y_test_proba = best_model.predict_proba(X_test_processed)[:, 1]
#ROC AUC
roc_auc = roc_auc_score(y_test_final, y_test_proba)
#Balanced accuracy
balanced_acc = balanced_accuracy_score(y_test_final, y_test_pred)
#Matthews correlation coefficient mcc
mcc = matthews_corrcoef(y_test_final, y_test_pred)
print("ROC AUC:", roc_auc)
print("Balanced Accuracy:", balanced_acc)
print("Matthews Correlation Coefficient:", mcc)
#Overfitting and underfitting
from sklearn.metrics import f1_score, accuracy_score
analys = []
for name, model in models.items():
    y_train_pred = model.predict(X_train_processed)
    y_val_pred = model.predict(X_val_processed)
    train_f1 = f1_score(y_train, y_train_pred, zero_division=0)
    val_f1 = f1_score(y_val, y_val_pred, zero_division=0)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    val_accuracy = accuracy_score(y_val, y_val_pred)
    analys.append({"Model":name,"Train Accuracy":train_accuracy,
        "Validation Accuracy": val_accuracy,
        "Train F1": train_f1,
        "Validation F1": val_f1,
        "F1 Difference": train_f1 - val_f1})
result_df = pd.DataFrame(analys)
print("Overfitting and Underfitting Analysis:")
print(result_df)
#Preprocessing without scaling
from sklearn.base import clone
#Numerical pipeline without scaling
num_pipeline_no_scaling = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))])
#Categorical pipeline
cat_pipeline_no_scaling = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))])
#Ordinal pipeline
ordinal_pipeline_no_scaling = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[["Down", "Flat", "Up"]]))])
#Column transformer without scaling
preprocessor_no_scaling = ColumnTransformer(transformers=[
    ("num", num_pipeline_no_scaling, numerical),
    ("cat", cat_pipeline_no_scaling, nominal),
    ("ordinal", ordinal_pipeline_no_scaling, ordinal)])
#Apply preprocessing
X_train_no_scaling = preprocessor_no_scaling.fit_transform(X_train)
X_val_no_scaling = preprocessor_no_scaling.transform(X_val)
X_test_no_scaling = preprocessor_no_scaling.transform(X_test_final)
#Compare models without scaling
no_scaling = []
for name, model in models.items():
    model_no_scaling = clone(model)
    model_no_scaling.fit(X_train_no_scaling, y_train)
    y_pred = model_no_scaling.predict(X_val_no_scaling)
    no_scaling.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "F1-score": f1_score(y_val, y_pred,zero_division=0)})
no_scaling_df = pd.DataFrame(no_scaling)
print("Model Performance Without Scaling:")
print(no_scaling_df)

