# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import classification_report


# %%
# loding the dataset
df=pd.read_csv('data.csv')


# %%
df.head()

# %%
df.info()


# %%
df.isnull().sum()

# %%
# only dignosis is categorical
df["diagnosis"].value_counts()


# %%
# performed the encoding 
le=LabelEncoder()
df["diagnosis"]=le.fit_transform(df["diagnosis"])


# %%
df.info()
# as we wan see we have changed it

# %%
df["diagnosis"].value_counts()
# "M"->1 "B"->0

# %%
sns.scatterplot(
    data=df,
    x='radius_mean',
    y='texture_mean',
    hue='diagnosis'
)
plt.show()

# %%
sns.scatterplot(
    data=df,
    x='radius_worst',
    y='area_worst',
    hue='diagnosis'
)
plt.show()

# %%
sns.scatterplot(
    data=df,
    x='radius_mean',
    y='area_mean',
    hue='diagnosis'
)
plt.show()

# %%
sns.scatterplot(data=df,
                x="radius_mean",
                y="diagnosis"
                )
plt.show()

# %%
sns.scatterplot(data=df,
                x="area_mean",
                y="diagnosis"
                )
plt.show()

# %%
x=df[["radius_mean"]]
y=df["diagnosis"]


x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
lr=LogisticRegression()
lr.fit(x_train,y_train)

# %%
lr.score(x_test,y_test)*100

# %%
lr.predict([[18.7]])

# %%
# analysis for multiple inputs
# this is not linearly seprable so its prediction is wrong
X=df[["area_mean","radius_mean"]]
Y=df["diagnosis"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.3 ,random_state=42)
lr=LogisticRegression()
lr.fit(X_train,Y_train)


# %%
lr.score(X_test,Y_test)*100

# %%
lr.predict([[23,13]])

# %%
# analusis of texture_mean,radius_mean
X=df[["radius_mean","texture_mean"]]
Y=df["diagnosis"]
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
lr=LogisticRegression()
lr.fit(X_train,Y_train)



# %%
lr.score(X_test,Y_test)*100

# %%
lr.predict([[ 20.57,17.77 ]])

# %%
# radius_se | texture_se



sns.scatterplot(data=df,
                x="radius_se",
                y="texture_se",
                hue="diagnosis")
plt.show()

# %%
# concavity_mean | concave points_mean
sns.scatterplot(data=df,
                x="concavity_mean",
                y="concave points_mean",
                hue="diagnosis")
plt.show()

# %%
# smoothness_mean | compactness_mean
sns.scatterplot(data=df,
                x="smoothness_mean",
                y="compactness_mean",
                hue="diagnosis")
plt.show()

# %%
# concavity_mean | concave points_mean 
sns.scatterplot(data=df,
                x="concavity_mean",
                y="concave points_mean",
                hue="diagnosis")
plt.show()

# %%
sns.scatterplot(
    data=df,
    x="radius_mean",
    y="area_mean",
    hue="diagnosis"
)
plt.show()

# %%
sns.scatterplot(
    data=df,
    x="perimeter_worst",
    y="area_worst",
    hue="diagnosis"
)
plt.show()

# %%
sns.scatterplot(
    data=df,
    x="radius_mean",
    y="area_mean",
    hue="diagnosis"
)
plt.show()

# %%
# lets apply logistic regression for multiple columns

X = df[["area_mean","radius_mean"]]
y = df["diagnosis"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

lr = LogisticRegression()
lr.fit(X_train, y_train)



# %%
y_pred = lr.predict(X_test)
y_prob = lr.predict_proba(X_test)[:,1]

# %%
cm = confusion_matrix(y_test, y_pred)
print(cm)

# %%
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.show()

# %%
from sklearn.metrics import precision_score, recall_score, f1_score

print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# %%
# ROC Curve and AUC

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", auc)


