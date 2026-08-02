import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
df=pd.read_csv("train.csv")
print(df.head())
print(df.shape)
print(df.columns)
print(df.isnull().sum())
print(df["Survived"].value_counts())
sns.countplot(x="Survived",hue="Sex", data=df)
sns.countplot(x="Pclass",hue="Survived", data=df)
plt.show()
print(df.isnull().sum())
df["Age"]=df["Age"].fillna(df["Age"].median())
df["Embarked"]=df["Embarked"].fillna(df["Embarked"].mode()[0])
df=df.drop("Cabin",axis=1)
df=df.drop(["Name","PassengerId","Ticket"],axis=1)
df["Sex"]=df["Sex"].map({"male":0,"female":1})
df=pd.get_dummies(df,columns=["Embarked"],drop_first=True)
x=df.drop("Survived",axis=1)
y=df["Survived"]
print(x.head())
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)
y_predict=model.predict(x_test)
print(y_predict)
print("Accuracy:",accuracy_score(y_test,y_predict))
cm = confusion_matrix(y_test, y_predict)
print(cm)