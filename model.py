import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("IRIS.csv")
print("data loaded successfully")

label = LabelEncoder()
df["species"] = label.fit_transform(df["species"])

x = df.drop("species", axis=1)
y = df["species"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

dt = DecisionTreeClassifier()
dt.fit(x_train, y_train)
dt_pred = dt.predict(x_test)
dt_acc = accuracy_score(y_test, dt_pred)
print("\nDecision Tree Accuracy:", dt_acc)

lr = LogisticRegression(max_iter=200)
lr.fit(x_train, y_train)
lr_pred = lr.predict(x_test)
lr_acc = accuracy_score(y_test, lr_pred)
print("Logistic Regression Accuracy:", lr_acc)

if dt_acc > lr_acc:
    best_model = dt
    print("\nBest Model = Decision Tree")
else:
    best_model = lr
    print("\nBest Model = Logistic Regression")

sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = best_model.predict(sample)
predicted_class = label.inverse_transform(prediction)

print("\nPrediction for sample", sample, ":", predicted_class[0])
