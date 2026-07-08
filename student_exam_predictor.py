import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import pickle


df = pd.read_csv('StudentsPerformance.xls')

df['Avg_Score'] = df.iloc[:, -3:].mean(axis=1).round(2)

df = pd.get_dummies(df, drop_first=True)


features = df.iloc[:,4:]

#features = pd.concat([features, df[['math score', 'reading score', 'writing score']]], axis=1)

print("Features:\n", features.columns.tolist())

output = df['Avg_Score']

print("Output:\n", output.name)

X_train, X_test, Y_train, Y_test = train_test_split(features, output, test_size=0.2 , random_state=42 )

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.head(1))
print("Y_train shape:", Y_train.shape)
print("Y_test shape:", Y_test.shape)

model = LinearRegression()
model.fit(X_train, Y_train)

print("model accuracy:", model.score(X_test, Y_test))

print("Predictions:\n", model.predict(X_test))

print("R2 score:", r2_score(Y_test, model.predict(X_test)))

print("Mean Squared Error:", mean_squared_error(Y_test, model.predict(X_test)))

importance = pd.Series(
    model.coef_,
    index=features.columns
)

print(
    importance.sort_values(
        ascending=False
    )
)