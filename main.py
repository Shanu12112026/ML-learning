import numpy as np
import pandas as pd
#import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv('placement.csv')

#df.head()
# preprocessing the data removed the unnecessary columns and rows
df = df.iloc[:,1:]
#print(df.describe())
#print(df.shape)
#plt.scatter(df['cgpa'], df['iq'])

#plt.savefig('scatter_plot.png')

X = df.iloc[:,0:2]
Y = df.iloc[:,-1]

#print(X)
#print(Y)

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.1)

print(X_train)

#print(X_train.shape)
#print(X_test.shape)
#print(Y_train.shape)
#print(Y_test.shape)

#scaler = StandardScaler()
#X_train = scaler.fit_transform(X_train)
#X_test = scaler.transform(X_test)

model = LogisticRegression()
# model training 
model.fit(X_train, Y_train)

# model evaluation
accuracy = model.score(X_test, Y_test)
print("Accuracy:", accuracy)

# model prediction
prediction = model.predict(X_test)
print("Predictions:", prediction)
print("Actual:", Y_test.values)

newData = pd.DataFrame([[0.5, 130]], columns=['cgpa', 'iq'])

print(model.predict(newData))

print("coef",model.coef_)
print("intercept",model.intercept_)

import pickle

# Save the model to a file
with open('placement_model.pkl', 'wb') as file:
    pickle.dump(model, file)
