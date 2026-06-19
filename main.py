import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
df=pd.read_csv('student_data.csv')
columns=df.columns
x=df[columns[0:-1]]
y=df['Passed']
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)
print(x_train)
model=LogisticRegression()
model.fit(x_train,y_train)
print('w: ', model.coef_)
print('b: ',model.intercept_)
y_pred = model.predict(x_test)
print(y_pred)
z= x_train @ (model.coef_.T) + model.intercept_
sgm = 1/(1+np.exp(-z))
sgm=np.sort(sgm[0])

plt.plot(np.sort(x_train['Hours_Studied']),sgm, color='green')
#plt.plot(np.sort(x_test['Hours_Studied']),sgm, color='green')
plt.scatter(x_test['Hours_Studied'],y_pred,color='blue')
plt.scatter(x_test['Hours_Studied'],y_test, color='orange',alpha=0.5)
plt.show()