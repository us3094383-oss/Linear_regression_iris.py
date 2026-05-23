#Linear Regression with iris dataset with R^2 & Loss Check.
#Imports(Made)
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_squared_error

#Dataset Configuartion 
u=load_iris()
X=u.data
y=u.target

#Model Settings
model=LinearRegression()

#Splitting The Dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=43,test_size=0.2)

#Training The Model & Predicting its Output
model.fit(X_train,y_train)
y_prd=model.predict(X_test)
print("Matrix Obatined During Sessions:",y_prd)

#Accuracy Check of the model & Loss Prediction
r2=r2_score(y_test,y_prd)
mse=mean_squared_error(y_test,y_prd)
print("Accuracy of The Model:",r2)
print("Losses Occured:",mse)
