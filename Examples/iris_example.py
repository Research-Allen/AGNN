from sklearn.datasets import load_iris
from AGNN import AGNN

X,y=load_iris(return_X_y=True)
model=AGNN()
model.fit(X,y)
print("Training complete")
