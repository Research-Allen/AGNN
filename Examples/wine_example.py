from sklearn.datasets import load_wine
from AGNN import AGNN

X,y=load_wine(return_X_y=True)
model=AGNN()
model.fit(X,y)
print("Training complete")
