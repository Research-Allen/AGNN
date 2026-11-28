from sklearn.datasets import load_digits
from AGNN import AGNN

X,y=load_digits(return_X_y=True)
model=AGNN()
model.fit(X,y)
print("Training complete")
