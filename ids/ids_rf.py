import pandas as pd
from sklearn.ensemble import RandomForestClassifier

class IDS:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100)

    def train(self, df):
        X = df.drop(" Label", axis=1)
        y = (df[" Label"] != "BENIGN").astype(int)
        self.model.fit(X, y)

    def detect(self, X):
        return self.model.predict(X)
