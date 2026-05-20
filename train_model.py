import pandas as pd
import numpy as np
import pickle

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

# LOAD DATASET
try:
    df = pd.read_csv("heart.csv")

except:

    np.random.seed(42)

    n = 303

    df = pd.DataFrame({
        'age': np.random.randint(29, 77, n),
        'sex': np.random.choice([0, 1], n),
        'cp': np.random.choice([0, 1, 2, 3], n),
        'trestbps': np.random.randint(94, 200, n),
        'chol': np.random.randint(126, 564, n),
        'fbs': np.random.choice([0, 1], n),
        'restecg': np.random.choice([0, 1, 2], n),
        'thalach': np.random.randint(71, 202, n),
        'exang': np.random.choice([0, 1], n),
        'oldpeak': np.random.uniform(0, 6.2, n),
        'slope': np.random.choice([0, 1, 2], n),
        'ca': np.random.choice([0, 1, 2, 3], n),
        'thal': np.random.choice([0, 1, 2, 3], n),
    })

    df['target'] = (
        ((df['age'] > 55) & (df['chol'] > 240))
        | (df['cp'] > 1)
    ).astype(int)

# SAVE DATASET
df.to_csv("dataset.csv", index=False)

# CLEAN DATA
df_clean = df.dropna().copy()

# FEATURES
X = df_clean.drop('target', axis=1)
y = df_clean['target']

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MODEL
model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=5,
    min_samples_leaf=2,
    criterion='gini',
    random_state=42
)

model.fit(X_train, y_train)

# SAVE MODEL
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")