import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings("ignore")

# Load dataset
titanic = pd.read_csv("Titanic-Dataset.csv")

# Fill missing Age
titanic['Age'] = titanic['Age'].fillna(titanic['Age'].median())

# Map categorical variables
titanic['Sex'] = titanic['Sex'].map({'male': 1, 'female': 0})
titanic['Embarked'] = titanic['Embarked'].fillna('S')
titanic['Embarked'] = titanic['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# Features and target
X = titanic[['Pclass', 'Sex', 'Age', 'Embarked']]
y = titanic['Survived']

# Save feature names for later
X_columns = list(X.columns)

# Oversampling
over_model = RandomOverSampler(random_state=0)
X_over, y_over = over_model.fit_resample(X, y)
X = pd.DataFrame(X_over, columns=X_columns)
y = y_over

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model training completed ✅")

# ---------------- Prediction Functions ----------------
def predict_survival(pclass, sex, age, embarked):
    """
    Predict survival (0/1) for Titanic passenger
    """
    # Build feature vector in correct order
    x = np.zeros(len(X_columns))
    x[X_columns.index('Pclass')] = pclass
    x[X_columns.index('Sex')] = 1 if sex == "male" else 0
    x[X_columns.index('Age')] = age
    x[X_columns.index('Embarked')] = {"S":0, "C":1, "Q":2}[embarked]

    # Scale using same scaler
    x = sc.transform([x])
    prediction = model.predict(x)[0]
    return prediction
