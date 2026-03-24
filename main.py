import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------
# 1. LOAD DATA
# ----------------------------
def load_data(file_path="data/bank.csv"):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    return df

# ----------------------------
# 2. PREPROCESSING
# ----------------------------
def preprocess_data(df):
    # Convert target
    df["deposit"] = df["deposit"].map({"yes": 1, "no": 0})
    # One-hot encoding for categorical features
    df = pd.get_dummies(df, drop_first=True)
    return df

# ----------------------------
# 3. SPLIT & SCALE
# ----------------------------
def split_scale(df):
    X = df.drop("deposit", axis=1)
    y = df["deposit"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler

# ----------------------------
# 4. TRAIN MODEL
# ----------------------------
def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=2000)
    model.fit(X_train, y_train)
    return model

# ----------------------------
# 5. EVALUATE MODEL
# ----------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
    print("\n📊 Classification Report:\n")
    print(classification_report(y_test, y_pred))
    return y_pred

# ----------------------------
# 6. SAVE MODEL & SCALER
# ----------------------------
def save_model(model, scaler, model_path="models/customer_model.pkl", scaler_path="models/scaler.pkl"):
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print("✅ Model and scaler saved!")

# ----------------------------
# 7. LOAD MODEL & SCALER
# ----------------------------
def load_model(model_path="models/customer_model.pkl", scaler_path="models/scaler.pkl"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

# ----------------------------
# 8. PREDICTION FUNCTION (for Streamlit)
# ----------------------------
def predict_new(data, model, scaler):
    """
    data: pd.DataFrame (raw input)
    Returns: predicted labels (0/1)
    """
    df = preprocess_data(data)
    X = df.drop("deposit", axis=1, errors="ignore")  # If no target
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled)
    return predictions

# ----------------------------
# MAIN PIPELINE
# ----------------------------
if __name__ == "__main__":
    df = load_data()
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test, scaler = split_scale(df)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test)
    save_model(model, scaler)