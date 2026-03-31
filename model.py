import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# TRAIN MODEL
# -----------------------------
def train_model(df, target_column):

    df.columns = df.columns.str.strip().str.lower()
    df = df.drop(columns=['name', 'address', 'collection_date'], errors='ignore')
    df = df.fillna(0)

    label_encoders = {}

    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                label_encoders[col] = le

    X = df.drop(columns=[target_column])
    y = df[target_column]

    model = RandomForestClassifier()
    model.fit(X, y)

    return model, X.columns, label_encoders


# -----------------------------
# SAFE PREDICT FUNCTION
# -----------------------------
def predict(model, feature_cols, label_encoders, user_input_dict):

    input_df = pd.DataFrame([user_input_dict])

    # Add missing columns
    for col in feature_cols:
        if col not in input_df:
            input_df[col] = 0

    # Encode categorical
    for col in input_df.columns:
        if col in label_encoders:
            le = label_encoders[col]
            val = str(input_df[col][0])

            if val in le.classes_:
                input_df[col] = le.transform([val])
            else:
                input_df[col] = 0

    # Keep order
    input_df = input_df[feature_cols]

    return model.predict(input_df)[0]