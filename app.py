import streamlit as st 
import sqlite3
import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# ---------------------------
# Streamlit Page Config
# ---------------------------
st.set_page_config(page_title="Information Literacy App", layout="centered")

# ---------------------------
# SQLite Database Setup
# ---------------------------
conn = sqlite3.connect('users.db', check_same_thread=False)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS users (
                full_name TEXT,
                username TEXT PRIMARY KEY,
                password TEXT,
                email TEXT ,
                gender TEXT,
                age INTEGER
            )''')
conn.commit()

def is_valid_email(email):
    pattern = r"^[a-zA-Z0-9._%+-]+@gmail\.com$"
    return re.match(pattern, email) is not None

# ---------------------------
# Load and Preprocess Data
# ---------------------------
@st.cache_resource
def load_data():
    df = pd.read_excel("DATA.xlsx")

    # Fill missing values
    df.fillna(df.mean(numeric_only=True).round(0).astype(int), inplace=True)
    df['GENDER'].fillna(df['GENDER'].mode()[0], inplace=True)
    df['EDUCATIONAL QUALIFICATION'].fillna(df['EDUCATIONAL QUALIFICATION'].mode()[0], inplace=True)

    # Encode categorical variables
    label_encoders = {}
    for col in ["GENDER", "EDUCATIONAL QUALIFICATION", "LABEL"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Feature selection based on correlation
    correlation = df.corr()["LABEL"].abs()
    selected_features = correlation[correlation > 0.2].index.tolist()
    selected_features.remove("LABEL")  # Remove target column

    X = df[selected_features]
    y = df["LABEL"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test, selected_features, label_encoders

X_train, X_test, y_train, y_test, selected_features, label_encoders = load_data()

# ---------------------------
# Train and Cache Models
# ---------------------------
@st.cache_resource
def train_models():
    models = {}

    # XGBoost
    xgb = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", n_estimators=50, learning_rate=0.2, max_depth=4)
    xgb.fit(X_train, y_train)
    xgb_acc = accuracy_score(y_test, xgb.predict(X_test)) * 100
    models['XGBoost'] = (xgb, xgb_acc)

    # SVM
    svm = SVC(kernel='linear', C=1.0, random_state=42)
    svm.fit(X_train, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_test)) * 100
    models['SVM'] = (svm, svm_acc)

    # AdaBoost
    ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=100, learning_rate=0.1, random_state=42)
    ada.fit(X_train, y_train)
    ada_acc = accuracy_score(y_test, ada.predict(X_test)) * 100
    models['AdaBoost'] = (ada, ada_acc)

    return models

models = train_models()

# ---------------------------
# Session State for Navigation
# ---------------------------
if 'page' not in st.session_state:
    st.session_state.page = 'home'

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.username = ""

# ---------------------------
# Home Page
# ---------------------------
if st.session_state.page == "home":
    st.title("📚 Information Literacy Prediction App")
    st.image("D:\\varam\\APPS\\information.jpg", caption="Empowering Through Information Literacy", use_column_width=True)
    st.write("## Welcome! Please login or sign up to proceed.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Login"):
            st.session_state.page = "login"
    with col2:
        if st.button("Signup"):
            st.session_state.page = "signup"

# ---------------------------
# Signup Page (Enhanced)
# ---------------------------
elif st.session_state.page == "signup":
    st.subheader("📝 Create New Account")

    full_name = st.text_input("Full Name")
    new_user = st.text_input("Username")
    new_pass = st.text_input("Password", type='password')
    email = st.text_input("Email")
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    age = st.number_input("Age", min_value=10, max_value=100, value=18)

    if st.button("Signup"):
        if not full_name or not new_user or not new_pass or not email:
            st.error("All fields are required!")
        elif not is_valid_email(email):
             st.error("Invalid email format! Please use an email like example@gmail.com.")
        else:
            c.execute('SELECT * FROM users WHERE username=?', (new_user,))
            if c.fetchone():
                st.warning("Username already exists. Please choose another.")
            else:
                c.execute('''INSERT INTO users (full_name, username, password, email, gender, age) 
                             VALUES (?, ?, ?, ?, ?, ?)''', 
                          (full_name, new_user, new_pass, email, gender, age))
                conn.commit()
                st.success("Account created successfully. Please login.")
                st.session_state.page = "login"


# ---------------------------
# Login Page
# ---------------------------
elif st.session_state.page == "login":
    st.subheader("🔐 Login to Your Account")
    username = st.text_input("Username")
    password = st.text_input("Password", type='password')

    if st.button("Login"):
        if username.strip() == "" or password.strip() == "":
            st.error("Username and Password cannot be empty!")
        else:
            c.execute('SELECT * FROM users WHERE username=? AND password=?', (username, password))
            if c.fetchone():
                st.success(f"Welcome {username}!")
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.page = "predict"
                st.rerun()
            else:
                st.error("Invalid Username or Password. Please try again.")

# ---------------------------
# Prediction Page
# ---------------------------
elif st.session_state.page == "predict" and st.session_state.logged_in:
    st.subheader("📊 Enter Data for Prediction")
    input_data = {}

    for feature in selected_features:
        if feature == "EDUCATIONAL QUALIFICATION":
            edu_options = { "PhD": 0, "PG": 1, "UG": 2 }
            selected_edu = st.selectbox(f"{feature}", list(edu_options.keys()))
            input_data[feature] = edu_options[selected_edu]
        else:
            input_data[feature] = st.number_input(f"{feature}", min_value=0, max_value=100, value=0)

    algo = st.selectbox("Choose Algorithm", list(models.keys()))

    if st.button("Predict"):
        model, accuracy = models[algo]

        # Convert input to DataFrame
        input_df = pd.DataFrame([input_data])

        # Ensure feature order matches training
        input_df = input_df[X_train.columns]

        # Predict
        prediction = model.predict(input_df)[0]
        label = label_encoders['LABEL'].inverse_transform([prediction])[0]

        st.success(f"Prediction: {label}")
        st.info(f"Model Accuracy: {accuracy:.2f}%")
