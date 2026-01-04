# wine_quality_model.py


import streamlit as st

# Function to load and preprocess the data
def load_data():
    # Load wine quality dataset from UCI repository (updated URL)
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    data = pd.read_csv(url, delimiter=';')

    # Explore the data (check for missing values, data types, etc.)
    st.write("Wine Quality Data", data.head())

    return data

# Function to preprocess data
def preprocess_data(data):
    # Features and Target
    X = data.drop('quality', axis=1)
    y = data['quality']

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test

# Function to train a model (Random Forest)
def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# Function to evaluate the model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    return accuracy, report

# Streamlit App: Building the user interface
def run_streamlit_app():
    # Title and description
    st.title("Wine Quality Prediction")
    st.write("This app predicts the quality of wine based on its features.")

    # Load data
    data = load_data()

    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(data)

    # Train the model
    model = train_model(X_train, y_train)

    # Evaluate the model
    accuracy, report = evaluate_model(model, X_test, y_test)

    # Display metrics
    st.subheader("Model Performance")
    st.write(f"Accuracy: {accuracy:.2f}")
    st.write(report)

    # User input for prediction
    st.subheader("Predict Wine Quality")
    # Create sliders for user input based on wine features
    fixed_acidity = st.slider('Fixed Acidity', 4.0, 15.0, 7.0)
    volatile_acidity = st.slider('Volatile Acidity', 0.1, 1.5, 0.5)
    citric_acid = st.slider('Citric Acid', 0.0, 1.0, 0.4)
    residual_sugar = st.slider('Residual Sugar', 0.0, 15.0, 2.0)
    chlorides = st.slider('Chlorides', 0.01, 0.1, 0.03)
    free_sulfur_dioxide = st.slider('Free Sulfur Dioxide', 1, 40, 15)
    total_sulfur_dioxide = st.slider('Total Sulfur Dioxide', 10, 200, 50)
    density = st.slider('Density', 0.98, 1.00, 0.99)
    pH = st.slider('pH', 2.5, 4.0, 3.2)
    sulphates = st.slider('Sulphates', 0.3, 2.0, 0.7)
    alcohol = st.slider('Alcohol', 8.0, 15.0, 10.5)

    # Create a feature vector for the input
    input_features = np.array([fixed_acidity, volatile_acidity, citric_acid, residual_sugar, chlorides,
                               free_sulfur_dioxide, total_sulfur_dioxide, density, pH, sulphates, alcohol]).reshape(1, -1)

    # Scale the input
    scaler = StandardScaler()
    input_scaled = scaler.fit_transform(input_features)

    # Predict wine quality
    prediction = model.predict(input_scaled)

    # Show prediction result
    st.write(f"Predicted Wine Quality: {prediction[0]}")

if __name__ == "__main__":
    run_streamlit_app()
