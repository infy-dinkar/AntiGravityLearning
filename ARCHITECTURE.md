# 🏗️ Architecture & Technical Documentation

This document explains the internal mechanics of the Heart Attack Risk Predictor project. It covers the data flow, how the user interface (Streamlit) connects to the predictive model, and what the `.pkl` files actually do.

---

## 🔄 The Overall Data Flow

The lifecycle of the data in this project follows a strict pipeline from raw data to a user-facing prediction:

1. **Raw Data Ingestion (`data/raw/heart.csv`)**: We start with a dataset containing human medical metrics (age, cholesterol, blood pressure, etc.) and whether their heart risk was high or low.
2. **Preprocessing (`src/data.ipynb`)**: Raw data has different scales (e.g., age is 0-100, while cholesterol might be 150-300). We use a `StandardScaler` to normalize these numbers so the model treats them evenly. 
3. **Training (`src/train.ipynb`)**: A `RandomForestClassifier` (a Machine Learning algorithm that builds hundreds of decision trees) learns the patterns between the normalized numbers and the high/low risk outcomes.
4. **Serialization (`model.pkl` & `scaler.pkl`)**: Once the model learns the patterns and the scaler learns the statistical mean/variance of the data, we "freeze" them into `.pkl` (Pickle) files.
5. **Inference / Web App (`ui/app.py`)**: A Streamlit web application loads the frozen `.pkl` files, takes live input from a user, scales that new input using the *exact same mathematical rules* from training, and asks the model to predict the outcome.

---

## ⚙️ How the Streamlit UI Connects to the Model

The Streamlit UI (`ui/app.py`) acts as the front-end (what you see) and the back-end (what does the calculating) simultaneously. 

### Step-by-Step Connection Flow:

1. **User Input Collection**: The UI presents dropdowns and number inputs for all 13 medical features (Age, Sex, Chest Pain, etc.).
2. **Data Mapping**: Human-readable strings from dropdowns (like `"Typical Angina"`, `"Male"`, `"Female"`) are immediately mapped to their core integer values (e.g., `Male -> 1`, `Typical Angina -> 0`) behind the scenes using Python dictionaries.
3. **Array Construction**: When the user clicks **"🚀 Analyze Patient Risk"**, all 13 integer/float values are gathered into a single 1-Dimensional Python array: `[50, 1, 0, 120, 200, ...]`.
4. **Data Reshaping**: Machine Learning models expect entire batches of patients (a 2D matrix), but we only have 1 patient. We use `numpy` to reshape our 1D array into a 2D matrix with a single row: `[[50, 1, 0, 120, 200, ...]]`.
5. **Standardization**: Before asking the model for a guess, the application feeds the matrix into the loaded `scaler`. The scaler transforms the user's raw numbers into normalized decimals based on the training data.
6. **Prediction**: The scaled array is finally passed into `model.predict()`, which runs it through the Random Forest and outputs `0` (Low Risk) or `1` (High Risk), and `model.predict_proba()` to get the percentage confidence.
7. **Displaying Results**: Streamlit uses the `0` or `1` output to dynamically render red or green HTML boxes on the screen with the risk result.

---

## 🗄️ What are `.pkl` Files and What Do They Cover?

A `.pkl` (Pickle) file is a serialized Python object. **Pickling** is the process of converting a live Python object in your computer's RAM into a byte stream so it can be saved to a hard drive and reloaded later. 

In Machine Learning, training a model can take minutes or hours. You don't want to re-train the model every time a user visits the webpage. Instead, you train it **once**, save it as a `.pkl`, and load the `.pkl` instantly in the web app.

### 1. `models/model.pkl`
* **What it is**: The trained `RandomForestClassifier` object.
* **What it covers**: It contains the structure and "memory" of hundreds of decision trees. It physically holds the mathematical nodes, leaf weights, and decision boundaries the algorithm learned during the `fit()` phase in `src/train.ipynb`.
* **Purpose in Web App**: It allows the web application to instantly perform `model.predict()` on new data without needing access to the original `heart.csv` file.

### 2. `models/scaler.pkl`
* **What it is**: The fitted `StandardScaler` object from `scikit-learn`.
* **What it covers**: It physically holds the `mean` and `standard deviation` of every single column from the original training dataset. 
* **Purpose in Web App**: If you trained your model on normalized data, you **must** normalize live user input before the model can understand it. By saving the scaler as a `.pkl`, the web app can instantly perform `scaler.transform()` using the exact same mathematical shifts applied to the original training data. If you didn't do this, the model would fail completely on live input.

---

## 🛠️ Summary of the Tech Stack

* **Data Processing**: `pandas` (for CSV parsing), `numpy` (for matrix mathematical transformations).
* **Machine Learning**: `scikit-learn` (for the `RandomForestClassifier` and `StandardScaler`).
* **Object Persistence / Storage**: `pickle` (for freezing the objects into `.pkl` files).
* **User Interface & Web Server**: `streamlit` (rapidly converts python scripts into interactive web dashboards).
