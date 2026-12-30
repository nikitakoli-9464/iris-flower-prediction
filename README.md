# 🌸 Iris Flower Prediction

A Machine Learning project that predicts the species of an Iris flower based on its sepal and petal measurements using Logistic Regression.

## 📌 Project Overview

The Iris Flower Prediction project uses Machine Learning to classify Iris flowers into three different species based on four input features.

The model is trained using the Iris dataset and integrated with a FastAPI backend and a user interface for making predictions.

## 🎯 Project Objectives

- Explore and preprocess the Iris dataset.
- Train a Machine Learning classification model.
- Evaluate model performance.
- Save and load the trained model using Joblib.
- Build a REST API using FastAPI.
- Create a user interface for flower predictions.
- Track experiments using MLflow.
- Containerize the application using Docker.

## 📊 Dataset Information

The project uses the Iris dataset.

**Input Features:**
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

**Target Variable:**
- Species

**Flower Categories:**
- Iris-setosa
- Iris-versicolor
- Iris-virginica

## 🤖 Machine Learning Model

**Algorithm:** Logistic Regression

**Libraries Used:**
- Pandas
- NumPy
- Scikit-learn
- Joblib
- MLflow

The model learns patterns from the flower measurements and predicts the corresponding Iris species.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Pandas & NumPy
- Scikit-learn
- FastAPI
- Streamlit / Gradio
- MLflow
- Docker
- Git & GitHub

## 📁 Project Structure

```text
iris-flower-prediction/
│
├── main.py
├── train.py
├── ui.py
├── iris-model.joblib
├── req.txt
├── Dockerfile
├── Dockerfile.ui
├── compose.yaml
├── .Dockerignore
├── .gitignore
├── mlflow.db
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nikitakoli-9464/iris-flower-prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd iris-flower-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r req.txt
```

## 🚀 Run the Project

### Train the Machine Learning Model

```bash
python train.py
```

### Start the FastAPI Backend

```bash
uvicorn main:app --reload
```

### Run the User Interface

```bash
streamlit run ui.py
```

## 🐳 Run Using Docker

Build and start the application using Docker Compose:

```bash
docker compose up --build
```

## 📈 Model Evaluation

The trained model can be evaluated using classification metrics such as:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

## 🔍 Prediction

The application accepts four flower measurements as input and predicts one of the three Iris flower species.

## 💡 Key Learnings

- Data preprocessing and exploration
- Machine Learning model training
- Logistic Regression classification
- Model evaluation and prediction
- REST API development using FastAPI
- Experiment tracking with MLflow
- Docker containerization
- GitHub project management

## 👩‍💻 Author

**Nikita Koli**

GitHub: [@nikitakoli-9464](https://github.com/nikitakoli-9464)

---

⭐ If you find this project interesting, feel free to explore the repository!
