# 🎓 Student Dropout Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on analyzing student data from an online education environment to understand student engagement, academic performance, pass outcomes, and dropout-related patterns.

The project uses **Python, Data Analysis, Data Visualization, and Machine Learning** techniques. A **Logistic Regression** model is implemented to predict the student's pass outcome based on the total number of clicks/activity.

The project is developed and executed using **Google Colab** with the help of Python libraries such as Pandas, NumPy, Matplotlib, Seaborn, and Scikit-learn.

> **Note:** The notebook is named `Student_dropout_prediction.ipynb`. The current machine learning model predicts `pass_flag` using `total_clicks`. The `dropout_flag` is available in the dataset but is not currently used as the prediction target.

---

## 🎯 Objectives

The main objectives of this project are:

* To analyze student-related data from an online education dataset.
* To understand the relationship between student engagement and academic performance.
* To analyze student pass and failure outcomes.
* To identify patterns in student engagement levels.
* To visualize the relationship between engagement and passing.
* To preprocess the dataset for machine learning.
* To build a basic Logistic Regression model.
* To understand how student activity can be used for predicting academic outcomes.

---

## 📂 Project Files

```text
Student-Dropout-Prediction/
│
├── Student_dropout_prediction.ipynb
├── online_education_dataset.csv
└── README.md
```

### Files Description

**`Student_dropout_prediction.ipynb`**

Jupyter Notebook containing the complete Python code for data loading, data exploration, visualization, preprocessing, and machine learning.

**`online_education_dataset.csv`**

Dataset containing student information, engagement, performance, pass status, dropout status, and final results.

**`README.md`**

Documentation describing the project, dataset, methodology, results, and future improvements.

---

# 💻 Technology Used

The following technologies and libraries are used in this project:

* **Python**
* **Google Colab**
* **Jupyter Notebook**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **Seaborn**
* **Scikit-learn**
* **Logistic Regression**
* **StandardScaler**

---

# 📊 Dataset

The dataset used in this project is:

```text
online_education_dataset.csv
```

The dataset contains:

* **32,593 student records**
* **14 columns**

The dataset provides information about students, their education, engagement, performance, risk level, and final results.

---

## 📋 Dataset Columns

| Column              | Description                               |
| ------------------- | ----------------------------------------- |
| `id_student`        | Unique identifier of the student          |
| `gender`            | Gender of the student                     |
| `region`            | Region of the student                     |
| `highest_education` | Highest education level of the student    |
| `studied_credits`   | Number of credits studied                 |
| `imd_band`          | IMD band/category                         |
| `total_clicks`      | Total number of clicks/activity recorded  |
| `avg_score`         | Average score of the student              |
| `engagement_level`  | Student engagement category               |
| `performance_level` | Student performance category              |
| `risk_level`        | Student risk category                     |
| `pass_flag`         | Indicates whether the student passed      |
| `dropout_flag`      | Indicates whether the student dropped out |
| `final_result`      | Final outcome of the student              |

---

# 📈 Final Result Distribution

The dataset contains the following student outcomes:

| Final Result | Number of Students |
| ------------ | -----------------: |
| Pass         |             12,361 |
| Withdrawn    |             10,156 |
| Fail         |              7,052 |
| Distinction  |              3,024 |

These results provide an overview of the academic outcomes present in the dataset.

---

# 🔍 Exploratory Data Analysis

The project performs Exploratory Data Analysis (EDA) to understand the dataset.

The following operations are performed:

### 1. Display Dataset

The first few records are displayed to understand the structure of the data.

```python
df.head()
```

### 2. Check Dataset Shape

```python
df.shape
```

This gives the number of rows and columns in the dataset.

### 3. Check Data Information

```python
df.info()
```

This is used to identify:

* Column names
* Data types
* Number of non-null values
* Missing values

### 4. Statistical Analysis

```python
df.describe()
```

This provides statistical information about numerical columns.

---

# 📊 Student Engagement Analysis

The project analyzes the relationship between **student engagement level** and **pass rate**.

The average pass flag is calculated for each engagement level.

### Results

| Engagement Level | Average Pass Rate |
| ---------------- | ----------------: |
| Low              |          0.199194 |
| Medium           |          0.571530 |
| High             |          0.781354 |

The results indicate that students with a **higher engagement level have a higher observed pass rate**.

### Observation

* Low engagement students have a lower pass rate.
* Medium engagement students have a moderate pass rate.
* High engagement students have the highest pass rate.

This suggests that student activity and engagement may be associated with academic outcomes.

---

# 🧹 Data Preprocessing

Before applying machine learning, the dataset is prepared.

### Handling Missing Values

Missing values in `total_clicks` are replaced with `0`.

```python
df["total_clicks"] = df["total_clicks"].fillna(0)
```

Missing values in `pass_flag` are also filled with `0`.

```python
df["pass_flag"] = df["pass_flag"].fillna(0)
```

---

# 🤖 Machine Learning

## Logistic Regression

The project uses **Logistic Regression** as the machine learning algorithm.

Logistic Regression is a classification algorithm that can be used to predict binary outcomes.

In this project:

### Input Feature

```text
total_clicks
```

### Target Variable

```text
pass_flag
```

The model attempts to predict whether a student will pass based on the total number of clicks/activity.

---

# ⚙️ Feature Scaling

Before training the model, `StandardScaler` is used to standardize the `total_clicks` feature.

The purpose of scaling is to transform the feature into a standard range so that it can be used effectively by the machine learning model.

The workflow is:

```text
total_clicks
      ↓
StandardScaler
      ↓
Scaled Feature
      ↓
Logistic Regression
      ↓
Pass Prediction
```

---

# 🧠 Model Workflow

The overall machine learning process is:

```text
Dataset
   ↓
Data Loading
   ↓
Data Exploration
   ↓
Data Preprocessing
   ↓
Handle Missing Values
   ↓
Select Features
   ↓
Feature Scaling
   ↓
Logistic Regression
   ↓
Pass Prediction
```

---

# 📌 Model Result

The Logistic Regression model produces a coefficient of approximately:

```text
1.61584
```

for the standardized `total_clicks` feature.

The positive coefficient indicates a **positive relationship between total student activity and the predicted probability of passing** in the fitted model.

---

# 🔑 Key Findings

The major findings from the project are:

1. Student engagement has a relationship with academic outcomes.
2. Students with high engagement have a higher observed pass rate.
3. Students with low engagement have a lower observed pass rate.
4. `total_clicks` has a positive relationship with the predicted `pass_flag`.
5. Online education data can be used to identify student performance patterns.
6. The dataset can be further developed into a complete student dropout prediction system.

---

# ☁️ Google Colab

This project is designed to be executed using **Google Colab**.

Google Colab provides a cloud-based Jupyter Notebook environment where Python code can be executed without installing Python or the required libraries locally.

### How to Run in Google Colab

1. Open **Google Colab**.
2. Upload the file:

```text
Student_dropout_prediction.ipynb
```

3. Upload the dataset:

```text
online_education_dataset.csv
```

4. Make sure the dataset is available in the Colab environment.
5. Run the notebook cells in order.
6. View the generated outputs, tables, graphs, and machine learning results.

The notebook currently uses the dataset path:

```text
/content/online_education_dataset.csv
```

---

# 🛠️ Installation

If the project is run locally instead of Google Colab, install the required libraries using:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Then start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
Student_dropout_prediction.ipynb
```

---

# 📉 Limitations

The current project has some limitations:

* The Logistic Regression model uses only `total_clicks` as the input feature.
* The current target variable is `pass_flag`.
* `dropout_flag` is not currently used as the target variable.
* A train-test split is not implemented.
* Cross-validation is not implemented.
* Accuracy and other classification evaluation metrics are not included in the current notebook.
* Several columns contain missing values.
* Only a basic machine learning model is implemented.

Therefore, this project can be considered a **basic machine learning implementation and exploratory analysis**, rather than a complete production-ready dropout prediction system.

---

# 🚀 Future Improvements

The project can be improved in the following ways:

### 1. Predict Actual Dropout

Use:

```text
dropout_flag
```

as the target variable to build a dedicated student dropout prediction model.

### 2. Use More Features

Additional features can be included, such as:

* `total_clicks`
* `avg_score`
* `studied_credits`
* `engagement_level`
* `performance_level`
* `risk_level`
* `highest_education`

### 3. Train-Test Split

Divide the dataset into training and testing data to evaluate the model on unseen data.

### 4. Model Evaluation

Use evaluation metrics such as:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC
* Confusion Matrix

### 5. Compare Machine Learning Models

Different classification algorithms can be tested, such as:

* Logistic Regression
* Decision Tree
* Random Forest
* Support Vector Machine
* K-Nearest Neighbors

### 6. Feature Engineering

Create meaningful features from existing student information to improve prediction performance.

### 7. Hyperparameter Tuning

Optimize the machine learning model to achieve better prediction performance.

---

# 📌 Project Structure

```text
Student-Dropout-Prediction
│
├── Student_dropout_prediction.ipynb
│
├── online_education_dataset.csv
│
└── README.md
```

---

# 🎓 Conclusion

This project demonstrates how **data analysis and machine learning** can be applied to online education data to understand student engagement and academic outcomes.

The analysis shows that students with higher engagement levels have higher observed pass rates. A Logistic Regression model is also implemented using `total_clicks` to predict the `pass_flag`.

The project provides a basic foundation for developing a more advanced **Student Dropout Prediction System**. By using `dropout_flag` as the target variable and incorporating additional academic, engagement, and demographic features, the model can be extended into a more complete prediction system.

---

# 👩‍💻 Project

**Project Name:** Student Dropout Prediction Using Machine Learning

**Development Platform:** Google Colab

**Programming Language:** Python

**Machine Learning Algorithm:** Logistic Regression

**Dataset:** Online Education Dataset

**Notebook:** `Student_dropout_prediction.ipynb`

**Dataset File:** `online_education_dataset.csv`
