# 🚢 Titanic Classification Project Repository
### It was developed as a **final project for a Data Science course**, focusing on comparing two **Machine Learning algorithms** — **Decision Tree** and **K-Nearest Neighbors (KNN)** — to determine which performs better in predicting survival outcomes based on passenger attributes such as **name, gender, age, class, fare**, and others.
---
This Jupyter Notebook follows a structured data science pipeline, covering all major steps from data exploration to model evaluation.

## 📊 Data Science Pipeline

### 1. Exploratory data analysis with visualizations
- Focuses on understanding the dataset structure, initial dataset inspection etc

### 2. Data Cleaning
- Identify columns with missing values (`isnull()`).
- Decide on imputation or removal of missing values (`fillna()`, `drop()`).

### 3. Feature Engineering
-  Encode `Sex` column (`"male" → 0`, `"female" → 1`).
- `FamilySize`: engineered from `SibSp + Parch`.
- `IsAlone`: derived from `FamilySize` value.
- `Title`: extracted from `Name`.
- `Cabin_letter`: extracted from `Cabin`.
-  Apply logarithmic transformation to `Fare`.
-  Drop irrelevant columns.
-  Apply manual numeric mapping to categorical features (e.g., `Embarked`).

### 4. Exploratory Data Analysis (EDA)
- Visualize data distributions using histograms and bar charts.
- Explore correlations between features and survival outcomes.
- Visualize survival rates across variables (e.g., Age, Sex, Pclass).
### 5. Machine Learning
- Encode categorical features and Scale numerical features to a standard.
- Split dataset into **train** and **test** sets.
- Initialize and train models.
- Perform **Hyperparameter Optimization** using Grid Search.
- Evaluate models using accuracy, `f1_weighted`, and confusion matrices.

### 6. Conclusion and Interpretation
- Analyze and interpret model results to understand predictive factors.
- Based on metrics and confusion matrices, discuss:
  - Strengths and weaknesses of the chosen models.
  - Features most important for prediction.
  - Insights into factors influencing survival.
  - Identification of passenger groups most and least likely to survive.

---

## 🔍 Key Findings

### 1. Significant Predictors
`Title` emerged as the most influential feature for predicting survival in Decision Tree, as it implicitly conveys information about gender, age, and social status — factors that decision trees naturally capture through their nonlinear and hierarchical structure. 
`Sex` was the **most predictive feature** for the KNN model, as this algorithm relies on **numeric similarity** between instances, and the binary, well-separated nature of this feature strongly affects distance calculations.

---

### 2. Who Is More Likely to Survive?
**Females, children’s, passengers in higher classes,** and especially those traveling in **small groups**, were the most likely to survive — confirming the Titanic’s *“Women and Children First”* evacuation rule.  
**Adult males**, **third-class passengers**, **low-fare**, **elderly**, **solo travelers**, or those in **large families** were the least likely to survive.

#### Summary:
- Women were **3.6–3.8× more likely** to survive than men (**~78% vs. ~22%**).
- Nearly all passengers with the title **"Master"** (young boys) survived — consistent with historical behavior.
- **1st class** passengers had **2.6–2.7× higher survival rates** than **3rd class** (~76% vs. ~28%).
- Passengers paying **high fares** had **~75% survival**, compared to **~21–27%** for low-fare passengers.
- **Small to medium families (2–4 people)** had **~65–83% survival**, while **large families (6+)** almost did not survive.  
  **Solo travelers** had only **~32% survival**, likely due to evacuation challenges and lack of mutual assistance.

---

### 3. Model Performance
Using **Decision Tree** and **KNN** algorithms produced **robust results**:
- Predicted survivors (`Pred_Survive = 1`) had **average survival probabilities of ~0.93** in both models, indicating **high confidence** in predictions.
- Models with tuning achieved **>80% accuracy** on the test set, with solid **precision and recall** as shown by **F1-weighted scores**.
- The **Decision Tree** achieved the **best generalization**, with balanced precision/recall (`f1_weighted = 0.851`).

---

### 4. Variable Importance
Differences in variable importance align with each model’s working principle.  
Logically relevant variables may not always emerge as statistically significant — especially in cases of **collinearity**, **redundancy**, or **nonlinear relationships** between features and the target.

---

### 5. Limitations and Future Work
- Test **oversampling techniques** such as **SMOTE** to handle **target imbalance**, which can affect model performance.  
- Further explore **statistical methods for outlier detection and suppression**, particularly to improve **KNN performance**.

---

## Installation and Usage
To run this project locally, follow these steps:
### 1. Install Jupyter Notebook
If you don’t already have Jupyter installed, install it using pip
### 2.Clone the repository
### 3. Install Required Libraries
pip install -r requirements.txt

## ©️ Rights and Contact
All rights reserved.  
This project was developed for educational purposes as part of a Data Science course.
For **questions, feedback, collaboration inquiries, or any intended use of this project**, please contact the author before reuse or redistribution.
📧 **Email:** [ruygsrosa@gmail.com]  




