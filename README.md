# Telco Customer Churn Prediction Using Logistic Regression

## Objective
The primary aim of this assignment is to develop and evaluate a **Logistic Regression** classification model to predict customer churn (whether a subscriber will leave the service) using demographic records, account tenure, subscribed features, and payment methods.

## Dataset Link
- [Telco Customer Churn Dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Libraries Used
- **Pandas**: Used for data loading, data cleaning, string casting (`TotalCharges`), median imputation, and categorical feature encoding.
- **NumPy**: Applied for mathematical array transformations and matrix handling.
- **Scikit-learn**: Employed for dataset partitioning (`train_test_split`), feature normalization (`StandardScaler`), model training (`LogisticRegression`), and classification evaluation metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`).
- **Matplotlib & Seaborn**: Utilized for generating and exporting the confusion matrix graphic.

## Methodology
1. **Data Understanding**: Loaded the 7,043-record dataset, dropped unique identifiers (`customerID`), and categorized attributes into numerical (`tenure`, `MonthlyCharges`, `TotalCharges`), categorical (e.g., `Contract`, `PaymentMethod`, `InternetService`), and target (`Churn`).
2. **Data Preprocessing**: Converted `TotalCharges` from object type to numeric float. Identified 11 missing values in `TotalCharges` and imputed them using the column median. Transformed non-numeric categorical attributes using One-Hot Encoding (`pd.get_dummies(drop_first=True)`). Split the dataset into 5,634 training samples (80%) and 1,409 testing samples (20%) using stratified sampling (`random_state=42`). Scaled feature variables using `StandardScaler`.
3. **Model Development**: Initialized and trained a Logistic Regression classifier on the normalized training set and generated churn predictions for the 1,409 test samples.
4. **Model Evaluation & Visualization**: Evaluated overall performance across accuracy, precision, recall, and F1-score. Rendered a Confusion Matrix plot showcasing true vs. predicted outcomes.

## Results

### Performance Visualization
![Confusion Matrix - Telco Customer Churn](confusion_matrix.png)

*Sample Model Outputs (First 10 Test Records):*
- **Actual Values**: `[0, 0, 0, 0, 0, 0, 0, 0, 0, 1]`
- **Predicted Values**: `[0, 1, 0, 0, 0, 1, 0, 0, 0, 0]`

*Evaluated Classification Metrics:*
- **Accuracy Score**: 0.8070 (80.70%)
- **Precision**: 0.6584 (65.84%)
- **Recall**: 0.5668 (56.68%)
- **F1-Score**: 0.6092 (60.92%)

### Key Observations
1. **Strong Global Accuracy**: The model achieves an overall accuracy rate of ~80.70%, proving effective at classifying subscribers overall.
2. **Conservative Churn Detection**: Precision (65.84%) exceeds Recall (56.68%), showing that while positive churn flags are generally reliable, the model overlooks a noticeable segment of actual churners (false negatives).
3. **Influential Drivers**: Feature weights highlight that month-to-month contracts, shorter tenure, high monthly charges, and electronic check payment methods serve as key indicators of customer attrition.

## Conclusion
In this study, a Logistic Regression model was developed to predict customer churn in the telecommunications sector. Key findings indicate that the model achieves reliable predictive performance, effectively separating loyal subscribers from potential churners.

The primary factors influencing customer churn include contract type (month-to-month contracts exhibit significantly higher churn rates), customer tenure (longer-tenured users stay more loyal), and pricing components like high monthly charges or electronic check payments.

One major limitation of Logistic Regression for this task is its assumption of a linear decision boundary. It struggles to model non-linear relationships and multi-way feature interactions (such as high monthly charges combined with specific service add-ons) without manual feature engineering.
