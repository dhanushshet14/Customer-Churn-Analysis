# Customer Churn Analysis

A machine learning project to predict customer churn in the telecommunications industry using Random Forest Classifier with SMOTE for handling imbalanced data. Includes a Flask web application for real-time churn prediction.

## Project Overview

Customer churn (customer attrition) is when customers stop doing business with a company. This project analyzes telco customer data to identify patterns and predict which customers are likely to churn. By identifying at-risk customers early, businesses can take proactive measures to retain them, reducing revenue loss and improving customer satisfaction.

## Business Problem

Customer acquisition costs are typically 5-25 times higher than retention costs. Understanding why customers leave and predicting churn enables:
- Targeted retention campaigns
- Improved customer service strategies
- Revenue protection
- Better resource allocation

## Features

✨ **Comprehensive EDA** - Exploratory data analysis with visualizations
✨ **Imbalanced Data Handling** - SMOTE (Synthetic Minority Over-sampling Technique) implementation
✨ **Multiple Models** - Decision Tree and Random Forest classifiers
✨ **High Accuracy** - 93% accuracy with balanced precision and recall
✨ **Web Application** - Flask-based interface for real-time predictions
✨ **Probability Scores** - Confidence levels for churn predictions
✨ **19 Input Features** - Comprehensive customer profile analysis

## Dataset Description

The dataset contains information about telco customers who left within the last month.

### Customer Demographics
- `customerID` - Unique customer identifier
- `gender` - Customer gender (Male/Female)
- `SeniorCitizen` - Whether customer is a senior citizen (1, 0)
- `Partner` - Whether customer has a partner (Yes, No)
- `Dependents` - Whether customer has dependents (Yes, No)

### Customer Account Information
- `tenure` - Number of months the customer has stayed with the company
- `Contract` - Contract term (Month-to-month, One year, Two year)
- `PaperlessBilling` - Whether customer has paperless billing (Yes, No)
- `PaymentMethod` - Payment method (Electronic check, Mailed check, Bank transfer, Credit card)
- `MonthlyCharges` - Amount charged to the customer monthly
- `TotalCharges` - Total amount charged to the customer

### Services Subscribed
- `PhoneService` - Whether customer has phone service (Yes, No)
- `MultipleLines` - Whether customer has multiple lines (Yes, No, No phone service)
- `InternetService` - Type of internet service (DSL, Fiber optic, No)
- `OnlineSecurity` - Whether customer has online security (Yes, No, No internet service)
- `OnlineBackup` - Whether customer has online backup (Yes, No, No internet service)
- `DeviceProtection` - Whether customer has device protection (Yes, No, No internet service)
- `TechSupport` - Whether customer has tech support (Yes, No, No internet service)
- `StreamingTV` - Whether customer has streaming TV (Yes, No, No internet service)
- `StreamingMovies` - Whether customer has streaming movies (Yes, No, No internet service)

### Target Variable
- `Churn` - Whether the customer churned (Yes, No)

## Project Structure

```
Customer Churn Analysis/
│
├── app.py                                  # Flask web application
├── Churn Analysis - EDA.ipynb              # Exploratory Data Analysis notebook
├── Churn_Analysis_Model_Building.ipynb     # Model training and evaluation
├── model.sav                               # Trained Random Forest model (pickle)
│
├── Data Files
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Original dataset
│   ├── tel_churn.csv                         # Processed dataset
│   └── first_telc.csv                        # Reference data for encoding
│
├── templates/
│   └── home.html                           # Web interface
│
├── images/                                 # Visualization screenshots
│   ├── CC.JPG
│   ├── Telco1.JPG - Telco6.JPG
│
└── README.md                               # Project documentation
```

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Analyzed customer demographics and service usage patterns
- Visualized churn distribution across different features
- Identified correlations between features and churn
- Discovered key insights:
  - Month-to-month contracts have higher churn rates
  - Customers without tech support are more likely to churn
  - Fiber optic internet users show higher churn
  - Senior citizens have different churn patterns

### 2. Data Preprocessing
- Handled missing values in TotalCharges column
- Converted categorical variables to numerical using one-hot encoding
- Created tenure groups (binned in 12-month intervals)
- Feature engineering: grouped tenure into meaningful segments
- Dropped unnecessary columns (customerID)

### 3. Handling Imbalanced Data
**Problem:** Original dataset had imbalanced classes (more non-churned customers)

**Solution:** Applied SMOTE (Synthetic Minority Over-sampling Technique)
- Generates synthetic samples for minority class (churned customers)
- Balances the dataset for better model training
- Improved recall for churn prediction from 47% to 95%

### 4. Model Development

**Models Tested:**
1. **Decision Tree Classifier**
   - Initial accuracy: 78%
   - After SMOTE: 92% accuracy

2. **Random Forest Classifier** (Final Model)
   - Parameters: 100 estimators, max_depth=6, min_samples_leaf=8
   - Without SMOTE: 79% accuracy
   - With SMOTE: 93% accuracy
   - Balanced precision (92%) and recall (95%) for churn class

### 5. Model Evaluation Metrics
- **Accuracy:** 93%
- **Precision (Churn):** 92%
- **Recall (Churn):** 95%
- **F1-Score (Churn):** 94%
- **Confusion Matrix:** Minimal false negatives (critical for business)

### 6. Web Application
- Flask-based interface for real-time predictions
- 19 input fields for customer information
- Returns churn prediction with confidence probability
- User-friendly Bootstrap interface

## Technologies Used

- **Python 3.x**
- **Libraries:**
  - `pandas` - Data manipulation
  - `numpy` - Numerical computations
  - `scikit-learn` - Machine learning algorithms and metrics
  - `imbalanced-learn` - SMOTE implementation
  - `seaborn` - Statistical visualizations
  - `matplotlib` - Data visualization
  - `flask` - Web framework
  - `pickle` - Model serialization
- **Frontend:**
  - HTML5
  - Bootstrap 4.3.1
  - jQuery

## Installation and Setup

### Prerequisites
```bash
pip install pandas numpy scikit-learn imbalanced-learn flask matplotlib seaborn
```

### Running the Project

1. **Clone the repository**
```bash
cd "Customer Churn Analysis"
```

2. **Update file path in app.py**
Edit line 12 in `app.py` to match your local path:
```python
df_1 = pd.read_csv(r"your_path\first_telc.csv")
```

3. **Run the Flask application**
```bash
python app.py
```

4. **Open your browser**
```
http://localhost:5000/
```

5. **Enter customer details** and click SUBMIT to get churn prediction

## How to Use the Web Application

1. Fill in all 19 customer attributes:
   - Demographics (SeniorCitizen, gender, Partner, Dependents)
   - Account info (tenure, MonthlyCharges, TotalCharges, Contract, etc.)
   - Services (PhoneService, InternetService, OnlineSecurity, etc.)

2. Click SUBMIT button

3. View results:
   - Prediction: "This customer is likely to be churned!!" or "This customer is likely to continue!!"
   - Confidence score showing prediction probability

## Key Insights from Analysis

📊 **Contract Type Impact**
- Month-to-month contracts have significantly higher churn rates
- Two-year contracts show strong customer loyalty

📊 **Service Quality Matters**
- Customers without tech support are more likely to churn
- Online security and backup services reduce churn

📊 **Tenure is Critical**
- New customers (0-12 months) have highest churn risk
- Churn rate decreases significantly after first year

📊 **Payment Method**
- Electronic check users show higher churn rates
- Automatic payment methods correlate with lower churn

📊 **Internet Service**
- Fiber optic users have higher churn despite premium service
- May indicate pricing or service quality issues

## Model Performance

### Before SMOTE
- Accuracy: 79%
- Recall for Churn: 41% (missed 59% of churners)
- Problem: Model biased toward majority class

### After SMOTE
- Accuracy: 93%
- Recall for Churn: 95% (catches 95% of churners)
- Precision: 92% (low false positives)
- **Business Impact:** Identifies almost all at-risk customers

## Business Applications

💼 **Retention Campaigns**
- Target high-risk customers with special offers
- Personalized retention strategies based on churn factors

💼 **Customer Service**
- Proactive outreach to at-risk customers
- Improve service quality in high-churn segments

💼 **Product Development**
- Address issues with fiber optic service
- Enhance value proposition for month-to-month contracts

💼 **Revenue Protection**
- Estimate potential revenue loss from churn
- Calculate ROI of retention initiatives

💼 **Resource Allocation**
- Focus retention budget on high-value at-risk customers
- Optimize customer success team efforts

## Future Improvements

- Add customer lifetime value (CLV) prediction
- Implement deep learning models (Neural Networks)
- Create customer segmentation for targeted strategies
- Add time-series analysis for churn trend prediction
- Integrate with CRM systems for automated alerts
- Develop mobile application for field teams
- Add explainable AI (SHAP values) for feature importance
- Implement A/B testing framework for retention strategies
- Create dashboard for real-time churn monitoring
- Add sentiment analysis from customer feedback

## Model Limitations

⚠️ **Data Quality Dependency** - Predictions rely on accurate input data
⚠️ **Temporal Changes** - Market conditions may affect model performance over time
⚠️ **Feature Availability** - Requires complete customer information
⚠️ **Causation vs Correlation** - Model identifies patterns, not necessarily causes

## API Endpoints

### GET `/`
Returns the home page with input form

### POST `/`
- **Input:** 19 customer attributes via form data
- **Output:** 
  - Churn prediction (churned/continue)
  - Confidence probability
  - Echoed input values

## Contributing

Contributions are welcome! Areas for contribution:
- Model optimization and hyperparameter tuning
- Additional visualization features
- API development for integration
- Mobile-responsive UI improvements
- Documentation enhancements

## License

This project is open source and available for educational and commercial purposes.

## Acknowledgments

- Dataset: Telco Customer Churn dataset
- SMOTE technique for handling imbalanced data
- Scikit-learn and imbalanced-learn libraries

---

**Note:** This project demonstrates end-to-end machine learning workflow including EDA, handling imbalanced data, model selection, evaluation, and deployment. The 93% accuracy with 95% recall makes it highly effective for identifying customers at risk of churning.

## Contact

For questions, suggestions, or collaboration opportunities, please open an issue in the repository.

---

**Business Impact:** By identifying 95% of potential churners, this model enables proactive retention strategies that can significantly reduce customer attrition and protect revenue.
