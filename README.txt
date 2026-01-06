Financial Fraud Detection using FS-BEEM

This project focuses on detecting fraudulent financial transactions from highly imbalanced datasets using a custom machine learning framework called FS-BEEM (Feature-Selected Balanced Ensemble Machine Learning).

🔗 Repository: https://github.com/codeinomniverse/fraud-detection-fs-beem

About the Project

In real-world financial systems, fraud cases are very rare compared to normal transactions.
Because of this imbalance, many machine learning models show high accuracy but still fail to catch fraud cases.
To solve this problem, this project introduces FS-BEEM, a structured approach that:
balances the dataset,selects the most important features,
and combines multiple models to make better decisions.
The main goal is to improve fraud detection, not just accuracy.

What is FS-BEEM?

FS-BEEM is a simple but effective idea:
Feature-Selected → remove unnecessary features
Balanced → handle class imbalance properly
Ensemble → combine multiple models instead of relying on one
This helps the system detect fraud cases more reliably.
How It Works
The workflow of the project is as follows:
Clean and prepare the data
Split data into training and testing sets
Handle class imbalance using SMOTE
Select important features using Mutual Information

Train multiple models:
Logistic Regression
Random Forest
XGBoost
Combine predictions using weighted voting
Evaluation
Since fraud detection is an imbalanced problem, accuracy alone is not enough.
The project uses:
Recall (most important for fraud detection)
F1-score
ROC-AUC
Confusion Matrix
ROC Curve

These metrics give a realistic view of model performance.

Project Structure
fraud-detection-fs-beem/
├── Code/
│   └── fraud_fs_beem.py
├── Dataset/
│   └── dataset_link.txt
├── Research_Document.pdf
├── Case_Study.pdf
├── Video_Link.txt
└── README.md

Dataset

Name: Credit Card Fraud Detection Dataset

Source: Kaggle (ULB)

Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset is not uploaded here because of its large size.
Please download it directly from the official source.

How to Run

Install required libraries:
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn xgboost


Download creditcard.csv and place it in the project directory.

Run the script:

python fraud_fs_beem.py


The program will train the models and display results and graphs.

Documents Included

Research_Document.pdf
Explains the research idea, literature review, algorithm design, comparisons, and references.

Case_Study.pdf
Focuses on practical implementation, preprocessing steps, results, and recommendations.

Video_Link.txt
Contains the link to a 15-minute explanation video.

Why This Project?

Built specifically for imbalanced fraud data

Uses both research and practical implementation

Easy to understand and extend

Suitable for interviews, academic evaluation, and learning

Author

Rahul Kumar
MCA, Graphic Era University, Dehradun
Application Developer | Machine Learning Enthusiast

## 📊 Results & Visualizations

### Confusion Matrix
![Confusion Matrix](assets/confusion_matrix.png)

### ROC Curve
![ROC Curve](assets/roc_curve.png)

