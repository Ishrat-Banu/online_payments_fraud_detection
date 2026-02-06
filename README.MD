FinGuard AI: Financial Fraud Intelligence Platform
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
FinGuard AI is a production-style fraud detection platform that simulates how modern financial institutions monitor, analyze, and prevent suspicious transactions. Built with Flask, XGBoost, and SQLite, the system demonstrates end-to-end machine learning deployment, from model inference to persistent audit logging and risk visualization. This is not just a trained model; it is a fully functional fraud monitoring system.

Overview:
FinGuard AI focuses on the practical side of machine learning by embedding a fraud detection model inside a working web application. The platform enables users to scan transactions, receive probability-based risk scores, and review decisions through a structured audit trail. It mirrors the architecture commonly used in internal financial risk platforms.

Key Features:

Real-Time Fraud Detection:
Instant transaction scanning with live model predictions
Probability-based risk scoring
Configurable fraud detection threshold

Persistent Audit Trail:
Every transaction scan is stored in SQLite
User-specific activity history
Timestamped fraud decisions for traceability

Transactions Explorer:
Search across large dataset records
Compare predicted vs. actual fraud labels
Filter transactions by risk level
Toggle between dataset transactions and user-generated scans

User Authentication:  
Secure signup and login
PBKDF2 password hashing

Session-based authentication:
Risk Monitoring Dashboard  
Live fraud metrics
Detection rate visualization
System health indicators

System Architecture:


├── README.md
├── data
│   └── PS_20174392719_1491204439457_log.csv
├── flask
│   ├── app.py
│   ├── app_ibm.py
│   ├── fraud.db
│   ├── payments.pkl
│   └── templates
│       ├── audit_logs.html
│       ├── dashboard.html
│       ├── layout.html
│       ├── login.html
│       ├── profile.html
│       ├── risk_monitor.html
│       ├── scan.html
│       ├── signup.html
│       └── transactions.html
├── requirements.txt
└── training
    └── ONLINE_PAYMENTS_FRAUD_DETECTION.ipynb

Project Structure Highlights:
flask/ – Application server, routes, templates, and database
training/ – Model development and experimentation
data/ – Fraud detection dataset
payments.pkl – Serialized trained model
Dataset
This project uses the Online Payments Fraud Detection dataset from Kaggle:
https://www.kaggle.com/datasets/rupakroy/online-payments-fraud-detection-dataset
Getting Started
1. Create a Virtual Environment
python -m venv .venv
source .venv/bin/activate
2. Install Dependencies
pip install -r requirements.txt
Running the Application
Using the Local Model
python flask/app.py
Open your browser:
http://127.0.0.1:5000/login
Application Workflow
Create an account
Scan a transaction
Receive fraud prediction with probability score
Review the decision inside Audit Logs
Explore transactions through the monitoring console
Environment Variables (Optional)
Variable	Description
FLASK_SECRET_KEY	Secret key for session security
FRAUD_THRESHOLD	Minimum probability to classify fraud
TXN_MAX_RESULTS	Maximum transactions returned in search
MODEL_PROVIDER	local or external scoring provider
IBM_API_KEY	API key for IBM scoring (if used)
IBM_SCORING_URL	Endpoint for remote inference
Resetting Application Data
To clear all users and audit logs, delete the SQLite database file:
flask/fraud.db
The database will automatically reinitialize on the next launch.
What Makes This Project Strong
Many fraud detection projects stop at model training.
FinGuard AI emphasizes deployment architecture and real-world usability.
This project demonstrates:
Machine learning inference inside a production-style web system
Persistent audit logging
Searchable transaction monitoring
Risk visualization
Secure authentication
Modular project structure
Together, these components reflect how fraud monitoring platforms are implemented inside financial organizations.
Tech Stack
Backend: Flask
Machine Learning: XGBoost
Database: SQLite
Authentication: PBKDF2 hashing
Frontend: Jinja templates

