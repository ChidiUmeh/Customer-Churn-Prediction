# 👤 Customer Churn Predictor
An interactive dashboard built with Streamlit that uses a Random Forest model to predict whether a customer is likely to leave (churn) or stay.

# Features
* **Single Prediction:** Use the sidebar sliders and dropdowns to input specific customer data.
* **Bulk Prediction:** Upload a .csv file to process multiple customers at once.
* **Probability Scoring:** View the exact percentage likelihood of a customer churning.
* **Real-time Scaling:** Automatically handles feature scaling for Age, LoginFrequency, and AmountSpent.

# Tech Stack
* **Frontend:** Streamlit
* **Data Handling:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (via Joblib)

# Requirements
To run this project, ensure you have the following files in your directory:
* app.py (your main script)
* rf_model.jb (the trained Random Forest model)
* scaler.jb (the saved scaler object)

# 🔧 Installation & Setup
###  Clone the repository:
git clone https://github.com \
cd YOUR_REPO_NAME \
pip install streamlit pandas numpy joblib scikit-learn \
streamlit run app.py

# 📊 Input Features
The model expects the following features:\
**Age:** Customer's age. \
**Login Frequency:** Number of times the customer logs in. \
**Amount Spent:** Total monetary value spent. \
**Income Level:** Categorized as Low (0), Medium (1), or High (2). \
**Marital Status:** Specifically tracking if the status is 'Widowed'. \
**Service Usage:** Whether the customer uses Online Banking.


  
