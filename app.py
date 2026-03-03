import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Load your trained model and scaler
model = joblib.load('rf_model.jb')
scaler = joblib.load('scaler.jb')

st.title("👤 Customer Churn Predictor")

# --- File Uploader ---
st.header("Upload Dataset (Optional)")
uploaded_file = st.file_uploader("Choose a CSV file for bulk prediction. Please check the manual entry Summary for the column format and required columns", type=["csv"])

# Define columns that need scaling
cols_to_scale = ['Age', 'LoginFrequency', 'AmountSpent']

# --- CASE 1: USER UPLOADS A FILE ---
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
            new_df = df.copy()
        else:
            st.error(f"Upload a csv file")

        st.subheader("Uploaded Data Preview")
        st.write(df.head())

        # Scale only the required columns in the uploaded file
        new_df[cols_to_scale] = scaler.transform(new_df[cols_to_scale])
        income_map = {"Low": 0, "Medium": 1, "High": 2} 
        new_df['Widowed'] = np.where(new_df['Widowed']=='No', 0,1)
        new_df['Online Banking'] = np.where(new_df['Online Banking']=='No', 0,1)
        new_df['IncomeLevel'] = new_df['IncomeLevel'].map(income_map)
        # Rename specific columns
        new_df.rename(columns={'Widowed': 'MaritalStatus_Widowed', 'Online Banking': 'ServiceUsage_Online Banking'}, inplace=True)



        if st.button("Predict Bulk Churn"):
            preds = model.predict(new_df[['Age','LoginFrequency','AmountSpent','IncomeLevel','MaritalStatus_Widowed','ServiceUsage_Online Banking']])
            new_df['Churn_Prediction'] = ["Churn" if p == 1 else "Stay" for p in preds]
            df['Churn Prediction'] = ["Churn" if p == 1 else "Stay" for p in preds]
            st.success("Bulk Prediction Complete!")
            st.dataframe(df)
            
    except Exception as e:
        st.error(f"Error: {e}")

# --- CASE 2: NO FILE UPLOADED (Manual Input Mode) ---
else:
    st.markdown("No file uploaded. Use the sidebar for a single prediction.")
    
    # 2. Sidebar for User Inputs
    st.sidebar.header("Customer Features")

    def user_input_features():
        age = st.sidebar.slider("Age", 18, 100, 35)
        login_freq = st.sidebar.number_input("Login Frequency ", 0, 100, 10)
        amount_spent = st.sidebar.number_input("Amount Spent on Products in $", 0.0, 50000.0, 500.0)
        is_widowed = st.sidebar.radio("Marital Status: Widowed?", ["No", "Yes"])
        online_banking = st.sidebar.radio("Uses Online Banking?", ["No", "Yes"])
        income_choice = st.sidebar.selectbox("Income Level", ["Low", "Medium", "High"])
        
        income_map = {"Low": 0, "Medium": 1, "High": 2}
        
        data = {
            'Age': age,
            'LoginFrequency': login_freq,
            'AmountSpent': amount_spent,
            'IncomeLevel': income_map[income_choice],
            'MaritalStatus_Widowed': 1 if is_widowed == "Yes" else 0,
            'ServiceUsage_Online Banking': 1 if online_banking == "Yes" else 0
        }
        return pd.DataFrame(data, index=[0])

    input_df = user_input_features()
    
    output_df = input_df.copy()
    income_map = {"Low": 0, "Medium": 1, "High": 2}
    output_df.columns = [ 'Age', 'LoginFrequency','AmountSpent','IncomeLevel','Widowed','Online Banking'] 
    output_df['Widowed'] = np.where(output_df['Widowed']==0, 'No', 'Yes')
    output_df['Online Banking'] = np.where(output_df['Online Banking']==0, 'No', 'Yes')
    output_df.loc[output_df['IncomeLevel']==0, 'IncomeLevel']='Low'
    output_df.loc[output_df['IncomeLevel']==1, 'IncomeLevel']='Medium'
    output_df.loc[output_df['IncomeLevel']==2, 'IncomeLevel']='High'


    # 3. Main Display Area for Manual Input
    st.subheader("Manual Entry Summary")
    st.write(output_df)

    # Scale the manual input
    input_df[cols_to_scale] = scaler.transform(input_df[cols_to_scale])

    if st.button("Predict Single Churn Status"):
        prediction = model.predict(input_df)
        prediction_proba = model.predict_proba(input_df)

        if prediction[0] == 1:
            st.error(f"⚠️ **Prediction: This customer is likely to CHURN.**")
        else:
            st.success(f"✅ **Prediction: This customer is likely to STAY.**")
        
        st.write(f"**Churn Probability:** {prediction_proba[0][1]:.2%}")






























# import streamlit as st
# import pandas as pd
# import joblib



# # 1. Load your trained model (replace 'churn_model.pkl' with your filename)
# model = joblib.load('rf_model.jb')
# scaler = joblib.load('scaler.jb')

# st.title("📊 Customer Churn Predictor")
# st.markdown("Enter customer details below to predict the likelihood of churn.")

# # 2. Sidebar for User Inputs
# st.sidebar.header("Customer Features")

# def user_input_features():
#     age = st.sidebar.slider("Age", 18, 100, 35)
#     login_freq = st.sidebar.number_input("Login Frequency (Monthly)", 0, 100, 10)
#     amount_spent = st.sidebar.number_input("Amount Spent ($)", 0.0, 50000.0, 500.0)

    
#     # Binary Features (0 or 1)
#     is_widowed = st.sidebar.radio("Marital Status: Widowed?", ["No", "Yes"])
#     online_banking = st.sidebar.radio("Uses Online Banking?", ["No", "Yes"])
#     income_choice = st.sidebar.selectbox("Income Level", ["Low", "Medium", "High"])
#     # 2. Map the text to the numeric value your model expects
#     income_map = {"Low": 0, "Medium": 1, "High": 2}
#     income_level_numeric = income_map[income_choice]

#     # Map radio buttons to 0/1 for the model
#     data = {
#         'Age': age,
#         'LoginFrequency': login_freq,
#         'AmountSpent': amount_spent,
#         'IncomeLevel': income_level_numeric,
#         'MaritalStatus_Widowed': 1 if is_widowed == "Yes" else 0,
#         'ServiceUsage_Online Banking': 1 if online_banking == "Yes" else 0
#     }
#     return pd.DataFrame(data, index=[0])

# input_df = user_input_features()


# # 3. Main Display Area
# st.subheader("Customer Data Summary")
# st.write(input_df)

# input_df[['Age','LoginFrequency','AmountSpent']] = scaler.transform(input_df[['Age','LoginFrequency','AmountSpent']])

# if st.button("Predict Churn Status"):
#     prediction = model.predict(input_df)
#     prediction_proba = model.predict_proba(input_df)

#     if prediction[0] == 1:
#         st.error(f"⚠️ **Prediction: This customer is likely to CHURN.**")
#     else:
#         st.success(f"✅ **Prediction: This customer is likely to STAY.**")
    
#     st.write(f"Churn Probability: {prediction_proba[0][1]:.2%}")
# print(input_df)