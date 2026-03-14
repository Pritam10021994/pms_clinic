import pandas as pd
import streamlit as st
import numpy as np
import datetime as dt

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report


# Load sheet into dataframe
df = pd.read_csv("patients_100k.csv")

# Streamlit App Building
st.title("Patient Data Analysis and ML Model Training")
st.header("Easy way to analyze patient data and train ML models")
st.sidebar.header("Select the page you want to see...")
st.sidebar.text("You can select different pages to explore data and train models.")
page = st.sidebar.selectbox("Select Page", ["","Patient Data", "Clinic Statistics", "ML Model Training"])
if page == "Patient Data":
    st.header("Patient Data Overview")
    # Ensure your 'Timestamp' column is in datetime format
    df['Timestamp'] = pd.to_datetime(df['Timestamp'])

    # Get today's date (at midnight)
    today = pd.to_datetime('today').normalize()

    # Filter the DataFrame for all entries on today's date
    df_today = df[df['Timestamp'] >= today]
    #print(df_today)
    st.dataframe(df_today.tail(20))
    patient_enrol=st.sidebar.selectbox("Enter the Patient Enrollment No.: ", df['Consultation Number'].to_list())
    if patient_enrol:
        attendance=st.sidebar.selectbox("Enter the attendance: ", ["Present","Absent"])
        if attendance=="Absent":
            submitted = st.sidebar.form_submit_button("Submit")
            if submitted:
                st.warning(f"Patient with Enrollment No.: {patient_enrol} marked as Absent.")
                
            

    #st.subheader("Statistical Summary")
    #st.write(df.describe())
    #st.subheader("Missing Values")
    #st.write(df.isnull().sum())


st.sidebar.text("Developed by Pritam Singh Chauhan(Data Scientist)")
st.sidebar.text("Contact: +918560090806 | Email: pritamchauhan@zohomail.in")