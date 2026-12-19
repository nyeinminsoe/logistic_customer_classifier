import pandas as pd
import streamlit as st
import joblib

@st.cache_resource
def load_model():
    with open("c_churn_model.pkl", "rb") as f:
        model = joblib.load(f)
    return model
model = load_model()

st.set_page_config(page_title="Customer Churn Classifier", layout="wide")

# Typography & readability styling
st.markdown(
    """
    <style>
        /* Base text & sidebar metadata */
        .stApp, [data-testid="stSidebar"] {
            font-size: 1.05rem;
        }
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] a {
            font-weight: 500;
        }

        /* Section headings ("Model Inputs", "Prediction Result") */
        h2, h3, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
            font-weight: 700 !important;
        }
        [data-testid="stHeading"] h2 {
            font-size: 1.75rem !important;
        }

        /* Selectbox & slider labels */
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            font-size: 1rem !important;
            font-weight: 600 !important;
            color: #1f2328 !important;
        }

        /* Selected dropdown values & slider readouts */
        [data-baseweb="select"] span,
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stThumbValue"] {
            font-size: 0.98rem !important;
            font-weight: 600 !important;
        }

        /* Primary CTA button ("Predict Customer Retention") */
        .stButton > button,
        [data-testid="stBaseButton-primary"] {
            font-size: 1.08rem !important;
            font-weight: 700 !important;
        }

        /* Expander header & body */
        [data-testid="stExpander"] summary p {
            font-size: 1.02rem !important;
            font-weight: 600 !important;
        }

        /* Prediction Result metric & alert text */
        [data-testid="stMetricLabel"] p {
            font-size: 1rem !important;
            font-weight: 600 !important;
        }
        [data-testid="stMetricValue"] {
            font-weight: 700 !important;
        }
        [data-testid="stAlert"] p {
            font-size: 1rem !important;
            font-weight: 500 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# slidebar
with st.sidebar:
    st.image("parami.png", width="stretch")
    st.divider()
    st.markdown("### Introduction to Machine Learning")
    st.caption("Midterm Project")
    st.markdown(
        """
        **Name:** Nyein Min Soe  
        **Student ID:** PIUS20230027  
        **Email:** [nyeinminsoe@parami.edu.mm]
        """
    )


# title & dataset
st.title("Customer Churn Classifier")
with st.expander("About the Dataset", expanded=False):
    st.write("The dataset from an Iranian telecom company's database over a period of 12 months. A total of 3150 rows of data, each representing a customer, bear information for 13 columns.")
    st.write("The attributes that are in this dataset include are as follows: call failures, frequency of SMS, number of complaints, number of age group, the charge amount, type of service, seconds of use, status, frequency of use, and Customer Value.")
    st.write("Here is the link towards the data set - https://www.kaggle.com/datasets/alinoranianesfahani/iranian-churn-dataset")


# input
with st.container(border=True):
    st.subheader("Model Inputs")
    
    sbox_cols = st.columns(4, gap="medium")
    with sbox_cols[0]:
        Complains = int(st.selectbox(
            "Complains", 
            [1, 0], index=0, help="0 = No complaint, 1 = Has complaint"))
        
    with sbox_cols[1]:
        Charge_Amount = int(st.selectbox(
            "Charge amount", 
            list(range(10)), index=0, help="0 is lowest, 9 is highest"))
        
    with sbox_cols[2]:
        Age_Group = int(st.selectbox(
            "Age Group",
            [1,2,3,4,5], index=0, help="1 is younger age, 5 is older age"))
        
    with sbox_cols[3]:
        Status = int(st.selectbox(
            "Sim Status", 
            options=[0,1], index=0, help = "0 = active, 1 = Non-active"))

    st.divider()
    
    sld_cols = st.columns(3, gap="large")
    with sld_cols[0]:
        Call_Failure = st.slider(
            "Number of call failures", 0, 36, 6, step=1)
        Subscription_Length = st.slider(
            "Total months of subscription", 3, 47, 35, step=1)
        Seconds_of_Use = st.slider(
            "Total seconds of calls", 0, 17090, 2990, step=1)
    with sld_cols[1]:
        Frequency_of_use = st.slider(
            "Total number of calls", 0, 255, 54, step=1)
        Frequency_of_SMS =  st.slider(
            "Total number of text messages", 0, 552, 21, step=1)
    with sld_cols[2]:
        Distinct_Called_Numbers =st.slider(
            "Total number of distinct phone calls ", 0, 552, 21, step=1)
        Customer_Value = st.slider(
            "The calculated value of customer", 0.00, 2200.00, step = 0.01)





# predict
st.write("")
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    predict_button = st.button("🚀 **Predict Customer Retention**", type="primary", use_container_width=True)
if predict_button:
    input_data = pd.DataFrame([{
        "Call  Failure": Call_Failure,
        "Complains": Complains,
        "Subscription  Length": Subscription_Length,
        "Charge  Amount": Charge_Amount,
        "Seconds of Use": Seconds_of_Use,
        "Frequency of use": Frequency_of_use,
        "Frequency of SMS": Frequency_of_SMS,
        "Distinct Called Numbers": Distinct_Called_Numbers,
        "Age Group": Age_Group,
        "Status": Status,
        "Customer Value": Customer_Value}])



    model=load_model()
    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]
    confidence = float(probs[prediction] * 100)
    
    # output
    st.write("")
    with st.container(border=True):
        st.subheader("Prediction Result")
        st.divider()

        res_col1, res_col2 = st.columns([1, 1.5], gap="large")

        with res_col1:
            if prediction == 1:
                st.success(
                    "### 🎉 Retained Customer\n"
                    "Based on current usage and account metrics, **this customer is likely to stay** with the service."
                )
            else:
                st.error(
                    "### 💔 High Churn Risk\n"
                    "Based on current usage and account metrics, **this customer is likely to leave** the service."
                )

        with res_col2:
            # Show confidence with a clean metric + exact probability split
            prob_stay = float(probs[1] * 100)
            prob_leave = float(probs[0] * 100)

            st.metric(
                label="Model Confidence",
                value=f"{confidence:.1f}%",
                delta="Low Risk" if prediction == 1 else "-High Risk",
                delta_color="normal"
            )
            st.progress(confidence / 100)
            st.caption(f"Stay: **{prob_stay:.1f}%**  |  Leave: **{prob_leave:.1f}%**")






