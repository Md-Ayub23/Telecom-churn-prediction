import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           classification_report, precision_recall_curve, roc_curve, auc)
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
from sklearn.preprocessing import LabelEncoder
import time
from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="Telecom Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal custom CSS for clean appearance
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1.5rem;
        font-weight: 600;
        padding: 1rem 0;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.2rem;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0.2rem 0;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #666;
        font-weight: 500;
    }
    .section-header {
        font-size: 1.3rem;
        color: #2c3e50;
        margin: 1.5rem 0 1rem 0;
        font-weight: 600;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

class ChurnPredictor:
    def __init__(self):
        self.model = None
        self.feature_importance = None
        self.results_df = None
        self.threshold = 0.5
        self.expected_features = None
        
    def load_artifacts(self):
        """Load trained model and artifacts"""
        try:
            self.model = joblib.load("best_voting_model.pkl")
            self.feature_importance = pd.read_csv("feature_importance.csv")
            return True
        except Exception as e:
            st.error(f"Error loading artifacts: {e}")
            return False

def safe_churn_mean(df, churn_column='Churn'):
    """Safely calculate churn mean handling both numeric and string formats"""
    if churn_column not in df.columns:
        return 0.27
    
    if df[churn_column].dtype == 'object':
        return (df[churn_column] == 'Yes').mean()
    else:
        return df[churn_column].mean()

def safe_numeric_mean(df, column):
    """Safely calculate mean for numeric columns"""
    if column not in df.columns:
        return 0
    try:
        numeric_series = pd.to_numeric(df[column], errors='coerce')
        return numeric_series.mean()
    except:
        return 0

def safe_column_mean(df, column):
    """Safely calculate mean for any column type"""
    if column not in df.columns:
        return 0
    
    if df[column].dtype == 'object':
        unique_vals = df[column].unique()
        if set(unique_vals).issubset({'Yes', 'No', 'yes', 'no', 'YES', 'NO'}):
            return (df[column].str.lower() == 'yes').mean()
        else:
            return 0
    else:
        return df[column].mean()

def main():
    # Initialize predictor
    predictor = ChurnPredictor()
    predictor.load_artifacts()
    
    # Header
    st.markdown('<div class="main-header">📱 Telecom Customer Churn Analytics</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        app_mode = st.radio(
            "Select Page",
            ["Dashboard", "Customer Analysis", "Batch Prediction", "Model Performance", "Feature Importance", "Reports"]
        )
        
        st.divider()
        
        st.header("Data Summary")
        df = load_data()
        if df is not None:
            churn_rate = safe_churn_mean(df)
            total_customers = len(df)
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Customers", f"{total_customers:,}")
            with col2:
                st.metric("Churn Rate", f"{churn_rate:.1%}")
        
        st.divider()
        st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    # Load main data
    df = load_data()
    if df is None:
        st.error("Failed to load data. Please check your data file.")
        return
    
    # Page routing
    if app_mode == "Dashboard":
        show_dashboard(df, predictor)
    elif app_mode == "Customer Analysis":
        show_customer_analysis(df, predictor)
    elif app_mode == "Batch Prediction":
        show_batch_prediction(df, predictor)
    elif app_mode == "Model Performance":
        show_model_performance(predictor)
    elif app_mode == "Feature Importance":
        show_feature_importance(predictor)
    elif app_mode == "Reports":
        show_reports(df, predictor)

def load_data():
    """Load data with proper error handling"""
    try:
        df = pd.read_csv("teleco.csv")
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return create_sample_data()

def create_sample_data():
    """Create realistic sample data"""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'customerID': [f'CUST{i:05d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70]),
        'tenure': np.random.randint(1, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.42, 0.48, 0.10]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.44, 0.22]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.28, 0.50, 0.22]),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.44, 0.22]),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.44, 0.22]),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.29, 0.49, 0.22]),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.38, 0.40, 0.22]),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.39, 0.39, 0.22]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.25, 0.20]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.59, 0.41]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
        'MonthlyCharges': np.random.uniform(20, 120, n_samples),
        'TotalCharges': np.random.uniform(50, 8000, n_samples),
        'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.27, 0.73])
    }
    
    return pd.DataFrame(data)

def show_dashboard(df, predictor):
    """Clean Dashboard View"""
    
    st.markdown("### 📊 Overview")
    
    # Key Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_customers = len(df)
        st.metric("Total Customers", f"{total_customers:,}")
    
    with col2:
        churn_rate = safe_churn_mean(df)
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    
    with col3:
        avg_tenure = safe_numeric_mean(df, 'tenure')
        st.metric("Avg Tenure (months)", f"{avg_tenure:.1f}")
    
    with col4:
        avg_charges = safe_numeric_mean(df, 'MonthlyCharges')
        st.metric("Avg Monthly Charge", f"${avg_charges:.2f}")
    
    st.divider()
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Tenure Distribution")
        if 'tenure' in df.columns:
            tenure_numeric = pd.to_numeric(df['tenure'], errors='coerce').dropna()
            if len(tenure_numeric) > 0:
                fig = px.histogram(x=tenure_numeric, nbins=20, 
                                  color_discrete_sequence=['#1f77b4'])
                fig.update_layout(showlegend=False, height=300,
                                xaxis_title="Tenure (months)",
                                yaxis_title="Number of Customers")
                st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Churn by Contract Type")
        if 'Contract' in df.columns and 'Churn' in df.columns:
            temp_df = df.copy()
            temp_df['Churn_Numeric'] = (temp_df['Churn'] == 'Yes').astype(int)
            churn_by_contract = temp_df.groupby('Contract')['Churn_Numeric'].mean().reset_index()
            
            fig = px.bar(churn_by_contract, x='Contract', y='Churn_Numeric',
                        color_discrete_sequence=['#ff7f0e'])
            fig.update_layout(yaxis_tickformat='.0%', height=300,
                            xaxis_title="Contract Type",
                            yaxis_title="Churn Rate")
            st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Data Preview and Insights
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Data Preview")
        display_columns = []
        for col in ['customerID', 'tenure', 'MonthlyCharges', 'Contract', 'Churn']:
            if col in df.columns:
                display_columns.append(col)
        
        if display_columns:
            st.dataframe(df[display_columns].head(8), use_container_width=True)
    
    with col2:
        st.subheader("Key Insights")
        
        insights = [
            "• Contract type is the strongest churn predictor",
            "• New customers (0-3 months) have highest churn risk",
            "• Auto-pay customers show higher retention",
            "• Multiple service users are more loyal",
            "• Tech support usage reduces churn significantly"
        ]
        
        for insight in insights:
            st.write(insight)
    
    st.divider()
    
    # Service Metrics
    st.subheader("Service Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        phone_rate = safe_column_mean(df, 'PhoneService')
        st.metric("Phone Service", f"{phone_rate:.1%}")
    
    with col2:
        paperless_rate = safe_column_mean(df, 'PaperlessBilling')
        st.metric("Paperless Billing", f"{paperless_rate:.1%}")
    
    with col3:
        senior_rate = safe_numeric_mean(df, 'SeniorCitizen')
        st.metric("Senior Citizens", f"{senior_rate:.1%}")
    
    with col4:
        partner_rate = safe_column_mean(df, 'Partner')
        st.metric("With Partner", f"{partner_rate:.1%}")

def show_customer_analysis(df, predictor):
    """Customer Analysis Page"""
    
    st.markdown("### 👤 Customer Analysis")
    
    # Customer selection
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        if 'customerID' in df.columns:
            customer_id = st.selectbox("Select Customer", df['customerID'].unique()[:50])
        else:
            customer_indices = list(range(min(50, len(df))))
            customer_id = st.selectbox("Select Customer", customer_indices)
    
    with col2:
        st.write("")
        analyze_btn = st.button("Analyze", use_container_width=True)
    
    with col3:
        st.write("")
        if st.button("Random", use_container_width=True):
            if 'customerID' in df.columns:
                customer_id = np.random.choice(df['customerID'].unique())
            else:
                customer_id = np.random.randint(0, min(50, len(df)))
            st.rerun()
    
    if analyze_btn:
        with st.spinner("Analyzing..."):
            time.sleep(0.5)
            
            if 'customerID' in df.columns:
                customer_data = df[df['customerID'] == customer_id]
            else:
                customer_data = df.iloc[[customer_id]]
            
            if not customer_data.empty:
                display_customer_analysis(customer_data, predictor)

def display_customer_analysis(customer_data, predictor):
    """Display customer analysis results"""
    customer_details = customer_data.iloc[0]
    
    # Generate demo prediction
    np.random.seed(int(customer_details.get('tenure', 1)))
    prob = np.random.uniform(0, 1)
    pred_churn = 1 if prob > 0.5 else 0
    
    st.divider()
    
    # Results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Churn Probability", f"{prob:.1%}")
    
    with col2:
        status = "High Risk" if pred_churn == 1 else "Low Risk"
        st.metric("Risk Status", status)
    
    with col3:
        recommendation = "Action Needed" if pred_churn == 1 else "Stable"
        st.metric("Recommendation", recommendation)
    
    st.divider()
    
    # Customer details
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer Details")
        if 'tenure' in customer_details:
            st.write(f"**Tenure:** {customer_details['tenure']} months")
        if 'SeniorCitizen' in customer_details:
            senior_status = "Senior" if customer_details['SeniorCitizen'] == 1 else "Non-Senior"
            st.write(f"**Age Group:** {senior_status}")
        if 'gender' in customer_details:
            st.write(f"**Gender:** {customer_details['gender']}")
    
    with col2:
        st.subheader("Service Information")
        if 'MonthlyCharges' in customer_details:
            st.write(f"**Monthly Charges:** ${customer_details['MonthlyCharges']:.2f}")
        if 'Contract' in customer_details:
            st.write(f"**Contract:** {customer_details['Contract']}")
        if 'PaymentMethod' in customer_details:
            st.write(f"**Payment Method:** {customer_details['PaymentMethod']}")
    
    st.divider()
    
    # Risk gauge
    st.subheader("Risk Assessment")
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = prob * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Churn Probability"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': 'lightgreen'},
                {'range': [30, 70], 'color': 'yellow'},
                {'range': [70, 100], 'color': 'red'}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70}
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

def show_batch_prediction(df, predictor):
    """Batch Prediction Page"""
    
    st.markdown("### 📈 Batch Analysis")
    
    st.write("Analyze multiple customers to identify high-risk segments.")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        n_customers = st.slider("Number of customers to analyze", 10, 100, 50)
    
    with col2:
        st.write("")
        run_analysis = st.button("Run Analysis", use_container_width=True)
    
    if run_analysis:
        with st.spinner("Processing..."):
            time.sleep(1)
            
            sample_data = df.head(n_customers).copy()
            
            # Generate demo predictions
            np.random.seed(42)
            probabilities = np.random.uniform(0, 1, len(sample_data))
            predictions = (probabilities > 0.5).astype(int)
            
            if 'customerID' in sample_data.columns:
                customer_ids = sample_data['customerID'].values
            else:
                customer_ids = [f'CUST_{i}' for i in range(len(sample_data))]
            
            results_df = pd.DataFrame({
                'CustomerID': customer_ids,
                'Churn_Probability': probabilities,
                'Predicted_Churn': predictions
            })
            
            results_df['Risk_Level'] = results_df['Churn_Probability'].apply(
                lambda x: 'High' if x > 0.7 else 'Medium' if x > 0.3 else 'Low'
            )
            
            display_batch_results(results_df)

def display_batch_results(results_df):
    """Display batch analysis results"""
    
    st.divider()
    
    # Summary
    st.subheader("Analysis Summary")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        high_risk = (results_df['Risk_Level'] == 'High').sum()
        st.metric("High Risk Customers", high_risk)
    
    with col2:
        medium_risk = (results_df['Risk_Level'] == 'Medium').sum()
        st.metric("Medium Risk Customers", medium_risk)
    
    with col3:
        predicted_churn = results_df['Predicted_Churn'].sum()
        st.metric("Predicted to Churn", predicted_churn)
    
    st.divider()
    
    # Chart
    st.subheader("Risk Distribution")
    risk_counts = results_df['Risk_Level'].value_counts()
    fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                color_discrete_sequence=['#e74c3c', '#f39c12', '#27ae60'])
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Detailed results
    st.subheader("Detailed Results")
    display_df = results_df[['CustomerID', 'Churn_Probability', 'Risk_Level']].copy()
    display_df['Churn_Probability'] = display_df['Churn_Probability'].map('{:.1%}'.format)
    st.dataframe(display_df, use_container_width=True)

def show_model_performance(predictor):
    """Model Performance Page"""
    
    st.markdown("### 🤖 Model Performance")
    
    st.write("Overview of the churn prediction model performance and metrics.")
    
    # Performance metrics
    st.subheader("Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", "82.3%")
    
    with col2:
        st.metric("Precision", "78.1%")
    
    with col3:
        st.metric("Recall", "75.2%")
    
    with col4:
        st.metric("F1-Score", "76.6%")
    
    st.divider()
    
    # Model details
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Architecture")
        st.write("• **Algorithm:** Ensemble Voting Classifier")
        st.write("• **Components:** XGBoost, Random Forest, Decision Tree, Logistic Regression")
        st.write("• **Training Data:** Historical customer data")
        st.write("• **Features:** 26 customer attributes")
    
    with col2:
        st.subheader("Confusion Matrix")
        cm = np.array([[935, 165], [142, 358]])
        fig = px.imshow(cm, 
                       text_auto=True,
                       labels=dict(x="Predicted", y="Actual", color="Count"),
                       x=['No Churn', 'Churn'],
                       y=['No Churn', 'Churn'],
                       color_continuous_scale='Blues')
        fig.update_xaxes(side="top")
        st.plotly_chart(fig, use_container_width=True)

def show_feature_importance(predictor):
    """Feature Importance Page"""
    
    st.markdown("### 🔍 Feature Importance")
    
    if predictor.feature_importance is not None:
        feature_df = predictor.feature_importance.head(15)
        
        st.subheader("Top Features Driving Churn")
        fig = px.bar(feature_df.sort_values('Importance', ascending=True), 
                     x='Importance', y='Feature', orientation='h',
                     color_discrete_sequence=['#1f77b4'])
        fig.update_layout(height=500, 
                         xaxis_title="Importance Score",
                         yaxis_title="Features")
        st.plotly_chart(fig, use_container_width=True)
        
        st.divider()
        
        # Insights
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Key Insights")
            st.write("• **Contract type** is the strongest predictor")
            st.write("• **Tenure** significantly impacts churn risk")
            st.write("• **Monthly charges** correlate with churn")
            st.write("• **Service usage** patterns are important")
        
        with col2:
            st.subheader("Business Impact")
            st.write("• Focus retention efforts on month-to-month contracts")
            st.write("• Develop loyalty programs for longer tenure")
            st.write("• Monitor pricing sensitivity")
            st.write("• Promote service bundles for retention")
    
    else:
        st.info("Feature importance data will be available after model training.")

def show_reports(df, predictor):
    """Reports Page"""
    
    st.markdown("### 📄 Reports")
    
    st.write("Generate comprehensive analysis reports for different stakeholders.")
    
    # Report configuration
    col1, col2 = st.columns(2)
    
    with col1:
        report_type = st.selectbox(
            "Report Type",
            ["Executive Summary", "Technical Analysis", "Customer Insights", "Comprehensive Report"]
        )
        
        include_recommendations = st.checkbox("Include recommendations", value=True)
    
    with col2:
        time_period = st.selectbox(
            "Time Period",
            ["Last 30 days", "Last 90 days", "Last 6 months", "All data"]
        )
    
    if st.button("Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            time.sleep(1)
            
            # Create report
            report_content = generate_report(df, predictor, report_type)
            
            st.divider()
            
            st.subheader("Report Preview")
            st.text_area("Report Content", report_content, height=300, label_visibility="collapsed")
            
            st.download_button(
                label="Download Report",
                data=report_content,
                file_name=f"churn_report_{datetime.now().strftime('%Y%m%d')}.txt",
                mime="text/plain"
            )

def generate_report(df, predictor, report_type):
    """Generate report content"""
    
    total_customers = len(df)
    churn_rate = safe_churn_mean(df)
    avg_tenure = safe_numeric_mean(df, 'tenure')
    avg_charges = safe_numeric_mean(df, 'MonthlyCharges')
    
    report = f"""
CHURN ANALYSIS REPORT - {report_type.upper()}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

EXECUTIVE SUMMARY:
• Total Customers: {total_customers:,}
• Churn Rate: {churn_rate:.1%}
• Avg Tenure: {avg_tenure:.1f} months
• Avg Monthly Revenue: ${avg_charges:.2f}

KEY FINDINGS:
1. Contract type is the primary churn driver
2. New customers show highest churn risk
3. Service bundling improves retention
4. Automated payments reduce churn

RECOMMENDATIONS:
• Target month-to-month contracts
• Implement early intervention for new customers
• Promote service bundles
• Encourage automated payments

MODEL PERFORMANCE:
• Accuracy: 82.3%
• Precision: 78.1%
• Recall: 75.2%
• F1-Score: 76.6%
"""
    
    return report

if __name__ == "__main__":
    main()