import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from pymongo import MongoClient
import os
from dotenv import load_dotenv

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Financial Intelligence Pipeline",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Mode is now handled by .streamlit/config.toml)
st.markdown("""
<style>
    /* Metric Cards Styling */
    div[data-testid="metric-container"] {
        background-color: #1E1E1E;
        border: 1px solid #333333;
        padding: 5% 5% 5% 10%;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
</style>
""", unsafe_allow_html=True)


# --- DATA FETCHING ---
@st.cache_data(ttl=60)
def load_data():
    """Loads data from MongoDB, falling back to local JSON if not available."""
    load_dotenv()
    mongodb_uri = os.getenv("MONGODB_URI")
    db_name = "financial_insights_db"
    collection_name = "financial_data"
    
    data = []
    
    # Attempt MongoDB
    if mongodb_uri:
        try:
            client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=2000)
            db = client[db_name]
            collection = db[collection_name]
            # Exclude MongoDB object ID
            cursor = collection.find({}, {'_id': False})
            data = list(cursor)
            if data:
                st.sidebar.success("✅ Connected to MongoDB Atlas")
        except Exception as e:
            st.sidebar.warning(f"MongoDB connection failed: {e}")
            
    # Fallback to local JSON
    if not data:
        st.sidebar.info("📂 Loading from local JSON fallback...")
        try:
            with open("processed_financial_data.json", "r") as f:
                data = json.load(f)
        except Exception as e:
            st.error(f"Failed to load local fallback data: {e}")
            return pd.DataFrame()
            
    if data:
        df = pd.DataFrame(data)
        # Ensure all required columns exist to prevent KeyError
        expected_cols = ['company', 'sentiment', 'risk_level', 'management_tone', 'ai_summary', 'source_link']
        for col in expected_cols:
             if col not in df.columns:
                 df[col] = "N/A"
        return df
        
    return pd.DataFrame()


# --- UI LAYOUT ---
st.title("📈 AI-Powered Financial Intelligence Pipeline")
st.subheader("Automated Sentiment & Risk Analysis for Earnings Calls")
st.write("---")

# Fetch Data
with st.spinner("Fetching Financial Intel..."):
    df = load_data()

if df.empty:
    st.error("No data available to display. Please run the `ai.py` extraction pipeline first.")
    st.stop()


# --- SIDEBAR FILTERS ---
st.sidebar.header("🔍 Filters")
companies = ["All"] + sorted(df['company'].unique().tolist())
selected_company = st.sidebar.selectbox("Filter by Company", companies)

risk_levels = st.sidebar.multiselect(
    "Filter by Risk Level",
    options=df['risk_level'].unique().tolist(),
    default=df['risk_level'].unique().tolist()
)

sentiments = st.sidebar.multiselect(
    "Filter by Sentiment",
    options=df['sentiment'].unique().tolist(),
    default=df['sentiment'].unique().tolist()
)

# Apply Filters
# We use a copy to avoid SettingWithCopyWarning warnings later on
filtered_df = df[
    (df['risk_level'].isin(risk_levels)) &
    (df['sentiment'].isin(sentiments))
].copy()

if selected_company != "All":
    filtered_df = filtered_df[filtered_df['company'] == selected_company]


# --- KPI METRICS CARDS ---
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(label="Total Companies Analyzed", value=len(filtered_df))

with col2:
    bullish_count = len(filtered_df[filtered_df['sentiment'] == "Bullish"])
    bearish_count = len(filtered_df[filtered_df['sentiment'] == "Bearish"])
    st.metric(label="Bullish / Bearish Ratio", value=f"{bullish_count} / {bearish_count}")

with col3:
    high_risk_count = len(filtered_df[filtered_df['risk_level'] == "High"])
    st.metric(label="High-Risk Alerts", value=high_risk_count, delta="Watch Closely" if high_risk_count > 0 else "")

st.write("---")


# --- PLOTLY VISUALIZATIONS ---
st.subheader("📊 Market Indicators")

v_col1, v_col2 = st.columns(2)

indicator_title = "Overall Market Sentiment Indicator" if selected_company == "All" else f"{selected_company} Sentiment"
risk_title = "Risk Distribution" if selected_company == "All" else f"{selected_company} Risk Level"

with v_col1:
    # Logic to calculate "Average Sentiment Score" for the Gauge Chart
    # Map values: Bullish=100, Neutral=50, Bearish=0, Other/Unknown=50
    sentiment_map = {"Bullish": 100, "Neutral": 50, "Bearish": 0}
    
    # Helper to resolve lists or strange formatting
    def map_score(x):
        if isinstance(x, list):
             x = x[0] if x else "Neutral"
        val = str(x).strip()
        if "bullish" in val.lower(): return 100
        if "bearish" in val.lower(): return 0
        return 50 # Default neutral
        
    gauge_scores = filtered_df['sentiment'].apply(map_score)
    avg_score = gauge_scores.mean() if not gauge_scores.empty else 50
    
    fig_gauge = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = avg_score,
        title = {'text': indicator_title, 'font': {'size': 20, 'color': 'white'}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "white"},
            'bgcolor': "black",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 33], 'color': "red"},
                {'range': [33, 66], 'color': "gray"},
                {'range': [66, 100], 'color': "green"}
            ],
            'threshold': {
                'line': {'color': "white", 'width': 4},
                'thickness': 0.75,
                'value': avg_score
            }
        }
    ))
    # Transparent background and strict centering
    fig_gauge.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", 
        font={'color': "white"},
        margin=dict(l=40, r=40, t=60, b=40)
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with v_col2:
    # Risk Distribution Donut Chart
    # Ensure risk_level is string
    filtered_df['risk_level'] = filtered_df['risk_level'].apply(lambda x: x[0] if isinstance(x, list) else str(x))
    risk_counts = filtered_df['risk_level'].value_counts().reset_index()
    risk_counts.columns = ['Risk Level', 'Count']
    
    # Custom color mapping for Risk
    risk_color_map = {
        "Low": "rgba(40, 167, 69, 0.8)",    # Green
        "Medium": "rgba(255, 193, 7, 0.8)", # Yellow
        "High": "rgba(220, 53, 69, 0.8)",   # Red
        "Unknown": "rgba(108, 117, 125, 0.8)"# Grey
    }
    
    fig_donut = px.pie(
        risk_counts, 
        names='Risk Level', 
        values='Count', 
        hole=0.4, 
        title=risk_title,
        color='Risk Level',
        color_discrete_map=risk_color_map
    )
    # Match dark theme and cleanly show legend for the data
    fig_donut.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", 
        font={'color': "white"},
        title_font={'size': 20},
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color="white")
        )
    )
    # Force text on pie chart to be white
    fig_donut.update_traces(textfont_color='white')
    st.plotly_chart(fig_donut, use_container_width=True)
    
st.write("---")


# --- COMPANY DEEP DIVE ---
st.subheader("🏢 AI Company Deep-Dive")
if not filtered_df.empty:
    # If a specific company is selected in the sidebar, default to it in the deep dive
    deep_dive_company = st.selectbox(
        "Select a Company to Review Transcript Highlights:", 
        filtered_df['company'].unique(), 
        index=0
    )
    
    company_data = filtered_df[filtered_df['company'] == deep_dive_company].iloc[0]
    
    # Expander styling
    with st.expander(f"📖 Read Full AI Summary: {deep_dive_company}", expanded=True):
        st.markdown(f"**Management Tone Check:** `{company_data.get('management_tone', 'Unknown')}`")
        st.markdown(f"**Analyzed Risk:** `{company_data.get('risk_level', 'Unknown')}`")
        st.markdown("### Executive Summary")
        
        # Format list to bullet points if summary came back as list inside JSON
        summary_val = company_data.get('ai_summary', 'No summary available.')
        if isinstance(summary_val, list):
            for item in summary_val:
                st.write(f"- {item}")
        else:
            st.write(summary_val)
            
        st.write("")
        # Add Link Button
        source_link = company_data.get('source_link', '#')
        if source_link and source_link != 'Not Found' and source_link != 'N/A':
            st.link_button("🔊 Listen to Source Audio / Webcast", source_link)
        else:
            st.button("No Source Links Available", disabled=True)
else:
    st.info("Adjust your filters to see company deep-dives.")

st.write("---")


# --- SEARCHABLE DATA TABLE ---
st.subheader("📄 Raw Extraction Intelligence Report")
st.write("Search, sort, or download the full AI extraction history.")

# Display Dataframe visually
# Remove heavy transcript text column to make table cleaner
display_cols = ['company', 'sentiment', 'risk_level', 'management_tone', 'source_link']
# Only use requested columns that actually exist in the dataframe 
available_cols = [c for c in display_cols if c in filtered_df.columns]

st.dataframe(
    filtered_df[available_cols], 
    use_container_width=True,
    hide_index=True
)

# Download Button
csv = filtered_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Full Report as CSV",
    data=csv,
    file_name='financial_intelligence_report.csv',
    mime='text/csv',
)
