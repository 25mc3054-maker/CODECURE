import streamlit as st
import pandas as pd
import plotly.express as px
from io import StringIO
from model import train_model, predict

st.set_page_config(page_title="Gene Resistance AI", layout="wide")

st.title("🧬 AI Antibiotic Resistance Predictor (GENE-BASED)")

# -----------------------------
# LOAD DATA
# -----------------------------
uploaded_file = st.sidebar.file_uploader("Upload Dataset")

def detect_encoding(file_obj):
    """Detect file encoding by checking BOM"""
    if isinstance(file_obj, str):
        # Local file path
        with open(file_obj, 'rb') as f:
            raw_data = f.read(4)
    else:
        # Uploaded file
        raw_data = file_obj.read(4)
        file_obj.seek(0)  # Reset pointer
    
    # Check BOM
    if raw_data[:3] == b'\xef\xbb\xbf':
        return 'utf-8-sig'
    elif raw_data[:2] == b'\xff\xfe':
        return 'utf-16'
    elif raw_data[:2] == b'\xfe\xff':
        return 'utf-16-be'
    else:
        return 'utf-8'

def load_csv(file_path):
    """Load CSV with encoding detection"""
    try:
        encoding = detect_encoding(file_path)
        return pd.read_csv(file_path, encoding=encoding, on_bad_lines='skip')
    except Exception as e:
        # Fallback to other encodings
        fallback_encodings = ['latin-1', 'cp1252', 'iso-8859-1', 'utf-16']
        for enc in fallback_encodings:
            try:
                if isinstance(file_path, str):
                    return pd.read_csv(file_path, encoding=enc, on_bad_lines='skip')
                else:
                    file_path.seek(0)
                    return pd.read_csv(file_path, encoding=enc, on_bad_lines='skip')
            except:
                continue
        
        st.error("❌ Cannot read file - unsupported encoding")
        st.stop()

if uploaded_file:
    try:
        df = load_csv(uploaded_file)
    except Exception as e:
        st.error(f"❌ Error loading uploaded file: {str(e)}")
        st.stop()
else:
    try:
        df = load_csv("data.csv")
    except FileNotFoundError:
        st.error("❌ Upload dataset or add data.csv")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading data.csv: {str(e)}")
        st.stop()

df.columns = df.columns.str.strip().str.lower()

# Map actual column names to expected antibiotic codes
column_mapping = {
    'amx/amp': 'amp',
    'cz': 'cz',
    'gen': 'gen',
    'cip': 'cip',
    'c': 'chlo'
}

# Rename columns to expected format
for old, new in column_mapping.items():
    if old in df.columns:
        df = df.rename(columns={old: new})

# Target selection
st.sidebar.subheader("🎯 Select Antibiotic to Predict")
antibiotics = ["amp", "cz", "gen", "cip", "chlo"]
possible_targets = [col for col in antibiotics if col in df.columns]

if not possible_targets:
    st.error("❌ No valid antibiotic columns found in data!")
    st.stop()

target = st.sidebar.selectbox("Target", possible_targets)

# -----------------------------
# TRAIN MODEL
# -----------------------------
model, feature_cols, encoders = train_model(df, target)

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🧬 Gene Prediction", "📄 Report"])

# =============================
# DASHBOARD
# =============================
with tab1:

    st.subheader("📊 Data Insights")

    st.plotly_chart(px.pie(df, names=target), use_container_width=True)
    st.plotly_chart(px.bar(df[target].value_counts()), use_container_width=True)

    # ✅ NEW HEATMAP FIX
    encoded_df = df.copy()

    for col in encoded_df.columns:
        if encoded_df[col].dtype == 'object':
            encoded_df[col] = encoded_df[col].astype('category').cat.codes

    encoded_df = encoded_df.drop(columns=['id','name','address' ,'email','sample_id'], errors='ignore')

    st.subheader("🔥 Correlation Heatmap")

    st.plotly_chart(
        px.imshow(
            encoded_df.corr(),
            text_auto=True,
            color_continuous_scale='RdBu'
        ),
        use_container_width=True
    )

# =============================
# GENE-BASED INPUT
# =============================
with tab2:

    st.subheader("🧬 Gene-based Resistance & Recommendation")

    # Define gene inputs
    gene_features = ["blaTEM", "mecA", "gyrA", "ermB"]

    user_input = {}

    cols = st.columns(2)

    for i, gene in enumerate(gene_features):
        with cols[i % 2]:
            val = st.selectbox(gene, ["0", "1"])
            user_input[gene.lower()] = int(val)

    # Antibiotics to evaluate
    antibiotics = ["cip", "amp", "amx", "gen", "cz"]

    if st.button("🚀 Analyze & Recommend"):

        results = {}

        for ab in ["amp", "cz", "gen", "cip", "chlo"]:
            if ab in df.columns:

                # Train model for each antibiotic
                model, feature_cols, encoders = train_model(df, ab)

                # Fill missing inputs
                for col in feature_cols:
                    if col not in user_input:
                        user_input[col] = 0

                pred = predict(model, feature_cols, encoders, user_input)

                results[ab] = pred

        # -----------------------------
        # SHOW RESULTS
        # -----------------------------
        st.subheader("🧪 Resistance Results")

        for ab, res in results.items():
            if res == 1:
                st.error(f"{ab.upper()} → Resistant ❌")
            else:
                st.success(f"{ab.upper()} → Susceptible ✅")

        # -----------------------------
        # RECOMMENDATION
        # -----------------------------
        st.subheader("💊 Recommended Antibiotic")

        safe_drugs = [ab for ab, res in results.items() if res == 0]

        if safe_drugs:
            st.success(f"✅ Best Option: {safe_drugs[0].upper()}")
        else:
            st.error("⚠️ No safe antibiotic found")
            st.markdown("### 📊 Prediction Insight")

# Clean data
clean_df = df.drop(columns=['name', 'address', 'collection_date'], errors='ignore')

# Encode categorical
for col in clean_df.columns:
    if clean_df[col].dtype == 'object':
        clean_df[col] = clean_df[col].astype('category').cat.codes

# Show heatmap
st.plotly_chart(
    px.imshow(clean_df.corr(), text_auto=True),
    use_container_width=True
)
# REPORT
# =============================
with tab3:

    st.subheader("📄 System Info")

    st.write("Model: Random Forest")
    st.write("Prediction Type: Gene-based resistance prediction")
    st.write("Target:", target)