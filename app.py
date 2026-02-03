import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.feature_selection import mutual_info_regression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Page Config
st.set_page_config(page_title="Airbnb Data Analysis App", layout="wide")

# --- Helper Functions ---

def get_local_files():
    """Finds all CSV and Excel files in the current directory."""
    files = [f for f in os.listdir('.') if f.endswith(('.csv', '.xlsx', '.xls'))]
    return files

@st.cache_data
def load_data(file_path_or_buffer):
    """Loads data from a file path or an uploaded file object."""
    try:
        # Check if input is a string (file path) or a file-like object (uploaded file)
        if isinstance(file_path_or_buffer, str):
            if file_path_or_buffer.endswith('.csv'):
                df = pd.read_csv(file_path_or_buffer)
            else:
                df = pd.read_excel(file_path_or_buffer)
        else:
            # It's an uploaded file object
            if file_path_or_buffer.name.endswith('.csv'):
                df = pd.read_csv(file_path_or_buffer)
            else:
                df = pd.read_excel(file_path_or_buffer)
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def clean_price(df):
    """Cleans price-like columns if they are strings."""
    # Identify columns that look like price (contain 'price' or 'fee')
    target_cols = [c for c in df.columns if 'price' in c.lower() or 'fee' in c.lower()]
    
    for col in target_cols:
        if df[col].dtype == 'object':
            # Remove '$', ',', and convert to float
            df[col] = df[col].astype(str).str.replace(r'[$,]', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def preprocess_for_modeling(df, target_col):
    """
    Prepares data for modeling:
    1. Separates features (X) and target (y).
    2. Drops rows where target is NaN.
    3. Handles mixed types in categorical columns by filling NaNs and converting to string.
    """
    # Drop rows where target is missing
    df_model = df.dropna(subset=[target_col]).copy()
    
    # Separate Target
    y = df_model[target_col]
    X = df_model.drop(columns=[target_col])
    
    # For regression we keep y as numeric target
    
    # Identify column types
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # IMPORTANT FIX: Handle mixed types in categorical columns
    # Fill missing values with 'Missing' and force conversion to string
    X[cat_cols] = X[cat_cols].fillna('Missing').astype(str)
    
    # Note: we do not automatically drop high-cardinality columns here because
    # the user will select which features to use for modeling.

    return X, y, num_cols, cat_cols

# --- Main App ---

def main():
    st.title("📊 Airbnb Data Analysis: EDA & ML Mini Project")
    
    # Sidebar: Data Source Selection
    st.sidebar.header("Data Source")
    data_source = st.sidebar.radio("Choose Data Source", ["Upload File", "Select Local File"])
    
    df = None
    
    if data_source == "Upload File":
        uploaded_file = st.sidebar.file_uploader("Upload your Airbnb Dataset", type=["csv", "xlsx"])
        if uploaded_file is not None:
            df = load_data(uploaded_file)
            
    elif data_source == "Select Local File":
        local_files = get_local_files()
        if local_files:
            selected_file = st.sidebar.selectbox("Select a file from current folder", local_files)
            if selected_file:
                df = load_data(selected_file)
        else:
            st.sidebar.warning("No CSV or Excel files found in the current folder.")
    
    # Main App Logic
    if df is not None:
        # Clean Data
        df = clean_price(df)
        
        # Create Tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📄 Data Preview", "🔍 EDA", "📈 Visualization", "🤖 Modeling"])
        
        # --- Tab 1: Data Preview ---
        with tab1:
            st.subheader("Raw Data")
            st.dataframe(df.head())
            
            c1, c2 = st.columns(2)
            with c1:
                st.write("**Dataset Shape:**", df.shape)
                st.write("**Column Data Types:**")
                st.dataframe(df.dtypes.astype(str))
            with c2:
                st.write("**Summary Statistics:**")
                st.dataframe(df.describe())

        # --- Tab 2: EDA ---
        with tab2:
            st.subheader("Exploratory Data Analysis")
            
            # Missing Values
            st.write("### Missing Values")
            missing = df.isnull().sum()
            missing = missing[missing > 0]
            if not missing.empty:
                st.bar_chart(missing)
            else:
                st.success("No missing values found!")
            
            # Correlation Heatmap (Numeric Only)
            st.write("### Correlation Matrix")
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.shape[1] > 1:
                fig, ax = plt.subplots(figsize=(10, 8))
                sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
                st.pyplot(fig)
            else:
                st.info("Not enough numeric columns for correlation matrix.")

        # --- Tab 3: Visualizations ---
        with tab3:
            st.subheader("Interactive Visualizations")
            
            viz_type = st.selectbox("Choose Visualization", ["Histogram", "Boxplot", "Scatter Plot"])
            columns = df.columns.tolist()
            
            if viz_type == "Histogram":
                col = st.selectbox("Select Column", columns, index=len(columns)-1)
                fig = px.histogram(df, x=col, title=f"Distribution of {col}")
                st.plotly_chart(fig, use_container_width=True)
                
            elif viz_type == "Boxplot":
                y_col = st.selectbox("Select Numeric Column (Y)", df.select_dtypes(include=np.number).columns)
                x_col = st.selectbox("Select Categorical Column (X)", df.select_dtypes(include='object').columns)
                fig = px.box(df, x=x_col, y=y_col, title=f"{y_col} by {x_col}")
                st.plotly_chart(fig, use_container_width=True)
                
            elif viz_type == "Scatter Plot":
                x_col = st.selectbox("X Axis", df.select_dtypes(include=np.number).columns, index=0)
                y_col = st.selectbox("Y Axis", df.select_dtypes(include=np.number).columns, index=1)
                color_col = st.selectbox("Color By (Optional)", [None] + list(df.columns))
                fig = px.scatter(df, x=x_col, y=y_col, color=color_col, title=f"{y_col} vs {x_col}")
                st.plotly_chart(fig, use_container_width=True)

        # --- Tab 4: Modeling (Regression Only) ---
        with tab4:
            st.subheader("Machine Learning")

            st.write("### Regression Modeling (Random Forest)")

            # 1. Select Target: restrict to specific regression targets only
            target_keywords = ['price', 'season', 'service fee', 'service_fee', 'session fee', 'session_fee']
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            candidate_targets = [c for c in numeric_cols if any(k in c.lower() for k in target_keywords)]
            if not candidate_targets:
                # fallback: numeric columns with enough data and variation
                candidate_targets = [c for c in numeric_cols if df[c].notna().mean() >= 0.5 and df[c].nunique() > 5]
            if not candidate_targets:
                candidate_targets = numeric_cols

            default_target = candidate_targets[0] if candidate_targets else df.columns[-1]
            target_col = st.selectbox("Select Target Variable (what you want to predict)", candidate_targets, index=candidate_targets.index(default_target))

            # 2. Use only important input features (reduce options)
            X_all, y_all, num_cols_all, cat_cols_all = preprocess_for_modeling(df, target_col)

            # Prepare data for mutual information: label-encode categoricals, fill numerics
            X_mi = X_all.copy()
            for c in num_cols_all:
                X_mi[c] = X_mi[c].fillna(X_mi[c].median())
            le_map = {}
            for c in cat_cols_all:
                X_mi[c] = X_mi[c].fillna('Missing').astype(str)
                le = LabelEncoder()
                try:
                    X_mi[c] = le.fit_transform(X_mi[c])
                    le_map[c] = le
                except Exception:
                    # fallback: convert to categorical codes
                    X_mi[c] = X_mi[c].astype('category').cat.codes

            if X_mi.shape[0] > 1 and X_mi.shape[1] > 0:
                try:
                    discrete_mask = [c in cat_cols_all for c in X_mi.columns]
                    mi_scores = mutual_info_regression(X_mi, y_all, discrete_features=discrete_mask, random_state=42)
                    score_map = dict(zip(X_mi.columns, mi_scores))
                    # Keep only top-N features by MI to keep model fast
                    top_n = 5
                    impactful_features = [f for f, s in sorted(score_map.items(), key=lambda x: x[1], reverse=True)][:top_n]
                    # if all scores zero, fallback to top-5 by raw order
                    if not any(score_map.values()):
                        impactful_features = [f for f, s in sorted(score_map.items(), key=lambda x: x[1], reverse=True)][:top_n]
                except Exception:
                    impactful_features = [c for c in X_all.columns]
            else:
                impactful_features = [c for c in X_all.columns]

            # Keep only important features (fallback to impactful features if none found)
            preferred_features = [
                'minimum_nights',
                'number_of_reviews',
                'reviews_per_month',
                'availability_365',
                'bedrooms',
                'beds',
                'bathrooms',
                'room_type',
                'neighbourhood_group',
                'neighbourhood',
                'latitude',
                'longitude'
            ]
            available_features = [c for c in preferred_features if c in df.columns and c != target_col]
            if not available_features:
                available_features = [c for c in impactful_features if c != target_col]

            sel_features = st.multiselect("Select Input Features", available_features, default=available_features[:3])

            if not sel_features:
                st.info("Select at least one feature to train the regressor.")
            else:
                # Prepare data limited to selected features
                X_full = df[sel_features].copy()
                y_full = df[target_col].copy()

                # Identify numeric and categorical among selected
                num_cols = X_full.select_dtypes(include=[np.number]).columns.tolist()
                cat_cols = X_full.select_dtypes(include=['object', 'category']).columns.tolist()

                # Warn about high-cardinality categorical features
                high_card = [c for c in cat_cols if X_full[c].nunique() > 50]
                if high_card:
                    st.warning(f"Selected categorical features with high cardinality: {high_card}. This may increase model size and slow training.")

                user_input = {}
                for col in sel_features:
                    if col in num_cols:
                        # Use a slider for numeric inputs to avoid typing mistakes
                        col_series = X_full[col].dropna()
                        if col_series.empty:
                            default_val = 0.0
                            user_input[col] = st.number_input(f"{col} (numeric)", value=float(default_val))
                        else:
                            col_min = float(col_series.min())
                            col_max = float(col_series.max())
                            default_val = float(col_series.mean())
                            # Clamp default into min/max
                            if default_val < col_min:
                                default_val = col_min
                            if default_val > col_max:
                                default_val = col_max
                            if col_min == col_max:
                                user_input[col] = st.number_input(f"{col} (numeric)", value=float(default_val))
                            else:
                                # choose a reasonable step
                                step = (col_max - col_min) / 100.0
                                if step == 0:
                                    step = 1.0
                                try:
                                    user_input[col] = st.slider(f"{col} (numeric)", min_value=col_min, max_value=col_max, value=default_val, step=step)
                                except Exception:
                                    # fallback if slider can't handle floats nicely
                                    user_input[col] = st.number_input(f"{col} (numeric)", value=float(default_val))
                    else:
                        # For categorical features prefer dropdowns. If too many unique values,
                        # show the top values and an "Other" option that reveals a text field.
                        col_series = X_full[col].dropna()
                        unique_vals = col_series.unique().tolist()
                        if not unique_vals:
                            user_input[col] = st.text_input(f"{col} (categorical - enter value)")
                        elif len(unique_vals) <= 20:
                            user_input[col] = st.selectbox(f"{col} (categorical)", options=[str(v) for v in unique_vals])
                        else:
                            top_vals = list(col_series.value_counts().index.astype(str)[:20])
                            options = top_vals + ["Other (type below)"]
                            choice = st.selectbox(f"{col} (categorical)", options=options)
                            if choice == "Other (type below)":
                                # example placeholder helps users know format
                                example_val = ''
                                try:
                                    example_val = str(col_series.mode().iloc[0])
                                except Exception:
                                    example_val = ''
                                user_input[col] = st.text_input(f"{col} (categorical - enter value)", placeholder=(f"e.g. {example_val}" if example_val else None))
                            else:
                                user_input[col] = choice

                if st.button("🚀 Train Regressor and Predict"):
                    with st.spinner("Training RandomForestRegressor and predicting..."):
                        try:
                            # Drop rows where target is missing
                            train_df = pd.concat([X_full, y_full], axis=1).dropna(subset=[target_col]).copy()
                            X = train_df[sel_features]
                            y = train_df[target_col]

                            # Split
                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                            # Pipelines
                            numeric_transformer = Pipeline(steps=[
                                ('imputer', SimpleImputer(strategy='median')),
                                ('scaler', StandardScaler())
                            ])
                            categorical_transformer = Pipeline(steps=[
                                ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
                                ('onehot', OneHotEncoder(handle_unknown='ignore'))
                            ])

                            preprocessor = ColumnTransformer(transformers=[
                                ('num', numeric_transformer, num_cols),
                                ('cat', categorical_transformer, cat_cols)
                            ])

                            # Use a smaller forest to reduce training time for interactive use
                            model = RandomForestRegressor(n_estimators=50, random_state=42)
                            pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])

                            pipeline.fit(X_train, y_train)

                            # Evaluate
                            y_pred = pipeline.predict(X_test)
                            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                            r2 = r2_score(y_test, y_pred)

                            col1, col2 = st.columns(2)
                            with col1:
                                st.metric("RMSE", f"{rmse:.2f}")
                            with col2:
                                st.metric("R² Score", f"{r2:.4f}")

                            # Prepare user input as DataFrame for prediction
                            user_df = pd.DataFrame([user_input], columns=sel_features)

                            # Ensure types for numeric columns
                            for c in num_cols:
                                user_df[c] = pd.to_numeric(user_df[c], errors='coerce')

                            pred = pipeline.predict(user_df)[0]
                            st.success(f"Predicted {target_col}: {pred:.4f}")

                            # Plot Actual vs Predicted
                            fig_res = px.scatter(x=y_test, y=y_pred, labels={'x': 'Actual', 'y': 'Predicted'}, title="Actual vs Predicted")
                            fig_res.add_shape(type="line", line=dict(dash='dash'), x0=y.min(), y0=y.max(), x1=y.min(), y1=y.max())
                            st.plotly_chart(fig_res)

                        except Exception as e:
                            st.error(f"An error occurred during training/prediction: {e}")

    elif data_source == "Upload File" and df is None:
        st.info("Waiting for file upload...")
    elif data_source == "Select Local File" and df is None:
        st.info("Select a file from the sidebar.")

if __name__ == "__main__":
    main()