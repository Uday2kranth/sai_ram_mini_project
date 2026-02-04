import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Airbnb Open Data App", layout="wide")


def get_local_excel_files():
    return [f for f in os.listdir('.') if f.endswith('.xlsx')]


@st.cache_data
def load_excel(file_path):
    try:
        return pd.read_excel(file_path)
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None


def clean_price_like_columns(df):
    price_cols = [c for c in df.columns if any(k in c.lower() for k in ['price', 'fee', 'cost'])]
    for col in price_cols:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(r'[$,]', '', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df


def basic_preprocess(df, drop_duplicates, fill_missing):
    df_proc = df.copy()
    if drop_duplicates:
        df_proc = df_proc.drop_duplicates()
    if fill_missing:
        num_cols = df_proc.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df_proc.select_dtypes(include=['object', 'category']).columns.tolist()
        for c in num_cols:
            df_proc[c] = df_proc[c].fillna(df_proc[c].median())
        for c in cat_cols:
            df_proc[c] = df_proc[c].fillna('Missing').astype(str)
    return df_proc


def get_candidate_targets(df):
    target_keywords = ['price', 'service fee', 'service_fee', 'cleaning_fee', 'security_deposit', 'weekly_price', 'monthly_price']
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    candidates = [c for c in numeric_cols if any(k in c.lower() for k in target_keywords)]
    return candidates if candidates else numeric_cols


def get_feature_candidates(df, target_col):
    # Get all columns except the target and non-feature columns
    exclude_cols = [
        target_col,
        'id',
        'NAME',
        'host name',
        'last review',
        'house_rules',
        'license',
        'country',
        'country code'
    ]
    
    # Return all columns that are not in the exclude list
    available = [c for c in df.columns if c not in exclude_cols]
    
    # Prioritize numeric and useful categorical columns
    numeric_cols = df[available].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in available if c in ['room type', 'neighbourhood group', 'neighbourhood', 'host_identity_verified', 'instant_bookable', 'cancellation_policy']]
    
    # Return prioritized list: numeric first, then useful categoricals
    return numeric_cols + [c for c in categorical_cols if c not in numeric_cols]


def main():
    st.title("🏡 Airbnb Open Data: Preprocessing, EDA, Visualization & ML")

    st.sidebar.header("Local Excel Files")
    local_files = get_local_excel_files()
    if not local_files:
        st.sidebar.warning("No Excel files found in the current folder.")
        st.stop()

    selected_file = st.sidebar.selectbox("Select local Excel file", local_files)
    df = load_excel(selected_file)
    if df is None:
        st.stop()

    df = clean_price_like_columns(df)

    tab1, tab2, tab3 = st.tabs([
        "🧹 Preprocessing & EDA",
        "📈 Visualization",
        "🤖 Model Building"
    ])

    with tab1:
        st.subheader("Preprocessing & EDA")

        drop_duplicates = st.checkbox("Drop duplicate rows", value=True)
        fill_missing = st.checkbox("Fill missing values (median for numeric, 'Missing' for categorical)", value=True)

        df_proc = basic_preprocess(df, drop_duplicates, fill_missing)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Rows", df_proc.shape[0])
        with c2:
            st.metric("Columns", df_proc.shape[1])
        with c3:
            st.metric("Missing Cells", int(df_proc.isna().sum().sum()))

        st.write("Dataset Preview")
        st.dataframe(df_proc.head(20))

        st.write("Missing Values (by column)")
        missing = df_proc.isnull().sum()
        missing = missing[missing > 0]
        if missing.empty:
            st.success("No missing values after preprocessing.")
        else:
            st.bar_chart(missing)

        st.write("Summary Statistics")
        if not df_proc.select_dtypes(include=[np.number]).empty:
            st.dataframe(df_proc.describe())
        else:
            st.info("No numeric columns available for summary statistics.")

    with tab2:
        st.subheader("Visualization")

        # Correlation Heatmap
        st.write("### Correlation Heatmap")
        numeric_df = df_proc.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            corr_matrix = numeric_df.corr()
            fig = px.imshow(corr_matrix, 
                           text_auto='.2f',
                           aspect="auto",
                           title="Correlation Matrix",
                           color_continuous_scale='RdBu_r')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns for correlation.")

        # Neighborhood Distribution
        st.write("### Neighborhood Distribution")
        if 'neighbourhood' in df_proc.columns:
            # Get top 15 neighborhoods
            top_neighborhoods = df_proc['neighbourhood'].value_counts().head(15)
            fig = px.bar(x=top_neighborhoods.index, 
                        y=top_neighborhoods.values,
                        title="Top 15 Neighborhoods",
                        labels={'x': 'Neighborhood', 'y': 'Count'})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("neighbourhood column not found.")

        # Price Distribution
        st.write("### Price Distribution")
        if 'price' in df_proc.columns:
            fig = px.histogram(df_proc, x='price', nbins=40, title="Distribution of Price")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("price column not found.")

        # Room Type Distribution
        st.write("### Room Type Distribution")
        if 'room type' in df_proc.columns:
            room_counts = df_proc['room type'].value_counts().reset_index()
            room_counts.columns = ['Room Type', 'Count']
            fig = px.bar(room_counts, x='Room Type', y='Count', title="Room Type Count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("room type column not found.")

    with tab3:
        st.subheader("Model Building")

        target_candidates = get_candidate_targets(df_proc)
        if not target_candidates:
            st.info("No numeric target columns found for regression.")
            st.stop()

        target_col = st.selectbox("Target (Y)", target_candidates)
        feature_candidates = get_feature_candidates(df_proc, target_col)
        selected_features = st.multiselect("Input Features (X)", feature_candidates, default=feature_candidates[:5])

        if not selected_features:
            st.info("Select at least one input feature.")
            st.stop()

        data_model = df_proc[selected_features + [target_col]].dropna()
        X = data_model[selected_features]
        y = data_model[target_col]

        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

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

        model = RandomForestRegressor(n_estimators=150, random_state=42)
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])

        test_size = st.slider("Test size", 0.1, 0.4, 0.2, 0.05)

        if st.button("Train & Evaluate"):
            with st.spinner("Training model..."):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                pipeline.fit(X_train, y_train)
                preds = pipeline.predict(X_test)

                rmse = np.sqrt(mean_squared_error(y_test, preds))
                mae = mean_absolute_error(y_test, preds)
                r2 = r2_score(y_test, preds)

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("RMSE", f"{rmse:.2f}")
                with c2:
                    st.metric("MAE", f"{mae:.2f}")
                with c3:
                    st.metric("R²", f"{r2:.3f}")

                fig = px.scatter(x=y_test, y=preds, labels={'x': 'Actual', 'y': 'Predicted'}, title="Actual vs Predicted")
                st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()