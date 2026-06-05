import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_data
from src.model import DimReduction

st.set_page_config(page_title="Dim Reduction", page_icon="📐", layout="wide")
st.title("📐 Dimensionality Reduction")
st.markdown("PCA-based dimensionality reduction with explained variance analysis.")

dataset_name = st.selectbox("Dataset", ["wine", "iris", "breast_cancer"])
X, y, fn = load_data(dataset_name)

n_components = st.slider("Components", 2, min(10, X.shape[1]), 2)
if st.button("Reduce", type="primary"):
    dr = DimReduction(n_components=n_components)
    X_red = dr.fit_transform(X)
    ev = dr.get_explained_variance()
    st.metric("Total Explained Variance", f"{sum(ev):.1%}")
    df_ev = pd.DataFrame({"PC": range(1, len(ev)+1), "Explained": ev, "Cumulative": np.cumsum(ev)})
    st.bar_chart(df_ev.set_index("PC")[["Explained"]])
    if n_components >= 2:
        df_plot = pd.DataFrame(X_red[:, :2], columns=["PC1", "PC2"])
        df_plot["Class"] = y.astype(str)
        st.scatter_chart(df_plot, x="PC1", y="PC2", color="Class", size=50)
