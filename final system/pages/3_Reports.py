import io
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="Reports • Training Needs Summary", layout="wide")


@st.cache_data(show_spinner=False)
def _load_excel(file_bytes: bytes) -> pd.DataFrame:
	return pd.read_excel(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def _load_default(path: str) -> Optional[pd.DataFrame]:
	if not os.path.exists(path):
		return None
	return pd.read_excel(path)


def _detect_need_columns(df: pd.DataFrame) -> List[str]:
	pattern = re.compile(r"^\d+\.\d+\.\s")
	return [c for c in df.columns if isinstance(c, str) and pattern.match(c)]


def _compute_optimal_k(x: np.ndarray, k_min: int = 2, k_max: int = 10) -> Tuple[int, List[float]]:
	scores: List[float] = []
	best_k = k_min
	best_score = -1.0
	for k in range(k_min, k_max + 1):
		kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
		labels = kmeans.fit_predict(x)
		s = silhouette_score(x, labels)
		scores.append(s)
		if s > best_score:
			best_score = s
			best_k = k
	return best_k, scores


def _recommend(cluster_means: pd.DataFrame, top_n: int = 5) -> Dict[int, List[str]]:
	recs: Dict[int, List[str]] = {}
	for c, row in cluster_means.iterrows():
		recs[int(c)] = row.sort_values(ascending=False).head(top_n).index.tolist()
	return recs


def _pick_demo_cols(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    cols_lower = {c.lower(): c for c in df.columns}
    age = None
    gender = None
    exp = None
    for key in ["age", "ages"]:
        if key in cols_lower:
            age = cols_lower[key]
            break
    for key in ["gender", "sex"]:
        if key in cols_lower:
            gender = cols_lower[key]
            break
    for key in ["years of experience", "experience", "years teaching", "years of teaching experience"]:
        if key in cols_lower:
            exp = cols_lower[key]
            break
    return age, gender, exp


def _relative_descriptor(value: float, reference: float, tol: float = 0.1) -> str:
    if value >= reference * (1 + tol):
        return "higher than average"
    if value <= reference * (1 - tol):
        return "lower than average"
    return "about average"


def _build_cluster_narrative(
    cluster_id: int,
    cluster_df: pd.DataFrame,
    overall_df: pd.DataFrame,
    cluster_means: pd.DataFrame,
    need_cols: List[str],
    age_col: Optional[str],
    gender_col: Optional[str],
    exp_col: Optional[str],
    top_n: int = 5,
) -> str:
    parts: List[str] = []
    if age_col and age_col in cluster_df.columns and pd.api.types.is_numeric_dtype(cluster_df[age_col]):
        age_mean_c = float(cluster_df[age_col].mean())
        age_mean_all = float(overall_df[age_col].mean()) if age_col in overall_df.columns else age_mean_c
        parts.append(f"Average age is {age_mean_c:.1f} years ({_relative_descriptor(age_mean_c, age_mean_all)} vs overall).")
    if exp_col and exp_col in cluster_df.columns and pd.api.types.is_numeric_dtype(cluster_df[exp_col]):
        exp_mean_c = float(cluster_df[exp_col].mean())
        exp_mean_all = float(overall_df[exp_col].mean()) if exp_col in overall_df.columns else exp_mean_c
        parts.append(f"Experience averages {exp_mean_c:.1f} years ({_relative_descriptor(exp_mean_c, exp_mean_all)}).")
    if gender_col and gender_col in cluster_df.columns:
        gender_counts = cluster_df[gender_col].value_counts(normalize=True).sort_values(ascending=False)
        if not gender_counts.empty:
            top_gender, pct = gender_counts.index[0], float(gender_counts.iloc[0] * 100)
            parts.append(f"Gender mix is led by {top_gender} (~{pct:.0f}%).")
    if cluster_id in cluster_means.index:
        row = cluster_means.loc[cluster_id, need_cols]
        top_items = row.sort_values(ascending=False).head(top_n)
        parts.append("Dominant needs: " + ", ".join([f"{k} ({v:.2f})" for k, v in top_items.items()]) + ".")
    return " ".join(parts)


def main() -> None:
	st.title("Reports: Training Needs Recommendations Summary")
	st.caption("Upload data or use the default file, then view recommended focus areas per cluster.")

	# Data (fixed: no upload; use default file if present, else synthetic)
	left, right = st.columns([2, 1])
	with left:
		default_path = os.path.join(os.getcwd(), "1dataset.xlsx")
		df = _load_default(default_path)
		if df is None:
			st.info("'1dataset.xlsx' not found. Using demo-like synthetic data.")
			# Minimal synthetic dataset to keep the report usable
			rng = np.random.default_rng(42)
			df = pd.DataFrame({
				"Age": rng.integers(22, 60, size=180),
				"Gender": rng.choice(["Female", "Male"], size=180, p=[0.7, 0.3]),
				"Years of Experience": rng.integers(0, 35, size=180),
				"1.1. Classroom Management": rng.normal(3.2, 0.7, 180).clip(1, 5).round(2),
				"1.2. Pedagogical Literacy": rng.normal(3.1, 0.7, 180).clip(1, 5).round(2),
				"1.3. Differentiated Instruction": rng.normal(3.0, 0.7, 180).clip(1, 5).round(2),
				"1.4. ICT Integration": rng.normal(3.3, 0.7, 180).clip(1, 5).round(2),
				"1.5. Assessment Strategies": rng.normal(3.0, 0.7, 180).clip(1, 5).round(2),
			})

	need_cols = _detect_need_columns(df)
	if not need_cols:
		st.error("No training-need columns detected. Columns should look like '1.1. ...'")
		st.dataframe(df.head())
		return

	features = df[need_cols].copy()
	if features.isnull().sum().sum() > 0:
		features = features.fillna(features.median(numeric_only=True))

	scaler = StandardScaler()
	x = scaler.fit_transform(features)

	with right:
		k_min = st.number_input("Min k", 2, 2, 2, help="Lower bound for silhouette search")
		k_max = st.number_input("Max k", 3, 15, 10, help="Upper bound for silhouette search")
		best_k, scores = _compute_optimal_k(x, int(k_min), int(k_max))
		st.metric("Best k (silhouette)", best_k)

	k = st.slider("Select number of clusters (k)", min_value=int(k_min), max_value=int(k_max), value=int(best_k))
	kmeans = KMeans(n_clusters=int(k), random_state=42, n_init=10)
	labels = kmeans.fit_predict(x)

	# Compute means on original scale for readability
	df_labeled = df.copy()
	df_labeled["cluster_label"] = labels
	cluster_means = df_labeled.groupby("cluster_label")[need_cols].mean()

	# Determine demographics columns if present
	age_col, gender_col, exp_col = _pick_demo_cols(df_labeled)

	st.subheader("Cluster Means (Top 10 high-variance items)")
	variances = features.var().sort_values(ascending=False)
	important = list(variances.head(10).index)
	st.dataframe(cluster_means[important].round(2))

	st.subheader("Interpretations and Recommendations per Cluster")
	top_n = st.number_input("Top N needs to recommend", 3, 10, 5)
	recs = _recommend(cluster_means, top_n=int(top_n))
	interpretations: Dict[int, str] = {}
	for c in sorted(recs.keys()):
		cluster_df = df_labeled[df_labeled["cluster_label"] == c]
		narr = _build_cluster_narrative(
			cluster_id=int(c),
			cluster_df=cluster_df,
			overall_df=df_labeled,
			cluster_means=cluster_means,
			need_cols=need_cols,
			age_col=age_col,
			gender_col=gender_col,
			exp_col=exp_col,
			top_n=int(top_n),
		)
		interpretations[int(c)] = narr
		st.markdown(f"**Cluster {c}: Interpretation**")
		st.write(narr)
		st.markdown(f"**Cluster {c}: Top {int(top_n)} recommended focus areas**")
		st.write(recs[c])

	# Optional visuals
	with st.expander("PCA scatter (2D)", expanded=False):
		pca = PCA(n_components=2, random_state=42)
		pts = pca.fit_transform(x)
		pca_df = pd.DataFrame(pts, columns=["PC1", "PC2"]) 
		pca_df["cluster_label"] = labels
		for c in sorted(pca_df["cluster_label"].unique()):
			st.write(f"Cluster {c}")
			st.scatter_chart(pca_df[pca_df["cluster_label"] == c], x="PC1", y="PC2")

	# Export
	st.subheader("Export Report Data")
	with pd.ExcelWriter("training_needs_report.xlsx", engine="openpyxl") as writer:
		cluster_means.to_excel(writer, sheet_name="cluster_means")
		pd.DataFrame({
			"cluster": list(recs.keys()),
			"recommendations": [", ".join(recs[c]) for c in sorted(recs.keys())],
		}).to_excel(writer, index=False, sheet_name="recommendations")
		pd.DataFrame({
			"cluster": list(interpretations.keys()),
			"interpretation": [interpretations[c] for c in sorted(interpretations.keys())],
		}).to_excel(writer, index=False, sheet_name="interpretations")
	with open("training_needs_report.xlsx", "rb") as f:
		st.download_button("Download report (Excel)", f, file_name="training_needs_report.xlsx")

	st.info("Tip: Adjust k and Top N to see how recommendations change.")


if __name__ == "__main__":
	main()


