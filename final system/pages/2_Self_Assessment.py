import io
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="Self Assessment", layout="wide")


@st.cache_data(show_spinner=False)
def load_excel(file_bytes: bytes) -> pd.DataFrame:
	return pd.read_excel(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_default_data(default_path: str) -> Optional[pd.DataFrame]:
	if not os.path.exists(default_path):
		return None
	return pd.read_excel(default_path)


def generate_demo_data(num_rows: int = 150) -> pd.DataFrame:
	rng = np.random.default_rng(42)
	age = rng.integers(22, 60, size=num_rows)
	years_exp = np.clip(age - rng.integers(18, 30, size=num_rows), 0, None)
	gender = rng.choice(["Female", "Male"], size=num_rows, p=[0.7, 0.3])

	def bounded(v):
		return np.clip(v, 1, 5)

	base = rng.normal(3.2, 0.6, size=(num_rows,))
	cm = bounded(base + rng.normal(0, 0.5, num_rows) - 0.01 * (years_exp - years_exp.mean()))
	pl = bounded(base + rng.normal(0, 0.5, num_rows) - 0.005 * (age - age.mean()))
	di = bounded(base + rng.normal(0, 0.5, num_rows) + 0.008 * (years_exp.mean() - years_exp))
	ict = bounded(base + rng.normal(0, 0.5, num_rows))
	assess = bounded(base + rng.normal(0, 0.5, num_rows) - 0.004 * (age - age.mean()))

	return pd.DataFrame(
		{
			"Age": age,
			"Gender": gender,
			"Years of Experience": years_exp,
			"1.1. Classroom Management": cm.round(2),
			"1.2. Pedagogical Literacy": pl.round(2),
			"1.3. Differentiated Instruction": di.round(2),
			"1.4. ICT Integration": ict.round(2),
			"1.5. Assessment Strategies": assess.round(2),
		}
	)


def detect_training_need_columns(df: pd.DataFrame) -> List[str]:
	pattern = re.compile(r"^\d+\.\d+\.\s")
	return [c for c in df.columns if isinstance(c, str) and pattern.match(c)]


def compute_optimal_k(x, k_min: int = 2, k_max: int = 10):
	scores = []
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


def recommend_programs(cluster_means: pd.DataFrame, top_n: int = 5) -> Dict[int, List[str]]:
	recs: Dict[int, List[str]] = {}
	for cluster_id, row in cluster_means.iterrows():
		recs[int(cluster_id)] = row.sort_values(ascending=False).head(top_n).index.tolist()
	return recs


# ---------------------------------------------
# Competency mapping (titles for 1.1 to 13.5)
# ---------------------------------------------
AREA_TITLES: Dict[str, str] = {
	"1": "Teaching Strategies and Pedagogies",
	"2": "Classroom Management Techniques",
	"3": "Teaching Literacy and Numeracy in Early Grades",
	"4": "Differentiated Instruction and Inclusive Education",
	"5": "Integrating ICT in the Classroom",
	"6": "Assessment and Evaluation of Learning",
	"7": "Child Protection and Safe Learning Environment",
	"8": "Parent and Community Engagement in Learning",
	"9": "Teaching 21st Century Skills",
	"10": "Values Education and Character Development",
	"11": "Remedial Teaching Strategies",
	"12": "Mental Health and Well-being for Educators",
	"13": "Curriculum Development and Planning",
}

SUB_TITLES: Dict[str, str] = {
	"1.1": "Inquiry-Based Learning",
	"1.2": "Project-Based Learning",
	"1.3": "Cooperative Learning",
	"1.4": "Direct Instruction",
	"1.5": "Contextualized and Localized Teaching",
	"2.1": "Managing disruptive behavior",
	"2.2": "Establishing routines",
	"2.3": "Use of positive reinforcement",
	"2.4": "Time-on-task management",
	"2.5": "Promoting learner self-discipline",
	"3.1": "Phonemic awareness",
	"3.2": "Reading comprehension strategies",
	"3.3": "Number recognition and counting",
	"3.4": "Teaching basic operations",
	"3.5": "Use of teaching aids (big books, flashcards, manipulatives)",
	"4.1": "Classroom modifications",
	"4.2": "Individualized Education Plans (IEPs)",
	"4.3": "Use of assistive technologies",
	"4.4": "Multisensory teaching strategies",
	"4.5": "Adapting lessons for learners with diverse needs",
	"5.1": "Google Workspace (Docs, Slides, Classroom)",
	"5.2": "Creating digital quizzes and interactive content",
	"5.3": "Use of learning management systems",
	"5.4": "Blended learning strategies",
	"5.5": "Internet safety and digital responsibility",
	"6.1": "Designing formative and summative assessments",
	"6.2": "Rubric and checklist development",
	"6.3": "Conducting performance-based assessments",
	"6.4": "Analyzing and using test data",
	"6.5": "Giving timely feedback",
	"7.1": "Recognizing signs of abuse",
	"7.2": "Classroom safety procedures",
	"7.3": "Reporting protocols and responsibilities",
	"7.4": "Anti-bullying policies",
	"7.5": "Promoting gender sensitivity and equity",
	"8.1": "Conducting home visits",
	"8.2": "Parent-teacher conferences",
	"8.3": "Involving community resource persons",
	"8.4": "Establishing School Learning Action Cells (SLACs)",
	"8.5": "Organizing community reading/learning programs",
	"9.1": "Critical thinking activities",
	"9.2": "Problem-solving tasks",
	"9.3": "Teamwork and collaboration projects",
	"9.4": "Creativity and innovation in lesson design",
	"9.5": "Communication skills development",
	"10.1": "Integrating values in daily lessons",
	"10.2": "Positive behavior support",
	"10.3": "Service-learning activities",
	"10.4": "Role-playing and storytelling",
	"10.5": "Respect and empathy development",
	"11.1": "Designing catch-up sessions",
	"11.2": "One-on-one support techniques",
	"11.3": "Grouping strategies for remediation",
	"11.4": "Tracking learner progress",
	"11.5": "Learning Recovery Program (LRP) design",
	"12.1": "Time and stress management",
	"12.2": "Recognizing teacher burnout",
	"12.3": "Wellness programs and mindfulness",
	"12.4": "Work-life balance strategies",
	"12.5": "Peer support and mentoring",
	"13.1": "Curriculum mapping and alignment",
	"13.2": "Lesson planning techniques",
	"13.3": "Selecting appropriate instructional materials",
	"13.4": "Contextualization and indigenization",
	"13.5": "Spiral progression and integration",
}

def extract_code(col_name: str) -> Optional[str]:
	# Return like '1.1' from '1.1. Something'
	m = re.match(r"^(\d+\.\d+)\.", str(col_name).strip())
	return m.group(1) if m else None


def main() -> None:
	st.title("Self-Assessment: Training Needs Profile")
	st.caption("Complete the assessment to view your cluster and recommended training focus areas.")

	# Data source (fixed: use default file if present, else demo)
	default_path = os.path.join(os.getcwd(), "1dataset.xlsx")
	df = load_default_data(default_path)
	if df is None:
		st.info("Using demo data. Place '1dataset.xlsx' in the app folder to use real data.")
		df = generate_demo_data(180)

	need_cols = detect_training_need_columns(df)
	if not need_cols:
		st.error("No training-need columns detected. Ensure columns start like '1.1. ...'")
		st.dataframe(df.head())
		return

	features = df[need_cols].copy()
	if features.isnull().sum().sum() > 0:
		features = features.fillna(features.median(numeric_only=True))

	scaler = StandardScaler()
	x = scaler.fit_transform(features)
	best_k, _ = compute_optimal_k(x, 2, 10)
	k = st.slider("Clusters (k)", 2, 10, best_k)
	kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
	kmeans.fit(x)

	cluster_means = pd.DataFrame(x, columns=need_cols)
	cluster_means["cluster_label"] = kmeans.labels_
	cluster_means = cluster_means.groupby("cluster_label")[need_cols].mean()
	recs = recommend_programs(cluster_means, top_n=5)

	st.subheader("Your Assessment")
	with st.form("self_assessment_form", clear_on_submit=False):
		st.write("Provide your demographics and click a number for each item (1 = low need, 5 = very high need).")
		# Demographics
		age_input = st.number_input("Age", min_value=0, max_value=100, value=0, step=1)
		gender_input = st.radio("Gender", ["Male", "Female"], index=None, horizontal=True, key="gender_radio")
		years_exp_input = st.number_input("Years of Experience in Teaching", min_value=0, max_value=60, value=0, step=1)

		responses = {}
		current_area = None
		for col_name in need_cols:
			code = extract_code(col_name)
			area = code.split(".")[0] if code else None
			# Insert area header when it changes
			if area and area != current_area:
				current_area = area
				area_title = AREA_TITLES.get(area, f"Area {area}")
				st.markdown(f"**🧩 {area}. {area_title}**")
			label = SUB_TITLES.get(code, str(col_name)) if code else str(col_name)
			choice = st.radio(label, [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"radio_{col_name}")
			responses[col_name] = choice

		submitted = st.form_submit_button("Submit Assessment")

	if not submitted:
		st.info("Fill in all fields and click Submit Assessment to see your cluster and recommendations.")
		return

	# Validate
	if age_input <= 0:
		st.warning("Please enter a valid Age (greater than 0).")
		return
	if gender_input is None:
		st.warning("Please select Gender.")
		return
	if any(responses[c] is None for c in need_cols):
		st.warning("Please rate all items before submitting.")
		return

	user_vector = np.array([[int(responses[c]) for c in need_cols]], dtype=float)
	user_scaled = scaler.transform(user_vector)
	pred = int(kmeans.predict(user_scaled)[0])

	st.success(f"You belong to Cluster {pred}.")
	gender_numeric = 1 if gender_input == "Male" else 2
	st.write({
		"Age": int(age_input),
		"Gender": int(gender_numeric),
		"Years of Experience": int(years_exp_input),
	})
	st.write("Recommended training focus (top 5 needs for your cluster):")
	st.write(recs.get(pred, []))

	# Optional: show how your responses compare vs cluster means
	cm = cluster_means.loc[pred]
	compare = pd.DataFrame({
		"Item": need_cols,
		"Your score": user_vector.flatten(),
		"Cluster mean": [cm[c] for c in need_cols],
	})
	st.dataframe(compare)


if __name__ == "__main__":
	main()


