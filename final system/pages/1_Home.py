import streamlit as st


st.set_page_config(page_title="Home", layout="wide")


def main() -> None:
	st.title("Welcome to the BEED Training Needs System")
	st.write(
		"Use the links below to open the dashboard or complete a self-assessment."
	)

	col1, col2, col3 = st.columns(3)
	with col1:
		st.page_link("app.py", label="Open Clustering Dashboard", icon="📊")
	with col2:
		st.page_link(
			"pages/2_Self_Assessment.py",
			label="Open Self-Assessment",
			icon="📝",
		)
	with col3:
		st.page_link(
			"pages/3_Reports.py",
			label="Open Reports • Training Needs Summary",
			icon="📄",
		)

	st.info(
		"Tip: You can also navigate using the sidebar page selector in Streamlit."
	)


if __name__ == "__main__":
	main()


