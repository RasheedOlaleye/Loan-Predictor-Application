import pandas as pd
import streamlit as st

from sidebar import sidebar
from utils.history import get_history

sidebar()

st.title("📜 Prediction History")

col1, col2 = st.columns([1, 5])

with col1:
    if st.button("⬅ Home"):
        st.switch_page("app.py")

st.divider()

history = get_history()

if history:

    st.dataframe(
        pd.DataFrame(history),
        use_container_width=True,
    )

else:

    st.info("No predictions yet.")