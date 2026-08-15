import streamlit as st
from PIL import Image
import pandas as pd
from main import run_pipeline
import os

st.set_page_config(
    page_title="AI Gel Electrophoresis",
    layout="wide"
)

st.title("🧬 AI-Assisted Gel Electrophoresis Analysis")

uploaded = st.file_uploader(
    "Upload Gel Image",
    type=["jpg","jpeg","png","tif"]
)

if uploaded:

    os.makedirs("input", exist_ok=True)

    image_path = "input/uploaded.jpg"

    with open(image_path,"wb") as f:
        f.write(uploaded.read())

    st.image(image_path)

    if st.button("Run Analysis"):

        with st.spinner("Running Pipeline..."):

            output = run_pipeline(image_path)

        st.success("Completed!")

        col1,col2 = st.columns(2)

        with col1:
            st.subheader("Original")
            st.image(image_path)

        with col2:
            st.subheader("YOLO Detection")
            st.image(output["annotated_image"])

        df = output["df"]

        st.divider()
        
        st.subheader("Intensity Profile")

        st.image(
            output["intensity_profile"],
            use_container_width=True
        )

        c1,c2,c3,c4 = st.columns(4)

        if len(df):

            bands = len(df[df["Class"]=="B"])
            ladders = len(df[df["Class"]=="L"])
            wells = len(df[df["Class"]=="P"])

        else:

            bands=ladders=wells=0

        c1.metric("Bands",bands)
        c2.metric("Ladders",ladders)
        c3.metric("Wells",wells)
        c4.metric("Objects",len(df))

        st.divider()

        st.subheader("Feature Table")

        st.dataframe(df,use_container_width=True)

        st.download_button(
            "Download CSV",
            df.to_csv(index=False),
            "gel_analysis.csv"
        )