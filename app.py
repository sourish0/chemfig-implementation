import streamlit as st
import tempfile
import os
from pathlib import Path
from main_clean import process_image
import time

st.set_page_config(
    page_title="Chemical Structure to ChemFig Converter",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Chemical Structure to ChemFig Converter")
st.markdown("Upload a chemical structure image to convert it to LaTeX ChemFig code")

st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio(
    "Select AI Backend",
    options=["ollama", "gemini"],
    format_func=lambda x: f"🖥️ Ollama (Local)" if x == "ollama" else "☁️ Gemini (Cloud)",
    help="Choose between local Ollama models or Google Gemini API"
)

if mode == "ollama":
    st.sidebar.info("""
    **Ollama Models Required:**
    - qwen3-vl:4b-instruct (vision)
    - llama3.1:latest (text)
    
    Make sure Ollama is running!
    """)
else:
    st.sidebar.warning("""
    **Gemini API Required:**
    
    Set your `GOOGLE_API_KEY` in the `.env` file
    """)

col1, col2 = st.columns([1, 1])

with col1:
    st.header("Upload Image")
    uploaded_file = st.file_uploader(
        "Choose a chemical structure image",
        type=["png", "jpg", "jpeg"],
        help="Upload an image of a chemical structure diagram"
    )
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image", width='stretch')

with col2:
    st.header("ChemFig Output")
    
    if uploaded_file is not None:
        if st.button("🚀 Convert to ChemFig", type="primary", use_container_width=True):
            with st.spinner(f"Processing image with {mode.upper()}... This may take a moment."):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    start_time = time.time()
                    result = process_image(tmp_path, mode)
                    elapsed_time = time.time() - start_time
                    
                    os.unlink(tmp_path)
                    
                    st.success(f"✅ Conversion completed in {elapsed_time:.2f}s using {mode.upper()}")
                    
                    st.subheader("ChemFig Code:")
                    st.code(result, language="latex")
                    
                    st.download_button(
                        label="📥 Download ChemFig Code",
                        data=result,
                        file_name="chemfig_output.tex",
                        mime="text/plain",
                        use_container_width=True
                    )
                    
                    st.info("💡 Copy the code above and paste it into your LaTeX document with the chemfig package loaded.")
                    
                except Exception as e:
                    st.error(f"❌ Error processing image: {str(e)}")
                    st.exception(e)
    else:
        st.info("👆 Please upload an image to get started")

st.divider()

with st.expander("ℹ️ How to use"):
    st.markdown("""
    ### Instructions:
    1. **Select AI Backend** in the sidebar (Ollama or Gemini)
    2. **Upload** a clear image of a chemical structure diagram
    3. Click the **Convert to ChemFig** button
    4. Wait for the AI models to process the image
    5. **Copy** or **download** the generated ChemFig code
    6. Use it in your LaTeX document
    
    ### Backend Options:
    
    **🖥️ Ollama (Local)**
    - Runs completely offline on your machine
    - Requires models: `qwen3-vl:4b-instruct` and `llama3.1:latest`
    - Free and private
    - May be slower on older hardware
    
    **☁️ Gemini (Cloud)**
    - Uses Google's Gemini API
    - Requires API key in `.env` file
    - Generally faster and more accurate
    - Requires internet connection
    
    ### LaTeX Setup:
    Add this to your LaTeX preamble:
    ```latex
    \\usepackage{chemfig}
    ```
    
    Then paste the generated code in your document body.
    """)

with st.expander("⚙️ Technical Details"):
    st.markdown(f"""
    **Current Mode: {mode.upper()}**
    
    This application supports two AI backends:
    
    ### Ollama (Local)
    - **Vision Model**: Qwen3-VL (4B parameters)
    - **Text Model**: Llama 3.1
    - **Framework**: LangChain for orchestrating the AI pipeline
    - **Backend**: Ollama for local AI model inference
    
    ### Gemini (Cloud)
    - **Vision Model**: Gemini 2.0 Flash
    - **Text Model**: Gemini 2.0 Flash
    - **Framework**: LangChain with Google GenAI
    - **Backend**: Google Cloud API
    
    The process involves two stages:
    1. **Vision Analysis**: Identifying structure type and describing substituents
    2. **Code Generation**: Converting the description to valid ChemFig syntax
    """)
