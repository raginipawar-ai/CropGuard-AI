

import streamlit as st
import pandas as pd
import tempfile
from pathlib import Path

from utils.history_manager import get_history, save_history


# =========================================================
# 1. PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CropGuard AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. NAVIGATION
# =========================================================

PAGES = [
    "Home",
    "Plant Disease Detection",
    "Crop Recommendation",
    "Weather Intelligence",
    "Farmer AI Assistant",
    "Prediction History",
    "About Project"
]


def navigate_to(page_name):
    st.session_state.navigation = page_name


if "navigation" not in st.session_state:
    st.session_state.navigation = "Home"


# =========================================================
# 3. PREMIUM EMERALD DESIGN
# =========================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 5%, #123d31 0%, transparent 30%),
        radial-gradient(circle at 90% 90%, #102e26 0%, transparent 35%),
        #071914;
    color: #e8f5ee;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10372c, #071e18);
    border-right: 1px solid #28634d;
}

section[data-testid="stSidebar"] * {
    color: #e8f5ee;
}

h1, h2, h3, h4 {
    color: #eafff1 !important;
}

p, label {
    color: #c8e1d2;
}

.hero {
    background: linear-gradient(120deg, #124d3b, #08785a, #104333);
    padding: 36px;
    border-radius: 22px;
    border: 1px solid #398b68;
    margin-bottom: 28px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.22);
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #e1fff0 !important;
    font-size: 16px;
}

.section-heading {
    color: #9be9b8;
    font-size: 23px;
    font-weight: 750;
    margin-top: 30px;
    margin-bottom: 18px;
}

.module-card {
    background: linear-gradient(145deg, #153c30, #0c2921);
    border: 1px solid #2c6b51;
    border-radius: 17px;
    padding: 22px;
    min-height: 135px;
    margin-bottom: 12px;
    box-shadow: 0 7px 20px rgba(0,0,0,0.15);
}

.module-card h3 {
    color: #a5f2c2 !important;
    font-size: 20px;
}

.module-card p {
    color: #c8e2d2 !important;
    line-height: 1.5;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #153c30, #0c2921);
    border: 1px solid #2c6b51;
    border-radius: 15px;
    padding: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #c1dfcc !important;
}

div[data-testid="stMetricValue"] {
    color: #91e8b2 !important;
    font-weight: 800;
}

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    background: linear-gradient(100deg, #087b55, #16a36c);
    color: white !important;
    border: 1px solid #43b982;
    border-radius: 11px;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(100deg, #0b9868, #20bd80);
    border-color: #9af0bc;
}

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background: #102d24 !important;
    color: #effff4 !important;
    border: 1px solid #39775c !important;
    border-radius: 9px !important;
}

div[data-baseweb="select"] > div {
    background: #102d24 !important;
    border-color: #39775c !important;
}

div[data-testid="stForm"] {
    background: #102b22;
    border: 1px solid #2c684f;
    border-radius: 16px;
    padding: 22px;
}

div[data-testid="stFileUploader"] {
    background: #102b22;
    border: 1px dashed #58b783;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stDataFrame"],
div[data-testid="stTable"] {
    background: #102b22;
    border: 1px solid #28634c;
    border-radius: 12px;
}

div[data-testid="stChatMessage"] {
    background: #102f25;
    border: 1px solid #28634c;
    border-radius: 13px;
}

div[data-testid="stChatInput"] {
    background: #102b22;
    border: 1px solid #39775c;
    border-radius: 12px;
}

details {
    background: #102b22 !important;
    border: 1px solid #28634c !important;
    border-radius: 12px !important;
}

hr {
    border-color: #285744;
}

.footer {
    text-align: center;
    color: #9bc4aa;
    border-top: 1px solid #285744;
    margin-top: 40px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. COMMON FUNCTIONS
# =========================================================

def get_records():
    try:
        return get_history(limit=500) or []
    except Exception as error:
        st.error(f"History error: {error}")
        return []


def page_heading(title, subtitle):
    st.markdown(f"""
    <div style="margin-bottom:25px;">
        <h1 style="color:#a5f2c2;">{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def show_confidence(confidence):
    value = max(0.0, min(float(confidence), 100.0))
    st.metric("Model Confidence", f"{value:.2f}%")
    st.progress(value / 100)


def show_nlp_analysis(response):
    with st.expander("🔍 View NLP Analysis"):
        st.write("**Intent:**", response.get("intent") or "Unknown")
        st.write("**Sentiment:**", response.get("sentiment") or "Unknown")

        keywords = response.get("matched_keywords", [])
        st.write(
            "**Matched Keywords:**",
            ", ".join(keywords) if keywords else "None"
        )

        st.write(
            "**FAQ Match:**",
            response.get("matched_question") or "No match"
        )

        score = response.get("similarity_score", 0)
        st.write("**Similarity Score:**", f"{score:.4f}")


def footer():
    st.markdown("""
    <div class="footer">
        <h3 style="color:#a5f2c2;">🌱 CropGuard AI</h3>
        Smart Agriculture Protection System
        <br><small>Powered by AI, Machine Learning and NLP</small>
        <br><small>IIST · Version 1.0</small>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 5. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;padding:18px 5px;">
        <div style="font-size:48px;">🌱</div>
        <h2 style="color:#a5f2c2 !important;">CropGuard AI</h2>
        <p>Smart Farming Platform</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### NAVIGATION")

    st.selectbox(
        "Choose a module",
        PAGES,
        key="navigation",
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 🟢 Platform Status")
    st.success("Dashboard Online")
    st.caption("CNN Model · Connected")
    st.caption("Crop ML Model · Connected")
    st.caption("NLP Assistant · Available")
    st.caption("Weather API · On demand")
    st.markdown("---")
    st.caption("CropGuard AI | Version 1.0")


page = st.session_state.navigation


# =========================================================
# 6. HOME
# =========================================================

if page == "Home":

    records = get_records()

    total = len(records)

    disease_count = sum(
        1 for r in records
        if r.get("module") == "Plant Disease Detection"
    )

    crop_count = sum(
        1 for r in records
        if r.get("module") == "Crop Recommendation"
    )

    weather_count = sum(
        1 for r in records
        if r.get("module") == "Weather Alerts"
    )

    st.markdown("""
    <div class="hero">
        <h1>Welcome to CropGuard AI 🌱</h1>
        <p>
        Intelligent crop protection, disease detection and
        smart farming recommendations — all in one platform.
        </p>
        <p><b>Empowering farmers with Artificial Intelligence.</b></p>
    </div>
    """, unsafe_allow_html=True)

    page_heading(
        "Platform Overview",
        "Your smart agriculture command center."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Predictions", total)
    c2.metric("Disease Checks", disease_count)
    c3.metric("Crop Recommendations", crop_count)
    c4.metric("Weather Reports", weather_count)

    st.markdown(
        '<div class="section-heading">Explore AI Modules</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="module-card">
            <h3>🍃 Plant Disease Detection</h3>
            <p>Upload a plant leaf image and detect diseases
            using your trained CNN model.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Disease Detection →",
            key="home_disease",
            use_container_width=True,
            on_click=navigate_to,
            args=("Plant Disease Detection",)
        )

        st.markdown("""
        <div class="module-card">
            <h3>🌦️ Weather Intelligence</h3>
            <p>Monitor weather conditions and receive
            agricultural alerts.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Weather Intelligence →",
            key="home_weather",
            use_container_width=True,
            on_click=navigate_to,
            args=("Weather Intelligence",)
        )

    with col2:

        st.markdown("""
        <div class="module-card">
            <h3>🌾 Crop Recommendation</h3>
            <p>Get suitable crops using soil nutrients
            and environmental parameters.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Crop Recommendation →",
            key="home_crop",
            use_container_width=True,
            on_click=navigate_to,
            args=("Crop Recommendation",)
        )

        st.markdown("""
        <div class="module-card">
            <h3>🤖 Farmer AI Assistant</h3>
            <p>Ask farming questions using your NLP-based
            question-answering assistant.</p>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Farmer AI Assistant →",
            key="home_farmer",
            use_container_width=True,
            on_click=navigate_to,
            args=("Farmer AI Assistant",)
        )

    st.markdown(
        '<div class="section-heading">📊 Recent Activity</div>',
        unsafe_allow_html=True
    )

    if records:

        recent = pd.DataFrame(records[:5])

        cols = [
            c for c in
            ["module", "result", "confidence", "created_at"]
            if c in recent.columns
        ]

        recent = recent[cols].copy()

        if "confidence" in recent.columns:
            recent["confidence"] = recent["confidence"].apply(
                lambda x: f"{float(x):.2f}%" if pd.notna(x) else "—"
            )

        recent.rename(columns={
            "module": "AI Module",
            "result": "Prediction Result",
            "confidence": "Confidence",
            "created_at": "Date & Time"
        }, inplace=True)

        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("No activity yet. Start using an AI module.")


# =========================================================
# 7. PLANT DISEASE DETECTION
# =========================================================

elif page == "Plant Disease Detection":

    page_heading(
        "🍃 Plant Disease Detection",
        "Upload a plant leaf image and analyze it using your trained CNN model."
    )

    st.markdown("""
    <div class="module-card">
        <h3>How it works</h3>
        <p>1. Upload a clear plant leaf image.</p>
        <p>2. Click Detect Plant Disease.</p>
        <p>3. View the predicted disease and model confidence.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png"],
        key="leaf_image"
    )

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Uploaded Plant Image",
            width=350
        )

        if st.button(
            "🔍 Detect Plant Disease",
            use_container_width=True
        ):

            temp_path = None

            try:

                from src.disease_detection.predict import predict_disease

                suffix = Path(uploaded_file.name).suffix or ".jpg"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                with st.spinner("CNN model is analyzing the leaf image..."):

                    disease, confidence = predict_disease(temp_path)

                st.success("Disease detection completed!")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Detected Disease",
                        str(disease).replace("_", " ")
                    )

                with col2:
                    show_confidence(confidence)

                st.caption(
                    "Model confidence is not a guarantee of diagnosis. "
                    "Confirm important crop-health decisions with an expert."
                )

            except Exception as error:
                st.error(f"Disease prediction failed: {error}")

            finally:

                if temp_path and Path(temp_path).exists():
                    Path(temp_path).unlink()

    else:
        st.info("Upload a JPG, JPEG or PNG leaf image to begin.")


# =========================================================
# 8. CROP RECOMMENDATION
# =========================================================

elif page == "Crop Recommendation":

    page_heading(
        "🌾 Smart Crop Recommendation",
        "Enter soil nutrients and environmental conditions to get a crop suggestion."
    )

    st.markdown("""
    <div class="module-card">
        <h3>Required Parameters</h3>
        <p>Nitrogen · Phosphorus · Potassium · Temperature · Humidity · Soil pH · Rainfall</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("crop_form"):

        col1, col2 = st.columns(2)

        with col1:

            N = st.number_input("Nitrogen (N)", min_value=0.0, value=90.0)
            P = st.number_input("Phosphorus (P)", min_value=0.0, value=42.0)
            K = st.number_input("Potassium (K)", min_value=0.0, value=43.0)
            temperature = st.number_input("Temperature (°C)", value=20.8)

        with col2:

            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=82.0
            )

            ph = st.number_input(
                "Soil pH",
                min_value=0.0,
                max_value=14.0,
                value=6.5
            )

            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0.0,
                value=202.9
            )

        submitted = st.form_submit_button(
            "🌱 Recommend Best Crop",
            use_container_width=True
        )

    if submitted:

        try:

            from src.crop_recommendation.predict import predict_crop

            with st.spinner("Analyzing soil and environmental values..."):

                crop, confidence = predict_crop(
                    N=N,
                    P=P,
                    K=K,
                    temperature=temperature,
                    humidity=humidity,
                    ph=ph,
                    rainfall=rainfall
                )

            st.success("Crop recommendation generated!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Recommended Crop", str(crop).capitalize())

            with col2:
                show_confidence(confidence)

            st.caption(
                "Use this as a model-based suggestion. Check local "
                "soil conditions, season, water availability and "
                "agricultural expert advice before planting."
            )

        except Exception as error:
            st.error(f"Crop recommendation failed: {error}")


# =========================================================
# 9. WEATHER INTELLIGENCE
# =========================================================

elif page == "Weather Intelligence":

    page_heading(
        "🌦️ Weather Intelligence",
        "Check live weather and receive agricultural weather alerts."
    )

    st.markdown("""
    <div class="module-card">
        <h3>Weather Monitoring</h3>
        <p>Enter a city name to retrieve current conditions,
        forecast values and farming alerts.</p>
    </div>
    """, unsafe_allow_html=True)

    city = st.text_input(
        "Enter City Name",
        placeholder="Example: Indore",
        key="weather_city"
    )

    if st.button("🌤️ Check Weather", use_container_width=True):

        if not city.strip():

            st.warning("Please enter a city name.")

        else:

            try:

                from src.weather_alerts.weather_service import get_weather_by_city
                from src.weather_alerts.alerts import generate_alerts

                with st.spinner("Fetching weather information..."):

                    result = get_weather_by_city(city.strip())

                location = result["location"]
                weather = result["weather"]

                st.success(
                    f"Weather for {location['city']}, {location['country']}"
                )

                st.markdown("### Current Weather")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric("Temperature", f"{weather['temperature']} °C")
                c2.metric("Humidity", f"{weather['humidity']} %")
                c3.metric("Rainfall", f"{weather['precipitation']} mm")
                c4.metric("Wind Speed", f"{weather['wind_speed']} km/h")

                st.markdown("### Forecast")

                f1, f2, f3 = st.columns(3)

                f1.metric(
                    "Maximum Temperature",
                    f"{weather['max_temperature']} °C"
                )

                f2.metric(
                    "Minimum Temperature",
                    f"{weather['min_temperature']} °C"
                )

                f3.metric(
                    "Rain Probability",
                    f"{weather['rain_probability']} %"
                )

                alerts = generate_alerts(weather)

                st.markdown("### 🚨 Agricultural Weather Alerts")

                for alert in alerts:

                    level = alert["level"].upper()

                    if level == "HIGH":
                        st.error(
                            f"🚨 {alert['title']}\n\n{alert['message']}"
                        )

                    elif level == "MEDIUM":
                        st.warning(
                            f"⚠️ {alert['title']}\n\n{alert['message']}"
                        )

                    else:
                        st.success(
                            f"✅ {alert['title']}\n\n{alert['message']}"
                        )

                summary = "; ".join(
                    f"{a['level']}: {a['title']}" for a in alerts
                )

                save_history(
                    module="Weather Alerts",
                    input_data={
                        "city": location["city"],
                        "country": location["country"],
                        "weather": weather
                    },
                    result=summary
                )

                st.success("Weather report saved in prediction history.")

            except Exception as error:
                st.error(f"Weather service error: {error}")


# =========================================================
# 10. FARMER AI ASSISTANT
# =========================================================

elif page == "Farmer AI Assistant":

    page_heading(
        "🤖 Farmer AI Assistant",
        "Ask agriculture-related questions and receive NLP-based answers."
    )

    st.markdown("""
    <div class="module-card">
        <h3>🌱 Welcome to your farming assistant</h3>
        <p>Ask about plant diseases, irrigation, fertilizers,
        soil nutrients, pests and farming practices.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Example Questions")

    example_cols = st.columns(2)

    with example_cols[0]:
        st.caption("• How can I protect my tomato plants?")
        st.caption("• What is nitrogen fertilizer?")

    with example_cols[1]:
        st.caption("• How often should I irrigate crops?")
        st.caption("• How can I control plant diseases?")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    if st.button("🗑️ Clear Chat", key="clear_chat"):
        st.session_state.chat_messages = []
        st.rerun()

    for message in st.session_state.chat_messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message.get("details"):
                show_nlp_analysis(message["details"])

    question = st.chat_input(
        "Type your agriculture question..."
    )

    if question:

        st.session_state.chat_messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        try:

            from src.nlp.farmer_assistant import farmer_assistant

            with st.spinner("CropGuard AI is preparing your answer..."):

                response = farmer_assistant(question)

            if response.get("valid"):

                answer = response["answer"]

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": answer,
                    "details": response
                })

                with st.chat_message("assistant"):
                    st.write(answer)
                    show_nlp_analysis(response)

            else:

                answer = response.get(
                    "message",
                    "Sorry, I could not find a suitable answer."
                )

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": answer
                })

                with st.chat_message("assistant"):
                    st.info(answer)

        except Exception as error:
            st.error(f"Farmer AI Assistant error: {error}")


# =========================================================
# 11. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    page_heading(
        "📊 Prediction History",
        "Review previous predictions and download your activity records."
    )

    records = get_records()

    if records:

        df = pd.DataFrame(records)

        st.success(f"{len(df)} history records found.")

        col1, col2 = st.columns(2)

        col1.metric("Total Records", len(df))

        module_count = (
            df["module"].nunique()
            if "module" in df.columns else 0
        )

        col2.metric("Modules Used", module_count)

        st.markdown("### All Prediction Records")

        columns = [
            c for c in [
                "id",
                "module",
                "result",
                "confidence",
                "created_at"
            ]
            if c in df.columns
        ]

        display_df = df[columns].copy()

        if "confidence" in display_df.columns:

            display_df["confidence"] = display_df[
                "confidence"
            ].apply(
                lambda x: f"{float(x):.2f}%" if pd.notna(x) else "—"
            )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        if "module" in df.columns:

            st.markdown("### Module Activity")

            chart_data = (
                df["module"]
                .value_counts()
                .rename_axis("Module")
                .reset_index(name="Records")
            )

            st.bar_chart(chart_data.set_index("Module"))

        if "confidence" in df.columns:

            confidence_values = pd.to_numeric(
                df["confidence"],
                errors="coerce"
            ).dropna()

            if not confidence_values.empty:

                st.metric(
                    "Average Recorded Confidence",
                    f"{confidence_values.mean():.2f}%"
                )

        st.download_button(
            "⬇️ Download History as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="cropguard_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:

        st.info("No prediction history available yet.")


# =========================================================
# 12. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    page_heading(
        "🌱 About CropGuard AI",
        "An AI-powered smart agriculture and crop protection platform."
    )

    st.markdown("""
    <div class="hero">
        <h1>CropGuard AI</h1>
        <p>
        An intelligent agriculture solution designed to help farmers
        make informed decisions using Artificial Intelligence,
        Machine Learning and Natural Language Processing.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🎯 Project Objectives")

    objectives = [
        "Detect plant diseases using CNN deep learning.",
        "Recommend suitable crops using soil and weather parameters.",
        "Monitor weather conditions and generate agricultural alerts.",
        "Assist farmers using an NLP-based question-answering system.",
        "Maintain prediction records in an SQLite database."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.markdown("### 🛠️ Technologies Used")

    techs = [
        "Python",
        "Streamlit",
        "TensorFlow / CNN",
        "Scikit-learn / Random Forest",
        "Natural Language Processing",
        "SQLite Database",
        "Open-Meteo Weather API"
    ]

    cols = st.columns(3)

    for i, tech in enumerate(techs):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="module-card">
                <h3>{tech}</h3>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("### 📌 Project Information")

    st.write("**Project Name:** CropGuard AI")
    st.write("**Domain:** Agriculture and Artificial Intelligence")
    st.write("**Platform:** Python and Streamlit")
    st.write(
        "**College:** Indore Institute of Science and Technology (IIST)"
    )


# =========================================================
# 13. FOOTER
# =========================================================

footer()
