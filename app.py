import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier

@st.cache_resource
def train_model(df):

    X = df[tunnused]
    y = df["tulekahju"]

    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X, y)

    return model

tunnused = [
    "kuu",
    "temp_avg",
    "temp_max",
    "niiskus",
    "sademed",
    "tuul",
    "temp_avg_eile",
    "temp_max_eile",
    "niiskus_eile",
    "sademed_eile",
    "tuul_eile",
    "niiskus_7p_avg",
    "sademed_7p_sum",
    "temp_7p_avg",
    "temp_max_3p_avg",
    "tuul_3p_avg",
    "niiskus_30p_avg"
]


st.set_page_config(
    page_title="Tulekahju ennustamine",
    layout="wide"
)

st.title("🔥 Metsa- ja maastikutulekahjude analüüs")

@st.cache_data
def load_data():
    df = pd.read_csv("andmed.csv")
    df["kuupaev"] = pd.to_datetime(df["kuupaev"])
    return df

df = load_data()
model = train_model(df)

st.write("Andmestikus on ridu:", len(df))

st.dataframe(df.head())

page = st.sidebar.selectbox(
    "Vali vaade",
    [
        "Ülevaade",
        "Andmeanalüüs",
        "Trend",
        "Ennustus"
    ]
)

if page == "Ülevaade":

    st.header("Andmestiku ülevaade")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Tulekahjuga päevi",
            int(df["tulekahju"].sum())
        )

    with col2:
        st.metric(
            "Kõik vaatlused",
            len(df)
        )
        
if page == "Andmeanalüüs":

    tunnus = st.selectbox(
        "Vali tunnus",
        [
            "sademed",
            "niiskus",
            "temp_avg",
            "temp_max",
            "tuul"
        ]
    )

    fig, ax = plt.subplots(figsize=(8,5))

    sns.boxplot(
        data=df,
        x="tulekahju",
        y=tunnus,
        ax=ax
    )

    st.pyplot(fig)
    
if page == "Trend":

    igapaevased = (
        df.groupby("kuupaev")["tulekahjude_arv"]
        .sum()
    )

    fig, ax = plt.subplots(figsize=(12,5))

    igapaevased.plot(ax=ax)

    st.pyplot(fig)
    

if page == "Ennustus":

    mode = st.radio(
        "Vali ennustusrežiim",
        ["Kiire", "Täpsus", "Ekspert"]
    )

    temp_avg = st.slider("Keskmine temperatuur (°C)", -20.0, 35.0, 15.0)
    temp_max = st.slider("Maksimaalne temperatuur (°C)", -20.0, 40.0, 20.0)
    niiskus = st.slider("Niiskus (%)", 0.0, 100.0, 70.0)
    sademed = st.slider("Sademed (mm)", 0.0, 50.0, 0.0)
    tuul = st.slider("Tuule kiirus (m/s)", 0.0, 25.0, 5.0)

    row = {
        "kuu": 7,  # praegune kuu
        "temp_avg": temp_avg,
        "temp_max": temp_max,
        "niiskus": niiskus,
        "sademed": sademed,
        "tuul": tuul
    }

    if mode in ["Täpsus", "Ekspert"]:
        temp_avg_eile = st.slider("Temp eile (°C)", -20.0, 35.0, 15.0)
        temp_max_eile = st.slider("Max temp eile (°C)", -20.0, 40.0, 20.0)
        niiskus_eile = st.slider("Niiskus eile (%)", 0.0, 100.0, 70.0)
        sademed_eile = st.slider("Sademed eile (mm)", 0.0, 50.0, 0.0)
        tuul_eile = st.slider("Tuul eile (m/s)", 0.0, 25.0, 5.0)
        
        row.update({
            "temp_avg_eile": temp_avg_eile,
            "temp_max_eile": temp_max_eile,
            "niiskus_eile": niiskus_eile,
            "sademed_eile": sademed_eile,
            "tuul_eile": tuul_eile
        })

    if mode == "Ekspert":
        niiskus_7p_avg = st.slider("Niiskus 7p avg (%)", 0.0, 100.0, 70.0)
        sademed_7p_sum = st.slider("Sademed 7p sum (mm)", 0.0, 200.0, 10.0)
        temp_7p_avg = st.slider("Temp 7p avg (°C)", -20.0, 35.0, 15.0)
        temp_max_3p_avg = st.slider("Temp max 3p avg (°C)", -20.0, 40.0, 20.0)
        tuul_3p_avg = st.slider("Tuul 3p avg (m/s)", 0.0, 25.0, 5.0)
        niiskus_30p_avg = st.slider("Niiskus 30p avg (%)", 0.0, 100.0, 70.0)
        
        row.update({
            "niiskus_7p_avg": niiskus_7p_avg,
            "sademed_7p_sum": sademed_7p_sum,
            "temp_7p_avg": temp_7p_avg,
            "temp_max_3p_avg": temp_max_3p_avg,
            "tuul_3p_avg": tuul_3p_avg,
            "niiskus_30p_avg": niiskus_30p_avg
        })

    if st.button("Ennusta"):
        sisend = pd.DataFrame([row])
        model_features = list(model.feature_names_in_)
        for col in model_features:
            if col not in sisend.columns:
                sisend[col] = 0
        sisend = sisend[model_features]
        
        prob = model.predict_proba(sisend)[0,1]
        
        st.metric(
            "Tulekahju tõenäosus",
            f"{prob:.1%}"
        )
