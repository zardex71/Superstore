import os
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# --- NOUVEAUX IMPORTS POUR L'IA ---
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# 0. Charger la clé secrète depuis le fichier .env
load_dotenv()

# 1. Configuration de la page
st.set_page_config(page_title="Superstore Dashboard", layout="wide")
st.title("📊 Tableau de Bord & IA Superstore 🚀")

# 2. Chargement et nettoyage des données
@st.cache_data 
def load_data():
    # N'OUBLIE PAS DE METTRE TON VRAI NOM DE FICHIER CSV ICI
    df = pd.read_csv('superstore_final_dataset.csv', encoding='windows-1252')
    df = df.dropna(subset=['Postal_Code'])
    df['Order_Date'] = pd.to_datetime(df['Order_Date'], dayfirst=True)
    return df

df = load_data()

# 3. Création du menu latéral pour l'analyse
st.sidebar.header("Filtres d'Analyse 🔍")
region_selectionnee = st.sidebar.selectbox("Choisis une région :", df['Region'].unique())

# 4. On filtre le tableau
df_filtre = df[df['Region'] == region_selectionnee]

# 5. KPIs (Indicateurs clés)
st.subheader(f"Statistiques de la région : {region_selectionnee}")
ventes_totales = df_filtre['Sales'].sum()
st.metric(label="Ventes Totales ($)", value=round(ventes_totales, 2))

st.markdown("---")

# 6. Graphiques
col1, col2 = st.columns(2)

with col1:
    st.markdown("**Ventes par Catégorie**")
    ventes_par_categorie = df_filtre.groupby('Category')['Sales'].sum()
    st.bar_chart(ventes_par_categorie)

with col2:
    st.markdown("**Évolution des ventes**")
    ventes_par_date = df_filtre.groupby('Order_Date')['Sales'].sum()
    st.line_chart(ventes_par_date)

st.markdown("---")
st.subheader("Analyse Exploratoire (EDA)")
col_stat1, col_stat2 = st.columns(2)

with col_stat1:
    st.markdown("**Statistiques descriptives des ventes**")
    st.dataframe(df_filtre['Sales'].describe())

with col_stat2:
    st.markdown("**Top 5 des plus grosses commandes**")
    top_5 = df_filtre.nlargest(5, 'Sales')[['Order_ID', 'Customer_Name', 'Sales']]
    st.dataframe(top_5)

st.markdown("---")

# ==========================================
# MACHINE LEARNING PRO 🤖
# ==========================================
st.header("🤖 IA Prédictive : Estimation des ventes")

# Préparation de l'encodeur
le_categorie = LabelEncoder()
le_sub_categorie = LabelEncoder()
le_region = LabelEncoder()

# Encodage
df['Category_Code'] = le_categorie.fit_transform(df['Category'])
df['Sub_Category_Code'] = le_sub_categorie.fit_transform(df['Sub_Category'])
df['Region_Code'] = le_region.fit_transform(df['Region'])

# Définition des Indices (X) et de la Cible (y)
X = df[['Category_Code', 'Sub_Category_Code', 'Region_Code']] 
y = df['Sales']

# Séparation Entraînement / Test (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entraînement du modèle (mis en cache pour aller plus vite)
@st.cache_resource
def entrainer_modele_pro(X_train, y_train):
    modele = RandomForestRegressor(random_state=42, n_estimators=100)
    modele.fit(X_train, y_train)
    return modele

mon_modele = entrainer_modele_pro(X_train, y_train)

# Évaluation du modèle
predictions_test = mon_modele.predict(X_test)
erreur_moyenne = mean_absolute_error(y_test, predictions_test)

st.info(f"📉 **Évaluation du modèle :** Sur des données qu'elle n'a jamais vues, notre IA se trompe en moyenne de **{erreur_moyenne:.2f} $** par prédiction. C'est notre marge d'erreur de base.")

# Interface de prédiction
col3, col4 = st.columns(2)
with col3:
    choix_cat = st.selectbox("1. Catégorie :", df['Category'].unique())
    # Filtre intelligent : on ne propose que les sous-catégories de la catégorie choisie
    sous_cat_possibles = df[df['Category'] == choix_cat]['Sub_Category'].unique()
    choix_sub = st.selectbox("2. Sous-catégorie :", sous_cat_possibles)
with col4:
    choix_reg = st.selectbox("3. Région :", df['Region'].unique())

if st.button("🔮 Prédire le montant de la vente"):
    cat_code = le_categorie.transform([choix_cat])[0]
    sub_code = le_sub_categorie.transform([choix_sub])[0]
    reg_code = le_region.transform([choix_reg])[0]
    
    prediction = mon_modele.predict([[cat_code, sub_code, reg_code]])
    st.success(f"🎯 L'IA estime que cette commande rapportera environ : **{prediction[0]:.2f} $**")

st.markdown("---")

# ==========================================
# IA GÉNÉRATIVE - CHATBOT 💬
# ==========================================
st.header("💬 Assistant Virtuel Superstore")
st.write("Posez une question sur vos données, l'assistant Llama 3.1 vous répondra.")

# 1. Connexion au "Cerveau" Groq (Llama 3.1 - Nouveau modèle)
# Il va chercher automatiquement la clé GROQ_API_KEY dans le fichier .env
llm = ChatGroq(model_name="llama-3.1-8b-instant")

# 2. Création de la mémoire de la conversation
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bonjour ! Je suis l'assistant IA de Superstore (propulsé par Llama 3.1). Que puis-je faire pour toi ?"}
    ]

# 3. Affichage de l'historique sur l'écran
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 4. Barre de saisie pour l'utilisateur
question = st.chat_input("Ex: Peux-tu me résumer l'intérêt d'un tableau de bord ?")

if question:
    # A. Afficher la question de l'utilisateur
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    
    # B. Préparer tout l'historique pour l'envoyer à l'IA
    # On ajoute un "prompt système" caché pour lui donner son rôle
    historique_langchain = [
        ("system", "Tu es un data analyst expert travaillant pour l'entreprise Superstore. Réponds toujours en français de manière claire et professionnelle.")
    ]
    for msg in st.session_state.messages:
        historique_langchain.append((msg["role"], msg["content"]))
    
    # C. Interroger Groq (avec un petit logo de chargement)
    with st.spinner("L'assistant réfléchit..."):
        try:
            reponse = llm.invoke(historique_langchain)
            reponse_ia = reponse.content
        except Exception as e:
            reponse_ia = f"❌ Oups, une erreur de connexion à l'API est survenue : {e}"
    
    # D. Afficher la vraie réponse de l'IA
    st.session_state.messages.append({"role": "assistant", "content": reponse_ia})
    with st.chat_message("assistant"):
        st.markdown(reponse_ia)