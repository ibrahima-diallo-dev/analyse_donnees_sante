import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="DSME Santé Sénégal · Aide à la décision",
    page_icon="🩺",
    layout="wide",
)

_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
STRETCH_KW = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

SEED = 42
CAS_COLS = ["mas_cas", "mam_cas", "diarrhee_cas", "pneumonie_cas"]
DEC_COLS = ["mas_deces", "mam_deces", "diarrhee_deces", "pneumonie_deces"]
FEATS_NUM = [
    "mas_cas",
    "mam_cas",
    "diarrhee_cas",
    "pneumonie_cas",
    "cas_total",
    "part_mas",
    "ratio_pneumo_mas",
    "ratio_diarrhee_mas",
    "n_deces_dispo",
]
FEATS_CAT = ["region"]

SENEGAL_COORDS = {
    "DAKAR": (14.7167, -17.4677),
    "DIOURBEL": (14.6550, -16.2314),
    "FATICK": (14.3390, -16.4111),
    "KAFFRINE": (14.1059, -15.5508),
    "KAOLACK": (14.1519, -16.0726),
    "KEDOUGOU": (12.5605, -12.1747),
    "KOLDA": (12.8939, -14.9412),
    "LOUGA": (15.6187, -16.2244),
    "MATAM": (15.6559, -13.2554),
    "SAINT LOUIS": (16.0179, -16.4896),
    "SEDHIOU": (12.7081, -15.5569),
    "TAMBACOUNDA": (13.7707, -13.6673),
    "THIES": (14.7910, -16.9359),
    "ZIGUINCHOR": (12.5641, -16.2639),
}


def make_pre() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), FEATS_NUM),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), FEATS_CAT),
        ]
    )


def base_models():
    return [
        ("lr", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)),
        ("rf", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=SEED)),
        ("gb", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=SEED)),
    ]


@st.cache_data
def charger_et_preparer():
    csv_path = Path(__file__).resolve().parent / "dsme_clean.csv"
    raw = pd.read_csv(csv_path)
    d = raw.copy()

    anomalies = []
    for col in CAS_COLS:
        med = float(d[col].median())
        seuil = 100 * med
        mask = d[col] > seuil
        if mask.any():
            for a, r, v in zip(d.loc[mask, "annee"], d.loc[mask, "region"], d.loc[mask, col]):
                anomalies.append(
                    {
                        "Variable": col,
                        "Année": int(a),
                        "Région": r,
                        "Valeur écartée": int(v),
                        "Médiane colonne": round(med, 1),
                    }
                )
            d.loc[mask, col] = np.nan

    d["cas_total"] = d[CAS_COLS].sum(axis=1, min_count=1)
    d["part_mas"] = d["mas_cas"] / (d["mas_cas"] + d["mam_cas"])
    d["ratio_pneumo_mas"] = d["pneumonie_cas"] / d["mas_cas"].replace(0, np.nan)
    d["ratio_diarrhee_mas"] = d["diarrhee_cas"] / d["mas_cas"].replace(0, np.nan)
    d["n_deces_dispo"] = d[DEC_COLS].notna().sum(axis=1)

    deces_pool, cas_pool = [], []
    for _, row in d.iterrows():
        tot_dec, tot_cas = 0.0, 0.0
        for c_dec, c_cas in zip(DEC_COLS, CAS_COLS):
            if pd.notna(row[c_dec]) and pd.notna(row[c_cas]):
                tot_dec += row[c_dec]
                tot_cas += row[c_cas]
        deces_pool.append(tot_dec)
        cas_pool.append(tot_cas)

    d["letalite"] = [a / b if b > 0 else np.nan for a, b in zip(deces_pool, cas_pool)]
    df_model = d[d["letalite"].notna()].copy()
    seuil_letalite = float(df_model["letalite"].median())
    df_model["y_letalite_elevee"] = (df_model["letalite"] >= seuil_letalite).astype(int)

    return raw, df_model, pd.DataFrame(anomalies), seuil_letalite


@st.cache_resource
def entrainer_et_evaluer(df_model: pd.DataFrame):
    X = df_model[FEATS_NUM + FEATS_CAT]
    y = df_model["y_letalite_elevee"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    modeles = {
        "Régression logistique": Pipeline([("pre", make_pre()), ("model", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED))]),
        "Random Forest": Pipeline([("pre", make_pre()), ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced", random_state=SEED))]),
        "Gradient Boosting": Pipeline([("pre", make_pre()), ("model", GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2, subsample=0.8, random_state=SEED))]),
        "Voting (soft)": Pipeline([("pre", make_pre()), ("model", VotingClassifier(estimators=base_models(), voting="soft"))]),
        "Stacking": Pipeline(
            [
                ("pre", make_pre()),
                (
                    "model",
                    StackingClassifier(
                        estimators=base_models(),
                        final_estimator=LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                        stack_method="predict_proba",
                    ),
                ),
            ]
        ),
    }

    cv_cache_path = Path(__file__).resolve().parent / "cv_results.json"
    cv_rows = None
    if cv_cache_path.exists():
        try:
            cv_rows = json.loads(cv_cache_path.read_text(encoding="utf-8"))
        except Exception:
            cv_rows = None

    if cv_rows is None:
        cv_rep = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
        scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
        cv_rows = []
        for nom, pipe in modeles.items():
            res = cross_validate(pipe, X_tr, y_tr, cv=cv_rep, scoring=scoring)
            cv_rows.append(
                {
                    "Modèle": nom,
                    "Recall CV (5×5)": round(float(res["test_recall"].mean()), 3),
                    "F1 CV (5×5)": round(float(res["test_f1"].mean()), 3),
                    "AUC CV (5×5)": round(float(res["test_roc_auc"].mean()), 3),
                    "Accuracy CV": round(float(res["test_accuracy"].mean()), 3),
                    "Écart-type Recall": round(float(res["test_recall"].std()), 3),
                }
            )

    test_rows, fitted, roc_data = [], {}, {}
    for nom, pipe in modeles.items():
        pipe.fit(X_tr, y_tr)
        fitted[nom] = pipe
        pred = pipe.predict(X_te)
        proba = pipe.predict_proba(X_te)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        fpr, tpr, _ = roc_curve(y_te, proba)
        auc_val = roc_auc_score(y_te, proba)
        roc_data[nom] = (fpr, tpr, auc_val)
        test_rows.append(
            {
                "Modèle": nom,
                "Recall Test": round(recall_score(y_te, pred, zero_division=0), 3),
                "F1 Test": round(f1_score(y_te, pred, zero_division=0), 3),
                "AUC Test": round(auc_val, 3),
                "Accuracy Test": round(accuracy_score(y_te, pred), 3),
                "Faux Négatifs (FN)": int(fn),
                "Faux Positifs (FP)": int(fp),
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values(["Recall CV (5×5)", "F1 CV (5×5)"], ascending=False)
    test_df = pd.DataFrame(test_rows).sort_values(["F1 Test", "AUC Test"], ascending=False)
    meilleur_nom = str(cv_df.iloc[0]["Modèle"])

    rf_pipe = fitted["Random Forest"]
    rf_names = rf_pipe.named_steps["pre"].get_feature_names_out()
    imp_df = (
        pd.DataFrame({"Variable": rf_names, "Importance": rf_pipe.named_steps["model"].feature_importances_})
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    return cv_df, test_df, fitted, roc_data, imp_df, X_te, y_te, meilleur_nom


st.title("Surveillance épidémiologique DSME (Sénégal)")
st.caption("Outil d'aide à la prise de décision — Carte de données, combinaison de modèles et scoring régional")

raw_df, df_model, anomalies_df, seuil_letalite = charger_et_preparer()
with st.spinner("Chargement et entraînement des modèles en cours..."):
    cv_df, test_df, fitted, roc_data, imp_df, X_te, y_te, meilleur_nom = entrainer_et_evaluer(df_model)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Carte de données",
        "2. Exploration & Carte du Sénégal",
        "3. Combinaison de modèles & Proposition",
        "4. Aide à la décision (Prédiction)",
    ]
)

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations brutes", f"{len(raw_df)} lignes")
    c2.metric("Observations modélisées", f"{len(df_model)} lignes")
    c3.metric("Régions · Période", f"{df_model['region'].nunique()} · 2015–2025")
    c4.metric("Seuil médian létalité", f"{seuil_letalite:.5f}")

    st.subheader("Carte de Données (Data Card)")
    st.markdown(
        f"""
- **Source & granularité** : Données de surveillance DSME agrégées par **région et année** au Sénégal (`14` régions, `2015–2025`), portant sur 4 pathologies principales (*MAS*, *MAM*, *diarrhée*, *pneumonie*) ainsi que les décès maternels et néonatals.
- **Construction de la cible** : `létalité = décès poolés / cas poolés` sur les pathologies documentées. Cible binaire `y_letalite_elevee = 1` si `létalité >= médiane ({seuil_letalite:.5f})`. Les `8` lignes sans donnée de décès sont écartées (`n = 133`, `67` élevées / `66` faibles = `50,4 %`).
- **Prévention de fuite de données** : Les colonnes `*_deces` et `letalite` sont strictement exclues des variables d'entrée du modèle.
- **Limites & éthique** : Échantillon agrégé modeste (`133` lignes) et hétérogénéité possible de déclaration entre régions. **Aide à la décision uniquement** : priorité donnée au **Rappel (Recall)** afin de limiter les faux négatifs.
        """
    )

    col_a, col_b = st.columns([1.2, 1])
    with col_a:
        st.subheader("Erreurs de saisie détectées et écartées (> 100 × médiane)")
        st.dataframe(anomalies_df, **STRETCH_KW, hide_index=True)
        st.subheader("Valeurs manquantes sur le jeu modélisé")
        audit_df = pd.DataFrame(
            {
                "Variable": FEATS_NUM + FEATS_CAT,
                "Manquants": [int(df_model[c].isna().sum()) for c in FEATS_NUM + FEATS_CAT],
                "Médiane / Mode": [
                    str(round(float(df_model[c].median()), 3)) if c in FEATS_NUM else str(df_model[c].mode()[0])
                    for c in FEATS_NUM + FEATS_CAT
                ],
            }
        )
        st.dataframe(audit_df, **STRETCH_KW, hide_index=True)

    with col_b:
        st.subheader("Distribution de la létalité")
        fig_hist = px.histogram(df_model, x="letalite", nbins=25, color="y_letalite_elevee", color_discrete_map={0: "#2E86AB", 1: "#D1495B"}, labels={"letalite": "Létalité", "y_letalite_elevee": "Classe"})
        fig_hist.add_vline(x=seuil_letalite, line_dash="dash", line_color="#111111")
        st.plotly_chart(fig_hist, **STRETCH_KW)

    with st.expander("Voir un aperçu des données modélisées (`dsme_model`)"):
        st.dataframe(df_model[["annee", "region"] + FEATS_NUM + ["letalite", "y_letalite_elevee"]].head(25), **STRETCH_KW, hide_index=True)

with tab2:
    st.subheader("Carte géographique des régions du Sénégal")
    reg_stats = (
        df_model.groupby("region", as_index=False)
        .agg(
            Observations=("annee", "count"),
            Letalite_moyenne=("letalite", "mean"),
            Part_risque_eleve=("y_letalite_elevee", "mean"),
            Cas_moyens=("cas_total", "mean"),
        )
    )
    reg_stats["lat"] = reg_stats["region"].map(lambda r: SENEGAL_COORDS.get(r, (14.5, -14.5))[0])
    reg_stats["lon"] = reg_stats["region"].map(lambda r: SENEGAL_COORDS.get(r, (14.5, -14.5))[1])
    reg_stats["Risque_pct"] = (reg_stats["Part_risque_eleve"] * 100).round(1)

    fig_map = px.scatter_map(
        reg_stats,
        lat="lat",
        lon="lon",
        size="Cas_moyens",
        color="Risque_pct",
        hover_name="region",
        hover_data={"Observations": True, "Risque_pct": True, "Cas_moyens": ":.0f", "lat": False, "lon": False},
        color_continuous_scale="RdYlBu_r",
        size_max=34,
        zoom=5.7,
        center={"lat": 14.35, "lon": -14.6},
        map_style="open-street-map",
        labels={"Risque_pct": "% années à létalité élevée"},
    )
    fig_map.update_layout(margin={"r": 0, "t": 10, "l": 0, "b": 0}, height=440)
    st.plotly_chart(fig_map, **STRETCH_KW)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("ACP — Projection des profils (PC1 & PC2)")
        Xi = df_model[FEATS_NUM].fillna(df_model[FEATS_NUM].median())
        Xs = StandardScaler().fit_transform(Xi)
        pca = PCA(n_components=2, random_state=SEED)
        Z = pca.fit_transform(Xs)
        ev = pca.explained_variance_ratio_
        pca_df = pd.DataFrame(
            {
                f"PC1 ({ev[0]*100:.1f}%)": Z[:, 0],
                f"PC2 ({ev[1]*100:.1f}%)": Z[:, 1],
                "Classe": df_model["y_letalite_elevee"].map({0: "Létalité faible (0)", 1: "Létalité élevée (1)"}),
                "Région": df_model["region"],
                "Année": df_model["annee"],
            }
        )
        fig_pca = px.scatter(
            pca_df,
            x=f"PC1 ({ev[0]*100:.1f}%)",
            y=f"PC2 ({ev[1]*100:.1f}%)",
            color="Classe",
            hover_data=["Région", "Année"],
            color_discrete_map={"Létalité faible (0)": "#2E86AB", "Létalité élevée (1)": "#D1495B"},
        )
        st.plotly_chart(fig_pca, **STRETCH_KW)

    with col_right:
        st.subheader("Corrélations de Spearman avec la létalité")
        corr = df_model[FEATS_NUM + ["letalite"]].corr(method="spearman")["letalite"].drop("letalite").sort_values()
        fig_corr = px.bar(
            x=corr.values,
            y=corr.index,
            orientation="h",
            color=corr.values,
            color_continuous_scale="RdBu_r",
            range_color=[-0.8, 0.8],
            labels={"x": "Corrélation Spearman ρ", "y": "Variable"},
        )
        fig_corr.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_corr, **STRETCH_KW)

    st.subheader("Coordonnées parallèles par classe")
    par_df = df_model[["mas_cas", "mam_cas", "diarrhee_cas", "pneumonie_cas", "cas_total", "ratio_pneumo_mas", "y_letalite_elevee"]].copy()
    par_df = par_df.fillna(par_df.median())
    fig_par = px.parallel_coordinates(
        par_df,
        dimensions=["mas_cas", "mam_cas", "diarrhee_cas", "pneumonie_cas", "cas_total", "ratio_pneumo_mas"],
        color="y_letalite_elevee",
        color_continuous_scale=[(0.0, "#2E86AB"), (1.0, "#D1495B")],
        labels={"y_letalite_elevee": "Létalité élevée"},
    )
    st.plotly_chart(fig_par, **STRETCH_KW)

with tab3:
    st.info(
        f"**Proposition retenue (sélection sur CV répétée 5×5 sur le train seul, n=106)** : **{meilleur_nom}** — "
        "ce protocole évite de choisir sur les 27 observations du test et privilégie le **Recall** pour limiter les alertes manquées."
    )

    c_cv, c_test = st.columns(2)
    with c_cv:
        st.subheader("Validation croisée répétée 5×5 (Train)")
        st.dataframe(cv_df, **STRETCH_KW, hide_index=True)
    with c_test:
        st.subheader("Évaluation finale sur le Test (n = 27)")
        st.dataframe(test_df, **STRETCH_KW, hide_index=True)

    c_roc, c_cm = st.columns([1.3, 1])
    with c_roc:
        st.subheader("Courbes ROC comparatives (Test)")
        fig_roc = go.Figure()
        for nom, (fpr, tpr, auc_val) in roc_data.items():
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{nom} (AUC={auc_val:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line={"dash": "dash", "color": "grey"}, name="Aléatoire"))
        fig_roc.update_layout(xaxis_title="Taux de faux positifs", yaxis_title="Taux de vrais positifs (Recall)", height=400)
        st.plotly_chart(fig_roc, **STRETCH_KW)

    with c_cm:
        st.subheader("Matrice de confusion")
        modele_inspecte = st.selectbox("Afficher la matrice de :", list(fitted.keys()), index=list(fitted.keys()).index(meilleur_nom))
        cm = confusion_matrix(y_te, fitted[modele_inspecte].predict(X_te), labels=[0, 1])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Prédit Faible (0)", "Prédit Élevé (1)"],
            y=["Réel Faible (0)", "Réel Élevé (1)"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(coloraxis_showscale=False, height=340)
        st.plotly_chart(fig_cm, **STRETCH_KW)

    st.subheader("Importance des variables (Random Forest)")
    fig_imp = px.bar(imp_df.iloc[::-1], x="Importance", y="Variable", orientation="h", color_discrete_sequence=["#2E86AB"])
    st.plotly_chart(fig_imp, **STRETCH_KW)

with tab4:
    st.subheader("Simulation régionale d'aide à la prise de décision")
    st.write("Renseignez les volumes de cas observés pour estimer la probabilité de dépasser le seuil médian de létalité.")

    modele_choisi = st.selectbox(
        "Modèle / Combinaison à utiliser pour l'estimation :",
        list(fitted.keys()),
        index=list(fitted.keys()).index(meilleur_nom),
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        region = st.selectbox("Région du Sénégal", sorted(df_model["region"].unique().tolist()))
        mas_cas = st.number_input("Cas MAS (malnutrition sévère)", min_value=0, value=1500, step=50)
    with col2:
        mam_cas = st.number_input("Cas MAM (malnutrition modérée)", min_value=0, value=3000, step=100)
        diarrhee_cas = st.number_input("Cas diarrhée", min_value=0, value=1200, step=50)
    with col3:
        pneumonie_cas = st.number_input("Cas pneumonie", min_value=0, value=4500, step=100)
        n_deces_dispo = st.slider("Pathologies avec suivi de décès renseigné", min_value=1, max_value=4, value=3)

    cas_total = mas_cas + mam_cas + diarrhee_cas + pneumonie_cas
    part_mas = mas_cas / (mas_cas + mam_cas) if (mas_cas + mam_cas) > 0 else np.nan
    ratio_pneumo_mas = pneumonie_cas / mas_cas if mas_cas > 0 else np.nan
    ratio_diarrhee_mas = diarrhee_cas / mas_cas if mas_cas > 0 else np.nan

    sample = pd.DataFrame(
        [
            {
                "mas_cas": mas_cas,
                "mam_cas": mam_cas,
                "diarrhee_cas": diarrhee_cas,
                "pneumonie_cas": pneumonie_cas,
                "cas_total": cas_total,
                "part_mas": part_mas,
                "ratio_pneumo_mas": ratio_pneumo_mas,
                "ratio_diarrhee_mas": ratio_diarrhee_mas,
                "n_deces_dispo": n_deces_dispo,
                "region": region,
            }
        ]
    )

    pipe_actif = fitted[modele_choisi]
    prob = float(pipe_actif.predict_proba(sample)[0, 1])
    pred_label = int(prob >= 0.5)

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Cas totaux calculés", f"{cas_total:,}".replace(",", " "))
    r2.metric("Probabilité de létalité élevée", f"{prob * 100:.1f} %")
    r3.metric("Signal indicatif", "Risque élevé (1)" if pred_label == 1 else "Risque modéré / faible (0)")

    if prob >= 0.65:
        st.error("Alerte prioritaire : profil similaire aux contextes régionaux à létalité élevée. Vérification sanitaire recommandée.")
    elif prob >= 0.45:
        st.warning("Vigilance : profil intermédiaire proche du seuil médian. Suivi rapproché conseillé.")
    else:
        st.success("Risque faible estimé par le modèle. Maintenir la surveillance habituelle.")

    st.caption("Cet indicateur ne remplace pas l'expertise médicale ou épidémiologique ; la décision finale reste humaine.")
