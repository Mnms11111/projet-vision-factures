import html
import json
import re
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from chaine import RACINE, MOTIF_MONTANT, lire_image, traiter_recu

# Démo de la soutenance: limites des solutions existantes, puis test sur nos reçus
# pour la lancer, depuis le dossier du projet: streamlit run demo/app.py

st.set_page_config(page_title="Lecture automatique de factures", layout="wide")
# titre et sous-titres en bleu
st.markdown("<style>h1, h2, h3 {color: #0F4290 !important;}</style>", unsafe_allow_html=True)

DOSSIER = Path(__file__).resolve().parent
DOSSIER_SROIE = RACINE / "data" / "sroie" / "SROIE2019" / "test" / "img"
VERT, ROUGE = "#058745", "#B3261E"


# Les 5 familles de notre état de l'art (section 4 du rapport)
# None: le score sur nos reçus est calculé plus bas pour les 2 familles testées
FAMILLES = [
    ("OCR et règles", "Tesseract, PaddleOCR", None, "Local et gratuit",
     "Lecture fragile sur les photos, et la règle ne sait pas quel montant est le total",
     "Environ 50 % de précision sur des photos [6]"),
    ("Modèles spécialisés", "LayoutLMv3, Donut", None, "Très bons sur les reçus appris [8], [9]",
     "Réentraînement nécessaire, baisse pour les fournisseurs rares [11]",
     "F1 de 97,46 sur CORD, une fois réentraîné [8]"),
    ("OCR dans le cloud", "Textract, Azure", "Non testée: écartée", "Prêt à l'emploi",
     "Modèle fermé: impossible d'y ajouter les règles de Claire (doublons, taxe)",
     "0,01 dollar par page [12]"),
    ("Modèles vision-langage", "Gemini, Qwen2.5-VL", "Non testée: prochaine étape", "Lisent bien l'image [16]",
     "Inventent parfois des valeurs [18], et rien ne vérifie leurs calculs",
     "87,46 % en lisant l'image, 47 % via le texte [16]"),
    ("Agents avec outils", "ReAct, PAL", "Non testée: étape suivante", "Calculs confiés à un outil [21], [22]",
     "Fragiles sur des tâches complètes, jamais testés sur des lots",
     "Moins de 50 % des tâches de τ-bench réussies [23]"),
]

REFERENCES = [
    "[6] S. Ahmed et al., A Generic Method for Automatic Ground Truth Generation of Camera-captured Documents, arXiv, 2016",
    "[8] Y. Huang et al., LayoutLMv3, ACM Multimedia, 2022",
    "[9] G. Kim et al., OCR-free Document Understanding Transformer (Donut), ECCV, 2022",
    "[11] F. Krieger et al., Automated invoice processing for long tail suppliers, Intelligent Systems with Applications, 2023",
    "[12] Amazon Web Services, Amazon Textract Pricing",
    "[16] D. Berghaus et al., Multi-Modal Vision vs. Text-Based Parsing for Invoice Processing, arXiv, 2025",
    "[18] Wang et al., ReceiptBench, ACL, 2026",
    "[21] T. Schick et al., Toolformer, NeurIPS, 2023",
    "[22] L. Gao et al., PAL: Program-aided Language Models, ICML, 2023",
    "[23] S. Yao et al., τ-bench, arXiv, 2024",
]

# Les cas du tableau 2 du rapport et le reçu qu'on montre en premier pour chacun
CAS = ["Mal choisi", "Mal lu", "Juste", "Aucun montant", "Photo du sujet"]
DESCRIPTIONS = ["bon total lu, autre montant retenu", "bon total absent du texte lu", "bon total retenu",
                "aucun montant lu", "total lu à l'œil"]
EXEMPLES = {"Mal choisi": "X51005568894.jpg", "Mal lu": "X51006828199.jpg", "Juste": "X51005337867.jpg"}


# Chargement des fichiers
# cache: Streamlit relance tout le script à chaque clic, sans ça on relirait les fichiers à chaque fois
@st.cache_data
def charger_resultats():
    evaluation = pd.read_csv(RACINE / "resultats" / "section4_evaluation_sroie.csv")  # notebook 04
    donut = json.loads((DOSSIER / "resultats_donut.json").read_text())  # résultats de donut_sroie.py, lancé une seule fois
    sujet = pd.read_csv(DOSSIER / "exemples.csv").query("source == 'sujet'")
    return evaluation, donut, sujet


# Lecture du reçu en direct avec notre chaîne du notebook 04 (chaine.py)
# cache: Tesseract ne relit pas un reçu déjà lu
@st.cache_data(show_spinner=False)
def lire_recu(chemin):
    total, texte, _, _ = traiter_recu(chemin)
    return total, texte


def montant(valeur):
    return "rien" if valeur is None or pd.isna(valeur) else f"{valeur:.2f}".replace(".", ",")


def est_juste(valeur, vrai):
    # même tolérance que le notebook 04: 0,01 près (+ 1e-9 pour les arrondis des flottants)
    return valeur is not None and not pd.isna(valeur) and abs(valeur - vrai) <= 0.01 + 1e-9


def cas_du_recu(ligne):
    # cas du reçu d'après l'évaluation du notebook 04
    # total_present_dans_texte: le bon total est-il dans le texte lu par Tesseract ?
    if ligne.correct:
        return "Juste"
    if ligne.statut == "aucun montant":
        return "Aucun montant"
    return "Mal choisi" if ligne.total_present_dans_texte else "Mal lu"


def surligner(texte, vrai, retenu):
    # on garde seulement les lignes avec un montant: bon total en vert, montant retenu par la règle en rouge
    # html.escape: le texte lu peut contenir < ou &, qui casseraient l'affichage
    lignes = [l for l in texte.splitlines() if re.search(MOTIF_MONTANT, l)]
    resultat = []
    for ligne in lignes:
        morceaux, fin = [], 0
        for m in re.finditer(MOTIF_MONTANT, ligne):
            valeur = float(m.group().replace(",", "."))
            couleur = VERT if est_juste(valeur, vrai) else ROUGE if valeur == retenu else None
            nombre = html.escape(m.group())
            morceaux += [html.escape(ligne[fin:m.start()]),
                         f'<b style="color: {couleur}">{nombre}</b>' if couleur else nombre]
            fin = m.end()
        resultat.append("".join(morceaux) + html.escape(ligne[fin:]))
    return "<br>".join(resultat) or "aucun montant lu"


evaluation, donut, sujet = charger_resultats()

# Reçus proposés: chemin de l'image, total imprimé et cas
recus = {}
for ligne in evaluation.itertuples():
    recus[ligne.fichier] = (DOSSIER_SROIE / ligne.fichier, ligne.total_attendu, cas_du_recu(ligne))
for ligne in sujet.itertuples():
    recus[ligne.fichier] = (RACINE / "data" / ligne.fichier, ligne.total_imprime, "Photo du sujet")

justes_chaine = int(evaluation["correct"].sum())
justes_donut = sum(est_juste(donut[f]["total"], recus[f][1]) for f in donut)


st.caption("Projet de fin d'études, ESME Ingé3 IA")
st.title("Lecture automatique de factures")
st.write("Maëlys Bouazza et Marie-Noëlle Anton-Geoffry")
st.caption("Encadrant: Wajd Meskini")


# Tableau des 5 familles
st.subheader("Les solutions existantes")

familles = pd.DataFrame(FAMILLES, columns=["Famille", "Exemples", "Sur nos 30 reçus", "Point fort", "Limite",
                                           "Résultat publié"]).set_index("Famille")
familles.loc["OCR et règles", "Sur nos 30 reçus"] = f"{justes_chaine} / 30 (notre chaîne)"
familles.loc["Modèles spécialisés", "Sur nos 30 reçus"] = f"{justes_donut} / 30 (Donut tel quel)"


def couleur_famille(ligne):
    # fond bleu clair pour les 2 familles testées sur nos reçus
    fond = "background-color: #E8EEF8" if "/ 30" in ligne["Sur nos 30 reçus"] else ""
    return [fond] * len(ligne)


st.table(familles.style.apply(couleur_famille, axis=1)
         .set_properties(subset=["Point fort"], color=VERT)
         .set_properties(subset=["Limite"], color=ROUGE, **{"font-weight": "600"}))

with st.expander("Références"):
    for reference in REFERENCES:
        st.caption(reference)


# Limites de l'OCR: état de l'art puis nos 30 reçus
st.subheader("OCR et règles: les limites de l'état de l'art sur nos reçus")
# nombre de reçus par cas
nb = {}
for cas in CAS:
    nb[cas] = sum(1 for r in recus.values() if r[2] == cas)

col1, col2 = st.columns(2)
with col1.container(border=True):
    st.markdown("**Limite 1: la lecture dépend de la photo**")
    st.caption("État de l'art")
    st.write("Tesseract: environ 50 % de précision sur des photos de documents, contre 75 % pour ABBYY [6], mesure de 2016")
    st.caption("Nos 30 reçus SROIE")
    st.markdown(f":red[**{nb['Mal lu']} totaux mal lus, et {nb['Aucun montant']} reçus sans aucun montant lu**]")
with col2.container(border=True):
    st.markdown("**Limite 2: la règle ne sait pas quel nombre est le total**")
    st.caption("État de l'art")
    st.write("La règle garde le plus grand montant, qui peut être la somme payée en espèces et non le total")
    st.caption("Nos 30 reçus SROIE")
    st.markdown(f":red[**{nb['Mal choisi']} bons totaux lus mais mal choisis, le plus souvent la somme payée en espèces**]")


# Démo en direct: on choisit un cas, puis un reçu de ce cas
st.subheader("Sur nos reçus, en direct")

cas_choisi = st.radio("Cas", CAS, horizontal=True, label_visibility="collapsed", captions=DESCRIPTIONS,
                      format_func=lambda c: f"{'Photos du sujet' if c == 'Photo du sujet' else c} ({nb[c]})")

# reçus du cas choisi, avec l'exemple en premier
liste = [f for f in recus if recus[f][2] == cas_choisi]
if cas_choisi in EXEMPLES:
    liste.remove(EXEMPLES[cas_choisi])
    liste.insert(0, EXEMPLES[cas_choisi])
choix = st.columns([1, 2])[0].selectbox("Reçu", liste, label_visibility="collapsed",
                                        format_func=lambda f: f"Reçu {liste.index(f) + 1} sur {len(liste)}: {f}")
chemin, vrai, _ = recus[choix]

with st.spinner("Lecture par Tesseract..."):
    total_chaine, texte_lu = lire_recu(chemin)

image, resultats, texte = st.columns([0.9, 0.8, 1.3])

with image:
    with st.container(height=520, border=False):
        # OpenCV lit en BGR, Streamlit affiche en RGB
        st.image(cv2.cvtColor(lire_image(chemin), cv2.COLOR_BGR2RGB), use_container_width=True)

with resultats:
    # SROIE: reçus malaisiens (ringgit), photos du sujet: dollars
    devise = "dollar américain" if cas_choisi == "Photo du sujet" else "ringgit malaisien"
    st.metric(f"Total imprimé ({devise})", montant(vrai))
    st.metric("Notre chaîne (OCR et règles)", montant(total_chaine))
    if est_juste(total_chaine, vrai):
        st.success(f"Juste ici, mais seulement sur {justes_chaine} reçus sur 30.")
    elif any(est_juste(float(m.replace(",", ".")), vrai) for m in re.findall(MOTIF_MONTANT, texte_lu)):
        st.error("Bien lu, mal choisi: la règle ne sait pas quel nombre est le total.")
    elif re.search(MOTIF_MONTANT, texte_lu):
        st.error("Mal lu: le bon total n'est pas dans le texte lu.")
    else:
        st.error("Rien lu: aucun montant dans le texte.")
    # Donut n'a été testé que sur les 30 reçus SROIE
    if choix in donut:
        total_donut = donut[choix]["total"]
        st.metric("Donut, sans réentraînement", montant(total_donut))
        st.markdown(":green[**Juste**]" if est_juste(total_donut, vrai) else ":red[**Faux**]")

with texte:
    st.caption("Lignes lues par Tesseract: bon total en vert, montant retenu en rouge")
    st.markdown(f'<div style="font-family: monospace; font-size: 0.85rem; background: #F6F7F9; '
                f'border-radius: 8px; padding: 12px">{surligner(texte_lu, vrai, total_chaine)}</div>',
                unsafe_allow_html=True)


# Questions de recherche (section 4.7 du rapport)
st.subheader("Ce que notre projet va mesurer")
st.markdown("1. Sur des photos, les erreurs viennent-elles surtout de la lecture ou du choix du montant ?\n"
            "2. Avec le même modèle, ajouter des outils donne-t-il plus de lots justes, et pour quel coût ?\n"
            "3. Quelle solution atteint nos critères sans exposer les données de Claire ?")
