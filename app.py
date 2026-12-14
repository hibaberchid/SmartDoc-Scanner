import streamlit as st
import cv2
import numpy as np
from pathlib import Path

from src.pipeline import run_pipeline
from src.perspective import correct_perspective
from src.corner_detection import draw_document_corners


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartDoc Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "test"


# ==========================================
# 2. DESIGN DE L'APPLICATION
# ==========================================

st.markdown("""
<style>
    .stApp {
        background-color: #f8fafc;
        color: #172554;
    }

    h1, h2, h3 {
        color: #172554 !important;
    }

    [data-testid="stMetric"] {
        background-color: #e2e8f0;
        padding: 18px;
        border-radius: 12px;
    }

    .stDownloadButton button {
        background-color: #2563eb;
        color: white;
        border-radius: 8px;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. FONCTIONS UTILITAIRES
# ==========================================

def load_uploaded_image(uploaded_file):

    # Convertir le fichier en tableau NumPy
    data = np.frombuffer(
        uploaded_file.getvalue(),
        dtype=np.uint8
    )

    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def show_image(image, caption):

    if image is None:
        return

    # Convertir BGR vers RGB
    if image.ndim == 3:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

    st.image(
        image,
        caption=caption,
        use_container_width=True
    )


def encode_image(image):

    # Encoder l'image au format PNG
    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise ValueError("Encodage impossible")

    return buffer.tobytes()


def enhance_document(image):

    # Créer une version noir et blanc
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        15,
        10
    )


# ==========================================
# 4. SELECTION MANUELLE DES COINS
# ==========================================

def manual_selection(image):

    height, width = image.shape[:2]

    st.subheader("Ajustement manuel des quatre coins")

    st.info(
        "Ajustez les coordonnées X et Y de chaque "
        "coin pour sélectionner la feuille entière."
    )

    # Position initiale des quatre coins
    defaults = [
        (int(width * 0.1), int(height * 0.1)),
        (int(width * 0.9), int(height * 0.1)),
        (int(width * 0.9), int(height * 0.9)),
        (int(width * 0.1), int(height * 0.9))
    ]

    names = [
        "Haut gauche",
        "Haut droite",
        "Bas droite",
        "Bas gauche"
    ]

    points = []

    # Identifier l'image pour réinitialiser
    # les coordonnées lors d'un changement
    import hashlib

    image_id = hashlib.md5(
        image.tobytes()
    ).hexdigest()

    # Créer les contrôles pour chaque coin
    columns = st.columns(4)

    for i, column in enumerate(columns):

        with column:

            st.markdown(f"**{names[i]}**")

            x = st.slider(
                "Position X",
                min_value=0,
                max_value=width - 1,
                value=defaults[i][0],
                key=f"{image_id}_{i}_x"
            )

            y = st.slider(
                "Position Y",
                min_value=0,
                max_value=height - 1,
                value=defaults[i][1],
                key=f"{image_id}_{i}_y"
            )

            points.append([x, y])

    corners = np.array(
        points,
        dtype=np.float32
    )

    # Vérifier la validité du quadrilatère
    polygon = corners.reshape(4, 1, 2)

    if not cv2.isContourConvex(polygon):

        st.warning(
            "Les quatre coins doivent former "
            "un quadrilatère convexe."
        )

        return None

    if cv2.contourArea(polygon) < 100:

        st.warning("La zone sélectionnée est trop petite.")

        return None

    # Dessiner la sélection manuelle
    preview = draw_document_corners(
        image,
        corners
    )

    # Numéroter les coins
    for i, (x, y) in enumerate(corners):

        cv2.putText(
            preview,
            str(i + 1),
            (int(x) + 10, int(y) + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    show_image(
        preview,
        "Aperçu de la sélection manuelle"
    )

    return corners


# ==========================================
# 5. TITRE PRINCIPAL
# ==========================================

st.title("📄 SmartDoc Scanner")

st.subheader(
    "Correction automatique et manuelle de perspective"
)

st.write(
    "Transformez vos photographies de documents "
    "en images redressées et lisibles."
)

st.divider()


# ==========================================
# 6. BARRE LATERALE
# ==========================================

st.sidebar.title("Configuration")

source = st.sidebar.radio(
    "Source de l'image",
    [
        "Importer une image",
        "Dataset SmartDoc",
        "Caméra"
    ]
)

mode = st.sidebar.radio(
    "Mode de correction",
    [
        "Automatique",
        "Manuel"
    ]
)

show_steps = st.sidebar.checkbox(
    "Afficher les étapes du traitement",
    value=True
)

show_matrix = st.sidebar.checkbox(
    "Afficher la matrice de transformation",
    value=False
)

st.sidebar.divider()

st.sidebar.info(
    "Sujet 11 : Document Perspective Correction\n\n"
    "Python | OpenCV | NumPy | Streamlit"
)


# ==========================================
# 7. ACQUISITION DE L'IMAGE
# ==========================================

image = None

if source == "Importer une image":

    uploaded_file = st.file_uploader(
        "Choisissez une image de document",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = load_uploaded_image(
            uploaded_file
        )

        if image is None:
            st.error("Image illisible.")


elif source == "Dataset SmartDoc":

    images = sorted(DATA_DIR.glob("*.jpg"))

    if images:

        selected = st.selectbox(
            "Choisissez une image SmartDoc",
            [path.name for path in images]
        )

        image = cv2.imread(
            str(DATA_DIR / selected)
        )

    else:

        st.warning("Dataset introuvable.")


elif source == "Caméra":

    photo = st.camera_input(
        "Photographiez votre document"
    )

    if photo is not None:

        image = load_uploaded_image(photo)


# ==========================================
# 8. EXECUTION DU PIPELINE
# ==========================================

if image is not None:

    try:

        with st.spinner("Analyse du document..."):

            results = run_pipeline(image)

        # Appliquer la correction manuelle
        if mode == "Manuel":

            corners = manual_selection(image)

            if corners is None:
                st.stop()

            # Redresser selon les coins choisis
            corrected, matrix = correct_perspective(
                image,
                corners
            )

            # Remplacer les résultats automatiques
            results["corners"] = corners

            results["contour_image"] = (
                draw_document_corners(
                    image,
                    corners
                )
            )

            results["corrected"] = corrected

            results["enhanced"] = (
                enhance_document(corrected)
            )

            results["matrix"] = matrix
            results["success"] = True

    except Exception as error:

        st.error(
            f"Erreur de traitement : {error}"
        )

        st.stop()


    # ======================================
    # 9. INDICATEURS
    # ======================================

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    if results["success"]:

        status = (
            "Sélection manuelle"
            if mode == "Manuel"
            else "Quadrilatère détecté"
        )

    else:

        status = "Non détecté"

    col1.metric(
        "Statut",
        status
    )

    col2.metric(
        "Coins sélectionnés",
        "4/4" if results["success"] else "0/4"
    )

    col3.metric(
        "Lignes Hough",
        results["line_count"]
    )

    col4.metric(
        "Temps pipeline automatique",
        f'{results["execution_time"]:.3f} s'
    )

    if mode == "Automatique":

        st.caption(
            "Vérifiez que les quatre coins correspondent "
            "aux bordures réelles du document."
        )


    # ======================================
    # 10. COMPARAISON AVANT / APRES
    # ======================================

    st.header("Comparaison avant / après")

    left, right = st.columns(2)

    with left:

        st.subheader("Image originale")

        show_image(
            results["original"],
            "Document avant correction"
        )

    with right:

        st.subheader("Document corrigé")

        if results["success"]:

            show_image(
                results["corrected"],
                "Document après correction"
            )

        else:

            st.warning(
                "Aucun quadrilatère détecté. "
                "Essayez le mode manuel."
            )


    # ======================================
    # 11. ETAPES DU PIPELINE
    # ======================================

    if show_steps:

        st.divider()

        st.header("Étapes du pipeline")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Prétraitement",
            "Canny",
            "Hough",
            "Détection des coins"
        ])

        with tab1:

            a, b = st.columns(2)

            with a:

                show_image(
                    results["gray"],
                    "Niveaux de gris"
                )

            with b:

                show_image(
                    results["blurred"],
                    "Filtre gaussien"
                )

        with tab2:

            show_image(
                results["edges"],
                "Contours Canny"
            )

        with tab3:

            show_image(
                results["hough"],
                "Transformée de Hough"
            )

        with tab4:

            if results["success"]:

                show_image(
                    results["contour_image"],
                    "Contour et quatre coins"
                )

            else:

                st.warning("Aucun document détecté.")


    # ======================================
    # 12. DOCUMENT FINAL
    # ======================================

    if results["success"]:

        st.divider()

        st.header("Document final")

        color_tab, scan_tab = st.tabs([
            "Version couleur",
            "Version noir et blanc"
        ])

        with color_tab:

            show_image(
                results["corrected"],
                "Document corrigé en couleur"
            )

            st.download_button(
                "Télécharger en couleur",
                data=encode_image(
                    results["corrected"]
                ),
                file_name="document_corrected.png",
                mime="image/png"
            )

        with scan_tab:

            show_image(
                results["enhanced"],
                "Document en noir et blanc"
            )

            st.download_button(
                "Télécharger le scan",
                data=encode_image(
                    results["enhanced"]
                ),
                file_name="document_scanned.png",
                mime="image/png"
            )


        # ==================================
        # 13. MATRICE DE TRANSFORMATION
        # ==================================

        if show_matrix:

            st.divider()

            st.header("Matrice de transformation")

            st.write(
                "Matrice d'homographie 3 × 3 "
                "calculée avec OpenCV."
            )

            st.dataframe(
                results["matrix"]
            )

else:

    st.info(
        "Importez une image, utilisez le dataset "
        "ou prenez une photo avec la caméra."
    )


# ==========================================
# 14. PIED DE PAGE
# ==========================================

st.divider()

st.caption(
    "SmartDoc Scanner | Sujet 11 | "
    "Computer Vision | Projet académique"
)