import cv2
from pathlib import Path


# Définir les chemins du projet
ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "test"
PREPROCESS_DIR = ROOT / "results" / "preprocessing"
EDGES_DIR = ROOT / "results" / "edges"


# Fonction de prétraitement d'une image
def preprocess_image(image):

    # Convertir l'image couleur en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Appliquer un filtre gaussien pour réduire le bruit
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Détecter les contours avec le filtre de Canny
    edges = cv2.Canny(blurred, 50, 150)

    # Retourner les trois images obtenues
    return gray, blurred, edges


# Fonction pour traiter toutes les images du dataset
def process_dataset():

    # Créer les dossiers de résultats
    PREPROCESS_DIR.mkdir(parents=True, exist_ok=True)
    EDGES_DIR.mkdir(parents=True, exist_ok=True)

    # Récupérer toutes les images JPG
    images = sorted(INPUT_DIR.glob("*.jpg"))

    print(f"Nombre d'images : {len(images)}")

    success = 0

    for path in images:

        # Charger l'image originale
        image = cv2.imread(str(path))

        # Vérifier que l'image est lisible
        if image is None:
            print(f"Erreur de lecture : {path.name}")
            continue

        # Appliquer le prétraitement
        gray, blurred, edges = preprocess_image(image)

        # Enregistrer les images en niveaux de gris
        cv2.imwrite(
            str(PREPROCESS_DIR / f"{path.stem}_gray.png"),
            gray
        )

        # Enregistrer les images lissées
        cv2.imwrite(
            str(PREPROCESS_DIR / f"{path.stem}_blur.png"),
            blurred
        )

        # Enregistrer les contours détectés
        cv2.imwrite(
            str(EDGES_DIR / f"{path.stem}_canny.png"),
            edges
        )

        success += 1

        print(f"[OK] {path.name}")

    print("\nPretraitement termine !")
    print(f"Images traitees : {success}/{len(images)}")


# Exécuter le programme
if __name__ == "__main__":
    process_dataset()