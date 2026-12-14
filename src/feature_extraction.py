import cv2
import numpy as np
from pathlib import Path


# Définir les chemins du projet
ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "test"
EDGES_DIR = ROOT / "results" / "edges"
HOUGH_DIR = ROOT / "results" / "hough"


# Fonction de détection des lignes droites
def detect_hough_lines(image, edges):

    # Copier l'image originale
    result = image.copy()

    # Appliquer la transformée de Hough probabiliste
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=40,
        maxLineGap=20
    )

    count = 0

    # Vérifier si des lignes ont été détectées
    if lines is not None:

        for line in lines:

            # Récupérer les coordonnées des extrémités
            x1, y1, x2, y2 = line.reshape(-1)

            # Dessiner chaque ligne en rouge
            cv2.line(
                result,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            count += 1

    return result, lines, count


# Traiter toutes les images du dataset
def process_hough():

    # Créer le dossier des résultats
    HOUGH_DIR.mkdir(parents=True, exist_ok=True)

    # Récupérer les images originales
    images = sorted(INPUT_DIR.glob("*.jpg"))

    success = 0
    total_lines = 0

    print(f"Nombre d'images : {len(images)}")

    for path in images:

        # Charger l'image originale
        image = cv2.imread(str(path))

        # Charger les contours produits par Canny
        edge_path = EDGES_DIR / f"{path.stem}_canny.png"

        edges = cv2.imread(
            str(edge_path),
            cv2.IMREAD_GRAYSCALE
        )

        # Vérifier que les images sont lisibles
        if image is None or edges is None:
            print(f"Erreur : {path.name}")
            continue

        # Détecter les lignes avec Hough
        result, lines, count = detect_hough_lines(
            image, edges
        )

        # Sauvegarder le résultat
        saved = cv2.imwrite(
            str(HOUGH_DIR / f"{path.stem}_hough.png"),
            result
        )

        if not saved:
            print(f"Erreur de sauvegarde : {path.name}")
            continue

        total_lines += count
        success += 1

        print(f"[OK] {path.name} : {count} lignes")

    print("\nTransformee de Hough terminee !")
    print(f"Images traitees : {success}/{len(images)}")
    print(f"Total des lignes detectees : {total_lines}")


# Exécuter le programme
if __name__ == "__main__":
    process_hough()