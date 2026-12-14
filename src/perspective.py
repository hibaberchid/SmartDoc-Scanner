import cv2
import numpy as np
from pathlib import Path

try:
    from .corner_detection import detect_document_corners
except ImportError:
    from corner_detection import detect_document_corners


# Définir les chemins du projet
ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "test"
OUTPUT_DIR = ROOT / "results" / "corrected"


# ==========================================
# 1. ORDONNER LES QUATRE COINS
# ==========================================

def order_points(points):

    # Convertir les coordonnées en nombres décimaux
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)

    # Trier les points autour du centre du quadrilatère
    center = points.mean(axis=0)

    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    ordered = points[np.argsort(angles)]

    # Placer le coin supérieur gauche en premier
    start = np.argmin(ordered.sum(axis=1))

    ordered = np.roll(ordered, -start, axis=0)

    return ordered.astype(np.float32)


# ==========================================
# 2. CORRECTION DE PERSPECTIVE
# ==========================================

def correct_perspective(image, corners):

    # Ordonner les quatre coins
    rect = order_points(corners)

    tl, tr, br, bl = rect

    # Calculer la largeur du document
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)

    max_width = int(max(width_top, width_bottom))

    # Calculer la hauteur du document
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    max_height = int(max(height_left, height_right))

    # Vérifier les dimensions calculées
    if max_width < 2 or max_height < 2:
        raise ValueError("Dimensions invalides")

    # Définir les quatre coins de destination
    destination = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype=np.float32)

    # Calculer la matrice de transformation
    matrix = cv2.getPerspectiveTransform(
        rect,
        destination
    )

    # Appliquer la transformation perspective
    corrected = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height)
    )

    return corrected, matrix


# ==========================================
# 3. TRAITEMENT DU DATASET
# ==========================================

def process_dataset():

    # Créer le dossier de destination
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Récupérer toutes les images originales
    images = sorted(INPUT_DIR.glob("*.jpg"))

    success = 0
    failed = 0

    print(f"Nombre d'images : {len(images)}")

    for path in images:

        # Charger l'image originale
        image = cv2.imread(str(path))

        if image is None:
            failed += 1
            print(f"[ERREUR] Lecture : {path.name}")
            continue

        # Détecter les quatre coins
        corners = detect_document_corners(image)

        if corners is None:
            failed += 1
            print(f"[ECHEC] Detection : {path.name}")
            continue

        try:

            # Redresser le document
            corrected, matrix = correct_perspective(
                image,
                corners
            )

            # Définir le chemin de sauvegarde
            output_path = (
                OUTPUT_DIR /
                f"{path.stem}_corrected.png"
            )

            # Sauvegarder le document redressé
            saved = cv2.imwrite(
                str(output_path),
                corrected
            )

            if not saved:
                raise IOError("Sauvegarde impossible")

            success += 1

            height, width = corrected.shape[:2]

            print(
                f"[OK] {path.name} : "
                f"{width} x {height} pixels"
            )

        except Exception as error:

            failed += 1
            print(f"[ERREUR] {path.name} : {error}")

    # Calculer le taux de réussite
    total = len(images)
    rate = success / total * 100 if total else 0

    print("\nCorrection de perspective terminee !")
    print(f"Documents corriges : {success}/{total}")
    print(f"Echecs : {failed}")
    print(f"Taux de reussite : {rate:.2f} %")


# ==========================================
# 4. EXECUTION DU PROGRAMME
# ==========================================

if __name__ == "__main__":
    process_dataset()