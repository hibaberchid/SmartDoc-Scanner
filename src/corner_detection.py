import cv2
import numpy as np
from pathlib import Path


# Chemins du projet
ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "data" / "test"
OUTPUT_DIR = ROOT / "results" / "contours"


# ==========================================
# 1. DETECTION OPTIMISEE DU DOCUMENT
# ==========================================

def detect_document_corners(image):

    # Conversion en niveaux de gris
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Amélioration du contraste
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Réduction du bruit
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    enhanced_blur = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Plusieurs méthodes de détection des contours
    masks = [
        cv2.Canny(blurred, 30, 100),
        cv2.Canny(blurred, 20, 60),
        cv2.Canny(enhanced_blur, 30, 100),
        cv2.Canny(enhanced_blur, 50, 150)
    ]

    # Seuillage automatique d'Otsu
    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    masks.append(otsu)

    # Dimensions et surface de l'image
    height, width = image.shape[:2]
    image_area = height * width

    # Initialiser le meilleur quadrilatère
    best_corners = None
    best_area = 0

    # Tester toutes les méthodes
    for mask in masks:

        for size in [5, 7, 11]:

            kernel = np.ones((size, size), np.uint8)

            # Relier les contours discontinus
            closed = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=2
            )

            # Rechercher les contours
            contours, _ = cv2.findContours(
                closed,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE
            )

            # Trier les contours par surface
            contours = sorted(
                contours,
                key=cv2.contourArea,
                reverse=True
            )

            for contour in contours:

                area = cv2.contourArea(contour)

                # Éliminer les contours trop petits
                if area < image_area * 0.02:
                    continue

                # Éliminer les contours trop grands
                if area > image_area * 0.90:
                    continue

                # Calculer l'enveloppe convexe
                hull = cv2.convexHull(contour)

                for candidate in [contour, hull]:

                    perimeter = cv2.arcLength(
                        candidate, True
                    )

                    for epsilon in [
                        0.01, 0.02, 0.03, 0.04, 0.05
                    ]:

                        # Approximation polygonale
                        approx = cv2.approxPolyDP(
                            candidate,
                            epsilon * perimeter,
                            True
                        )

                        # Vérifier les quatre coins
                        if len(approx) != 4:
                            continue

                        if not cv2.isContourConvex(approx):
                            continue

                        corners = approx.reshape(4, 2)

                        # Calculer la surface du quadrilatère
                        quad_area = cv2.contourArea(approx)

                        if not (
                            image_area * 0.02
                            <= quad_area
                            <= image_area * 0.90
                        ):
                            continue

                        # Éviter les contours touchant
                        # les bordures de l'image
                        if (
                            np.any(corners[:, 0] <= 3)
                            or np.any(corners[:, 1] <= 3)
                            or np.any(corners[:, 0] >= width - 4)
                            or np.any(corners[:, 1] >= height - 4)
                        ):
                            continue

                        # Conserver le plus grand quadrilatère
                        if quad_area > best_area:
                            best_area = quad_area
                            best_corners = corners.copy()

    # Retourner le meilleur document détecté
    return best_corners


# ==========================================
# 2. VISUALISATION DES QUATRE COINS
# ==========================================

def draw_document_corners(image, corners):

    result = image.copy()

    points = corners.astype(np.int32).reshape(-1, 1, 2)

    # Dessiner les bordures en vert
    cv2.polylines(
        result,
        [points],
        True,
        (0, 255, 0),
        3
    )

    # Dessiner les quatre coins en rouge
    for x, y in corners:

        cv2.circle(
            result,
            (int(x), int(y)),
            8,
            (0, 0, 255),
            -1
        )

    return result


# ==========================================
# 3. TRAITEMENT DU DATASET
# ==========================================

def process_dataset():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

        # Détecter le meilleur quadrilatère
        corners = detect_document_corners(image)

        if corners is None:

            failed += 1
            print(f"[ECHEC] {path.name}")
            continue

        # Dessiner les quatre coins
        result = draw_document_corners(image, corners)

        # Sauvegarder le résultat
        saved = cv2.imwrite(
            str(OUTPUT_DIR / f"{path.stem}_corners.png"),
            result
        )

        if saved:
            success += 1
            print(f"[OK] {path.name} : 4 coins")
        else:
            failed += 1
            print(f"[ERREUR] Sauvegarde : {path.name}")

    # Calculer le taux de détection
    total = len(images)
    rate = success / total * 100 if total else 0

    print("\nDetection terminee !")
    print(f"Documents detectes : {success}/{total}")
    print(f"Echecs : {failed}")
    print(f"Taux de detection : {rate:.2f} %")


# ==========================================
# 4. EXECUTION DU PROGRAMME
# ==========================================

if __name__ == "__main__":
    process_dataset()