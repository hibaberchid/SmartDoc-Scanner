import cv2
import numpy as np
import time

from .preprocessing import preprocess_image
from .feature_extraction import detect_hough_lines
from .corner_detection import detect_document_corners
from .corner_detection import draw_document_corners
from .perspective import correct_perspective


# Fonction principale du pipeline
def run_pipeline(image):

    # Vérifier que l'image est valide
    if image is None or image.size == 0:
        raise ValueError("Image invalide")

    # Démarrer le chronomètre
    start_time = time.perf_counter()

    # Phase 1 : prétraitement
    gray, blurred, edges = preprocess_image(image)

    # Phase 2 : transformée de Hough
    hough_image, lines, line_count = detect_hough_lines(
        image, edges
    )

    # Phase 2 : détection des quatre coins
    corners = detect_document_corners(image)

    # Initialiser les résultats
    results = {
        "original": image,
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "hough": hough_image,
        "line_count": line_count,
        "corners": corners,
        "contour_image": None,
        "corrected": None,
        "enhanced": None,
        "matrix": None,
        "success": False
    }

    # Vérifier si le document est détecté
    if corners is not None:

        # Dessiner les quatre coins
        contour_image = draw_document_corners(
            image, corners
        )

        # Phases 3 et 4 : transformation perspective
        corrected, matrix = correct_perspective(
            image, corners
        )

        # Convertir le document en niveaux de gris
        corrected_gray = cv2.cvtColor(
            corrected,
            cv2.COLOR_BGR2GRAY
        )

        # Améliorer la lisibilité du document
        enhanced = cv2.adaptiveThreshold(
            corrected_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            15,
            10
        )

        # Enregistrer les résultats
        results["contour_image"] = contour_image
        results["corrected"] = corrected
        results["enhanced"] = enhanced
        results["matrix"] = matrix
        results["success"] = True

    # Calculer le temps d'exécution
    results["execution_time"] = (
        time.perf_counter() - start_time
    )

    return results