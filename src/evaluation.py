import cv2
import numpy as np
import csv
import re
import xml.etree.ElementTree as ET

from pathlib import Path
from itertools import permutations

from corner_detection import detect_document_corners


# ==========================================
# 1. CHEMINS DU PROJET
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
TEST_DIR = ROOT / "data" / "test"
OUTPUT_DIR = ROOT / "results" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHARGEMENT DES ANNOTATIONS XML
# ==========================================

def load_annotations(xml_path):

    tree = ET.parse(xml_path)
    root = tree.getroot()

    annotations = {}

    # Parcourir les frames annotées
    for frame in root.findall(".//frame"):

        if frame.get("rejected") == "true":
            continue

        index = int(frame.get("index"))

        points = {}

        # Récupérer les coordonnées des coins
        for point in frame.findall("point"):

            name = point.get("name")

            points[name] = [
                float(point.get("x")),
                float(point.get("y"))
            ]

        # Ordonner les quatre coins
        names = ["tl", "tr", "br", "bl"]

        if all(name in points for name in names):

            annotations[index] = np.array(
                [points[name] for name in names],
                dtype=np.float32
            )

    return annotations


# ==========================================
# 3. CALCUL DE L'IOU
# ==========================================

def calculate_iou(predicted, ground_truth):

    # Construire les deux polygones convexes
    predicted = cv2.convexHull(
        predicted.astype(np.float32)
    )

    ground_truth = cv2.convexHull(
        ground_truth.astype(np.float32)
    )

    # Calculer les surfaces
    area_pred = cv2.contourArea(predicted)
    area_gt = cv2.contourArea(ground_truth)

    # Calculer la surface d'intersection
    intersection, _ = cv2.intersectConvexConvex(
        predicted,
        ground_truth
    )

    # Calculer la surface d'union
    union = area_pred + area_gt - intersection

    if union <= 0:
        return 0.0

    return float(np.clip(intersection / union, 0, 1))


# ==========================================
# 4. ERREUR MOYENNE DES QUATRE COINS
# ==========================================

def calculate_corner_error(predicted, ground_truth):

    errors = []

    # Tester les correspondances entre les coins
    for order in permutations(range(4)):

        ordered = predicted[list(order)]

        # Distance euclidienne entre chaque paire
        distances = np.linalg.norm(
            ordered - ground_truth,
            axis=1
        )

        errors.append(np.mean(distances))

    # Retourner la meilleure correspondance
    return float(min(errors))


# ==========================================
# 5. VISUALISATION DE L'EVALUATION
# ==========================================

def draw_comparison(image, predicted, ground_truth):

    result = image.copy()

    # Contour réel en vert
    cv2.polylines(
        result,
        [np.rint(ground_truth).astype(np.int32)],
        True,
        (0, 255, 0),
        4
    )

    # Contour détecté en bleu
    if predicted is not None:

        cv2.polylines(
            result,
            [predicted.astype(np.int32)],
            True,
            (255, 0, 0),
            3
        )

    return result


# ==========================================
# 6. EVALUATION DU DATASET
# ==========================================

def evaluate_dataset():

    # Utiliser le même ordre que extract_frames.py
    videos = sorted(RAW_DIR.rglob("*.avi"))

    xml_files = sorted(RAW_DIR.rglob("*.gt.xml"))

    annotation_map = {}

    # Associer chaque vidéo à son fichier XML
    for video_id, video in enumerate(videos, start=1):

        matches = [
            path for path in xml_files
            if path.name == f"{video.stem}.gt.xml"
        ]

        if len(matches) != 1:
            print(f"Annotation ambigue ou absente : {video.name}")
            continue

        annotation_map[video_id] = load_annotations(
            matches[0]
        )

        print(f"Video {video_id} : {video.name}")
        print(f"XML : {matches[0].name}")

    images = sorted(TEST_DIR.glob("*.jpg"))

    statistics = []

    print(f"\nImages disponibles : {len(images)}\n")

    for path in images:

        # Extraire les indices depuis le nom
        match = re.fullmatch(
            r"video_(\d+)_frame_(\d+)",
            path.stem
        )

        if not match:
            continue

        video_id = int(match.group(1))

        # Les annotations commencent à 1
        frame_id = int(match.group(2)) + 1

        annotations = annotation_map.get(video_id, {})

        ground_truth = annotations.get(frame_id)

        if ground_truth is None:
            print(f"[IGNOREE] {path.name} : annotation absente")
            continue

        # Charger l'image
        image = cv2.imread(str(path))

        if image is None:
            continue

        height, width = image.shape[:2]

        # Vérifier que les annotations sont dans l'image
        if (
            np.any(ground_truth[:, 0] < 0)
            or np.any(ground_truth[:, 1] < 0)
            or np.any(ground_truth[:, 0] >= width)
            or np.any(ground_truth[:, 1] >= height)
        ):
            print(f"[IGNOREE] {path.name} : coordonnees invalides")
            continue

        # Détecter les coins
        predicted = detect_document_corners(image)

        if predicted is None:

            iou = 0.0
            error = None

        else:

            predicted = predicted.astype(np.float32)

            # Calculer les métriques
            iou = calculate_iou(
                predicted,
                ground_truth
            )

            error = calculate_corner_error(
                predicted,
                ground_truth
            )

        # Visualiser les deux contours
        comparison = draw_comparison(
            image,
            predicted,
            ground_truth
        )

        cv2.imwrite(
            str(
                OUTPUT_DIR /
                f"{path.stem}_evaluation.png"
            ),
            comparison
        )

        statistics.append([
            path.name,
            round(iou, 4),
            round(error, 4) if error is not None else None
        ])

        error_text = (
            f"{error:.2f} px"
            if error is not None
            else "N/A"
        )

        print(
            f"[OK] {path.name} | "
            f"IoU : {iou:.4f} | "
            f"Erreur : {error_text}"
        )

    # Vérifier les résultats disponibles
    if not statistics:
        print("Aucune image evaluee.")
        return

    ious = [row[1] for row in statistics]

    errors = [
        row[2] for row in statistics
        if row[2] is not None
    ]

    # Calculer le taux de détections correctes
    accuracy = (
        sum(iou >= 0.75 for iou in ious)
        / len(ious) * 100
    )

    # Sauvegarder les statistiques
    with open(
        OUTPUT_DIR / "evaluation.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image",
            "iou",
            "corner_error_pixels"
        ])

        writer.writerows(statistics)

    # Afficher le bilan final
    print("\n" + "=" * 50)
    print("RESULTATS DE L'EVALUATION")
    print("=" * 50)

    print(f"Images evaluees : {len(statistics)}/{len(images)}")
    print(f"IoU moyen : {np.mean(ious):.4f}")
    print(f"IoU minimum : {min(ious):.4f}")
    print(f"IoU maximum : {max(ious):.4f}")

    if errors:
        print(f"Erreur moyenne des coins : {np.mean(errors):.2f} pixels")

    print(f"Detections avec IoU >= 0.75 : {accuracy:.2f} %")

    print("Resultats sauvegardes dans results/evaluation")


# ==========================================
# 7. EXECUTION DU PROGRAMME
# ==========================================

if __name__ == "__main__":
    evaluate_dataset()