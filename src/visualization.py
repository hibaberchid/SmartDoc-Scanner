import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# Chemins du projet
ROOT = Path(__file__).resolve().parents[1]

EVALUATION_FILE = ROOT / "results/evaluation/evaluation.csv"
STATS_FILE = ROOT / "results/pipeline/statistics.csv"
OUTPUT_DIR = ROOT / "results/figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Charger les résultats de l'évaluation
with open(EVALUATION_FILE, encoding="utf-8") as file:
    evaluation = list(csv.DictReader(file))


# Charger les statistiques du pipeline
with open(STATS_FILE, encoding="utf-8") as file:
    statistics = list(csv.DictReader(file))


# Extraire les valeurs
ious = [float(row["iou"]) for row in evaluation]

errors = [
    float(row["corner_error_pixels"])
    if row["corner_error_pixels"] else np.nan
    for row in evaluation
]

times = [
    float(row["execution_time_seconds"]) * 1000
    for row in statistics
    if row["status"] in ("OK", "ECHEC_DETECTION")
]

indices = np.arange(1, len(ious) + 1)

plt.style.use("ggplot")


# ==========================================
# GRAPHIQUE 1 : COMPARAISON DES VERSIONS
# ==========================================

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Version initiale", "Version optimisee"],
    [76.67, 100],
    color=["#94a3b8", "#16a34a"]
)

plt.bar_label(bars, fmt="%.2f %%", padding=5)

plt.title("Comparaison des taux de detection")
plt.ylabel("Taux de detection (%)")
plt.ylim(0, 115)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_detection_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPHIQUE 2 : IOU PAR IMAGE
# ==========================================

plt.figure(figsize=(14, 6))

colors = [
    "#16a34a" if value >= 0.75 else "#ef4444"
    for value in ious
]

plt.bar(indices, ious, color=colors)

plt.axhline(
    0.75,
    color="orange",
    linestyle="--",
    label="Seuil IoU = 0.75"
)

plt.axhline(
    np.mean(ious),
    color="blue",
    linestyle="--",
    label=f"Moyenne = {np.mean(ious):.3f}"
)

plt.title("Precision geometrique par image")
plt.xlabel("Numero de l'image")
plt.ylabel("Intersection over Union")
plt.ylim(0, 1.10)
plt.xticks(indices)
plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_iou_per_image.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPHIQUE 3 : ERREUR DES COINS
# ==========================================

plt.figure(figsize=(14, 6))

plt.bar(indices, errors, color="#2563eb")

if np.any(np.isfinite(errors)):

    plt.axhline(
        np.nanmean(errors),
        color="red",
        linestyle="--",
        label=f"Moyenne = {np.nanmean(errors):.2f} px"
    )

    plt.legend()

plt.title("Erreur moyenne de localisation des coins")
plt.xlabel("Numero de l'image")
plt.ylabel("Erreur en pixels")
plt.xticks(indices)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_corner_error.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPHIQUE 4 : TEMPS DE TRAITEMENT
# ==========================================

plt.figure(figsize=(14, 6))

plt.plot(
    range(1, len(times) + 1),
    times,
    marker="o",
    color="#7c3aed"
)

plt.axhline(
    np.mean(times),
    color="red",
    linestyle="--",
    label=f"Moyenne = {np.mean(times):.2f} ms"
)

plt.title("Temps de traitement par image")
plt.xlabel("Numero de l'image")
plt.ylabel("Temps en millisecondes")
plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_processing_time.png",
    dpi=300
)

plt.close()


# ==========================================
# GRAPHIQUE 5 : QUALITE DE DETECTION
# ==========================================

excellent = sum(iou >= 0.90 for iou in ious)

good = sum(
    0.75 <= iou < 0.90 for iou in ious
)

medium = sum(
    0.50 <= iou < 0.75 for iou in ious
)

poor = sum(iou < 0.50 for iou in ious)

plt.figure(figsize=(8, 6))

plt.pie(
    [excellent, good, medium, poor],
    labels=[
        "Excellente",
        "Bonne",
        "Moyenne",
        "Insuffisante"
    ],
    colors=[
        "#16a34a",
        "#2563eb",
        "#f59e0b",
        "#ef4444"
    ],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Repartition de la qualite de detection")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_detection_quality.png",
    dpi=300
)

plt.close()


# ==========================================
# BILAN FINAL
# ==========================================

print("=" * 50)
print("BILAN FINAL DU PROJET")
print("=" * 50)

print(f"Images evaluees : {len(ious)}")
print(f"IoU moyen : {np.mean(ious):.4f}")
print(f"IoU minimum : {min(ious):.4f}")
print(f"IoU maximum : {max(ious):.4f}")

print(
    f"Erreur moyenne des coins : "
    f"{np.nanmean(errors):.2f} pixels"
)

print(
    f"Temps moyen : "
    f"{np.mean(times):.2f} ms"
)

print(
    f"Detections correctes (IoU >= 0.75) : "
    f"{(excellent + good) / len(ious) * 100:.2f} %"
)

print(f"\nExcellentes detections : {excellent}")
print(f"Bonnes detections : {good}")
print(f"Detections moyennes : {medium}")
print(f"Detections insuffisantes : {poor}")

print("\n5 graphiques generes avec succes !")
print("Dossier : results/figures")