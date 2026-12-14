import cv2
import csv
from pathlib import Path

from src.pipeline import run_pipeline


# Définir les chemins du projet
ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "data" / "test"
OUTPUT_DIR = ROOT / "results" / "pipeline"


# Fonction principale
def main():

    # Créer le dossier des résultats
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Récupérer les images du dataset
    images = sorted(INPUT_DIR.glob("*.jpg"))

    success = 0
    failed = 0
    total_time = 0
    statistics = []

    print("=" * 55)
    print("DOCUMENT PERSPECTIVE CORRECTION")
    print("=" * 55)

    print(f"\nNombre d'images : {len(images)}\n")

    # Parcourir toutes les images
    for path in images:

        image = cv2.imread(str(path))

        if image is None:
            failed += 1

            statistics.append([
                path.name, "ECHEC_LECTURE", 0, 0
            ])

            continue

        try:

            # Exécuter le pipeline complet
            results = run_pipeline(image)

            duration = results["execution_time"]
            total_time += duration

            # Vérifier si le document a été corrigé
            if results["success"]:

                # Créer un dossier pour chaque image
                folder = OUTPUT_DIR / path.stem
                folder.mkdir(exist_ok=True)

                # Sauvegarder toutes les étapes
                outputs = {
                    "01_original.jpg": results["original"],
                    "02_gray.png": results["gray"],
                    "03_blurred.png": results["blurred"],
                    "04_canny.png": results["edges"],
                    "05_hough.png": results["hough"],
                    "06_corners.png": results["contour_image"],
                    "07_corrected.png": results["corrected"],
                    "08_scanned.png": results["enhanced"]
                }

                for filename, output in outputs.items():

                    saved = cv2.imwrite(
                        str(folder / filename),
                        output
                    )

                    if not saved:
                        raise IOError(
                            f"Sauvegarde impossible : {filename}"
                        )

                success += 1

                print(
                    f"[OK] {path.name} | "
                    f"{duration:.3f} secondes"
                )

                status = "OK"

            else:

                failed += 1
                status = "ECHEC_DETECTION"

                print(f"[ECHEC] {path.name}")

            # Enregistrer les statistiques
            statistics.append([
                path.name,
                status,
                results["line_count"],
                round(duration, 4)
            ])

        except Exception as error:

            failed += 1

            statistics.append([
                path.name, "ERREUR", 0, 0
            ])

            print(f"[ERREUR] {path.name} : {error}")

    # Calculer les performances
    total = len(images)

    rate = success / total * 100 if total else 0

    measured = sum(
        row[1] in ("OK", "ECHEC_DETECTION")
        for row in statistics
    )

    measured_time = sum(
        row[3] for row in statistics
        if row[1] in ("OK", "ECHEC_DETECTION")
    )

    average_time = (
        measured_time / measured if measured else 0
    )

    # Sauvegarder les statistiques dans un CSV
    with open(
        OUTPUT_DIR / "statistics.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image",
            "status",
            "hough_lines",
            "execution_time_seconds"
        ])

        writer.writerows(statistics)

    # Afficher le bilan final
    print("\n" + "=" * 55)
    print("RESULTATS DU PIPELINE")
    print("=" * 55)

    print(f"Images testees : {total}")
    print(f"Documents corriges : {success}")
    print(f"Echecs : {failed}")
    print(f"Taux de reussite : {rate:.2f} %")
    print(f"Temps moyen mesure : {average_time:.3f} s")
    print("Statistiques CSV sauvegardees !")


# Exécuter le programme
if __name__ == "__main__":
    main()