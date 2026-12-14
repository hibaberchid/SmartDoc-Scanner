import cv2
from pathlib import Path

# Définir les chemins du projet
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "test"

# Créer le dossier de destination si nécessaire
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Rechercher toutes les vidéos AVI du dataset
videos = sorted(RAW_DIR.rglob("*.avi"))

print(f"Nombre de videos trouvees : {len(videos)}")

total_images = 0

# Parcourir les vidéos une par une
for video_id, video in enumerate(videos, start=1):

    # Ouvrir la vidéo avec OpenCV
    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        print(f"Impossible d'ouvrir : {video.name}")
        continue

    # Récupérer le nombre total de frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Extraire environ 10 images par vidéo
    interval = max(1, total_frames // 10)

    frame_index = 0
    saved = 0

    print(f"\nVideo : {video.name}")
    print(f"Nombre de frames : {total_frames}")

    while saved < 10:

        # Lire une image de la vidéo
        ret, frame = cap.read()

        if not ret:
            break

        # Sélectionner les images à intervalles réguliers
        if frame_index % interval == 0:

            filename = OUTPUT_DIR / (
                f"video_{video_id}_frame_{frame_index:05d}.jpg"
            )

            # Enregistrer l'image extraite
            if cv2.imwrite(str(filename), frame):
                saved += 1
                total_images += 1

        frame_index += 1

    # Libérer les ressources de la vidéo
    cap.release()

    print(f"Images extraites : {saved}")

print("\nExtraction terminee !")
print(f"Total des images : {total_images}")