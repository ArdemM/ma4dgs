# ma4dgs

4D Gaussian Splatting für dynamische Multi-View-Szenen. Eigene Implementierung der Methode aus dem Paper *FreeTimeGS* auf Basis von [gsplat](https://github.com/nerfstudio-project/gsplat) 1.6.0.

gsplat bleibt unverändert als Bibliothek in `~/masterarbeit/gsplat`; eigener Code liegt nur hier.

## Hinweise zur Herkunft

Alles, was von anderen stammt und hier verwendet wird:

**Methoden (Paper)**
- **FreeTimeGS**: Y. Wang et al., *FreeTimeGS: Free Gaussian Primitives at Anytime and Anywhere for Dynamic Scene Reconstruction*, CVPR 2025 ([Projektseite](https://zju3dv.github.io/freetimegs/)). Umgesetzt sind die dort beschriebene 4D-Repräsentation, die Losses, die 4D-Regularisierung und die Relokation (`ma4dgs/`, `train.py`).
- **FreeTimeGS++** (2026): Zeitplan und Schwelle der Relokation sowie die Vererbung der Parameter (`train.py`, `ma4dgs/relocation.py`).
- **3D Gaussian Splatting**: B. Kerbl et al., SIGGRAPH 2023. Grundrepräsentation, Lernraten, PLY-Format.
- **3D Gaussian Splatting as Markov Chain Monte Carlo**: S. Kheradmand et al., NeurIPS 2024. Prinzip, „tote“ Gaußsche zu verschieben und Opazität und Größe aufzuteilen (`ma4dgs/relocation.py`).

**Code**
- **gsplat (Apache-2.0)**, [nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) 1.6.0:
  - `train.py` ist an `gsplat/examples/simple_trainer.py` angelehnt, der Lizenzhinweis steht im Dateikopf.
  - `ma4dgs/relocation.py` ist an `gsplat/strategy/ops.py` (`relocate`) angelehnt.
  - Die Render-Funktion in `scripts/view_4d.py` folgt im Aufbau `gsplat/examples/simple_viewer.py` (Bildgröße und Kamera aus nerfview `CameraState`).
  - Rasterisierer, SH-Auswertung und PLY-Export werden aus `gsplat` importiert, COLMAP-Parser und Hilfsfunktionen (`knn`, `rgb_to_sh`, `set_random_seed`, `transform_points`, `focus_point_fn`, `viewmatrix`) unverändert aus `gsplat/examples` (`datasets/`, `utils.py`).
  - `gsplat/examples/simple_trainer.py` wird für `scripts/diag_static_ref.py` unverändert als Referenz-3DGS ausgeführt (Strategien `default` und `mcmc`). Zur Auswertung lädt das Skript dessen Checkpoint mit dem COLMAP-Parser aus `gsplat/examples` und rendert mit `gsplat.rasterization`.
- **FreeTimeGsVanilla (AGPL-3.0)**, [OpsiClear-4DGS/FreeTimeGsVanilla](https://github.com/OpsiClear-4DGS/FreeTimeGsVanilla): nur als Referenz ausgeführt und gelesen (`scripts/run_vanilla_ref.sh`), kein Code übernommen. Das Datenlayout (`images/camXX/`, `points/`) folgt seinem Format, damit beide dieselben Daten lesen.
- **4DGS-Rekonstruktion von 4DAnyone (Apache-2.0)**, [ant-research/4DAnyone](https://github.com/ant-research/4DAnyone), Commit `9a3b3ca`, Ordner `fdanyone/reconstruction/`. Die Methode dort ist 4DGS nach Z. Yang et al., *Real-time Photorealistic Dynamic Scene Representation and Rendering with 4D Gaussian Splatting*, ICLR 2024. Nur gelesen, kein Code kopiert. Übernommen als Ansatz B, je ein Baustein pro Branch `ansatzB-*`. Auf diesem Branch:
  - Mehrere zufällige Bilder (Kamera, Zeitpunkt) pro Schritt mit gemitteltem Loss (`train.py:224–243`, `loader.py:8–22`, Batch 4). Eigene Umsetzung in `train.py` (`--batch-size`, `Runner.image_loss`).
  - Lernrate für μₜ (`settings.py`: `time_lr` 1,6e-4 s, konstant), umgerechnet auf normierte Zeit in `scripts/run_ansatzB1.sh`.
  - Kriterium für zeitlich unbrauchbare Gaußsche, Schwelle 0,05 und Begrenzung von μₜ (`densification.py:77–108` und `175`, `settings.py`). Eigene Umsetzung in `ma4dgs/model.py` (`temporally_useless`) und `ma4dgs/relocation.py`. Dort werden solche Gaußsche gelöscht, hier bei der Relokation verschoben (eigene Anpassung an das feste Budget).
  - Adam, das Elemente mit Gradient 0 nicht verändert (`optimizer.py:24–48`, `cuda/adam.cuh`). Der Kernel ist dort laut `docs/THIRD_PARTY_NOTICES.md` aus **EasyVolcap** angepasst (`easyvolcap/utils/src/fused_adam.cu`, Commit `9e5ef5e`, MIT, 3D Vision Group, Zhejiang University). Eigene Umsetzung in PyTorch in `ma4dgs/optim.py`.
- **BiRefNet (MIT)**, P. Zheng et al., *Bilateral Reference for High-Resolution Dichotomous Image Segmentation*, CAAI AIR 2024. Modell [`ZhengPeng7/BiRefNet`](https://huggingface.co/ZhengPeng7/BiRefNet), Revision `e2bf8e4` (dieselbe wie in 4DAnyone). `scripts/prepare_4danyone.py` lädt es über Hugging Face transformers (der Modellcode kommt per `trust_remote_code` aus dem Modell-Repository) und berechnet damit die Vordergrundmasken.
- **RAFT (BSD-3, torchvision)**, Z. Teed und J. Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020. `scripts/estimate_velocities.py` nutzt `torchvision.models.optical_flow.raft_large` mit den vortrainierten Gewichten `Raft_Large_Weights.DEFAULT` (C_T_SKHT_V2) für den 2D-Fluss zwischen aufeinanderfolgenden Frames; die Umrechnung in 3D-Geschwindigkeiten pro Punkt ist eigener Code.

**Werkzeuge und Bibliotheken**
- COLMAP (Kameraposen, Triangulation), ffmpeg (Frames aus Videos)
- Hugging Face transformers, timm, kornia, einops (nur zum Laden und Ausführen von BiRefNet)
- PyTorch, torchmetrics (PSNR, SSIM, LPIPS mit den Netzgewichten von R. Zhang et al., CVPR 2018), viser und nerfview (Viewer), tyro, OpenCV, imageio, scikit-learn, SciPy, pycolmap, NumPy, PyYAML, tqdm
- Farbskala „Turbo“ (A. Mikhailov, Google, 2019) für Diagnosebilder, über OpenCV (`COLORMAP_TURBO`) bzw. nerfview

**Methoden für generierte Ansichten** (`scripts/prepare_4danyone.py`)
- **Visual Hull / Space Carving**: A. Laurentini, *The Visual Hull Concept for Silhouette-Based Image Understanding*, IEEE TPAMI 1994. Eigene Umsetzung zur Initialisierung pro Frame. `scripts/diag_silhouettes.py` nutzt dieselbe Umsetzung, um die Silhouetten-Konsistenz zu prüfen (Hull aus allen Kameras außer einer). `scripts/diag_floaters.py` nutzt sie als Bezug für Floater (Abstand der Gaußschen vom Hull, Euklidische Distanztransformation aus SciPy `scipy.ndimage.distance_transform_edt`).
- **3D-Skelett aus 4DAnyone** (Skelett-Prior, `ma4dgs/skeleton.py`): Die Punkte (`conditioning/keypoints_3d.npy`) erzeugt 4DAnyone, hier werden sie nur gelesen. Dahinter stehen **GVHMR** (Z. Shen et al., *World-Grounded Human Motion Recovery via Gravity-View Coordinates*, SIGGRAPH Asia 2024), das aus dem Eingabevideo eine **SMPL-X**-Sequenz schätzt (G. Pavlakos et al., *Expressive Body Capture: 3D Hands, Face, and Body from a Single Image*, CVPR 2019), und ein Regressor von 4DAnyone auf die 70 Punkte des **Goliath**-Schemas (R. Khirodkar et al., *Sapiens2*, ICLR 2026). Die Liste der Knochen in `ma4dgs/skeleton.py` folgt den Verbindungen, die 4DAnyone für sein Goliath40-Skelett zeichnet (`fdanyone/skeleton/keypoints.py`), ohne Fingerglieder, plus Hals–Nase und Augen-Querverbindung. Geschwindigkeitsfeld, Konfidenz und Regularisierung sind eigene Erweiterung.

**Methoden und Modelle der Diagnose zur zeitlichen Konsistenz** (`scripts/diag_input_consistency.py`)
- **RAFT**: Z. Teed und J. Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow*, ECCV 2020. Implementierung und vortrainierte Gewichte `Raft_Large_Weights.DEFAULT` aus torchvision (BSD-3).
- **Vorwärts-Rückwärts-Prüfung** des Flusses (Schwelle 0,01·(|F|² + |B|²) + 0,5): N. Sundaram, T. Brox und K. Keutzer, *Dense Point Trajectories by GPU-Accelerated Large Displacement Optical Flow*, ECCV 2010.
- **Varianz des Laplace-Bilds als Schärfemaß**: J. L. Pech-Pacheco et al., *Diatom autofocusing in brightfield microscopy: a comparative study*, ICPR 2000.
- **Zeitliche Gruppierung zu je 4 Frames** im Video-VAE (4n+1 Frames → n+1 Latents) laut 4DAnyone-Paper, Anhang A (Basis Wan2.2). Hier nur als Annahme für die Auswertung nach f mod 4.
- **Quellvideo**: `conditioning/source.mkv` der 4DAnyone-Ausgabe, das Eingabevideo des Seilspringens (vermutlich der Pexels-Clip 2785536; Quelle und Lizenz noch nicht festgehalten). Umkodierung zum Vergleich mit libx264 über ffmpeg.

**Daten**
- **Neural3DV / DyNeRF**: T. Li et al., *Neural 3D Video Synthesis from Multi-view Video*, CVPR 2022 (Meta). Szene `flame_steak`.
- **4DAnyone** (AntResearch, Apache-2.0), Y. Jin, T. Xie et al., *4DAnyone: Create Anyone in 4D from a Casual Monocular Video*, arXiv 2608.20335, 2026, [ant-research/4DAnyone](https://github.com/ant-research/4DAnyone): erzeugt aus einem eigenen Video synchrone Ansichten mit Kameras (`cameras.json`, `videos/dense/`). Ausgeführt auf einem anderen Rechner; hier wird nur seine Ausgabe gelesen.

**KI-Unterstützung**
- Code und Dokumentation sind mit Unterstützung von KI entstanden (Claude Code, Anthropic). Commits mit KI-Beteiligung tragen die Zeile `Co-Authored-By: Claude`.

## Umgebung

```bash
source ~/masterarbeit/.venv/bin/activate
cd ~/masterarbeit/ma4dgs     # Python nie in ~/masterarbeit selbst starten
```

## Verzeichnisse

| Pfad | Inhalt |
|---|---|
| `train.py` | eigener FreeTimeGS-Trainer (Konfiguration: `python train.py --help`) |
| `ma4dgs/` | Datensatz (`data.py`), 4D-Repräsentation (`model.py`), Relokation (`relocation.py`), Skelett-Prior (`skeleton.py`) |
| `scripts/` | Datenvorbereitung, Lauf-Skripte |
| `~/masterarbeit/data/n3dv/raw/<szene>/` | Original-Videos Neural3DV (`camXX.mp4`, `poses_bounds.npy`) |
| `~/masterarbeit/data/n3dv/<szene>_<N>f/` | vorbereitete Szene (siehe unten) |
| `~/masterarbeit/data/4danyone/<name>/` | vorbereitete 4DAnyone-Ausgabe (siehe „4DAnyone-Ausgabe vorbereiten“) |
| `~/masterarbeit/results/` | Trainingsläufe (TensorBoard, Checkpoints) |
| `EXPERIMENTS.md` | Protokoll aller Läufe |

## Branches und Tags

Namensschema seit 2026-12-10: `<typ>/<problem>/<maßnahme>`. Typ `base/` ist die Grundlage, `experiment/` ein Versuch. Problem `fast-motion-blur` ist die Unschärfe bei schneller Bewegung, `ghost-copies` sind die zeitversetzten Kopien. Stände, die schon in `main` stecken, sind Tags. Versuche, die nicht übernommen wurden, sind Branches.

| Name | Art | Früherer Name | Inhalt | In `main` |
|---|---|---|---|---|
| `main` | Branch | – | aktueller Stand, festes μₜ als Standard von `run_4danyone.sh` | – |
| `base/trainer-and-4danyone-input` | Tag | Branch `4danyone-pipeline` | eigener Trainer, Auswertung, PLY-Export, Viewer, 4DAnyone-Pipeline | ja |
| `experiment/fast-motion-blur/optical-flow-speed` | Branch | Branch `fast-motion`, Tag `ansatz1-fast-motion` | Ansatz 1: Startgeschwindigkeit aus dem optischen Fluss, Umverteilung der Gaußschen | nein |
| `experiment/fast-motion-blur/skeleton-speed` | Tag | Branch `fast-motion-skeleton` | Ansatz 2: Geschwindigkeit aus dem 3D-Skelett, dazu Stufe 0 und Diagnosen | ja |
| `experiment/ghost-copies/no-time-drift` | Tag | Branch `ghost-1-duration-cap` | Gegenmaßnahme 1: Zeitpunkt μₜ jeder Gaußschen fest (die Obergrenze der Dauer half nicht) | ja |
| `experiment/ghost-copies/slow-time-drift` | Branch | Branch `ansatzB-1-time-lr` | Ansatz B1: kleinere Lernrate für μₜ | nein |
| `experiment/ghost-copies/several-images-per-step` | Branch | Branch `ansatzB-2-batch-time` | Ansatz B2: mehrere Bilder (Kamera, Frame) pro Schritt | nein |
| `experiment/ghost-copies/pause-unseen-gaussians` | Branch | Branch `ansatzB-3-zero-grad-adam` | Ansatz B3: Adam ändert Elemente mit Gradient 0 nicht | nein |
| `experiment/ghost-copies/recycle-invisible-gaussians` | Branch | Branch `ansatzB-4-temporal-prune` | Ansatz B4: zeitlich unbrauchbare Gaußsche verschieben | nein |

Commits und Hashes sind durch die Umbenennung unverändert. Dateien auf den Branches und in den Tags (README, `EXPERIMENTS.md`, Kommentare in Skripten) nennen noch die früheren Namen. Ergebnisse stehen in `EXPERIMENTS.md`.

## Training (eigener Trainer)

```bash
cd ~/masterarbeit/ma4dgs
bash scripts/run_proto.sh ~/masterarbeit/results/ftgs_proto_l1_kf1 \
    --data-dir ~/masterarbeit/data/n3dv/flame_steak_50f --keyframe-step 1
```

`run_proto.sh` ruft `train.py` auf und schreibt zusätzlich `run_info.txt` (Commit, Argumente, Wanduhrzeit, VRAM-Spitze laut `nvidia-smi`) und `vram.csv`.
Alle Bilder werden beim Start in den Hauptspeicher geladen (flame_steak, 50 Frames: 4 GB).
Testkamera ist `cam00` (`--test-cams`), ausgewertet werden alle Frames. Ergebnisse im Lauf-Ordner:

| Pfad | Inhalt |
|---|---|
| `stats/val_stepNNNNN.json` | Mittelwerte und PSNR/SSIM/LPIPS pro Frame |
| `stats/train_stepNNNNN.json` | Trainingszeit (ohne Evaluation), `torch`-Speicherspitze, Anzahl Gaußsche |
| `videos/test_cam00_stepN.mp4` | links GT, rechts Rendering, alle Frames |
| `videos/traj_stepN.mp4` | Kamerafahrt durch die Trainingskameras, Zeit läuft mit |
| `ckpts/ckpt_final.pt` | Parameter; nur auswerten mit `python train.py --ckpt <pfad> --result-dir <ordner>` |

Stand Schritt 4 (Machbarkeitsplan): feste Anzahl Gaußscher, Init aus den Punktwolken jedes `keyframe_step`-ten Frames (μₜ = Zeit des Frames, v = 0, s = 2 × Keyframe-Abstand), keine Relokation, keine 4D-Regularisierung.

## Neural3DV vorbereiten

```bash
# Download (ca. 1,2 GB pro Szene)
mkdir -p ~/masterarbeit/data/n3dv/raw && cd ~/masterarbeit/data/n3dv/raw
curl -L -O https://github.com/facebookresearch/Neural_3D_Video/releases/download/v1.0/flame_steak.zip
unzip flame_steak.zip

# Frames extrahieren (halbe Auflösung) + COLMAP auf Frame 0
cd ~/masterarbeit/ma4dgs
python scripts/prepare_n3dv.py \
    --src ~/masterarbeit/data/n3dv/raw/flame_steak \
    --out ~/masterarbeit/data/n3dv/flame_steak_50f \
    --num-frames 50 --downscale 2
```

Ergebnis:

```
flame_steak_50f/
  images/cam00/00000.png ... 00049.png   1352x1014, je Kamera ein Ordner
  sparse/0/                              COLMAP-Modell von Frame 0 (PINHOLE, Bildnamen camXX.png)
  frame0/                                nur Frame 0, direkt mit gsplat simple_trainer.py nutzbar
  colmap/                                Datenbank, Log, Eingabebilder; frames/NNNNN/sparse pro Frame
  points/                                Punktwolken pro Frame (triangulate_frames.py)
  poses_bounds.npy                       Original-LLFF-Posen (nur zum Vergleich)
  meta.json
```

Das Layout entspricht dem „flat“-Format, das auch FreeTimeGsVanilla liest (`--data-dir`, `--data-factor 1`).
`cam00` ist die Testkamera.

Punktwolke pro Frame (feste Posen aus `sparse/0`, SIFT + `colmap point_triangulator`, ca. 4 s pro Frame):

```bash
python scripts/triangulate_frames.py --scene ~/masterarbeit/data/n3dv/flame_steak_50f \
    --workers 8 --two-view-tracks
```

Das Ergebnis liegt in `points/points3d_frame000000.npy` und `points/colors_frame000000.npy` (`[M,3]` float32, Farben 0–255), wie FreeTimeGsVanilla es erwartet. Kennzahlen pro Frame stehen in `points/stats.json`.
Bei flame_steak sind es ca. 6700 Punkte pro Frame mit 0,55 px Reprojektionsfehler. `--two-view-tracks` behält auch Punkte, die nur zwei Kameras sehen, und verdoppelt damit etwa die Punktzahl.

Plausibilitätstest (statisch, Frame 0):

```bash
cd ~/masterarbeit/gsplat/examples
python simple_trainer.py mcmc --data_dir ~/masterarbeit/data/n3dv/flame_steak_50f/frame0 \
    --data_factor 1 --result_dir ~/masterarbeit/results/flame_steak_frame0 --max_steps 7000
```

## 4DAnyone-Ausgabe vorbereiten

Ausführliche Schritt-für-Schritt-Anleitung: `Anleitung_4DAnyone_zu_4DGS.md` im Workspace (Windows). Kurzform:

```bash
# einmalig: Pakete für BiRefNet
~/.local/bin/uv pip install --python ~/masterarbeit/.venv/bin/python transformers timm kornia einops

python scripts/prepare_4danyone.py --src /mnt/c/.../4DAnyone/<name> --out ~/masterarbeit/data/4danyone/<name>
bash scripts/run_4danyone.sh ~/masterarbeit/data/4danyone/<name> ~/masterarbeit/results/4danyone/<name>
python scripts/view_4d.py --ckpt ~/masterarbeit/results/4danyone/<name>/ckpts/ckpt_final.pt
```

`prepare_4danyone.py` schreibt dasselbe Layout wie `prepare_n3dv.py` und zusätzlich `masks/camXX/NNNNN.png`:
Frames (ffmpeg), Masken (BiRefNet), Punktwolke pro Frame als Visual Hull aus Masken und bekannten Kameras (statt SIFT-Triangulation), COLMAP-Modell direkt aus `cameras.json` (ohne COLMAP-Lauf).
Die Welt wird dabei von y-oben auf z-oben gedreht: Mit exakt +y als Oben-Richtung spiegelt `similarity_from_cameras` aus gsplat/examples die Szene, statt sie zu drehen.
Mit Masken lernt `train.py` nur den Vordergrund (`--background random|black|white`, `--lambda-mask`); `run_4danyone.sh` setzt das zusammen mit dem vollen Modell, `--test-cams` ohne Wert (alle Kameras trainieren) und `--traj-mode orbit`.

**Standard von `run_4danyone.sh` seit 2026-12-09:** festes μₜ und keine 4D-Regularisierung (`--lambda-reg 0 --no-learn-times`). Das ist die Konfiguration von `ghost1/nocapf`, dem besten 4D-Lauf auf dem Seilspringen (je ein Lauf, siehe `EXPERIMENTS.md` und Abschnitt „Gegenmaßnahme 1“ unten). Bis einschließlich Commit `5f5de47` waren μₜ lernbar und die Regularisierung 1e-2; diesen alten Standard gibt `--lambda-reg 1e-2 --learn-times` zurück (spätere Argumente überschreiben frühere). `run_stage0.sh` und `run_ghost1.sh` übergeben ihn ausdrücklich, damit ihre Läufe reproduzierbar bleiben.

### Skelett-Prior (eigene Erweiterung, Tag `experiment/fast-motion-blur/skeleton-speed`)

4DAnyone rendert seine Skelett-Videos aus 3D-Punkten (`keypoints_3d.npy`), die es in einem versteckten Arbeitsordner neben der Ausgabe ablegt: `.<clip>.scratch-XXXXXXXX/conditioning/`. Er wird normalerweise am Ende gelöscht und bleibt nur stehen, wenn das Aufräumen scheitert. Liegt dieser `conditioning/`-Ordner in der 4DAnyone-Ausgabe (`--src`), übernimmt `prepare_4danyone.py` die Punkte nach `skeleton/` (Schritt 5; mit `--skip-frames --skip-masks --skip-hull` auch nachträglich).
`train.py --init-velocity skeleton` startet jede Gaußsche mit der Skelett-Geschwindigkeit an ihrer Position, `--lambda-skel` zieht die gelernte Geschwindigkeit während des ganzen Trainings dorthin (Abweichung in cm pro Frame, gewichtet mit der Nähe zum Skelett). `scripts/diag_skeleton.py <result_dir> ...` vergleicht gelernte und Skelett-Geschwindigkeit und zeigt PSNR/LPIPS getrennt nach ruhiger Phase und Sprung.

### Diagnosen zur schnellen Bewegung (Stufe 0)

- `train.py --frame-start 45 --num-frames 31` trainiert nur ein Zeitfenster. Die Zeit bleibt auf die ganze Sequenz normiert, Lernraten, Dauern und Geschwindigkeiten bedeuten also dasselbe wie im vollen Lauf. Die Auswertung schreibt die Frame-Nummern der Sequenz. Der Viewer (`scripts/view_4d.py`) rechnet die Zeit seit 2026-12-09 genauso (gemeinsame Funktion `ma4dgs.data.time_window`) und zeigt am Regler die Frame-Nummern der Sequenz, bei diesem Beispiel also 45–75. Vorher war die Zeit bei Fensterläufen falsch: Am Rand des Fensters war das Bild fast leer.
- `--max-duration-frames 0.4 --no-learn-times` erzwingt einen Pro-Frame-Modus: Die Dauer wird nach jedem Schritt auf 0,4 Frames begrenzt, μₜ bleibt am Frame der Initialisierung.
- `scripts/run_stage0.sh` startet alle Läufe von Stufe 0 (Seeds, Zeitfenster, Pro-Frame-Modus) nach `~/masterarbeit/results/4danyone/st0/`.
- `scripts/diag_input_consistency.py` misst die zeitliche Konsistenz der Eingabevideos (Warp-Residuum mit RAFT-Fluss, Schärfe, Farbe pro Frame) und vergleicht mit dem echten Quellvideo (`conditioning/source.mkv`).
- `scripts/eval_person.py <result_dir> ...` misst PSNR und Fehler nur im Personenbereich der Testkameras (Maske um 5 px erweitert), weil der Vollbild-PSNR durch den schwarzen Hintergrund etwa 8–9 dB zu hoch liegt.

### Diagnose Grundschärfe: Daten oder Trainer?

- `scripts/diag_static_ref.py prepare` schreibt einen Frame einer 4DAnyone-Szene als gewöhnliche COLMAP-Szene mit schwarz hinterlegten Bildern, die gsplat `simple_trainer.py` unverändert trainiert. `eval` vergleicht danach den Personenbereich-PSNR von Trainings- und Testkameras für den gsplat-Checkpoint und optional einen statischen Lauf des eigenen Trainers. `consistent` rendert den gsplat-Checkpoint aus allen Kameras als Datensatz mit exakt passenden Ansichten (Kontrolle mit gleicher Kameraanordnung). `compare --region` stellt statische Läufe auf verschiedenen Datensätzen mit demselben Personenbereich gegenüber und schreibt beschriftete Bildausschnitte.
- `scripts/diag_silhouettes.py <szene> --frames 10 60 --res 128 256 512` prüft ohne Training, ob Posen und Masken der Kameras zusammenpassen: Für jede Kamera wird der Visual Hull aus allen anderen berechnet und mit ihrer Maske verglichen (Deckung, Saumbreite in Pixeln, bester Bildversatz). Mehrere `--res` trennen Diskretisierung von echter Inkonsistenz.

### Floater-Diagnose

`scripts/diag_floaters.py <result_dir> ... --frames 10 60 --out <ordner>` misst ohne Training, wie viel Deckung eines Modells nicht zur Person gehört und woher sie kommt. Bezug ist der Visual Hull des Frames aus allen Masken, großzügig gerechnet (Masken um 3 px erweitert, 2 Kameras dürfen widersprechen). Pro Lauf und Frame:
- 3D: Abstand jeder aktiven Gaußschen vom Hull in cm, Anteil der effektiven Opazität je Abstandsklasse, Kennwerte je Klasse (Dauer, |v|, |t − μₜ|, Opazität, Größe).
- Bild: Renderings aus allen Kameras und aus 80 Zwischenansichten (Azimut zwischen den Kameras, Höhe zwischen den Ringen). Gemessen werden der sichtbare Anteil von Gaußschen außerhalb des Hulls (komponiert, also mit Verdeckung), die Deckung außerhalb der projizierten Hull-Silhouette bzw. der Maske, halbtransparente Pixel und die Tiefenstreuung pro Pixel.
- Zeit (nur 4D-Läufe mit `skeleton/`): Anteil der sichtbaren Deckung von Gaußschen mit |t − μₜ| > 1 bzw. 3 Frames und deren Fehlplatzierung |(v_Skelett − v)·(t − μₜ)| gegenüber dem Skelett (`ma4dgs/skeleton.py`).

Ausgabe: `summary.md`, `results.json` und Bildraster unter `bilder/` (RGB, Floater rot markiert, Tiefenstreuung, bei echten Kameras die Vorlage).

### Gegenmaßnahme 1: Obergrenze der Dauer und festes μₜ (Tag `experiment/ghost-copies/no-time-drift`)

`scripts/run_ghost1.sh` trainiert Varianten von `st0/noreg_s42` (Seilspringen, Test cam19 + cam40, ohne 4D-Regularisierung):
- `--max-duration-frames` 0,4 / 0,7 / 1,0 / 1,5 / 3,0 bzw. ohne Obergrenze,
- jeweils mit lernbarem μₜ oder mit festem μₜ (`--no-learn-times`).

Danach wertet es alle fertigen Läufe mit `eval_person.py` (Frames 0–120) und `diag_floaters.py` (Frames 10, 60, 85, 110) aus. Fertige Läufe werden übersprungen.

Ergebnis (je ein Lauf, Details in `EXPERIMENTS.md`):
- **Festes μₜ:** Die zeitversetzten Kopien beim Springen verschwinden, mit und ohne Obergrenze (Gesamt-PSNR 26,5–26,65 dB gegenüber 25,23 dB).
- **Nur Obergrenze, μₜ lernbar:** Das Ergebnis ist schlechter als ohne Obergrenze.

### Ansatz B, Baustein 2: mehrere Zeitpunkte pro Schritt (Branch `ansatzB-2-batch-time`)

`--batch-size B` rendert pro Schritt B zufällige Bilder (Kamera, Frame) ohne Zurücklegen, also meist von verschiedenen Zeitpunkten. Der Loss wird gemittelt, die Lernraten bleiben unverändert, wie bei 4DAnyone (dort B = 4).
- Jedes Bild wird einzeln gerendert und zurückgerechnet (`Runner.image_loss`). Die Gradienten summieren sich zum Gradienten des Mittels.
- Mit B = 1 verhält sich der Trainer wie bisher.

`scripts/run_ansatzB2.sh` trainiert zwei Läufe:
- `b4`: B = 4, 30.000 Schritte
- `b1x4`: Kontrolle mit B = 1 und 120.000 Schritten, also gleich vielen Bildern. Die Zeitpläne für Relokation und SH-Grad sind pro Bild wie bei `b4`.

Ergebnis (je ein Lauf, Details in `EXPERIMENTS.md`). Vergleich: `noreg_s42` 25,23 dB / LPIPS 0,109, Sprungphase 17,27 dB; festes μₜ (`nocapf`) 26,65 / 0,078, Sprungphase 19,16 dB.
- `b4` erreicht 26,08 / 0,090, in der Sprungphase 18,12 dB. Das ist besser als noreg, aber schlechter als festes μₜ, und braucht etwa die 3-fache Rechenzeit (25 statt 8,5 min). Im Bild sind die Kopien schwächer, aber noch vorhanden.
- `b1x4` sieht gleich viele Bilder, aber eins pro Schritt: 25,37 / 0,104, Sprungphase 17,52 dB. Das ist kaum besser als noreg. Mehr Bilder allein (69 statt 5,4 Besuche pro Bild bei 4DAnyone) erklären den Unterschied also nicht.
- Vorbehalt: In `b1x4` macht μₜ 120.000 statt 30.000 Adam-Schritte. Der Vergleich trennt also nicht, ob `b4` wegen des Mittelns über 4 Bilder besser ist oder weil μₜ weniger Schritte macht.
### Ansatz B, Baustein 1: kleinere Lernrate für μₜ (Branch `ansatzB-1-time-lr`)

Der Wert stammt aus der 4DGS-Rekonstruktion von 4DAnyone: `time_lr` 1,6e-4 s pro Schritt, konstant.
- Unsere Zeit ist normiert, 120 Frame-Abstände entsprechen 1. Bei 25 fps sind das 3,3e-5 statt bisher 1e-3.
- Neuer Code ist nicht nötig, `--times-lr` gibt es schon.

`scripts/run_ansatzB1.sh` trainiert zwei Varianten von `st0/noreg_s42`: `tlr33` (3,3e-5) und `tlr1e4` (1e-4). Ausgewertet wird zusammen mit den anderen Bausteinen über `results/4danyone/ansatzB/run_all.sh`, das außerhalb des Repos liegt.

Ergebnis (je ein Lauf, Details in `EXPERIMENTS.md`). Vergleich: `noreg_s42` 25,23 dB / LPIPS 0,109, festes μₜ (`nocapf`) 26,65 / 0,078.
- `tlr33` erreicht 26,63 / 0,078, `tlr1e4` 26,56 / 0,081. In der Sprungphase (Person, Frames 50–70) kommen beide auf 19,14 bzw. 19,09 dB (nocapf 19,16, noreg 17,27).
- Floater liegen bei höchstens 0,14 %, das Bild zeigt keine zeitversetzten Kopien.
- Mit der Lernrate von 4DAnyone bleibt μₜ praktisch fest. Das stützt den Befund aus Gegenmaßnahme 1: Bei 1e-3 wandert μₜ, und daraus entstehen die Kopien. Gegenüber festem μₜ bringt die kleine Lernrate keinen Gewinn.
### Ansatz B, Baustein 4: zeitlich unbrauchbare Gaußsche (Branch `ansatzB-4-temporal-prune`)

`--reloc-temporal S` erweitert die Relokation (`ma4dgs/model.py`: `temporally_useless`, `ma4dgs/relocation.py`):
- Zusätzlich gelten Gaußsche als tot, deren σ(t) am trainierten Frame vor und nach μₜ jeweils unter S liegt oder deren σ(t) · Opazität dort jeweils unter 1e-4 liegt.
- Danach wird μₜ auf [erster Frame − 1, letzter Frame + 1] begrenzt.

Kriterium und Schwelle 0,05 stammen aus 4DAnyone (`densification.py`). Dort werden solche Gaußsche gelöscht. Hier werden sie wegen des festen Budgets verschoben.

`scripts/run_ansatzB4.sh` trainiert zwei Läufe:
- `tprune`: S = 0,05
- `tprune_cull`: zusätzlich `--temporal-cull 0.05` wie bei 4DAnyone

Ergebnis (je ein Lauf, Details in `EXPERIMENTS.md`). Vergleich: `noreg_s42` 25,23 dB / LPIPS 0,109.
- `tprune` erreicht 25,17 / 0,109, `tprune_cull` 25,25 / 0,109. Das ist kein Unterschied zu noreg, die Kopien im Bild bleiben unverändert.
- Grund: Das Kriterium trifft pro Relokation nur etwa 200 Gaußsche. Die zeitversetzten Kopien sind nicht zeitlich unbrauchbar: Sie haben an trainierten Frames Gewicht, nur am falschen Ort.
- Bei 4DAnyone räumt das Kriterium nach der Densifizierung auf. Die gibt es bei uns nicht.
### Ansatz B, Baustein 3: Adam ohne Änderung bei Gradient 0 (Branch `ansatzB-3-zero-grad-adam`)

`--zero-grad-adam` ersetzt `torch.optim.Adam` durch `ZeroGradFrozenAdam` aus `ma4dgs/optim.py`. Elemente mit Gradient genau 0 behalten Wert und Momente. Gaußsche, die zeitlich ausgeblendet oder nicht im Bild sind, werden dadurch nicht von alten Momenten weitergeschoben.
- Die Semantik stammt aus 4DAnyone, die Umsetzung in PyTorch ist eigene Arbeit.
- Ohne Nullgradienten rechnet es numerisch wie `torch.optim.Adam`. Geprüft: Abweichung 2e-7 nach 50 Schritten.

`scripts/run_ansatzB3.sh` trainiert den Lauf `zadam`.

Ergebnis (je ein Lauf, Details in `EXPERIMENTS.md`). Vergleich: `noreg_s42` 25,23 dB / LPIPS 0,109, festes μₜ (`nocapf`) 26,65 / 0,078.
- `zadam` erreicht 26,33 / 0,099, in der Sprungphase (Person, Frames 50–70) 18,57 dB (noreg 17,27, nocapf 19,16).
- Floater liegen bei 0,14–0,25 % statt 1,4–2,9 %, im Ganzkörperbild sind keine deutlichen Kopien zu sehen. Das Bild ist aber gleichmäßig weicher als mit festem μₜ, und im Kopfausschnitt (Frame 60) bleibt eine schwache Doppelkontur am Profil.
- Nebeneffekt: Pro Relokation werden nur etwa 160 statt 2.600 Gaußsche verschoben, und die mittlere Opazität ist niedriger (0,20 statt 0,29). Vermutung, nicht geprüft: Ohne Gradient sinkt die Opazität ungenutzter Gaußscher nicht mehr. Sie gelten dann seltener als tot und bleiben halbtransparent im Modell.
- Kosten: Laufzeit +84 % (16 statt 8,5 min), torch-Speicher 1,5 statt 1,0 GB.

## Referenz: FreeTimeGsVanilla

[FreeTimeGsVanilla](https://github.com/OpsiClear-4DGS/FreeTimeGsVanilla) (AGPL-3.0) dient nur als Referenz, die ausgeführt und gelesen wird. **Von dort wird kein Code übernommen.**
Das Repo liegt außerhalb dieses Repositorys in `~/masterarbeit/refs/FreeTimeGsVanilla` (getestet mit Commit `42e2f9b`) und hat eine eigene `.venv` mit torch 2.10+cu128 und gsplat 1.5.3.

Installation (`uv sync --locked` scheitert, weil uv torch-scatter isoliert gegen ein torch mit CUDA 13 baut):

```bash
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH TORCH_CUDA_ARCH_LIST=8.9
cd ~/masterarbeit/refs/FreeTimeGsVanilla
uv venv --python 3.12 --managed-python .venv && source .venv/bin/activate   # managed: bringt Python.h mit
uv export --locked --no-hashes --no-emit-project > /tmp/req.txt
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install setuptools wheel ninja numpy==1.26.4
grep -vE '^(torch|torchvision|nvidia-|triton)==' /tmp/req.txt > /tmp/req2.txt
uv pip install --no-build-isolation -r /tmp/req2.txt                         # ca. 7 min
```

Lauf (Combiner, dann Training mit cam00 als einziger Testkamera, Auswertung aller Frames, VRAM-Protokoll):

```bash
cd ~/masterarbeit/ma4dgs
bash scripts/run_vanilla_ref.sh ~/masterarbeit/data/n3dv/flame_steak_50f \
    ~/masterarbeit/results/vanilla_flame_steak_50f_kf5 30000 5
```

Wichtige Standardwerte von Vanilla, die das Skript überschreibt: `test_every=8` (Kameras 0, 8, 16) und `eval_sample_every=60` (bei 50 Frames würde nur Frame 0 ausgewertet).
