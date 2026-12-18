# FaceSort

Local GPU face tagging for Windows. Point it at a huge photo folder, and it finds every face, groups the faces by person, lets you name and fix the groups, then builds one folder per person. Everything runs on your PC, fully offline.

- **Face models:** InsightFace `buffalo_l` (SCRFD detector + ArcFace recogniser), run with ONNX Runtime. Downloaded once (~280 MB) on first use.
- **GPU:** NVIDIA through CUDA, AMD or Intel through DirectML, CPU as a fallback.
- **Person folders:** NTFS hard links by default, so no extra disk space is used and your originals are never moved or changed. Copies are used automatically when the output folder is on another drive.

> InsightFace's pretrained models are licensed for non-commercial use. FaceSort is for personal use.

## Install (Windows 10/11)

1. Install any recent 64-bit [Python](https://www.python.org/downloads/windows/), including 3.15. The GPU runtime only supports Python 3.11 to 3.14 so far, so on newer versions `setup.bat` downloads a private Python 3.13 for FaceSort with the `uv` tool (kept in uv's own folder under %APPDATA%). Your Python install is not changed.
2. NVIDIA users: keep your GeForce driver up to date. CUDA and cuDNN come from pip; no separate CUDA install is needed.
3. Download or clone this repository, then double-click **`setup.bat`**. It creates a `.venv` folder and picks the CUDA or DirectML runtime for your PC.
4. Double-click **`FaceSort.bat`** to start the app.

## Using it

1. **New scan:** choose your photo folder and an output folder, check the GPU in "Run on", and press **Start scan**. You can pause, close the app, and resume later; only new or changed photos are processed on the next scan.
2. **People:** name the biggest groups first. Use **Merge** when the app suggests two groups are the same person, right-click a wrong face and choose **Not this person**, or select faces and **Split into new**.
3. **Review queue:** faces the app wasn't sure about. Select some and assign them to a person.
4. **Create person folders:** builds `Name\`, `Unnamed_012\` and `_No_Face\` folders in the output folder. Running it again only adds what's new.

### Find one person

Use **Find a person** to pull every photo of one person into a folder:

1. Drop in 4 or 5 photos of them (different ages and angles work best), or pick someone already named in People. In a group photo, click the right face.
2. Press **Search**. Photos already scanned are checked in seconds; new photos are scanned on the GPU.
3. Answer **Him / Not him** (or press Y / N) on the possible matches; each answer re-sorts the rest. Then **Export**, optionally into year subfolders.

### Duplicates

**Duplicates** finds photos you have more than once:

- **Exact copies:** identical files.
- **Near duplicates** (recommended): the same photo re-saved, resized, rotated or lightly edited.
- **Similar shots:** bursts and retakes of the same moment. Uses the GPU and downloads a ~90 MB model on first use.

FaceSort suggests the best copy to keep (largest, sharpest, original name). Untick or tick Keep, then send the extras to the Recycle Bin or move them to a folder. Nothing is ever deleted permanently, and moves can be undone.

Settings has **Re-group faces** (after changing match strictness) and **Delete all face data** for a library.

## Command line

```
.venv\Scripts\activate
python -m facesort devices                      # list GPU options
python -m facesort scan "D:\Photos" --device cuda
python -m facesort people "D:\Photos"
python -m facesort find "D:\Photos" --ref joe1.jpg joe2.jpg joe3.jpg --name "Grandpa Joe" --out "D:\Photos Sorted\Grandpa Joe"
python -m facesort export "D:\Photos" "D:\Photos Sorted" --mode hardlink
python -m facesort dupes "D:\Photos" --level near    # list duplicates; add --recycle or --move-to DIR (try --dry-run)
python -m facesort --demo                       # open the app on fake data
```

## Where data lives

`%LOCALAPPDATA%\FaceSort\` holds the models, and one folder per photo library with its database (`facesort.db`) and thumbnail cache. Face fingerprints never leave your PC. Deleting that folder removes everything FaceSort learned.

## Development

```
pip install -r requirements.txt onnxruntime -r requirements-dev.txt
set QT_QPA_PLATFORM=offscreen
python -m pytest -q tests
```

Layout: `facesort/library.py` is the API the UI uses; `facesort/engine/` holds detection, fingerprints, grouping and export; `facesort/ui/` is the PySide6 app; `facesort/db.py` is the SQLite store.

Tested so far on Linux CPU with sample photos (50 tests). The CUDA and DirectML paths and real HEIC/RAW camera files still need a first run on a Windows PC.
