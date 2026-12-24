"""
Galerie d'exemples du frontend : 1 image par classe, tiree du split TEST.

Regle deterministe, fixee AVANT de connaitre les predictions : pour chaque
classe (ordre alphabetique), une ligne de data/processed/test.csv tiree par
pandas.DataFrame.sample(n=1, random_state=42). La prediction du modele n'est
jamais consultee : une image mal classee reste dans la galerie.

Sorties (versionnees dans Git, environ 35 Ko au total) :
  - frontend/public/examples/<nom d'origine>.jpg : copie de l'image ;
  - frontend/src/examples.json : fichier, vraie classe, chemin d'origine, MD5.

Controle anti-fuite : le MD5 de chaque image choisie est compare a ceux de
train et val ; le script echoue si une image y figure.

    python src/data/make_gallery.py
"""

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")
OUT_IMAGES = Path("frontend/public/examples")
OUT_MANIFEST = Path("frontend/src/examples.json")
SEED = 42


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def pick_examples(test, seed=SEED):
    """1 ligne par classe du test, tiree avec une seed fixe."""
    rows = [
        test[test["label"] == label].sample(n=1, random_state=seed)
        for label in sorted(test["label"].unique())
    ]
    return pd.concat(rows, ignore_index=True)


def main():
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    other = pd.concat(
        [pd.read_csv(PROCESSED_DIR / f"{name}.csv") for name in ("train", "val")]
    )
    examples = pick_examples(test)

    other_md5 = set(other["path"].map(file_md5))
    other_paths = set(other["path"])
    OUT_IMAGES.mkdir(parents=True, exist_ok=True)
    for old in OUT_IMAGES.glob("*.jpg"):
        old.unlink()

    manifest = []
    for row in examples.itertuples():
        md5 = file_md5(row.path)
        if md5 in other_md5 or row.path in other_paths:
            raise RuntimeError(f"{row.path} figure aussi dans train ou val")
        name = Path(row.path).name
        shutil.copyfile(row.path, OUT_IMAGES / name)
        manifest.append(
            {
                "file": f"examples/{name}",
                "label": row.label,
                "source": row.path,
                "md5": md5,
            }
        )

    with open(OUT_MANIFEST, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    total = sum((OUT_IMAGES / Path(m["file"]).name).stat().st_size for m in manifest)
    print(
        f"[gallery] {len(manifest)} images du test -> {OUT_IMAGES} "
        f"({total} octets), manifeste {OUT_MANIFEST}"
    )


if __name__ == "__main__":
    main()
