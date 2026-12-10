#!/usr/bin/env python
"""
get_data.py  --  Capa 1 (Datos y Persistencia) · Equipo 3 · RNAP

Descarga de forma reproducible (SEED=42) los dos datasets open data del Equipo 3,
construye los splits sin data leakage, genera data/manifest.csv y se auto-verifica.

  Vision     : DermaMNIST (MedMNIST v2/v3, 64x64 RGB, 7 clases)
  Secuencias : MIT-BIH Arrhythmia (PhysioNet), latidos ECG de 187 muestras, 4 clases AAMI (N/S/V/F)

Uso:
    pip install -r requirements.txt
    python get_data.py                 # todo: descarga + splits + manifest + verify
    python get_data.py --official      # usa los splits oficiales de MedMNIST (sin re-split)
    python get_data.py --verify-only   # solo re-verifica lo que ya esta en /data
    python get_data.py --force         # rehace todo aunque ya exista

Salida (todo dentro de /data, <= 300 MB):
    data/images/dermamnist_64_splits.npz   x_/y_ {train,val,test}  (uint8 NHWC / int64)
    data/images/labels.json                id de clase -> nombre
    data/ecg/mitbih_beats_187.npz          x_/y_/rec_ {train,val,test} (float32 mV / int64 / int64)
    data/splits.json                       registros ECG por split + metadatos del split
    data/build_info.json                   metadatos de la construccion
    data/manifest.csv                      fuente, licencia, split, conteos, hashes, peso

Nota ECG: se usan 4 clases (N,S,V,F). La clase Q (marcapasos/desconocido) casi solo existe en
registros con marcapasos (102,104,107,217), que se excluyen; con split por paciente no es viable.
Durante la descarga se cachea cada registro en .cache_ecg/ (fuera de /data) y se borra al terminar.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning, module="wfdb")
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*pn_dir is deprecated.*")

# --------------------------------------------------------------------------- #
# Configuracion global
# --------------------------------------------------------------------------- #
SEED = 42
MAX_MB = 300

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
IMG_DIR = DATA / "images"
ECG_DIR = DATA / "ecg"
RAW_DIR = DATA / "_raw_tmp"          # se borra al terminar la descarga
MANIFEST = DATA / "manifest.csv"
SPLITS_JSON = DATA / "splits.json"
BUILD_INFO = DATA / "build_info.json"

# --- Imagenes (UD6-UD8) ---
IMG_SIZE = 64
IMG_FILE = IMG_DIR / f"dermamnist_{IMG_SIZE}_splits.npz"
LABELS_FILE = IMG_DIR / "labels.json"
IMG_FRACS = (0.70, 0.15, 0.15)       # solo se usa si se hace re-split estratificado

# --- ECG (UD9) ---
PN_DIR = "mitdb"
LEAD = "MLII"
PRE, POST = 90, 97                   # ventana de 187 muestras (360 Hz) alrededor del pico R
WIN = PRE + POST
ECG_FILE = ECG_DIR / f"mitbih_beats_{WIN}.npz"
ECG_CLASSES = ["N", "S", "V", "F"]    # Q se descarta (ver nota en el docstring)
MIN_PER_CLASS_EVAL = 30              # minimo de latidos por clase en val y test
MIN_PER_CLASS_TRAIN = 100            # minimo de latidos por clase en train
CACHE_DIR = ROOT / ".cache_ecg"      # cache temporal por registro (fuera de /data)

ALL_RECORDS = (
    list(range(100, 110)) + list(range(111, 120)) + list(range(121, 125))
    + [200, 201, 202, 203, 205] + list(range(207, 211)) + list(range(212, 216))
    + [217] + list(range(219, 224)) + [228] + list(range(230, 235))
)  # los 48 registros de MIT-BIH
PACED = {102, 104, 107, 217}         # registros con marcapasos: practica estandar excluirlos

# Mapeo AAMI (EC57) de anotaciones de latido de PhysioNet -> 4 clases
AAMI = {
    "N": 0, "L": 0, "R": 0, "e": 0, "j": 0,       # N: normal
    "A": 1, "a": 1, "J": 1, "S": 1,               # S: supraventricular
    "V": 2, "E": 2,                               # V: ventricular
    "F": 3,                                       # F: fusion
}  # clase Q ("/", "f", "Q") descartada a proposito

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def img_hashes(x: np.ndarray) -> list[str]:
    """Hash por imagen (para detectar duplicados exactos entre splits)."""
    return [hashlib.sha1(np.ascontiguousarray(im).tobytes()).hexdigest() for im in x]


def class_counts(y: np.ndarray, n_classes: int) -> list[int]:
    return np.bincount(y, minlength=n_classes).tolist()


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 ** 2)


def need(module: str, pip_name: str | None = None):
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"[ERROR] Falta '{module}'. Instala con: pip install {pip_name or module}")


# --------------------------------------------------------------------------- #
# 1) Imagenes: DermaMNIST
# --------------------------------------------------------------------------- #
def build_images(official: bool, force: bool) -> None:
    if IMG_FILE.exists() and not force:
        print(f"[imagenes] ya existe {IMG_FILE.name}; se omite (usa --force para rehacer)")
        return

    need("medmnist")
    need("sklearn", "scikit-learn")
    import medmnist
    from medmnist import INFO, DermaMNIST
    from sklearn.model_selection import train_test_split

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[imagenes] Descargando DermaMNIST {IMG_SIZE}x{IMG_SIZE} ...")
    DermaMNIST(split="train", download=True, size=IMG_SIZE, root=str(RAW_DIR))
    raw = np.load(RAW_DIR / f"dermamnist_{IMG_SIZE}.npz")
    sp = {
        s: (raw[f"{s}_images"], raw[f"{s}_labels"].reshape(-1).astype(np.int64))
        for s in SPLITS
    }
    print("[imagenes] splits oficiales: " + ", ".join(f"{s}={len(sp[s][1])}" for s in SPLITS))

    n_dup = 0
    if official:
        # Mantener splits oficiales; quitar de val/test lo que ya aparezca en un split previo.
        seen: set[str] = set()
        out = {}
        for s in SPLITS:
            x, y = sp[s]
            hs = img_hashes(x)
            keep = np.array([h not in seen for h in hs], dtype=bool)
            n_dup += int((~keep).sum())
            seen.update(hs)
            out[s] = (x[keep], y[keep])
        mode = "oficial_medmnist"
    else:
        # Re-split estratificado 70/15/15 sobre el pool completo (antes de cualquier augmentation).
        x = np.concatenate([sp[s][0] for s in SPLITS])
        y = np.concatenate([sp[s][1] for s in SPLITS])
        hs = img_hashes(x)
        _, first = np.unique(np.array(hs), return_index=True)   # duplicados exactos fuera
        keep = np.sort(first)
        n_dup = len(y) - len(keep)
        x, y = x[keep], y[keep]
        idx = np.arange(len(y))
        i_tr, i_tmp = train_test_split(
            idx, test_size=1 - IMG_FRACS[0], stratify=y, random_state=SEED)
        i_va, i_te = train_test_split(
            i_tmp, test_size=IMG_FRACS[2] / (IMG_FRACS[1] + IMG_FRACS[2]),
            stratify=y[i_tmp], random_state=SEED)
        out = {"train": (x[np.sort(i_tr)], y[np.sort(i_tr)]),
               "val": (x[np.sort(i_va)], y[np.sort(i_va)]),
               "test": (x[np.sort(i_te)], y[np.sort(i_te)])}
        mode = "re-split_estratificado_70_15_15"

    print(f"[imagenes] modo={mode} | duplicados exactos eliminados={n_dup}")
    np.savez_compressed(
        IMG_FILE,
        **{f"x_{s}": out[s][0] for s in SPLITS},
        **{f"y_{s}": out[s][1] for s in SPLITS},
    )
    info = INFO["dermamnist"]
    LABELS_FILE.write_text(json.dumps(info["label"], indent=2, ensure_ascii=False))

    _update_build_info("images", {
        "mode": mode,
        "duplicates_removed": n_dup,
        "license": info.get("license", "CC BY-NC 4.0"),
        "medmnist_version": getattr(medmnist, "__version__", "?"),
        "n_classes": len(info["label"]),
        "download_date": datetime.now().isoformat(timespec="seconds"),
    })
    shutil.rmtree(RAW_DIR, ignore_errors=True)


# --------------------------------------------------------------------------- #
# 2) ECG: MIT-BIH Arrhythmia (stream directo desde PhysioNet, sin guardar crudo)
# --------------------------------------------------------------------------- #
def _read_record(wfdb, rec: int):
    name = str(rec)
    hdr = wfdb.rdheader(name, pn_dir=PN_DIR)
    if LEAD not in hdr.sig_name:
        print(f"  - registro {rec}: sin canal {LEAD}, se omite")
        return None
    ch = hdr.sig_name.index(LEAD)
    sig = wfdb.rdrecord(name, pn_dir=PN_DIR, channels=[ch]).p_signal[:, 0]
    ann = wfdb.rdann(name, "atr", pn_dir=PN_DIR)

    xs, ys = [], []
    for s, sym in zip(ann.sample, ann.symbol):
        cls = AAMI.get(sym)
        if cls is None:
            continue
        a, b = int(s) - PRE, int(s) + POST
        if a < 0 or b > len(sig):
            continue
        beat = sig[a:b]
        if not np.isfinite(beat).all():
            continue
        xs.append(beat.astype(np.float32))
        ys.append(cls)
    if not xs:
        return None
    return np.stack(xs), np.array(ys, dtype=np.int64)


def _split_records(beats: dict[int, tuple[np.ndarray, np.ndarray]]):
    """Split por registro (paciente) ~70/15/15, determinista (semillas derivadas de SEED=42).
    Exige todas las clases con minimos de latidos en train, val y test."""
    recs = sorted(beats)
    n = len(recs)
    n_tr, n_va = round(0.70 * n), round(0.15 * n)
    k = len(ECG_CLASSES)
    per_rec = {r: np.bincount(beats[r][1], minlength=k) for r in recs}

    # Diagnostico: cuantos latidos y en cuantos registros vive cada clase
    totals = sum(per_rec.values())
    print("[ecg] latidos por clase (total):", dict(zip(ECG_CLASSES, totals.tolist())))
    for c, name in enumerate(ECG_CLASSES):
        where = [r for r in recs if per_rec[r][c] > 0]
        print(f"      clase {name}: presente en {len(where)} registros")
        if len(where) < 3 or totals[c] < MIN_PER_CLASS_TRAIN + 2 * MIN_PER_CLASS_EVAL:
            raise RuntimeError(
                f"La clase {name} tiene {int(totals[c])} latidos en {len(where)} registros "
                f"({where}); no se puede repartir entre train/val/test sin mezclar pacientes.")

    # Se evaluan todos los repartos candidatos (deterministas) y se elige el mejor:
    # el que maximiza el minimo de latidos por clase en val y test.
    best, best_score = None, -1
    for attempt in range(5000):
        perm = [int(r) for r in np.random.RandomState(SEED + attempt).permutation(recs)]
        groups = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
        cnt = {s: sum(per_rec[r] for r in groups[s]) for s in SPLITS}
        if not (cnt["train"] >= MIN_PER_CLASS_TRAIN).all():
            continue
        score = min(int(cnt["val"].min()), int(cnt["test"].min()))
        if score >= MIN_PER_CLASS_EVAL and score > best_score:   # empate: gana el primero
            best, best_score = (groups, attempt), score
    if best is None:
        raise RuntimeError(
            "No se encontro un split por registro que cumpla los minimos por clase "
            f"(train>={MIN_PER_CLASS_TRAIN}, val/test>={MIN_PER_CLASS_EVAL}). Copia la salida de arriba al equipo.")
    groups, attempt = best
    print(f"[ecg] split elegido (intento {attempt}); minimo por clase en val/test = {best_score}")
    return {k_: sorted(v) for k_, v in groups.items()}, attempt


def build_ecg(force: bool) -> None:
    if ECG_FILE.exists() and not force:
        print(f"[ecg] ya existe {ECG_FILE.name}; se omite (usa --force para rehacer)")
        return

    wfdb = need("wfdb")
    ECG_DIR.mkdir(parents=True, exist_ok=True)

    beats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if force:
        shutil.rmtree(CACHE_DIR, ignore_errors=True)
    CACHE_DIR.mkdir(exist_ok=True)
    print(f"[ecg] Leyendo MIT-BIH desde PhysioNet ({len(ALL_RECORDS) - len(PACED)} registros) ...")
    for rec in ALL_RECORDS:
        if rec in PACED:
            continue
        cache = CACHE_DIR / f"{rec}.npz"
        if cache.exists():                      # reintento tras un fallo: no re-descargar
            z = np.load(cache)
            if z["x"].shape[0] > 0:
                beats[rec] = (z["x"], z["y"])
            continue
        for attempt in range(3):
            try:
                out = _read_record(wfdb, rec)
                break
            except Exception as e:  # red inestable en PhysioNet
                print(f"  ! registro {rec}, intento {attempt + 1}/3 fallo: {e}")
                time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"No se pudo leer el registro {rec} tras 3 intentos")
        if out is None:
            np.savez(cache, x=np.zeros((0, WIN), np.float32), y=np.zeros(0, np.int64))
        else:
            np.savez(cache, x=out[0], y=out[1])
            beats[rec] = out
            print(f"  - registro {rec}: {len(out[1])} latidos")

    groups, attempt = _split_records(beats)
    arrays = {}
    for s in SPLITS:
        arrays[f"x_{s}"] = np.concatenate([beats[r][0] for r in groups[s]])
        arrays[f"y_{s}"] = np.concatenate([beats[r][1] for r in groups[s]])
        arrays[f"rec_{s}"] = np.concatenate(
            [np.full(len(beats[r][1]), r, dtype=np.int64) for r in groups[s]])
    np.savez_compressed(ECG_FILE, **arrays)

    SPLITS_JSON.write_text(json.dumps({
        "ecg_records": groups,
        "split_attempt": attempt,
        "excluded_paced_records": sorted(PACED),
        "criterion": "split por registro (paciente), ~70/15/15; sin normalizar: "
                     "los scalers se ajustan SOLO sobre train en la capa de modelos (UD9)",
    }, indent=2))

    _update_build_info("ecg", {
        "lead": LEAD, "window": WIN, "sampling_hz": 360,
        "classes": ECG_CLASSES,
        "license": "ODC-By 1.0",
        "wfdb_version": getattr(wfdb, "__version__", "?"),
        "download_date": datetime.now().isoformat(timespec="seconds"),
    })
    shutil.rmtree(CACHE_DIR, ignore_errors=True)   # el cache ya no hace falta


# --------------------------------------------------------------------------- #
# 3) Metadatos y manifest
# --------------------------------------------------------------------------- #
def _update_build_info(key: str, value: dict) -> None:
    DATA.mkdir(exist_ok=True)
    info = json.loads(BUILD_INFO.read_text()) if BUILD_INFO.exists() else {}
    info[key] = value
    BUILD_INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False))


def build_manifest() -> None:
    info = json.loads(BUILD_INFO.read_text()) if BUILD_INFO.exists() else {}
    labels = json.loads(LABELS_FILE.read_text()) if LABELS_FILE.exists() else {}
    rows = []
    stamp = datetime.now().isoformat(timespec="seconds")

    if IMG_FILE.exists():
        d = np.load(IMG_FILE)
        meta = info.get("images", {})
        digest, size = sha256_file(IMG_FILE), IMG_FILE.stat().st_size / 1024 ** 2
        for s in SPLITS:
            y = d[f"y_{s}"]
            dist = {labels.get(str(i), str(i)): c
                    for i, c in enumerate(class_counts(y, len(labels) or int(y.max()) + 1))}
            rows.append({
                "dataset_id": "dermamnist_64", "modalidad": "imagen",
                "fuente": "MedMNIST v2/v3 (DermaMNIST, derivado de HAM10000)",
                "url": "https://medmnist.com/ ; https://doi.org/10.1038/sdata.2018.161",
                "licencia": meta.get("license", "CC BY-NC 4.0"),
                "version": f"medmnist {meta.get('medmnist_version', '?')}",
                "formato_dato": f"{IMG_SIZE}x{IMG_SIZE} RGB uint8",
                "split": s, "n_muestras": len(y),
                "distribucion_por_clase": json.dumps(dist, ensure_ascii=False),
                "n_pacientes_o_registros": "n/d (MedMNIST no expone lesion_id)",
                "criterio_split": meta.get("mode", "?"),
                "duplicados_eliminados": meta.get("duplicates_removed", "?"),
                "seed": SEED, "archivo": str(IMG_FILE.relative_to(ROOT)),
                "sha256_archivo": digest, "tamano_MB": round(size, 2),
                "fecha_descarga": meta.get("download_date", stamp),
            })

    if ECG_FILE.exists():
        d = np.load(ECG_FILE)
        meta = info.get("ecg", {})
        splits = json.loads(SPLITS_JSON.read_text())["ecg_records"]
        digest, size = sha256_file(ECG_FILE), ECG_FILE.stat().st_size / 1024 ** 2
        for s in SPLITS:
            y = d[f"y_{s}"]
            dist = dict(zip(ECG_CLASSES, class_counts(y, len(ECG_CLASSES))))
            rows.append({
                "dataset_id": "mitbih_beats_187", "modalidad": "ecg",
                "fuente": "MIT-BIH Arrhythmia Database (PhysioNet)",
                "url": "https://physionet.org/content/mitdb/1.0.0/",
                "licencia": meta.get("license", "ODC-By 1.0"),
                "version": f"mitdb 1.0.0 / wfdb {meta.get('wfdb_version', '?')}",
                "formato_dato": f"{WIN} muestras @360Hz, canal {LEAD}, mV (sin normalizar)",
                "split": s, "n_muestras": len(y),
                "distribucion_por_clase": json.dumps(dist),
                "n_pacientes_o_registros": len(splits[s]),
                "criterio_split": "por registro/paciente (disjunto), sin marcapasos 102/104/107/217",
                "duplicados_eliminados": "n/a",
                "seed": SEED, "archivo": str(ECG_FILE.relative_to(ROOT)),
                "sha256_archivo": digest, "tamano_MB": round(size, 2),
                "fecha_descarga": meta.get("download_date", stamp),
            })

    if not rows:
        sys.exit("[ERROR] No hay datos en /data para construir el manifest")
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[manifest] {MANIFEST.relative_to(ROOT)} ({len(rows)} filas)")


# --------------------------------------------------------------------------- #
# 4) Verificacion: anti-leakage + peso
# --------------------------------------------------------------------------- #
def verify() -> None:
    print("\n=== VERIFICACION ===")
    info = json.loads(BUILD_INFO.read_text()) if BUILD_INFO.exists() else {}

    # --- Imagenes ---
    assert IMG_FILE.exists(), f"Falta {IMG_FILE}"
    d = np.load(IMG_FILE)
    hs = {s: set(img_hashes(d[f"x_{s}"])) for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = hs[a] & hs[b]
        assert not inter, f"LEAKAGE imagenes: {len(inter)} imagenes identicas en {a} y {b}"
    print("OK  imagenes: ningun hash de imagen aparece en dos splits")

    n_cls = max(int(d[f"y_{s}"].max()) for s in SPLITS) + 1
    props = {s: np.array(class_counts(d[f"y_{s}"], n_cls)) / len(d[f"y_{s}"]) for s in SPLITS}
    for s in SPLITS:
        assert (props[s] > 0).all(), f"El split {s} no tiene todas las clases"
    dev = max(np.abs(props[s] - props["train"]).max() for s in ("val", "test"))
    stratified = info.get("images", {}).get("mode", "").startswith("re-split")
    if stratified:
        assert dev < 0.03, f"Estratificacion dudosa: desviacion maxima {dev:.3f}"
    print(f"OK  imagenes: todas las clases en cada split | desviacion max. de proporcion vs train = {dev:.4f}"
          + ("" if stratified else "  (splits oficiales: solo informativo)"))
    for s in SPLITS:
        print(f"      {s:5s} n={len(d[f'y_{s}']):5d}  prop={np.round(props[s], 3).tolist()}")

    # --- ECG ---
    assert ECG_FILE.exists(), f"Falta {ECG_FILE}"
    e = np.load(ECG_FILE)
    recs = {s: set(np.unique(e[f"rec_{s}"]).tolist()) for s in SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = recs[a] & recs[b]
        assert not inter, f"LEAKAGE ECG: registros {sorted(inter)} en {a} y {b}"
    assert not (set().union(*recs.values()) & PACED), "Hay registros con marcapasos"
    for s in SPLITS:
        assert e[f"x_{s}"].shape[1] == WIN and np.isfinite(e[f"x_{s}"]).all()
        c = class_counts(e[f"y_{s}"], len(ECG_CLASSES))
        assert all(v > 0 for v in c), f"ECG {s} sin alguna clase: {c}"
        print(f"      ECG {s:5s} registros={len(recs[s]):2d} latidos={len(e[f'y_{s}']):6d} por_clase={dict(zip(ECG_CLASSES, c))}")
    print("OK  ECG: registros (pacientes) disjuntos entre train/val/test; sin marcapasos")
    print("NOTA: el ECG se guarda SIN normalizar; el scaler debe ajustarse solo con x_train (UD9).")

    # --- Manifest ---
    assert MANIFEST.exists(), "Falta data/manifest.csv"
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6, f"manifest.csv deberia tener 6 filas (2 datasets x 3 splits), tiene {len(rows)}"
    assert all(r["licencia"] and r["fuente"] and r["sha256_archivo"] for r in rows), "manifest incompleto"
    for r in rows:  # el hash registrado debe coincidir con el archivo real
        assert sha256_file(ROOT / r["archivo"]) == r["sha256_archivo"], f"Hash distinto: {r['archivo']}"
    print("OK  manifest.csv completo y con hashes vigentes")

    # --- Peso ---
    for p in sorted(DATA.rglob("*")):
        if p.is_file():
            print(f"      {p.relative_to(ROOT)}  {p.stat().st_size / 1024 ** 2:.2f} MB")
    total = dir_size_mb(DATA)
    assert not RAW_DIR.exists(), "Quedaron archivos crudos temporales en data/_raw_tmp"
    assert total <= MAX_MB, f"/data pesa {total:.1f} MB (> {MAX_MB} MB)"
    print(f"OK  tamano total de /data = {total:.1f} MB (limite {MAX_MB} MB)")
    print("=== TODO OK ===")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", action="store_true",
                    help="usar splits oficiales de MedMNIST en vez de re-split estratificado 70/15/15")
    ap.add_argument("--force", action="store_true", help="rehacer aunque ya existan los archivos")
    ap.add_argument("--verify-only", action="store_true", help="solo verificar /data existente")
    args = ap.parse_args()

    set_seed(SEED)
    DATA.mkdir(exist_ok=True)
    if not args.verify_only:
        build_images(official=args.official, force=args.force)
        build_ecg(force=args.force)
        build_manifest()
    verify()


if __name__ == "__main__":
    main()
