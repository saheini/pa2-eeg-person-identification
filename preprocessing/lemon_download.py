"""
Laedt alle vorverarbeiteten LEMON-EEG-Daten herunter und entpackt sie.

- Bereits vorhandene Personen werden uebersprungen (Skript kann jederzeit neu gestartet werden).
- Personen, deren Datei auf dem Server fehlt, werden in download_log.csv festgehalten.

Nutzung:
    python3 lemon_download.py

Hinweis: Der Zielordner liegt in iCloud. Damit die Dateien nicht ausgelagert werden,
im Finder Rechtsklick auf den Ordner -> "Download behalten".
"""

import csv
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

TARGET_DIR = Path("/Users/saraheini/Documents/ADLS/7. Semester/PA2/Lemon Data")

BASE_URL = ("https://fcp-indi.s3.amazonaws.com/data/Projects/INDI/MPI-LEMON/Compressed_tar/"
            "EEG_MPILMBB_LEMON/EEG_Preprocessed_BIDS_ID/EEG_Preprocessed/{sid}.tar.gz")

# Alle 215 auf der LEMON-Downloadseite gelisteten Personen (Preprocessed Data).
# Die Seite nennt n = 204, d. h. fuer ca. 11 Personen fehlt die Datei auf dem Server.
SUBJECT_IDS = """
032301 032302 032303 032304 032305 032306 032307 032308 032309 032310 032311 032312 032313 032314
032315 032316 032317 032318 032319 032320 032321 032322 032323 032324 032325 032326 032327 032328
032329 032330 032331 032332 032333 032334 032336 032337 032338 032339 032340 032341 032342 032343
032344 032345 032346 032347 032348 032349 032350 032351 032352 032353 032354 032355 032356 032357
032358 032359 032360 032361 032362 032363 032364 032365 032366 032367 032368 032369 032370 032371
032372 032373 032374 032375 032376 032377 032378 032379 032380 032381 032382 032383 032385 032386
032387 032388 032389 032390 032391 032392 032393 032394 032395 032396 032397 032398 032399 032400
032401 032402 032403 032405 032406 032407 032408 032409 032410 032411 032412 032413 032414 032415
032416 032417 032418 032419 032420 032421 032422 032423 032424 032425 032426 032427 032428 032429
032430 032431 032432 032434 032435 032436 032438 032439 032440 032441 032442 032444 032446 032447
032448 032449 032450 032451 032452 032453 032454 032455 032456 032457 032458 032459 032460 032462
032463 032464 032465 032466 032467 032468 032469 032470 032471 032472 032473 032474 032475 032476
032477 032478 032479 032480 032481 032482 032483 032484 032485 032486 032487 032489 032490 032491
032492 032493 032494 032495 032496 032497 032498 032499 032501 032502 032503 032504 032505 032506
032507 032508 032509 032510 032511 032512 032513 032514 032515 032516 032517 032518 032521 032522
032523 032524 032525 032526 032528
""".split()


def already_present(sid: str) -> bool:
    """True, wenn EC- und EO-Dateien (inkl. .fdt) schon vorhanden sind."""
    hits = list(TARGET_DIR.rglob(f"{sid}_E[CO].fdt"))
    return len(hits) >= 2


def safe_extract(archive: Path, dest: Path) -> None:
    """Entpackt nur Dateien, die innerhalb des Zielordners landen."""
    with tarfile.open(archive, "r:gz") as tar:
        members = []
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if dest.resolve() in target.parents and (m.isfile() or m.isdir()):
                members.append(m)
        tar.extractall(dest, members=members)


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    log_rows = []
    print(f"Ziel: {TARGET_DIR}  |  Personen in der Liste: {len(SUBJECT_IDS)}")

    for i, num in enumerate(SUBJECT_IDS, 1):
        sid = f"sub-{num}"
        if already_present(sid):
            print(f"[{i}/{len(SUBJECT_IDS)}] {sid}: schon vorhanden")
            log_rows.append((sid, "vorhanden"))
            continue

        archive = TARGET_DIR / f"{sid}.tar.gz"
        try:
            urllib.request.urlretrieve(BASE_URL.format(sid=sid), archive)
            safe_extract(archive, TARGET_DIR)
            archive.unlink()
            status = "heruntergeladen"
        except urllib.error.HTTPError as e:
            status = "fehlt auf Server" if e.code in (403, 404) else f"HTTP-Fehler {e.code}"
        except Exception as e:  # z. B. Netzwerkabbruch, defektes Archiv
            status = f"Fehler: {e}"
            archive.unlink(missing_ok=True)
        print(f"[{i}/{len(SUBJECT_IDS)}] {sid}: {status}")
        log_rows.append((sid, status))
        time.sleep(0.2)

    with open(TARGET_DIR / "download_log.csv", "w", newline="") as f:
        csv.writer(f).writerows([("subject", "status"), *log_rows])

    ok = sum(s in ("heruntergeladen", "vorhanden") for _, s in log_rows)
    missing = [sid for sid, s in log_rows if s == "fehlt auf Server"]
    other = [(sid, s) for sid, s in log_rows if s not in ("heruntergeladen", "vorhanden", "fehlt auf Server")]
    print(f"\nVerfuegbar: {ok} von {len(SUBJECT_IDS)}")
    print(f"Fehlen auf dem Server ({len(missing)}): {', '.join(missing) or '-'}")
    if other:
        print("Andere Fehler (Skript einfach nochmals starten):", other)
    print(f"Protokoll: {TARGET_DIR / 'download_log.csv'}")


if __name__ == "__main__":
    main()
