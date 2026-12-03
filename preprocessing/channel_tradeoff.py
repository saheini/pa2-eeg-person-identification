"""
Kanal-Trade-off fuer LEMON: Welche Kanaele weglassen, damit moeglichst viele Personen vollstaendig bleiben?

Vorgehen: Die Kanaele werden nach Haeufigkeit des Fehlens sortiert. Schritt fuer Schritt wird der
Kanal weggelassen, der am haeufigsten fehlt. Fuer jeden Schritt wird gezaehlt:
  - wie viele Kanaele uebrig bleiben,
  - wie viele Aufnahmen alle diese Kanaele haben,
  - wie viele Personen BEIDE Aufnahmen (EC und EO) vollstaendig haben.

Nutzung:
    python3 channel_tradeoff.py
Ergebnisse in ./segmentation_output/: channel_tradeoff_greedy.csv und channel_tradeoff_greedy.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import pandas as pd

mne.set_log_level("ERROR")

ROOT_DIR = Path("/Users/saraheini/Documents/ADLS/7. Semester/PA2/Lemon Data")
OUTPUT_DIR = Path("./segmentation_output")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Kanalsets pro Aufnahme einlesen (nur Header, schnell)
    sets: dict[tuple[str, str], set[str]] = {}
    for sdir in sorted(p for p in ROOT_DIR.glob("sub-*") if p.is_dir()):
        for cond in ("EC", "EO"):
            f = sdir / f"{sdir.name}_{cond}.set"
            if f.exists():
                raw = mne.io.read_raw_eeglab(f, preload=False)
                raw.pick_types(eeg=True)
                sets[(sdir.name, cond)] = set(raw.ch_names)

    all_channels = set.union(*sets.values())
    n_missing = {ch: sum(ch not in s for s in sets.values()) for ch in all_channels}
    order = sorted(all_channels, key=lambda ch: n_missing[ch], reverse=True)  # am haeufigsten fehlend zuerst
    subjects = sorted({s for s, _ in sets})
    print(f"Aufnahmen: {len(sets)} | Personen: {len(subjects)} | Kanaele insgesamt: {len(all_channels)}")

    rows = []
    for k in range(len(order) + 1):
        dropped = order[:k]
        keep = all_channels - set(dropped)
        complete_rec = {key for key, chs in sets.items() if keep <= chs}
        complete_subj = [s for s in subjects if (s, "EC") in complete_rec and (s, "EO") in complete_rec]
        rows.append(dict(
            n_channels=len(keep),
            recordings_complete=len(complete_rec),
            subjects_complete_EC_and_EO=len(complete_subj),
            last_dropped=dropped[-1] if dropped else "",
        ))
        if len(complete_subj) == len(subjects):
            break  # ab hier sind alle Personen vollstaendig, weiteres Weglassen bringt nichts

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "channel_tradeoff_greedy.csv", index=False)
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["n_channels"], df["subjects_complete_EC_and_EO"], marker="o", color="#3E7CB1")
    ax.set_xlabel("Anzahl verwendeter Kanaele")
    ax.set_ylabel("Personen mit EC und EO vollstaendig")
    ax.set_title("Trade-off: Kanaele vs. vollstaendige Personen")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "channel_tradeoff_greedy.png", dpi=150)
    print(f"\nGespeichert in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
