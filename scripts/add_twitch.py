"""Add PokerStars' public Twitch archive (the same EPT/NAPT/APPT/Irish/BSOP broadcasts as YouTube) to the video queue.

Input: data/raw/video_catalog/twitch_pokerstars.tsv  (yt-dlp --flat-playlist, id / seconds / timestamp / title)
Output: rows in data/raw/video_catalog/queue.csv with channel "twitch:pokerstars". Safe to run again.
"""
import csv, os, re

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/raw/video_catalog")
LIVE = re.compile(r"\bEPT\b|irish|BSOP|NAPT|APPT|PSPC|\bPCA\b|UKIPT|estrellas|\bFPS\b|campione", re.I)
# online events, shows, replays and games the solver does not cover
SKIP = re.compile(r"online|S?W?COOP|\bPLO\b|omaha|8-game|retro|rewind|rerun|replay|sunday million|new year|\bNYS\b|showdown|"
                  r"sit ?'?n ?go|spin ?&|mtt thursday|celebrity|winter series|blowout|50/50|masterclass|podcast|fall fest|\bPA\b", re.I)
# archive ids grow with time; the bounds come from titles that state their year
YEARS = [(2664000000, 2026), (2350000000, 2025), (2030000000, 2024), (1708000000, 2023), (1400000000, 2022)]


def main():
    path = os.path.join(D, "queue.csv")
    rows = [r for r in csv.DictReader(open(path)) if not r["channel"].startswith("twitch:")]
    fields, n = list(rows[0]), 0
    for line in open(os.path.join(D, "twitch_pokerstars.tsv")):
        m = re.match(r"v(\d+)\t([\d.]+)\t[^\t]*\t(.+)", line)
        if not m:
            continue
        vid, sec, title = int(m.group(1)), float(m.group(2)), m.group(3).strip()
        year = next((y for lo, y in YEARS if vid >= lo), None)
        if year is None or sec < 3600 or not LIVE.search(title) or SKIP.search(title):
            continue
        rows.append(dict.fromkeys(fields, "") | dict(id=f"v{vid}", family="ept", channel="twitch:pokerstars", year=year, kind="tournament",
                    final=int(bool(re.search(r"final table|final day|heads[- ]up", title, re.I))), hours=round(sec / 3600, 2), title=title))
        n += 1
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(path + ".tmp", path)
    print(n, "Twitch broadcasts in the queue")


if __name__ == "__main__":
    main()
