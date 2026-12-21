"""Classify long-form YouTube poker streams into a processing queue.
Keeps live No-Limit Hold'em tournament/cash broadcasts from 2011+ with on-screen hole cards;
drops PLO/short deck/mixed games, online-client streams, and commentary-only content."""
import csv, glob, os, re
D = 'data/raw/video_catalog'
rows = {}
for f in glob.glob(f'{D}/*.tsv'):
    ch = os.path.basename(f).split('.')[0]
    for line in open(f):
        p = line.rstrip('\n').split('\t')
        if len(p) < 3 or p[1] in ('NA', '') or float(p[1]) < 5400: continue
        rows[p[0]] = dict(id=p[0], channel=ch, hours=round(float(p[1]) / 3600, 2), title=p[2])
BAD = re.compile(r'\bPLO\b|Omaha|Short ?Deck|6\+|Mixed|8-GAME|H\.?O\.?R\.?S\.?E|Stud|Razz|Badugi|Deuce|2-7|Big O|'
                 r'SCOOP|WCOOP|Sunday Million|Online|PokerStars Live Stream ♠️ PokerStars$|Only Friends|Podcast|Retro|'
                 r'Spin|PSPC.*Part|Bounty Blitz|Rags To Riches|Ninja|Celebrity|Charity|QQPK', re.I)
NLH = re.compile(r'NLH|No[- ]Limit|Hold.?em|Main Event|High Roller|Super High|Final Table|SHRB|Poker Masters|US Poker Open|USPO|PokerGO Cup|PGT|Triton|EPT|Invitational|Cash Game|High Stakes', re.I)
out = []
for r in rows.values():
    t = r['title']
    yr = re.findall(r'(20[1-2]\d)', t)
    r['year'] = int(yr[0]) if yr else ''
    if BAD.search(t) or not NLH.search(t): continue
    if r['year'] and r['year'] < 2011: continue
    r['kind'] = 'cash' if re.search(r'cash|\$\d+/\$?\d+|High Stakes', t, re.I) else 'tournament'
    r['final'] = int(bool(re.search(r'final table|final day|ft\b', t, re.I)))
    r['family'] = {'TritonPoker': 'triton', 'PokerStars': 'ept', 'PokerGO': 'pokergo', 'HustlerCasinoLive': 'hustler'}.get(r['channel'], r['channel'])
    out.append(r)
out.sort(key=lambda r: (r['family'], -(r['year'] or 0)))
with open(f'{D}/queue.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['id', 'family', 'channel', 'year', 'kind', 'final', 'hours', 'title'])
    w.writeheader(); w.writerows(out)
from collections import Counter
c = Counter((r['family'], r['kind']) for r in out); h = Counter()
for r in out: h[(r['family'], r['kind'])] += r['hours']
for k in sorted(c): print(k, c[k], 'videos', round(h[k]), 'h')
