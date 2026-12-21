"""PokerStars / EPT livestream overlay configs (1280x720 frames).

Skin 'B' = the live 2024 EPT overlay: hole-card panel bottom-left (rows grow UPWARD from the bottom),
POT bar + board bottom-right. Replay skins 'A1'/'A2' (break filler showing old hands) have the POT at top-left.
Everything broadcaster-specific (geometry, regexes, vocab) is here so other families (PokerGO, Triton) can plug in
by providing another module with the same SKINS / PARSE dictionaries.
"""
from __future__ import annotations
import re

W, H = 1280, 720

SKINS = {
    "B": dict(
        label="ept_live_2024", live=True,
        # hole-card panel (rows stack upward from the bottom row)
        panel_x=(63, 306), row_bottom_top=565, row_pitch=96, row_h=94, max_rows=6,
        bar_dy=(74, 90),            # action/stack bar, relative to row top
        bar_x=(72, 300),
        text=dict(card_x=(120, 235), equity_x=235, pos_x=250, stack="left", stack_x=140),
        cards=[(128, 1, 43, 43), (175, 1, 43, 43)],   # (x, dy, w, h) of the two hole cards
        # pot / board (bottom right)
        pot_bar=(940, 1230, 629, 657),      # x0,x1,y0,y1  main POT bar
        side_bar=(940, 1230, 607, 628),     # SIDE-POT bar (present when side pots exist)
        board_x0=949, board_pitch=53.5, board_w=51, board_h=52,
        board_top_noside=576, board_top_side=551,
        field_box=(1040, 30, 1220, 90),     # "FIELD a | b" counter (players left / entries)
        ticker_box=(60, 685, 320, 715),
    ),
}
# Skin 'C' = every day before the final table, 2022-2026: no player photo, cards at the left edge, stack at the right end
# of the action bar, hole cards may be unknown (face-down spade). Rows, pot bar and board sit exactly where B has them.
SKINS["C"] = dict(SKINS["B"], label="ept_live_no_photo", panel_x=(63, 279), bar_x=(72, 270),
                  cards=[(68, 1, 43, 43), (115, 1, 43, 43)],
                  text=dict(card_x=(60, 162), equity_x=185, pos_x=222, stack="right", stack_x=200))

# --- text vocabulary -------------------------------------------------------------------------
POS_TAGS = {"BB", "SB", "UTG", "D", "D/SB", "D/BB", "BTN", "CO", "HJ", "LJ", "MP", "UTG+1", "UTG+2", "UTG+3", "UTG+4", "EP", "MP+1", "B"}
RE_EQUITY = re.compile(r"^(\d{1,3})\s*%$")
RE_STACK = re.compile(r"^(\d+(?:[.,]\d+)?)\s*([kKmM])$")
for _k in SKINS:
    SKINS[_k]["key"] = _k

RE_AMT = r"(\d{1,3}(?:,\d{3})+|\d+)"
RE_ACTIONS = [
    ("allin_call", re.compile(r"^ALL[ -]?IN\s+(?:TO\s+)?CALL\s*" + RE_AMT + r"?$", re.I)),
    ("allin", re.compile(r"^ALL[ -]?IN\s*(?:FOR|TO)?\s*" + RE_AMT + r"?$", re.I)),
    ("check", re.compile(r"^CHECK$", re.I)),
    ("fold", re.compile(r"^FOLD(?:ED)?$", re.I)),
    ("bet", re.compile(r"^BET\s*" + RE_AMT + "$", re.I)),
    ("raise", re.compile(r"^(?:RAISE|[2-9]\s*-\s*BET)\s*" + RE_AMT + "$", re.I)),
    ("call", re.compile(r"^CALL\s*" + RE_AMT + "$", re.I)),
    ("to_call", re.compile(r"^" + RE_AMT + r"\s*TO\s*CALL$", re.I)),   # prompt: amount facing the player to act
    ("post", re.compile(r"^(?:POST|POSTS|ANTE|BLIND|SB|BB)\s*" + RE_AMT + "$", re.I)),
]
RE_ACTION_WORDS = re.compile(r"\b(CHECK|FOLD|BET|RAISE|CALL|ALL)\b", re.I)

RE_RESULT = re.compile(r"^([+\-\u2013\u2014])\s*(\d{1,3}(?:,\d{3})+|\d+)$")       # "+110,000" / "- 85,000" net result shown at hand end
STREET_BY_BOARD = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}
RE_BLINDS = re.compile(r"(\d[\d,]*)\s*/\s*(\d[\d,]*)")
IDLE_GAP_NEW_HAND = 8.0     # seconds with no overlay -> next overlay is a new hand
