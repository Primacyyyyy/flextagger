from __future__ import annotations


# --- 6-field event representation ---


F_TYPE = 0


F_TIME = 1


F_VALUE = 2


F_DURATION = 3


F_VELOCITY = 4


F_INSTRUMENT = 5


N_FIELDS = 6


# --- token types ---


TYPE_PAD = 0


TYPE_BOS = 1


TYPE_SEP = 2


TYPE_EOS = 3


TYPE_NOTE = 4


TYPE_EXPR = 5


TYPE_SUMMARY = 6


# --- value code points (PDMX encoder) ---


TYPE_NAMES = ["PAD", "BOS", "SEP", "EOS", "NOTE", "EXPR", "SUMMARY"]


VALUE_SPECIAL = 0


VALUE_NOTE_OFFSET = 1


VALUE_EXPR_OFFSET = 129


# --- control-stream presence / window codes ---


CTRL_PRES_NONE = 0


CTRL_PRES_IN_WINDOW = 1


CTRL_PRES_CENTER = 2


CTRL_WIN_NONE = 0


CTRL_WIN_BEFORE = 1


CTRL_WIN_CENTER = 2


CTRL_WIN_AFTER = 3
