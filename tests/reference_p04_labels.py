"""
Reference implementation of the P04 labelling, as it was before the refactoring
(scripts/04_targetengineering.py, commit 7005a53): label_window is copied
unchanged and applied row by row as the script did.
tests/test_p04_targetengineering.py checks that the vectorised labels are the same.
"""


def label_window(pw_events, target_codes):
    return int(any(ev in target_codes for ev in pw_events))


def old_labels(pw_lists, target_codes):
    return [label_window(pw, target_codes) for pw in pw_lists]
