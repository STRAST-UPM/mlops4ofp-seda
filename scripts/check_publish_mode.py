#!/usr/bin/env python3
"""Publication mode.

Output:
 - 'publish' if the git remote 'publish' exists
 - 'none' if .mlops4ofp/setup.yaml exists and git.mode == 'none'
 - 'missing' otherwise
"""
import subprocess
from pathlib import Path
import sys
try:
    import yaml
except Exception:
    print("missing")
    sys.exit(0)


def has_publish_remote():
    try:
        out = subprocess.check_output(["git", "remote"], text=True)
        return any(line.strip() == "publish" for line in out.splitlines())
    except Exception:
        return False


def setup_mode_none():
    f = Path('.mlops4ofp/setup.yaml')
    if not f.exists():
        return False
    try:
        cfg = yaml.safe_load(f.read_text()) or {}
        return cfg.get('git', {}).get('mode') == 'none'
    except Exception:
        return False


if __name__ == '__main__':
    if has_publish_remote():
        print('publish')
    elif setup_mode_none():
        print('none')
    else:
        print('missing')
