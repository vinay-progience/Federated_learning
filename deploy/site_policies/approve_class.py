"""Approve classes on a site: writes local/resources.json (a copy of resources.json.default) with extra entries in class_allow_list.
usage: python approve_class.py <path to resources.json.default> <class path> [<class path> ...]
       python approve_class.py <path to resources.json.default> --file approved_classes.txt
Run by the site's own IT after reviewing what these classes do. Nothing outside the site can edit that file.
"""

import json
import sys

src, rest = sys.argv[1], sys.argv[2:]
classes = [c.strip() for c in open(rest[1]) if c.strip()] if rest[:1] == ["--file"] else rest
cfg = json.load(open(src))
added = [c for c in classes if c not in cfg["class_allow_list"]]
cfg["class_allow_list"] += added
dest = src[: -len(".default")]
json.dump(cfg, open(dest, "w"), indent=2)
print(f"{dest}: approved {len(added)} classes")
