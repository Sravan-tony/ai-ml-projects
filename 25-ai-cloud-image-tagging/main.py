"""export IMAGGA_KEY=... IMAGGA_SECRET=...   then   python main.py photo.jpg"""
import os
import sys

import requests

auth = (os.environ["IMAGGA_KEY"], os.environ["IMAGGA_SECRET"])
with open(sys.argv[1], "rb") as f:
    r = requests.post("https://api.imagga.com/v2/tags", auth=auth, files={"image": f}, timeout=30)
r.raise_for_status()
for tag in r.json()["result"]["tags"][:10]:
    print(f"{tag['tag']['en']:20s} {tag['confidence']:.1f}%")
