import json
from pathlib import Path

import cv2
import numpy as np

faces, labels, names = [], [], {}
for idx, person in enumerate(sorted(p for p in Path("dataset").iterdir() if p.is_dir())):
    names[idx] = person.name
    for img in person.glob("*.jpg"):
        faces.append(cv2.imread(str(img), cv2.IMREAD_GRAYSCALE))
        labels.append(idx)
rec = cv2.face.LBPHFaceRecognizer_create()
rec.train(faces, np.array(labels))
rec.write("lbph_model.yml")
Path("names.json").write_text(json.dumps(names))
print(f"trained on {len(faces)} images, {len(names)} people")
