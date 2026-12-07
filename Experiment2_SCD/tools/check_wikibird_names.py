"""Re-verify the recovered bird-name list against the authors' text weights (CPU, open_clip; minutes).

    python tools/check_wikibird_names.py <zeroshot_weights_all_wikibird_vit_b_16.pt> \
        [--names assets/wikibird/wiki_birdclass_names_recovered.txt] [--exact 300] [--out check.json]

1. one-template retrieval over all columns: the text "a photo of a <name>." (authors' form: lower case, '-' -> '_')
   must be nearest to its own column (reported: top-1 / top-5 rates and the exceptions);
2. exact check on a seeded sample: the 80-template weight recomputed from the name must have cosine >= 0.999 with
   the stored column (fp16 storage and a different CLIP build give ~1e-4).
The Kaggle notebook repeats step 2 on every column with the official CLIP package on GPU.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "SCD"))
import scdcub  # noqa: E402
from scd.text import encode_texts, imagenet_templates, zeroshot_weights  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--names", default=str(HERE.parent / "assets/wikibird/wiki_birdclass_names_recovered.txt"))
ap.add_argument("--exact", type=int, default=300)
ap.add_argument("--out", default=None)
a = ap.parse_args()

import open_clip  # noqa: E402

W = scdcub.load_weights(a.weights)
names = scdcub.load_names(a.names)
assert len(names) == len(W), (len(names), len(W))
model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai")
model.eval()
tok = open_clip.get_tokenizer("ViT-B-16-quickgelu")
text = [scdcub.embed_text(n) for n in names]
q = encode_texts(model, tok, [f"a photo of a {t}." for t in text], "cpu", batch=256)
S = q @ W.T
own = S[np.arange(len(W)), np.arange(len(W))]
rank = (S > own[:, None]).sum(1)
rng = np.random.RandomState(0)
pos = sorted(rng.choice(len(W), min(a.exact, len(W)), replace=False).tolist())
with torch.no_grad():
    cos = (zeroshot_weights(model, tok, [text[j] for j in pos], imagenet_templates(), "cpu") * W[pos]).sum(1)
out = {"n_columns": len(W), "retrieval_top1": float((rank == 0).mean()), "retrieval_top5": float((rank < 5).mean()),
       "retrieval_not_top1": [(int(j), names[j], int(rank[j]), names[int(S[j].argmax())])
                              for j in np.flatnonzero(rank > 0)],
       "exact_checked": len(pos), "exact_min_cosine": float(cos.min()),
       "exact_below_0.999": [(int(j), names[j], float(c)) for j, c in zip(pos, cos) if c < 0.999]}
out["passed"] = out["retrieval_top5"] > 0.999 and not out["exact_below_0.999"]
print(json.dumps(out, indent=1, ensure_ascii=False))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
sys.exit(0 if out["passed"] else 1)
