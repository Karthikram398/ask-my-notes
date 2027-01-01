"""Optional offline regeneration using an existing, pinned MiniLM snapshot."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .run import fingerprint, inputs

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def checked(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected {path.name}. Use the documented revision.")
    return data


def encode(root, texts):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(checked(
        root / "tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037").decode())
    model = checked(root / "onnx/model.onnx",
                    "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452")
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    batch = tokenizer.encode_batch(texts)
    tensors = {name: np.array([getattr(item, attr) for item in batch], dtype=np.int64)
               for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                  ("token_type_ids", "type_ids"))}
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    states, = session.run(["last_hidden_state"], tensors)
    mask = tensors["attention_mask"][:, :, None]
    vectors = (states * mask).sum(axis=1) / mask.sum(axis=1)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    questions, documents = inputs()
    n = len(questions)
    vectors = encode(args.snapshot, [q for _, q, _ in questions] + list(documents.values()))
    result = (vectors[:n] @ vectors[n:].T).round(6).tolist()
    print(json.dumps(dict(model=MODEL, revision=REVISION, digest=fingerprint(questions, documents),
                          similarities=result), indent=2))


if __name__ == "__main__":
    main()
