"""Minimal inference example for token IDs. Integrate your own tokenizer."""
import argparse, json, torch
from osnn.factory import build_model
from osnn.config import OSNNConfig
from osnn.model import OSNNSecurityModel

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input-ids-json", required=True, help='JSON file containing {"input_ids":[...]}')
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threshold", type=float, default=0.5)
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    cfg = OSNNConfig.from_dict(ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(a.device).eval()
    payload = json.load(open(a.input_ids_json, encoding="utf-8"))
    ids = torch.tensor(payload["input_ids"], dtype=torch.long, device=a.device).unsqueeze(0)
    if ids.shape[1] > cfg.max_context_tokens:
        raise SystemExit("Input exceeds configured context. Increase config or scan in a larger-context build.")
    result = model.predict(ids, thresholds=[a.threshold]*cfg.num_labels)
    probs = result["probabilities"][0].cpu().tolist()
    print(json.dumps({
        "labels": dict(zip(cfg.label_names, probs)),
        "predicted_labels": [name for name, yes in zip(cfg.label_names, result["predictions"][0].cpu().tolist()) if yes],
        "note": "Untrained/random weights are not a security detector. Train and evaluate before deployment."
    }, indent=2))

if __name__ == "__main__":
    main()
