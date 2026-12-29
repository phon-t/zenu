"""
Stage 6 — Jev-Compatible Single-Pass Decision Inference API (Python + FastAPI).

Supports all 3 typed primitives (`choice`, `yesno`/`noul`, `score`) + explicit abstention
thresholding + shared-state multi-question batching (e.g., 15 questions on 1 document in one pass).

Run locally:
  uvicorn scripts.06_serve_inference:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

import torch
from fastapi import FastAPI
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zenu import ZenuEttin
from zenu.data_utils import QTYPE_MAP, format_state_question


class QuestionSpec(BaseModel):
    id: str
    type: Literal["choice", "yesno", "noul", "score"] = "choice"
    question: str
    options: List[str] = Field(default_factory=lambda: ["No", "Yes"])
    allow_decline: bool = False


class DecideRequest(BaseModel):
    state: str
    questions: List[QuestionSpec]
    confidence_threshold: float = 0.0
    n_loops: Optional[int] = None


class DecisionEngine:
    def __init__(self, model_path_or_repo: str):
        p = Path(model_path_or_repo)
        if not p.exists():
            p = Path(snapshot_download(repo_id=model_path_or_repo))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ZenuEttin.load_zenu(p, map_location="cpu").to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(str(p))

    @torch.no_grad()
    def decide(self, req: DecideRequest) -> Dict:
        results = {}
        for qspec in req.questions:
            qt = QTYPE_MAP.get(qspec.type, 0)
            opts = ["No", "Yes"] if qt == 1 and len(qspec.options) != 2 else qspec.options
            sq = self.tok(
                format_state_question(req.state, qspec.question, qt),
                return_tensors="pt", truncation=True, max_length=2048,
            )
            oe = self.tok(opts, padding=True, truncation=True, max_length=64, return_tensors="pt")
            K, Lo = oe["input_ids"].shape
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                out = self.model(
                    sq["input_ids"].to(self.device),
                    oe["input_ids"].view(1, K, Lo).to(self.device),
                    state_q_mask=sq["attention_mask"].bool().to(self.device),
                    option_tok_mask=oe["attention_mask"].bool().view(1, K, Lo).to(self.device),
                    include_null=qspec.allow_decline,
                    q_type=qt,
                    n_loops=req.n_loops,
                )
            probs = out["probs"][0].float().cpu().tolist()
            ans_probs = probs[:K]
            decline_prob = probs[K] if qspec.allow_decline else 0.0
            best_i = max(range(K), key=lambda k: ans_probs[k])
            best_p = ans_probs[best_i]
            abstained = (qspec.allow_decline and decline_prob > best_p) or (best_p < req.confidence_threshold)

            results[qspec.id] = {
                "answer": None if abstained else opts[best_i],
                "confidence": round(best_p, 5),
                "abstained": abstained,
                "decline_probability": round(decline_prob, 5),
                "probabilities": {opts[k]: round(ans_probs[k], 5) for k in range(K)},
            }
        return {"decisions": results}


app = FastAPI(title="Zenu Single-Pass Decision API")
_engine: Optional[DecisionEngine] = None


@app.post("/v1/decide")
def decide_endpoint(req: DecideRequest):
    global _engine
    if _engine is None:
        model_id = os.environ.get("ZENU_MODEL", "./release/zenu-ettin85m-v1")
        _engine = DecisionEngine(model_id)
    return _engine.decide(req)
