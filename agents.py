from typing import Dict, Any, List
# from langgraph.graph import Givenraph 
from langchain.llms.base import LLM
from transformers import pipeline
from langchain.llms import HuggingFacePipeline
import boto3
import json

from chroma_store import query_similar
from config import DEFAULT_PROVIDER, HF_TEXT_GEN_MODEL, AWS_REGION, BEDROCK_MODEL_ID
from a2a_protocol import make_message

# -----------------------
# LLM Providers
# -----------------------

class BedrockLLM(LLM):
    """Minimal Bedrock LLM wrapper for LangChain."""
    def __init__(self, model_id: str, region: str = AWS_REGION):
        super().__init__()
        self.client = boto3.client("bedrock-runtime", region_name=region)
        self.model_id = model_id

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"provider": "bedrock", "model_id": self.model_id}

    @property
    def _llm_type(self) -> str:
        return "bedrock"

    def _call(self, prompt: str, stop: List[str] | None = None) -> str:
        body = {"inputText": prompt}
        resp = self.client.invoke_model(
            modelId=self.model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json"
        )
        data = json.loads(resp["body"].read().decode("utf-8"))
        return data.get("outputText") or data.get("generation") or str(data)

def get_llm(provider: str | None = None) -> LLM:
    provider = (provider or DEFAULT_PROVIDER).lower()
    if provider == "huggingface":
        gen = pipeline("text-generation", model=HF_TEXT_GEN_MODEL, max_new_tokens=128)
        return HuggingFacePipeline(pipeline=gen)
    elif provider == "bedrock":
        return BedrockLLM(BEDROCK_MODEL_ID, AWS_REGION)
    else:
        gen = pipeline("text-generation", model=HF_TEXT_GEN_MODEL, max_new_tokens=128)
        return HuggingFacePipeline(pipeline=gen)

# -----------------------
# LangGraph Multi-step pipeline
# -----------------------

def build_reasoning_graph(provider: str | None = None) -> Graph:
    llm = get_llm(provider)
    g = Graph()

    def summarize_node(state: Dict[str, Any]) -> Dict[str, Any]:
        dets = state.get("detections", [])
        if not dets:
            summary = "No objects detected. Potential anomaly: empty scene or detection failure."
        else:
            lines = [
                f"{d['cls_name']} ({d['confidence']:.2f}) @({d['x1']},{d['y1']},{d['x2']},{d['y2']})"
                for d in dets
            ]
            summary = "Detections:\n" + "\n".join(lines)
        msg = make_message("summarizer", "retriever", {"summary": summary})
        return {"summary": summary, "message": msg}

    def retrieve_node(state: Dict[str, Any]) -> Dict[str, Any]:
        summary = state.get("summary", "")
        sim = query_similar(summary, k=5)
        items = []
        for i in range(len(sim.get("ids", [[]])[0])):
            doc = sim["documents"][0][i]
            meta = sim["metadatas"][0][i]
            items.append(f"- {meta.get('file','?')}: {doc[:200]}")
        context = "Similar cases:\n" + ("\n".join(items) if items else "No similar cases found.")
        msg = make_message("retriever", "reasoner", {"context": context})
        return {"context": context, "message": msg}

    def reason_node(state: Dict[str, Any]) -> Dict[str, Any]:
        summary = state.get("summary", "")
        context = state.get("context", "")
        prompt = (
            "You are a warehouse anomaly analyst.\n"
            f"{summary}\n\n"
            f"{context}\n\n"
            "Task: Identify if there is an anomaly. If yes, explain likely root-cause concisely. "
            "Return JSON with fields: {\"anomaly\": true/false, \"root_cause\": \"...\", \"confidence\": 0..1}."
        )
        out = llm(prompt)
        try:
            parsed = json.loads(out)
        except Exception:
            parsed = {"anomaly": True, "root_cause": out[:300], "confidence": 0.5}
        msg = make_message("reasoner", "planner", {"reason": parsed})
        return {"reason": parsed, "message": msg}

    def plan_node(state: Dict[str, Any]) -> Dict[str, Any]:
        reason = state.get("reason", {})
        rc = reason.get("root_cause", "")
        anomaly = reason.get("anomaly", False)
        prompt = (
            "Given root cause and anomaly flag, propose 1-3 short corrective actions for a warehouse operator.\n"
            f"Root cause: {rc}\nAnomaly: {anomaly}\n"
            "Return a JSON list of actions."
        )
        out = llm(prompt)
        try:
            actions = json.loads(out)
        except Exception:
            actions = [out[:200]]
        return {"actions": actions}

    g.add_node("summarize", summarize_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("reason", reason_node)
    g.add_node("plan", plan_node)

    g.set_entry_point("summarize")
    g.add_edge("summarize", "retrieve")
    g.add_edge("retrieve", "reason")
    g.add_edge("reason", "plan")

    return g

def run_multi_step_reasoning(detections: List[Dict[str, Any]], provider: str | None = None) -> Dict[str, Any]:
    g = build_reasoning_graph(provider)
    result = g.run({"detections": detections})
    return {
        "summary": result.get("summary"),
        "context": result.get("context"),
        "reason": result.get("reason"),
        "actions": result.get("actions"),
    }
