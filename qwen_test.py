"""
demo.py — Run this on your MSI laptop with Ollama running.
No training. No GPU needed for retrieval. RTX 4060 only for Qwen inference.
"""

import json
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shapely import wkt
from sentence_transformers import SentenceTransformer
import requests
import os

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"

# ═══════════════════════════════════════════════════════════════════
# 1. QWEN SPEC GENERATION (via Ollama)
# ═══════════════════════════════════════════════════════════════════

FEW_SHOT = """You are a floor plan architect. Convert user requests into structured JSON specs. Output ONLY valid JSON, no explanation.

Example:
User: Design a 2BHK with 1 living, 2 bedrooms, 1 kitchen, 2 bathrooms, 1 balcony. Entry through living room.
Output: {"meta":{"bhk":2,"total_rooms":7,"aspect_ratio":1.3,"canvas_size":[256,256],"wall_depth":4,"entry_room":"living_0"},"rooms":[{"id":"living_0","type":"living","area_frac":0.30,"grid_pos":"top-right"},{"id":"bedroom_0","type":"bedroom","area_frac":0.20,"grid_pos":"bottom-right"},{"id":"bedroom_1","type":"bedroom","area_frac":0.18,"grid_pos":"bottom-left"},{"id":"kitchen_0","type":"kitchen","area_frac":0.10,"grid_pos":"top-center"},{"id":"bathroom_0","type":"bathroom","area_frac":0.08,"grid_pos":"middle-left"},{"id":"bathroom_1","type":"bathroom","area_frac":0.07,"grid_pos":"middle-right"},{"id":"balcony_0","type":"balcony","area_frac":0.07,"grid_pos":"middle-left"}],"adjacency":[{"from":"living_0","to":"bedroom_0","via":"via_door"},{"from":"living_0","to":"bedroom_1","via":"via_door"},{"from":"living_0","to":"kitchen_0","via":"via_door"},{"from":"living_0","to":"bathroom_0","via":"via_opening"},{"from":"bedroom_0","to":"bathroom_1","via":"via_door"},{"from":"bedroom_1","to":"bathroom_0","via":"via_door"},{"from":"bedroom_1","to":"balcony_0","via":"via_door"}],"front_door":{"attached_to":"living_0","wall":"east"}}

Now generate for:
User: {user_prompt}
Output:"""


def generate_spec(user_prompt: str) -> dict:
    full_prompt = FEW_SHOT.replace("{user_prompt}", user_prompt)
    
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": full_prompt,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 1200}
    })
    
    raw_text = r.json()["response"].strip()
    
    # Remove markdown code blocks
    clean_text = re.sub(r'```json\s*', '', raw_text)
    clean_text = re.sub(r'```\s*', '', clean_text)
    clean_text = clean_text.strip()
    
    spec = None
    # 1. Try direct parse
    try:
        spec = json.loads(clean_text)
    except Exception:
        pass
    
    # 2. Find JSON block between first { and last }
    if spec is None:
        match = re.search(r'\{.*\}', clean_text, re.DOTALL)
        if match:
            try:
                spec = json.loads(match.group())
            except Exception:
                pass
    
    # 3. Fix trailing commas
    if spec is None:
        fixed = re.sub(r',\s*([}\]])', r'\1', clean_text)
        try:
            spec = json.loads(fixed)
        except Exception:
            pass
    
    # 4. Extract substring between { and }
    if spec is None:
        start = clean_text.find('{')
        end = clean_text.rfind('}')
        if start != -1 and end != -1:
            try:
                spec = json.loads(clean_text[start:end+1])
            except Exception:
                pass
    
    if spec is None:
        print("\n[Raw LLM Output (Unparsed)]:\n", raw_text)
        raise ValueError(f"Could not parse JSON from model output.")
    
    # Print the entire formatted JSON response
    print("\n" + "="*50)
    print("  QWEN RESPONSE JSON SPEC")
    print("="*50)
    print(json.dumps(spec, indent=2))
    print("="*50)
    
    return spec


# ═══════════════════════════════════════════════════════════════════
# 2. RETRIEVAL INDEX
# ═══════════════════════════════════════════════════════════════════

class PlanIndex:
    def __init__(self):
        print("Loading index...")
        with open("resplan_specs.jsonl", "r") as f:
            self.dataset = [json.loads(line) for line in f]
        self.embeddings = np.load("prompt_embeddings.npy")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"Loaded {len(self.dataset)} plans")
    
    def search(self, spec: dict, top_k: int = 200):
        from collections import Counter
        
        actual_total_rooms = len(spec["rooms"])
        spec_counts = Counter(r["type"] for r in spec["rooms"])
        
        # Stage 1: Rich semantic pseudo query with exact room counts
        desc_parts = [f"{spec['meta']['bhk']}BHK"]
        for t in ["bedroom", "bathroom", "balcony", "kitchen", "living"]:
            c = spec_counts.get(t, 0)
            if c > 0:
                desc_parts.append(f"{c} {t}")
        pseudo = " ".join(desc_parts)
        
        query_emb = self.embedder.encode([pseudo])
        sims = np.dot(self.embeddings, query_emb.T).flatten()
        candidates = np.argsort(sims)[-top_k:]
        
        # Stage 2: Structural scoring with room-count alignment
        best_score, best_idx = -99999, candidates[0]
        
        for idx in candidates:
            cand = self.dataset[idx]["spec"]
            cand_counts = Counter(r["type"] for r in cand["rooms"])
            cand_total_rooms = len(cand["rooms"])
            score = 0
            
            # 1. Exact BHK & room count matching
            score += 30 * (spec["meta"]["bhk"] == cand["meta"]["bhk"])
            score += 25 * (actual_total_rooms == cand_total_rooms)
            
            # 2. Strict room-type count penalty (matches exact balconies, bathrooms, bedrooms)
            for t in set(spec_counts) | set(cand_counts):
                diff = abs(spec_counts.get(t, 0) - cand_counts.get(t, 0))
                score -= diff * 35
            
            # 3. Aspect ratio
            score -= abs(spec["meta"]["aspect_ratio"] - cand["meta"]["aspect_ratio"]) * 12
            
            # 4. Area distribution matching
            areas_a = {r["type"]: r["area_frac"] for r in spec["rooms"]}
            areas_b = {r["type"]: r["area_frac"] for r in cand["rooms"]}
            for t in areas_a.keys() & areas_b.keys():
                score -= abs(areas_a[t] - areas_b[t]) * 40
            
            # 5. Adjacency graph matching
            edges_a = {tuple(sorted([e["from"], e["to"]])) for e in spec.get("adjacency", [])}
            edges_b = {tuple(sorted([e["from"], e["to"]])) for e in cand.get("adjacency", [])}
            score += 15 * len(edges_a & edges_b)
            
            if score > best_score:
                best_score, best_idx = score, idx
        
        return self.dataset[best_idx], best_score


# ═══════════════════════════════════════════════════════════════════
# 3. RENDERING
# ═══════════════════════════════════════════════════════════════════

def render_plan(match_data: dict, title: str = "Floor Plan"):
    from resplan_utils import plot_plan
    
    geometry_wkt = match_data if isinstance(match_data, dict) and "geometry_wkt" not in match_data else match_data.get("geometry_wkt", match_data)
    
    # Save full matched plan to last_generated_plan.json for easy inspection
    try:
        with open("last_generated_plan.json", "w") as f:
            json.dump(match_data, f, indent=2)
        print("      ✓ Saved matched plan to last_generated_plan.json")
    except Exception:
        pass
    
    fig, ax = plot_plan(geometry_wkt, title=title)
    plt.tight_layout()
    plt.show()
    return geometry_wkt


# ═══════════════════════════════════════════════════════════════════
# 4. MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    # Check files exist
    for f in ["resplan_specs.jsonl", "prompt_embeddings.npy", "dataset_index.pkl"]:
        if not os.path.exists(f):
            print(f"ERROR: Missing {f}")
            print("Copy the 3 dataset files from Jupyter to this folder.")
            return
    
    # Check Ollama
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m["name"] for m in r.json()["models"]]
        if MODEL not in models:
            print(f"ERROR: {MODEL} not found in Ollama.")
            print(f"Run: ollama pull {MODEL}")
            return
        print(f"Ollama ready. Models: {models}")
    except Exception as e:
        print(f"ERROR: Ollama not running ({e})")
        print("Start it first: ollama serve")
        return
    
    # Load index
    index = PlanIndex()
    
    print("\n" + "="*60)
    print("  ResPlan Floor Plan Generator")
    print("  RTX 4060 + Ollama + 16,943 Plan Database")
    print("="*60)
    print("\nEnter your floor plan request (or 'quit' to exit):")
    print("Examples:")
    print('  - "2BHK with balcony attached to master bedroom"')
    print('  - "3BHK, open kitchen, 2 balconies"')
    print('  - "1BHK studio with 1 bathroom"')
    print()
    
    while True:
        try:
            user_input = input("\n> ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue
            
            # Generate spec
            print("\n[1/3] Generating spec with Qwen...")
            spec = generate_spec(user_input)
            print(f"      ✓ {spec['meta']['bhk']}BHK | {spec['meta']['total_rooms']} rooms")
            
            # Retrieve
            print("\n[2/3] Searching 16,943 plans...")
            match, score = index.search(spec)
            print(f"      ✓ Matched plan #{match['plan_id']} (score: {score:.1f})")
            
            # Render
            print("\n[3/3] Rendering...")
            render_plan(match, title=f"Generated Plan (matched to #{match['plan_id']})")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("\nGoodbye!")


if __name__ == "__main__":
    main()