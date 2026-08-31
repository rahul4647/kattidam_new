"""
demo.py — Run this on your MSI laptop with Ollama running.
No training. No GPU needed for retrieval. RTX 4060 only for Qwen inference.
"""

import json
import pickle
import re
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
from matplotlib.patches import Patch
from shapely import wkt
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer
import requests
import sys
import time
import os
import http.server
import socketserver
import threading
import urllib.parse

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"
GLOBAL_INDEX = None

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


def fallback_generate_spec(user_prompt: str) -> dict:
    p = user_prompt.lower()
    
    # 1. BHK detection
    bhk = 1
    m_bhk = re.search(r'(\d+)\s*bhk', p)
    if m_bhk:
        bhk = int(m_bhk.group(1))
    elif "studio" in p or "1rk" in p:
        bhk = 1
    elif "2 bedroom" in p or "two bedroom" in p:
        bhk = 2
    elif "3 bedroom" in p or "three bedroom" in p:
        bhk = 3
    elif "4 bedroom" in p or "four bedroom" in p:
        bhk = 4
    
    # 2. Bathroom detection
    num_baths = max(1, min(bhk, 3))
    m_bath = re.search(r'(\d+|one|two|three|four)\s*(?:bath|toilet|washroom|restroom)', p)
    if m_bath:
        w = m_bath.group(1)
        mapping = {"one": 1, "two": 2, "three": 3, "four": 4}
        num_baths = mapping.get(w, int(w) if w.isdigit() else bhk)
    
    # 3. Balcony detection
    num_balconies = 1 if ("balcony" in p or "balconies" in p) else 0
    m_balc = re.search(r'(\d+|one|two|three)\s*balcon', p)
    if m_balc:
        w = m_balc.group(1)
        mapping = {"one": 1, "two": 2, "three": 3}
        num_balconies = mapping.get(w, int(w) if w.isdigit() else 1)
    
    rooms = []
    adjacency = []
    
    # Living Room (Anchor)
    rooms.append({
        "id": "living_0",
        "type": "living",
        "area_frac": 0.35,
        "grid_pos": "middle-center"
    })
    
    # Bedrooms
    bed_positions = ["top-right", "bottom-left", "top-left", "bottom-right"]
    for i in range(bhk):
        bed_id = f"bedroom_{i}"
        rooms.append({
            "id": bed_id,
            "type": "bedroom",
            "area_frac": round(0.38 / max(bhk, 1), 3),
            "grid_pos": bed_positions[i % len(bed_positions)]
        })
        adjacency.append({
            "from": "living_0",
            "to": bed_id,
            "via": "via_door"
        })
    
    # Kitchen
    rooms.append({
        "id": "kitchen_0",
        "type": "kitchen",
        "area_frac": 0.12,
        "grid_pos": "bottom-right"
    })
    adjacency.append({
        "from": "living_0",
        "to": "kitchen_0",
        "via": "via_door"
    })
    
    # Bathrooms
    bath_positions = ["top-center", "middle-right", "bottom-center"]
    for i in range(num_baths):
        bath_id = f"bathroom_{i}"
        rooms.append({
            "id": bath_id,
            "type": "bathroom",
            "area_frac": 0.08,
            "grid_pos": bath_positions[i % len(bath_positions)]
        })
        if i == 0:
            adjacency.append({"from": "living_0", "to": bath_id, "via": "via_door"})
        else:
            attach_bed = f"bedroom_{min(i-1, bhk-1)}"
            adjacency.append({"from": attach_bed, "to": bath_id, "via": "via_door"})
    
    # Balconies
    balc_positions = ["bottom-center", "middle-left"]
    for i in range(num_balconies):
        balc_id = f"balcony_{i}"
        rooms.append({
            "id": balc_id,
            "type": "balcony",
            "area_frac": 0.07,
            "grid_pos": balc_positions[i % len(balc_positions)]
        })
        if "bedroom" in p and "balcony" in p and ("attached to master" in p or "attached to bedroom" in p):
            adjacency.append({"from": "bedroom_0", "to": balc_id, "via": "via_door"})
        else:
            adjacency.append({"from": "living_0", "to": balc_id, "via": "via_door"})
    
    return {
        "meta": {
            "bhk": bhk,
            "total_rooms": len(rooms),
            "aspect_ratio": 1.35,
            "canvas_size": [256, 256],
            "wall_depth": 3.5,
            "entry_room": "living_0"
        },
        "rooms": rooms,
        "adjacency": adjacency,
        "front_door": {
            "attached_to": "living_0",
            "wall": "west"
        }
    }


def generate_spec(user_prompt: str) -> dict:
    full_prompt = FEW_SHOT.replace("{user_prompt}", user_prompt)
    
    raw_text = None
    try:
        r = requests.post(OLLAMA_URL, json={
            "model": MODEL,
            "prompt": full_prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 1200}
        }, timeout=12)
        
        res_json = r.json()
        if "error" in res_json:
            print(f"\n[Ollama Notice]: {res_json['error']}")
            print("→ Generating structured spec using intelligent NLP parser...")
            spec = fallback_generate_spec(user_prompt)
            print("\n" + "="*50)
            print("  PARSED JSON SPEC")
            print("="*50)
            print(json.dumps(spec, indent=2))
            print("="*50)
            return spec
        
        if "response" in res_json:
            raw_text = res_json["response"].strip()
    except Exception as e:
        print(f"\n[Ollama Connection Notice]: {e}")
        print("→ Generating structured spec using intelligent NLP parser...")
        spec = fallback_generate_spec(user_prompt)
        print("\n" + "="*50)
        print("  PARSED JSON SPEC")
        print("="*50)
        print(json.dumps(spec, indent=2))
        print("="*50)
        return spec
    
    if not raw_text:
        spec = fallback_generate_spec(user_prompt)
        return spec
    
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
    
    # Normalize spec metadata
    if "rooms" in spec and isinstance(spec["rooms"], list):
        bed_count = sum(1 for r in spec["rooms"] if r.get("type") == "bedroom")
        if "meta" not in spec or not isinstance(spec["meta"], dict):
            spec["meta"] = {}
        if bed_count > 0 and spec["meta"].get("bhk") != bed_count:
            spec["meta"]["bhk"] = bed_count
        spec["meta"]["total_rooms"] = len(spec["rooms"])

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
        if os.path.exists("dataset_index.pkl"):
            with open("dataset_index.pkl", "rb") as f:
                self.dataset = pickle.load(f)
        else:
            with open("resplan_specs.jsonl", "r") as f:
                self.dataset = [json.loads(line) for line in f]
        self.embeddings = np.load("prompt_embeddings.npy")
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"Loaded {len(self.dataset)} plans")
    
    def search(self, spec: dict, top_k: int = 200):
        from collections import Counter
        
        # Ensure total_rooms reflects the room count
        actual_total_rooms = len(spec.get("rooms", []))
        if "meta" in spec:
            spec["meta"]["total_rooms"] = actual_total_rooms
        spec_counts = Counter(r["type"] for r in spec.get("rooms", []))
        target_bhk = spec.get("meta", {}).get("bhk")
        
        # Stage 1: Rich semantic pseudo query with exact room counts
        desc_parts = [f"{target_bhk}BHK"]
        for t in ["bedroom", "bathroom", "balcony", "kitchen", "living"]:
            c = spec_counts.get(t, 0)
            if c > 0:
                desc_parts.append(f"{c} {t}")
        pseudo = " ".join(desc_parts)
        
        query_emb = self.embedder.encode([pseudo])
        sims = np.dot(self.embeddings, query_emb.T).flatten()
        
        # Candidate selection: prioritize candidates matching the target BHK
        bhk_mask = np.array([p["spec"]["meta"].get("bhk") == target_bhk for p in self.dataset])
        if np.any(bhk_mask):
            bhk_indices = np.where(bhk_mask)[0]
            bhk_sims = sims[bhk_indices]
            top_bhk_cands = bhk_indices[np.argsort(bhk_sims)[-top_k:]]
            general_cands = np.argsort(sims)[-top_k:]
            candidates = np.unique(np.concatenate([top_bhk_cands, general_cands]))
        else:
            candidates = np.argsort(sims)[-top_k:]
        
        # Stage 2: Structural scoring with room-count alignment & typed connectivity
        best_score, best_idx = -99999, candidates[0]
        
        for idx in candidates:
            cand = self.dataset[idx]["spec"]
            cand_counts = Counter(r["type"] for r in cand["rooms"])
            cand_total_rooms = len(cand["rooms"])
            cand_bhk = cand["meta"].get("bhk")
            score = 0
            
            # 1. Exact BHK matching (heavy penalty if wrong BHK)
            if target_bhk == cand_bhk:
                score += 50
            else:
                score -= 200
            
            # 2. Total room matching
            score += 25 * (actual_total_rooms == cand_total_rooms)
            
            # 3. Strict room-type count penalty (matches exact balconies, bathrooms, bedrooms)
            for t in set(spec_counts) | set(cand_counts):
                diff = abs(spec_counts.get(t, 0) - cand_counts.get(t, 0))
                score -= diff * 40
            
            # 4. Aspect ratio
            score -= abs(spec["meta"]["aspect_ratio"] - cand["meta"]["aspect_ratio"]) * 10
            
            # 5. Area distribution matching
            areas_a = {r["type"]: r["area_frac"] for r in spec["rooms"]}
            areas_b = {r["type"]: r["area_frac"] for r in cand["rooms"]}
            for t in areas_a.keys() & areas_b.keys():
                score -= abs(areas_a[t] - areas_b[t]) * 40
            
            # 6. Typed Adjacency matching (e.g. living connected to balcony via door)
            for edge_a in spec.get("adjacency", []):
                from_type_a = edge_a["from"].split("_")[0]
                to_type_a = edge_a["to"].split("_")[0]
                pair_a = tuple(sorted([from_type_a, to_type_a]))
                via_a = edge_a.get("via", "via_door")
                
                for edge_b in cand.get("adjacency", []):
                    from_type_b = edge_b["from"].split("_")[0]
                    to_type_b = edge_b["to"].split("_")[0]
                    pair_b = tuple(sorted([from_type_b, to_type_b]))
                    via_b = edge_b.get("via", "via_door")
                    
                    if pair_a == pair_b and ("door" in via_a and "door" in via_b):
                        score += 8
            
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
# 4. HTTP API SERVER (Bridges UI to Qwen Retrieval)
# ═══════════════════════════════════════════════════════════════════

class ResPlanAPIHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        if self.path == '/api/generate':
            content_length = int(self.headers.get('Content-Length', 0))
            body = self.rfile.read(content_length).decode('utf-8')
            try:
                data = json.loads(body) if body else {}
                prompt = data.get('prompt', '').strip()
                if not prompt:
                    self.send_response(400)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({'error': 'Prompt is required'}).encode('utf-8'))
                    return
                
                print(f"\n[API] 📥 Received prompt from Web UI: '{prompt}'")
                print("[API] [1/2] Generating architectural spec...")
                spec = generate_spec(prompt)
                print(f"[API] [2/2] Synthesizing floor plan layout for {spec.get('meta', {}).get('bhk', 1)}BHK...")
                match, score = GLOBAL_INDEX.search(spec)
                
                # Save to last_generated_plan.json
                try:
                    with open("last_generated_plan.json", "w") as f:
                        json.dump(match, f, indent=2)
                except Exception:
                    pass
                
                response_data = {
                    "success": True,
                    "plan_id": match.get("plan_id"),
                    "prompt": match.get("prompt"),
                    "spec": match.get("spec"),
                    "geometry_wkt": match.get("geometry_wkt"),
                    "score": round(score, 2)
                }
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(response_data).encode('utf-8'))
                print(f"[API] ✓ Floor plan layout generated successfully for Web UI\n")
            except Exception as e:
                print(f"[API Error]: {e}")
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': str(e)}).encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == '/api/plan':
            if os.path.exists("last_generated_plan.json"):
                try:
                    with open("last_generated_plan.json", "r") as f:
                        plan_data = json.load(f)
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(json.dumps({"success": True, "plan": plan_data}).encode('utf-8'))
                    return
                except Exception:
                    pass
            self.send_response(404)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'error': 'No plan generated yet'}).encode('utf-8'))
        elif self.path in ('/', ''):
            self.path = '/sample_output.html'
            super().do_GET()
        else:
            super().do_GET()


def start_server_in_background(index, preferred_ports=(8000, 8001, 5001, 8080)):
    global GLOBAL_INDEX
    GLOBAL_INDEX = index
    
    server = None
    active_port = None
    for port in preferred_ports:
        try:
            socketserver.TCPServer.allow_reuse_address = True
            server = socketserver.ThreadingTCPServer(("", port), ResPlanAPIHandler)
            active_port = port
            break
        except OSError:
            continue
            
    if server and active_port:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        print(f"\n🚀 Kattidam Web UI & API Server live at: http://localhost:{active_port}/sample_output.html")
        print(f"📡 API Endpoint active at: http://localhost:{active_port}/api/generate\n")
        return active_port
    else:
        print("Notice: Could not bind HTTP server to default ports (might already be running).")
        return None


# ═══════════════════════════════════════════════════════════════════
# 5. MAIN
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
        models = [m["name"] for m in r.json().get("models", [])]
        if MODEL in models:
            print(f"Ollama ready. Models: {models}")
        else:
            print(f"Notice: {MODEL} not found in Ollama. Will use intelligent NLP parser fallback.")
    except Exception as e:
        print(f"Notice: Ollama service not reachable ({e}). Will use intelligent NLP parser fallback.")
    
    # Load index
    index = PlanIndex()
    
    # Start web API server
    start_server_in_background(index)
    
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
    
    # Check if server-only mode requested or running non-interactively
    if "--server" in sys.argv or not sys.stdin.isatty():
        print("⚡ Kattidam AI Service & Web Server running in background mode.")
        print("   Press Ctrl+C to terminate.")
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            print("\nShutting down server...")
        return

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
            
        except EOFError:
            print("\n[Notice] Input stream closed. Server will continue running...")
            try:
                while True:
                    time.sleep(3600)
            except KeyboardInterrupt:
                break
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    print("\nGoodbye!")


if __name__ == "__main__":
    main()