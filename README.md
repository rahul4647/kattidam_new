# Kattidam Floor Plan Generator & Structural Column Engine

An AI-driven architectural floor plan specification generator, semantic retrieval system, and structural column planning engine.

## 🏗 Features

- **AI Spec Generation**: Converts natural language floor plan prompts (e.g. *"Design a 2BHK with living room, kitchen, 2 bedrooms..."*) into structured geometric JSON schemas using local LLMs (Qwen 2.5 via Ollama).
- **Semantic Retrieval (RAG)**: Indexes and retrieves nearest matching floor plan geometries and room topologies using Sentence Transformers and spatial embedding indices.
- **Structural Column Planner**: Automated column placement engine implementing structural engineering heuristics (room corner placements, maximum beam span checks, alignment snapping, wall load bearing optimization).
- **Interactive 2D & 3D Renderers**:
  - `sample_output.html` / `plan_renderer.html`: Interactive 2D floor plan rendering with column overlays, dimension lines, and room topology graphs.
  - `floor_plan_3d.html`: 3D architectural viewer for walls, columns, doors, and rooms.
- **Local Dev Server**: Node.js static preview server for immediate visual inspection.

## 🚀 Quick Start

### 1. Requirements

- Python 3.10+
- Node.js 18+
- [Ollama](https://ollama.ai/) with `qwen2.5:7b` (or preferred Qwen model)

### 2. Setup

```bash
# Clone the repository
git clone https://github.com/rahul4647/kattidam_new.git
cd kattidam_new

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Running

Start Ollama:
```bash
ollama run qwen2.5:7b
```

Run the floor plan generator & retrieval script:
```bash
python qwen_test.py
```

Start the preview server:
```bash
node server.js
```
Open `http://localhost:3456/sample_output.html` in your browser.

## 📂 Project Structure

- `qwen_test.py`: Ollama Qwen inference, specification parsing, and dataset retrieval pipeline.
- `resplan_utils.py`: Utilities for geometric parsing, room polygon manipulation, and plotting.
- `columnPlanner.js` / `columnPlannerBrowser.js`: Structural column placement algorithm and rule engine.
- `plan_renderer.html` / `column_engine.html`: HTML5 Canvas & SVG renderers.
- `floor_plan_3d.html`: 3D visualizer using Three.js / WebGL.
- `server.js`: Lightweight HTTP preview server.
