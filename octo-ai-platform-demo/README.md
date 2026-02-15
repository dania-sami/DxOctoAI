# Octo AI Platform Demo (Local-Only) • Built by Dania

This is a small, polished demo that shows how I think about building **production-ready GenAI systems**: knowledge retrieval, prompt assembly, agent workflows, and the AI Ops layer that makes it safe and scalable.

It is intentionally **local-only**. No APIs. No network calls. You can open it in a browser and everything runs on your machine.

## What you can do in the demo

### 1) Knowledge Base and Retrieval (RAG)
- Choose seed documents or add your own document text
- Chunk with overlap
- Build a lightweight retrieval index (TF-IDF in browser)
- Retrieve top chunks for any question

### 2) Assistant and Agent Workflow
- Ask questions about billing, meters, complaints, or platform behavior
- Toggle **Agent workflow** to run: plan → retrieve → draft → verify → finalize
- Toggle **Show retrieval** to see which chunks grounded the response

### 3) Prompt Studio
- Edit the platform system prompt
- Select tone and verbosity
- See token estimate update in real time

### 4) AI Ops, Evals, Observability
- Trace id per run
- Latency, token estimate, and cost estimate
- Simple eval signals (relevance, grounding, safety)
- Export run logs to JSON

## Run it

### Option A (fastest)
1. Download the project folder
2. Open `index.html` in your browser

### Option B (recommended)
Use a tiny local server (avoids any browser file restrictions):

```bash
python3 -m http.server 8080
```

Then open:
`http://localhost:8080`

## Notes on design choices
- The UI is built to feel like a modern internal platform: glass panels, chips, logs, and a futuristic canvas background.
- The “assistant” response in this demo is a deterministic synthesizer so the project is runnable without external dependencies. The structure mirrors a real RAG system: retrieve → assemble prompt → generate → evaluate → observe.
- The run log format is intentionally structured so it can map cleanly to real telemetry tools.

## Folder structure
- `index.html` UI layout
- `style.css` futuristic styling
- `script.js` chunking, retrieval, “agent” steps, evals, observability, and canvas background

Regards,  
Dania
