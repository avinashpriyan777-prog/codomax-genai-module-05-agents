# Autonomous Task & Knowledge AI Agent — Module 05

**Program:** Codomax Generative AI Internship — Module 05  
**Topic:** AI Agents, Tools & Automation  

## Chatbot vs. AI Agent
| Dimension | Standard Chatbot | AI Agent |
|---|---|---|
| Execution | Single prompt → single response | Iterative loop (`Understand → Decide → Tool → Process → Respond`) |
| Capabilities | Text generation from parametric weights | Calls functions, queries databases, invokes external APIs |
| Memory & State | Chat transcript only | Tracks structured task state, tool observations, and persistent DB memory |
| Control | Static | Dynamic planning with safety limits (`max_steps`, allowlists) |

## Agent Workflow Loop
```mermaid
flowchart LR
    U[Understand Task] --> D[Decide Action]
    D -->|Tool Needed| T[Use Tool]
    T --> P[Process Result & Update State]
    P --> D
    D -->|Goal Complete| R[Respond to User]
```

## Tools Connected
1. **SQLite Knowledge & Task DB (`query_tasks`, `create_task`):** Persistent database storage for multi-step task workflows.
2. **Safe Math Evaluator (`calculate`):** AST-based arithmetic engine (no unsafe `eval`).
3. **External API Fetcher (`fetch_github_repo_info`):** Queries live GitHub REST API for repository stats with graceful timeout/offline fallback.

## Safety & Limitations
- **Tool Allowlist:** Only registered tools with typed arguments can execute.
- **Step Budget (`max_steps=5`):** Prevents infinite reasoning/tool loops and runaway API spend.
- **Input Sanitization:** Blocks dangerous shell/code injection patterns before tool execution.

## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env  # Optional: add GEMINI_API_KEY or OPENAI_API_KEY (runs offline planner without keys)
python cli_agent.py
python -m unittest discover -s tests
```
