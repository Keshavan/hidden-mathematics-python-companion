# History chapter: code listings

Author: Keshavan Thiagaraja

These are the ten Python scripts from the Volume 1 chapter *The History of Machine Learning: Neurons, CUDA, and the AlexNet Moment* (the "Hands-On" sections). The book itself contains no code. Each script is the book's listing, with line breaks repaired so that it runs. Small intent fixes are listed below.

## Setup (once)

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment, then install the packages:

   ```
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   You can install only what one script needs, using the table below.
3. Scripts marked "Ollama" need [Ollama](https://ollama.com) installed and running, plus the models:

   ```
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

Run every script from inside this folder.

## The scripts

| File | What it does | Needs | Run |
|---|---|---|---|
| `local_rag.py` | Reads `sample.pdf`, embeds each page, retrieves the 2 best pages for a question and has a local LLM answer from them only. | Ollama, `ollama chromadb pypdf`, a PDF named `sample.pdf` in this folder | `python local_rag.py` |
| `web_agent.py` | Gives a local Ollama agent a DuckDuckGo search tool for live facts. | Ollama, internet, `ollama ddgs` | `python web_agent.py` |
| `crew_demo.py` | Two CrewAI agents (researcher and writer) produce a short briefing. | Ollama, `crewai` | `python crew_demo.py` |
| `mcp_agent.py` | Python MCP client that starts the official Filesystem server and lets Ollama call its tools. | Ollama, Node.js (`npx`), `mcp ollama`, a folder named `my_folder` here | `mkdir my_folder` then `python mcp_agent.py` |
| `gradio_chat.py` | Chat web app for a local model with a temporary public share link. | Ollama, `gradio ollama` | `python gradio_chat.py` |
| `app.py` | Streamlit workspace: chat plus a text-file uploader used as context. | Ollama, `streamlit ollama` | `streamlit run app.py` |
| `pdf_chatbot_pro.py` | Streaming PDF chatbot with page-number citations. Attach a PDF with the paperclip icon. | Ollama, `gradio ollama chromadb pypdf` | `python pdf_chatbot_pro.py` |
| `reasoning_loop.py` | Draft, critique, refine loop that mimics test-time reasoning. | Ollama, `ollama` | `python reasoning_loop.py` |
| `actor_critic_loop.py` | Actor and Critic loop with a cap of 4 attempts, stops when the Critic replies APPROVED. | Ollama, `ollama` | `python actor_critic_loop.py` |
| `humanoid_ppo.py` | Trains a 3D MuJoCo Humanoid with PPO on 8 parallel environments for 2 million steps (about 10 to 15 minutes on a multi-core CPU). Saves `ppo_humanoid3d.zip`. | `gymnasium[mujoco] stable-baselines3` | `python humanoid_ppo.py` |

## Notes on the repaired listings

- `pdf_chatbot_pro.py`: in the printed listing the "attach a PDF first" message was split across two lines, so it was not valid in that form. It is now one string.
- `humanoid_ppo.py`: the chapter text says the 8 environments run with `SubprocVecEnv`. The listing did not select it, so `vec_env_cls=SubprocVecEnv` is added to match the text.
- `mcp_agent.py`: newer `mcp` releases name the tool schema `input_schema`; older ones use `inputSchema`. The script accepts both.
- `gradio_chat.py` uses `share=True`, which creates a temporary public link to your local model. Change it to `demo.launch()` to keep it private.

## Smoke commands from the chapter

```
pip install mujoco
python -m mujoco.viewer
```

Opens MuJoCo's built-in interactive 3D viewer.

## How these were checked

Every file passes `python -m py_compile`. They were run against a stand-in local Ollama server (so no model download was needed) and the real libraries: `local_rag.py`, `web_agent.py`, `reasoning_loop.py`, `actor_critic_loop.py`, `mcp_agent.py` (with the real Filesystem MCP server), `app.py` (Streamlit test harness), `pdf_chatbot_pro.py` (index, citation and error paths), `gradio_chat.py` (server starts) and `humanoid_ppo.py` (shortened to 2,048 steps on 2 environments). `crew_demo.py` imports and builds its agents and crew; a full run needs a real Ollama model. Answer quality with real `llama3.2` was not evaluated. Results depend on your Ollama version and models.
