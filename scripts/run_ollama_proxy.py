"""Silent startup entrypoint for the local Ollama Bearer-auth proxy.

Loads LOCAL_LLM_API_KEY from the repository's .env file and starts
scripts/ollama_tunnel_proxy.py on 127.0.0.1:11435. Designed to be launched via
pythonw.exe from the Windows Startup folder.
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

from scripts.ollama_tunnel_proxy import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
