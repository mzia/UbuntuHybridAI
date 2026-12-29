# UbuntuHybridAI

**Run AI tasks locally on your Ubuntu PC—or pair any cloud model with local work protected by an on-device Privacy Gate.**

`UbuntuHybridAI` is the Ubuntu Linux counterpart to `MacHybridAI`. It pairs a **native GTK 4 + Libadwaita Ubuntu Desktop Studio** with a **zero-dependency Python Hybrid Compute Engine & Agentic CLI (`ubuntuhybrid` / `uh`)** that runs tasks **100% locally** or in **4-Station Hybrid Mode** with automatic on-device PII redaction and local restoration.

---

## Key Features

- **Native Ubuntu GTK 4 + Libadwaita Desktop App (`ubuntuhybrid-gui`)**: Built on Ubuntu's native `PyGObject` (`Gtk 4.0` + `Adw 1`) with 4 views: Hybrid Studio (4-Station Relay & Execution Receipt), Privacy Gate Sandbox, Ubuntu Hardware Profiler & Local AI, and Providers/XDG History settings.
- **Linux Hardware Profiler (`LinuxHardwareProfiler`)**: Zero-root detection of CPU topology, RAM & inference budget, **NVIDIA CUDA**, **AMD ROCm**, **Intel Xe/Arc DRM (`/dev/dri/renderD*`)**, **Linux NPU (`/dev/accel/accel*`)**, thermal zones (`/sys/class/thermal`), and PSI memory pressure (`/proc/pressure/memory`) with automatic thermal/RAM guardrails.
- **Linux-First Local AI Backends**: Supports **Ollama** (`127.0.0.1:11434`, default, with SSE token streaming), **llama.cpp server** (`8080`), **LM Studio** (`1234`), **vLLM** (`8000`), **LiteRT-LM**, local GGUF/safetensors folders (`~/Models`), and a deterministic zero-network offline fallback.
- **4-Station Hybrid Compute & Privacy Gate (`PIIGuardian`)**:
  1. **This Ubuntu PC**: Local file analysis & zero-cloud BM25 workspace RAG.
  2. **Privacy Gate**: Masks names, emails, phones, SSNs, Luhn-validated credit cards, API keys/secrets, IPv4 addresses, and custom sensitive terms into reversible tokens (`[PERSON_1]`, `[EMAIL_1]`, etc.).
  3. **Cloud Models**: Stateless reasoning (`store=false`) across Gemini, OpenAI, Anthropic Claude, OpenRouter, xAI Grok, Groq, DeepSeek, Mistral, Perplexity, Together, M365 Copilot Proxy, Custom/Azure endpoints, or Multi-Cloud Consensus Arena.
  4. **Result**: Restores real values locally from in-memory `PIIVault` and emits a SHA-256 Execution Receipt.
- **XDG-Compliant Zero-Cloud History & Supply-Chain Protection**: Stores chat history in `~/.local/share/ubuntuhybridai/history` (or Nextcloud/Syncthing/Google Drive sync folder) with optional encryption at rest (`SHA256-CTR-HMAC-SHA256`), auto-delete retention, and SHA-256 model lockfile verification (`~/.config/ubuntuhybridai/`).

---

## Quick Start on Ubuntu

### 1. Install CLI & GNOME Desktop Launcher (User-Local, No `sudo` Required)
```bash
chmod +x scripts/install_cli.sh
./scripts/install_cli.sh
```

### 2. Launch the Desktop App or CLI
```bash
# Native Ubuntu GTK4 + Libadwaita Desktop Studio
ubuntuhybrid-gui   # or: ubuntuhybrid gui

# Interactive Hybrid Agentic REPL
ubuntuhybrid       # or: uh

# Inspect your Ubuntu PC's CPU, GPU, NPU, RAM & local models
ubuntuhybrid hardware
ubuntuhybrid doctor

# One-shot tasks & Privacy Gate inspection
ubuntuhybrid inspect "Contact Jane Doe at jane@example.com with key sk-test1234567890abcdef"
ubuntuhybrid --mode local "list files"
ubuntuhybrid --mode hybrid --provider anthropic "Audit auth.py"

# OpenAI-compatible privacy proxy for IDEs (Cursor / Zed / Continue)
ubuntuhybrid proxy --port 8765
```

### 3. Build an Installable Ubuntu `.deb` Package
```bash
chmod +x scripts/build_deb.sh
./scripts/build_deb.sh
sudo apt install ./dist/ubuntuhybridai_1.0.0_all.deb
```

### 4. Run Unit & Privacy Gate Tests
```bash
PYTHONPATH=backend python3 -m unittest discover -s backend/tests -v
```

## License
MIT License — see [LICENSE](LICENSE).
