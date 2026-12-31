<p align="center">
  <strong><a href="https://zeta.paradoxresearch.dev/">Research Dashboard at https://zeta.paradoxresearch.dev/</a></strong>
</p>

# Zeta compute clients

Worker and compute engine for searching Riemann zeta zeros on the critical line. Run all commands from this directory so `zeta_worker.py` can import `zeta_engine.py`.


## Setup

Requires Python 3.10+.

Create and activate a virtual environment (recommended), then install dependencies.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Windows (Command Prompt)**

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

Optional CUDA GPU and high-precision extras (after the venv is active):

```bash
pip install -r cuda_requirements.txt
```


## Run

Default server: `https://zeta.paradoxresearch.dev`.  
First run auto-registers and saves credentials (`worker_id`, `api_key`, `server_url`) to `worker_config.json`. Keep `api_key` private.

```bash
python zeta_worker.py                                # Run the worker
```

`Ctrl+C` / `SIGTERM` finishes and submits the current Tier 1 batch before exiting.

### Flags
```bash
python zeta_worker.py --name my-worker               # Tier 1 bulk sweep (default)
python zeta_worker.py --tier 2                       # Tier 2 high-precision inspector
python zeta_worker.py --cpu                          # Force NumPy CPU backend
python zeta_worker.py --once                         # Run one task and exit
python zeta_worker.py --name my-worker --invite CODE # Invite-gated server
```

## Direct engine use

`zeta_engine.py` exposes `sweep_window_tier1(t_start, t_end, ...)` and `inspect_window_tier2(t_start, t_end, ...)` (plus `HAS_CUPY` / `HAS_FLINT`). Both take decimal strings and return a dict with `zeros_found`, `anomalies`, `turing_verified`, and `telemetry`.

```python
from zeta_engine import sweep_window_tier1

result = sweep_window_tier1("1000.0", "1001.0", prefer_gpu=False)
print(result["zeros_found"], result["telemetry"])
```


## License

Copyright (c) 2026 **Cygnus Codeworks**.

This repository is **source-available** (not open-source under MIT/Apache). You are welcome to read and audit the math, run the worker to contribute compute to the official Paradox Research network, and submit pull requests. **Commercial use, use for personal/monetary gain, and operating competing or forked distributed computing networks are prohibited without prior written permission.**

See [`LICENSE`](./LICENSE) for the full terms.