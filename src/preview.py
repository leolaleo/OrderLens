"""Start a Streamlit preview in a hosted notebook."""

import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen


def preview_orderlens():
    global _orderlens_server
    try:
        from google.colab import output
    except ImportError:
        print("python -m streamlit run app/app.py")
        print("Open http://localhost:8501 while that command is running.")
        return

    required = [
        "app/app.py",
        "reports/results.json",
        "reports/artifacts/orders.parquet",
        "reports/artifacts/model.joblib",
        "reports/artifacts/test_features.parquet",
        "reports/artifacts/test_predictions.parquet",
    ]
    missing = [p for p in required if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(
            "Run training and save results first. Missing " + ", ".join(missing)
        )

    # Refresh this notebook's server so an old process cannot keep stale settings.
    previous = globals().get("_orderlens_server")
    if isinstance(previous, subprocess.Popen) and previous.poll() is None:
        previous.terminate()
        try:
            previous.wait(timeout=8)
        except subprocess.TimeoutExpired:
            previous.kill()
            previous.wait(timeout=5)

    # Use another loopback port if 8501 already belongs to another application.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", 8501))
        except OSError:
            sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    # Colab forwards a different Host header. Allow only this preview's HTTPS
    # origin in addition to Streamlit's defaults. Keep CORS and XSRF enabled.
    url = output.eval_js(f"google.colab.kernel.proxyPort({port}, {{cache: false}})")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise RuntimeError(
            "No HTTPS preview address. Reconnect to hosted Colab and run this cell again."
        )
    origin = f"https://{parsed.netloc}"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app/app.py",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        f"--server.corsAllowedOrigins={origin}",
    ]
    log_path = Path("orderlens_streamlit.log")
    with log_path.open("w", encoding="utf-8") as log_file:
        _orderlens_server = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    for _ in range(60):
        if _orderlens_server.poll() is not None:
            raise RuntimeError(log_path.read_text(errors="replace")[-2000:])
        try:
            with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as response:
                if response.status == 200 and response.read().strip() == b"ok":
                    break
        except OSError:
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("Streamlit startup timed out. Check orderlens_streamlit.log.")
    print("Streamlit is running. Keep Colab connected.")
    output.serve_kernel_port_as_iframe(port, height=900, cache_in_notebook=False)
