"""Container health check: exits 0 when /health answers 200, otherwise 1."""

import os
import sys
import urllib.request

port = os.getenv("PORT", "7860")
url = f"http://127.0.0.1:{port}/health"

try:
    with urllib.request.urlopen(url, timeout=5) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception as exc:  # noqa: BLE001 - any failure means unhealthy
    print(f"Health check failed: {exc}", file=sys.stderr)
    sys.exit(1)
