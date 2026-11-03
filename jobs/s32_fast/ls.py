"""Every file under /content/out with its sha256 (vm_sync's listing)."""

import os
import subprocess

for root, _, names in os.walk("/content/out"):
    for n in sorted(names):
        if not n.endswith((".sha256", ".tmp")) and not n.startswith("._"):  # macOS AppleDouble
            f = os.path.join(root, n)
            sha = subprocess.run(["sha256sum", f], capture_output=True, text=True).stdout[:64]
            print("FILE", os.path.relpath(f, "/content/out"), sha)
