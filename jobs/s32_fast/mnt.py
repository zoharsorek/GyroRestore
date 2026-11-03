"""VM side: is the Drive data folder mounted (launch_gated.sh / mountwait.sh)?"""

import os

print("MOUNT", os.path.isdir("/content/drive/MyDrive/s32fast"))
