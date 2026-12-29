"""Keep in-process paper text and sidecar snapshots coherent during refreshes."""

import threading

# Disk operations only. Never hold across a network request or an await.
CACHE_LOCK = threading.RLock()
