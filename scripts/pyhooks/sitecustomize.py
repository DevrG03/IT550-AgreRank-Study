# Loaded automatically by every Python process started after `source scripts/env.sh` (PYTHONPATH).
# Pyserini 2.4 fetches topic/qrels/prebuilt-index metadata from raw.githubusercontent.com with urlopen() at every
# import; on our network a connect can hang forever (SYN_SENT) or time out, and detached jobs have no network at all.
# 1) default socket timeout (2026-11-15).  2) disk cache for those metadata URLs (2026-11-18): the first successful
# fetch is stored in ~/.cache/pyserini/urlcache/ and reused afterwards, so runs no longer need the network.
# The URLs are pinned to a commit (PREBUILT_INDEXES_COMMIT), so the cached content cannot go stale.
import hashlib
import io
import os
import socket
import urllib.request

socket.setdefaulttimeout(60)

_CACHE = os.path.expanduser("~/.cache/pyserini/urlcache")
_orig_urlopen = urllib.request.urlopen


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _cached_urlopen(url, *a, **kw):
    u = url if isinstance(url, str) else getattr(url, "full_url", None)
    if not u or "raw.githubusercontent.com/castorini" not in u:
        return _orig_urlopen(url, *a, **kw)
    path = os.path.join(_CACHE, hashlib.sha1(u.encode()).hexdigest())
    if os.path.exists(path):
        with open(path, "rb") as f:
            return _Resp(f.read())
    last = None
    for _ in range(3):
        try:
            with _orig_urlopen(url, *a, **kw) as r:
                data = r.read()
            os.makedirs(_CACHE, exist_ok=True)
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
            return _Resp(data)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


urllib.request.urlopen = _cached_urlopen
