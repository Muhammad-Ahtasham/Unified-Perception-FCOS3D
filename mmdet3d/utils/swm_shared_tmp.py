# mmdet3d/utils/swm_shared_tmp.py
import json, os, tempfile
from pathlib import Path
from typing import Any, Optional

def _ns_file(namespace: str) -> Path:
    tmpdir = Path(os.environ.get('XDG_RUNTIME_DIR', tempfile.gettempdir()))
    return tmpdir / f"swm_{namespace}_shared.json"

def _read_all(namespace: str) -> dict:
    p = _ns_file(namespace)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}

def _write_all(namespace: str, obj: dict) -> None:
    p = _ns_file(namespace)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)

def read_kv(namespace: str, key: str, default: Optional[Any] = None) -> Any:
    return _read_all(namespace).get(key, default)

def write_kv(namespace: str, key: str, value: Any) -> None:
    data = _read_all(namespace)
    data[key] = value
    _write_all(namespace, data)
