#!/usr/bin/env python3
"""
Ad-hoc contract verification for stub_app.py against fastapi_app.py.

Checks that the mock backend exposes the same endpoints and the same
PredictionResponse schema as the real inference backend, and that it behaves
correctly live (200 on valid image, 400 on non-image).

This is NOT a formal test suite (the project has none); it is a targeted
verification of the one file added in this session. It boots its own uvicorn
on a throwaway port, traces through it, and shuts it down.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import time

PROJECT = "/home/yash/Documents/IBM Project"
REAL = os.path.join(PROJECT, "fastapi_app.py")
STUB = os.path.join(PROJECT, "stub_app.py")
VENV_PY = os.path.join(PROJECT, ".venv", "bin", "python")
PORT = 8902

failures = []


def check(name, cond, detail=""):
    print(f"[{'OK ' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(name)


REAL_SRC = open(REAL).read()
STUB_SRC = open(STUB).read()


def model_field_names(src):
    block = src.split("class PredictionResponse(BaseModel):", 1)[1].split("\n\n", 1)[0]
    return [l.split(":")[0].strip() for l in block.splitlines()
            if l.strip() and not l.strip().startswith("#")]


# 1) Response schema must match the real backend exactly.
real_fields = model_field_names(REAL_SRC)
stub_fields = model_field_names(STUB_SRC)
check("predict schema field names match real backend", real_fields == stub_fields,
      f"real={real_fields} stub={stub_fields}")

# 2) Endpoints exposed must match. (/predict decorator carries response_model=, so
#    match the decorator prefix rather than the full ")"-terminated string.)
for pat in ("@app.get(\"/\")", "@app.get(\"/health\")", "@app.post(\"/predict\""):
    esc = re.escape(pat)
    check(f"real backend has endpoint {pat!r}", re.search(esc, REAL_SRC) is not None)
    check(f"stub backend has endpoint {pat!r}", re.search(esc, STUB_SRC) is not None)

# 3) Live behaviour against a fresh uvicorn on a throwaway port.
tmpdir = tempfile.mkdtemp(prefix="hermes-verify-")
png = os.path.join(tmpdir, "mri.png")
subprocess.run([VENV_PY, "-c",
                "from PIL import Image; Image.new('L',(64,64),100).save('" + png + "')"],
               check=True)

proc = subprocess.Popen([VENV_PY, "-m", "uvicorn", "stub_app:app",
                         "--host", "127.0.0.1", "--port", str(PORT)],
                        cwd=PROJECT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(3)


def req(*args):
    return subprocess.run(["curl", "-s", "-w", "\n%{http_code}", *args],
                          capture_output=True, text=True)


def body_status(res):
    parts = res.stdout.rsplit("\n", 1)
    return "\n".join(parts[:-1]), parts[-1].strip()


try:
    hb, hc = body_status(req(f"http://127.0.0.1:{PORT}/health"))
    check("live GET /health -> 200 & healthy", hc == "200" and json.loads(hb) == {"status": "healthy"},
          f"http {hc} {hb}")

    rb, rc = body_status(req(f"http://127.0.0.1:{PORT}/"))
    check("live GET / -> 200 & status ok", rc == "200" and json.loads(rb).get("status") == "ok",
          f"http {rc}")

    gb, gc = body_status(req("-F", f"file=@{png};type=image/png", f"http://127.0.0.1:{PORT}/predict"))
    gj = json.loads(gb)
    check("live POST /predict (valid png) -> 200 & all schema fields",
          gc == "200" and set(gj) == set(real_fields), f"http {gc} {gb}")
    check("live POST /predict -> numeric metrics populated",
          isinstance(gj.get("tumor_area_percent"), (int, float))
          and isinstance(gj.get("classifier_confidence_percent"), (int, float)), str(gj))
    check("live POST /predict -> class_probabilities maps 5 names",
          isinstance(gj.get("class_probabilities"), dict)
          and len(gj.get("class_probabilities")) == 5, str(gj.get("class_probabilities")))

    bad = os.path.join(tmpdir, "bad.txt")
    open(bad, "w").write("not an image")
    _, bc = body_status(req("-F", f"file=@{bad};type=text/plain", f"http://127.0.0.1:{PORT}/predict"))
    check("live POST /predict (non-image) -> 400", bc == "400", f"http {bc}")
except Exception as e:  # noqa: BLE001
    check("live checks ran without transport error", False, f"err={e}")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    shutil.rmtree(tmpdir, ignore_errors=True)

print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED")
raise SystemExit(1 if failures else 0)