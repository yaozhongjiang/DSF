import os
import subprocess
import sys

from lorasteer.utils.hashing import stable_hash


def test_stable_hash_known_values():
    # CRC32 reference values; must never change, or reruns stop matching.
    assert stable_hash("fit") == 0x504C0B4B
    assert stable_hash("fit", 10_000) == stable_hash("fit") % 10_000
    assert 0 <= stable_hash("anything", 10_000) < 10_000


def test_stable_hash_identical_across_processes():
    code = "from lorasteer.utils.hashing import stable_hash; print(stable_hash('fit', 10_000))"
    outs = set()
    for salt in ("1", "2", "random"):
        env = dict(os.environ, PYTHONHASHSEED=salt)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        outs.add(out.stdout.strip())
    assert len(outs) == 1


def test_controller_has_no_builtin_hash():
    import inspect

    from lorasteer.attacks import controller

    assert "hash(stage)" not in inspect.getsource(controller).replace("stable_hash(stage", "")
