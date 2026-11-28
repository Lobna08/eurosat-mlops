"""Tests de detect_device() : ordre mps -> cuda -> cpu et fallback MPS."""

import os
import subprocess
import sys

import pytest
import torch

from src.models import train


@pytest.fixture
def backends(monkeypatch):
    """Simule la disponibilite de MPS et CUDA sans dependre de la machine."""

    def _set(mps, cuda):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Fake GPU")

    return _set


def test_mps_prioritaire_sur_cuda(backends, capsys):
    backends(mps=True, cuda=True)
    device, name = train.detect_device()
    assert device.type == "mps"
    assert "MPS" in name
    assert "[train] device : mps" in capsys.readouterr().out


def test_cuda_si_pas_de_mps(backends):
    backends(mps=False, cuda=True)
    device, name = train.detect_device()
    assert device.type == "cuda"
    assert name == "Fake GPU"


def test_cpu_par_defaut(backends, capsys):
    backends(mps=False, cuda=False)
    device, name = train.detect_device()
    assert device.type == "cpu"
    assert name
    out = capsys.readouterr().out
    assert "[train] device : cpu" in out
    assert "MPS_FALLBACK" not in out


def _fallback_au_chargement(env):
    """Valeur de PYTORCH_ENABLE_MPS_FALLBACK vue au moment ou torch est importe,
    dans un interpreteur neuf (dans pytest, torch est deja importe)."""
    code = (
        "import builtins, os\n"
        "seen = []\n"
        "real = builtins.__import__\n"
        "def spy(name, *a, **k):\n"
        "    if name == 'torch' and not seen:\n"
        "        seen.append(os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK'))\n"
        "    return real(name, *a, **k)\n"
        "builtins.__import__ = spy\n"
        "import src.models.train\n"
        "print(seen[0])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


def test_fallback_mps_defini_avant_import_torch():
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_ENABLE_MPS_FALLBACK"}
    assert _fallback_au_chargement(env) == "1"


def test_fallback_mps_respecte_valeur_existante():
    env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "0"}
    assert _fallback_au_chargement(env) == "0"


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS absent (CI Linux, Docker)"
)
def test_mps_reel_sur_le_mac():
    device, _ = train.detect_device()
    assert device.type == "mps"
    assert (torch.ones(2, device=device) * 2).sum().item() == 4.0
