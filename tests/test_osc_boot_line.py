"""A firmware _OSC boot line is not a PCIe error event."""
import importlib.util
import pathlib
import types

_spec = importlib.util.spec_from_file_location(
    "pantheon", pathlib.Path(__file__).resolve().parents[1] / "pantheon.py")
pantheon = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pantheon)

OSC = "acpi PNP0A08:00: _OSC: platform does not support [SHPCHotplug AER LTR DPC]"
REAL = "nvidia 0000:01:00.0: PCIe Bus Error: severity=Corrected"


def test_osc_line_is_not_an_event(monkeypatch):
    fake = types.SimpleNamespace(returncode=0, stderr="", stdout=OSC + "\n" + REAL + "\n")
    monkeypatch.setattr(pantheon.subprocess, "run", lambda *a, **k: fake)
    events, error = pantheon.linux_aer_events()
    assert error == "" and events == [REAL]
