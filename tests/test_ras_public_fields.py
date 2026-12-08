"""What a published result row says about the error counters.

A report is published as it is written. These tests pin that its error fields carry no PCI bus address, kernel
timestamp, process id or kernel log text, that they do carry what the delta cannot (absolute counters, which sources
the system exposed, the events as data), and that the full snapshot stays untouched in the run's own ras.json.
"""
import json
import re
from pathlib import Path

import pantheon

GPU = "0000:01:00.0"
BRIDGE = "0000:00:01.1"
ROOT_PORT = "0000:00:01.0"
ADDRESS = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}", re.IGNORECASE)

XID = f"2026-09-12T18:48:41,341077+00:00 NVRM: Xid (PCI:{GPU[:-2]}): 79, pid=1234, name=python3, GPU has fallen off the bus"
AER_NONFATAL = f"2026-09-12T18:48:42,000000+00:00 pcieport {BRIDGE}: AER: Uncorrected (Non-Fatal) error received: {GPU}"
AER_CORRECTED = f"nvidia {GPU}: PCIe Bus Error: severity=Corrected, type=Physical Layer"


def counter(value, status="supported"):
    return {"status": status, "value": value, "unit": "count"}


def snapshot(retired=3, fatal_tlp=0, events=(), system=(), event_status="supported"):
    return {"sources": {
        "linux_pcie_aer": {
            "status": "supported", "detail": f"PCI BDF {GPU}", "event_status": event_status,
            "metrics": {
                f"{GPU}/aer_dev_fatal/TLP": counter(fatal_tlp),
                f"{BRIDGE}/aer_dev_correctable/BadTLP": counter(5),
                f"{ROOT_PORT}/aer_rootport_total_err_cor": counter(0),
            },
            "events": list(events), "system_events": list(system),
        },
        "vendor_ras": {"status": "supported", "metrics": {
            "retired_pages.sbe": counter(retired),
            "ecc.mode.current": {"status": "supported", "value": "Enabled", "unit": "state"},
            "pcie.lcrc": counter(None, "unsupported"),
            "pcie.replay": counter(0),
        }},
    }}


def test_the_gpu_and_the_ports_above_it_are_named_by_role_in_the_order_they_were_read():
    assert pantheon.pci_roles(snapshot()) == {GPU: "gpu", BRIDGE: "upstream1", ROOT_PORT: "upstream2"}
    assert pantheon.pci_roles({}) == {}


def test_a_bus_address_becomes_a_role_and_an_unknown_one_a_placeholder():
    roles = pantheon.pci_roles(snapshot())
    assert pantheon.redact_pci_addresses(f"{GPU}/aer_dev_fatal/TLP", roles) == "gpu/aer_dev_fatal/TLP"
    assert pantheon.redact_pci_addresses(f"{BRIDGE}/x", roles) == "upstream1/x"
    assert pantheon.redact_pci_addresses("nvme 0000:03:00.0: error", roles) == "nvme <pci-device>: error"
    # An Xid line spells the address without its function.
    assert pantheon.redact_pci_addresses(f"Xid (PCI:{GPU[:-2]}): 79", roles) == "Xid (PCI:gpu): 79"
    # A time of day is not an address.
    assert pantheon.redact_pci_addresses("at 18:48:41", roles) == "at 18:48:41"


def test_kernel_lines_in_a_row_are_reduced_to_their_kind():
    roles = pantheon.pci_roles(snapshot())
    details = [f"linux_pcie_aer.{GPU}/aer_dev_fatal/TLP +2", "vendor_ras.pcie.bad_tlp +4",
               f"PCIe AER: {XID}", f"PCIe AER: {AER_NONFATAL}", f"PCIe AER: {AER_CORRECTED}"]
    cleaned = pantheon.public_ras_details(details, roles)
    assert cleaned == ["linux_pcie_aer.gpu/aer_dev_fatal/TLP +2", "vendor_ras.pcie.bad_tlp +4",
                       "PCIe AER: NVRM: Xid 79", "PCIe AER: AER: Uncorrected (Non-Fatal) error",
                       "PCIe AER: AER: Corrected error"]
    text = " ".join(cleaned)
    assert not ADDRESS.search(text)
    for private in ("pid=", "python3", "2026-09-12", "fallen", "pcieport"):
        assert private not in text


def test_the_words_the_verdict_looks_for_survive_the_rewrite():
    # assess_gpu reads the RAS Error Delta text; an uncorrectable or poisoned event must still say so.
    for line, word in ((AER_NONFATAL, "uncorrect"), ("pcieport x: AER: Uncorrected (Fatal) error received", "fatal"),
                       ("PCIe Bus Error: poisoned TLP received", "poison")):
        (cleaned,) = pantheon.public_ras_details([f"PCIe AER: {line}"])
        assert word in cleaned.lower(), cleaned
    assert "uncorrect" not in pantheon.public_ras_details([f"PCIe AER: {AER_CORRECTED}"])[0].lower()


def test_a_line_that_names_no_severity_is_kept_without_its_time_or_address():
    line = f"2026-09-12T18:48:43,000000+00:00 pcieport {BRIDGE}: AER: aer_status: 0x00000000"
    (cleaned,) = pantheon.public_ras_details([f"PCIe AER: {line}"], pantheon.pci_roles(snapshot()))
    assert cleaned == "PCIe AER: pcieport upstream1: AER: aer_status: 0x00000000"


def test_counters_are_absolute_supported_numeric_and_nonzero_only():
    before, after = snapshot(retired=3, fatal_tlp=0), snapshot(retired=4, fatal_tlp=2)
    counters = pantheon.public_ras_counters(before, after, pantheon.pci_roles(after))
    assert counters["start"] == {"linux_pcie_aer.upstream1/aer_dev_correctable/BadTLP": 5, "vendor_ras.retired_pages.sbe": 3}
    assert counters["end"] == {"linux_pcie_aer.gpu/aer_dev_fatal/TLP": 2,
                               "linux_pcie_aer.upstream1/aer_dev_correctable/BadTLP": 5,
                               "vendor_ras.retired_pages.sbe": 4}
    assert not ADDRESS.search(json.dumps(counters))
    # Not a number, not supported, or zero: left out.
    assert "vendor_ras.ecc.mode.current" not in counters["end"] and "vendor_ras.pcie.lcrc" not in counters["end"]
    assert "vendor_ras.pcie.replay" not in counters["end"]
    assert pantheon.public_ras_counters({}, {}) == {"start": {}, "end": {}}


def test_sources_say_what_was_exposed_so_no_event_can_be_told_from_an_unreadable_log():
    exposed = pantheon.public_ras_sources(snapshot())
    assert exposed["vendor_ras"] == {"status": "supported", "counters": 3}      # sbe, replay, mode; lcrc is unsupported
    assert exposed["linux_pcie_aer"] == {"status": "supported", "counters": 3}
    assert exposed["kernel_log"] == {"status": "supported"}
    unreadable = pantheon.public_ras_sources(snapshot(event_status="unavailable"))
    assert unreadable["kernel_log"] == {"status": "unavailable"}
    assert pantheon.public_ras_sources({})["kernel_log"] == {"status": "unavailable"}


def test_events_are_data_with_a_scope_and_a_kind():
    delta = {"new_aer_events": [XID, AER_NONFATAL, AER_CORRECTED],
             "new_system_events": ["nvme 0000:03:00.0: PCIe Bus Error: severity=Uncorrected (Fatal)"]}
    assert pantheon.public_ras_events(delta) == [
        {"scope": "gpu", "kind": "xid", "code": 79},
        {"scope": "gpu", "kind": "aer", "severity": "uncorrected_nonfatal"},
        {"scope": "gpu", "kind": "aer", "severity": "corrected"},
        {"scope": "system", "kind": "aer", "severity": "uncorrected_fatal"},
    ]
    assert pantheon.public_ras_events({}) == []
    assert len(pantheon.public_ras_events({"new_aer_events": [XID] * 50})) == pantheon.MAX_PUBLIC_RAS_EVENTS


def test_a_result_row_carries_the_public_fields_and_ras_json_keeps_the_full_snapshot(tmp_path, monkeypatch):
    executable = tmp_path / "quiet"
    executable.write_text("#!/usr/bin/env python3\nprint('Throughput: 1.0 GB/s')\n", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setattr(pantheon, "BUILD_DIR", str(tmp_path))
    monkeypatch.setattr(pantheon, "TEST_REGISTRY", {"quiet": {"bin": "quiet", "args": [], "desc": "Quiet"}})
    snapshots = iter([snapshot(retired=3), snapshot(retired=3, fatal_tlp=2, events=[XID])])
    monkeypatch.setattr(pantheon, "collect_ras_snapshot", lambda *_args: next(snapshots))

    class Monitor:
        def start_collection(self, *_args):
            pass

        def stop_collection(self):
            return {0: {}}

    rows, _ = pantheon.execute_test("quiet", [0], 1, 1, "MOCK", str(tmp_path), Monitor())
    row = rows[0]

    assert row["RAS Status"] == "ERROR"          # an uncorrectable fatal TLP counter moved: unchanged by this
    public = json.dumps({key: row[key] for key in ("RAS Error Delta", "RAS Counters", "RAS Sources", "RAS Events")})
    assert not ADDRESS.search(public), public
    assert "gpu/aer_dev_fatal/TLP +2" in row["RAS Error Delta"] and "NVRM: Xid 79" in row["RAS Error Delta"]
    assert row["RAS Counters"]["start"]["vendor_ras.retired_pages.sbe"] == 3
    assert row["RAS Counters"]["end"]["linux_pcie_aer.gpu/aer_dev_fatal/TLP"] == 2
    assert row["RAS Sources"]["kernel_log"] == {"status": "supported"}
    assert row["RAS Events"] == [{"scope": "gpu", "kind": "xid", "code": 79}]

    full = json.loads(Path(row["RAS Report"]).read_text(encoding="utf-8"))
    assert f"{GPU}/aer_dev_fatal/TLP" in full["after"]["sources"]["linux_pcie_aer"]["metrics"]
    assert full["after"]["sources"]["linux_pcie_aer"]["events"] == [XID]


def test_the_summary_table_gets_the_structured_fields_as_json_text():
    row = {"Test Name": "quiet", "Score": 1.5, "RAS Counters": {"start": {"a.b": 3}, "end": {}},
           "RAS Sources": {"kernel_log": {"status": "supported"}}, "RAS Events": [{"scope": "gpu", "kind": "xid", "code": 79}]}
    (cell,) = pantheon.table_rows([row])
    assert cell["Test Name"] == "quiet" and cell["Score"] == 1.5
    for key in pantheon.RAS_STRUCTURED_FIELDS:
        assert isinstance(cell[key], str) and json.loads(cell[key]) == row[key], key
    assert isinstance(row["RAS Counters"], dict), "the report keeps the structure; only the table is flattened"
    assert pantheon.RAS_STRUCTURED_FIELDS == ("RAS Counters", "RAS Sources", "RAS Events")
