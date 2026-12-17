"""The report says why a workload failed, and the verdict uses it."""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "pantheon", pathlib.Path(__file__).resolve().parents[1] / "pantheon.py")
pantheon = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pantheon)


def _row(test, **extra):
    row = {"Test Name": test, "GPU ID": 0, "Score": 1.0, "Unit": "GB/s",
           "Max Temp (C)": 60, "Max Mem Temp (C)": 0, "Throttle Time (s)": 0,
           "Limit Reason": "None", "RAS Status": "CLEAN"}
    row.update(extra)
    return row


def _failed(test, kind, exit_code=1, detail=""):
    return _row(test, Score=0.0, Unit="ERR", Status="FAIL",
                **{"Failure Kind": kind, "Exit Code": exit_code, "Failure Detail": detail})


MISMATCH_OUT = (
    "[PANTHEON] Running INT32 Arithmetic Verification Pass...\n"
    "[SDC FAULT][INT_VIRUS] ALU Error! TID: 4242 | Exp: 0x22f45148 | Act: 0x22f65148 | XOR: 0x00020000\n"
    "Verification: FAIL (1 errors)\n")


def test_mismatch_is_classified_as_miscompare():
    info = pantheon.classify_failure(MISMATCH_OUT, "", 1)
    assert info["Failure Kind"] == "miscompare"
    assert info["Exit Code"] == 1
    assert "TID: 4242" in info["Failure Detail"]
    assert "Verification: FAIL" in info["Failure Detail"]


def test_verification_fail_with_clean_exit_is_still_miscompare():
    info = pantheon.classify_failure("Throughput: 3 GB/s\nVerification: FAIL (2 errors)\n", "", 0)
    assert info["Failure Kind"] == "miscompare"


def test_cuda_error_is_an_abort_and_keeps_the_last_stderr_lines():
    err = "noise\nCUDA error 2 (out of memory) at memory_read.cpp:201\n"
    info = pantheon.classify_failure("[PANTHEON] GPU 0: Memory READ\n", err, 1)
    assert info["Failure Kind"] == "abort"
    assert "out of memory" in info["Failure Detail"]


def test_signal_is_named():
    info = pantheon.classify_failure("", "", -9)
    assert info["Failure Kind"] == "abort"
    assert info["Exit Code"] == "signal SIGKILL"


def test_zero_throughput_with_clean_exit_is_invalid():
    info = pantheon.classify_failure("Throughput: 0 GB/s\n", "", 0)
    assert info["Failure Kind"] == "invalid"


def test_detail_is_bounded_and_has_no_home_directory():
    err = "error in /home/someone/build/x: " + "y" * 2000
    info = pantheon.classify_failure("", err, 1)
    assert len(info["Failure Detail"]) <= pantheon.FAILURE_DETAIL_CHARS
    assert "/home/someone" not in info["Failure Detail"]


def test_compute_miscompare_is_a_fault_not_did_not_complete():
    rows = [_row("memory_read"), _failed("voltage", "miscompare", detail="[SDC FAULT][COMPUTE_VIRUS] ALU Error! TID: 1337")]
    verdict = pantheon.assess_gpu(rows, 0, "X")
    assert verdict["verdict"] == "FAULT"
    assert verdict["findings"]["miscompare"] == ["voltage"]
    assert verdict["findings"]["incomplete"] == []
    assert "returned wrong data" in verdict["reasons"][0]


def test_aborted_memory_diagnostic_is_watch_not_fault():
    rows = [_row("memory_read"), _failed("march_test", "abort", exit_code=1, detail="CUDA error 2 (out of memory)")]
    verdict = pantheon.assess_gpu(rows, 0, "X")
    assert verdict["verdict"] == "WATCH"
    assert verdict["findings"]["aborted"] == ["march_test"]
    assert verdict["findings"]["faults"] == []
    assert "march_test (abort, exit 1)" in verdict["reasons"][0]


def test_memory_diagnostic_miscompare_is_still_a_fault():
    rows = [_row("memory_read"), _failed("march_test", "miscompare", detail="Verification: FAIL (288 march errors over 6 passes)")]
    assert pantheon.assess_gpu(rows, 0, "X")["verdict"] == "FAULT"


def test_rows_without_a_failure_kind_keep_the_old_rule():
    old_diag = _row("galpat", Score=0.0, Unit="ERR", Status="FAIL")
    old_compute = _row("voltage", Score=0.0, Unit="ERR", Status="FAIL")
    assert pantheon.assess_gpu([_row("memory_read"), old_diag], 0, "X")["verdict"] == "FAULT"
    assert pantheon.assess_gpu([_row("memory_read"), old_compute], 0, "X")["verdict"] == "WATCH"


def test_peer_copy_miscompare_stays_an_interconnect_finding():
    rows = [_row("memory_read"), _failed("p2p_matrix", "miscompare", detail="x")]
    verdict = pantheon.assess_gpu(rows, 0, "X")
    assert verdict["verdict"] == "WATCH"
    assert verdict["findings"]["miscompare"] == []


def test_clean_rows_are_healthy():
    assert pantheon.assess_gpu([_row("memory_read"), _row("voltage")], 0, "X")["verdict"] == "HEALTHY"
