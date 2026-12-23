"""The recovery controller's generation kill trigger, with a fake clock, log and GPU."""

import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "experiments" / "recovery" / "scripts")
)

import run_local  # noqa: E402

BAR = "Shard 3/15 dataset 0:  26%|##5       | 64/250 [00:03<00:09, 20.1 examples/s]"


class Fake:
    """A shard whose log, GPU and liveness follow a script of (time, event)."""

    def __init__(self, bar_at=None, util=(), exits_at=None):
        self.now = 0.0
        self.bar_at, self.util, self.exits_at = bar_at, list(util), exits_at

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def log(self):
        loading = "Loading safetensors checkpoint shards: 100%\n"
        if self.bar_at is not None and self.now >= self.bar_at:
            return loading + BAR
        return loading

    def gpu(self):
        # One NVML sample every 0.5 s: (time, utilization).
        seen = [(t, u) for t, u in self.util if t <= self.now]
        if not seen:
            return None
        t, u = seen[-1]
        return {"timestamp": t, "gpu": 1, "gpu_util_pct": u, "power_w": 100 + 4 * u}

    def alive(self):
        return self.exits_at is None or self.now < self.exits_at

    def wait(self, shard=3, timeout=100.0):
        return run_local.wait_for_generation(
            shard,
            self.log,
            self.gpu,
            self.alive,
            timeout,
            util_timeout_seconds=10.0,
            clock=self.clock,
            sleep=self.sleep,
        )


def samples(start, stop, util):
    return [(start + 0.5 * i, util) for i in range(int((stop - start) / 0.5))]


def test_waits_for_bar_then_sustained_utilization():
    # Busy GPU during loading (CUDA graph capture) must not trigger: only after the bar.
    fake = Fake(
        bar_at=40.0,
        util=samples(0, 40, 90) + samples(40, 41, 10) + samples(41, 60, 98),
    )
    evidence = fake.wait()
    assert evidence["triggered"]
    assert evidence["processors_loaded_after_seconds"] == 40.0
    assert 41.5 <= evidence["triggered_after_seconds"] <= 42.5
    assert all(s["gpu_util_pct"] >= 50 for s in evidence["trigger_gpu_samples"])


def test_one_busy_sample_is_not_enough():
    fake = Fake(bar_at=1.0, util=[(1.0, 99), (1.5, 5), (2.0, 99), (2.5, 99)])
    evidence = fake.wait()
    assert evidence["triggered"]
    assert evidence["triggered_after_seconds"] >= 2.5


def test_idle_gpu_after_bar_is_not_a_trigger():
    evidence = Fake(bar_at=1.0, util=samples(0, 30, 3)).wait()
    assert not evidence["triggered"]
    assert "utilization" in evidence["reason"]


def test_shard_that_exits_first_is_not_a_trigger():
    evidence = Fake(bar_at=None, exits_at=5.0).wait()
    assert not evidence["triggered"]
    assert "exited" in evidence["reason"]


def test_other_shards_bar_does_not_match():
    assert not Fake(bar_at=1.0, util=samples(0, 30, 99)).wait(shard=13, timeout=5)[
        "triggered"
    ]


def test_rows_done_reads_last_progress_update():
    log = "Shard 3/15 dataset 0:   0%|  | 0/250 [00:00<?, ? examples/s]\r" + BAR
    assert run_local.rows_done(log, 3) == {"rows_done": 64, "rows_total": 250}
    assert run_local.rows_done("model loading", 3) is None


def test_run_phase_kills_during_generation_and_records_evidence(tmp_path, monkeypatch):
    import subprocess
    import time
    import types

    import experiments._shared.gpu_energy as gpu_energy

    class FakeMeter:
        def __init__(self, gpus, out_dir):
            self.summary = {"energy_wh": 0.0}

        @property
        def samples(self):
            # A new sample of a busy GPU 1 every 0.5 s, like the real meter's thread.
            t = int(time.monotonic() * 2) / 2
            return [{"timestamp": t, "gpu": 1, "gpu_util_pct": 97, "power_w": 560.0}]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    def fake_shard(args, condition, rep, wave_phase, shard, gpu_id):
        log = (
            run_local.run_dir(args.shared_root, condition, rep)
            / "raw_logs"
            / wave_phase
        )
        log.mkdir(parents=True, exist_ok=True)
        path = log / f"{run_local.pod_name(condition, rep, wave_phase, shard)}.log"
        script = (
            "import sys, time\n"
            "time.sleep(0.3)\n"
            f"print('Shard {shard}/3 dataset 0: 0%| | 0/250 [00:00<?]', end='\\r', flush=True)\n"
            "time.sleep(0.3)\n"
            f"print('Shard {shard}/3 dataset 0: 26%| | 64/250 [00:03<00:09]', end='\\r', flush=True)\n"
            f"time.sleep({30 if shard == 1 else 1})\n"
        )
        return subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=path.open("ab"),
            stderr=subprocess.STDOUT,
        )

    monkeypatch.setattr(gpu_energy, "GpuEnergyMeter", FakeMeter)
    monkeypatch.setattr(run_local, "launch_shard", fake_shard)
    args = types.SimpleNamespace(
        shared_root=str(tmp_path),
        gpu_ids="0,1",
        max_active_shards=2,
        kill_trigger="generation",
        wait_timeout_seconds=20,
    )
    started = time.monotonic()
    summary = run_local.run_phase(
        args, "fail_1", 1, "initial", [0, 1], [1], {"seconds": 0.5}
    )
    assert time.monotonic() - started < 25  # the target shard sleeps 30 s unless killed
    (event,) = summary["kill_events"]
    assert event["shard_id"] == 1 and event["gpu_id"] == "1"
    assert event["trigger"] == "generation" and event["triggered"]
    assert event["gpu_at_kill"]["gpu_util_pct"] == 97
    assert event["progress_at_kill"] == {"rows_done": 64, "rows_total": 250}
    assert event["shard_alive_at_kill"]
    assert (
        event["killed_after_launch_seconds"]
        >= event["triggered_after_launch_seconds"] + 0.5
    )
    assert summary["kill_trigger"] == "generation"


def test_rows_lost_at_kill_sums_progress_and_needs_it_for_every_kill():
    import extract_results

    phase = {"kill_events": [{"progress_at_kill": {"rows_done": 64}}] * 2}
    assert extract_results.rows_lost_at_kill([phase]) == 128
    assert extract_results.rows_lost_at_kill([{"kill_events": [{}]}]) is None
    assert extract_results.rows_lost_at_kill([{"kill_events": []}]) is None
