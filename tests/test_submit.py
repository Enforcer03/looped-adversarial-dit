import sys

import common

sys.path.insert(0, str(common.ROOT / "infra"))


def test_run_tests_then_deploys_then_spawns(monkeypatch, tmp_path):
    import submit

    calls = []
    monkeypatch.setattr(submit, "guard", lambda: calls.append("guard"))
    monkeypatch.setattr(submit, "JOBS", tmp_path / "jobs.json")
    real_run = submit.subprocess.run

    def fake_run(argv, **kw):  # git calls (git_env) go through; the modal CLI is recorded, not run
        if argv[0] == "git":
            return real_run(argv, **kw)
        calls.append(("sh", tuple(argv[1:]), kw.get("check")))

    monkeypatch.setattr(submit.subprocess, "run", fake_run)

    class _Call:
        object_id = "fc-test"

    class _Fn:
        def with_options(self, **kw):
            return self

        def spawn(self, script, args, env):
            calls.append(("spawn", script, tuple(args), env["LADV_GIT_SHA"]))
            return _Call()

    monkeypatch.setattr(submit.modal.Function, "from_name", lambda app, fn: _Fn())
    submit.run("t", "A100-80GB", ["models.py", "--check"])
    assert calls[0] == "guard"
    assert calls[1][0] == "sh" and calls[1][1][:2] == ("-m", "modal") and "deploy" in calls[1][1] and calls[1][2] is True
    assert calls[-1][:3] == ("spawn", "models.py", ("--check",))
    assert "fc-test" in (tmp_path / "jobs.json").read_text()


def test_shard_ranges_cover_the_range_contiguously():
    import submit

    assert submit.shard_ranges("0:2000", 4) == [(0, 500), (500, 1000), (1000, 1500), (1500, 2000)]
    r = submit.shard_ranges("200:1001", 3)
    assert r[0][0] == 200 and r[-1][1] == 1001 and all(a[1] == b[0] for a, b in zip(r, r[1:]))
    assert submit.shard_ranges("0:2", 5) == [(0, 1), (1, 2)]


def test_sweep_deploys_once_and_spawns_one_job_per_shard(monkeypatch, tmp_path):
    import submit

    calls, spawned = [], []
    monkeypatch.setattr(submit, "guard", lambda: calls.append("guard"))
    monkeypatch.setattr(submit, "deploy", lambda: calls.append("deploy"))
    monkeypatch.setattr(submit, "JOBS", tmp_path / "jobs.x.json")

    class _Call:
        object_id = "fc-x"

    class _Fn:
        def with_options(self, **kw):
            spawned.append(kw)
            return self

        def spawn(self, script, args, env):
            spawned.append((script, tuple(args), env.get("LADV_MAX_MINUTES")))
            return _Call()

    monkeypatch.setattr(submit.modal.Function, "from_name", lambda app, fn: _Fn())
    submit.sweep("s", "L4", ["exp.py", "--model", "b16"], "0:10", 2, cpu=2, mem_gb=8, max_minutes=30)
    assert calls == ["guard", "deploy"]
    assert spawned[0] == {"gpu": "L4", "cpu": 2, "memory": 8192, "timeout": 30 * 60 + 900}
    assert spawned[1] == ("exp.py", ("--model", "b16", "--ids", "0:5"), "30")
    assert spawned[3][1][-1] == "5:10"
    import json

    jobs = json.loads((tmp_path / "jobs.x.json").read_text())
    assert [j["name"] for j in jobs] == ["s-0-5", "s-5-10"] and jobs[0]["mem_gb"] == 8


def test_options_after_the_name_are_not_swallowed_into_the_script():
    import submit

    a, rest = submit.parse(["run", "data", "--gpu", "L4", "--cpu", "4", "--memory", "16", "--max-minutes", "45",
                            "--", "prepare_data.py", "--n", "200,2000", "--gpu", "x"])  # fmt: skip
    assert (a.name, a.gpu, a.cpu, a.memory, a.max_minutes) == ("data", "L4", 4.0, 16.0, 45.0)
    assert rest == ["prepare_data.py", "--n", "200,2000", "--gpu", "x"]  # script args may reuse option names
    a, rest = submit.parse(["sweep", "s", "--ids", "0:10", "--shards", "2", "--", "exp.py"])
    assert (a.ids, a.shards, rest) == ("0:10", 2, ["exp.py"])
