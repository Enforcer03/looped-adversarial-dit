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
