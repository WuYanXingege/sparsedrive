"""Serial entry. Never import validation or C evaluation jobs."""

from .common import *
import subprocess


def stage(name):
    if name == "preflight":
        audit()
    elif name == "historical":
        if not (D / "historical_audit.csv").exists():
            historical()
    elif name in ("check", "export"):
        from .export import export

        if name == "check" and all(
            (W / ("test" + s["scene"] + ".json")).exists() for s in scenes[:2]
        ):
            return
        if name == "export":
            assert all(
                (W / ("test" + s["scene"] + ".json")).exists() for s in scenes[:2]
            )
        export(name == "check")
    elif name == "support":
        from .support import support

        if not (W / "cohort.pkl").exists() or not (D / "export.json").exists():
            support()
        if not read(D / "export.json")["passed"]:
            atomic(D / "decision.json", dict(decision="INSUFFICIENT_DYNAMIC_SUPPORT"))
    elif name in ("smoke", "fit", "oof", "intervene", "baseline", "score", "decide"):
        assert read(D / "export.json")["passed"]
        if name in ("baseline", "score"):
            from .score import score

            score(name == "baseline")
        if name == "smoke":
            assert "A0" in read(D / "native.json")
            from .heads import smoke

            if not (
                (W / "smoke.ok").exists()
                or ((W / "0-0-R.pt").exists() and (D / "smoke.json").exists())
            ):
                smoke()
                atomic(W / "smoke.ok", dict(P=P))
        if name == "fit":
            from .heads import fit

            fit()
        if name in ("oof", "intervene"):
            from .predict import oof

            oof()
        if name == "decide":
            from .stats import stats

            stats()
    elif name in ("replicate", "internal"):
        result = read(D / "decision.json")
        assert result["decision"] != "TRIGGER_D3", "D3 must be completed before C"
        print("NOT_TRIGGERED")
    elif name == "checks":
        from .checks import checks

        checks()
    elif name in ("report", "verify"):
        from .report import archive

        archive(name == "verify")
    else:
        raise ValueError(name)


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "run":
        for (
            key
        ) in "preflight historical check export support baseline smoke fit oof score decide replicate internal report verify checks".split():
            if key == "baseline" and not read(D / "export.json")["passed"]:
                break
            with (W / (key + ".log")).open("a") as f:
                subprocess.run(
                    [
                        "/usr/bin/time",
                        "-v",
                        sys.executable,
                        "-u",
                        "-m",
                        __package__,
                        key,
                    ],
                    stdout=f,
                    stderr=f,
                    check=True,
                )
    else:
        stage(name)
