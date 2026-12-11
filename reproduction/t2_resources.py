"""Use the existing sampled disk monitor in the dedicated T2 run directory."""
from reproduction import h1_resources as resources
from reproduction.t2_select import WORK

if __name__=="__main__":
    import json
    path=WORK/"volume_samples.json"
    if path.exists():
        record=json.loads(path.read_text())
        record.setdefault("first_free_bytes",json.loads((WORK/"start.json").read_text())["first_free_bytes"])
        path.write_text(json.dumps(record,indent=2)+"\n")
    resources.WORK=WORK
    resources.main()
