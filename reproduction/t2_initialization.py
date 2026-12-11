"""Audit actual Stage-1 to Stage-2 tensor compatibility before T2 training."""
from collections import Counter
import json
from pathlib import Path
from mmcv import Config
from mmdet.models import build_detector
import projects.mmdet3d_plugin
from reproduction.checkpoints import load_checkpoint_file, sha256
from reproduction.t2_select import REPORT

def main():
    config=Path("projects/configs/pnp_expanded_training/train.py")
    cfg=Config.fromfile(str(config))
    model=build_detector(cfg.model)
    path=Path(cfg.load_from)
    signature=sha256(path)
    checkpoint,state=load_checkpoint_file(path,signature)
    native=model.state_dict()
    missing=sorted(native.keys()-state.keys())
    unexpected=sorted(state.keys()-native.keys())
    mismatched={k:[list(state[k].shape),list(native[k].shape)]
                for k in state.keys()&native.keys() if state[k].shape!=native[k].shape}
    allowed=sorted(k for k in native if k.startswith("head.motion_plan_head."))
    assert missing==allowed and not unexpected and not mismatched
    model.load_state_dict(state,strict=False)
    groups=Counter(".".join(k.split(".")[:2]) if k.startswith("head.") else k.split(".")[0] for k in state)
    out=dict(stage1_checkpoint=dict(path=str(path),sha256=signature,bytes=path.stat().st_size),
        model_type=cfg.model.type,head_type=cfg.model.head.type,loaded_tensors=len(state),
        loaded_by_component=dict(groups),allowed_missing=allowed,actual_missing=missing,
        unexpected=unexpected,shape_mismatches=mismatched,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        initialization="Official Stage 1; original motion/planning constructor initialization per seed",
        upstream_pretraining="Official Stage 1 has upstream full-data pretraining.",
        anchors={str(p):sha256(p) for p in [
            Path(cfg.model.head.det_head.instance_bank.anchor),
            Path(cfg.model.head.map_head.instance_bank.anchor),
            Path(cfg.model.head.motion_plan_head.motion_anchor),
            Path(cfg.model.head.motion_plan_head.plan_anchor)]})
    (REPORT/"initialization_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    if cfg.single_gpu_stage2.get("stage1_sha256") is None:
        with config.open("a") as f:f.write("\nsingle_gpu_stage2['stage1_sha256'] = "+repr(signature)+"\n")
    else:
        assert cfg.single_gpu_stage2["stage1_sha256"]==signature
    print("Stage1 audit",len(state),len(missing),"new original Stage2 tensors",signature,flush=True)

if __name__=="__main__":
    main()
