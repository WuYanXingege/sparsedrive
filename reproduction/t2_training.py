"""Explicit training boundaries, BN audit, and atomic rolling checkpoints for T2."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import torch
from mmcv.runner import HOOKS, Hook
from reproduction.pnp_state_scene import BANK_FIELDS, QUEUE_FIELDS, is_empty
from projects.mmdet3d_plugin.apis.single_gpu import STATE_KEY, capture_rng_state
from reproduction.checkpoints import sha256


@HOOKS.register_module()
class T2TrainingStateHook(Hook):
    def before_run(self, runner):
        self.runner = runner
        self.model = runner.model.module
        head = self.model.head
        self.components = [(head.det_head.instance_bank, BANK_FIELDS),
                           (head.map_head.instance_bank, BANK_FIELDS),
                           (head.motion_plan_head.instance_queue, QUEUE_FIELDS)]
        self.samplers = [head.det_head.sampler, head.map_head.sampler]
        self.previous = None
        self.timeline = None
        self.visits = Counter()
        self.resets = Counter()
        self.frames = 0
        self.path = Path(runner.work_dir)
        self.state_file = self.path/"training_state_audit.json"
        self.bn_initial = {k:v.detach().cpu().clone() for k,v in self.model.img_backbone.named_buffers()}
        bn = [m for m in self.model.img_backbone.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
        assert bn and all(m.weight.requires_grad and m.bias.requires_grad for m in bn)
        self.backbone_bn = bn
        self.motion_bn = [m for m in head.motion_plan_head.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)]
        self.motion_bn_start = [m.num_batches_tracked.item() for m in self.motion_bn]
        self.probed = False
        self.feature = self.motion_loss = None
        self.handle = self.model.register_forward_pre_hook(self.prepare,with_kwargs=True)
        self.gradient_handles = [
            head.register_forward_hook(self.capture_feature),
            head.motion_plan_head.motion_loss_reg.register_forward_hook(self.capture_loss,with_kwargs=True)]
        det = head.det_head
        index = len(det.operation_order)-1-det.operation_order[::-1].index("norm")
        self.probe_parameter = det.layers[index].weight
        self.gradient_evidence = None
        self.resume = runner.iter > 0
        with (self.path/"state_sessions.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(start_microstep=runner.iter,
                temporal_cache="fresh; reset before first forward", resumed=self.resume))+"\n")

    def before_train_iter(self, runner):
        if self.timeline is None:
            dataset = runner.data_loader._dataloader.dataset
            self.timeline = {r["token"]:(i,int(dataset.flag[i]),r["scene_token"],r["timestamp"])
                             for i,r in enumerate(dataset.data_infos)}
        assert all(not m.training for m in self.backbone_bn)
        assert all(m.training for m in self.motion_bn)
        self.model.head.study_microstep=runner.iter
        self.model.head.study_successful_updates=runner.meta[STATE_KEY]["successful_updates"]

    def prepare(self, model, args, kwargs):
        metas=kwargs["img_metas"]
        assert len(metas)==1
        token=metas[0]["token"]
        index,group,scene,stamp=self.timeline[token]
        current=(index,group,scene,stamp)
        if self.previous is None:
            reason="resume_start" if self.resume else "run_start"
        elif scene!=self.previous[2]:
            reason="new_scene"
        elif group!=self.previous[1]:
            reason="new_sequence_group"
        elif index!=self.previous[0]+1 or not 0<stamp-self.previous[3]<=2_000_000:
            reason="discontinuous"
        else:
            reason=None
        if reason:
            for component,fields in self.components:
                component.reset()
                assert all(is_empty(getattr(component,k),k) for k in fields)
            for sampler in self.samplers:
                sampler.dn_metas=None
            self.resets[reason]+=1
        with (self.path/"sample_trace.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(microstep=self.runner.iter+1,sample_token=token,
                scene_token=scene,sequence_group=group,timestamp=stamp,reset_reason=reason),
                separators=(",",":"))+"\n")
        self.visits[scene]+=1
        self.frames+=1
        self.previous=current

    def capture_feature(self, module, args, output):
        self.feature=output[0]["instance_feature"]

    def capture_loss(self, module, args, kwargs, output):
        if kwargs["weight"].any().item():
            self.motion_loss=output if self.motion_loss is None else self.motion_loss+output

    def after_train_iter(self, runner):
        if not self.probed and self.motion_loss is not None:
            grad=torch.autograd.grad(self.motion_loss,(self.feature,self.probe_parameter),retain_graph=True)
            norms=[torch.linalg.vector_norm(x.float()).item() for x in grad]
            assert all(torch.isfinite(x).all() for x in grad) and all(x>0 for x in norms)
            self.gradient_evidence=dict(microstep=runner.iter+1,motion_loss=self.motion_loss.item(),
                detection_feature_gradient_norm=norms[0],detection_parameter_gradient_norm=norms[1])
            self.probed=True
            for handle in self.gradient_handles:
                handle.remove()
        self.feature=self.motion_loss=None
        assert torch.isfinite(runner.outputs["loss"]).all()
        for k,value in self.model.img_backbone.named_buffers():
            assert torch.equal(value.detach().cpu(),self.bn_initial[k]),k
        for component,fields in self.components:
            cached=getattr(component,"cached_feature",None)
            assert cached is None or not cached.requires_grad
        queue=self.model.head.motion_plan_head.instance_queue
        assert all(not x.requires_grad for x in queue.instance_feature_queue)
        if (runner.iter+1)%48==0 or runner.iter+1==runner.max_iters:
            self.save_audit(runner)

    def save_audit(self, runner):
        record=dict(state=dict(runner.meta[STATE_KEY]),frames_this_session=self.frames,
            scene_visits=dict(self.visits),reset_events=dict(self.resets),
            continuous_frames=self.frames-sum(self.resets.values()),motion_gradient=self.gradient_evidence,
            pretrained_backbone_bn_running_statistics_unchanged=True,
            backbone_bn_affine_trainable=True,motion_bn_in_training=True,
            motion_bn_batches=[m.num_batches_tracked.item()-v for m,v in zip(self.motion_bn,self.motion_bn_start)],
            model_trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        tmp=self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2)+"\n")
        tmp.replace(self.state_file)

    def after_run(self, runner):
        self.save_audit(runner)
        self.handle.remove()
        for handle in self.gradient_handles:
            handle.remove()
        assert self.probed and self.resets and self.frames>sum(self.resets.values())


@HOOKS.register_module()
class T2RollingCheckpointHook(Hook):
    def __init__(self,interval):
        self.interval=interval

    def after_train_iter(self,runner):
        step=runner.iter+1
        if step!=runner.max_iters and step%self.interval:
            return
        state=runner.meta[STATE_KEY]
        assert step%state["cumulative_iters"]==0
        root=Path(runner.work_dir)
        temporary=root/"rolling.writing.pth"
        final=root/f"iter_{step}.pth"
        started=time.monotonic()
        state["rng"]=capture_rng_state()
        runner.meta["t2_scheduler"]=dict(successful_updates=state["successful_updates"],
            optimizer_lrs=[g["lr"] for g in runner.optimizer.param_groups],
            total_update_attempts=runner.max_iters//state["cumulative_iters"])
        try:
            runner.save_checkpoint(str(root),filename_tmpl=temporary.name,create_symlink=False)
        finally:
            state.pop("rng")
        check=torch.load(temporary,map_location="cpu",weights_only=False)
        assert set(check["state_dict"])==set(runner.model.module.state_dict())
        assert check["meta"][STATE_KEY]["micro_iters"]==step
        assert check["optimizer"]["state"] and check["meta"]["fp16"]
        assert "rng" in check["meta"][STATE_KEY] and "t2_scheduler" in check["meta"]
        del check
        temporary.replace(final)
        receipt=dict(path=str(final),sha256=sha256(final),bytes=final.stat().st_size,
                     microstep=step,save_and_verification_seconds=time.monotonic()-started)
        (root/"latest_checkpoint.json").write_text(json.dumps(receipt,indent=2)+"\n")
        # Only this new task's rolling files can occur in its dedicated run directory.
        for previous in root.glob("iter_*.pth"):
            if previous!=final:
                previous.unlink()
        runner.logger.info("T2 rolling checkpoint verified at microstep=%d, path=%s",step,final)
