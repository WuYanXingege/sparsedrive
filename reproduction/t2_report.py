"""Render the completed T2 evidence and archive only its small reports and manifests."""
from collections import Counter
from datetime import datetime,timezone
import csv
import json
import re
from pathlib import Path
import shutil
import subprocess
import time

from reproduction.t2_select import ROOT,REPORT,WORK,BASE
from reproduction.h1_select import read
from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.h1_resources import file_bytes
from reproduction.pnp_diagnosis_report import table

REMOTE="git@github.com:WuYanXingege/sparsedrive.git"
BRANCH="research/pnp-expanded-training-v1"


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def main():
    experiment=read(REPORT/"experiment_manifest.json")
    assert experiment["status"]=="EXPANDED_STAGE2_BASELINE_TRAINED"
    dataset=read(REPORT/"dataset_manifest.json")
    state=read(REPORT/"training_state_audit.json")
    download=read(REPORT/"download_manifest.json")
    paired=read(REPORT/"paired_forecast_results.json")
    paragraphs=["# Expanded Stage-2 Baseline Training v1",
        f"执行状态为 EXPANDED_STAGE2_BASELINE_TRAINED。T2 实际包含 {dataset['scene_count']} 个官方 train 场景、"
        f"{dataset['log_count']} 个 recording logs、{dataset['sample_count']} 帧。原始 SparseDrive-S Stage 2 "
        "完成两个 seed 的既定微步预算和 S1/H1 全部评分。训练执行与性能表现分别依据下面的计数和指标。",
        "官方 Stage 1 已具有上游完整数据预训练背景。A_T2 是官方 Stage 1 初始化的子集 Stage 2 训练。"
        "H1 是 previously evaluated holdout，已经用于选择本轮训练方向。S2、S3 沿用历史定义。",
        "## 数据和训练"]
    paragraphs.append(table(["地点","训练场景","录制"],[
        [loc,count,dataset["location_logs"][loc]] for loc,count in sorted(dataset["location_scenes"].items())]))
    paragraphs.append(f"描述中含 night 的场景为 {dataset['night_scenes']}，含 rain 的场景为 {dataset['rain_scenes']}。"
                      "这些计数依据官方描述关键词。未来与流水线核验结果为 "+str(dataset["future_and_pipeline_audit"])+"。")
    training_rows=[]
    coverage={}
    loss_rows=[]
    for seed in (0,1):
        directory=WORK/f"seed{seed}"
        trace=[json.loads(s) for s in (directory/"sample_trace.jsonl").read_text().splitlines()]
        final=experiment["training"][str(seed)]
        samples=Counter(r["scene_token"] for r in trace)
        entrances=Counter(r["scene_token"] for r in trace if r["reset_reason"])
        logs={s["token"]:s["log_token"] for s in dataset["scenes"]}
        log_visits=Counter()
        for scene,count in samples.items():
            log_visits[logs[scene]]+=count
        amp_lines=[line for path in directory.glob("train-*.log") for line in path.read_text().splitlines()
                   if "AMP micro_iter=" in line]
        coverage[str(seed)]=dict(
            optimizer_attempt_events_across_all_attempt_logs=len(amp_lines),
            optimizer_step_events_across_all_attempt_logs=sum("skipped=0" in line for line in amp_lines),
            actual_processed_frame_observations=len(trace),
            unique_samples=len({r["sample_token"] for r in trace}),
            scene_frame_observations=dict(samples),scene_sequence_entries=dict(entrances),
            recording_frame_observations=dict(log_visits),scenes=len(samples),logs=len(log_visits),
            sequence=artifact(directory/"sample_trace.jsonl"))
        s=state[str(seed)]["state"]
        training_rows.append([seed,s["micro_iters"],s["seen_samples"],s["successful_updates"],
                              s["optimizer_attempts"]-s["successful_updates"],len(samples),len(log_visits)])
        for path in directory.glob("*.log.json"):
            for line in path.read_text().splitlines():
                row=json.loads(line)
                if row.get("mode")=="train":
                    loss_rows.append(dict(seed=seed,source_log=str(path),**row))
    paragraphs.append(table(["seed","微步","计数样本","有效更新","AMP 跳步","实际场景","实际录制"],training_rows))
    paragraphs.append("每个 seed 固定 40,320 个微步、840 次更新尝试，名义样本预算为约十个 epoch。"
        "microbatch 1、累积 48，按成功更新计数执行 cosine 和 72 次 warmup。图像 backbone BN 统计固定，"
        "affine 保持优化，原始运动预测 BN 正常训练。按场景、sequence group 和不连续索引显式隔离缓存。"
        "初始化、梯度、BN、实际采样和每场景访问记录分别见 initialization_audit.json、training_state_audit.json 和 coverage.json。")
    (REPORT/"coverage.json").write_text(json.dumps(coverage,indent=2)+"\n")
    if loss_rows:
        columns=list(dict.fromkeys(k for row in loss_rows for k in row))
        with (REPORT/"loss_curves.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=columns)
            writer.writeheader()
            writer.writerows(loss_rows)
        subprocess.run([".venv/bin/python","-m","reproduction.t2_loss_plot"],check=True)
        paragraphs.append("![两组正式训练的原生日志损失曲线](loss_curves.png)")
        paragraphs.append("每条线对应一个正式 seed 的原生日志总损失，横轴为微步；日志按原窗口平均记录。"
                          "全部原始分任务损失保留在 loss_curves.csv。曲线未平滑，训练曲线本身无法证明验证性能改善。")
    for split in ("S1","H1"):
        with (REPORT/f"metrics_{split.lower()}.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        keys=("NDS","det_mAP","AMOTA","car_EPA","pedestrian_EPA","EPA_macro","map_mAP","planning_L2")
        paragraphs+=["## "+split+" 完整原生评分",
            table(["模型",*keys],[[r["model"],*[f"{float(r[k]):.5f}" for k in keys]] for r in rows])]
        official=next(r for r in rows if r["model"].startswith("A0"))
        for seed in (0,1):
            trained=next(r for r in rows if r["model"]==f"A_T2_S{seed}")
            old=next(r for r in rows if r["model"].startswith(f"A384_S{seed}"))
            paragraphs.append(f"seed {seed} 的 EPA_macro 相对 A0 差值为 "
                f"{float(trained['EPA_macro'])-float(official['EPA_macro']):+.5f}，相对旧 A_384 差值为 "
                f"{float(trained['EPA_macro'])-float(old['EPA_macro']):+.5f}。"
                f"相对 A0 的 NDS/AMOTA/地图 mAP/规划 L2 差值分别为 "
                +"/".join(f"{float(trained[k])-float(official[k]):+.5f}" for k in ("NDS","AMOTA","map_mAP","planning_L2"))+"。")
        intervals=[]
        for arm,pair in paired[split]["pairs"].items():
            for cls,r in pair["classes"].items():
                values=[]
                for key in ("min_ade_m","min_fde_m"):
                    stat=r["difference"][key]
                    values.append(f"{stat['mean']:+.4f} [{stat['ci95_low']:+.4f}, {stat['ci95_high']:+.4f}]"
                        if stat["ci_status"]=="ESTIMATED" else str(stat))
                intervals.append([arm,cls,r["common"],r["eligible"],r["common_logs"],r["common_scenes"],*values])
        paragraphs.append(table(["比较模型减 A0","类别","共同数","有效 GT","贡献录制","贡献场景",
                                 "ΔminADE [95%] m","ΔminFDE [95%] m"],intervals))
    paragraphs+=["## 解释范围",
        "各指标比较不同的完整训练方案。Stage 1 初始化、训练覆盖、更新预算、BN 和训练边界协议同时变化，"
        "无法把性能差异单独归因于其中某一因素。共同目标区间以 recording log 为簇，固定权重和匹配，"
        "不覆盖重新训练随机性或整体 EPA 的不确定性；S1 的实际录制数见各行。当前两组训练完成后停止。",
        "数据、权重、原生预测与日志均保存在本机，摘要登记于 experiment_manifest.json；原始完整任务指标见两份 metrics CSV。"]
    (REPORT/"README.md").write_text("\n\n".join(paragraphs)+"\n")
    subprocess.run([".venv/bin/python","-m","reproduction.t2_resources","stop"],check=True)
    time.sleep(3)
    start=read(WORK/"start.json")
    sampled=read(WORK/"volume_samples.json")
    free=shutil.disk_usage(".").free
    delta=start["first_free_bytes"]-min(free,sampled["min_free_bytes"])
    dedicated=file_bytes(ROOT)+file_bytes(WORK)+file_bytes(REPORT)
    net_upper=download["actual_http_body_bytes_including_failed_attempts"]+download["unknown_interrupted_response_upper_bound_bytes"]
    assert free>=start["free_floor_bytes"] and max(delta,dedicated)<=start["disk_limit_bytes"]
    assert net_upper<=start["network_limit_bytes"]
    benchmarks={}
    inference_profiles={}
    for seed in (0,1):
        logs=sorted((WORK/f"seed{seed}").glob("train-*.log"))
        lines=[line for path in logs for line in path.read_text().splitlines() if "Benchmark warmup=" in line]
        benchmarks[str(seed)]=dict(re.findall(r"([a-z_]+)=([0-9.]+)",lines[-1])) if lines else {}
        inference_profiles[str(seed)]={split:read(WORK/f"seed{seed}"/split/"inference/inference_timing.json")
                                       for split in ("S1","H1")}
    resource=dict(hardware=read(WORK/"hardware.json"),training_benchmarks=benchmarks,inference_profiles=inference_profiles,
        trainable_parameters=read(REPORT/"initialization_audit.json")["trainable_parameters"],
        start=start,end_free_bytes=free,peak_sampled_volume_increase_bytes=delta,
        dedicated_logical_new_bytes=dedicated,http_body_confirmed_bytes=download["actual_http_body_bytes_including_failed_attempts"],
        http_body_upper_bound_bytes=net_upper,new_sensor_payload_bytes=download["new_retained_sensor_bytes"],
        network_measurement="HTTP response bodies plus conservative unresolved request reservations; transport bytes separate.",
        disk_measurement="Sampled free-space change and dedicated logical files, symlinks excluded.",
        training=experiment["training"],evaluations=experiment["runs"])
    (REPORT/"resource_report.json").write_text(json.dumps(resource,indent=2)+"\n")
    experiment.update(report=artifact(REPORT/"README.md"),resources=artifact(REPORT/"resource_report.json"),
        native_metric_tables={split:artifact(REPORT/f"metrics_{split.lower()}.csv") for split in ("S1","H1")},
        implementation=[artifact(p) for p in sorted(Path("reproduction").glob("t2_*.py"))]+[artifact("reproduction/run_t2.py")],
        training_configuration=artifact("projects/configs/pnp_expanded_training/train.py"),
        coverage=artifact(REPORT/"coverage.json"),finished_utc=datetime.now(timezone.utc).isoformat())
    (REPORT/"experiment_manifest.json").write_text(json.dumps(experiment,indent=2)+"\n")
    assert git("branch","--show-current")==BRANCH
    subprocess.run(["git","add","--",str(REPORT)],check=True)
    subprocess.run(["git","diff","--cached","--check"],check=True)
    subprocess.run(["git","commit","-m","Archive expanded Stage-2 baseline training and unified S1 H1 evidence"],check=True)
    previous=read(Path("docs/research/pnp_state_protocol_v1/experiment_manifest.json"))["protected_references"]
    protected={**previous,"research/pnp-state-protocol-v1":"aafe80c0c301aaf6f104dfb79945cddc95009515",
               "research/pnp-recording-holdout-v1":BASE}
    before={ref:commit for commit,ref in (line.split() for line in git("ls-remote","--heads",REMOTE).splitlines())}
    assert all(before.get("refs/heads/"+name)==sha for name,sha in protected.items())
    subprocess.run(["git","push",REMOTE,f"HEAD:refs/heads/{BRANCH}"],check=True)
    sha=git("rev-parse","HEAD")
    refs={ref:commit for commit,ref in (line.split() for line in git("ls-remote","--heads",REMOTE).splitlines())}
    assert refs["refs/heads/"+BRANCH]==sha and all(refs.get("refs/heads/"+name)==value for name,value in protected.items())
    (WORK/"github_receipt.json").write_text(json.dumps(dict(remote_sha=sha,branch=BRANCH,base=BASE),indent=2)+"\n")
    print("T2 final archive verified",sha,flush=True)


if __name__=="__main__":
    main()
