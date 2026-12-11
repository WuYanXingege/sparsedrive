"""Score frozen H1 predictions and bootstrap direct trajectory contrasts by recording."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

from reproduction.pnp_diagnosis_manifest import artifact
from reproduction.pnp_diagnosis_metrics import METRIC_KEYS, planning_horizons
from reproduction.pnp_diagnosis_report import table
from reproduction.pnp_state_stats import write_csv
from reproduction.run_h1 import ARMS, BASE, LOCK, REPORT, SCOPE, WORK, git_bytes, preregistration, sources, validate

OFFICIAL = "A0_H1"
TRAINED = ("A384_S0_H1", "A384_S1_H1")
KEY_COLUMNS = {
    "NDS": "NDS ↑", "det_mAP": "检测 mAP ↑", "AMOTA": "AMOTA ↑",
    "car_EPA":"车辆 EPA ↑", "pedestrian_EPA":"行人 EPA ↑", "EPA_macro":"EPA_macro ↑",
    "map_mAP":"地图 mAP ↑", "planning_L2":"规划 L2 ↓（m）",
}


def read(path):
    return json.loads(Path(path).read_text())


def native_scores():
    model_sources = sources()
    rows = []
    for arm in ARMS:
        provenance = validate(arm, "evaluation")
        path = WORK / arm / "evaluation/metrics.json"
        metrics = read(path)["metrics"]
        row = dict(model=arm, training_seed=model_sources[arm]["training_seed"],
                   S1_effective_updates=0 if arm == OFFICIAL else 384,
                   scope=SCOPE, temporal_boundary_policy="scene_reset", bn_buffers="original_checkpoint",
                   result_source=str(path), checkpoint_sha256=provenance["checkpoint_sha256"],
                   predictions_sha256=provenance["predictions_sha256"])
        row.update({label:metrics[key] for label,key in METRIC_KEYS.items()})
        row["EPA_macro"] = (row["car_EPA"] + row["pedestrian_EPA"]) / 2
        row.update({k:v for k,v in metrics.items() if k not in METRIC_KEYS.values()})
        row.update(planning_horizons(path.parent/"eval.log", metrics))
        rows.append(row)
    reference = next(r["EPA_macro"] for r in rows if r["model"] == OFFICIAL)
    for row in rows:
        row["delta_EPA_macro_vs_A0"] = row["EPA_macro"] - reference
    return rows


def recording_pair(matched, eligible, sample_to_scene, sample_to_log, arm):
    from reproduction.pnp_diagnosis_pairs import pair_result

    # The historical routine groups by the mapping values supplied here. Every
    # scene in the same recording therefore enters the very same bootstrap draw.
    pair = pair_result(matched, eligible, sample_to_log, arm, OFFICIAL)
    for cls,row in pair["classes"].items():
        common = eligible[cls].intersection(matched[arm], matched[OFFICIAL])
        logs = Counter(sample_to_log[t] for t,_ in common)
        if len(common) != row["common"] or row.pop("common_scenes") != len(logs):
            raise ValueError("Shared cohort or bootstrap clustering differs from the direct intersection")
        row["common_scenes"] = len({sample_to_scene[t] for t,_ in common})
        row["common_logs"] = len(logs)
        row["common_targets_by_log"] = dict(sorted(logs.items()))
        for stat in row["difference"].values():
            if stat.pop("scenes") != len(logs) or stat["targets"] != len(common):
                raise ValueError("The bootstrap did not use the specified recordings and all common observations")
            stat["logs"] = len(logs)
            if len(logs) < 2:
                if stat["ci95_low"] is not None or stat["ci95_high"] is not None:
                    raise ValueError("Cannot estimate a recording interval with fewer than two contributors")
                stat["ci_status"] = "NO_COMMON_TARGETS" if not common else "INSUFFICIENT_RECORDINGS"
            else:
                stat["ci_status"] = "ESTIMATED"
    return pair


def common_gt(holdout):
    from mmcv import Config
    from mmdet.datasets import build_dataset
    from reproduction.joint_pnp_forecast import eligible_targets
    from reproduction.pnp_diagnosis_pairs import matched_values

    val = holdout["splits"]["val"]
    config = Config.fromfile(str(WORK/OFFICIAL/"inference/resolved_config.py"))
    test = config.data.test.copy()
    test.pop("work_dir", None)
    test.pop("samples_per_gpu", None)
    if (test.type != "NuScenes3DDataset" or config.model.head.variant != "A"
            or artifact(test.ann_file)["sha256"] != val["infos_sha256"]):
        raise ValueError("The forecast GT configuration differs from the locked H1 cohort")
    dataset = build_dataset(test)
    scenes, eligible, total = eligible_targets(dataset, val)
    sample_to_log = {t:s["log_token"] for s in val["scenes"] for t in s["sample_tokens"]}
    if set(sample_to_log) != scenes.keys():
        raise ValueError("H1 sample-to-recording mapping does not cover the GT dataset")
    inputs, matched = {}, {}
    for arm in ARMS:
        prov = validate(arm,"inference")
        directory = WORK/arm/"inference"
        rec = artifact(directory/"predictions.pkl")
        if rec["sha256"] != prov["predictions_sha256"] or list(scenes) != read(directory/"actual_sample_order.json")["tokens"]:
            raise ValueError(f"H1 forecast artifact or ordered target stream differs for {arm}")
        inputs[arm] = dict(predictions=rec, checkpoint_sha256=prov["checkpoint_sha256"])
        matched[arm] = matched_values(dataset, inputs[arm], total)
    return dict(
        scope=SCOPE, status="BOTH_DIRECT_RECORDING_PAIRS_COMPUTED", shared_reference=OFFICIAL,
        frames=len(scenes), scenes=len(set(scenes.values())), logs=len(set(sample_to_log.values())),
        holdout_manifest=artifact(LOCK), sample_sequence_sha256=holdout["sample_sequence_sha256"], inputs=inputs,
        matching="Independently match same-class decoded centers (score >=0.2; XY <=2 m) for each model. "
                 "Intersect the same sample token and GT row. Require a complete 12-step future.",
        error="Six decoded 12-step planar modes. minADE and minFDE use independent minimum-error modes. "
              "GT future displacements accumulated once. Difference = treatment minus A0, metres.",
        bootstrap=dict(cluster="log_token",paired=True, draw_unit="represented recording, all of its contributing scenes",
                       draws=2000,rng_seed=0,estimator="pooled target-weighted mean of paired errors",
                       interval="percentile [2.5%,97.5%]; unavailable below two contributing recording logs",
                       limits="Conditional on frozen model weights and common GT. No EPA or training-seed interval."),
        pairs={arm:recording_pair(matched,eligible,scenes,sample_to_log,arm) for arm in TRAINED})


def format_stat(stat):
    if stat["mean"] is None:
        return "无共同目标"
    if stat["ci_status"] != "ESTIMATED":
        return f"{stat['mean']:+.4f} [贡献录制不足]"
    return f"{stat['mean']:+.4f} [{stat['ci95_low']:+.4f}, {stat['ci95_high']:+.4f}]"


def trend(stat):
    if stat["ci_status"] != "ESTIMATED":
        return "录制不足，区间不可估"
    if stat["ci95_low"] > 0:
        return "升高，区间高于零"
    if stat["ci95_high"] < 0:
        return "降低，区间低于零"
    if stat["mean"] > 0:
        return "点估计升高，区间含零"
    if stat["mean"] < 0:
        return "点估计降低，区间含零"
    return "点估计为零，区间含零"


def build_report(holdout, scores, pairs, prereg):
    rows = {r["model"]:r for r in scores}
    val = holdout["splits"]["val"]
    scene_counts = Counter(s["location"] for s in val["scenes"])
    log_counts = Counter(dict((s["log_token"],s["location"]) for s in val["scenes"]).values())
    nlogs = sum(log_counts.values())
    location_table = table(["地点","录制","场景"], [[k,log_counts[k],scene_counts[k]] for k in sorted(log_counts)])
    native_table = table(["模型",*KEY_COLUMNS.values()],[[r["model"],*[f"{float(r[k]):.5f}" for k in KEY_COLUMNS]] for r in scores])
    dr = {arm:{k:float(rows[arm][k])-float(rows[OFFICIAL][k]) for k in KEY_COLUMNS} for arm in TRAINED}
    delta_table = table(["适配模型 − A0_H1",*KEY_COLUMNS.values()],
                        [[arm,*[f"{dr[arm][k]:+.5f}" for k in KEY_COLUMNS]] for arm in TRAINED])
    # Read the historical result after accepting H1 and completing the three scores.
    h = csv.DictReader(io.StringIO(git_bytes(BASE,"docs/research/pnp_state_protocol_v1/metrics.csv").decode()))
    s1 = {r["model"]:float(r["EPA_macro"]) for r in h}
    previous = [s1[f"A384_S{s}_SCENE"]-s1["A0_SCENE"] for s in (0,1)]
    deltas = [dr[arm]["EPA_macro"] for arm in TRAINED]
    reproduced = [a*b>0 for a,b in zip(previous,deltas)]
    agreement = ("两个 seed 均与 S1 同向。" if all(reproduced) else
                 "两个 seed 的方向均未重现 S1 差距。" if not any(reproduced) else
                 f"只有 seed {reproduced.index(True)} 与 S1 同向。")
    s1_pairs = json.loads(git_bytes(BASE, "docs/research/pnp_state_protocol_v1/paired_forecast_results.json"))["seeds"]
    train_overlap = sum(bool(v) for v in holdout["official_train_scenes_in_selected_logs"].values())
    tab, findings = [], []
    labels = {"car":"车辆", "pedestrian":"行人"}
    for seed,arm in enumerate(TRAINED):
        for cls,label in labels.items():
            r = pairs["pairs"][arm]["classes"][cls]
            ade, fde = r["difference"]["min_ade_m"],r["difference"]["min_fde_m"]
            def pct(v):
                return f"{v:.1%}" if v is not None else "无分母"
            tab.append([seed,label,f"{r['common']}/{r['eligible']}",pct(r["common_over_eligible"]),
                        pct(r["common_over_union_matched"]),f"{r['common_logs']}/{r['common_scenes']}/{r['common_frames']}",
                        format_stat(ade),format_stat(fde)])
            old = s1_pairs[f"seed{seed}"]["scene_minus_official"]["classes"][cls]["difference"]
            old_ade, old_fde = (old[k]["mean"] for k in ("min_ade_m", "min_fde_m"))
            findings.append(f"seed {seed} 的{label}在 S1 的 minADE/minFDE 差值为 {old_ade:+.4f}/{old_fde:+.4f} m；"
                            f"H1 的 minADE {trend(ade)}，minFDE {trend(fde)}。")
    cohort = table(["训练 seed","类别","共同/有效 GT","有效 GT 覆盖","匹配并集覆盖","贡献录制/场景/帧",
                    "ΔminADE [录制级 95% 区间]（m）","ΔminFDE [录制级 95% 区间]（m）"],tab)
    directions = []
    for key,label in (("NDS","NDS"),("det_mAP","检测 mAP"),("AMOTA","AMOTA"),("map_mAP","地图 mAP"),("planning_L2","规划 L2")):
        x,y = [dr[n][key] for n in TRAINED]
        verb = "均升高" if min(x,y)>0 else "均降低" if max(x,y)<0 else "均持平" if x==y==0 else "方向未在两个 seed 保持一致"
        directions.append(f"{label}{verb}（{x:+.5f}、{y:+.5f}）")
    recommendation = ("保留 A0 作为当前参照，下一阶段优先通过扩大训练录制覆盖来建立正式适配训练协议。"
                      if all(reproduced) else
                      "下一阶段优先用覆盖更多录制与地点的训练数据，建立能分别核验不同分布下迁移表现的正式训练协议。")
    paragraphs = [
        "# H1 独立录制验证 v1",
        f"执行状态为 `NEW_RECORDING_HOLDOUT_EVALUATED`。训练 0 次，使用保留各自原有 BN 的三份冻结模型，"
        f"在 {nlogs} 个录制、{len(val['scenes'])} 个场景和 {val['sample_count']} 帧上完成相同的 scene_reset 推理与原生评分。"
        f"主指标 EPA_macro 的适配模型减官方起点差值按 seed 0、1 分别为 {deltas[0]:+.5f}、{deltas[1]:+.5f}。{agreement} [实验清单](experiment_manifest.json)",
        "## 录制独立性与地点",
        "H1 是本项目此前未用于训练或开发，且与本项目已用场景不共享 recording log 的官方验证子集。"
        f"选取过程只读取官方元数据和既有记录，按地点、散列与时间间隔冻结。预注册提交为 `{prereg}`。"
        f"依据官方场景与 log_token 的对应关系，所选 {nlogs} 个录制中有 {train_overlap} 个还包含官方 train 场景。"
        "官方 Stage 2 已经历上游训练与开发，这项检查无法追溯作者所有模型选择行为。本次数据角色不覆盖 S2、S3 或官方 test。"
        "选定录制与地点的分布如下；开发集 S1 的 19 个验证场景全部属于 boston-seaport。 [冻结清单](holdout_manifest.json) · [协议](protocol.md)",
        location_table,
        "## 主指标与分任务原生评分",
        "A0_H1 是共享的单一官方起点。两组 A_384 均有 384 次既有 S1 适配更新。EPA_macro 取车辆与行人 EPA 的等权平均。"
        "下表使用完整 H1 原生评分值。检测误差、跟踪精度与身份切换、两类预测误差/未命中率和规划碰撞、分时距规划值见完整表。"
        "规划分时距只保留原生日志显示精度。 [原生指标](metrics.csv)", native_table, delta_table,
        f"在同样采用 scene_reset 的 S1 上，主指标差值为 {previous[0]:+.5f}、{previous[1]:+.5f}。{agreement}"
        " 两个 seed 共用官方参照，这些差值分别描述两次已完成训练的迁移表现。 [S1 封存结果](../pnp_state_protocol_v1/metrics.csv)",
        "按 seed 0、1 的顺序，"+"，".join(directions)+"。规划 L2 升高表示误差增大。"
        + "身份切换数改变 " + " / ".join(f"{float(rows[a]['IDS'])-float(rows[OFFICIAL]['IDS']):+.0f}" for a in TRAINED)
        + "，规划框碰撞率改变 " + " / ".join(f"{float(rows[a]['obj_box_col'])-float(rows[OFFICIAL]['obj_box_col']):+.6f}" for a in TRAINED)
        + "（绝对比例差）。 [原生分项](metrics.csv)",
        "## 共同目标轨迹与录制级区间",
        "每个模型独立做同类一对一匹配，解码分数 ≥ 0.2、当前 LiDAR XY 中心距离 ≤ 2 m。每对重新对齐同帧同一 GT 行，"
        "保留十二步未来全部有效且双方均匹配的目标。minADE、minFDE 分别在六个模式中独立取最小值。"
        "表中差值为适配模型减官方起点，正值表示更大的轨迹误差。按实际有共同目标的录制有放回重采样 2,000 次，RNG seed 为 0，"
        "一个录制的全部贡献场景和目标一同进入重采样，采用配对目标加权均值。 [每方绝对误差、独有与共同匹配数](paired_forecast_results.json)",
        cohort, " ".join(findings)+" [S1 同权重配对](../pnp_state_protocol_v1/paired_forecast_results.json)",
        "共同 GT 的匹配、未来有效性与覆盖范围不同于原生 EPA。上述区间只适用于相应共同目标和冻结权重。"
        f"推断的独立录制数最多为 {nlogs}，各行实际贡献数见表。场景、帧与目标观测不能增加独立录制数量。"
        "区间未覆盖重复训练随机性，也不能量化整体 EPA 的不确定性。",
        "## 下一阶段的唯一优先事项", recommendation+" 这些结果无法单独确定退化机制。"
        "EB-PnP 和 J_bi 的既有成功判定不作追认。H1 若用于后续设计，应将其披露为已经参与开发指导的数据。",
        "本机路径、权重/预测/评分校验值及网络与磁盘计量可分别在以下记录查阅。"
        " [下载清单](download_manifest.json) · [资源记录](resource_report.json) · [实验清单](experiment_manifest.json)",
    ]
    return "\n\n".join(paragraphs)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("all","metrics","pairs","report"),default="all")
    stage = parser.parse_args().stage
    commit = preregistration()
    holdout = read(LOCK)
    if holdout["scope"] != SCOPE:
        raise ValueError("Statistics require accepted recording-holdout data")
    if stage in ("metrics","all"):
        write_csv(REPORT/"metrics.csv", native_scores())
    if stage in ("pairs","all"):
        result = common_gt(holdout)
        (REPORT/"paired_forecast_results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if stage in ("report","all"):
        with (REPORT/"metrics.csv").open(newline="") as stream:
            scores=list(csv.DictReader(stream))
        pairs=read(REPORT/"paired_forecast_results.json")
        if list(r["model"] for r in scores)!=list(ARMS) or set(pairs["pairs"])!=set(TRAINED):
            raise ValueError("Incomplete H1 result set")
        (REPORT/"README.md").write_text(build_report(holdout,scores,pairs,commit))


if __name__=="__main__":
    main()
