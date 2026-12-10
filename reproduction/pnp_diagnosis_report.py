"""Render the S1 PnP diagnosis from archived native and paired statistics."""

import argparse
import csv
import json
from pathlib import Path


OFFICIAL = "A_official_0update"
PAIRS = [
    ("A_384", OFFICIAL),
    ("J_uni_384", "A_384"),
    ("J_uni_384", OFFICIAL),
]
CLASS_LABELS = {"car": "车辆", "pedestrian": "行人"}
NATIVE = {
    "NDS": "NDS ↑",
    "det_mAP": "检测 mAP ↑",
    "AMOTA": "AMOTA ↑",
    "car_EPA": "车辆 EPA ↑",
    "pedestrian_EPA": "行人 EPA ↑",
    "EPA_macro": "EPA_macro ↑",
    "map_mAP": "地图 mAP ↑",
    "planning_L2": "规划 L2 ↓",
}


def model_name(family, seed):
    return family if family == OFFICIAL else f"{family}_seed{seed}"


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)])


def estimate(stat):
    return f"{stat['mean']:+.4f} [{stat['ci95_low']:+.4f}, {stat['ci95_high']:+.4f}]"


def cohort_table(paired, treatment, reference):
    rows = []
    for seed in (0, 1):
        pair = paired["seeds"][f"seed{seed}"][f"{treatment}-{reference}"]
        if (pair["treatment"], pair["reference"]) != (model_name(treatment, seed), model_name(reference, seed)):
            raise ValueError(f"Unexpected model identities for seed {seed}, {treatment} − {reference}")
        for cls, label in CLASS_LABELS.items():
            record = pair["classes"][cls]
            errors = record["difference"]
            rows.append([
                seed, label, f"{record['common']}/{record['eligible']}",
                f"{record['common_over_eligible']:.1%}", f"{record['common_over_union_matched']:.1%}",
                f"{record['common_frames']}/{record['common_scenes']}",
                estimate(errors["min_ade_m"]), estimate(errors["min_fde_m"]),
            ])
    return table(["训练 seed", "类别", "共同/有效 GT", "占有效 GT", "占匹配并集", "帧/场景",
                  "ΔminADE [95% 区间] (m)", "ΔminFDE [95% 区间] (m)"], rows)


def native_deltas(metrics, pair):
    result = []
    for seed in (0, 1):
        treated, reference = (metrics[model_name(family, seed)] for family in pair)
        result.append({
            key: float(treated[key]) - float(reference[key]) for key in
            [*NATIVE, "AMOTP", "IDS", "obj_box_col", "car_minADE", "car_minFDE",
             "pedestrian_minADE", "pedestrian_minFDE"]
        })
    return result


def native_table(deltas):
    return table(["训练 seed", *NATIVE.values()],
                 [[seed, *(f"{row[key]:+.5f}" for key in NATIVE)] for seed, row in enumerate(deltas)])


def sequence(deltas, key, digits=5):
    return " / ".join(f"{row[key]:+.{digits}f}" for row in deltas)


def interpret_a(deltas):
    return (f"A_384 的两个 seed 均出现检测指标下降。按 seed 0 / 1 顺序，NDS 变化为 {sequence(deltas, 'NDS')}，"
            f"检测 mAP 变化为 {sequence(deltas, 'det_mAP')}。两者的定位误差 mATE 上升，属性误差 mAAE 下降。"
            f"跟踪 AMOTA 均下降（{sequence(deltas, 'AMOTA')}），AMOTP 均变大，"
            f"身份切换数也增加（{sequence(deltas, 'IDS', 0)}）。"
            f"两类 EPA 均下降，EPA_macro 变化为 {sequence(deltas, 'EPA_macro')}，两类的原生 minADE、minFDE 和 MR 均增大。"
            f"地图 mAP 均下降（{sequence(deltas, 'map_mAP')}），规划 L2 均升高（{sequence(deltas, 'planning_L2')} m）。"
            f"规划框碰撞率却在两个 seed 均降低（{sequence(deltas, 'obj_box_col', 6)}），obj_col 持平。"
            " [原生分项](metrics.csv)")


def interpret_u(deltas):
    return (f"原生结果中，按 seed 0 / 1 顺序，EPA_macro 上升 {sequence(deltas, 'EPA_macro')}，"
            f"行人 EPA 均上升，车辆 EPA 则为 {sequence(deltas, 'car_EPA')}。"
            "两个 seed 的车辆和行人原生 minADE、minFDE、MR 均下降。AMOTA 均上升，地图 mAP 均下降，"
            f"规划框碰撞率均上升（{sequence(deltas, 'obj_box_col', 6)}），"
            "NDS、检测 mAP 和规划 L2 的变化方向随 seed 反转。"
            " [原生分项](metrics.csv) · [直接共同 GT](paired_forecast_results.json)")


def interpret_u0(deltas):
    return ("以共享 A0 为参照，J_uni 两个 seed 的 NDS、检测 mAP、AMOTA、两类 EPA 和地图 mAP 均下降，"
            "AMOTP、IDS 和规划 L2 均升高。"
            f"EPA_macro 差值为 {sequence(deltas, 'EPA_macro')}。"
            f"原生车辆 minFDE 差值为 {sequence(deltas, 'car_minFDE', 4)} m，"
            f"行人 minFDE 差值为 {sequence(deltas, 'pedestrian_minFDE', 4)} m。"
            "行人的原生 minADE、minFDE、MR 只在 seed 0 更低。规划框碰撞率在 seed 0 上升、seed 1 下降，obj_col 持平。"
            " [原生分项](metrics.csv)")


def priority():
    return ("**优先审视当前 S1 适配训练协议与训练数据覆盖。** "
            "第 1 节中，当前适配协议下两个 A_384 的检测、跟踪、两类 EPA、地图 mAP 和规划 L2 均劣于官方起点，"
            "共同车辆上的平均和终点误差也更高。"
            "第 2 节中仅 seed 1 车辆支持 J_uni 相对 A_384 的共同目标收益，第 3 节未显示它在与官方起点"
            "直接配对时有同向的车辆或行人轨迹优势。现有证据将这部分结构收益限定在当前适配参照和目标集合。"
            " [完整原生指标](metrics.csv) · [直接共同 GT](paired_forecast_results.json)")


def readme(metrics, paired, a0_status):
    if (paired["frames"], paired["scenes"]) != (765, 19):
        raise ValueError("Paired results must use the 765-frame, 19-scene S1 development split")
    names = [OFFICIAL] + [model_name(fam, s) for fam in ("A_96", "A_384", "J_uni_384", "J_bi_384")
                          for s in (0, 1)]
    if set(metrics) != set(names):
        raise ValueError("Native results must include the shared official reference and eight trained models")
    totals = table(["模型", "S1 有效更新", *NATIVE.values()], [
        [name, metrics[name]["effective_updates"], *(f"{float(metrics[name][key]):.5f}" for key in NATIVE)]
        for name in names
    ])
    a_delta, u_delta, u0_delta = (native_deltas(metrics, pair) for pair in PAIRS)
    provenance = {
        "A0_RESULT_EVALUATED": "核对 44 份既有 S1 来源记录后，未找到符合要求的官方权重预测。"
                               "本轮从官方权重完成一次 S1 推理并运行原生评测",
        "A0_RESULT_REUSED": "本轮复用已核验的官方权重 S1 预测与原生评分",
    }[a0_status]
    blocks = [
        "# PnP 官方起点与共同目标诊断 v1",
        f"本轮比较 SparseDrive-S 在 S1 开发验证集 19 个场景、765 帧上的表现。{provenance}"
        f"（`{a0_status}`）。已完成 6 组直接配对（`DIAGNOSTIC_COMPLETE`）。本轮训练更新为 0，数据下载量为 0。",
        "## 模型和数据来源",
        "A_official_0update（下文简称 A0）是接受过官方 Stage 2 训练的单一共享参照，在 S1 上的本地优化次数为 0。"
        "权重路径为 `ckpt/sparsedrive_stage2.pth`，SHA256 为 "
        "`a9786bd3398907666ef436b287b465d6de8c424467413648e4614e0b884db7ad`。"
        "使用 A_384 的 A 配置和原生 CUDA 后端，严格加载 1,324 个张量，缺失键、多余键和形状冲突均为零。"
        "本次推理 RNG seed 为 0，从干净时序状态启动，使用 eval 模式和 no_grad，未创建优化器。"
        "CUDA 已知的数值非确定性仍存在。"
        f"765 个实际 sample token 的顺序 SHA256 为 `{paired['sample_sequence_sha256']}`，与六组冻结评分一致。"
        " [实验清单](experiment_manifest.json)",
        "实际输入有 18 个跨场景边界，最短间隔 13.449654 秒。InstanceBank 用 2 秒掩码控制历史实例特征和跟踪 ID 的注入，"
        "但 get() 仍返回缓存。检测头的 temp_gnn 在缓存非空时接收该缓存，且传入 attn_mask=None。"
        "这条路径沿用上游提交 `ffebeb40`，本轮和六组冻结模型使用相同协议。"
        "因此无法保证每个场景首帧与上一场景完全隔离。本轮未做反事实重评，缓存对指标的影响量未知。"
        " [InstanceBank](../../../projects/mmdet3d_plugin/models/instance_bank.py)"
        " · [检测头](../../../projects/mmdet3d_plugin/models/detection3d/detection3d_head.py)",
        "两个 A_96 结果来自 V2 固定提交 `3d766a848d97ba139d1476543d113826ccc27977`。"
        "A_384、J_uni_384 和 J_bi_384 的两个 seed 来自固定提交 `5d9066cae37b3ad57fb0251fc34600828ef93935`，"
        "六组各完成 18,432 个微步和 384 次有效更新。本轮复用这些模型的历史评分与所需预测。"
        "历史适配使用 1,503 个 S1 训练帧。A_96 和 A_384 各自从官方权重初始化，"
        "warmup 分别为 8、32 次有效更新，余弦调度的总预算分别为 96、384 次有效更新，属于两个独立训练方案。"
        " [V2 训练协议](../eb_pnp_v2/training_protocol.md) · [384 次更新的训练协议](../pnp_joint_refinement_v1/training_protocol.md)",
        "## 原生评测总表",
        "箭头表示较优方向。EPA_macro 为车辆和行人 EPA 的等权平均，规划 L2 单位为米。"
        "汇总表保留两个训练 seed 的独立结果，官方起点只列一次。检测分项误差、跟踪 IDS、"
        "预测误差、轨迹未命中率（MR）、规划碰撞等指标和各行来源见[完整原生指标](metrics.csv)。"
        "五个总体检测误差分项沿用评分器四位小数精度，CSV 中不适用的逐类误差保留为空。"
        "规划碰撞汇总列以比例表示。汇总规划指标取评分 JSON，为 1、2、3 秒累积均值的平均。"
        "分时距 L2 和碰撞率取原生日志，来源精度分别为米的小数点后四位和百分数的小数点后三位。",
        totals,
        "## 共同 GT 轨迹的读法",
        "每帧按同类别、解码分数 ≥ 0.2、当前 LiDAR 平面中心距离 ≤ 2 m 为各模型独立做一对一匹配。"
        "固定同一 sample token 与标注行，只保留有完整 12 步未来且双方都匹配的 GT。每个模型对重新取交集。"
        "GT 位移沿时间累积一次并加当前中心。每个目标使用解码的 6 条二维轨迹，"
        "minADE 与 minFDE 分别独立选择平均误差与终点误差最小的模态。",
        "各表的差值统一采用前者减后者，负的 ΔminADE、ΔminFDE 表示前者误差较小。"
        "共同 GT 表分别给出占全部有效 GT、占双方匹配并集的比例。"
        "对每个共同目标先作差，再按实际有贡献的场景成簇配对抽样 2,000 次，固定 RNG seed 0，"
        "每次按目标数加权汇总，取第 2.5 与 97.5 百分位。原生 EPA 使用原评测器的匹配、"
        "有效未来处理和分母，保留其全 S1 聚合。共同 GT 表中的覆盖率和区间仅用于解释条件轨迹误差。",
        "场景区间固定了模型权重和匹配规则，未包含重新训练的变异。同一录制中的场景仍可能相关。"
        "复用同一 A0 的两个 seed 比较彼此共享参照。NDS、AMOTA 等整体指标只报告原生评分。"
        "双方各自的匹配数、独有数、共同对象上的绝对误差和各区间的实际样本量见[逐类配对结果](paired_forecast_results.json)。",
        "## 1. A_384 相对官方起点的变化",
        "原生差值，A_384 − A0。", native_table(a_delta),
        "共同 GT 差值，A_384 − A0。", cohort_table(paired, *PAIRS[0]),
        interpret_a(a_delta),
        "与 A0 直接匹配到同一辆车时，A_384 的平均轨迹误差约增加 0.09–0.10 m，"
        "终点误差约增加 0.17–0.20 m，两个 seed 四个区间全在零以上。"
        "共同匹配行人的两项误差点估计也均为正，但四个区间均含零。"
        "一组权重比较只能描述当前 S1 适配协议的结果，无法判定过拟合、遗忘或某个优化器机制造成了变化。"
        " [直接共同 GT](paired_forecast_results.json)",
        "## 2. J_uni 相对同 seed 的 A_384",
        "原生差值，J_uni_384 − A_384。", native_table(u_delta),
        "共同 GT 差值，J_uni_384 − A_384。", cohort_table(paired, *PAIRS[1]),
        interpret_u(u_delta),
        "相同目标上，只有 seed 1 的车辆保留了两项误差均下降、且区间均全负的结果。"
        "seed 0 的车辆 minADE 与 minFDE 方向相反，两个区间均含零。"
        "行人两个 seed 的两项共同目标误差点估计均略高，四个区间均含零。"
        "因此原生预测误差的双 seed、双类别改善仅在部分共同目标上得到支持。"
        "共同目标覆盖车辆有效 GT 的 61%–63%、行人的 44%–46%，其余目标的误差变化无法由这组配对推断。"
        " [直接共同 GT](paired_forecast_results.json)",
        "## 3. J_uni 相对官方起点",
        "原生差值，J_uni_384 − A0。", native_table(u0_delta),
        "共同 GT 差值，J_uni_384 − A0。", cohort_table(paired, *PAIRS[2]),
        interpret_u0(u0_delta),
        "J_uni 与 A0 的共同车辆和行人上，两个 seed 的 minADE、minFDE 点估计全部为正。"
        "其中 seed 0 车辆的两项区间均全正，seed 1 车辆和两个 seed 的行人区间均含零。"
        "相对 A_384 在 seed 1 共同车辆上出现的改善，未在与官方权重直接配对时表现为更低的误差。"
        " [直接共同 GT](paired_forecast_results.json)",
        "## 4. 下一阶段的唯一优先事项",
        priority(),
        "J_uni 同时改变当前特征处理、粗预测辅助监督与后续运动预测的条件输入，现有比较无法分离各组件贡献。"
        "既有 J_bi 配对已单独归档。其相对 J_uni 的 seed 1 共同目标终点误差在车辆、行人上分别增加 "
        "0.0995 m 与 0.2429 m。本轮的三个比较均直接取各自共同目标。"
        " [既有 J_bi 配对](../pnp_joint_refinement_v1/paired_forecast_results.json)",
        "EB-PnP V3 保留 `TASK_UTILITY_HYPOTHESIS_NOT_ESTABLISHED`，"
        "Joint Refinement V1 保留 `STRUCTURAL_HYPOTHESIS_NOT_ESTABLISHED`。"
        "S1 已用于开发，保留 `INDEPENDENT_HOLDOUT_NOT_AVAILABLE`。本轮结论限于这些冻结权重和 S1。",
        "## 本地复核",
        "完整路径、命令、资产校验值及实际新增推理次数见[实验清单](experiment_manifest.json)，"
        "新增产物空间和实测资源见[资源报告](resource_report.json)。"
        "有本机资产与项目环境时，可从仓库根目录运行 "
        "`.venv/bin/python -m reproduction.run_pnp_result_diagnosis` 重建诊断。"
        "下载本分支的小型统计后，在仓库根目录执行以下命令可用 Python 标准库重新生成本文。",
        f"```bash\npython3 -m reproduction.pnp_diagnosis_report --report-dir docs/research/pnp_result_diagnosis_v1 "
        f"--a0-status {a0_status}\n```",
    ]
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("docs/research/pnp_result_diagnosis_v1"))
    parser.add_argument("--a0-status", choices=("A0_RESULT_EVALUATED", "A0_RESULT_REUSED"), default="A0_RESULT_EVALUATED")
    args = parser.parse_args()
    with (args.report_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = {row["model"]: row for row in csv.DictReader(stream)}
    paired = json.loads((args.report_dir / "paired_forecast_results.json").read_text(encoding="utf-8"))
    manifest_path = args.report_dir / "experiment_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["official_result"] != args.a0_status:
            raise ValueError("Selected A0 status differs from the archived evaluation")
    report = readme(metrics, paired, args.a0_status)
    (args.report_dir / "README.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
