"""Rebuild the Chinese state-protocol report from the eight scores and six direct GT comparisons."""
import argparse
import csv
import json
from pathlib import Path

from reproduction.pnp_diagnosis_report import estimate, table


HERE = Path("docs/research/pnp_state_protocol_v1")
ARMS = ("A0_LEGACY", "A384_S0_LEGACY", "A384_S1_LEGACY", "A0_SCENE",
        "A384_S0_SCENE", "A384_S1_SCENE", "A384_S0_SCENE_BN0", "A384_S1_SCENE_BN0")
METRICS = {"NDS": "NDS ↑", "det_mAP": "检测 mAP ↑", "AMOTA": "AMOTA ↑",
           "car_EPA": "车辆 EPA ↑", "pedestrian_EPA": "行人 EPA ↑", "EPA_macro": "EPA_macro ↑",
           "map_mAP": "地图 mAP ↑", "planning_L2": "规划 L2 ↓ (m)"}
SCENE = [(name, name.replace("SCENE", "LEGACY")) for name in ARMS[3:6]]
ADAPTED = [(name, "A0_SCENE") for name in ARMS[4:]]
BN = [(name, name.removesuffix("_BN0")) for name in ARMS[-2:]]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def native_table(rows, contrasts=False):
    fmt = "+.5f" if contrasts else ".5f"
    return table(["比较（前者 − 后者）" if contrasts else "模型与协议", *METRICS.values()], [
        [name, *(format(float(row[key]), fmt) for key in METRICS)] for name, row in rows
    ])


def delta_table(deltas, keys):
    return native_table([(f"{t} − {r}", deltas[t, r]) for t, r in keys], contrasts=True)


def pair_table(paired, key):
    rows = []
    for seed in (0, 1):
        pair = paired["seeds"][f"seed{seed}"][key]
        for cls, label in (("car", "车辆"), ("pedestrian", "行人")):
            r = pair["classes"][cls]
            rows.append([seed, label, f"{r['common']}/{r['eligible']}",
                         f"{r['common_over_eligible']:.1%}", f"{r['common_over_union_matched']:.1%}",
                         f"{r['common_frames']}/{r['common_scenes']}",
                         estimate(r["difference"]["min_ade_m"]), estimate(r["difference"]["min_fde_m"])])
    return table(["训练 seed", "类别", "共同数/有效 GT", "覆盖有效 GT", "覆盖匹配并集", "贡献帧/场景",
                  "ΔminADE [95% 区间] (m)", "ΔminFDE [95% 区间] (m)"], rows)


def series(deltas, keys, metric, digits=5):
    return " / ".join(f"{float(deltas[k][metric]):+.{digits}f}" for k in keys)


def overview(deltas):
    return ("本轮完成五组冻结参数推理和原生评分，以及六个模型对的直接共同目标比较。"
            f"在显式隔离场景后，A_384 两个 seed 相对官方权重的 NDS 差值分别为 "
            f"{series(deltas, ADAPTED[:2], 'NDS')}；在同一适配权重上恢复官方 BN 运行统计，"
            f"NDS 分别改变 {series(deltas, BN, 'NDS')}。地图 mAP 和车辆 EPA 在两个 seed 上均回升，"
            "行人 EPA 均下降，恢复 BN 未带来一致的多任务改善。执行状态为 `STATE_PROTOCOL_DIAGNOSIS_COMPLETE`。"
            " [原生差值](metric_deltas.csv)")


def interpret_scene(deltas):
    return (f"按官方 A0、A_384 seed 0、A_384 seed 1 顺序，NDS 改变 {series(deltas, SCENE, 'NDS')}，"
            f"AMOTA 改变 {series(deltas, SCENE, 'AMOTA')}，身份切换数（IDS）改变 {series(deltas, SCENE, 'IDS', 0)}。"
            "A0 和 seed 0 的检测 mAP、车辆 EPA 均下降，行人 EPA 均上升；seed 1 三项方向都反转。"
            "三个模型的地图 mAP 均略高，规划 L2 均升高。规划点碰撞率 obj_col 持平，"
            f"框碰撞率改变 {series(deltas, SCENE, 'obj_box_col', 6)}（比例）。"
            "相同的边界改动在三份权重上产生了不同的任务权衡。 [各项原生差值](metric_deltas.csv)")


def interpret_residual(deltas):
    return ("场景隔离后，保留自身 BN 的两份适配权重仍表现出检测、跟踪、预测、地图和规划 L2 的退化。"
            "两个 seed 的 AMOTP、IDS、车辆与行人的原生 minADE、minFDE、MR 均高于 A0_SCENE，"
            "但规划框碰撞率均更低。"
            f"按 seed 0 / 1 顺序，EPA_macro 与 A0_SCENE 的差值为 "
            f"{series(deltas, ADAPTED[:2], 'EPA_macro')}，规划 L2 相差 {series(deltas, ADAPTED[:2], 'planning_L2')} m。"
            f"恢复官方 BN 后直接与 A0_SCENE 比较，两者分别相差 {series(deltas, ADAPTED[2:], 'EPA_macro')}、"
            f"{series(deltas, ADAPTED[2:], 'planning_L2')} m。seed 0 的 BN0 NDS 高出 A0_SCENE 0.00763，"
            "但其检测 mAP 仍低 0.01818；seed 1 的 NDS 与检测 mAP 均更低。两个 BN0 的 AMOTA、"
            "两类 EPA、地图 mAP 亦均低于 A0_SCENE，规划 L2 均更高。 [原生分项](metrics.csv)")


def interpret_paired_residual():
    return ("在与 A0_SCENE 共同匹配的车辆上，保留适配后 BN 时，seed 0 / 1 的 minADE 分别增加 "
            "0.1226 / 0.0926 m，minFDE 增加 0.2160 / 0.1793 m，四个区间均高于零。"
            "共同匹配行人的四个误差点估计也均为正，其中只有 seed 1 的 minFDE 区间全正。"
            "恢复官方 BN 后，直接与 A0_SCENE 比较，两个 seed 的车辆和行人 minADE、minFDE "
            "区间全部高于零。这些比较覆盖各自有效车辆 GT 的 60.3%–61.3%、行人 GT 的 41.0%–44.2%，"
            "结论只适用于每一对实际共同匹配的目标。 [共同 GT 比较](paired_forecast_results.json)")


def interpret_bn(deltas):
    return ("两个 seed 均获得地图 mAP 和车辆 EPA 的改善，同时行人 EPA 均下降。seed 0 的检测 mAP、NDS、"
            "AMOTA 上升，seed 1 的三项均下降。规划 L2 在 seed 0 升高、seed 1 降低。"
            f"EPA_macro 在 seed 0 下降，在 seed 1 数值接近持平（差值 {series(deltas, BN, 'EPA_macro', 7)}）。"
            f"同一权重上恢复官方 BN，身份切换数分别改变 {series(deltas, BN, 'IDS', 0)}，"
            f"车辆 MR 改变 {series(deltas, BN, 'car_MR')}，行人 MR 改变 {series(deltas, BN, 'pedestrian_MR')}。"
            "车辆、行人的原生 minFDE 在两组均上升。规划框碰撞率在 seed 0 上升 0.000299，"
            "seed 1 的原始差值约为 −5.17×10⁻¹¹，在原生日志显示精度下持平。obj_col 两组均持平。两种 BN 状态直接比较时，"
            "所有 8 个共同目标误差区间均含零。seed 0 行人的 minFDE 点估计增加 0.1634 m，"
            "区间为 [−0.0375, +0.3319] m；现有覆盖与区间无法支持两个 seed 的共同目标轨迹误差一致下降。"
            " [原生差值](metric_deltas.csv) · [直接配对](paired_forecast_results.json)")


def recommendation():
    return ("**优先取得未参与开发的独立录制，验证 A_384 相对官方起点的跨任务差距。** "
            "可沿用本轮冻结权重与 scene_reset 协议。当前 S1 中，边界处理的影响随权重而变，"
            "BN 恢复对两个 seed 的检测效果也出现反转；在同一 S1 上追加结构或适配参数搜索，"
            "无法回答这些差异是否会在新录制中重现。")


def build(report_dir):
    rows = {r["model"]: r for r in read_rows(report_dir / "metrics.csv")}
    delta_rows = read_rows(report_dir / "metric_deltas.csv")
    deltas = {(r["treatment"], r["reference"]): r for r in delta_rows}
    paired = json.loads((report_dir / "paired_forecast_results.json").read_text(encoding="utf-8"))
    if set(rows) != set(ARMS) or len(delta_rows) != 9 or set(deltas) != set(SCENE + BN + ADAPTED):
        raise ValueError("Expected eight scores and nine prespecified treatments with matching references")
    if (paired["scenes"], paired["frames"], paired["shared_official_reference"]) != (19, 765, "A0_SCENE"):
        raise ValueError("Paired results must use the frozen S1 development cohort")
    for seed in (0, 1):
        names = paired["seeds"][f"seed{seed}"]
        bn = BN[seed]
        expected = {"scene_minus_official": (bn[1], "A0_SCENE"), "official_bn_minus_native_bn": bn,
                    "official_bn_minus_official": (bn[0], "A0_SCENE")}
        if set(names) != set(expected):
            raise ValueError("Unexpected comparisons in paired results")
        for key, (treatment, reference) in expected.items():
            p = names[key]
            if (p["treatment"], p["reference"]) != (treatment, reference) or set(p["classes"]) != {"car", "pedestrian"}:
                raise ValueError(f"Incorrect direct comparison: {key}")

    blocks = [
        "# PnP 场景隔离与 BN 运行统计诊断 v1",
        overview(deltas),
        "## 冻结模型和推理状态",
        "A0 是已经接受官方 Stage 2 训练、在本地 S1 上更新 0 次的权重。A384_S0 与 A384_S1 "
        "分别为完成 384 次有效适配更新的两个训练 seed。本轮在相同的 19 个 S1 开发验证场景、765 帧上，"
        "从三份现有权重执行五组单卡推理。新增训练与优化更新均为 0，数据下载量为 0 字节。"
        "此前的三组 legacy 预测和原生评分直接复用。 [实验清单](experiment_manifest.json)",
        "A0_SCENE、A384_S0_SCENE 和 A384_S1_SCENE 使用各自权重中的 BN 缓冲区。"
        "A384_S0_SCENE_BN0 与 A384_S1_SCENE_BN0 使用同一训练 seed 的已适配参数，只把实际 BatchNorm "
        "模块的 running_mean、running_var 和 num_batches_tracked 在内存中替换为官方值。"
        "模型中共有 55 个 BN（图像骨干 53 个，预测头 2 个），对应 165 个缓冲区。"
        "干预前后 1,159 个具名参数的整体哈希相同；具名非目标缓冲区实际为 0 个。"
        "因此卷积、BN affine、注意力和预测头参数均保留。num_batches_tracked 随来源恢复，在常规 eval 中不参与归一化数值，"
        "也不能用于推算优化器更新次数。",
        "scene_reset 在首帧和 18 次真实场景切换的前向计算之前清空检测和地图 instance_bank、运动规划 "
        "instance_queue，并清除实际存在的时序 DN 缓存。同一场景的相邻帧正常传递历史。"
        "A0 连续处理首场景 41 帧后，从相同缓存和 RNG 状态回放下一场景首帧。检测头与地图头各 5 个时序注意力层"
        "在 legacy 路径使用了上一场景的缓存。在 scene_reset 路径观察到空历史，随后一帧恢复使用本场景历史。"
        "这五组采用 scene_reset 评测协议，三组历史记录仍按 legacy 解读。"
        " [评测协议和执行命令](protocol.md) · [真实帧及状态审计](state_intervention_audit.json)",
        f"实际评测顺序 SHA256 为 `{paired['sample_sequence_sha256']}`。检测、跟踪、预测、地图和规划使用原生评分器。"
        "EPA_macro 为车辆与行人 EPA 的等权平均。箭头表示较优方向。表内原生数值保留五位小数，差值从原始精度计算。"
        "完整 CSV 另含误差分项、ID 切换数（IDS）、"
        "轨迹未命中率（MR）、规划碰撞率等；分时距规划值的精度以原生日志显示为限。 [8 行完整原生指标](metrics.csv)",
        native_table([(name, rows[name]) for name in ARMS]),
        "## 1. 显式场景隔离如何改变同一权重的结果？",
        delta_table(deltas, SCENE),
        interpret_scene(deltas),
        "## 2. 场景隔离下，适配权重与官方起点还相差多少？",
        delta_table(deltas, ADAPTED),
        interpret_residual(deltas),
        "下面每行先在同一帧、同一 GT 行上作差。各模型单独执行同类一对一匹配，要求解码分数 ≥ 0.2、"
        "当前 LiDAR XY 中心距离 ≤ 2 m。只保留 12 步未来全部有效的 GT，车辆对应 car 类，行人对应 pedestrian 类。"
        "用解码的 6 个轨迹模态分别独立求 "
        "minADE 和 minFDE。误差差值均为前者减后者，负值表示改善。场景有放回重采样 2,000 次，"
        "RNG seed 为 0，每次以目标数加权，报告第 2.5 和 97.5 百分位。各对分别取共同集合。"
        " [匹配数、独有数、共同目标绝对误差及区间](paired_forecast_results.json)",
        "**适配权重保留本身 BN，A384_SCENE − A0_SCENE**", pair_table(paired, "scene_minus_official"),
        "**适配权重恢复官方 BN，A384_SCENE_BN0 − A0_SCENE**", pair_table(paired, "official_bn_minus_official"),
        interpret_paired_residual(),
        "## 3. 可学习参数固定时，恢复官方 BN 运行统计能否改善两个 seed？",
        delta_table(deltas, BN),
        "**同一适配权重，A384_SCENE_BN0 − A384_SCENE**", pair_table(paired, "official_bn_minus_native_bn"),
        interpret_bn(deltas),
        "固定参数后替换 BN 缓冲区可以检验它们对当前推理结果的影响。训练期间冻结 BN 统计会改变梯度轨迹，"
        "这项推理干预无法衡量该训练方案。已经适配的卷积与 BN affine 参数也可能与官方统计不再匹配。"
        "本轮只在 scene_reset 下干预 BN，两个因素的交互仍未知。原生 CUDA 有已知数值非确定性，"
        "每组只有一份预测，无法从这些单次结果估计重复推理波动。 [原生差值](metric_deltas.csv)",
        "## 4. 下一阶段的唯一优先事项",
        recommendation(),
        "两个训练 seed 共享 A0_SCENE。场景区间固定模型权重与匹配规则，未包含重新训练的随机性；"
        "同一录制中的场景也可能相关。原生 NDS、AMOTA 等整体指标只采用全 S1 原生评分。"
        "本轮只改动推理时的场景边界，历史训练中的缓存是否影响了权重仍未知。"
        "EB-PnP V3 保留 `TASK_UTILITY_HYPOTHESIS_NOT_ESTABLISHED`，Joint Refinement V1 保留 "
        "`STRUCTURAL_HYPOTHESIS_NOT_ESTABLISHED`，S1 保留 `INDEPENDENT_HOLDOUT_NOT_AVAILABLE`。"
        " [上一轮封存报告](../pnp_result_diagnosis_v1/README.md)",
        "原始预测、评分路径、各输入哈希及耗时已登记。"
        "仅使用已归档的小型统计，可在仓库根目录运行 `python3 -m reproduction.pnp_state_report` 重建本文。"
        " [实验清单](experiment_manifest.json) · [资源记录](resource_report.json)",
    ]
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=HERE)
    output = parser.parse_args().report_dir
    text = build(output)
    (output / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
