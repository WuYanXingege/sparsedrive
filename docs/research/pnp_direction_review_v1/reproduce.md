# 只读复核

此为公开归档副本。按用户后续要求上传，status.json 的零写入、零上传指原复审期间。排除任务原文、机器快照与本地日志。复算时请将本目录单独复制为本地目录，与固定在 e7f9a4001d15da455cd74ed94a0fdc653e1df450 的 SceneCoverage 工作树同级，准备已有 D 缓存。下列命令在副本中执行，公开校验和对应归档版本。

使用 Bash。输入路径相对 ../SceneCoverage 与 $HOME/pnp_{dynamic_motion,scene_coverage}_v1，使用固定提交的本地可信缓存，禁止为缺失项重导出。先验摘要，再复算。重算会刷新本目录同名派生表，JSON 键顺序与 RSS 可变。原始设备采样与手工文献判断不从缓存再生成。

```bash
export GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=../SceneCoverage/.venv/bin/python
sha256sum -c SHA256SUMS
bash scripts/state.sh >before.txt
bash scripts/archive.sh >check_inputs.log
"$py" -B scripts/review_checks.py --archive historical --self-test >historical_check.json
"$py" -B scripts/ledger.py >/dev/null
"$py" -B scripts/review.py >analysis.log
"$py" -B scripts/review_checks.py --archive historical --per-log scene_d0.csv >paired.json
bash scripts/state.sh >after.txt
cmp before.txt after.txt
"$py" -B scripts/verify.py
```

review_checks.py 为附件副本，按汇总检查。review.py 用 D 的旧 cohort 与各自折外分片、D0 dev 和 E 逐键校验，输入哈希来自各自 export.json、场景 JSON 和 oof0.json。检查每帧预测索引及身份唯一、GT值与完整掩码，对照 per_log0.csv 和 ci_0.csv。verify.py 用另外的恒等式与异常输入验收，链接检查限路径存在及URL格式，未证明外网长期可达。ledger.py 从各提交 README 重建台账并附手工归纳。未执行 one_check。

增强校验时发现 E 的 id 是 instance 表下标，dev 的 id 为 token（reproduction/pnp_scene_coverage_v1/support.py:57–85），故核对同一 t/j 下标注行 g 相等及两个身份编码一一映射，未读混合原始标注。旧 per_log 的 miss 是浮点文本形式的整数，按数值比较。以上修正后全流程统计及独立检查通过。

归档分支从远端已有的 acd78a5 建立，仅含复核增量。完整逐目标复算依赖未随此次上传的本地 Scene Coverage 代码与缓存。公开文件可独立完成两项汇总复核，在本目录使用安装了 NumPy 的 Python 运行以下命令。

```bash
python3 -B scripts/review_checks.py --archive historical --self-test --per-log scene_d0.csv
```
