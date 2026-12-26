# 仅复算 P0

在本机执行以下只读验收。校验清单包含清理审计记录，命令不调用任何删除程序。

verify.py 从 raw.json、离线文件、banks.json 和原 D 名单独立重建供体、双循环损失、录制表、逐删、区间和判定。detail.csv.gz 为有键的主窗口。离线文件 的 idx 对应 raw.json 零基行，矩阵列为 DET、P、I、G，缺失为不入组。banks.json 中下标对应 windows 行，键为折号接格号。common、old 是共同参照，online、diff 是在线同 ID 对照，early、late 为时长对照，omit_ 为内存排除。weighted_log.csv 先按录制取绝对偏差再窗口加权，sensitivity.csv 的 weighted 为直接池化。

生成步骤由 protect.py、extract.py、replay.py、stats.py、render.py、tests.py 实现，计时见 time.log。原始验收需同一签名的本机 D 资产。封存后不在此目录重新生成。cleanup 下代码仅供查看，禁止重放删除。工程处理见 repairs.md 与 cleanup/repair.md。
