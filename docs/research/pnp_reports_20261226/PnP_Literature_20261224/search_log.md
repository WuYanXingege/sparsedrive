# 检索与复核日志

2026-12-24，中国标准时间。11:16 起。第一批已保存 initial.md。先看 PnPNet、UniAD、Xu、Feng、ForeSight 的原文片段，再查项目。使用 Web、arXiv、CVF 和作者链接，专门的 Scopus、ScienceDirect、Crossref MCP 未挂载。没有将项目资料用于外部检索。

第二批已经核对本地四个固定提交及独立归档。发现 RAHQ 离线文件、VEQ 离线文件、P0 raw.json 可严格关联。audit.py 只读统计及位姿，不调用模型。首先核对历史表的空录制行和严格分母，再探索真值角、中心分解、恒速与时序几何负例。后续问题及分组据此选择，均非预注册。P01–03 原文记录已落盘。

第三批追加实证检查。用 OMSIA 原清单逐一核对 离线文件 与 A0、R0、R1 的长度和 SHA-256，再在该流内部复算，见 replicate.py。发现原始历史行可支持径向平移对照。未复用别流轨迹或当作新留出。补查 R22 早期稿和改版，表号不同，固定为 v1。复查 R11、R33、P03、P22、E24。核对作者仓库的 blob，未执行外部代码。

第四批合并核心 P、真实误差 E、近期联合系统与深度 R、运动表征 T 四表。第五批最后反查时追加 P32，修订 E10 的会议信息，重新执行分组和去重。详细原批次记录在文末，批内数字保留为过程记录。**以本节统一口径为准**。检索截止 2026-12-24，面向英文公开材料。先读论文的初判见 [initial.md](initial.md)，已知任务书中的项目摘要。

|互斥主类|去重筛查|正文含精读|其中精读|仅摘要|仅书目|仅扩展摘要|
|---|---:|---:|---:|---:|---:|---:|
|A 传感器或实际感知进入其他目标预测|54|51|22|2|0|1|
|B 组件、给定历史和邻近问题|66|54|12|11|1|0|
|C 误差与评价分析|18|11|4|7|0|0|
|总计|138|116|38|20|1|1|

- 主办方类别按行计，筛查为主会78、期刊40、仅核到预印本16、一般 Workshop 2、竞赛报告1、非归档扩展摘要1。正文为主会72、期刊贡献族28、预印本13、Workshop 2、竞赛报告1。精读为主会29、期刊3、预印本4、Workshop 2。2025–26 年55项，42项正文。2022–26 年共114项候选，正文93项。年度按 CSV 所列会议年、卷年或明确标出的先行年，不以 arXiv 日期统改。完整预印本栏见 [preprints.csv](preprints.csv)。
- 更窄的车载或道路传感器、检测或跟踪输出直接产生动态目标未来的核心清单有36项。P01–03、P05–08、P10–18、P27，E01、E05、E06、E08、E09、E18，R01–06、R08、R09、R11、R13、R15–17。其余15项 A 正文另保留用于迁移比较，包括 P22，E03、07、10、12–14、16、32，R07、14、31、32，T16、35。涵盖给定历史或 ID 加视觉、平台不同、图像坐标或协作观察。有传感器输入不保证历史来自真实在线匹配。核心36也不是36篇固定检测干预。仅用在线地图加标注运动历史的 E19/E23 和栅格 P09 列 B，主要贡献是误差评估的 E02/E04 列 C。
- A 正文有10个期刊贡献族。所有正文的28个期刊族中，仅统计期刊原文或对应作者版、场所属 TPAMI、TIP、T-ITS、TNNLS、TR-C、RA-L 的例子就有 P17、P21、P29、E22、E32、E34、R19、T13–15、T17–22 共16项。涵盖邻近技术，不能称16篇期刊直接研究本系统。E14、E18 只核前身正文与期刊摘要，R14、R16、R20、T08 等按可见早版记录，不将其数值移到终刊。T01 的 MTR++ 不另加一期刊。未核实 IJCV、T-RO、IJRR 中足够贴近且可确认的同类增量。无分区评价。
- 筛查按题名、摘要和原问题，排除位姿求解、即插即用及无邻车预测的纯规划，保留少数能混淆题名或构成机制反例的排除记录。正文须读方法与实验。精读追查原式、图或图注、单项消融或其缺失、边界及可取得的附录。对 PDF 图文提取不全的项目不猜测矩阵打勾项。作者列部分按第一作者 et al. 简记。未核到仓库、录用或独立补充不等于没有。稿件、论文集和代码不重复计数。
- 规范题名、arXiv 根号、DOI、作者与方法人工聚类，统一表按编号、链接与去标点题名再校验。P04→R11，P20→T15 在核心表生成前合并。R12→E19、R30→E23 补入原文链接和表内比较。期刊扩展见 version，T01 增对称场景与多主体引导，R01 期刊含 SparseDMAD，P25 增运动补偿等见后续作者版，R08 为独立新工作。P13 与 T37 标题不同，R05 与 R26 同名不同课题。非归档 R28 仅附记。

核心检索使用学术与普通网页检索、arXiv、CVF、PMLR、ECVA、DBLP、IEEE 书目、作者归档、OpenReview、出版社页面及 GitHub。可直接取得的核心原文用 PDF 文字与版面交叉定位。示例检索串如下。

- `joint detection and motion forecasting`、`joint perception prediction tracking loop LiDAR`、`end-to-end trajectory prediction agent queries nuScenes`，以 PnPNet、MotionNet、ViP3D、SparseDrive 为起点，上溯 IntentNet、Fast and Furious、DSDNet、ILVM，下查 DeTra、ForeSight、MASAR、MC-DeTra。
- `prediction to perception feedback`、`motion forecasting real-world perception tracking errors`、`semantic motion decoupling`、`task interference joint detection forecasting`，再对照 R01 的断梯度、P09 的多目标优化、R06 的任务连边。以 R11、E01、E02、T02 为引文入口，回看原参考文献并按后继方法及原题搜索，不把命中篇数当成引用数。
- 用信息流反查 `motion forecasting localization radial correction trajectory proposals uncertainty denoising forecast det offset refine`、`trajectory prediction selective denoising observations forecasting error impact correct trajectory hit loss`、`longitudinal error trajectory prediction depth ambiguity resolution`。分别追到位置精化 P03/P22、对齐 R22、深度 P23–26/R33–35、E24 的下游排序和 T07 的集合覆盖。P32 [作者版](https://arxiv.org/pdf/2411.17376) §3.3 与表4、[正式会议信息](https://research.nvidia.com/labs/twn/publication/icra_2026_realtraj/)补录，JRDB 比较含合成定位噪声。未传出任何项目输入。
- 方向、关联和任务梯度的同义操作包括按时分段采路点、极坐标累积方向与幅值、按同人亲和混合历史、仅交换截断梯度参考点。详见下列批次。P13/P16 仍按公开预印本，P25 扩展状态未核。E10 由 [UNCV 议程](https://uncertainty-cv.github.io/2026/program/)的 accepted full papers 修订为 ECCV 2026 Workshop。R22 早稿 v1 的图3、式3、表1不可按新版同表号引用。E07 用[会议 PDF](https://events.infovaya.com/uploads/documents/pdfviewer/ea/62/218753-5319.pdf)复核。
- 定稿查否逐条重回 [P03 表4](https://arxiv.org/pdf/2005.14711)、[R11 §3.4](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/12207.pdf)、[P22 表III](https://arxiv.org/pdf/2503.03535)、[R22 v1 表1](https://arxiv.org/pdf/2206.07705v1)、[E24 第5页](https://openaccess.thecvf.com/content/ICCV2025/papers/Li_NATRA_Noise-Agnostic_Framework_for_Trajectory_Prediction_with_Noisy_Observations_ICCV_2025_paper.pdf#page=5)。P03 的百分数是移除模块后相对恶化。R11 当前位姿对所有模式共用。P22 预测改善时定位可变差。E24 直接比较去噪前后最佳误差。重试 CVF 普通链接及 ECVA 补充曾报错，E24 另用已索引 PDF 内页，R11 补充按前批已读内容。相关机制已足够否决宽泛主张。
- 停止理由是四个候选均找到多个直接或局部先例，最后检索收敛到已有几类操作，剩余决策需要同流可观测信号。检索不保证穷尽刚更新或未被索引的稿件，未对每个链接逐一做实时可达性测试。各批次正文、未取得的补充和付费墙另记。所有原始工作表在 batches/，最终解释优先使用合并后的 papers.csv、deep_reading.md 和本日志。

本批只用公开文献。先查 arXiv、CVF、ECVA 原文，再用作者主页、IEEE/ACM 条目、出版社 DOI、会议议程、DBLP 与高校机构库交叉核实。图示经可检索 PDF 的图注、图内标记和结构描述或作者 HTML 复核，非逐页人工目测全部附件。未通过订阅库做系统全量引文统计。

- 初查 `"Whose Track Is It Anyway?" trajectory prediction`、`"real-world perception inputs" motion forecasting`、`VisionTrap trajectory prediction text`。按 E01 引文回溯 E05，E06 §5 和 E09 表 V 反查 E02 之后的模块化真实感知训练。E01、E02、E05 揭示故障条件下的效果和总体错因排序可以不同。
- 继续用 `"tracking errors" motion forecasting velocity estimation noise`、`perception error downstream trajectory estimation heading`、`occlusion forecasting imperfect history missing`、`T2FPV CoFE ego-view`。从 E04 的参考文献找 E08、E20、E27、E28，E12 向前追 E07 和 E11，E10 向前追 E24、E18，E19 向前追 E23。E12 参考文献亦含 E01。E29–E31 针对刻意扰动，保留摘要筛除。
- 再查 `rotation last target heading angle perturbation training`、`heading orientation noise robustness trajectory prediction augmentation`、`tracker covariance noisy observations teacher student trajectory prediction`、`map uncertainty online vehicle trajectory`、`ego-view pedestrian intention motion decoupling`。以关键运算检索 E04、E10、E12、E23、E24、E28。追到 2026 年 12 月，不能据此排除刚发布、数据库未收录或使用不同术语的先例。
- 定向期刊复查以 `IEEE Transactions`、`RA-L`、`trajectory forecasting from detection`、`pedestrian ego motion intention`、`cooperative occlusion` 及精确题名、作者组合。E32 图 6 给出实质反例，自车停在人行横道且人走向车时，单意图线索比再加自车速度和场景相关性的组合更好。E34 图 17–18 分析他车可能主导行人启停，属于意图分类证据。
- 剔除同贡献版本后本批 35 条，A/B/C 分别 17/7/11。查方法及实验 29 条，16/5/8。含精读 12 条，9/0/3。6 条排除保守按仅摘要，E26、E33 另见部分正文但目标分别是图像点及摄像机佩戴者，均不计正文。E26 只有 arXiv 作者对下一年会议的注记。E06 合并挑战报告和 Workshop。E28 是 [IFAC World Congress](https://research.tue.nl/en/publications/robustness-benchmark-of-road-user-trajectory-prediction-models-fo/) 的会议论文，虽有卷期也不计期刊。
- 正文层中 6 个期刊家族。E22、E25、E32、E34 核到对应同题作者正文，E25 是相关专业期刊，未归作目标领域高水平期刊。E14、E18 仅能核到 [T-IV 条目及摘要](https://ieeexplore.ieee.org/abstract/document/10433742) 和 [TPAMI 条目及摘要](https://www.computer.org/csdl/journal/tp/5555/01/10122126/1N0sw04YRnW)，核心机制在高度对应的不同题前身正文核读，期刊独有增量未确认。两组各算一次，若只计同题期刊全文应剔除这两项。E35 仅 [PubMed 摘要](https://pubmed.ncbi.nlm.nih.gov/39186409/)。
- E03 查 [ECCV 补充](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/01005-supp.pdf)，[项目页](https://moonseokha.github.io/VisionTrap/) 见数据链接未核实源码。E23 查 arXiv 附录，尤其表 5–6。E07、E12、E19 的 PDF 网页解析失败后改用 arXiv 作者 HTML。E01 项目页、E28 脚注短链接未能解析。E10、E12 提及的补充未另取得。E09 核 [作者发表记录](https://yuan-yin.github.io/publications/) 及 [项目记录](https://valeoai.github.io/publications/ppt/)。仓库列只作可追查入口，不把仓库存在本身当成复现实验。
- 末次核对回读 E01 表 2 与指标求最小次序、E02 表 I 和 IV、E04 表 4–5、E06 表 4、E12 表 4/6、E23 附录及 E28 表 1–2。未把 mAP 的相对变化当绝对百分点，也未将 E28 的 90° 压力测试当作真实偏角估计。反向检索再次落在已核机制后结束本批。

- 第一批按英文题名、作者组与会议检索 DMAD、MASAR、ForeSight、DualAD、PARA-Drive、Li‑ViP3D++、DeTra。检索入口为 web，核对 KIT、OpenReview、作者实验室、CVF、ECVA、arXiv、GitHub。查询包括 `"joint detection and forecasting" autonomous driving trajectory 2026 camera LiDAR`、`"end-to-end trajectory prediction" real world nuScenes Detection tracking 2026 agents`、`"joint perception and prediction" motion lidar`。沿 MASAR 的外观历史与 DeTra 引文反查 ForeSight、FutureDet 等。排除 DualAD: Dual-Layer Planning… 同名项和纯规划 Foresight-Driven 工作。
- DMAD 匿名稿与期刊版表号不同，改用 [KIT 收录终版](https://publikationen.bibliothek.kit.edu/1000189166/171203001)。ForeSight 读作者版含附录。[主会议论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Papais_ForeSight_Multi-View_Streaming_Joint_Object_Detection_and_Trajectory_Forecasting_ICCV_2025_paper.pdf)。MASAR 由[实验室引用条目](https://iv.ee.hm.edu/projects/masar/)核 ICRA，Li‑ViP3D++ 由[KIT](https://publikationen.bibliothek.kit.edu/en/1000195374)核 IEEE Access，均援引作者版表号。DeTra 核 ECVA 正文与补充。图按论文 PDF 图文、图注和结构说明核对，web 部分 PDF 截图失败，未将文字抽取缺失的图中细项当作证据。
- 第二批按 SparseAD、GenAD、FocalAD、BEVTraj、SIPTraj、SparseDriveV2、MC-DeTra、FutureLift 原题与年份、venue 检索，沿 DeTra 前向核查第三方扩展，沿 Gu 等的地图不确定性工作查双头估计和扩散替代。正文来源另有作者页面、arXiv 全文解析、MDPI，元数据交叉使用 [DBLP](https://dblp.org/db/journals/tai/tai7.html)、[Twente](https://research.utwente.nl/en/publications/an-end-to-end-framework-of-road-user-detection-tracking-and-predi/)、[OUCI](https://ouci.dntb.gov.ua/en/works/9ZPbxava/)、[Oxford DOI](https://doi.org/10.1093/jcde/qwag088)、[IEEE](https://ieeexplore.ieee.org/document/11219625/)。R14、R16、R20 只向所读作者版本归属技术细节。R08 非 R11 作者代码，含新损失与独立实验，分开计。R04 与 Li-ViP3D、R13 与 VEHITS 框架前身均按家族合并，差异见 version。R10、R23、R24 综述用于扩词，未计方法正文。
- 第三批逆向检索 `"depth errors" "trajectory prediction" monocular pedestrian 3D`、`"trajectory prediction" "depth estimation" reduce depth errors future motion forecasting`、`"along the ray" multi-view nuScenes camera 3D query denoising`、`longitudinal error trajectory prediction depth ambiguity resolution`、`camera depth ambiguity trajectory 3D multi object tracking motion uncertainty reprojection`。分别核对 R22 的评测、R28 的深度置换、R29 的跟踪、R31–32 的图像与深度、R33–35 的射线查询和监督，并追到 ACM MM、AAAI、ECCV 正式版本或记录。[ICRA PBP 节目单](https://workshop-pbp2026.github.io/)明确 R28 是无正式论文集的扩展摘要，虽核了两页原文、结构和表，只作弱证据。R35 早版 BEAM 与正式 Ray Denoising 合并。R05–06 未取得单独补充文件，只计正文核读。
- R 批内部去重后35项（A18/B13/C4），核过方法与实验28项（A18/B9/C1，其中期刊8），含六问10项（A8/B1/C1）。这两个深度层均含 R28，扣除后为27和9。A 按直接摄取传感器或实际跟踪输出划分，其中 R07、R14 有外部历史条件，R31 是视角补偿的二维框，R32 是车载视频，均不等同于三维原生 EPA。仅以在线地图补充给定运动历史的 R12、R20、R30 保守列 B。预印本栏指仅核实公开稿，不排除已经有其它录用版本。上述仅为分批统计，完整台账如跨批去重以总数为准。

2026-12-24，第一批核对 NeurIPS Proceedings、CVF、arXiv、PMLR、IEEE Xplore 和补充材料。已记录 T01–03 和 MTR++ 扩展，按一个贡献计。查询包括 MTR++ TPAMI、HPNet QCNet EqMotion CVPR、Y-net ICCV、trajectory prediction direction speed、trajectory prediction path speed decoupled、trajectory forecasting coverage miss rate dense goals、heading orientation noise rotation robustness、historical prediction attention。以正文方法、实验同表、补充训练细节相互检查。图中描述结合文字读取。CVF 部分直接 URL 不通，改由已索引 PDF 全文和单独的 supplemental 命中读取。

第二批追踪 EqMotion 和 QCNet 补充证明、PGP 作者版附录、DenseTNT 补充表及 PiH、Pivot-Centric、Streaming Real-Time、EKF 融合等。反查检索包括 velocity magnitude angle polar pedestrian prediction、path and speed profiles conditioned、multi-modal trajectory set optimization expected coverage maximum displacement、pivot dynamic guidance、turning stop-and-go、2026 endpoint streaming。核对 CVF 摘要页所链主文、PMLR 论文集出版年及作者代码、DBLP、PubMed、作者校方页面、IJCAI 正式目录。Y-net 补充文件与 IJCAI 个别图的独立截图不可得，正文图示文本和公式可读。不据不明确的打勾列推断增量。PiH 直接 arXiv PDF 页面在网页工具中未加载，正文按被索引的短题作者版本核读并与 arXiv 题名、作者、摘要和 IEEE Xplore 收录信息交叉核对，期刊版细部增量未确认。

第三批以 motion intention residual polar、pedestrian intention direction magnitude、motion graphs partial detection、time-to-event pedestrian stop and go、agent vs lane masking recall PGP、kinematic feasibility pedestrian unicycle、continuous driving trajectory relay、goal-conditioned multi-agent LiDAR 和期刊全题名反查。沿 T07 追溯 T25 的全程去重，沿 QCNet/HPNet 查到 T09，沿 T26 查到 T10，沿 PGP/DenseTNT 查到 T12 的输入损坏试验。T23 通过 AAAI 正式文稿与作者版交叉核对式 (6)–(8)，其与 T24 虽同作者，主要条件信息和训练机制不同。T33 的 arXiv 注记仅是投稿，作者主页仍列预印本。T22 仅作为控制约束和受控多样性邻接证据，绝不计入直接 PnP。T36 仅 TRID 书目和摘要，不能据摘要描述具体门控公式。

本分表与 R、E 批次合并前已剔除重复的 FLDCRF、UATP 和 Information Fusion 综述。最终 40 行，35 篇核读正文，含 10 篇精读，另 5 篇仅摘要。35 篇中 A 为 2 篇（T16、T35 都是给定历史再加传感器上下文，严格的真实检测输入口径应另扣），B 为 31 篇，C 为 2 篇。主会 21、正式期刊 11、预印本 2、Workshop 竞赛稿 1。未把 MTR++ 在 T01 之外另计。代码列仅标识关联仓库，不代表该分表做了逐个运行或复现。临时 PDF 直连遇 403 和超时，切换到索引全文、作者与出版社可见版本。未使用摘要填补表格。新增命中主要重复多阶段点引导、场景流式重用和意图分解，停止此分支扩展，并保留付费墙、个别补充与迟收录版本的缺口。

北京时间 11:54–11:57。检查合并表的15列、唯一编号、规范题名、URL、年份、发表类别计数和预印本子表。38条精读与1条扩展摘要逐一对应六问。矩阵24行核对证据编号和链接。报告内固定 Git 链接逐项核实本机对象。R50 指 ResNet-50，P04、P20、R12、R30 只保留去重关系。检查配对四格守恒、终点与全程包含关系和跨表分母。重跑两份只读复算，9个派生统计文件与重跑前字节哈希相同。Mermaid 经本地隔离浏览器渲染及目视检查，SVG 保存为矢量文字。未执行外部仓库的模型。原始分批表仅保留过程记录，正式引用以合并表为准。
