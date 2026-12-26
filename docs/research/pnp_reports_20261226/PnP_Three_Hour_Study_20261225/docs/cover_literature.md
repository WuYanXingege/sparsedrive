# 两套轨迹压成六条，哪些理论已有先例？

**建议把研究问题放在固定输出预算下，如何控制两套预测合并时的最坏损失。** 轨迹覆盖、同步轨迹的连续中心聚类、预置中心和最坏遗憾各有直接先例。下列核查不支持对这些组成部分或其组合宣称首创。

- **相同距离和覆盖条件。** Phan-Minh 等的 [CoverNet，CVPR 2020，第 3.3 节、式 1](https://openaccess.thecvf.com/content_CVPR_2020/papers/Phan-Minh_CoverNet_Multimodal_Behavior_Prediction_Using_Trajectory_Sets_CVPR_2020_paper.pdf#page=3) 用同步时刻欧氏距离的最大值衡量整条轨迹。给定容差，从训练轨迹库中贪心选取尽量少的代表。这里给定每个场景的输出条数，求最小容差，并允许合成代表。
- **多套预测压成六条。** Song 等的 [RealMotion，附录 B.1](https://openreview.net/pdf/2a125e7a1eda481ef4cf87ee407026f462a9ee79.pdf#page=13) 将六个子模型的 36 条预测聚成六类，输出簇内均值。固定预算的集成压缩已有现成对照。
- **联合优化输出集。** Distelzweig 等的 [Motion Forecasting via Model-Based Risk Minimization，式 2–3](https://arxiv.org/pdf/2409.10585#page=4) 以多模型的加权候选近似未来分布，用梯度法最小化期望 minADE。这里每条输入路径都须受保护，低分离群路径也可能决定最优半径。应比较两种目标对常见行为和少见行为的影响。

设 $P,Q$ 各含六条预测，最高分路径同为 $a$。记 $U=P\cup Q$，去重后至多 11 条。输出 $S$ 含 $a$ 和至多五条可自由取值的路径。对同步采样的轨迹定义
$$
d(x,y)=\max_t\|x_t-y_t\|_2,\qquad L(S,y)=\min_{s\in S}d(s,y).
$$
这里从头到尾用同一条代表。若允许的未来集合 $\mathcal Y$ 包含 $U$，则
$$
\sup_{y\in\mathcal Y}\big[L(S,y)-\min\{L(P,y),L(Q,y)\}\big]
=\max_{u\in U}\min_{s\in S}d(u,s)=R(S).
$$
左边的参照误差为 $L(U,y)$。取最接近 $y$ 的 $u$，再取最接近 $u$ 的代表，由三角不等式得到上界。令 $y$ 取覆盖最差的输入路径便取等。这是经典 Hausdorff 距离函数表征的单向形式，参见 [Kraft，定理 1 及其证明](https://arxiv.org/pdf/1812.06740#page=3)。若真实可行未来排除部分输入路径，仍有上界，等号未必成立。

[Agarwal 与 Zhang，COLT 2022，第 2 页](https://proceedings.mlr.press/v178/agarwal22b/agarwal22b.pdf#page=2) 研究相对每个测试分布内最优模型的最坏期望遗憾。这里固定一个场景，逐个未来与两套完整预测中更优的一套比较。允许任意集中在单条路径上的概率分布时，最坏期望增量也能达到 $R(S)$。这项等价不提供分布校准或跨域泛化保证。

**连续中心已有同形目标。** Durocher 与 Hassan 的 [Clustering Moving Entities in Euclidean Space，SWAT 2020，式 2](https://drops.dagstuhl.de/storage/00lipics/lipics-vol162-swat2020/LIPIcs.SWAT.2020.22/LIPIcs.SWAT.2020.22.pdf#page=3) 要求每条轨迹全程属于同一簇，簇内每个时刻用最小包围球，取各簇各时刻的最大半径。二维即最小包围圆。这里的“连续”指自由中心可在空间中取值，时间仍按相同采样点对齐。该文[定理 17–18](https://drops.dagstuhl.de/storage/00lipics/lipics-vol162-swat2020/LIPIcs.SWAT.2020.22/LIPIcs.SWAT.2020.22.pdf#page=12) 给出最远点优先的 2 近似。从 $a$ 开始选中心即可保留它，因 $a$ 是输入点且可作为任意初始点，原保证仍成立。重算包围圆时只更新其他中心。

**小集合可以精确求解。** 对 $A\subseteq U\setminus\{a\}$，令 $r(A)$ 为逐时刻最小包围圆半径的最大值，令 $D_0(A)=\max_{x\in A}d(x,a)$，空集代价为零。按最后一个自由中心分配的整条路径子集枚举，
$$
D_j(A)=\min_{B\subseteq A}\max\{D_{j-1}(A\setminus B),r(B)\}.
$$
所求为 $D_5(U\setminus\{a\})$。预计算半径后，转移数为 $O(5\cdot3^{|U|-1})$。这是集合划分的直接动态规划，通用集合覆盖和划分算法可参见 [Björklund 等，SIAM J. Comput. 2009，第 1 节](https://www.cs.helsinki.fi/u/mkhkoivi/publications/sicomp-2009.pdf#page=1)。精确性要求各步中心可独立选取，加入速度、转向或车道约束后须另证。

**强制插入单条路径是条件选址的特例。** 设 $E$ 为原六条中可编辑的五条，要求 $a$ 和新增路径 $q$ 各占一个输出位置且原样不动，余下四个中心自由。此时保护原集合的最小半径为
$$
\min\left\{
\min_{e\in E}d(e,q),\
\tfrac12\min_{e,f\in E,\ e\ne f}d(e,f),\
\min_{e\in E}d(e,a)
\right\}.
$$
若有一条由固定中心接收，其余四条可各自保留。否则至少两条共享中心，最近一对的逐点中点达到半距下界。这正符合 [Chen 与 Chen，Operations Research Letters 2010，引理 1](https://www.tau.ac.il/~chenr/Pubs/conditional.pdf#page=2) 的条件 $p$-中心分解。此处将其用于轨迹度量。若 $q$ 只需被覆盖，固定中心仅余 $a$，应改为在 $E\cup\{q\}$ 上取最近对半距与到 $a$ 最小距离两者的较小值。

**值得检验的是保证的实际价值。** 对任意阈值 $\tau$，若任一输入集合的全程误差 $\le\tau-R(S)$，输出仍能在 $\tau$ 内命中。这个条件没有覆盖阈值附近的全部样本。建议对同一候选池固定最高分路径，比较均值聚类、加权风险、最远点与精确解，分别检验半径、临界命中损失和合成路径的运动可行性。
