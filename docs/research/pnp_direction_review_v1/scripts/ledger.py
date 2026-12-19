import subprocess,csv,re
def git(*a):return subprocess.check_output(['git','-C','../SceneCoverage',*a],text=True)
items="""b1d999a eb_pnp_v1 S1 早期8更新/融合 D-A 车−.0061行人+.0159|E车更强|长期训练
3d766a8 eb_pnp_v2 S1 ORBU/拒错 D2-D1 6m误采100→47.3/49.5%|clean.seed1降到61.4%,ADE−.0042[-.0267,.0199]|真实关联
014c3c8 eb_pnp_v3 S1 效用预测 G/F clean准确率37/40%|不及多数类|可观测性
5d9066c pnp_joint_refinement_v1 S1 双向反馈 Jbi-uni EPA+.00329/−.00616|种子反向|纯反向
502b12a pnp_result_diagnosis_v1 S1 预算审计 同步数 96/384|场景状态混杂|隔离
aafe80c pnp_state_protocol_v1 S1 BN干预 原BN NDS+.02122/−.01089|符号不稳|等状态
ebeb992 pnp_recording_holdout_v1 H1 验证迁移 A384-A0 EPA−.03841/−.0242|761帧同向退化|覆盖
578f846 pnp_expanded_training_v1 T2→S1 Stage1联合 A0 两种子.36291/.37475对.39625|40320帧次840更新仍低|梯度隔离
871cec2 gdc_pnp_v1 H1 几何干预 G-R −.001829|普通残差更好|真实噪声
68694b7 ome_pnp_v1 H1 观测证据 O-CV 0/−.00018|简单外推解释|时序误差
82273a0 pnp_platform_transition_v1 S1/H1 外部迁移 MomAD 三秒规划可运行|平台变化非单因素|跨架构
7526f4d vcm_pnp_v1 H1 耦合 J-I +.002125|解耦可更好|反向
6bf11eb pnp_full_validation_v1 val 普通残差 R-A0 +.00254504|低于.003,A0=.441707|跨录制
f4ee2f3 upm_pnp_v1 val 不确定性 U-R −.000726/−.000413|不及简单解|输入误差
37074e4 oracle_motion_state_v1 val 理想状态 R +.000908|理想增益小|历史输入
6b25f9d forecast_guided_detection_v1 val 预测引导 F-M +.000076|FP代价|梯度
c753810 facs_pnp_v1_1 val 分配干预 J-A0 +.001117|打乱可更好|对应
be62d35 facs_identity_audit_v1 val 身份诊断 P3/P4 P3行人更好|不支持特异性|真实错配
4700e21 pnp_memory_write_audit_v1 D 记忆写入 H +35命中|+273FP|条件质量
d77c26d pnp_dynamic_motion_v1 D 动态修正 FM/GM 同为757漏|无特异收益|观测
aa003c3 pnp_dynamic_motion_d0_review D 事后诊断 GM-FM 0pp[-.855,.867]|不能重选|误差来源
acd78a5 pnp_mode_coverage_d D 六模式覆盖 A0 P独有恢复3|条件效应|系统代价
e7f9a40 pnp_scene_coverage_v1 D 逐模式读取 D-F −.335pp[-1.185,.429]|保护失败|输入质量"""
for row in items.splitlines():
 h,d,*_=row.split()
 path='docs/research/'+d+'/README.md'
 x=git('show',h+':'+path).splitlines()
 print(d, ' '.join(x[1:5])[:155])
states='开发子集完成,拒错但系统收益不稳,TASK_UTILITY_HYPOTHESIS_NOT_ESTABLISHED,STRUCTURAL_HYPOTHESIS_NOT_ESTABLISHED,诊断完成,冻结诊断完成,NEW_RECORDING_HOLDOUT_EVALUATED,EXPANDED_STAGE2_BASELINE_TRAINED,GDC_HYPOTHESIS_NOT_ESTABLISHED,OBSERVATION_MOTION_EVIDENCE_NOT_ESTABLISHED,外部参照,VISUAL_MOTION_COUPLING_NOT_ESTABLISHED,FROZEN_REFINEMENT_BENEFIT_NOT_ESTABLISHED_ON_FULL_VAL,UPM_PARTIAL_EVIDENCE,DETECTION_COVERAGE_PRIORITY,未支持多模态引导,停止扩展显式未来关系,IDENTITY_ROUTE_NOT_ESTABLISHED,INSUFFICIENT_IDENTIFIABLE_SUPPORT,HISTORY_INCREMENT_BELOW_TARGET,维持原判,HISTORY_INCREMENT_BELOW_TARGET,SYSTEM_GUARD_FAILED'.split(',')
with open('evidence.csv','w') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow('commit stage split role intervention comparison effect_CI_if_available counterexample open verdict shared source grade excerpt'.split())
 for i,(r,state) in enumerate(zip(items.splitlines(),states,strict=True)):
  h,d,s,p,c,res=r.split(' ',5);effect,con,gap=res.split('|')
  path='docs/research/'+d+'/README.md'
  lines=git('show',h+':'+path).splitlines()
  w.writerow([git('rev-parse',h).strip(),d,s,'开发 D=3594 S1=765 H1=761 val=6019',p,c,effect,con,gap,state,'分模型' if i<8 or i==10 else '共享冻结流/缓存' if i in (13,14,16,17,19,20,21,22) else '未逐项核实',path+':1-'+str(len(lines)),'聚合+本次D复算' if i in (19,22) else '固定提交汇总',' '.join(lines[:5])[:200].strip()])
 w.writerow(['NA','endpoint','D','开发','当前速度终点','P-A0恢复15丢16','收益−.08382pp[-1.4304,1.5360]','旧命中受损','历史代价','停止P见acd78a5','缓存','$HOME/pnp_endpoint_d_Uq1nSzUQ/audit/probe.csv:2','本地汇总','1193/158/33'])
