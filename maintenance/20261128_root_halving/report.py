"""Report all fixed-budget results, including negative held-out changes."""
from collections import Counter
import statistics as st
import experiment as e

groups=e.read(e.HERE/'study.json');a,b=groups[0]['rows'],groups[1]['rows']
cases={(c['game'],c['ply']):c for c in e.read(e.HERE/'cases.json') if c['eligible']}
stages=e.read(e.HERE/'study_halving/stages.json')
teachers=e.read(e.HERE/'teacher_8m/results.json')
scores={(t['game'],t['ply'],t['move']):t['parsed']['info']['score'] for t in teachers if t['usable_exact_cp']}
comparisons=[]
for old,new in zip(a,b):
    assert (old['game'],old['ply'],old['search_seed'])==(new['game'],new['ply'],new['search_seed'])
    key=old['game'],old['ply'];seed=old['search_seed']
    phases=[s for s in stages if s['search_seed']==seed]
    initial={x['move'] for x in phases[0]['active']}
    current={x['move']:x for x in new['roots']}
    reason='same_choice'
    if old['bestmove']!=new['bestmove']:
        if old['bestmove'] not in initial:reason='baseline_move_not_in_pool'
        elif old['bestmove'] not in {x['move'] for x in phases[-1]['active']}:reason='baseline_move_eliminated_early'
        else:reason='both_in_final_round_q_ranking'
    old_cp=scores.get((*key,old['bestmove']));new_cp=scores.get((*key,new['bestmove']))
    changed=old['bestmove']!=new['bestmove']
    delta=new_cp-old_cp if changed and old_cp is not None and new_cp is not None else None
    comparisons.append(dict(game=key[0],ply=key[1],seed=seed,split=old['split'],before=old['bestmove'],after=new['bestmove'],
        changed=changed,before_cp=old_cp,after_cp=new_cp,delta_cp=delta,mechanism=reason,
        initial_pool=[x['move'] for x in phases[0]['active']],
        final_round=[x['move'] for x in phases[-1]['active']],
        final_raw_n_leader=max(new['roots'],key=lambda x:(x['visits'],x['mean']))['move'],
        final_visited_q_leader=max(new['roots'],key=lambda x:x['mean'])['move']))

def aggregate(split):
    rows=[r for r in comparisons if r['split']==split];changes=[r for r in rows if r['changed']]
    ds=[r['delta_cp'] for r in changes if r['delta_cp'] is not None]
    return dict(roots=len(rows),changed=len(changes),comparable=len(ds),better=sum(d>0 for d in ds),
        worse=sum(d<0 for d in ds),equal=sum(d==0 for d in ds),excluded=len(changes)-len(ds),
        mean_delta_cp=st.mean(ds) if ds else None,median_delta_cp=st.median(ds) if ds else None,
        worse_at_least_100cp=sum(d<=-100 for d in ds),better_at_least_100cp=sum(d>=100 for d in ds),
        mechanisms=dict(Counter(r['mechanism'] for r in changes)),
        worse_mechanisms=dict(Counter(r['mechanism'] for r in changes if r['delta_cp'] is not None and r['delta_cp']<0)))

def metrics(rows):return dict(roots=len(rows),median_ms=st.median(r['elapsed_us']/1000 for r in rows),
    median_nn=st.median(r['nn_evals'] for r in rows),total_simulations=sum(r['simulations'] for r in rows))

reference={(15,25):'h9i7',(14,86):'h1h8',(6,22):'g4g6',(1010,32):'d1d0',(1014,80):'c9c3',(1016,100):'h9i8'}
case_rows=[]
for key,c in cases.items():
    old=[r for r in a if (r['game'],r['ply'])==key];new=[r for r in b if (r['game'],r['ply'])==key]
    row=dict(game=key[0],ply=key[1],family=c['family'],split=c['split'],reference=reference.get(key),
        legacy=[r['bestmove'] for r in old],halving=[r['bestmove'] for r in new])
    if key in reference:
        target=reference[key];row['legacy_reference_hits']=sum(x['bestmove']==target for x in old)
        row['halving_reference_hits']=sum(x['bestmove']==target for x in new)
        row['reference_initial_pool_count']=sum(target in x['initial_pool'] for x in comparisons if (x['game'],x['ply'])==key)
    case_rows.append(row)
summary=dict(status='COMPLETE_NOT_PROMOTED',model_sha256=e.sha(e.MODEL),parameters=e.read(e.HERE/'parameters_locked.json'),
    primary_budget=4096,known=aggregate('known'),holdout=aggregate('holdout'),metrics=dict(legacy=metrics(a),halving=metrics(b)),
    cases=case_rows,comparisons=comparisons,teacher_identity=e.read(e.HERE/'teacher_8m/identity.json'),
    teacher_actions=len(teachers),decision='reject current root-only candidate; keep disabled; no tuning on these results',
    production_changed=False,cloud_changed=False)
e.save(e.HERE/'summary.json',summary)
lines=['# 根部顺序减半：4096预算实施与验收','',
    '2026-11-28，用户同意后实施。**结论：本版未通过，保持独立关闭，生产与冻结基线不替换。**', '',
    '准确加载ABJ第6轮出发的SP微调第1轮，PT5d05aa1e、ONNX2dd2295d；同一网络/4096模拟/worlds1/depth16/固定物理batch32/TRT FP16/CUDA Graph。先锁定8已知位置和16新位置各3种子，原版与候选各72根，共144次主搜索。所有位置按当前第5次重复规则重放后可用。', '',
    '实现和边界见[设计](design.md)。根先验第一着保留、其余Gumbel无放回抽样，最多8候选，8→4→2逐轮按当前Q淘汰；阶段端点1360/2728/4096，阶段切换前全部在途评估回传。内部原PUCT、机会采样和递归Q保持。该方案仅借鉴DeepMind mctx，不是完整Gumbel MuZero，未引用其保证。', '',
    '## 原版与候选的选择','',
    '| 家族/局面 | 原版，3种子 | 顺序减半，3种子 |','| --- | --- | --- |']
for row in case_rows:
    family='旧Pika' if row['game']>=1000 else ('jqe已知' if row['split']=='known' else 'jqe新留出')
    gid=row['game']-1000 if row['game']>=1000 else row['game']
    lines.append(f"| {family} game{gid:03d} ply{row['ply']} | {'、'.join(row['legacy'])} | {'、'.join(row['halving'])} |")
lines+=['', '参考着命中：015/25 h9i7从2/3→1/3；014/86 h1h8从1/3→2/3；006/22 g4g6从0/3→1/3。仅命中旧参考不等同棋力，本轮还复核全部改变的选择。旧Pika两处原生规则快捷+20000不作普通战术标签。', '',
    '## 同版本ABJ辅助复核','',
    '使用与SP1复测相同的官方20261031引擎/20261030 NNUE，Threads1/Hash32/ChaseRule skyrule、每受限动作8388608节点，完整observer历史，核对FEN/方走/库存。不是最新20261127，也不是最优真值。相同来源的旧收据仅在模型无关的教师身份、节点预算和观察FEN一致时复用，源路径/SHA逐项保留；共44个唯一动作。', '',
    '| 样本 | 根种子数 | 改变选择 | 普通exact可比 | 更好 / 更差 / 相同 | 无可比分数 |','| --- | ---: | ---: | ---: | ---: | ---: |']
for name,label in [('known','已知8位置'),('holdout','新留出16位置')]:
    x=summary[name];lines.append(f"| {label} | {x['roots']} | {x['changed']} | {x['comparable']} | {x['better']} / {x['worse']} / {x['equal']} | {x['excluded']} |")
lines+=['', '新留出3次更好、11次更差，当前版本不支持晋升。上下界、mate/原生规则快捷分不混入普通exact cp比较；同位置多种子是相关诊断样本，不推算胜率或Elo。所有差分和排除项见summary.json，未按结果修改候选数、抽样或淘汰评分。', '',
    '## 具体定位','',
    '- game015/25前两个种子的h9i7未进入8候选池，算法后续无法纠正；第三个种子进入后成为最后胜者。新候选b7g7/h9g7的教师约-217/-238cp，参考h9i7为-134cp，原c9e7为-404cp，因此两次变着一好一差，不把参考命中率直接当总体结论。',
    '- game006/22第一种子的g4g6进入池，但首阶段170次后Q约0.523，低于其他候选而被淘汰；800万教师约+592cp。另一个种子留到最后成功选中，第三个留到最后仍输给d0e1。早期Q排序和最终估值都仍有限制。',
    '- game014/86第一种子的h1h8始终在池，并进入最后两着；最终Q约-0.929，对手候选c8a9约-0.921，因估值排序而选后者。教师分别-488/-752cp。此处已给两者相同1196次访问，仍可能错选，不能继续仅归因旧N领先。其余两个种子选择h1h8。', '',
    '这些轨迹支持把候选覆盖、早期淘汰和后继估值分开审计，不证明网络是唯一原因，也不支持直接把内部信息集决策一律改max/min。', '',
    '## 工程核验和耗时','',
    '纯C++检查预算/阶段均衡/回传屏障/已知动作/顺序不变性/低先验覆盖；图本地计数、机会链接、虚拟访问与observer隐藏排列检查通过。UCI开关最初未进入解析分支，观察测试检出后修正；失败日志保留，最终observer阶段/N/Q/选着一致。最终关闭开关的8根完整统计与父版本一致。', '',
    f"本轮完整搜索中位：原版{summary['metrics']['legacy']['median_ms']:.2f}ms，候选{summary['metrics']['halving']['median_ms']:.2f}ms。预算均4096；顺序执行且有诊断/阶段日志，只描述本轮成本，不作为交错重复测速结论。", '',
    '## 交付','',
    '源码和二进制在本目录source/build，开关`--root-halving`或实验probe的`JIEQI_ROOT_HALVING=1`；默认关闭。参数、完整根分布、阶段轨迹、工作负载和教师原始日志均保留。复现入口见design.md。验收收据见[verification.json](verification.json)。当前候选不接自对弈采集/训练，不改变云端。下一步应针对已进入且充分搜索的候选追踪强应手与叶子估值，避免在这批失败位置上继续调候选数。','']
(e.HERE/'README.md').write_text('\n'.join(lines),encoding='utf-8')
print({k:summary[k] for k in ['status','known','holdout','metrics']})
