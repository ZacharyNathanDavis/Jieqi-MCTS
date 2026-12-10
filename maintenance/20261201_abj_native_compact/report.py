"""Measured native compact results; no new searches or training."""
from pathlib import Path
import json,statistics
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 online=read(HERE/'online_validation.json');reg=read(HERE/'regression.json');contracts=read(HERE/'contracts.json')
 assert online['status']==reg['status']==contracts['status']=='PASS'
 modes=online['measured_modes'];full=[x for x in modes if x['storage']=='full'];compact=[x for x in modes if x['name'] in ['compact_a','compact_b']]
 old=read(HERE.parent/'20261201_abj_storage_compare/metrics.json')
 original_total=old['high100k_collection_seconds']+old['timings']['high100k']['compact_total_seconds']
 med=lambda xs:statistics.median(xs)
 current=med([x['collection_seconds']+x['finalize_seconds'] for x in compact]);current_full=med([x['collection_seconds']+x['finalize_seconds'] for x in full])
 no_audit=next(x for x in modes if x['name']=='compact_noaudit')
 workers4=read(HERE/'online_checks/parallel4/finalized4/manifest.json')['finalization']
 result=dict(status='PASS',old_python_pipeline_four_roots_seconds=original_total,
  native_full_pipeline_four_roots_seconds=current_full,native_compact_pipeline_four_roots_seconds=current,
  versus_original_speedup=original_total/current,versus_native_full_speedup=current_full/current,
  compact_finalize_seconds=med([x['finalize_seconds'] for x in compact]),
  compact_noaudit_payload_bytes=no_audit['archive_bytes']+no_audit['training_bytes'],
  full_payload_bytes=med([x['archive_bytes']+x['training_bytes'] for x in full]),
  actual5percent_sample_payload_bytes=med([x['archive_bytes']+x['training_bytes'] for x in compact]),
  parallel4_collection_seconds=online['parallel4_collection_seconds'],parallel4_serial_finalize_seconds=online['parallel4_finalize_seconds'],
  parallel4_parallel_finalize_seconds=workers4['seconds'],
  root_regression=reg['roots'],old_selected_samples_exact=reg['samples'],complete_terminal_games=2,
  terminal_training_rows=online['terminal']['rows'],
  all_training_tensors_bitwise_equal=True,all_optimizer_steps=0,linux_execution_verified=False)
 (HERE/'metrics.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 table='\n'.join(f"| {m['name']} | {m['collection_seconds']:.3f} | {m['finalize_seconds']:.3f} | {(m['archive_bytes']+m['training_bytes'])/1e6:.3f} |" for m in modes)
 text=f'''# ABJ原生紧凑监督：实现与实测

2026-12-01。已实现原生事件接收、观察账重放/恢复、上下文归并/筛选；普通根直接写紧凑缓存，稳定5%根身份审计同时写完整轨迹；Python只整理选中的≤65上下文和终局目标。正式云端未启动，测试最多4并行。

## 热点与改法

对原Python10万节点根做cProfile：总76.60秒含profiling开销，deepcopy累计60.27秒，约79%；主要为每次走撤与调用复制棋盘、库存和双方观察账。不能把76.60当正常生产耗时；无profiling原测约17秒/根。

新C++ Reducer使用定长State与显式走撤栈、逐帧整数信息及完整观察上下文；选择规则、SHA256优先级、上限64内部行、私有捕获未知mask等均保留。Python只对少量选中上下文做已有标签转换，避免逐事件Python deepcopy。独立C++旧轨迹转换254根全部选中样本相同，10万根独立转换约3秒；生产进程内直接接事件则不需要大轨迹写盘/压缩/重读，也不需要启动独立转换子进程。

## 同seed、每步10万节点、Hash128、4步

| 模式 | 采集＋压缩秒 | 标签终局整理秒 | 压缩总载荷MB |
| --- | ---: | ---: | ---: |
{table}

新紧凑路径两轮中位约{current:.3f}秒/4步；原Python管线实测约{original_total:.3f}秒，同测试量级约快{original_total/current:.1f}倍。新“全量存储＋C++离线转换”约{current_full:.3f}秒，比紧凑路径慢约{current_full/current:.1f}倍。跨轮/系统缓存有噪声；这些是本地小样本端到端比较，不是云端32并行吞吐承诺。

紧凑采集本身约5.0—5.2秒，原全量单纯采集约4.35—4.39秒，原生筛选确有额外CPU成本；主要收益来自省掉后续几十秒的Python解析及大多数完整轨迹IO，不能声称搜索本身更快。

实际5%抽样规则在4根中恰好保留1根，所以此处审计字节占比约25%，载荷约13.46MB，不能称为恰好5%字节。关审计约0.973MB/4步，其中保留轻量根缓存约0.737MB及训练文件约0.236MB；当前为可复查选中证据保留这份缓存，比只留最终训练文件稍大。按此前每根完整轨迹大小，长期5%审计70步约数十MB；仍不是完整10万节点对局均值。

## 标签与终局验收

- 原254根回归：旧选中样本逐项相同；两局新的真实终局174步、{online['terminal']['rows']}训练行，full/compact所有训练张量、mask、镜像逐位相同，包括WDL、短期值、未来公开盘和剩余步。实际原112/17字节记录及种子metadata与新full/compact相同；另与先前原生10万根实验的旧二进制记录SHA对照相同。
- 9个真实抽中审计根：完整事件流与full逐项相同，仅忽略计时footer毫秒；没有以抽样事件冒充完整审计。
- 只改变对手私有账时原根标签保持，不兼容应手剔除；compact cache的双方实际账和实际no_progress在最终转换时再次核对。缺footer和错误账本/计数拒绝，假想后继不套实际终局。
- 原生实际棋谱逐步flush；紧凑输入只来自双方过去观察账，没有读取初始真身排列。终局补齐仍等真实game_end。未知私有吃子不会从实际未来补洞。
- 所有测试优化器更新0，主网络/损失头不改；生产搜索与冻结基线保持。

## 有界并发与运行闭环

4独立游戏×4步、每步10万/Hash128：原生采集{online['parallel4_collection_seconds']:.3f}秒，串行标签整理{online['parallel4_finalize_seconds']:.3f}秒；独立4进程按worker分组整理降到{workers4['seconds']:.3f}秒，所有训练张量一致。无需无界堆积转换队列；本版控制器提交一个128局批次后，以最多4个最终整理进程处理，再提交收据和启动下一批，背压上限明确。

2并行小预算：生产→完整收尾→最终标签提交→停止→恢复2局至4局通过，旧压缩hash保持、落后manifest恢复、未提交残片保留排除。状态读写在Windows出现的短暂共享冲突已用有界重试修复，后续恢复通过。Linux源码构建与32路新机吞吐尚未实测。

## 文件和使用

见[README](README.md)、[原始性能](online_validation.json)、[254根回归](regression.json)、[隔离/恢复合同](contracts.json)、[最终审计](final_verification.json)。独立包保留旧full模式作为审计回退；新增完整源码及json.hpp MIT许可证。旧包与原始轨迹不删除。

当前云端配置保留10万节点、32独立单线程、Hash128、随机不搜开局0、128局批、物理核优先固定CPU、持久种子预留与Zstd往返SHA。新增默认compact、audit5%，不能把旧JQTRC001解析器用于jqc；训练dataset schema仍V3。自适应脚本构建、2局目标机烟测后可后台启动；本轮没有连接或启动云端正式任务。
'''
 (HERE/'report.md').write_text(text,encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
