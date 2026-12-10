"""Report all timing stages, including the noisy run and unfused wider model."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):return json.loads((HERE/name).read_text(encoding='utf-8'))


def main():
    exports=read('exports.json');timing=read('timings.json');verification=read('verification.json');affinity=read('affinity_result.json');design=read('route_design.json')
    assert verification['passed']
    default=affinity['medians']['default'];performance=affinity['medians']['performance']
    labels={'full_reference':'原完整版','route':'完整版＋路径上下文','route_wide':'路径＋加宽动作头＋8查询价值读出'}
    parameters={'full_reference':2626612,**{row['name']:row['parameters'] for row in exports}}
    lines=['# 3ms预算下的揭棋读出增强（2026-12-04）','',
        '**已实现两档候选，优先保留小档路径增强；3ms硬上限尚不能保证。** 路径小档恢复12层融合，预检2.651ms/P90 2.829ms；后续默认调度配对复测三轮中位2.643ms/P90 2.816ms。首轮完整三轮曾为3.041ms/P90 3.421ms，当时原完整版本身也为3.067ms/P90 3.346ms；全部保留，没有只取最好一轮宣称稳定。加宽档本次0融合，7.485ms，暂未通过速度筛选，不能据此推断加宽架构固有代价。','',
        '## 两档具体变更','',
        '| 部分 | 原完整版 | 路径小档 | 路径加宽档 |',
        '| --- | --- | --- | --- |',
        '| 主干 | 256/128×4×3 | 保留 | 保留 |',
        '| 动作来源/目标投影 | 各16维 | 各16维 | 各32维 |',
        '| 动作MLP隐藏宽度 | 32 | 32 | 64 |',
        '| 路径特征投影 | 无 | 16维 | 16维 |',
        '| 价值查询 | 4×32 | 4×32 | 8×32 |',
        '| 参数 | 2,626,612 | 2,631,252 | 2,702,548 |','',
        '小档比原完整版只增加4,640参数。把90格主干输出投影到16维，以固定几何矩阵提取每个动作的中间路径平均特征，再映射到动作MLP，另加入路径长度。矩阵有90×2550个固定系数（约0.88MiB float32），不计为学习参数，但计入实际推理图和速度。','',
        '横纵线使用起点终点之间的格点；马步读取马腿；象步读取象眼；其他动作或相邻直线使用空路径。1940个几何动作有非空路径；全部2550动作仍参与推理，不依据当前先验或合法性丢弃低先验动作。矩阵只使用固定走法几何；格点特征来自既有观察输入，不读取隐藏世界中的真实棋子身份。路径特征是主干学得的上下文，不是精确占位计数或规则判定器，不能声称直接消除车炮漏算。','',
        '新增模块可以利用现有ABJ策略、动作Q和战术监督，但本轮只检查模型前向/梯度/独立checkpoint/导出，未接入完整训练调度或原辅助头包装器，不宣称训练集成已经完成。初始策略与价值残差输出为0，能逐位保持旧P/V；测速诊断副本将输出权重设为非零随机值，保证分支实际执行。','',
        '## 第一轮完整C++三轮计时','',
        '| 模型 | p50 ms/批32 | P90 ms | MHA融合 | GPU重放 |',
        '| --- | ---: | ---: | ---: | --- |']
    for name in labels:
        row=timing['medians'][name];v=next(item for item in verification['checks'] if item['name']==name)
        lines.append(f"| {labels[name]} | {row['p50_ms']:.4f} | {row['p90_ms']:.4f} | {row['fused_mha']} | {'通过' if v['passed'] else '未通过'} |")
    lines+=['',
        '## 调度配对复测','',
        '首轮连旧参考也超过3ms，构成实际未解的计时波动，所以另做默认调度与性能核限制的配对复测。Windows CPU Set报告本机0—11号逻辑CPU为更高性能等级；仅给测试Python及其子进程设置2/4/6/8四个物理性能核的逻辑CPU，保持普通优先级，退出恢复原affinity；没有改动用户进程或正式启动器。','',
        '| 条件 | 原完整版p50/P90 ms | 路径小档p50/P90 ms |',
        '| --- | ---: | ---: |',
        f"| 默认调度 | {default['full_reference']['p50_ms']:.4f} / {default['full_reference']['p90_ms']:.4f} | {default['route']['p50_ms']:.4f} / {default['route']['p90_ms']:.4f} |",
        f"| 仅性能核 | {performance['full_reference']['p50_ms']:.4f} / {performance['full_reference']['p90_ms']:.4f} | {performance['route']['p50_ms']:.4f} / {performance['route']['p90_ms']:.4f} |",'',
        '上表为每条件三个进程分位数的中位数，不是全部请求合并的分位数。即使默认调度复测的汇总P90低于3ms，第三个路径进程仍为p50 3.107ms/P90 3.413ms；仅性能核的第三个路径进程为3.148ms/3.553ms。性能核限制没有证明能稳定解决抖动，不据此修改生产配置。GPU频率、CPU与后台负载只作现场采样，尚未确定波动的唯一原因。','',
        '全部使用本机RTX3060、物理/逻辑batch32、ORT1.20.2/TRT10.4 FP16、CUDA Graph、异步IO、GPU2550收集；相同既有C++benchmark，40次预热后每进程200次变化输入，编译加载排除，GPU作业最多1个。不能把上表当毫秒/一步或直接换算搜索模拟数。新图沿用独立缓存与timing种子，检查到的融合数如实保留；加宽档的0融合也是上轮发现的编译稳定性风险，未通过门槛，不将7.5ms作为其正常融合后的理论速度。','',
        '## 正确性和范围','',
        '独立architecture ID和严格loader；原模型factory仍拒绝这些候选。原主干checkpoint不变；初始输出逐位相同；新路径与价值分支真实梯度非零，无optimizer步骤。全部动作的路径排除端点、左右镜像闭合检查通过；PyTorch与CPU ONNX batch1/7/32在既有导出界限内一致。三模型GPU变化logical1/7/32/12/32/1的CUDA Graph重放、全8100→2550一致、合法先验argmax检查通过，三轮输出finite并逐位可重复。','',
        f"{verification['guards']['frozen_files']}个冻结文件、BASELINE.json、生产CNN和SP1源checkpoint/ONNX前后保护哈希保持；未训练新头，没有启动自对弈/对砍，也未操作云端。",'',
        '结论：3ms作为典型推理预算时，可以继续研究已实现的路径小档（默认复测约2.64ms），它比单纯加宽更直接提供走法路径的格点信息；并无已验证棋力提升。若要求每批或每轮P90严格不超过3ms，目前不能确认达标，应保留延迟余量和执行计划验收，暂不选择加宽档作为训练架构。','',
        '证据：exports.json、route_design.json、timings.json、verification.json、affinity_result.json、cpu_sets.json；较大引擎位于D:/JieqiRouteReadout_20261204/，严格独立于生产和旧实验缓存。复现入口experiment.py prepare/bench/verify；affinity_probe.py只作调度诊断。']
    (HERE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    result=dict(status='VALIDATED_SPEED_CANDIDATES_ONLY',candidate_recommended_for_research='route',
        default_retest_p50_ms=default['route']['p50_ms'],default_retest_p90_ms=default['route']['p90_ms'],
        hard_3ms_ceiling_proven=False,all_noisy_results_preserved=True,wider_candidate_fused_comparison_pending=True,
        cpu_onnx_gpu_replay_checks_passed=True,source_and_baseline_unchanged=True,training_started=False)
    (HERE/'validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
