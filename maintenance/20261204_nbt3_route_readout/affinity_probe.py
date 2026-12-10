"""Paired scheduling diagnostic; only this process/children change affinity."""
import statistics,json
from pathlib import Path
import psutil
import experiment as e
c=e.c;HERE=e.HERE


def main():
    process=psutil.Process();original=process.cpu_affinity();sets=c.read(HERE/'cpu_sets.json')
    best=max(row['efficiency'] for row in sets if row['logical'] in original)
    bycore={}
    for row in sets:
        if row['logical'] in original and row['efficiency']==best:bycore.setdefault(row['core'],row['logical'])
    selected=[cpu for cpu in bycore.values() if cpu!=0][:4];assert len(selected)==4
    rows=[];configs={'default':original,'performance':selected}
    try:
        for repeat in range(3):
            modes=list(configs) if repeat%2==0 else list(reversed(configs))
            for mode in modes:
                process.cpu_affinity(configs[mode])
                names=['full_reference','route'] if repeat%2==0 else ['route','full_reference']
                for name in names:
                    row=e.call(name,f'affinity_{mode}_{repeat}');row.update(repeat=repeat,mode=mode,logical_cpus=configs[mode])
                    rows.append(row);c.save(HERE/'affinity_progress.json',rows)
    finally:process.cpu_affinity(original)
    summary={mode:{name:{key:statistics.median(row[key] for row in rows if row['mode']==mode and row['name']==name)
        for key in ['p50_ms','p90_ms']} for name in ['full_reference','route']} for mode in configs}
    c.save(HERE/'affinity_result.json',dict(rows=rows,medians=summary,normal_priority_preserved=True,
        own_process_affinity_restored=True,no_user_process_modified=True,note='Scheduling diagnostic; absolute timings are specific to each mode and this run'))
    print('AFFINITY_MEDIANS',summary,flush=True)


if __name__=='__main__':main()
