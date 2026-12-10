"""Conservative host/cgroup available-memory estimate for CPU self-play.

memory.current includes file cache populated by data checksums/migration. Count
only clean inactive disk-file pages as potentially reclaimable, capped by the
host's MemAvailable. Anonymous memory, shmem/tmpfs, dirty/writeback pages,
active file cache and reclaimable slab are never added as free memory here.
"""
import os
from pathlib import Path


def number(path):
    try:
        value=Path(path).read_text().strip()
        return None if value=='max' else int(value)
    except (OSError,ValueError):return None


def fields(path):
    result={}
    try:
        for line in Path(path).read_text().splitlines():
            parts=line.split()
            if len(parts)>=2:
                try:result[parts[0].rstrip(':')]=int(parts[1])
                except ValueError:pass
    except OSError:pass
    return result


def group_available(limit,current,stat,version):
    if limit is None or current is None or limit<0 or current<0:return None
    if version==2:
        inactive=stat.get('inactive_file',0);file=stat.get('file',0)
        shmem=stat.get('shmem',0);dirty=stat.get('file_dirty',0);writeback=stat.get('file_writeback',0)
    else:
        # memory.usage_in_bytes includes descendants. Prefer matching hierarchy
        # totals for every counter; a missing hierarchy field contributes zero.
        prefix='total_' if 'total_inactive_file' in stat else ''
        inactive=stat.get(prefix+'inactive_file',0);file=stat.get(prefix+'cache',0)
        shmem=stat.get(prefix+'shmem',0);dirty=stat.get(prefix+'dirty',0);writeback=stat.get(prefix+'writeback',0)
    inactive=max(0,inactive);file=max(0,file);shmem=max(0,shmem)
    clean=max(0,min(inactive,max(0,file-shmem))-max(0,dirty)-max(0,writeback))
    clean=min(clean,current)
    headroom=max(0,limit-current)
    # If already over limit, reclaim must first repay the excess usage.
    usable=max(0,min(limit,limit-current+clean))
    return dict(version=version,limit_bytes=limit,current_bytes=current,strict_headroom_bytes=headroom,
                clean_inactive_disk_file_bytes=clean,estimated_available_bytes=usable)


def available_memory_snapshot(proc_root=Path('/proc'),cgroup_root=Path('/sys/fs/cgroup'),windows=None):
    if windows is None:windows=os.name=='nt'
    if windows:
        try:
            import psutil
            available=psutil.virtual_memory().available
        except ImportError:available=None
        return dict(platform='windows',host_available_bytes=available,cgroups=[],available_memory_bytes=available)
    proc_root=Path(proc_root);cgroup_root=Path(cgroup_root)
    host=fields(proc_root/'meminfo').get('MemAvailable')
    host=host*1024 if host is not None and host>=0 else None
    rows=[]
    for version,base,limit_name,current_name in [
        (2,cgroup_root,'memory.max','memory.current'),
        (1,cgroup_root/'memory','memory.limit_in_bytes','memory.usage_in_bytes')]:
        row=group_available(number(base/limit_name),number(base/current_name),fields(base/'memory.stat'),version)
        if row is not None:rows.append(dict(path=str(base),**row))
    # Without host MemAvailable, do not grant cache credit: we cannot confirm
    # physical RAM is reclaimable across other tenants/groups on the machine.
    candidates=[host] if host is not None else []
    candidates.extend(row['estimated_available_bytes'] if host is not None else row['strict_headroom_bytes'] for row in rows)
    available=min(candidates) if candidates else None
    return dict(platform='linux',host_available_bytes=host,cgroups=rows,available_memory_bytes=available,
        estimate='min(host MemAvailable, cgroup limit-current+clean inactive disk cache); existing TT margin retained')
