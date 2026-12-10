"""Isolate native compact conversion from the immutable exporter evidence."""
from pathlib import Path
import shutil,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];PARENT=HERE.parent/'20261201_abj_cloud_production'
def main():
 for name in ['trace_data.py','targets.py','tactical_targets.py','make_dataset.py','training.py','model.py','collect.py','control.py',
  'runtime_support.py','profile.json','prepare.py','trace.h','build_only.py','identity.json','return_sites.json',
  'source_identity.json','export.patch','upgrade_dataset.py']:
  if not (HERE/name).exists():shutil.copyfile(PARENT/name,HERE/name)
 if not (HERE/'source').exists():shutil.copytree(PARENT/'source',HERE/'source')
 (HERE/'build').mkdir(exist_ok=True)
 if not (HERE/'previous_pointer.json').exists():shutil.copyfile(ROOT/'ABJ_TRACE_EXPORT.json',HERE/'previous_pointer.json')
 if not (HERE/'original_build.json').exists():shutil.copyfile(PARENT/'build.json',HERE/'original_build.json')
 if not (HERE/'build.json').exists():shutil.copyfile(PARENT/'build.json',HERE/'build.json')
 print('Native compact workspace ready')
if __name__=='__main__':main()
