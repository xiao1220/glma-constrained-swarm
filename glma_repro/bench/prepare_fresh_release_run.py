"""Archive supplied results before a new, separately fingerprinted production run.
No experiment is run and no observation or protocol hash is changed.
"""
from pathlib import Path
import argparse, shutil

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-reference-results',action='store_true')
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    if not args.archive_reference_results:
        p.error('Pass --archive-reference-results to explicitly preserve and move the supplied evidence.')
    archive=root/'reference_results'
    if archive.exists():raise FileExistsError('Reference archive already exists; nothing was changed.')
    sources=[root/'results'/n for n in ('m3_full','m12_hcl2026')]
    if not all(s.is_dir() for s in sources):raise FileNotFoundError('Both supplied reference result directories are required.')
    archive.mkdir()
    for s in sources:shutil.move(str(s),str(archive/s.name))
    print('Original M3/M12 evidence preserved under reference_results/. Fresh output paths are available.')

if __name__=='__main__':main()
