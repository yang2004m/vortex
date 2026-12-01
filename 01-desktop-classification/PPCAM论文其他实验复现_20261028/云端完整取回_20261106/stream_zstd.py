"""Emit the same frozen manifest as an uncompressed tar for native Zstandard transport."""
import contextlib, importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('snapshot_export',ROOT/'export_remote.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.gzip.GzipFile=lambda **kw:contextlib.nullcontext(kw['fileobj'])
original_dump=module.dump
def dump(p,v):
    if p.name=='stream_receipt.json':p=p.with_name('raw_tar_stream_receipt.json')
    original_dump(p,v)
module.dump=dump
if __name__=='__main__':module.stream(0)
