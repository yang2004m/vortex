"""Run pip without optional Windows registry MIME discovery in this sandbox.

Only this process's mimetypes registry callback is disabled.  No standard
library file, installed package, security configuration, or Python environment
is modified.  All pip arguments (including --no-deps/--target) remain explicit.
"""
import mimetypes
import runpy
import sys

mimetypes.MimeTypes.read_windows_registry = lambda self, strict=True: None
sys.argv = ["pip", *sys.argv[1:]]
runpy.run_module("pip", run_name="__main__")
