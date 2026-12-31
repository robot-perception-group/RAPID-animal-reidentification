"""Patch the annoy 1.17.3 source so that one wheel holds two builds of it.

Used by `.github/workflows/annoy-wheels.yml` on the unpacked sdist:

    python patch_annoy.py <annoy source folder>

annoy's own setup.py compiles with `-march=native` on x86_64 Linux, i.e. for the
processor of the computer that builds it; a wheel built that way crashes on
other processors, and one built without it loses annoy's AVX code (about 40 %
slower searches in RAPID). The patched source builds

- `annoy.annoylib`: portable, for every processor of its platform;
- `annoy.annoylib_avx2` (x86_64 only): for x86-64-v3 (AVX2, FMA, ...), with
  annoy's AVX code switched on, also with MSVC on Windows;

and `annoy/__init__.py` imports the AVX2 build when the processor has it, the
portable one otherwise. `annoy.BUILD` says which ("avx2" or "portable"); the
environment variable ANNOY_BUILD (auto, avx2, portable) overrides the choice.

The version becomes 1.17.3+rapid1, so the wheels are not taken for PyPI's.
annoy is licensed under the Apache License 2.0, which asks for a notice in
every changed file; the script writes one into each.
"""

import shutil
import sys
from pathlib import Path

NOTICE_PY = (
    "# Changed for RAPID (RAPID-animal-reidentification, .github/annoy-wheels/"
    "patch_annoy.py):\n# {what}\n"
)
NOTICE_CC = (
    "// Changed for RAPID (RAPID-animal-reidentification, .github/annoy-wheels/"
    "patch_annoy.py):\n// {what}\n"
)

INIT_PY = """
# Two builds of the same C++ code: annoylib_avx2 for x86-64-v3 processors
# (AVX2, FMA, ...), annoylib for every other one. ANNOY_BUILD overrides the
# choice: auto (default), avx2 or portable.
import os as _os
import platform as _platform

# The x86-64-v3 features as /proc/cpuinfo names them (abm: LZCNT).
_V3_FLAGS = {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "movbe", "abm"}


def _cpu_is_x86_64_v3():
    if _platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    if _os.name == "nt":
        try:
            import ctypes

            # PF_AVX2_INSTRUCTIONS_AVAILABLE; FALSE on a Windows that does not
            # know it, which then gets the portable build.
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        except Exception:
            return False
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("flags"):
                    return _V3_FLAGS <= set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return False


_wanted = _os.environ.get("ANNOY_BUILD", "auto").strip().lower() or "auto"
if _wanted not in ("auto", "avx2", "portable"):
    raise ValueError(
        "ANNOY_BUILD must be auto, avx2 or portable, not %r" % _wanted
    )

if _wanted == "avx2" or (_wanted == "auto" and _cpu_is_x86_64_v3()):
    try:
        from .annoylib_avx2 import Annoy as AnnoyIndex

        BUILD = "avx2"
    except ImportError:
        if _wanted == "avx2":
            raise
        from .annoylib import Annoy as AnnoyIndex

        BUILD = "portable"
else:
    from .annoylib import Annoy as AnnoyIndex

    BUILD = "portable"
"""

SETUP_EXT_OLD = """      ext_modules=[
          Extension(
              'annoy.annoylib', ['src/annoymodule.cc'],
              depends=['src/annoylib.h', 'src/kissrandom.h', 'src/mman.h'],
              extra_compile_args=extra_compile_args,
              extra_link_args=extra_link_args,
          )
      ],
"""

SETUP_EXT_NEW = """
# The portable build, and on x86_64 the x86-64-v3 build of the same code.
_depends = ['src/annoylib.h', 'src/kissrandom.h', 'src/mman.h']
ext_modules = [
    Extension(
        'annoy.annoylib', ['src/annoymodule.cc'],
        depends=_depends,
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]
if platform.machine().lower() in ('x86_64', 'amd64'):
    if os.name == 'nt':
        # MSVC sets __AVX__ with /arch:AVX2 but never the __SSE*__ macros that
        # annoylib.h also asks for before it uses its AVX code.
        _v3_args = ['/arch:AVX2', '/D__SSE__', '/D__SSE2__', '/D__SSE3__']
    else:
        _v3_args = ['-march=x86-64-v3']
    ext_modules.append(
        Extension(
            'annoy.annoylib_avx2', ['src/annoymodule_avx2.cc'],
            depends=_depends,
            extra_compile_args=extra_compile_args + _v3_args,
            extra_link_args=extra_link_args,
        )
    )

"""


def replace_once(text, old, new, where):
    """Replace `old` by `new`, which must occur exactly once in `text`."""
    count = text.count(old)
    if count != 1:
        sys.exit(f"patch_annoy: expected 1 {old!r} in {where}, found {count}")
    return text.replace(old, new)


def patch_setup(path):
    text = path.read_text(encoding="utf-8")
    # No -march=native: the builds get their processor level below.
    text = replace_once(
        text,
        "        extra_compile_args += ['-march=native',]\n",
        "        pass  # no -march=native\n",
        path,
    )
    text = replace_once(text, "version='1.17.3',", "version='1.17.3+rapid1',", path)
    text = replace_once(text, SETUP_EXT_OLD, "      ext_modules=ext_modules,\n", path)
    setup_call = "\nsetup(name='annoy',"
    text = replace_once(text, setup_call, SETUP_EXT_NEW + setup_call.lstrip(), path)
    what = (
        "no -march=native; a second extension annoy.annoylib_avx2 for "
        "x86-64-v3; version 1.17.3+rapid1."
    )
    # After the "#!" and "coding" lines, which must stay the first two.
    lines = text.splitlines(keepends=True)
    head = 0
    while head < min(2, len(lines)) and (
        lines[head].startswith("#!") or "coding" in lines[head]
    ):
        head += 1
    notice = NOTICE_PY.format(what=what)
    text = "".join(lines[:head]) + notice + "".join(lines[head:])
    path.write_text(text, encoding="utf-8")


def write_avx2_module(src_dir):
    """annoymodule.cc again, as the module annoylib_avx2."""
    text = (src_dir / "annoymodule.cc").read_text(encoding="utf-8")
    renames = [
        ('"annoylib",          /* m_name */', '"annoylib_avx2",     /* m_name */'),
        ('Py_InitModule("annoylib",', 'Py_InitModule("annoylib_avx2",'),
        ("PyInit_annoylib(void)", "PyInit_annoylib_avx2(void)"),
        ("initannoylib(void)", "initannoylib_avx2(void)"),
    ]
    for old, new in renames:
        text = replace_once(text, old, new, "src/annoymodule.cc")
    what = "copy of annoymodule.cc as the module annoylib_avx2."
    (src_dir / "annoymodule_avx2.cc").write_text(
        NOTICE_CC.format(what=what) + text, encoding="utf-8"
    )


def patch_init(path):
    text = path.read_text(encoding="utf-8")
    text = replace_once(
        text, "from .annoylib import Annoy as AnnoyIndex\n", INIT_PY.lstrip("\n"), path
    )
    what = "imports the build that fits the processor (annoylib_avx2 or annoylib)."
    path.write_text(NOTICE_PY.format(what=what) + text, encoding="utf-8")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python patch_annoy.py <annoy source folder>")
    root = Path(sys.argv[1])
    patch_setup(root / "setup.py")
    write_avx2_module(root / "src")
    patch_init(root / "annoy" / "__init__.py")
    # The wheel test (CIBW_TEST_COMMAND) runs it from the source folder.
    shutil.copy(Path(__file__).with_name("test_annoy.py"), root / "test_annoy.py")
    print(f"patch_annoy: patched {root}")


if __name__ == "__main__":
    main()
