if not __package__:
    # Run as a script (py src/main.py): make the repo root importable and
    # treat this file as part of its package, so the relative imports work.
    import sys
    from pathlib import Path

    _here = Path(__file__).resolve()
    sys.path.insert(0, str(_here.parents[1]))
    __package__ = _here.parent.name

from .core import a


def main():
    a.a()


if __name__ == "__main__":
    main()
