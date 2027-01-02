"""Launch a standalone STQ runner or W18 probe with the existing host guard."""
import argparse
import subprocess

if __package__:
    from . import local_service
else:
    import local_service


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", help="local ae_stq or ae_w18_check executable")
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    local_service.check_benchmark_host()
    return subprocess.call([args.exe, *args.options])


if __name__ == "__main__":
    raise SystemExit(main())
