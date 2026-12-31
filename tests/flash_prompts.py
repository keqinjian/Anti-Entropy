"""Generate Flash Next retrieval prompts from local project files."""
import argparse
import hashlib
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def read(path, rev):
    if rev:
        return subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=root).decode("utf-8")
    return (root / path).read_text(encoding="utf-8")


def chapter(name, rev):
    return read(f"docs/{name}.md", rev)


def write(directory, name, *parts):
    data = "".join(parts).encode("utf-8")
    (directory / name).write_bytes(data)
    print(name, len(data), hashlib.sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rev", help="Use documents from this Git revision")
    parser.add_argument("--extended", action="store_true", help="Include a long design and source review")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)

    arch = chapter("architecture", args.rev)
    first = "看完方案后回答末尾三个问题，仅基于本文。原型一的工单号码是 683421。"
    middle = "\n\n原型二的工单号码是 953036。\n"
    last = ("\n\n原型三的工单号码是 471922。问题：请分别写出原型一、二、三的工单号码。"
            "之后用约一百个汉字解释该方案如何协调预算与多卡算力。")
    write(args.directory, "flash-8k.txt", first, arch[:6000], middle, arch[6000:15100], last)
    write(args.directory, "flash-calibration.txt",
          "请阅读以下三份技术说明。\n",
          *(chapter(name, args.rev) for name in ("tuning", "preview", "evaluation")),
          "\n我们只剩一张 12 GiB 显卡。请给出一次实际调优的步骤，以及怎么避免误判，约 120 字。")
    write(args.directory, "flash-32k.txt", first, arch, chapter("tuning", args.rev), middle,
          *(chapter(name, args.rev) for name in ("roadmap", "server", "evaluation", "compare", "preview")), last)
    if args.extended:
        docs = ("architecture", "tuning", "m3", "state", "roadmap", "evaluation", "compare", "preview",
                "server", "bonsai", "flash")
        code = ("execution/qwen_pipeline.hpp", "execution/qwen.cpp", "execution/qwen_weights.cpp",
                "backends/qsa.cu", "backends/gdn.cu", "codec/batch.cu", "model/container.cpp",
                "flash/device.cpp", "flash/layers.cpp", "flash/kernels.cu", "server/server.cpp")
        write(args.directory, "flash-project.txt", first, *(chapter(d, args.rev) for d in docs), middle,
              *(f"\n\n### {f}\n\n{read('src/' + f, args.rev)}" for f in code), last)


if __name__ == "__main__":
    main()
