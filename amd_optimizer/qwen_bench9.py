"""Run the 60% latency-reduction protocol with the shared paired benchmark."""

from . import qwen_bench8


def run(loaded, out, prefix, *jobs):
    return qwen_bench8.run(loaded, out, prefix, *jobs, revision=9)


def main():
    qwen_bench8.main(revision=9)


if __name__ == "__main__":
    main()
