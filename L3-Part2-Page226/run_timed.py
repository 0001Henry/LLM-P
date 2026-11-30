import json
from pathlib import Path
import resource
import subprocess
import sys
import time


def main(path, command):
    start = time.perf_counter()
    completed = subprocess.run(command, check=False)
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = {'wall_seconds': time.perf_counter() - start, 'exit_code': completed.returncode,
              'max_host_rss_kib': usage.ru_maxrss}
    Path(path).write_text(json.dumps(result, indent=2) + '\n')
    return completed.returncode


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1], sys.argv[2:]))
