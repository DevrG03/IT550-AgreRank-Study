# Source before running anything:  source scripts/env.sh
# Decision 2026-11-15: Pyserini 2.4.0 runs on the installed Temurin JDK 25 (no separate JDK 21 needed).
export JAVA_HOME=/Library/Java/JavaVirtualMachines/temurin-25.jdk/Contents/Home
export TOKENIZERS_PARALLELISM=false
export KMP_DUPLICATE_LIB_OK=TRUE   # faiss + torch both ship libomp on macOS
export OMP_NUM_THREADS=1           # 2 libomp copies + JVM in one process -> SIGABRT in __kmp_suspend when multithreaded
source "$(dirname "${BASH_SOURCE[0]:-$0}")/../.venv/bin/activate"
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)/pyhooks${PYTHONPATH:+:$PYTHONPATH}"
