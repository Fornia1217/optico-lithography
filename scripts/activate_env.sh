#!/usr/bin/env bash
# Run as: source scripts/activate_env.sh
_optico_script=${BASH_SOURCE[0]:-}
if [ -z "$_optico_script" ] && [ -n "${ZSH_VERSION:-}" ]; then
    eval '_optico_script=${(%):-%x}'
fi
_optico_root="$(cd "$(dirname "$_optico_script")/.." && pwd)" || return 1
if [ ! -f "$_optico_root/.venv/bin/activate" ]; then
    printf '%s\n' 'Missing .venv. Run python3 -m venv .venv from the project root.' >&2
    return 1
fi
if [ -x "$_optico_root/.tools/jdk17/Contents/Home/bin/java" ]; then
    export JAVA_HOME="$_optico_root/.tools/jdk17/Contents/Home"
elif [ "$(uname -s)" = "Darwin" ]; then
    if ! JAVA_HOME="$(/usr/libexec/java_home -v 17 2>/dev/null)"; then
        printf '%s\n' 'JDK 17 was not found. Install it or extract it under .tools/jdk17/.' >&2
        return 1
    fi
    export JAVA_HOME
fi
source "$_optico_root/.venv/bin/activate"
if [ -n "${JAVA_HOME:-}" ]; then
    export PATH="$JAVA_HOME/bin:$PATH"
fi
export PYSPARK_PYTHON="$_optico_root/.venv/bin/python"
export SPARK_LOCAL_IP="${SPARK_LOCAL_IP:-127.0.0.1}"
unset _optico_root _optico_script
