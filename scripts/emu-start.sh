#!/usr/bin/env bash
# usage: emu-start.sh [--window]
set -e; source "$(dirname "$0")/env.sh"
if adb devices | grep -q "^emulator-.*device$"; then echo "emulator already running"; exit 0; fi
# cold boot (-no-snapshot): kernel args only apply then. arm64.nosme/nosve: on Apple M4 hosts the guest sees
# sve2 hwcaps without SVE and SVE-dispatching native code (e.g. MediaPipe tasks-decision) dies with SIGILL.
FLAGS="-no-window -no-audio -no-snapshot"
[ "$1" = "--window" ] && FLAGS="-no-snapshot"
KERNEL_ARGS="arm64.nosme arm64.nosve"
nohup emulator -avd "$AVD_NAME" $FLAGS -gpu host -qemu -append "$KERNEL_ARGS" >"$ROOT/build/emulator.log" 2>&1 &
adb wait-for-device
for i in $(seq 1 120); do
  [ "$(adb shell getprop sys.boot_completed 2>/dev/null | tr -d '\r')" = "1" ] && { echo "booted"; exit 0; }
  sleep 2
done
echo "boot timeout; see build/emulator.log" >&2; exit 1
