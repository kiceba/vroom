#!/bin/sh
# Runs each script on the GPU and as plain Luau; the output must be the same. Takes a Lune of this
# repository. Also checks that LUAUGPU=check finds the races it should, and no others.
lune=${1:-target/lune-gpu/release/lune.exe}
cd "$(dirname "$0")/.." || exit 1
out=$(mktemp -d)
bad=0
for script in tests/kernels/semantics.luau tests/kernels/values.luau tests/kernels/totals.luau tests/kernels/gpu_vectors.luau; do
	if ! LUAUGPU=off "$lune" run "$script" >"$out/luau" 2>"$out/log"; then
		echo "FAILED: $script"
		cat "$out/log"
		bad=1
	fi
	for mode in force check; do
		LUAUGPU=$mode LUAUGPU_STATS=1 "$lune" run "$script" >"$out/gpu" 2>"$out/log"
		if diff "$out/luau" "$out/gpu" && grep -q " gpu [1-9]" "$out/log"; then
			echo "same: $script ($mode)"
		else
			echo "DIFFERENT: $script ($mode)"
			cat "$out/log"
			bad=1
		fi
	done
done
for mode in off force; do
	LUAUGPU=$mode timeout 20 "$lune" run tests/kernels/modules.luau >"$out/modules" 2>&1
	if printf 'own 1 2 3
5 true
false
false
' | diff - "$out/modules"; then
		echo "modules fine ($mode)"
	else
		bad=1
	fi
done
LUAUGPU=off "$lune" run tests/images/bench.luau check >"$out/luau" 2>/dev/null
LUAUGPU=force "$lune" run tests/images/bench.luau check >"$out/gpu" 2>/dev/null
if diff "$out/luau" "$out/gpu"; then
	echo "same: tests/images/bench.luau"
else
	echo "DIFFERENT: tests/images/bench.luau"
	bad=1
fi
LUAUGPU=check "$lune" run tests/kernels/races.luau 2>/dev/null | sed -E 's/--@gpu race: .*(both write|reads?$|read \(|reads).*/race/' >"$out/races"
if diff - "$out/races" <<'EXPECTED'
own place fine
own place, read back fine
one total race
reads the place before race
one place, read by all race
half over race
only one iteration reads it race
two names race
EXPECTED
then
	echo "races found"
else
	bad=1
fi
rm -rf "$out"
exit $bad
