// Verifies branch coverage instrumentation of expression-level control
// flow. A scalar ternary `?:` contributes a branch site with a true and a
// false arm for its condition, and each scalar short-circuit `&&`/`||`
// contributes a branch site for its left operand, which decides whether
// the right operand is evaluated. Vector `?:`, vector `&&`/`||`, and
// `&&`/`||` under `-disable-short-circuit` do not branch and contribute
// no counters.

//TEST:SIMPLE(filecheck=CHECK):-target cpp -stage compute -entry computeMain -trace-branch-coverage
//TEST:SIMPLE(filecheck=NOSC):-target cpp -stage compute -entry computeMain -trace-branch-coverage -disable-short-circuit

RWStructuredBuffer<uint> outputBuffer;

[shader("compute")]
[numthreads(4, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x;

    // Ternary site: condition true/false.
    uint picked = (t == 3u) ? 10u : 20u;

    // Short-circuit sites: left operand true/false.
    bool both = (t != 0u) && (t != 2u);
    bool either = (t == 1u) || (t == 2u);

    // Mixed chain: the inner `||` lowers before the outer `&&` claims
    // its site, so its arms take the earlier counter slots.
    bool mixed = ((t == 0u) || (t == 1u)) && (t < 4u);

    // Vector forms do not branch and get no entries.
    bool4 vb = bool4(t == 0u, t == 1u, t == 2u, t == 3u);
    bool4 vlogic = (vb && bool4(true)) || bool4(false);
    uint4 vselect = vb ? uint4(1u) : uint4(2u);

    outputBuffer[t] =
        picked + uint(both) + uint(either) + uint(mixed) + uint(vlogic.x) + vselect.x;
}

// Six branch sites (ternary, `&&`, `||`, inner `||` of the mixed chain,
// outer `&&` of the mixed chain) with two arms each: counters 0..9.
//CHECK: RWStructuredBuffer{{.*}}_slang_coverage
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(0\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(1\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(2\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(3\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(4\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(5\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(6\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(7\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(8\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(9\)\]}}
//CHECK-NOT: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(10\)\]}}

// With `-disable-short-circuit` the `&&`/`||` operators lower to
// non-branching bitwise ops; only the ternary remains a branch site.
//NOSC: RWStructuredBuffer{{.*}}_slang_coverage
//NOSC-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(0\)\]}}
//NOSC-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(1\)\]}}
//NOSC-NOT: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(2\)\]}}
