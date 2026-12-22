// Verifies the branch coverage scope: statement-level control flow and
// expression-level short-circuit and ternary control flow are both
// branch-instrumented.

//TEST:SIMPLE(filecheck=CHECK):-target cpp -stage compute -entry computeMain -trace-branch-coverage

RWStructuredBuffer<uint> outputBuffer;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uint value = tid.x;
    if ((tid.x != 0u) && (tid.y != 0u))
        value += 1u;
    else
        value += 2u;

    value += (tid.z != 0u) ? 3u : 4u;
    outputBuffer[0] = value;
}

// Every conditional evaluation is a branch site with two arms: the `&&`
// in the `if` condition, the `if`/`else` itself, and the ternary. The
// `&&` predicate is lowered before the `if` allocates its own branch
// site, so the `&&` arms take the earlier counter slots.
//CHECK: RWStructuredBuffer{{.*}}_slang_coverage
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(0\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(1\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(2\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(3\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(4\)\]}}
//CHECK-DAG: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(5\)\]}}
//CHECK-NOT: _slang_atomic_add_u64{{.*}}_slang_coverage{{.*\[int\(6\)\]}}
