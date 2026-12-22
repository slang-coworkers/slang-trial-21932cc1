// unit-test-coverage-branch-expression.cpp

#include "core/slang-list.h"
#include "core/slang-string.h"
#include "slang-com-ptr.h"
#include "slang.h"
#include "unit-test/slang-unit-test.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

using namespace Slang;

// Runtime test for expression-level branch coverage (`?:`, `&&`, `||`)
// under `-trace-branch-coverage`.
//
// The compile-time contract (counter slots, arm kinds, which expression
// forms branch) is pinned by the filecheck tests under
// `tests/language-feature/coverage/`. What they cannot show is that a
// host following the documented CPU binding recipe observes the exact
// per-arm execution counts those expressions produce. This test closes
// that gap: compile a compute shader whose only control flow is one
// ternary, one `&&`, one `||`, and a mixed `&&`/`||` chain, dispatch a
// single 4-thread group in-process, and validate each branch arm's
// counter against the counts the dispatch must produce — including arms
// that a statement-level branch site would never see, such as the true
// arm of an `&&` whose right operand then evaluated false.

namespace
{

// The kernel ABI for CPU compute entry points, as declared in
// `prelude/slang-cpp-types.h`: the generated function takes the group-ID
// range to execute, a pointer to entry-point uniform params, and a
// pointer to the global-params payload. Redeclared locally because the
// prelude header is not consumable outside generated code.
struct CpuUInt3
{
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};

struct CpuComputeVaryingInput
{
    CpuUInt3 startGroupID;
    CpuUInt3 endGroupID;
};

typedef void (*CpuComputeFunc)(
    CpuComputeVaryingInput* varyingInput,
    void* entryPointParams,
    void* globalParams);

// The CPU representation of a (RW)StructuredBuffer<T> parameter, as
// declared in `prelude/slang-cpp-types.h`: a data pointer followed by an
// element count. This is the value a host must store at `uniformOffset`
// inside the global-params payload to bind the coverage counter buffer.
struct CpuStructuredBufferView
{
    void* data = nullptr;
    size_t count = 0;
};

// Each expression sits on its own line so branch entries can be
// attributed by source line; the mixed chain deliberately places two
// branch sites (the inner `||` and the outer `&&`) on one line to also
// exercise site grouping.
static const char* const kShaderSource = R"(
RWStructuredBuffer<uint> outputBuffer;

[shader("compute")]
[numthreads(4, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    uint t = tid.x;
    uint picked = (t == 3u) ? 10u : 20u;
    bool both = (t != 0u) && (t != 2u);
    bool either = (t == 1u) || (t == 2u);
    bool mixed = ((t == 0u) || (t == 1u)) && (t < 4u);
    outputBuffer[t] = picked + uint(both) + uint(either) + uint(mixed);
}
)";

static const uint32_t kThreadCount = 4;

// Return the 1-based line number of the first source line containing
// `needle`, or 0 if not found. Locating asserted lines by content keeps
// the expected-count table valid when the shader source is edited.
static uint32_t findLineContaining(const char* source, const char* needle)
{
    uint32_t line = 1;
    for (const char* cursor = source; *cursor;)
    {
        const char* lineEnd = strchr(cursor, '\n');
        size_t lineLength = lineEnd ? size_t(lineEnd - cursor) : strlen(cursor);
        if (String(UnownedStringSlice(cursor, lineLength)).indexOf(needle) >= 0)
            return line;
        if (!lineEnd)
            break;
        cursor = lineEnd + 1;
        ++line;
    }
    return 0;
}

struct BranchArmResult
{
    uint32_t trueCount = 0;
    uint32_t falseCount = 0;
};

// Sum the counters of the true and false arms of every branch site
// whose entries are attributed to `line`, one `BranchArmResult` per
// site, and return the site count. Both arms of one site are emitted
// with the source location of the branch condition, so sites that share
// a line are told apart by `startColumn`.
static uint32_t collectBranchSitesOnLine(
    slang::ICoverageTracingMetadata* coverage,
    const void* counters,
    int counterByteWidth,
    uint32_t line,
    List<BranchArmResult>& outSites)
{
    outSites.clear();
    List<uint32_t> columns;
    for (uint32_t i = 0; i < coverage->getEntryCount(); ++i)
    {
        slang::CoverageEntryInfo entry;
        SLANG_CHECK_ABORT(coverage->getEntryInfo(i, &entry) == SLANG_OK);
        if (entry.kind != slang::CoverageEntryKind::Branch)
            continue;
        if (entry.line != line)
            continue;

        SLANG_CHECK_ABORT(entry.counterIndex != slang::kInvalidCoverageCounterIndex);
        SLANG_CHECK_ABORT(entry.counterIndex < coverage->getCounterCount());
        SLANG_CHECK_ABORT(entry.branchSiteID != 0);
        SLANG_CHECK_ABORT(entry.branchArmID != 0);
        SLANG_CHECK_ABORT(entry.startColumn != 0);

        Index siteIndex = columns.indexOf(entry.startColumn);
        if (siteIndex < 0)
        {
            siteIndex = columns.getCount();
            columns.add(entry.startColumn);
            outSites.add(BranchArmResult());
        }

        const uint64_t count = counterByteWidth == 8
                                   ? ((const uint64_t*)counters)[entry.counterIndex]
                                   : ((const uint32_t*)counters)[entry.counterIndex];
        if (entry.branchArmKind == slang::CoverageBranchArmKind::TrueArm)
            outSites[Index(siteIndex)].trueCount += uint32_t(count);
        else if (entry.branchArmKind == slang::CoverageBranchArmKind::FalseArm)
            outSites[Index(siteIndex)].falseCount += uint32_t(count);
        else
            SLANG_CHECK_ABORT(false && "unexpected branch arm kind on expression site");
    }
    return uint32_t(outSites.getCount());
}

static void diagnoseIfNeeded(slang::IBlob* diagnostics, const char* label)
{
    if (diagnostics && diagnostics->getBufferSize() > 0)
    {
        fprintf(
            stderr,
            "coverageBranchExpressionArms %s diagnostics:\n%s\n",
            label,
            (const char*)diagnostics->getBufferPointer());
    }
}

static void runBranchExpressionRuntimeTest(slang::IGlobalSession* globalSession)
{
    slang::TargetDesc targetDesc = {};
    targetDesc.format = SLANG_SHADER_HOST_CALLABLE;
    targetDesc.profile = globalSession->findProfile("sm_5_0");

    slang::CompilerOptionEntry coverageOption = {};
    coverageOption.name = slang::CompilerOptionName::TraceBranchCoverage;
    coverageOption.value.kind = slang::CompilerOptionValueKind::Int;
    coverageOption.value.intValue0 = 1;

    slang::SessionDesc sessionDesc = {};
    sessionDesc.targetCount = 1;
    sessionDesc.targets = &targetDesc;
    sessionDesc.compilerOptionEntries = &coverageOption;
    sessionDesc.compilerOptionEntryCount = 1;

    ComPtr<slang::ISession> session;
    SLANG_CHECK_ABORT(globalSession->createSession(sessionDesc, session.writeRef()) == SLANG_OK);

    ComPtr<slang::IBlob> diagnostics;
    auto module = session->loadModuleFromSourceString(
        "coverageBranchExpressionArms",
        "coverageBranchExpressionArms.slang",
        kShaderSource,
        diagnostics.writeRef());
    diagnoseIfNeeded(diagnostics, "loadModule");
    SLANG_CHECK_ABORT(module != nullptr);

    ComPtr<slang::IEntryPoint> entryPoint;
    module->findEntryPointByName("computeMain", entryPoint.writeRef());
    SLANG_CHECK_ABORT(entryPoint != nullptr);

    slang::IComponentType* components[] = {module, entryPoint};
    ComPtr<slang::IComponentType> program;
    SLANG_CHECK_ABORT(
        session->createCompositeComponentType(components, 2, program.writeRef(), nullptr) ==
        SLANG_OK);

    ComPtr<slang::IComponentType> linked;
    diagnostics.setNull();
    SLANG_CHECK_ABORT(program->link(linked.writeRef(), diagnostics.writeRef()) == SLANG_OK);
    diagnoseIfNeeded(diagnostics, "link");

    diagnostics.setNull();
    ComPtr<ISlangSharedLibrary> sharedLibrary;
    SlangResult hostCallableResult =
        linked->getEntryPointHostCallable(0, 0, sharedLibrary.writeRef(), diagnostics.writeRef());
    diagnoseIfNeeded(diagnostics, "getEntryPointHostCallable");
    SLANG_CHECK_ABORT(hostCallableResult == SLANG_OK);

    auto computeFunc = (CpuComputeFunc)sharedLibrary->findFuncByName("computeMain");
    SLANG_CHECK_ABORT(computeFunc != nullptr);

    // Discover the hidden coverage buffer through the synthetic-resource
    // metadata contract, exactly the way a direct CPU host would.
    diagnostics.setNull();
    ComPtr<slang::IMetadata> metadata;
    SLANG_CHECK_ABORT(
        linked->getEntryPointMetadata(0, 0, metadata.writeRef(), diagnostics.writeRef()) ==
        SLANG_OK);

    auto coverage = (slang::ICoverageTracingMetadata*)metadata->castAs(
        slang::ICoverageTracingMetadata::getTypeGuid());
    SLANG_CHECK_ABORT(coverage != nullptr);
    auto syntheticResources = (slang::ISyntheticResourceMetadata*)metadata->castAs(
        slang::ISyntheticResourceMetadata::getTypeGuid());
    SLANG_CHECK_ABORT(syntheticResources != nullptr);

    const uint32_t counterCount = coverage->getCounterCount();
    SLANG_CHECK_ABORT(counterCount > 0);

    SLANG_CHECK_ABORT(syntheticResources->getResourceCount() == 1);
    slang::SyntheticResourceInfo resourceInfo;
    SLANG_CHECK_ABORT(syntheticResources->getResourceInfo(0, &resourceInfo) == SLANG_OK);
    SLANG_CHECK(resourceInfo.uniformOffset >= 0);
    SLANG_CHECK_ABORT(resourceInfo.uniformStride == int32_t(sizeof(CpuStructuredBufferView)));

    slang::CoverageBufferInfo bufferInfo;
    SLANG_CHECK_ABORT(coverage->getBufferInfo(&bufferInfo) == SLANG_OK);
    SLANG_CHECK_ABORT(bufferInfo.elementByteWidth == 8);
    const int counterByteWidth = int(bufferInfo.elementByteWidth);

    // The kernel executes in-process, so host and kernel agree on pointer
    // width and the buffer view can be patched in directly.
    uint32_t outputValues[kThreadCount] = {};
    CpuStructuredBufferView outputView;
    outputView.data = outputValues;
    outputView.count = kThreadCount;

    List<uint8_t> counterBytes;
    counterBytes.setCount(Index(counterCount) * counterByteWidth);
    memset(counterBytes.getBuffer(), 0, counterBytes.getCount());
    CpuStructuredBufferView coverageView;
    coverageView.data = counterBytes.getBuffer();
    coverageView.count = counterCount;

    // Build the global-params payload. `outputBuffer` is the only
    // user-declared global, so it sits at offset 0; the synthesized
    // coverage buffer is reported at `uniformOffset`.
    SLANG_CHECK_ABORT(resourceInfo.uniformOffset >= int32_t(sizeof(CpuStructuredBufferView)));
    List<uint8_t> globalParams;
    globalParams.setCount(Index(resourceInfo.uniformOffset) + Index(resourceInfo.uniformStride));
    memset(globalParams.getBuffer(), 0, globalParams.getCount());
    memcpy(globalParams.getBuffer(), &outputView, sizeof(outputView));
    memcpy(
        globalParams.getBuffer() + resourceInfo.uniformOffset,
        &coverageView,
        sizeof(coverageView));

    // Dispatch a single 4-thread group.
    CpuComputeVaryingInput varyingInput;
    varyingInput.endGroupID.x = 1;
    varyingInput.endGroupID.y = 1;
    varyingInput.endGroupID.z = 1;
    computeFunc(&varyingInput, nullptr, globalParams.getBuffer());

    // The instrumented kernel must still compute correct results. Per
    // thread t: picked + both + either + mixed where picked = (t==3),
    // both = (t!=0 && t!=2), either = (t==1 || t==2), mixed =
    // ((t==0 || t==1) && t<4).
    const uint32_t expectedOutput[kThreadCount] = {21u, 23u, 21u, 11u};
    for (uint32_t t = 0; t < kThreadCount; ++t)
        SLANG_CHECK(outputValues[t] == expectedOutput[t]);

    // Only branch coverage is enabled, so every entry is a Branch entry
    // and each takes a dedicated counter: 5 sites x 2 arms.
    SLANG_CHECK_ABORT(coverage->getEntryCount() == 10);
    SLANG_CHECK_ABORT(counterCount == 10);

    // Expected per-arm counts for the t = 0..3 dispatch:
    //   ternary `(t == 3u) ? 10u : 20u` — cond true once, false 3 times.
    //   `(t != 0u) && (t != 2u)` — left true 3 times (right evaluated),
    //     false once.
    //   `(t == 1u) || (t == 2u)` — left true once (right skipped), false
    //     3 times.
    //   mixed `((t == 0u) || (t == 1u)) && (t < 4u)` — inner `||` left
    //     true once, false 3 times; outer `&&` left (= inner result)
    //     true twice, false twice.
    const uint32_t ternaryLine = findLineContaining(kShaderSource, "uint picked = ");
    const uint32_t andLine = findLineContaining(kShaderSource, "bool both = ");
    const uint32_t orLine = findLineContaining(kShaderSource, "bool either = ");
    const uint32_t mixedLine = findLineContaining(kShaderSource, "bool mixed = ");
    SLANG_CHECK_ABORT(ternaryLine != 0);
    SLANG_CHECK_ABORT(andLine != 0);
    SLANG_CHECK_ABORT(orLine != 0);
    SLANG_CHECK_ABORT(mixedLine != 0);

    List<BranchArmResult> sites;
    struct ExpectedSite
    {
        uint32_t line;
        uint32_t siteCount;
        uint32_t trueCount;
        uint32_t falseCount;
    };
    const ExpectedSite expectedSites[] = {
        {ternaryLine, 1, 1, 3},
        {andLine, 1, 3, 1},
        {orLine, 1, 1, 3},
    };
    for (const auto& expected : expectedSites)
    {
        SLANG_CHECK_ABORT(
            collectBranchSitesOnLine(
                coverage,
                counterBytes.getBuffer(),
                counterByteWidth,
                expected.line,
                sites) == expected.siteCount);
        SLANG_CHECK_ABORT(sites.getCount() == 1);
        SLANG_CHECK(sites[0].trueCount == expected.trueCount);
        SLANG_CHECK(sites[0].falseCount == expected.falseCount);
    }

    // The mixed chain has two branch sites on one line. Their exact arm
    // counts distinguish the inner `||` (1/3) from the outer `&&` (2/2),
    // so compare the (true, false) pairs as an unordered pair.
    SLANG_CHECK_ABORT(
        collectBranchSitesOnLine(
            coverage,
            counterBytes.getBuffer(),
            counterByteWidth,
            mixedLine,
            sites) == 2);
    SLANG_CHECK_ABORT(sites.getCount() == 2);
    bool matched = false;
    if (sites[0].trueCount == 1 && sites[0].falseCount == 3 && sites[1].trueCount == 2 &&
        sites[1].falseCount == 2)
        matched = true;
    if (sites[0].trueCount == 2 && sites[0].falseCount == 2 && sites[1].trueCount == 1 &&
        sites[1].falseCount == 3)
        matched = true;
    SLANG_CHECK(matched);
}

} // anonymous namespace

SLANG_UNIT_TEST(coverageBranchExpressionArms)
{
    // Coverage instrumentation is gated off for the LLVM-emitted CPU path
    // (`isCoverageInstrumentationTargetSupported`), and `slang-llvm`
    // availability varies per machine, so this test requires a real
    // downstream C++ compiler and pins it for the host-callable transition
    // on a private global session.
    ComPtr<slang::IGlobalSession> globalSession;
    SLANG_CHECK_ABORT(
        slang_createGlobalSession(SLANG_API_VERSION, globalSession.writeRef()) == SLANG_OK);

    const SlangPassThrough cppCompilers[] = {
        SLANG_PASS_THROUGH_VISUAL_STUDIO,
        SLANG_PASS_THROUGH_GCC,
        SLANG_PASS_THROUGH_CLANG,
    };
    SlangPassThrough cppCompiler = SLANG_PASS_THROUGH_NONE;
    for (auto candidate : cppCompilers)
    {
        if (SLANG_SUCCEEDED(globalSession->checkPassThroughSupport(candidate)))
        {
            cppCompiler = candidate;
            break;
        }
    }
    if (cppCompiler == SLANG_PASS_THROUGH_NONE)
    {
        SLANG_IGNORE_TEST;
    }
    globalSession->setDefaultDownstreamCompiler(SLANG_SOURCE_LANGUAGE_CPP, cppCompiler);
    globalSession->setDownstreamCompilerForTransition(
        SLANG_CPP_SOURCE,
        SLANG_SHADER_HOST_CALLABLE,
        cppCompiler);

    runBranchExpressionRuntimeTest(globalSession);
}
