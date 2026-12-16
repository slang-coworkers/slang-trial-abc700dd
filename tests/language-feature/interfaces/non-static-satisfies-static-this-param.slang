// A static interface requirement must only be satisfied by an instance method
// when the requirement's first parameter can serve as that method's `this`.
//
// `IHit.value(Packed)` is an inherited static requirement with a default body,
// and `Hit` overrides the same-name *instance* method `value()`. Witness
// synthesis used to forward the first parameter (`Packed`) to the instance
// override as its `this`, emitting a call with a wrong-typed `this` argument:
// direct SPIR-V emission hit a `resultType` assert and the HLSL/CUDA output
// passed a `Packed` where the instance method takes `Hit`, which DXC rejects.
// Renaming only the static helper (`evaluate`) sidesteps the name collision
// and compiles, so the failure is specific to the same-name
// static/instance overload set.
//
// The `ICounter` case guards the intended instance-satisfies-static
// synthesis: `ICounter.bumpTwice(This)` keeps being satisfied by the
// instance `Counter.bumpTwice()`.
//
// The bug is a front-end witness-synthesis defect. The `-cpu` compute run
// validates the computed values (a `Packed` misread as a `Hit` produces
// observably wrong results because their field order differs), the
// `spirv-asm` run catches the IR-generation assert, and the `dynamicMain`
// runs cover the same call through a dynamically created interface value,
// which is the shape that crashed SPIR-V codegen.

//TEST(compute):COMPARE_COMPUTE(filecheck-buffer=CHECK):-cpu -shaderobj -output-using-type -entry computeMain
//TEST:SIMPLE(filecheck=SPV):-target spirv-asm -stage compute -entry computeMain
//TEST:SIMPLE(filecheck=HLSL):-target hlsl -stage compute -entry computeMain
//TEST:SIMPLE:-target spirv -entry dynamicMain -stage compute -conformance "Hit:IHit=0" -o dynamic.spv
//TEST:SIMPLE:-target hlsl -entry dynamicMain -stage compute -conformance "Hit:IHit=0" -o dynamic.hlsl

// SPV: OpEntryPoint
// HLSL: void {{.*}}computeMain

struct Packed
{
    // Field order intentionally differs from `Hit` so a `Packed` value
    // misread as a `Hit` yields observably wrong results.
    float2 uv;
    uint instance;
}

interface IHit
{
    static This unpack(Packed packed);
    float value() { return 0.0; }
    static float value(Packed packed) { return This.unpack(packed).value(); }
    static float evaluate(Packed packed) { return This.unpack(packed).value(); }
}

struct Hit : IHit
{
    uint instance;
    float2 uv;
    static This unpack(Packed packed) { return { packed.instance, packed.uv }; }
    override float value() { return float(instance) + uv.x + uv.y; }
}

float evaluateHit<T : IHit>(Packed packed)
{
    // Same-name static overload: must resolve to the static `value(Packed)`,
    // not to the instance override `value()`.
    return T.value(packed);
}

float evaluateHitRenamed<T : IHit>(Packed packed)
{
    // Distinct-name static overload: control for the name collision.
    return T.evaluate(packed);
}

interface ICounter
{
    static int bumpTwice(This counter);
}

struct Counter : ICounter
{
    int count;
    int bumpTwice() { return count + 2; }
}

int bumpTwice<T : ICounter>(T counter)
{
    return T.bumpTwice(counter);
}

//TEST_INPUT: set resultBuffer = out ubuffer(data=[0 0 0 0], stride=4)
RWStructuredBuffer<int> resultBuffer;

StructuredBuffer<Packed> input;

RWStructuredBuffer<float> output;

[shader("compute")]
[numthreads(1, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID)
{
    Packed packed;
    packed.uv = float2(1.0, 2.0);
    packed.instance = 7;
    Counter counter;
    counter.count = 40;

    resultBuffer[0] = int(evaluateHit<Hit>(packed));
    resultBuffer[1] = int(evaluateHitRenamed<Hit>(packed));
    resultBuffer[2] = bumpTwice<Counter>(counter);
    resultBuffer[3] = int(packed.instance) + int(packed.uv.x) + int(packed.uv.y);

    // CHECK: 10
    // CHECK: 10
    // CHECK: 42
    // CHECK: 10
}

[shader("compute")]
[numthreads(32, 1, 1)]
void dynamicMain(uint3 tid : SV_DispatchThreadID)
{
    let type = createDynamicObject<IHit>(0u, 0u);
    output[tid.x] = type.value(input[tid.x]);
}
